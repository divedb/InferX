# InferX 重构计划：从 HTTP 服务到可独立调用的 Engine

Step 0–10 已执行。见[重构基线](engine_refactor_baseline.md)与[全量回归报告](engine_refactor_results.md)，其中记录了未通过项和对照结果。本文描述目标架构和迁移顺序。当前链路见 [请求生命周期](request_lifecycle.md) 和 [Server 设计](server_design.md)。每一步建议独立提交，勾选前运行对应测试并记录结果。

## 目标与边界

让 HTTP、CLI 和 C++ 调用方共享一次完整的生成流程。HTTP 层把协议输入交给 Engine，只有 Engine 创建调度器使用的 `Request`。保留两个有明确语义的流，应用消费文本，Engine 内部消费 token。

```text
ServeApp
├── HttpServer + ServerState       路由、鉴权、限流、排空、JSON/SSE
├── TokenizerService               HTTP 和 Engine 共用的分词与解码服务
└── Engine                         输入校验、请求 ID、会话、取消、文本输出
    └── EngineCore                 命令队列、线程、停止、失败通知
        └── EngineLoop             单步执行与调度
            ├── Scheduler          Request 状态、调度预算、KV 资源决策
            ├── ModelRunner        Worker → Model → Layers → Kernels
            └── OutputProcessor    token 事件、终态、背压
```

| 重构前 | 目标 | 迁移步骤 |
|---|---|---|
| CompletionRequest、CompletionService | GenerationInput、Engine::Generate | 4–6 |
| EmbeddingRequest、EmbeddingService | EmbeddingInput、Engine::Embed | 4、7 |
| InferenceService、FakeInferenceService | 生产路径直连 EngineCore，测试使用可控执行器 | 8–9 |
| GenerateRequest → Request | Engine 构造一次 Request，按值移动 | 3、6 |
| server 下的 TokenizerPool、StreamDetokenizer | 由 Engine 使用，代码归入 tokenizer 模块 | 4 |
| ServeApp 分别管理 pool 和 core | ServeApp 管理 Engine 与 HTTP 生命周期 | 5、8 |
| EngineCore、EngineLoop | 保留线程外壳与可单测的执行循环 | 全程 |

本轮不改调度策略、KV 布局、CUDA kernel、模型执行和并行策略。保留 EngineLoop 的理由是它已有独立的假执行器测试，合并它对简化调用方没有收益。模型侧 embedding、RPC 和新的 CLI 属于后续功能。

## 先固定接口和所有权

目标接口草图如下，省略构造、配置与内部类型。沿用现有 TaskPoster，调用方提供恢复协程的执行上下文。以后再按 CLI 需求提供同步封装。

```cpp
// include/inferx/engine/engine.h
class Engine {
 public:
  CompletionStream Generate(GenerationInput input, TaskPoster poster);
  EmbeddingStream Embed(EmbeddingInput input, TaskPoster poster);
  void Cancel(RequestId id);
  void RequestStop();
  void WaitStopped();
};

// include/inferx/engine/engine_core.h
// EngineCore 的内部提交入口
StatusOr<RequestStream> Submit(Request request, TaskPoster poster);
```

- **输入**。GenerationInput、EmbeddingInput 和 EncodeAsync 共用 Prompt（TextPrompt 或 ChatPrompt）。GenerationInput 另带 sampling。OpenAI JSON 结构和默认值合并留在 HTTP。暂不新增预分词入口。
- **所有权**。Engine 在编码和长度检查成功后分配唯一非零 ID，记录单调时钟的提交时刻，构造 Request。响应的 created 继续使用 Unix 秒。Request 经 SubmitCommand 移交 Scheduler，移动前保存 ID。提交方不保留引用或 token 视图。
- **错误**。Generate 始终返回流。编码、长度检查、同步入队失败通过首个终态上报。入队成功后发 kStarted，随后零到多个 kTextDelta，最后一个 kTerminal。调度器异步拒绝可能发生在 kStarted 之后。HTTP 只在允许提交响应头时开始 SSE。
- **取消**。调用方在拿到 ID 前也能通过流取消。提交后流取消、流析构和按 ID 取消汇入同一条命令路径。重复取消、未知 ID 和终态后的取消必须安全。
- **生命周期**。HTTP 限流与排空归 ServerState，Engine 对自己的异步任务负责。事件循环必须存活到依赖它的回调完成。Engine 及其公共头不依赖 server、cinatra 或 coro_io。

## 逐步实施

### Step 0 · 建立可重复的基线

- [x] 用文末命令核对构建选项和已注册测试。记录提交号、构建类型、CUDA 和回环网络条件。已有 build 的二进制只能作预检，实施前先重新构建。
- [x] 在 tests/server/http_server_test.cc 固定文本、聊天、流式、非流式、非法参数、限流和无引擎路由的行为。比较响应时归一化动态 ID 和时间戳。
- [x] 在 tests/server/completion_service_test.cc 增加可暂停的假后端，分别控制编码结束、首批 token 和终态。现有 fake 同步推完所有事件，覆盖不到取消竞态。
- [x] 保存同一模型、prompt、采样参数和并发度下的首 token 延迟、吞吐、峰值显存、断连后活跃请求数。没有 GPU 时标记为待验证。

**验收**：明确每个基线失败的复现条件。将本来就失败的用例与后续回归分开记录。

### Step 1 · 先打通真实取消路径

涉及 [EngineCore](../src/engine/engine_core.cc)、[EventStream](../include/inferx/core/event_stream.h)、[EngineLoop](../src/engine/engine_loop.cc) 和两个现有 service。

- [x] EngineCore::Impl::Submit 委托 EngineLoop::Submit，在成功入队后为真实流安装 abort hook。生产和 CPU 测试共用这一入口。
- [x] 让 hook 捕获请求 ID 和可失效的弱引用。EngineLoop 持有命令队列，取消和恢复回调只持 weak_ptr。禁止捕获裸 this 或强持有同一个 producer。入队失败时避免流析构误取消同 ID 的其他请求。
- [x] 在取消和终态交错时保证只完成一次。检查 EventStream 析构自动调用 Cancel、终态后释放 hook、加锁期间不调用外部回调。保持 CancelCommand 可在提交队列满时入队。
- [x] 用可控执行器走真实提交逻辑，覆盖等待、运行、背压暂停、队列关闭、引擎先销毁和重复取消。编码期间取消应在编码返回后停止提交，检查提交与安装回调之间的竞态。

**验收**：取消到达 Scheduler::AbortRequests，活跃请求和 KV 占用回落，仍在消费的流收到一次 kAborted。自然完成与取消竞争时允许先完成者胜出。仅运行 CreateForTest 的立即失败桩不足以验证本步。

**验证记录**（2026-12-12）

- Release 重新构建成功。Step 0 的 10 项测试及 scheduler_test 全部通过。引擎和会话层共 12 个取消相关用例各重复 50 次通过。CPU 参考后端验证运行中取消和丢弃暂停流后，KV 空闲块数恢复到提交前的值。
- 沿用 Step 0 的 Qwen3-0.6B 断连探针。日志依次出现 `engine admitted request 7`、`engine aborted request 7`、`engine finished request 7`。断连时引擎活跃请求与 HTTP 在途请求均为 1，50 ms 采样时均已归零。Step 0 在 265 ms 采样时仍为 1。采样间隔只给出本次观测上界。
- HTTP 层仍通过写失败感知流式断连。编码期间的取消测试直接操作会话流，未引入首写前的网络断连监听。

### Step 2 · 分离 HTTP 准入和推理会话

- [x] 在 src/server/http/completion_handler.h 和 embedding_handler.cc 接管 ServerState::Guard，保持现有解析、校验、准入顺序。删除服务内重复准入，检查 /v1/tokenize 自身的 Guard。
- [x] Guard 覆盖整个会话。断连时先取消，再等会话收尾或由独立的在途任务计数跟踪收尾。不能在 handler 返回时让仍需 poster 的回调失去事件循环。
- [x] 保留 HTTP 错误映射和 draining 行为。把 admission 失败测试迁到 handler，编码、长度和引擎错误继续由会话测试覆盖。

**验收**：max_inflight_requests 为 1 时，首个请求阻塞期间第二个被拒绝。首个请求正常完成、编码失败或断连后，计数都能归零。排空期间不接收新推理。

**验证记录**（2026-12-12）

- HTTP handler 在协议校验成功后获取 Guard。准入失败直接返回 JSON 503 和 `Retry-After: 1`。两个会话服务均已移除 ServerState 依赖。Guard 在同一个锁内检查排空状态并增加计数，分词请求也遵守排空状态。
- Release 构建及 11 项回归测试通过。HeldSessionTest 的两个回环测试各额外重复 4 次通过。并发上限为 1 时，断连后的会话在引擎返回终态前仍占用名额，终态后计数归零并可再次推理。排空期间拒绝新请求，已接收的请求正常完成。另验证编码队列满时释放名额。
- 保留现有 `drain_timeout`。排空超时后主动取消所有残余会话的工作仍属于 Step 8。

### Step 3 · 删除 GenerateRequest，统一移动 Request

- [x] 同一次提交修改 inference_service.h、engine_core.h、command_queue.h、engine_core.cc、engine_loop.cc、两个 service、fake 及其测试。暂留 InferenceService::AllocateId 以保持中间版本可编译。
- [x] 用 Request 替换 Submit 参数及 SubmitCommand 的成员。Request 没有默认构造函数，检查 EngineCommand 的 variant 默认构造、队列搬运、测试夹具和所有聚合初始化。
- [x] 在构造处补齐 arrival_time。更新 request.h 的线程说明，允许提交前独占构造，入队后仅引擎线程修改。检查 Scheduler 和 RequestQueue 现有校验，补足非初始状态、重复活动 ID 的拒绝测试。
- [x] EngineLoop::SubmitToScheduler 先取 GetRequestId()，再 AddRequest(std::move(...))。仅成功时注册输出，失败时向本次 producer 发送错误，保留原请求。测试桩直接读取 NumPromptTokens()。

**验收**：源码和测试中无 GenerateRequest。验证 ID、时间、采样参数、prompt、拒绝路径和 move-only 队列操作。不得通过复制 token vector 解决编译问题。

**验证记录**（2026-12-12）

- Release 构建及 16 项相关测试通过。源码与测试已无旧提交类型。队列测试检查移动前后 prompt 存储地址相同，ID、采样参数、时间和缓存盐保持不变。Request 构造时将缺省或零到达时间替换为单调时钟时间。
- 调度器拒绝携带运行状态的请求，ID 从成功入队保留到 PopFinished。测试覆盖队列满后重试、等待及运行期间重复 ID、待交付终态的 ID，以及取消重复流不会中止原请求。
- 本地 Qwen3-0.6B 探针的 5 次测量各完成 64 tokens。断连请求由调度器主动中止，51 ms 采样时引擎活跃数及 HTTP 在途数均为 0。

### Step 4 · 移出 tokenizer 组件与公共类型

- [x] 将 src/server/tokenizer_pool.*、stream_detokenizer.* 移至 src/tokenizer/，供跨目标使用的头放入 include/inferx/tokenizer/。调整命名空间、前置声明、测试 include 和 CMake 源列表。
- [x] 拆分 serving_types.h。VocabInfo 归 tokenizer，生成和 embedding 的输入、事件、失败阶段归 engine，HTTP 输出格式相关类型留在 server。保留事件终态识别规则。
- [x] 让现有 service 暂时消费新类型，先迁移声明再迁移执行逻辑。核对 async_simple 的实际使用点，通过私有依赖提供协程实现，公共头不包含 HTTP 框架头。
- [x] 保持池内 worker 编码、当前调用线程增量解码的方式。检查每线程 tokenizer 缓存、队列上限、池析构和 UTF-8 尾部 Flush。

**验收**：tokenizer_pool_test、encode_awaiter_test、stream_detokenizer_test 通过。inferx_tokenizer 不链接 inferx_engine 或 inferx_server。

**验证记录**（2026-12-12）

- Release 构建及 19 项回归测试通过。三个迁移后的 tokenizer 测试均未链接 engine 或 server。池、编码等待、增量解码、HF tokenizer 和会话事件测试各连续通过 20 次。
- engine/session_types.h 定义 GenerationInput、EmbeddingInput、事件和失败阶段。服务暂时保留会话执行逻辑。TokenizerPool 按调用线程 ID 持有解码器直到池析构，测试覆盖跨会话复用、线程隔离、析构释放、队列满、退出时排空任务和 UTF-8 尾部处理。
- 本地 Qwen3-0.6B 探针的 5 次测量各完成 64 tokens。首个 SSE 事件耗时中位数 393.5 ms，输出吞吐约 188 tokens/s。断连后 50 ms 采样时引擎活跃数及 HTTP 在途数均为 0。

### Step 5 · 增加 Engine 入口和可测试装配

- [x] 新增 include/inferx/engine/engine.h、src/engine/engine.cc。用私有实现管理 TokenizerPool、当前后端及在途会话。先让生产路径持有 EngineCore，过渡期允许注入旧 fake。
- [x] 从 ServeApp::Create 提取引擎创建流程，传入模型、缓存、调度、执行、并行配置和 tokenizer worker/队列参数。端口、鉴权、HTTP 限流等仍由 Server 使用。
- [x] 提供词表元数据、编码和解码的窄入口，支持 tokenize/detokenize 路由。为仅 tokenizer 的测试装配保留显式能力判断，避免创建 GPU 资源。
- [x] 在 src/engine/CMakeLists.txt 中添加源文件与 inferx::tokenizer 依赖。增加只链接 inferx::engine 的小型调用测试，覆盖创建失败和重复停止。后续步骤逐个接入 Generate 和 Embed。

**验收**：不链接 inferx_server 也能创建测试 Engine、读词表、编码并关闭。仍可运行原有 HTTP 路由。

**验证记录**（2026-12-12）

- Release 构建和 20 项回归测试通过。engine_test 只声明 inferx::engine 依赖，链接命令中无 inferx_server，连续 20 次通过。覆盖无效参数、仅分词装配、词表、编码与解码、故障通知、排空与重复停止。
- 为避免同时维护两套装配，提前完成 Step 8 中 ServeApp 与 HandlerDeps 的所有权切换。仅 tokenizer 模式下分词和解码正常，三个推理路由均返回 404。生成与 embedding 协程暂由原服务执行，通过内部 SessionResources 保持池和后端存活。WaitStopped 等待工作线程退出，调用方仍负责运行事件循环以执行已投递的回调。
- 本地 Qwen3-0.6B 的 5 次测量各完成 64 tokens。首个 SSE 事件耗时中位数 345.8 ms，输出吞吐约 205.5 tokens/s。断连后 50 ms 采样时引擎活跃数及 HTTP 在途数均为 0。

### Step 6 · 将生成会话迁入 Engine::Generate

- [x] 将 completion_service.cc 中的 RunSession 移入 src/engine/generation.cc。过渡期生成与 embedding 都调用同一个后端的 AllocateId，避免碰撞。Step 9 再将分配器整体迁入 Engine。
- [x] 按原顺序执行聊天模板或普通编码、长度检查、构造 Request、提交、Started、增量解码、Flush、终态。保留普通文本与聊天对 special tokens 的区别。校验来自非 HTTP 调用方的参数。
- [x] 在协程帧中保持取消状态、解码器、计数和输出 producer。检查解码器初始化失败路径，确保不会静默返回成功的空文本。若改变原有错误行为，单独提交并补测试。
- [x] 让 CompletionService 临时薄转发到 Engine::Generate，或在同一提交直接切换两个 completion handler。对照旧实现的首事件、文本拼接、finish_reason、usage 和错误阶段。

**验收**：一个不启动 HTTP 的测试能完成文本与聊天生成。验证非法输入、上下文恰好达到上限及超出一个 token、空输出、跨批 UTF-8、多批 token、流消费中断。

**验证记录**（2026-12-12）

- 解码器初始化失败的修复单独提交为 `4534bd2`。现在会取消后端流，并在 kStarted 前发送 kEngine 错误终态。
- 两个 completion handler 直接调用 Engine::Generate，已移除 CompletionService。生成和 embedding 共用后端 ID 分配器。调用方须提供有效的 TaskPoster::post，维持事件循环直到会话结束。
- Release 构建和 21 项相关测试通过。engine_generation_test 不链接 server，13 个用例覆盖文本和聊天、参数及词表范围、上下文边界、空输出、跨批 UTF-8、Flush、错误和取消。生成及 embedding 测试各连续通过 20 次。
- 本地 Qwen3-0.6B 探针的 5 次测量各完成 64 tokens。首个 SSE 事件耗时中位数 352.7 ms，输出吞吐约 206.3 tokens/s。断连后引擎主动中止请求，50 ms 采样时引擎活跃数及 HTTP 在途数均为 0。

### Step 7 · 将 embedding 会话迁入 Engine::Embed

- [x] 将 embedding_service.cc 的会话逻辑移入 src/engine/embedding.cc，注册 engine_embedding_test。复用编码、ID、取消和关闭机制，保持 embedding 单个终态事件。
- [x] 先保持当前行为。现有实现提交 max_tokens = 1 的生成请求并在没有向量时返回错误。用 fake 分别覆盖有效向量、空向量和后端失败，记录当前 HTTP 映射。
- [x] 将删除占位生成、在无能力时提前返回 Unimplemented 作为独立后续变更。实施时校验错误优先级与请求计费，不在结构迁移时改变 API 行为。

**验收**：HTTP 与直接调用对同一后端得到一致结果。空向量不被当作有效 embedding。embedding 与生成并发时 ID 唯一。

**验证记录**（2026-12-12）

- Engine::Embed 和 Engine::Generate 共用 SessionResources::Submit。HTTP handler 直接调用 Engine，已移除 EmbeddingService。engine_embedding_test 不链接 server，覆盖单一终态、取消、队列满、停止、错误优先级和并发 ID。
- Release 构建及 21 项回归测试通过。生成和 embedding 测试各连续通过 20 次。相同 fake 后端的直接调用与 HTTP 对照验证了非空向量（200）、空向量（Unimplemented → 500）和后端不可用（Unavailable → 503）。
- Qwen3-0.6B 的 5 次生成各完成 64 tokens，断连后 50 ms 采样时引擎活跃数与 HTTP 在途数均为 0。实测 embedding 请求仍进入引擎，因缺少向量返回 HTTP 500。移除单 token 占位生成及提前拒绝无能力请求留作独立变更，届时检查错误优先级和计费。

### Step 8 · 切换 HTTP 装配并验证退出顺序

- [x] 修改 serve_app.{h,cc}、http/routes.{h,cc} 和各 handler。ServeApp 持有 Engine、ServerState、HttpServer。HandlerDeps 借用 Engine 与 ServerState，保留模型名和协议默认参数。
- [x] 文本、聊天和 embedding 调用 Engine。tokenize、detokenize 和词表查询改用 Step 5 的入口。无推理能力时三个推理路由继续返回 404，其余路由仍可用。
- [x] 检查 SSE 首帧、缓冲 JSON、断连取消、认证和健康检查。HTTP 层只处理协议校验、响应和准入，不直接创建 Request 或访问 EngineCore。
- [x] 沿用故障通知。引擎线程只发起非阻塞排空信号，禁止在故障回调内等待自身退出。正常停机先拒绝新请求，排空会话，超时则取消剩余请求；确认回调完成后关闭事件循环，再停止并 join 引擎线程，最后释放 tokenizer。故障时先让所有待处理流得到错误终态，再等待排空。
- [x] 覆盖 Run 失败、初始化中途失败、并发 Shutdown、阻塞编码和慢客户端。清除失败回调后才销毁其借用的对象。

**验收**：http_server_test 与 serve_app_test 通过。连续多次启动、请求、断连、关闭无挂起，无回调访问已析构对象。

**验证记录**（2026-12-12）

- ServeApp 的测试入口接收 TokenizerService 和可选的 EngineCore。文本、聊天和 embedding 接口通过 Engine 工作，分词与解码接口直接使用 TokenizerService，所有接口都参与排空。
- Run 线程统一管理监听和关停。超过 drain_timeout 后，取消剩余会话并在连接所属线程关闭 SSE 连接。等待已接收的回调完成后再关闭 IO 池、停止引擎并清除故障回调。同步编码无法强制中断，总退出时间可能超过宽限期。
- Release 构建及 21 项回归测试通过。覆盖端口占用、装配失败、真实分词池启动后后端初始化失败、启动前关停、并发关停与同端口重启、阻塞编码、embedding 取消和慢速 SSE 写入。engine_loop_test 连续通过 10 次，故障回调触发时已无活跃输出流。
- Qwen3-0.6B 实测 5 次生成各完成 64 tokens，断连后 50 ms 采样时引擎活跃数和 HTTP 在途数均为 0，SIGTERM 触发排空并退出。

### Step 9 · 删除旧抽象和临时适配

- [x] 先用 tests/unit/engine/engine_loop_test.cc 中的可控执行器模式以及当前 FakeTokenizer 装配测试 Engine。增加仅测试用的创建入口，使用生产队列、取消和终态逻辑，替换 tests/server/fake_engine.h。确保 CreateForTest 和故障注入仍能覆盖原场景。
- [x] 移除 EngineCore 对 InferenceService 的继承、AllocateId、旧 override 和旧接口匹配测试。确认 ID 分配器在 Engine 内，外部即使不使用 HTTP 也能安全并发提交。
- [x] 删除 inference_service.h、completion_service.*、embedding_service.* 及过渡别名。迁移 completion_service_test 为 engine_generation_test，保留 HTTP 协议与准入测试。更新 tests/server 和 tests/unit/engine 的 CMake 注册。
- [x] 清理旧前置声明、过期注释和多余链接依赖。保留 inferx_assert_not_linked 对 engine/tokenizer → server 的约束。确认公共 API 的下游调用方已迁移，并在变更说明中列出破坏性变更。

**验收**：以下搜索应无匹配。再用 CTest 清单确认旧测试有对应的新测试，避免删除测试后出现虚假的通过率。

```sh
rg -n 'GenerateRequest|InferenceService|CompletionService|EmbeddingService|inference_service\.h|completion_service\.h|embedding_service\.h' include src tests
rg -n 'server/|cinatra|coro_io' include/inferx/{engine,tokenizer} src/{engine,tokenizer} -g '*.h' -g '*.cc'
```

**验证记录**（2026-12-12）

- 两项源码搜索均无匹配。CTest 共注册 59 项，engine_core_test 已从 tests/server 移至 tests/unit/engine，链接命令中无 inferx_server。旧接口匹配测试已删除，ID 分配和取消覆盖移入 engine_test。
- 默认测试使用 CPU 执行器与真实调度循环。精确控制时序、模拟多 token 批次和注入 embedding 向量的测试直接驱动生产命令队列。5 组引擎测试各连续通过 20 轮，包括 16 个并发生成和 embedding 会话的 ID 检查。
- Release 构建及 21 项回归测试通过。Qwen3-0.6B 的 5 次生成各完成 64 tokens，断连后 50 ms 采样时引擎活跃数和 HTTP 在途数均为 0。当前模型后端仍未提供 embedding，HTTP 按原行为返回 500。

**C++ 接口变更说明**

| 已移除或更改的接口 | 迁移方式 |
|---|---|
| `inferx/engine/inference_service.h`、`InferenceService` 及其派生类 | 应用改用 `inferx/engine/engine.h` 的 `Engine::Generate` 和 `Engine::Embed`。底层 token 提交使用具体的 `EngineCore::Submit(Request, TaskPoster)`。 |
| `EngineCore::AllocateId()` | 同一 Engine 的生成和 embedding 会话共享原子计数器。生成请求从 kStarted 读取 ID，embedding 从终态读取。拿到 ID 前可取消流，拿到后也可调用 `Engine::Cancel(id)`。 |
| `Engine::CreateForTest` 的后端参数 | 传入 `std::unique_ptr<EngineCore>`，仅分词模式直接使用 TokenizerService，无需创建 Engine。 |
| 无参数的 `EngineCore::CreateForTest()`、手动触发故障的测试钩子和旧 fake | 测试链接 `inferx_test_core`，使用 `test::MakeCore()`。传入错误状态可让执行器失败，走引擎真实的终态与故障通知路径。 |

以上变更涉及 C++ 源码和对象布局，外部调用方需要重新编译。HTTP 路由与响应格式保持不变。

### Step 10 · 全量回归与文档同步

- [x] 从新的构建目录完成一次 Release 构建并运行全部测试。对照 Step 0 的注册清单和结果，明确列出跳过项与环境原因。
- [x] 固定模型、并发度和采样参数，重跑 Step 0 的性能场景。对比首 token 延迟、吞吐、显存和取消回收情况。对明显偏离重复运行波动范围的指标定位到具体提交。
- [x] 更新 [server_design.md](server_design.md) 与 [request_lifecycle.md](request_lifecycle.md) 的时序图、接口、线程归属、取消和关闭流程。检查 [design_review.md](design_review.md) 与 [pd_disaggregation_design.md](pd_disaggregation_design.md) 中的历史接口引用，区分旧设计记录与当前 API。
- [x] 添加一段不依赖 HTTP 的 C++ 调用示例并纳入编译测试。核对 public header、示例和文档中的 API 签名一致。

**验证记录**

- [C++ 示例](../examples/cpp/main.cc)直接调用 Engine。独立生成、输入错误和后端故障测试连续通过 20 次，真实 Qwen3-0.6B 生成成功。
- 新建 Release 目录运行全部 60 项测试，并对照 Step 0 版本复测失败项。详见[回归结果和性能分析](engine_refactor_results.md)。

**交付条件**：同一个 Engine 能被 HTTP 与纯 C++ 调用；构造 Request 只有一个生产路径；取消覆盖编码、等待、执行和背压阶段；旧 service 已移除；正常和故障停机均可收尾。

## 验证命令

在仓库根目录执行。沿用本机工具链，基线使用 build，最终验证时将 build_dir 改为未使用的目录。需要 nvcc 才会启用引擎目标。

```sh
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$HOME/.local/cuda-12.8/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.local/opt/cmake-sys/usr/lib/x86_64-linux-gnu:$HOME/.local/opt/jsoncpp-dev/usr/lib/x86_64-linux-gnu"
build_dir=build
cmake -S . -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$HOME/.local/cuda-12.8/bin/nvcc" \
  -DCUDAToolkit_ROOT="$HOME/.local/cuda-12.8" \
  -DCMAKE_PREFIX_PATH="$HOME/.local/opt/syslibs/usr;$HOME/.local/opt/jsoncpp-dev/usr"
ninja -C "$build_dir"
ctest --test-dir "$build_dir" -N
```

按步骤选择测试组。迁移测试名后同步更新筛选表达式，并核对实际执行数量。

```sh
# Step 1、3、9：队列、调度循环、输出、真实提交入口
ctest --test-dir "$build_dir" --output-on-failure --no-tests=error \
  -R '^(engine|request|command_queue|output_processor|engine_loop|engine_core|scheduler|scheduler_prefix|scheduler_preempt|scheduler_output|input_batch)_test$'

# Step 4–7：编码、解码、会话。新测试名在对应步骤注册
ctest --test-dir "$build_dir" --output-on-failure --no-tests=error \
  -R '^(session_types|hf_tokenizer|chat_template|stream_detokenizer|tokenizer_pool|encode_awaiter|engine_generation|engine_embedding|engine_example)_test$'

# Step 2、8：需要允许进程监听本机回环地址
ctest --test-dir "$build_dir" --output-on-failure --no-tests=error \
  -R '^(http_server|serve_app)_test$'

# Step 10：包括新注册的测试和 GPU 测试
ctest --test-dir "$build_dir" --output-on-failure --no-tests=error
```

## 提交与回退

| 合并点 | 可观察结果 | 回退方式 |
|---|---|---|
| Step 0–2 | 旧入口仍可用，取消和准入有回归测试 | 单独回退准入迁移，保留独立的取消修复 |
| Step 3–4 | 单一 Request，tokenizer 可独立链接 | 按逆序回退文件迁移与签名变更，接口和全部调用方一起还原 |
| Step 5–7 | 可不启动 HTTP 调用 Engine | 按 embedding、生成、装配的顺序撤回，保留已验证的底层改造 |
| Step 8 | HTTP 使用 Engine | 切回前一提交的路由与 ServeApp，重新跑 HTTP 和退出测试 |
| Step 9–10 | 旧接口清理完毕，文档与测试同步 | 如需恢复旧装配，先恢复兼容代码和测试，再回退路由切换 |

每次回退只撤销对应的重构提交，保留工作区其他修改。不要让同一线上请求同时提交到两套后端做比对，以免重复占用 GPU 或重复输出。

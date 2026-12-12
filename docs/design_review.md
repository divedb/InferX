# InferX 架构 Review 与重设计（2026-12-11）

> 本文保留重构前的评审记录。下文的 CompletionService、InferenceService、EngineCore stub 和 worker_main 描述历史实现。现在由 Engine::Generate 进入 EngineCore 的引擎线程。现行接口见 [Engine](../include/inferx/engine/engine.h) 和[请求生命周期](request_lifecycle.md)。

> 范围：`src/` + `include/` 全量通读（约 120 个文件）。聚焦请求生命周期：
> HttpServer / TokenizerPool / Scheduler / EngineCore(LLMEngine) / ModelRunner /
> Worker / attention backend / MoE backend / kernels。
> 结论先行：**分层本身是对的，问题在于"LLMEngine"从未被建成一个对象——
> 它的一半活在 HTTP 侧的 stub 里，另一半活在为多进程 IPC 设计的 worker 循环
> 里，两边契约不兼容，导致请求生命周期没有任何一条完整路径。**

---

## 1. 现状：两个从未接通的"半世界"

InferX 实际上存在两套互不相交的引擎：

### 世界 A：HTTP 服务世界（完整，但引擎是 stub）

```
coro_http HttpServer → routes → CompletionHttpHandler (OpenAI 协议解析)
  → CompletionService::StartSession (session 协程)
      → ServerState::Guard (准入)
      → TokenizerPool::EncodeAsync (chat template + encode)
      → EngineCore::Submit()   ← ★ engine_core.cc:20 "integration pending"
      → token pump → DecodeTokens → SSE
```

- `ServeApp::Create` 中 `EngineCore::Create` 被注释掉
  （`src/server/serve_app.cc:98-101`），completion/embedding 路由不注册。
- `EngineCore::Submit` 对每个请求走正常的 terminal 路径失败
  （`src/engine/engine_core.cc:33-62`，UnimplementedError）。
- `RequestStop` / `WaitStopped` / `Cancel` / `SetFailureHook` 全部是 TODO。

### 世界 B：引擎执行世界（能跑，但只被 CLI/测试驱动）

```
RunWorker (worker_main.cc, fork 出的进程) → Scheduler + ModelRunner(→Worker→NcclWorld)
  loop: TryReceive(5ms/1000ms 轮询 IPC) → Schedule() → ExecuteModel()
        → UpdateFromOutput() → 每 token 一条 IPC 消息 → PopFinished → kFinished
```

- `RunWorker`（`src/dist/worker_main.cc`）只被测试和 benchmark patch 引用，
  `apps/main.cc` 的 CLI 路径不经过它。
- `ServeApp` 注释说"未来用 worker_main 的循环当 engine 线程体"
  ——但这两个契约根本不兼容：
  - worker_main 是阻塞式 IPC 轮询循环（忙轮询 / 1s 长阻塞）；
  - 每 token 跨进程一次 mutex+condvar；
  - wire 协议（`dist/worker_ipc.h`）不携带采样参数（只 greedy）、
    `kMaxIpcPromptTokens = 512`；
  - `InferenceService::Submit` 要的是进程内异步提交 + 每请求事件流。

### 做得好的部分（重设计应保留）

| 组件 | 评价 |
| --- | --- |
| HTTP 三层分离 | handler=协议适配 / service=session 协程 / `TaskPoster` 作为唯一事件循环抽象，干净且框架无关 |
| `EventStream`/`RequestStream` | 天然可跨进程的 API，进程边界候选，背压钩子已预留 |
| attention 分层 | spec→runtime→backend registry→kernel→GroupMeta/CacheView，graph-ready、多 cache group、支持 recurrent，设计质量高 |
| Scheduler 策略 | vLLM-V1 式统一 token budget、块对齐 chunked prefill、recompute 抢占、prefix adoption / salt，策略正确 |
| 模型层 | `Forward`/`ComputeLogits`（仅 sample 行）分离、声明式 `ParamDecl` 分片加载 |
| TokenizerPool | 有界队列 + 单线程实例模型（Rust handle 每 worker 一份）被尊重 |
| HttpServer | drain / auth / body limit / 信号处理完整 |

---

## 2. 问题清单（按严重程度）

### P0（阻断 / 正确性）

**P0-1 整个生命周期从未闭环。**
没有任何一条路径让 HTTP 请求触达 GPU。EngineCore 没有 engine 线程、没有
id→`RequestStreamProducer` 注册表、没有 Submit/Cancel 的命令队列。
缺失的"engine integration"（`docs/server_design.md` §13 Step 5）不是粘合代码，
而是需要新建的核心对象。

**P0-2 每请求进度状态有 4 份拷贝，手工同步。**

| 拷贝 | 位置 |
| --- | --- |
| `Request::num_computed_tokens_` | scheduler（`include/inferx/engine/request.h`） |
| `InputBatch::num_computed_` | runner 镜像（`include/inferx/engine/input_batch.h`） |
| `LiveRequest::computed/emitted` | worker 控制侧（`src/dist/worker_main.cc:19-25`） |
| CacheManager 块表 | cache facade |

每步要在 `SchedulerOutput` diff、`UpdateFromOutput`、worker 循环三处分别打
补丁。请求生命周期状态机被打散在各层，靠约定而不是靠所有权维持一致——
这是"整个设计有问题"感觉的结构性根源。

**P0-3 worker_main 有一个活性死锁。**
`src/dist/worker_main.cc:105`：`if (plan->scheduled.empty()) continue;` 跳过了
底部的 `PopFinished` 循环。当最后一批请求在 `UpdateFromOutput` 里 finish 后：
`live` 非空 → `Schedule()` 返回空 → `continue` → 永远自旋，
**kFinished 永远发不出去**（`live` 只在 PopFinished 循环里 erase）。
未来 engine 循环必须"空步也要处理 finished 队列"。

**P0-4 多进程 IPC 的 TP 路径 world>1 时不成立。**
`WorkerPool::Launch` 给所有 rank 共享**同一对** channels
（`include/inferx/dist/worker_launch.h:44-47`）；`commands` 是消费者互斥队列，
多个 rank 各自 `TryReceive` 会**随机瓜分** generate 命令——各 rank 的
Scheduler 立刻失同步 → NCCL 死锁。它只在 world=1 时碰巧正确。外加：
wire 只有 greedy、prompt 上限 512、每 token 一条跨进程消息。

### P1（性能 / 吞吐根基）

**P1-5 同步灾难。**
- `RunStep` 结尾 `SynchronizeStream`（`src/engine/model_runner.cc:424`）——
  每步一次全设备同步，CPU 调度与 GPU 执行完全串行，零重叠；
- `FusedExperts::Forward → BuildExpertDispatch`（`include/inferx/ops/moe.h:46-48`）
  把 per-expert counts D2H——**每层每步一次前向中途同步**，Qwen3-MoE 28 层
  = 28 次/步。总路由行数 = tokens×topk 是静态已知的，per-expert 偏移可以
  留在设备上走 grouped GEMM。这是纯架构问题，不是实现问题。

**P1-6 `std::async` 每步每 rank 起一个线程**（`model_runner.cc:596`）——
每秒几百次线程创建；应为常驻 rank 线程。

**P1-7 轮询式引擎循环。** `worker_main.cc:73`：
`receive_ms = live.empty() ? 1000 : 5`——有请求时 5ms 忙轮询烧 CPU；空闲时
阻塞 1 秒，**空闲后新请求 TTFT 最坏 1s**。应 condvar / 命令队列唤醒。

**P1-8 无背压、无增量解码。**
- `EventStream` 无界 deque（`include/inferx/core/event_stream.h:49-51` 自述
  "events queue without bound"；`max_pending_tokens` 是文档 TODO）；
- `DecodeTokens` 批量非增量解码（`src/server/completion_service.cc:21-30`），
  多字节 UTF-8 会被切坏跨 delta（TODO 已记）；解码同步跑在连接 IO 线程上。

### P2（契约 / 卫生）

**P2-9 flash_dense 违反自己的 Kernel 契约。** `Kernel::Run` 声明
"hot path, no allocation, no locking"，但 `FlashDenseKernel` 有
`mutable ws_` 惰性分配 plan 张量 + `mutable host_qo_` host 缓冲
（`src/ops/attention/backends/flash_dense.cc:106-155`）——`RunArgs.workspace`
明明已传入却未使用。堵死 CUDA graph 复用，且非线程安全。

**P2-10 采样历史 O(n²) 拷贝。** `RunStep` 每步把每个请求完整 token 历史
拷进 `histories[i]`（`model_runner.cc:405-407`）只为构 penalty 元数据；
应直接引用 `InputBatch` 行或设备侧常驻。

**P2-11 `EngineCore::Submit` 在调用线程构造 engine `Request`**
（`engine_core.cc:38`）——违反"Request 只归 engine/scheduler 线程"的自有
契约；真正的翻译必须发生在 engine 线程上。

---

## 3. 现状 Request 生命周期（时序图）

### 3.1 HTTP 侧（今天走到 stub 就断了）

```mermaid
sequenceDiagram
    participant C as Client
    participant H as HttpServer/Handler<br/>(IO线程)
    participant S as CompletionService<br/>(session协程)
    participant T as TokenizerPool
    participant E as EngineCore(Stub)
    C->>H: POST /v1/chat/completions
    H->>H: parse JSON + sampling 校验
    H->>S: StartSession(CompletionRequest, poster)
    S->>S: Guard 准入(max_inflight)
    S->>T: co_await EncodeAsync(chat模板+编码)
    T-->>S: prompt_tokens
    S->>S: context-length 检查
    S->>E: Submit(GenerateRequest, poster)
    E-->>S: RequestStream
    E-->>S: terminal(kError: 未实现)  ★ 断点：HTTP 世界到此为止
    S-->>H: kTerminal(failure)
    H-->>C: 5xx / SSE error
```

### 3.2 引擎侧（只在 CLI/测试里活着）

```mermaid
sequenceDiagram
    participant G as 控制进程/测试
    participant W as RunWorker (每rank一进程)
    participant Sch as Scheduler
    participant R as ModelRunner/Worker
    participant K as Attention/MoE kernels
    participant GPU as GPU(stream)
    G->>W: kGenerate(prompt≤512, greedy, max_tokens)
    W->>Sch: AddRequest(Request)
    loop 每步 (TryReceive 5ms/1000ms 轮询)
        Sch->>Sch: Schedule() 准入/分块/抢占/Reserve KV<br/>拷贝块表进 SchedulerOutput
        Sch->>R: SchedulerOutput
        R->>R: InputBatch diff + Condense
        R->>R: 主机侧重建 ids/positions/…
        R->>GPU: H2D 上传
        R->>K: BeginStep(元数据 H2D)
        loop 每层
            K->>GPU: WritePagedKv + attention kernel
            K->>GPU: MoE: route → histogram
            GPU-->>R: ★ BuildExpertDispatch D2H counts(每层同步!)
            R->>GPU: 每 expert GEMM × E 次
        end
        R->>GPU: ComputeLogits(仅sample行) + Sample
        R->>R: SynchronizeStream ★ 全设备同步
        GPU-->>R: sampled tokens (D2H)
        R->>Sch: UpdateFromOutput(追加token/finish/释放KV)
        loop 每 token
            W->>G: IPC kToken ★ 每token一次跨进程锁
        end
        W->>W: PopFinished → kFinished
    end
    Note over W,G: ★ 若最后一步后无新请求:<br/>scheduled空→continue→PopFinished不可达→死锁
```

---

## 4. 重设计：一个引擎、一个线程、一个命令队列

### 4.1 目标架构

```
┌─ HttpServer (coro_http, IO线程池) ── 协议、鉴权、限流、drain ── 不变
├─ CompletionService session协程 ── 准入/编码/提交/增量解码泵 ── 补 StreamDetokenizer
├─ InferenceService (EngineCore) ═══ 唯一进程边界候选 ── 不变
│    └─ LLMEngine(新) = engine线程 + 命令队列(MPSC+condvar)
│         ├─ Scheduler ── 请求状态唯一所有者(删 LiveRequest)
│         ├─ ModelRunner(group) ── 常驻rank线程(删std::async)
│         └─ OutputProcessor ── id→RequestStreamProducer 注册表
├─ attention backend (spec/runtime/backend/kernel) ── 保留，修 Kernel 可变状态
├─ moe backend ── grouped GEMM + 设备侧偏移(删每层D2H同步)
└─ kernels (ops/cuda) ── Run 严格无分配；workspace 全走 RunArgs
```

### 4.2 关键决策

1. **EngineCore = 唯一的"LLMEngine"**：一个 engine 线程拥有 Scheduler +
   ModelRunner group + OutputProcessor。`Submit/Cancel/RequestStop` 全部变成
   投递到命令队列（互斥锁+condvar，或 lock-free MPSC）；engine 线程在步骤
   边界和非空队列上被唤醒——消灭 5ms/1000ms 轮询。`GenerateRequest`
   （不可变）过队列，`Request` 在 engine 线程上构造（修 P2-11）。
2. **状态所有权单一化**：进度真相只在 Scheduler 的 `Request`；
   `InputBatch` 是 runner 侧镜像（由 SchedulerOutput diff 驱动，现状已如此）；
   块表只在 CacheManager（已如此）；**LiveRequest 删除**，由
   OutputProcessor 顶替。4 份拷贝 → 1 真相 + 2 个声明式镜像。
3. **多进程 IPC 路径降级为可选隔离模式**（单节点 serving 默认进程内 TP）。
   若保留：每 rank 独立 channel 对、wire 带完整 SamplingParams + 变长
   prompt、token 按批上报。否则直接删——两条 TP 栈并存只制造分叉。
4. **空步也走 OutputProcessor**（按构造消灭 P0-3 死锁）：循环骨架是
   `drain commands → Schedule → if(!empty) Execute → UpdateFromOutput →
   ALWAYS: pump tokens + finished`。
5. **背压**：每请求 `max_pending_tokens`（EventStream 早已预留钩子），超限
   暂停调度该请求（credit 式），消费端 drain 后恢复；session 协程换增量
   `StreamDetokenizer`（byte-pending 跨 delta，UTF-8 不再截断）。
6. **MoE 去 host 同步**：设备侧 histogram + grouped GEMM（offsets 留设备），
   host 只需要静态已知的 `total = tokens×topk`；现 host 循环保留为
   fallback/参考后端。
7. **Kernel 契约兑现**：flash_dense 的 plan/host scratch 迁到
   `RunArgs.workspace`（本来就有），`Run` 恢复真正 const/无分配——这也是
   CUDA graph 的前置条件。
8. **TP 执行**：常驻 rank 线程 + 步间 barrier；driver rank 采样后
   `ApplyAcceptedTokens` 广播（逻辑已对，只换执行载体）。
9. **重叠执行路线图**（分阶段，别一步到位）：
   ① 去掉前向中途同步（MoE）→ ② 全 `SynchronizeStream` 换成 pinned staging
   buffer + event 同步只等 sample 的 D2H → ③ step N 执行时 engine 线程规划
   N+1（元数据双缓冲）→ ④ decode-only 均匀步 CUDA graph
   （`uniform_query_len` 字段已预留）。

### 4.3 目标 Request 生命周期时序图

```mermaid
sequenceDiagram
    participant C as Client
    participant H as HttpHandler(IO线程)
    participant S as Session协程
    participant T as TokenizerPool
    participant E as LLMEngine(engine线程)
    participant Sch as Scheduler
    participant R as ModelRunner(常驻rank线程)
    participant K as attn/moe kernels
    participant O as OutputProcessor

    C->>H: POST /v1/chat/completions (stream)
    H->>S: StartSession(poster)
    S->>S: Guard 准入
    S->>T: EncodeAsync(模板+编码)
    T-->>S: prompt_tokens
    S->>E: Submit(GenerateRequest, poster)
    E->>E: 命令队列入队, 唤醒engine线程
    E-->>S: RequestStream(pull端)
    E->>O: 注册 producer[id] (engine线程上构造Request)
    O-->>S: kStarted
    S-->>C: SSE headers (200, chunked)

    Note over E,K: engine 循环 (condvar 驱动, 无轮询)
    E->>E: drain commands (Submit/Cancel/Stop)
    E->>Sch: AddRequest → waiting
    E->>Sch: Schedule() (准入/分块/抢占/prefix adopt)
    Sch->>E: SchedulerOutput(快照)
    E->>R: ExecuteModel(output) (常驻rank线程并行)
    R->>R: InputBatch diff + Condense
    R->>K: BeginStep(H2D元数据) → 每层 attention
    K->>K: MoE: 设备侧 dispatch + grouped GEMM ★无D2H同步
    R->>K: ComputeLogits(sample行) + Sample
    R->>R: event同步等sample D2H ★不全流同步
    R->>E: ModelRunnerOutput(samples)
    E->>Sch: UpdateFromOutput(追加token/停机判定/释放KV)
    E->>O: 每请求: 新token批 + finished
    O-->>S: StreamEvent(tokens=[t]) (poster.resume到IO环)
    S->>S: 增量StreamDetokenizer
    S-->>C: data: {"delta": "…"}

    Note over E,O: 重复直到 EOS / max_tokens / Cancel
    O-->>S: StreamEvent(terminal: reason, usage)
    S-->>C: finish帧 + usage + [DONE]
    Note over C,S: 客户端断开→EventStream析构→Cancel→<br/>命令队列→AbortRequests→terminal(kAborted)
```

### 4.4 Engine 循环骨架（伪代码）

```cpp
// LLMEngine::ThreadMain —— 唯一的 engine 线程
for (;;) {
  WaitForCommandsOrSteps();              // condvar，无轮询
  DrainCommands();                       // Submit/Cancel/Stop → scheduler
  StatusOr<SchedulerOutput> plan = scheduler_.Schedule();
  if (!plan.ok()) { FireFailureHook(plan.status()); break; }
  if (!plan->scheduled.empty()) {
    auto result = runner_->ExecuteModel(*plan);      // 常驻 rank 线程
    if (!result.ok()) { FireFailureHook(result.status()); break; }
    scheduler_.UpdateFromOutput(*plan, *result);
  }
  // ★ 空步也要走：按构造消灭 P0-3 死锁
  PumpOutputs();   // 新 token 批 → producers[id].Push(tokens)
                   // PopFinished → terminal(reason/usage) → 注销 producer
}
```

---

## 5. 落地路线图：Step-by-Step 实施计划

### 5.0 总览

| 步骤 | 内容 | 解决 | 规模 |
| --- | --- | --- | --- |
| 0 | 基线验证与提交：构建 + 全量 ctest + 失败定性 | 护栏 | ~0 行 |
| 1 | EngineCore 真身：engine 线程 + 命令队列 + OutputProcessor | P0-1 | ~600 行新代码 |
| 2 | 删除多进程 IPC worker 路径 | P0-2 / P0-3 / P0-4 | −738 行 |
| 3 | MoE 设备侧 dispatch + grouped GEMM（已完成） | P1-5（前半） | ~420 行 |
| 4 | 常驻 rank 线程 + event 采样回读 + 去 O(n²) 拷贝（已完成） | P1-5（后半）/ P1-6 / P2-10 | ~350 行 |
| 5 | StreamDetokenizer + max_pending_tokens 背压 | P1-8 | ~250 行 |
| 6 | Kernel workspace 契约 + CUDA graph（decode-only） | P2-9 | ~350 行 |

依赖顺序：

```mermaid
graph LR
    S0[Step0 基线与提交] --> S1[Step1 EngineCore真身]
    S1 --> S2[Step2 删除IPC]
    S1 --> S3[Step3 MoE设备侧]
    S1 --> S4[Step4 rank线程+event回读]
    S3 --> S6[Step6 CUDA graph]
    S4 --> S6
    S1 --> S5[Step5 增量解码+背压]
```

每步 DoD（Definition of Done）：构建零警告、既有 `ctest` 全绿、
本步新增测试落地、`docs/server_design.md` §13 对应条目勾掉。

---

### 5.1 Step 0 — 基线验证与提交（已完成 2026-12-11）

**目标**：动第一行引擎代码之前建立可验证基线——否则后续每步的
DoD（"既有 ctest 全绿"）无从判定。

**内容**：

1. 增量构建（AGENTS.md 环境变量）；
2. 全量 `ctest -j8`；
3. 失败用例逐一定性（bug / 功能缺口 / 环境缺数据），立案不改；
4. 提交本文档。

**实际基线**（RTX 4080 / WSL2，基点 commit `78cfd70`）：

| 项 | 结果 |
| --- | --- |
| `ninja -C build`（增量） | ✅ exit 0，无重新编译 |
| `ctest -j8` | **45 / 49 通过（92%）**，总耗时 17.1s |

失败定性（4 个，均为既有问题，与本文档无关）：

| 测试 | 定性 | 详情 |
| --- | --- | --- |
| `device_config_test.RejectsInvalidIds` | **真实 bug** | `ParseDeviceSpec("cuda", {128})` 应拒绝（CUDA 序号 int8 上限 127）却返回 OK；范围检查只在 `ModelRunner::Create`（`model_runner.cc:496`）存在，parse 层缺失 |
| `describe_params_test.KvReplicateWhenTpExceedsHeads` | **功能缺口** | kv heads(2) < tp(4) 时应复制 KV 头，现报 `INVALID_ARGUMENT: kv heads (2) must divide tensor-parallel size 4`——KV 复制未实现（vLLM 的 replication 语义） |
| `model_test` | **环境缺数据** | `models/Qwen3-0.6B` 权重目录不在本机（`tests/testdata/qwen3_0_6b/` 的 token 轨迹存在） |
| `tensor_parallel_test` | **环境缺数据** | 同上 |

**护栏约定**：后续每步的"既有 ctest 全绿"= 基线 45 个通过用例不回退、
上述 4 个已立案失败不新增同类；新失败必须当步修复或回退。

---

### 5.2 Step 1 — EngineCore 真身（打通 HTTP→GPU，已完成 2026-12-11）

**解决**：P0-1（唯一 P0 级工作），顺带修 P2-11。

**新建**：

- `include/inferx/engine/command_queue.h` — `EngineCommandQueue`：
  - MPSC（`absl::Mutex` + `CondVar`），命令变体
    `Submit{GenerateRequest, RequestStreamProducer}` / `Cancel{RequestId}` / `Stop{}`；
  - `Status Push(EngineCommand)`（队列满 → 同步 `ResourceExhausted`，HTTP 侧映 503）；
  - `void WaitForWork(pred)`（谓词含 `stop || !queue.empty() || scheduler.HasRequests()`，
    否则活请求在跑时线程睡死）；
  - `void DrainTo(callback)`（engine 线程批量消费）。
- `src/engine/output_processor.h` / `.cc` — `OutputProcessor`：
  - `absl::flat_hash_map<RequestId, RequestStreamProducer> producers_`；
  - `Register(id, producer)` / `Forget(id)`；
  - `PumpTokens(const ModelRunnerOutput&)`：`samples[i].token_ids` 非空 →
    `Push(StreamEvent{tokens})`。无需再判 prompt 是否算完——
    `ModelRunnerOutput` 只在序列完成时携带 token
    （`model_runner.cc:433`），比 worker_main 的 LiveRequest 手工对账简单；
  - `Finish(const Request&)`：terminal 事件（reason /
    `NumPromptTokens()` / `NumOutputTokens()`）→ Push + 注销；
  - `FailAll(Status)`：engine 致命错误时给所有活请求发 kError 终结
    ——HTTP 侧才能给出干净 5xx 而不是挂死。

**修改**：

- `src/engine/engine_core.cc`：`Create()` 组装
  `ModelRunner::Create → Scheduler(config, eos, *runner->Attention()) →
  OutputProcessor → std::thread(ThreadMain)`；`Submit()` 变为
  构造 producer + `MakeStream` + `queue_.Push`（**Request 的构造移到
  engine 线程**，修 P2-11）；`Cancel()` 入队；`RequestStop/WaitStopped`
  置 stop + 唤醒 + join。
- `src/engine/CMakeLists.txt`：SRCS 加 `output_processor.cc`。
- `src/server/serve_app.cc`：恢复 98–101 行被注释的 `EngineCore::Create`。

**ThreadMain 骨架**：

```cpp
for (;;) {
  queue_.WaitForWork([&] { return stop_ || !queue_.empty() || scheduler_.HasRequests(); });
  queue_.DrainTo([&](EngineCommand& c) {   // Submit→AddRequest+Register;
  });                                     // Cancel→AbortRequests; Stop→return
  auto plan = scheduler_.Schedule();
  if (!plan.ok()) { FireFailure(plan.status()); break; }
  if (!plan->scheduled.empty()) {
    auto result = runner_->ExecuteModel(*plan);
    if (!result.ok()) { FireFailure(result.status()); break; }
    scheduler_.UpdateFromOutput(*plan, *result);
    outputs_.PumpTokens(*result);
  }
  while (auto finished = scheduler_.PopFinished())   // ★ 空步也执行
    outputs_.Finish(*finished);                      //  （P0-3 按构造消灭）
}
outputs_.FailAll(fatal_status);   // 异常退出兜底
```

**细节坑**：

- 事件从 engine 线程 Push；`EventStream::Push` 线程安全 + poster 回 IO
  环，无需额外锁；
- 队列上限复用 `SchedulerConfig.queue_capacity`，与
  `Scheduler::AddRequest` 的拒绝语义一致（两层都映 503）；
- 请求在 engine 线程上构造（`GenerateRequest` 不可变过队列）。

**验证**：

- 重写 `tests/server/engine_core_test.cc`（真实 EngineCore + 小模型 GPU）：
  Submit→token 批→terminal 顺序；Cancel→kAborted；队列满→同步
  ResourceExhausted；失败钩子→FailAll 后每个流收到 kError；
- 新增 `tests/unit/engine/command_queue_test.cc`（阻塞唤醒 / 满拒 / Stop）、
  `tests/unit/engine/output_processor_test.cc`（注册/遗忘、事件形状）；
- `tests/server/serve_app_test.cc`：塞真 EngineCore，completion 路由 200。

**实施结果（2026-12-11，已完成）**：

| 项 | 结果 |
| --- | --- |
| 新增 | `command_queue.h`、`engine_loop.h/.cc`、`output_processor.h/.cc` + 3 个测试文件 |
| 修改 | `engine_core.h/.cc`（Impl + 真线程，stub 路径保留为 CreateForTest）、`serve_app.cc`（接线）、`request_queue.h/.cc`、`scheduler.cc`、`embedding_service.cc`、CMake×2 |
| 构建 | ✅ 零错误 |
| 测试 | **48 / 52 通过**（基线 45/49 + 3 个新测试全绿；失败集合与基线完全一致：4 个已立案问题零新增） |

与计划的偏差（记录在案）：

- **计划外修复了一个预存 P0 级 bug**：`Scheduler::AbortRequests` 的
  waiting 路径只 `Erase` 就 `continue`——请求凭空消失、terminal 永不
  送达（消费者挂死）。`RequestQueue::Erase` 改为返回被移除的
  Request，AbortRequests 将其正常 finish（kAborted）入 finished 队列。
  由 `EngineLoopTest.CancelBeforeExecutionFinishesAborted` 抓出，
  `SchedulerTest.AbortWaitingRequestFinishesIt` 固化回归；
- **空步执行规则升级**：不只 `!scheduled.empty()`，而是
  `!plan->IsEmpty()` 就执行——只带 finished/preempted 通知的步也必须
  到达 runner（`RunStep` 的 diff 处理先于 empty 检查），否则
  InputBatch 行永久滞留（worker_main 同型缺陷）；
- **GPU 模型级集成测试顺延**（本机无 `models/Qwen3-0.6B` 权重）：
  循环逻辑由 CPU 侧覆盖——`StepExecutor` 缝 + 真实 Scheduler + 真实
  CPU attention runtime（reference backend，scheduler_test 同款夹具）；
  `EngineCore::Create` 的模型装配路径与 worker_main 逐字一致，由
  model_test（有权重时）覆盖；
- **stub 保留**：`CreateForTest` 语义不变（同步 kError terminal），
  serve_app 测试零改动；`engine_core_test` 的
  `CreateReportsPendingIntegration` 更名为 `CreateRejectsMissingModel`
  （Create 已实现，空配置在模型解析处 INVALID_ARGUMENT）；
- **embedding 诚实化**：真实引擎下 `/v1/embeddings` 提交
  `max_tokens=1` 限定浪费，terminal 无向量时失败为
  UnimplementedError（200+空向量的静默错误输出是接线引入的回归，
  必须杜绝）；
- 停止语义收口：drain 到 Stop 同时 `queue_.RequestStop()`（幂等），
  后续 Push 一律 FailedPrecondition——Submit 与停机的竞态在队列锁下
  严密闭合；Run() 退出路径对排队中 Submit 与存活流全部 FailAll。

---

### 5.3 Step 2 — 删除多进程 IPC worker 路径（已完成 2026-12-11）

**解决**：P0-2 / P0-3 / P0-4（三者随代码删除一并消失）。

**决策**：原计划二选一（A 降级为单卡隔离模式 / B 补齐多进程
TP）。实施时依赖核查显示 IPC 三件套（`worker_ipc` / `worker_launch` /
`worker_main`）**没有任何活代码调用者**——没有 CLI 子命令、没有测试、
没有 app，唯一引用是一个不参与编译的历史 benchmark patch；其引擎
循环职责已被 Step 1 的 `EngineLoop` + `OutputProcessor` 取代（并带着
P0-3 死锁与 P0-4 命令瓜分缺陷）。因此选择了比 A 更激进的方案：
**直接删除**。

**删除范围**：

```
include/inferx/dist/worker_ipc.h      src/dist/worker_ipc.cc
include/inferx/dist/worker_launch.h   src/dist/worker_launch.cc
include/inferx/dist/worker_main.h     src/dist/worker_main.cc
src/dist/CMakeLists.txt 的 inferx::dist target
```

**链接清理**：`comm_test` 的 DEPS `inferx::dist → inferx::comm`
（其实际测试对象）；`tensor_parallel_test` 移除 `inferx::dist`
（`loopback_comm` 经 `inferx::engine` 传递依赖可达）。

**保留**（TP 数据面，与 IPC 无关，勿混淆）：`comm` 库
（`loopback_comm` / `nccl_comm`）、`topology`、`shard`、
`parallel_context`——被 `ModelRunner`/`NcclWorld` 与模型层真实使用。

**验证**：全量 `ctest -j8`——**48 / 52 通过**，失败集合与 Step 0 基线
完全一致（4 个已立案问题），零新增失败。

**计划外修复（测试基建）**：删除改变了 ctest 并行调度时序，暴露出一个
既有隐患——单 GPU 上多个 GPU 测试并行争抢（`sampling_test` 在 `-j8`
下与 `qwen3_forward_test` 等撞车，单独跑稳定全绿；它其实是用 GPU 的
测试却没带 GPU 标志）。修复：`inferx_add_test` 的 `GPU` 选项现在同时
设置 CTest `RESOURCE_LOCK gpu`（GPU 测试彼此串行，CPU 测试保持并行），
并给 `sampling_test` 补上缺失的 `GPU` 标志。

**未丢失的能力**：进程隔离/跨节点需求本就应走
`InferenceService`/`RequestStream` 的进程边界（HTTP 层只见接口），
届时用真 RPC 重建，而非这个单节点 shm 队列（其 wire 协议——
greedy-only、512 token 上限、每 token 一条消息——反正等于重写）。

**状态收口**：P0-2 的第 4 份状态拷贝（`LiveRequest`）随代码消失，
请求进度状态回到目标形态——Scheduler 的 `Request` 唯一真相 +
`InputBatch` / CacheManager 两个声明式镜像（§4.2 决策 2 达成）。

---

### 5.4 Step 3 — MoE 设备侧 dispatch + grouped GEMM（已完成 2026-12-11）

**解决**：P1-5 前半（每层每步一次 D2H 同步）。

**修改**：

- `include/inferx/ops/moe.h`：新增 `BuildExpertDispatchDevice(...)` ——
  histogram + exclusive-scan 全设备侧，offsets/counts 不回 host；
- `src/ops/cuda/moe.cu`：实现 scan kernel；GEMM 桥接优先评估 vendored
  flashinfer（pin `0104536`）的 trtllm batched/grouped GEMM 接口，
  不可用则 CUTLASS grouped GEMM（flashinfer `3rdparty/` 已带
  cutlass `b46b16d`）；
- `src/models/layers/fused_moe.cc`：`Forward` 增加 dispatch 模式
  （kHost 现状=参考实现 / kDevice 设备侧），开关挂 `ExecutionConfig`；
  kDevice 路径缓冲静态定容——`total = tokens × topk` 是静态已知的；
- host 循环保留为 fallback + parity 基准。

**验证**：

- 新增 `tests/unit/ops/moe_dispatch_parity_test.cc`（GPU）：同一 routed
  输入下 host/device 两路逐 token 比对（bf16 容差）；
- Qwen3-MoE 小模型输出回归（`tests/integration/models/model_test.cc` 既有）。

**实施结果（2026-12-11，已完成）**：

| 项 | 结果 |
| --- | --- |
| 新增/修改 | `moe.h`（ops 层 + cuda 层）+ `moe.cc` / `moe.cu`（设备 scan、描述符构建 kernel、CUTLASS grouped GEMM）+ `fused_moe.cc`（双路径 Forward）+ `fused_moe_parity_test.cc` |
| 构建 | ✅ 零错误（单架构 sm_89） |
| 测试 | `fused_moe_parity_test` 2/2：**设备路径 = host 参考循环 = fp32 CPU 参考**（均匀 + 倾斜路由、m=0 空专家、负权重）；dispatch offsets 两路**逐位一致** |
| 全量回归 | **49 / 53**（基线 +1 新测试；失败集合仍为 4 个已立案问题，零新增） |

路径效果：RouteTokens → dispatch → grouped GEMM → 激活 → grouped GEMM →
scatter 全程**零 host 往返**——原来每层每步一次的 counts D2H +
`SynchronizeStream` 只存在于 fallback 路径。激活改为整块一次调用
（[total, 2I] 逐行元素运算），scatter-add 从每 expert 一次合并为整段一次。

与计划的偏差（记录在案）：

- **GEMM 桥接的选型**：计划优先 flashinfer 的 SegmentGEMM 包装，但
  vendored cutlass 子集缺 `cutlass/util/`（其 `cutlass_utils.cuh` 依赖
  `util/command_line.h`）→ **直接 launch CUTLASS Ampere
  `GemmGrouped`**（与 flashinfer 同配置：128×128×32 tile、2 stages——
  sm_89 的 100 KiB/SM smem 低于 4-stage 阈值；threadblock 数 = 2×SM）。
  `cublasGemmGroupedBatchedEx` 评估后排除：其 m/n/k/ld 数组在
  **host 侧**，D2H 同步会原样保留；
- **开关**：计划挂 `ExecutionConfig`，但该配置未穿透到模型层
  （Forward 链路无此参数），按 `INFERX_EXPERIMENTAL_DECODE_LINEAR`
  先例改为环境变量 `INFERX_MOE_DEVICE_DISPATCH`（默认开启，`=0`
  回退参考路径），每次调用读取；k/n 非 8 整除时自动回退
  （tensor-op 对齐约束）；
- **测试位置**：parity 测试落在 `tests/unit/models/`
  （`fused_moe_parity_test.cc`，FusedExperts 所在层）而非计划的
  `tests/unit/ops/`——覆盖 dispatch 原语 + 专家库数值两端；
  Qwen3-MoE 小模型回归因本机无权重顺延（同 Step 1 记录）。

---

### 5.5 Step 4 — 常驻 rank 线程 + event 采样回读（已完成 2026-12-11）

**解决**：P1-5 后半 / P1-6 / P2-10。

**新建**：`src/engine/rank_executor.h/.cc` — 每 rank 一个常驻线程 +
任务槽 + condvar；析构 join。

**修改**（均在 `src/engine/model_runner.cc`）：

- `ExecuteGroup`（:585-629）：`std::async` → `RankExecutor` 分发，
  消灭每步每 rank 一次线程创建；
- `RunStep` 尾部 `SynchronizeStream`（:424）→ pinned host staging
  （sampled 缓冲，每 rank 一份，双缓冲轮换）+ record event +
  `SynchronizeEvent`——只等采样回读，不等整流。API 已存在
  （`device_runtime.h:281`）；
- 去掉每步全量历史拷贝（:405-407）：
  `SamplingMetadata::PerRequest::history` 直接指向
  `InputBatch::TokensAt(row)` 的 span（生命周期 = 步内；行内容只在步后
  追加，安全）。

**验证**：`tests/integration/models/tensor_parallel_test.cc` 既有 TP 回归 +
单卡 `model_test.cc`；新增 `tests/unit/engine/rank_executor_test.cc`。

**实施结果（2026-12-11，已完成）**：

| 项 | 结果 |
| --- | --- |
| 新增 | `src/engine/rank_executor.h/.cc`（常驻线程 + `absl::Mutex::Await` 停泊）+ `tests/unit/engine/rank_executor_test.cc`（5 用例：顺序往返/独立线程/异常恢复/错误传播/析构 join） |
| 修改 | `model_runner.h/.cc`（`peer_executors_`、pinned staging + event、去 O(n²) 历史拷贝、自定义析构）、`sampling_metadata.h`（`history` 指针→span）、`sampling_test.cc`（聚合初始化适配） |
| 构建 | ✅ 零错误 |
| 测试 | `rank_executor_test` 5/5；**`qwen3_forward_test` 通过**——真实 GPU 模型金标轨迹验证了新的 event 回读路径与 span 历史的数值正确性；`sampling_test` 验证 span API |
| 全量回归 | **50 / 54**（基线 +1 新测试；失败集合仍为 4 个已立案问题，零新增） |

具体改动：

- **`ExecuteGroup`**：`std::async` per-step（每 rank 每步一次线程创建/销毁）
  → `RankExecutor` 常驻线程（`CreateGroup` 初始化后创建，声明序保证
  先于 `workers_` 析构——线程借用的 Worker 仍存活）；组屏障语义
  （Submit→Wait 严格交替）不变；
- **`RunStep` 采样回读**：driver rank 走 pinned staging（
  `AllocatePinnedHost`，异步拷贝为真异步）+ copy 后 `RecordEvent` +
  `SynchronizeEvent`——host 只等回读事件，**流保持可入队状态**
  （P1-5 后半 + 步重叠的挂钩）；TP peer rank 无采样输出，保留
  full-stream sync（故障在下一个 collective 前显形）；
- **采样历史**：`PerRequest::history` 从
  `const std::vector<int32_t>*` 改为 `absl::Span<const int32_t>`，
  `RunStep` 直接借用 `InputBatch` 行（行只在步间增长），删除每步
  每请求整序列拷贝（生成期 O(n²) → O(1)），P2-10 解决；
- `ModelRunner` 析构：retire 流 → 释放 pinned（新增真实析构体）。

与计划的偏差（记录在案）：

- **双缓冲顺延**：步骤循环仍串行（engine 线程等 event 后才入队下一
  步），单 pinned 缓冲即正确；双缓冲在步重叠（§4.2 决策 9 的 ③/④
  阶段）落地时才有意义；
- TP 多 rank 集成测试（`tensor_parallel_test` 走真实
  `ExecuteGroup`→`RankExecutor` 路径）因本机无权重无法执行（已立案），
  `RankExecutor` 单测 + `qwen3_forward_test`（单卡 driver 路径）覆盖了
  本次改动可验证的全部面。

---

### 5.6 Step 5 — StreamDetokenizer + max_pending_tokens 背压（已完成 2026-12-11）

**解决**：P1-8。

**实施结果（2026-12-11，已完成）**：

| 项 | 结果 |
| --- | --- |
| 新增 | `src/server/stream_detokenizer.h/.cc` + `tests/server/stream_detokenizer_test.cc`（7 用例：直通 / 3 字节与 4 字节跨批切分 / 前缀先行尾部留存 / delta+flush 拼接完整性 / malformed 直通 / flush 幂等） |
| 修改 | `completion_service.cc`（session 协程帧持有 `StreamDetokenizer`，终止时 `Flush()` 尾部字节作为最后一个 kTextDelta 发出）、`event_stream.h`（`pending` 原子计数 + 一次性 drain hook）、`scheduler_config.h`（`max_pending_tokens=512`，≤0 关闭）、`command_queue.h`（`ResumeCommand`）、`request.h`/`request_queue.h`/`scheduler.h/.cc`（`paused_` 让位、`Find`/`SetPaused`/`IsPaused`/`HasSchedulableRequests`）、`output_processor.h/.cc`（`PendingTokens`/`ArmDrain`）、`engine_loop.h/.cc`（`ApplyBackpressure`、Resume 处理、all-paused 时阻塞等待） |
| 构建 | ✅ 零错误 |
| 测试 | `stream_detokenizer_test` 7/7；`engine_loop_test` 13/13（新增 2 用例：暂停→drain→恢复全链路、cap≤0 关闭路径） |

具体改动：

- **`StreamDetokenizer`**：`Feed(std::span<const TokenId>) → std::string`，
  内部 `pending_` 保留尾部不完整 UTF-8 字节序列（最长 3 个 continuation
  字节），只发完整前缀；`Flush()` 在流终止时原样放出残留字节；
  `skip_special_tokens=true`。旧 `DecodeTokens` helper 删除；
- **背压信号**：`EventStream::State::pending` 按 `PendingWeight` 计数——
  带 `.tokens` 成员的事件计 token 数、其余计 1；`Push` 加、消费端
  `await_resume` 减，减后 `< drain_below` 且 armed 时触发一次性
  drain hook（锁外、消费端线程上执行）；
- **暂停协议**：`ApplyBackpressure` 在 `PumpTokens` 后检查每请求
  `PendingTokens > max_pending_tokens_` → `Scheduler::SetPaused` +
  `ArmDrain(cap/2, hook)`；hook 向命令队列推 `ResumeCommand`（
  control-class，不受 submit 上限约束）；`DrainCommands` 恢复；
- **暂停语义**：`Schedule()` 在 running_ 循环中跳过 paused 请求——纯
  让位（suspension），KV 块与水印保留，恢复后原样续跑；
- **休眠谓词**：`Run()` 的 `WaitUntilReady` 用
  `HasSchedulableRequests()`（waiting 非空或 running 有未暂停者）——
  全暂停时引擎阻塞等 Resume 命令，不空转。

与计划的偏差（记录在案）：

- **暂停覆盖 waiting 队列**：`SetPaused`/`FindRequest` 跨
  running+waiting 查找——paused 请求被 preempt 回 waiting 后仍保持
  paused 状态直到消费端 drain；
- `detokenizer_test.cc` 是孤儿文件（未进 CMake、目标是重写前的
  `IncrementalDetokenizer`）——`stream_detokenizer_test.cc` 为全新文件，
  旧文件留待后续清理。

---

### 5.7 Step 6 — Kernel workspace 契约 + CUDA graph 前置（已完成 2026-12-11）

**解决**：P2-9（并解锁 graph capture）。

**实施结果（2026-12-11，已完成）**：

| 项 | 结果 |
| --- | --- |
| 新增 | `tests/unit/engine/model_runner_graph_gpu_test.cc`（capture on/off 逐行 argmax + drift 比对，3 请求 pad 到 bs=4 覆盖 kNullBlockId 路径）；共享夹具 `tests/unit/models/synthetic_qwen3.h`（从 `qwen3_forward_test.cc` 抽出） |
| 修改 | `flash_dense.cc`（删 `ws_`/`host_qo_*`，Run 严格 const/no-alloc）、`runtime.h/.cc`（组级 `plan_ws_` + `BeginStep` 调 `BeginAttentionStep` + `SupportsUniformDecode`）、`metadata.h`（`StepContext::plan_ws`）、`flash_attention.h/.cc`（`BeginAttentionStep`/`PagedAttention` 签名带 plan workspace）、`model_runner.h/.cc`（`DecodeGraph` 阶梯捕获 + `PickGraph` + `RunStep` replay 分支） |
| 构建 | ✅ 零错误 |
| 测试 | `model_runner_graph_gpu_test` 1/1（7 步 × 3 行 logits 一致）；`attention_flash_gpu_test` 6/6、`qwen3_forward_test` 3/3 回归全绿 |

具体改动：

- **plan workspace 上移 `AttentionRuntime`**（与计划的偏差，记录在案）：
  plan buffer 不挂 kernel 而挂 runtime——`plan_ws_[g]` 每组一份
  （`[3*max_tokens+1]`，Create 时预分配），`BeginStep` 每组调一次
  `ops::BeginAttentionStep`（kv_indptr + last_page_len + 尺寸），
  kernel 经 `RunArgs::plan_ws`/`StepContext::PlanWs(g)` 取用。
  kernel 因此完全无状态（`mutable host_qo_` scratch 删除，qo 形状取
  `BatchDesc`），`Run` 严格 const/no-alloc；
- **graph 能力声明**：`flash_dense` 的 `graph` 支持级升至
  `kUniformDecode`（builder 经 `MakeCommonBuilder(kUniformDecode)`）；
  `SupportsUniformDecode()` 聚合各组 builder 判定；
- **CaptureGraphs**：ladder = 2 的幂至 `max_num_seqs_`（顶端补
  `max_num_seqs_` 本身）；`CaptureDecodeGraph(bs)` 构造合成
  uniform-decode BatchDesc（query_len=1、seq_len=1、
  block_ids 全 `kNullBlockId` sink 页），`BeginStep` 后在
  `BeginCapture(kThreadLocal)`/`EndCaptureAndInstantiate` 间录
  `Forward + ComputeLogits`；每个阶梯持有持久 `token_ids`/`positions`/
  `sample_rows`（恒等 0..bs-1）/`logits` 张量 + `OwnedGraphExec`；
- **replay**：`PickGraph` 选最小 ≥ num_reqs 的阶梯（纯 decode 步才进）；
  `RunStep` replay 分支把 ids/positions/seq_lens 与各组块表 pad 到
  graph 尺寸（pad 页 = `kNullBlockId`），H2D 刷持久输入张量后
  `LaunchGraph`，返回 `logits.Slice(0, num_reqs)`；eager 路径原样保留
  为兜底；
- **顺手修掉的真实 bug**：`capture_logits_` 的 D2D snapshot 原走
  `Memory().Copy`（默认流阻塞 `cudaMemcpy`）——`stream_` 是
  `cudaStreamNonBlocking`，阻塞拷贝不等 stream 上的 `LaunchGraph`，
  快照读到的是上一步 logits。parity 测试首轮即捕获（graph 值落后
  eager 一步、位级吻合），改为 `CopyAsync(..., stream_)` 流序化。

与计划的偏差（记录在案）：

- 计划说 plan 预分配放 `CreateKernel`；实施把它放在
  `AttentionRuntime::plan_ws_`——plan 是组级资源（一组可能多层），
  且 step-open 语义本来就是"每步每组一次"，runtime 持有后 kernel
  保持纯无状态；
- `desc.positions` 字段补充进 `BatchDesc`（replay 分支供 KV 写位置
  使用），`fill_common` 已能从 seq_lens/query_lens 推导，不强制。

---

### 5.8 明确不做（防走偏）

- 不在 Step 3/4 完成前尝试 step N/N+1 流水线（元数据双缓冲）——
  前向中途同步没拆掉前，流水线只是把等待换个位置；
- 不在 Step 6 之前碰 CUDA graph——Kernel 可变状态不清理，capture 必炸；
- 不做多进程 TP 优化（除非明确选 5.3-B）——单节点进程内 TP 是默认；
- spec decode / n>1 / stop strings 等功能扩展排在背压（Step 5）之后。

---

## 6. 结论

分层（HttpServer / Tokenizer / LLMEngine / attention / moe / kernel）本身是
对的；各组件内部质量大多不错。问题在**组合**：

- 请求生命周期没有任何一条完整路径——HTTP 世界终于 stub，引擎世界始于
  为多进程 IPC 设计的 worker 循环，契约不兼容；
- 每请求进度状态 4 份拷贝、3 处手工同步；
- 引擎循环是轮询式、每步全同步、每 MoE 层一次 D2H，性能模型注定上不去。

先把 **engine 线程 + 命令队列 + OutputProcessor** 这根脊柱立起来（§5.2），
其余问题（同步、轮询、状态冗余、背压）都是沿这根脊柱可以逐个摘掉的果子。
具体实施见 §5 的 Step-by-Step 计划：每步列明新建/修改文件、改动要点、
细节坑与验证方式，且相互独立可验证。

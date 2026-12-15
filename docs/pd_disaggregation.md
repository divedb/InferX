# InferX 默认支持 Prefill / Decode 分离的重构计划

调研日期为 2026-12-13，代码基线为 `271b204`。本文是设计提案，新增配置、接口和测试尚未实现。

## 1. 决策摘要

建议把 PD 分离编入默认引擎，部署模式默认为 `auto`。**给出完整的 P、D 设备组就启用分离，原有命令继续使用混合调度。** 单看可见 GPU 数量无法判断用户打算做张量并行（TP）还是独立部署两份权重。保留现有设备语义也能让单卡用户直接升级。

首版交付单机、单进程、双 CUDA 设备的 1P1D。每卡各加载一份完整权重，各有一个 EngineLoop、Scheduler、ModelRunner 和 KV 池。P 计算 prompt 并采样首 token，D 负责准入、唯一的用户输出流和后续生成。每个请求只分词一次。模型层、注意力算子和 OpenAI 协议保持原有接口。

首版先验证同一 Qwen3 Dense 检查点、全注意力、单个 KV 组、BF16、`kKvPlanarNhd`、两端 TP=1 和 eager 执行。两张卡都必须能容纳模型、工作区和各自的 KV。后续按测试覆盖扩展到其他模型、CUDA Graph、同构 TP、多实例路由和跨机传输。单卡共享池可用于实验，首版用两个独立的 CPU 测试池验证交接，避免引入共享池跨线程写入的特例。

### 拟议启动行为

| 模式 | P/D 设备配置 | 结果 |
| --- | --- | --- |
| `auto`（默认） | 均未设置 | 沿用 Hybrid，包括原有 `--device-ids` 和 TP 路径 |
| `auto` | 两组齐全且合法 | 自动创建 1P1D |
| `hybrid` | 均未设置 | 强制使用原路径，便于回滚 |
| `disaggregated` | 两组齐全且合法 | 强制使用 PD，初始化失败则启动失败 |
| 任意 | 只配一组、设备重叠、越界、与全局设备列表冲突，或模式与配置矛盾 | 启动时报出具体字段和原因 |

以下命令展示目标 CLI，新增参数尚不可用。

```sh
# 兼容原有单卡启动
inferx serve --model models/Qwen3-0.6B

# 无须额外的启用开关
inferx serve --model models/Qwen3-0.6B --device cuda \
  --prefill-devices 0 --decode-devices 1

# 移除两组设备配置后回滚
inferx serve --model models/Qwen3-0.6B --pd-mode hybrid --device cuda --device-ids 0
```

两组均使用 `CUDA_VISIBLE_DEVICES` 过滤后的逻辑编号。首版每组仅允许一个编号，设备类型为 `auto` 时将两组分别解析为 CUDA 配置。显式非 CUDA、TP>1、其他非单例并行轴、CUDA Graph 或不支持的 KV 规格都在 PD 路径拒绝。两个实例与传输自检均成功后才能报告就绪。日志记录解析后的模式、设备、两池容量、传输方式和限制。显式配置错误或运行期交接失败均不得静默切回 Hybrid。

C++ 端在 `include/inferx/config/disaggregation_config.h` 定义 `DisaggregationConfig`，包含模式、两组逻辑设备 ID、在途传输字节上限和交接超时。新增接受该配置的 `Engine::Create` 重载，旧重载转发默认值。CLI 和库调用共用同一套拓扑解析与校验。部署模式属于整个引擎，`EngineRole` 由工厂给每个实例设置，调用方无需分别启动两个服务。

## 2. 外部方案调研

| 资料 | 关键观察 | InferX 取舍 |
| --- | --- | --- |
| [DistServe，OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) | 两阶段会互相干扰，资源分配和放置影响同时满足首 token 与逐 token 延迟目标的请求量 | 以固定 GPU 预算下达标请求数为主指标，同时计入传输开销 |
| [vLLM 分离式预填充](https://docs.vllm.ai/en/stable/features/disagg_prefill/) 和 [KVConnector V1 源码](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/kv_transfer/kv_connector/v1/base.py) | 关注尾部 token 间延迟，未承诺总吞吐提升。调度侧管理元数据和释放时机，执行侧异步读写 KV | 保持调度线程对分配器的独占权，传输层仅持有受限的页面描述和完成通知 |
| [SGLang PD](https://docs.sglang.io/docs/advanced_features/pd_disaggregation) 的 [P 端](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/disaggregation/prefill.py) 和 [D 端](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/disaggregation/decode.py) | P 等待握手，D 预分配并在传输完成后进入可运行队列，恢复元数据时跳过 prompt 前向 | D 先确认容量再派发给 P。传输中的请求不进入正常调度队列 |
| [NVIDIA Dynamo 路由](https://docs.nvidia.com/dynamo/v1.6.2/knowledge-base/modular-components/router/disaggregated-serving) 和 [部署说明](https://docs.nvidia.com/dynamo/v1.6.0/kubernetes/disaggregated-serving/overview) | 根据匹配的角色与服务启用路由，要求两端 KV 格式兼容。派发后的错误直接返回 | 用显式设备组替代服务发现。先实现进程内控制消息，保留后续多实例路由的接口 |
| [CUDA 12.8 编程指南 §3.2.9](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#peer-to-peer-memory-copy) | 跨设备异步复制可与其他流重叠，直接访问取决于拓扑与启用状态 | 复用已有 PeerApi，单独测量实际带宽。首版无需新增 NIXL、RDMA 或独立代理依赖 |

外部资料中的 stable 和 main 链接会更新。上表记录调研时采用的设计原则，未将外部系统的性能数字作为 InferX 预期。

## 3. 仓库现状与改动边界

| 现有代码 | 当前行为与需要修改的位置 |
| --- | --- |
| [ServeApp](../src/server/serve_app.cc)、[Engine](../src/engine/engine.cc)、[SessionResources](../src/engine/session_resources.h) | 会话持有一个 EngineCore 并统一分配请求 ID。将部署选择放进引擎工厂，让生成、取消、故障通知和停机走同一入口。保留现有 C++ 创建方式与测试注入点 |
| [EngineCore](../src/engine/engine_core.cc)、[EngineLoop](../src/engine/engine_loop.cc) | 当前每个 Core 创建一个 runner 和一个调度线程。每步先更新调度器，再推送 token 和终态。PD 中 P 只发内部事件，D 串行处理所有对外输出 |
| [Scheduler](../src/engine/scheduler.cc)、[Request](../include/inferx/engine/request.h) | `AddRequest` 只接受全新请求。常规准入最多复用到序列倒数第二个 token，抢占会清零进度并回放。新增专用导入路径，保留原有校验 |
| [SchedulerOutput](../include/inferx/engine/scheduler_output.h)、[InputBatch](../src/engine/input_batch.cc)、[ModelRunner](../src/engine/model_runner.cc) | 新行把传入历史长度当作 prompt 长度，RNG 偏移从零开始。跨阶段恢复要分别带回 prompt 长度、已计算长度和已生成数量。步骤内借用的 span 不可跨线程保存 |
| [CacheManager](../include/inferx/cache/cache_manager.h)、[KvBlockPool](../include/inferx/cache/kv_block_pool.h) | 两者仅供本地调度线程修改。每端独立分配物理块，按逻辑页配对。P 的完整前缀可继续复用，D 首版禁用前缀复用与发布 |
| [AttentionRuntime](../src/ops/attention/runtime.cc)、[CacheView](../src/ops/attention/cache_view.cc)、[CudaPeer](../src/core/cuda/device_runtime.cc) | 运行时已构造层到池的映射，CUDA 后端已封装 `CanAccess` 和 `CopyAsync`。需要补充受生命周期约束的导出、导入和完成通知 |

**阶段判定必须显式。** 当前 runner 用 `query_len == 1` 统计 attention 批次形状。单 token prompt、最后一个 prefill 分块和前缀命中后的尾部都可能满足该条件。引擎角色决定允许的工作，P 只在实际前向完成、采样被接受且通过停止判断后发起交接。

## 4. 架构与请求协议

```text
HTTP / C++ → Engine → SessionResources → EngineCore（保留外观）
                                             │
                            Hybrid ──────────┤
                            原单循环          └─ PD Coordinator
                                                 │
                              派发 prompt         │ Submit / Cancel / Resume
                      P EngineLoop ←───────── D EngineLoop ─→ RequestStream
                           │    └─ 首 token 与状态 ─→ │
                      P CacheManager           D CacheManager
                           │                       ↑
                           └──── KV Connector ─────┘
```

提取现有单个 runner 和 loop 的所有权为内部执行实例。Hybrid 直接使用一个实例，PD Coordinator 持有两个实例和一个传输服务。协调器负责创建、连线、健康状态和停止顺序。首版让 D 循环维护交接表，避免引入第三个调度线程。P 和 D 共用 Scheduler 实现，通过角色和准入方式区分。传输服务可使用独立完成线程。

### 4.1 一次请求的时序

设 prompt 长度为 `N`，生成上限为 `M`，每页容纳 `B` 个 token。

1. **准入。** D 注册唯一的 `RequestStreamProducer`，为本次派发分配 `(request_id, generation)`。对需要续写的请求，先在 D 预留一个序列槽和 `ceil((N + M - 1) / B)` 页的容量额度，再将请求移交给 P。末个输出无需再做前向。首版按上限预留，牺牲并发以避免 D 抢占后重算 prompt。容量计算用经过溢出检查的宽整数，并校验两端实际上下文上限。
2. **预填充。** P 复用 `AdoptPrefix`、分块和现有采样逻辑。最后一块完成时已计算 `N` 个 token，采样得到 `t1`。按原始 `M`、EOS、min_tokens 和停止 token 判定，不把普通请求的上限改成 1。
3. **首 token。** 如果首 token 已终止请求，P 发送含终态的结果，D 按顺序发送 token 和终态并撤销预留。已知 `M=1` 时从一开始就跳过 D 的 KV 预留。[Embedding](../src/engine/embedding.cc) 现有单 token 提交沿用这一短路径。否则 P 将请求从可运行集合移出，保留源块，通知 runner 清理行，向 D 发送拥有完整数据的交接消息。
4. **交接。** D 校验消息并向客户端送出一次 `t1`，启动 KV 复制。传输期间 D 不得调度该请求。此设计允许尽早输出，但会把部分传输时间计入首、次 token 间隔。若传输失败，已有输出之后只追加一次错误终态。
5. **续写。** 复制完成后 D 提交导入并通知 P 释放源块。D 的首步只将 `t1` 作为位置 `N` 的输入，写出其 KV 并采样 `t2`。之后沿用原有输出、停止和背压逻辑。P 侧交接成功只记阶段完成，整条请求只在 D 计一次完成。

### 4.2 交接消息与恢复条件

使用独立的交接状态 `WaitingCapacity → Prefilling → Transferring → DecodeReady → Decoding → Terminal`。取消和失败可从任一未结束状态进入清理流程。保留本地 `RequestStatus` 约束，避免把传输等待混入普通 waiting 队列。

| 数据 | 不变量 |
| --- | --- |
| 请求标识、派发代次、协议版本、截止时间 | 全部异步命令按标识和代次匹配，过期回调只清理所属资源 |
| 移动所有权的 Request、原始采样参数、实际 seed、缓存盐、到达时间 | 保留原始 prompt 与已接收输出的边界，禁止重新分词、重置计数或重复提交用户请求 |
| 已计算长度、已输出长度、RNG 偏移、P 前缀命中数 | 首次交接时历史为 `prompt + t1`，长度 `N+1`，已计算 `N`，已输出 1，下一次随机偏移为 1。历史惩罚包含 `t1` |
| 布局签名、源页快照、有效长度、租约 ID | 页表由 P 拷贝为自有数据。D 从本地预留生成目标页表。物理地址限进程内传输服务使用 |

增加 `Scheduler::AdmitTransferred`，仅接受匹配已完成传输和本地预留的运行中请求。D 首个计划以新行向 runner 介绍完整历史，计算量为 1。为 `NewRequestData` 和 `InputBatch::NewRequest` 增加显式恢复字段，避免 `InputBatch::Add` 把 `t1` 计入 prompt 或重置采样偏移。原有 Hybrid 抢占恢复行为另设回归用例，不在本次改动中隐式改变。

## 5. 容量与 KV 传输

### 5.1 分开处理容量承诺与物理页表

D 线程维护每个请求的页数上限。所有等待 P、传输中、解码中和暂停请求的承诺之和不得超过 D 池可用总页数，序列槽也计入上限。**预留总额度时只为 prompt 分配物理页**，用 `CacheManager::Reserve(id, {0, N})` 注册目标并分配 `ceil(N/B)` 页。未来输出的额度只记账，按步增长物理页。D 池专供这些请求，禁止其他路径绕过额度记账。取消或结束后同时回收页和额度。

这是现有批处理格式的约束。[Scheduler](../src/engine/scheduler.cc) 将各请求的整张页表顺序拼接，[FillCommonMetadata](../src/ops/attention/fill_common.cc) 按每个请求**本步实际序列长度**切分。若直接把未来输出页追加进第一条请求的页表，第二条请求可能读到错误的块。增加多请求断言，每行页数必须等于 `ceil(seq_len/B)`。

例如 `N=17, M=32, B=16` 时，D 承诺 3 页，初始分配 2 页。P 的页号可以是 `[7, 3]`，D 的页号可以是 `[2, 9]`。按逻辑顺序复制 `7 → 2` 的 16 个位置和 `3 → 9` 的第 1 个位置。D 从位置 17 写入首 token 的 KV，到序列长度 33 才分配第 3 页。

单请求即使独占资源也无法容纳时立即拒绝。暂时无容量时进入有界、带截止时间的等待队列，释放额度时唤醒。P 也需检查 prompt 能否放入本地池，并限制待释放源页与在途字节。P 拒绝派发时 D 撤销预留。首版 P 可在交接前沿用原抢占策略，已导出的源块和 D 端已准入请求都不得成为抢占对象。

### 5.2 传输接口与生命周期

建议把接口放在 `include/inferx/kv_transfer/`，实现放在 `src/kv_transfer/`，经 CMake 链接到 engine。调度器只依赖消息类型。传输层仅接收已校验的源、目标区域和完成事件，无权修改 CacheManager。

| 操作（拟议） | 所有者 | 责任 |
| --- | --- | --- |
| `PrepareImport` | D 调度线程 | 扣减额度，分配私有页，保存目标表，失败时回滚 |
| `BeginExport` | P 调度线程 | 将请求移出运行集合，由导出表继续持有 CacheManager 注册和页引用，复制 `GroupBlocks` 快照 |
| `StartCopy` / `Cancel` | KV Connector | 校验范围，异步提交，返回唯一传输 ID。取消阻止后续提交，已发出的复制仍需等待结束 |
| `TransferDone` | 完成线程 → D | 通过控制队列发出一次成功或失败通知。即使没有可调度请求也唤醒 D |
| `CommitImport` / `AbortImport` | D 调度线程 | 成功后激活请求，失败或已取消时丢弃目标页。两条路径都要通知 P |
| `ReleaseExport` | P 调度线程 | 按租约幂等调用 `CacheManager::Release`，解除源页保护。与用户终态分开记账 |

1. **布局校验。** 启动时比对同一权重版本、模型配置与 RoPE、层和池层映射、KV 组、block size、各层 dtype、布局、KV head 数、head dim、页字节数与 TP 分片。池容量和物理 ID 可不同。逐次传输校验页数、范围、目标独占和有效长度，拒绝空块 0、重复目标、溢出、滑窗、循环状态或未知布局。
2. **拷贝内容。** 按组、层、逻辑页配对。完整页可按连续区间合并。[平面布局](../include/inferx/ops/attention/spec.h) 的页内顺序为 `[2, B, Hkv, Dhead]`，尾页的 K 和 V 分两段复制，各取有效 token 数对应的字节，V 从完整 K 平面后开始。不得把两段当作连续前缀。P 命中的前缀也需传给 D。
3. **设备同步。** 当前 TP=1 的 `RunStep` 在返回采样前已等待计算流上的采样事件。首版在成功返回后导出，用目标设备独立流调用 `PeerApi::CopyAsync`，末尾记录完成事件，由完成线程等待并回报。后续若前向改成异步返回，需显式等待源就绪事件。避免在任一调度线程同步整卡。
4. **能力检查。** 先用两端独立缓冲做已知内容的跨卡复制和校验。记录 `CanAccess`、传输自检结果和实测带宽，不能据此宣称已走直连。允许现有 CUDA 复制接口在无直连时通过自检，失败则拒绝 PD 启动。后续根据带宽数据再决定是否增加显式主机中转或 NIXL 后端。

### 5.3 成本估算

对于每层几何相同的 Dense 模型，有效传输量为 `N × 层数 × 2 × Hkv × Dhead × 每元素字节数`。以假设的 32 层、8 个 KV 头、头维 128、BF16 为例，每 token 为 128 KiB，4096 token 为 512 MiB。若实测有效带宽为 20 GiB/s，单请求纯搬运约 25 ms，另需计入排队、提交和同步。这是算例，未在目标硬件上测量。上线前应按真实模型的逐层字节数和实际连接重新计算。

## 6. 故障、取消与停机

| 情况 | 处理与验证 |
| --- | --- |
| D 等待容量或 P 正在计算时取消 | D 记录取消，通知 P 停止。若交接消息已在途中，按代次丢弃并确认释放。禁止继续输出 |
| 复制中取消、超时或部分提交失败 | 可先向用户结束请求。源页和目标页均保持占用，确认先前提交的设备操作已停止后再释放。超时本身不证明复制已停止 |
| 重复回调、乱序、请求 ID 复用 | 控制消息同时匹配代次和传输 ID。终态与资源回收分别幂等。两端 CacheManager 按请求 ID 索引，因此清理完成前禁止复用该 ID。旧事件不能操作新请求 |
| 慢消费者和断连 | 在 D 复用 [OutputProcessor](../src/engine/output_processor.cc) 与现有取消、排空回调。暂停时保留额度，交接完成时重新检查暂停和取消状态 |
| 单请求复制失败 | 只结束该请求，保留已发送 token 和正确的用量。禁止把可恢复错误直接作为 `StepOnce` 的失败返回，否则会触发整条循环退出 |
| 设备失效或无法确认复制结束 | 实例停止接单，隔离相关页，触发一次引擎故障通知。无法安全排空时交由进程级故障处理，禁止把仍在使用的池交还给新请求 |

**停机要分两步。** [EngineCommandQueue](../include/inferx/engine/command_queue.h) 在 `RequestStop` 后拒绝所有新消息。先关外部准入，保留内部完成、取消和释放通道，停发新复制，排空在途传输和两端清理记录。再停止并 join 两个循环，最后销毁 runner 和池。若循环致命退出，协调器须在销毁池前独立等待设备工作结束，不能依赖已退出线程处理回调。

P 移出请求时还要清除 runner 的 InputBatch 行。让待处理的行清理通知参与循环唤醒条件，或在本步结束时直接执行清理。测试最后一条请求交接后长期无新流量的情况。

## 7. 分阶段实施与验收

以下工作量按一名熟悉引擎的开发者估算，假设有可用双卡机器。可合并的首版约 **12～20 个工作日**，包含异常路径和基准验证。硬件排障、异构 TP 和跨机部署另计。

| 阶段 | 主要改动 | 合并条件 | 估算 |
| --- | --- | --- | --- |
| 0. 固化基线 | 补齐 [引擎测试](../tests/unit/engine)、[缓存测试](../tests/unit/cache) 和 [服务测试](../tests/server)，保存 Hybrid 请求和性能基线 | 固定输入、seed、输出 token、终态、usage 和硬件信息可重复核对 | 1～2 天 |
| 1. 部署与所有权 | 新增 `DisaggregationConfig`，接通 [CLI](../apps/cli/cmd/serve.cc)、[ServeConfig](../include/inferx/server/serve.h)、[配置校验](../src/server/serve.cc) 与 Engine 工厂。抽取单实例，保留旧重载 | 旧调用及 TP 走原路径，非法组合明确报错。PD 完成前返回未实现，禁止悄悄启用不完整路径 | 1～2 天 |
| 2. 请求交接 | 角色、D 预留、P 导出、D 恢复、采样状态和单流终态。使用两个 CPU 池、假 StepExecutor 和可控传输事件 | 可推演完整 1P1D 生命周期，验证多请求页表、首 token 短路、重复事件与取消竞态 | 3～5 天 |
| 3. 真实传输 | 根据 [CacheView](../include/inferx/ops/attention/cache_view.h) 描述页范围，加入 CPU 参考复制和 CUDA Peer 实现、完成事件及启动自检 | 两个真实 GPU 上逐层验证复制，尾页无越界、无提前释放，D 跳过 prompt 前向 | 3～5 天 |
| 4. 服务集成 | 打通流式和非流式请求、错误传播、背压、停机、超时及指标。注入部分提交失败 | 单请求错误隔离，终态唯一，停止后没有在途复制、挂起请求和遗留租约 | 2～3 天 |
| 5. 开放默认配置 | 对比 Hybrid 和 PD，记录适用负载与回滚演练，完成用户文档 | 通过下列验收矩阵后开放 `auto` 双组分支，未配置设备组时保持兼容 | 2～3 天 |

### 7.1 正确性和回归

- **调度与采样** 覆盖 `N ∈ {1, B-1, B, B+1}`、多分块、前缀命中后只剩 1 个 token、共享前缀和不同缓存盐。覆盖 `M=1/2`、首 token EOS、忽略 EOS、停止 token、min_tokens、长度上限、固定 seed 和历史惩罚。断言 D 首步位置为 N，首 token 只发一次。
- **数据一致性** 使用不同物理页排列、非连续块、头尾哨兵字节和两条以上不同长度的并发请求。有效 KV 与 CPU 参考逐字节一致，未使用的尾部保持原值。固定执行条件下对比 Hybrid 的贪心 token、终态和 usage。随机采样先用相同 logits 验证偏移和历史，再定位真实模型的首个差异。
- **并发与资源** 在每个状态注入取消、队列满、超时、旧回调、P/D 故障和停机。验证无忙等、重复终态、跨请求污染和悬挂。完成后在途数、额度与活动引用归零，P 保留的零引用前缀页仍可驱逐。
- **接口一致性** C++ 生成、HTTP 流式与非流式请求核对最终文本、UTF-8 分段、usage 和取消行为。保留 embedding、Hybrid、TP 和原有 CUDA Graph 回归。无双卡时标记 GPU 验收待测，不能以假执行器结果替代。

按 [AGENTS.md](../AGENTS.md) 配置并构建后，可先跑现有相关 CTest。后续将新增测试统一命名为 `pd_*_test`，再按硬件条件单独执行。CPU 假执行器测试仍需本项目引擎构建依赖。

```sh
ctest --test-dir build --output-on-failure \
  -R '^(engine.*|scheduler.*|input_batch|command_queue|output_processor|cache_manager|kv_block_pool|http_server|serve_app)_test$'
```

### 7.2 性能与上线判断

复用 [serve benchmark](../benchmarks/inferx_bench/serve.py) 的 TTFT、TPOT 和 ITL 指标，增补首、次 token 间隔、P/D 排队时间、传输字节与耗时、在途峰值、D 已承诺和实际占用页数、超时与拒绝数。按请求代次串起各阶段时间戳。客户端另记首段可见文本时间，避免分词器缓冲掩盖真实 token 间隔。

1. 以同两张卡的两个 Hybrid 副本均衡分流为主要对照。可用时补充 Hybrid TP=2。单卡仅做兼容性与成本参考。固定模型、精度、缓存策略说明、到达序列、采样参数和预热条件。
2. 分别跑短输入短输出、长输入短输出、短输入长输出和长短混合流量，覆盖冷缓存和重复前缀。按相同到达率逐级加压，每组至少重复三轮，报告 p50、p95、p99、吞吐、错误率和显存。记录 D 禁用前缀缓存及预留策略造成的容量差异。
3. 测前确定目标 TTFT、TPOT 和首、次 token 间隔上限。达标吞吐按同时满足适用延迟目标的成功请求数除以测试时间计算，单 token 请求跳过间隔指标。未给定业务目标时报告多组阈值下的曲线。若混合长短流量下尾延迟或达标吞吐没有收益，保留显式部署能力并记录瓶颈，不扩大自动启用范围。
4. 发现错 token、重复终态、页泄漏或停机卡住即阻止发布。已部署实例先停止准入并排空，移除角色设备组后以 `--pd-mode hybrid` 重启。不要把已输出首 token 的请求转交给另一套引擎重试。

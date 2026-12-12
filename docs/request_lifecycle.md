# Request 生命周期：HTTP 到响应

本文记录当前实现里一条 completion 请求从 `POST /v1/*` 到最终响应的完整路径，
覆盖两条时序（流式与非流式）、引擎单步细节、背压与取消路径。
代码位置标注在行内，便于对照。

启动时，ServeApp 创建 TokenizerService，并将它注入 Engine 和 HTTP 分词接口。Engine 持有 EngineCore。
Engine::Generate 和 Engine::Embed 的协程通过 SessionResources 保持分词服务和 EngineCore 存活，
通过 SessionResources::Submit 统一分配请求 ID、提交 Request 和转发取消。
Embedding 只输出一个终态，详见 [会话与 HTTP 映射](server_design.md#55-generation-and-embedding-sessions)。
独立分词接口直接调用 TokenizerService::EncodeAsync 和 TokenizerService::Decode。

[独立 C++ 示例](../examples/cpp/generate.h)从 `Engine::Generate` 进入同一条链路。
调用方提供 `TaskPoster::post`，在自己的事件循环上依次读取 `CompletionStream`。
首个事件可能直接是错误终态。已读到 `kStarted` 时可以用 `Engine::Cancel(request_id)`，
尚未获得 ID 时可以调用 `stream.Cancel()`。取消后仍需运行事件循环，直到会话清理完成。

## 1. 全景时序图

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant H as HttpServer IO线程<br/>CompletionHttpHandler
    participant S as Engine::Generate<br/>(session协程)
    participant T as TokenizerService<br/>(worker线程)
    participant Q as EngineCommandQueue
    participant E as EngineLoop线程<br/>Scheduler+ModelRunner
    participant P as RequestStream<br/>(EventStream)

    C->>H: POST /v1/chat/completions | /v1/completions
    Note over H: coro_http 前端, IO线程上跑协程
    H->>H: ParseRpc → 400 on bad JSON
    H->>H: BuildSamplingParams → 400 on invalid
    H->>H: ServerState::Guard 准入<br/>(max_inflight / draining)
    break 准入失败
        H-->>C: 503 + Retry-After
    end
    H->>S: Generate(GenerationInput, poster)
    S->>S: 校验输入互斥、采样参数和词表范围
    S->>T: co_await EncodeAsync<br/>(chat模板渲染 或 裸prompt)
    T-->>S: prompt_tokens
    break 消费者已取消
        S-->>H: kTerminal(kAborted)，跳过提交
    end
    S->>S: prompt_tokens+max_tokens ≤ model_max_len?<br/>否则 kContextLength → 400
    S->>S: 从 Engine 共享原子计数器获取非零 ID，移动 prompt 和采样参数构造 Request
    S->>Q: EngineCore::Submit(std::move(request), poster)<br/>= Push SubmitCommand (唤醒引擎线程)
    Q-->>S: RequestStream（通过 Next() 消费）
    S->>S: 获取当前调用线程的解码器
    break 解码器初始化失败
        S->>P: Cancel()
        S-->>H: kTerminal(kEngine)
    end
    S-->>H: kStarted (id/created)
    alt stream=true
        H->>C: chunked headers: text/event-stream
    end

    loop 每个引擎步产出的 token 批
        E->>P: Push StreamEvent{tokens} (pending += n)
        P-->>S: poster 唤醒 session 协程
        S->>S: StreamDetokenizer::Feed<br/>(增量UTF-8安全解码, 保留切分尾巴)
        S-->>H: kTextDelta (detok text)
        alt stream=true
            H->>C: data: {"choices":[{delta/text,...}]}  (chunk JSON)
        else 非流式
            H->>H: text.append(delta)
        end
    end

    E->>P: Push terminal StreamEvent{reason, prompt_tokens}
    P-->>S: 唤醒
    S->>S: detok->Flush() 尾部残余字节 → kTextDelta
    S-->>H: kTerminal(reason, usage)
    alt stream=true
        H->>C: finish chunk + 可选 usage chunk + data: [DONE]
    else 非流式
        H-->>C: 200 JSON (text/finish_reason/usage)
    end
    Note over H: HTTP handler 返回 → Guard 析构释放准入槽
```

## 2. 引擎线程单步（EngineLoop::StepOnce）

引擎是单线程事件循环；`WaitUntilReady` 在「有命令 或 有可调度请求」时醒来
（全 pause 时会睡住，等待消费者 drain 推 ResumeCommand）。

```mermaid
flowchart TD
    A[WaitUntilReady 唤醒] --> B[DrainCommands 排空命令队列]
    B --> B1[SubmitCommand → SubmitToScheduler<br/>移动 Request 到 Scheduler.AddRequest<br/>+ OutputProcessor.Register]
    B --> B2[CancelCommand → AbortRequests]
    B --> B3[ResumeCommand → SetPaused false]
    B --> B4[StopCommand → 关闭队列并结束剩余流]
    B1 & B2 & B3 --> C{Scheduler.Schedule}
    C --> C1["running 队列: paused 请求直接让位<br/>每条得 1 token(decode) 或下一个 chunk(prefill)<br/>prefix caching 时 chunk 裁到块边界"]
    C1 --> C2["Cache().Reserve 申请KV页<br/>失败 → PreemptNewestAfter 抢占最新者"]
    C2 --> C3["waiting 队列按到达序准入<br/>(槽位/预算/KV 允许时)"]
    C3 --> D{plan 非空?}
    D -->|是| E["StepExecutor.Execute → ModelRunner.ExecuteModel<br/>仅含 finished 或 preempted 通知也要更新行状态"]
    E --> E1["InputBatch diff + Condense<br/>主机重建 ids/positions → H2D 上传"]
    E1 --> E2["attention->BeginStep:<br/>元数据写入持久 device buffer"]
    E2 --> E3{decode 且 bs 命中 graph 阶梯?}
    E3 -->|是| E4["pad 到 ladder bs<br/>更新 block table/seq_len → LaunchGraph 重放"]
    E3 -->|否| E5["eager Forward"]
    E4 & E5 --> E6["ComputeLogits(仅sample行)<br/>→ Sampler.Sample<br/>→ D2H + SynchronizeStream"]
    E6 --> F["Scheduler.UpdateFromOutput:<br/>追加token / eos·length·abort 判定<br/>→ finished 队列 / 释放KV"]
    F --> G["OutputProcessor.PumpTokens:<br/>Push StreamEvent{tokens} → consumer poster"]
    G --> H["ApplyBackpressure:<br/>pending > max_pending_tokens →<br/>SetPaused(true) + ArmDrain(cap/2 → Push ResumeCommand)"]
    D -->|否| I[跳过执行]
    H & I --> J["FinishPass:<br/>PopFinished → 每请求 Push terminal StreamEvent"]
    J --> K{plan空 且 有请求?}
    K -->|是| L[1ms 防空转 sleep]
    K -->|否| A
    L --> A
```

## 3. 背压回路（max_pending_tokens）

```mermaid
sequenceDiagram
    participant E as EngineLoop
    participant P as RequestStream producer<br/>(pending 计数)
    participant S as session协程
    participant Q as EngineCommandQueue

    E->>P: Push tokens (pending 超过 cap)
    E->>E: Scheduler.SetPaused(id, true)  — 请求让出调度但不被抢占
    E->>P: ArmDrain(cap/2, hook)
    P-->>S: Next() 恢复, 消费者持续 Pop
    S->>P: pending 降到 ≤ cap/2
    P->>Q: drain hook 触发一次 → Push ResumeCommand
    Q-->>E: DrainCommands → SetPaused(id, false)
    Note over E: 请求恢复调度；若期间已 finish/abort，Resume 是 no-op
```

要点：pending 计数在 `EventStream` 内（`include/inferx/core/event_stream.h`），
drain hook 在消费者线程触发，所以 resume 必须走命令队列回到引擎线程——
这也是 ResumeCommand 存在的原因（docs/design_review.md §5.6）。

这里计数的是引擎到会话的 token 积压。会话到 HTTP 的文本队列独立，
慢客户端可能让文本累积，token 阈值无法限制这部分内存。

## 4. 取消与失败路径

| 路径 | 触发 | 表现 |
|---|---|---|
| 解析/参数失败 | ParseRpc / BuildSamplingParams | 直接 400，不进 session |
| 准入失败 | Guard 未获槽位（过载或 draining） | HTTP handler 直接返回 503 + Retry-After，不创建会话 |
| 编码失败 | TokenizerPool 队列满 / 模板错 | kTerminal(kEncode) → 队列满 503，其他 400 |
| 上下文超长 | prompt+max_tokens > model_max_len | kTerminal(kContextLength) → 400 |
| 提交失败 | 命令队列满 / 引擎停机 | kTerminal(kEngine) → 资源耗尽 429，不可用 503 |
| 客户端断连 | write_chunked 返回 false | `stream.Cancel()` → abort hook →<br/>`RequestStream::Cancel()` → CancelCommand →<br/>Scheduler.AbortRequests → kAborted terminal |
| 引擎内部错 | ExecuteModel/UpdateFromOutput 失败 | 关闭提交队列 → 给排队和活跃流发送错误终态 → FireFailure |
| stream 提前终结 | prologue 阶段 terminal | 头未提交 → 干净 HTTP 错误码（非 SSE） |

会话流在锁内记录取消。编码返回时若已取消，直接结束，不分配请求 ID。
提交期间收到的取消由随后安装的回调立即转发。引擎流只在入队成功后交给调用方，
取消和背压恢复回调均通过弱引用访问命令队列。取消时若已排入终态，保留原终态。
HTTP 层通过流式写失败检测断连，编码期间的主动取消需要调用方取消或释放流。
响应头或增量写入失败时，handler 取消会话并停止写入，继续读取到流结束才释放 Guard。
分词和解码请求也由 Guard 跟踪，排空期间拒绝新请求，正常运行时不检查推理并发上限。

停机时，Run 线程等待 Guard 全部释放。超过 drain_timeout 后，仍在处理的生成和
embedding 会话收到取消信号，SSE 连接在自己的 IO 线程关闭，以解除慢客户端造成的写阻塞。
已开始的同步编码需要先返回，回调恢复协程后才能释放 Guard。最后一个 Guard 释放后，
前端停止 IO 线程，ServeApp 再停止引擎并清除故障回调。

```mermaid
sequenceDiagram
    participant E as EngineLoop
    participant R as Run 线程
    participant H as HTTP IO 线程
    opt 引擎故障
        E->>E: 关闭队列，处理未提交到调度器的请求，FailAll
        E-->>H: 投递错误终态
        E->>R: 故障回调请求 Shutdown
    end
    R->>R: 等待已准入的 Guard 释放
    opt 超出 drain_timeout
        R->>H: 取消会话，投递 SSE 连接关闭操作
        H->>E: 已提交的请求转发取消
    end
    H-->>R: 编码回调和会话结束，最后一个 Guard 释放
    R->>R: 停止监听并回收 IO 线程
    R->>E: Engine.RequestStop 和 WaitStopped
    R->>R: 清除故障回调
```

## 5. Request 状态（调度器视角）

```mermaid
stateDiagram-v2
    [*] --> kWaiting : AddRequest
    kWaiting --> kRunning : Schedule
    kRunning --> kPreempted : Preempt
    kPreempted --> kWaiting : MarkWaiting 并插回队首
    kWaiting --> kFinished : 取消
    kRunning --> kFinished : 停止条件、长度上限、取消或错误
    kPreempted --> kFinished : Finish
    kFinished --> [*] : PopFinished 后发送终态
```

[`RequestStatus`](../include/inferx/engine/request_types.h) 有四种状态。
`SetPaused` 只设置背压标志，保留 KV 页与计算进度。暂停期间仍可取消。
积压降到阈值的一半或更低时，`ResumeCommand` 清除标志。抢占会释放请求持有的
KV 页并经过 `kPreempted` 回到等待队列，重新调度时可复用仍在缓存中的前缀。

## 6. 关键线程与协程边界

| 线程 | 运行体 | 职责 |
|---|---|---|
| IO 线程 × N | coro_http 连接 + Handler 协程 + session 协程 | 解析、SSE 写出、事件消费（`stream.Next()` 挂起，poster 唤醒） |
| TokenizerPool worker | EncodeAsync job | chat 模板渲染和 prompt 编码 |
| 引擎线程 × 1 | EngineLoop::Run | 命令排干、Schedule、ExecuteModel、UpdateFromOutput、PumpTokens、FinishPass |
| GPU stream | kernel/graph replay | 异步执行，步末 SynchronizeStream 拿回采样结果 |

[会话类型](../include/inferx/engine/session_types.h)由引擎公开。分词池为每个调用线程
按需加载解码器并持有到池析构。每个生成会话单独持有 StreamDetokenizer，独立缓冲未完成的 UTF-8 字节。

提交和输出通过`EngineCommandQueue::Push`（生产者 → 引擎）
和 `EventStreamProducer::Push` + `TaskPoster`（生产者 → 消费者唤醒）传递。
会话在编码和长度校验后独占构造 Request，默认记录当前单调时钟时间。
提交时移动所有权，调用方不再使用原对象及其 token 视图。引擎线程在移动前保存 ID，
调度器接收成功才注册输出流。ID 保留到 PopFinished，覆盖等待、执行、抢占和待交付的终态。
非初始状态或重复 ID 仅向本次提交流返回错误。重复流发出的取消也不会中断原请求。

## 7. Tensor Parallel 变体

TP 不改变 §1 的任何一段——调度、输出泵、背压、detok、SSE 全在
driver 侧，对 HTTP 层透明。变化的只有 `ExecuteModel` 的内部：
同一个 `SchedulerOutput` 被扇出到 `tp_size` 个 rank 各跑一份 forward 分片。

### 7.1 拓扑：单进程，rank0 内联 + peer 持久线程

```mermaid
flowchart LR
    subgraph 进程内
        ET["引擎线程<br/>EngineLoop + Scheduler<br/>+ rank0 Worker/ModelRunner"]
        subgraph peers["peer_executors_ (tp_size-1 条)"]
            R1["RankExecutor 线程<br/>→ Worker(rank1)"]
            R2["RankExecutor 线程<br/>→ Worker(rankN)"]
        end
        ET -->|Submit(step)| R1
        ET -->|Submit(step)| R2
        R1 -->|Wait() result| ET
        R2 -->|Wait() result| ET
    end
    ET -- "ncclGroup{AllReduceSum ×层数<br/>+ AllGatherLastDim}" --- NCCL["NcclWorld<br/>(dlopen libnccl)"]
    R1 --- NCCL
    R2 --- NCCL
```

- 创建：`ModelRunner::Create` 见 `tp_size>1` → `NcclWorld::Create(device_ids)` →
  逐 rank `Worker::Create`(各绑一块 GPU + `world->MakeRank(rank)`)。
  `--device-ids` 缺省时按 0..tp_size-1 排。
- rank0 是 driver：它的 `Worker::ExecuteModel` 直接在**引擎线程**上跑；
  rank1..N-1 各驻留一条 `RankExecutor` 线程，step 间隙 park 在
  `absl::Mutex` 上（替代早期每步建线程的 `std::async` 方案）。
- 契约：同一时刻最多一个 Submit 在飞，Submit/Wait 严格交替；
  所有 rank 必须以相同顺序发出相同 shape/dtype 的 collective 序列。

### 7.2 启动顺序（CreateGroup::initialize）

```mermaid
sequenceDiagram
    participant ET as 引擎线程
    participant W0 as Worker rank0
    participant W1 as Worker rankN
    participant NC as NcclComm

    loop 每 rank 顺序初始化
        ET->>W0: InitDevice → LoadModel(分片权重)<br/>→ DetermineAvailableMemory
        Note over ET: 各 rank 先取 min(budget)
    end
    Note over ET: 单对象外接 comm 时才会<br/>AgreeAvailableMemory(AllReduceMin)
    loop 每 rank
        ET->>W0: InitializeFromConfig(KV池) → WarmUp
        Note over W0: TP 下 enable_cuda_graphs 在<br/>Create 处已 UnimplementedError —— 强制 eager
    end
    ET->>ET: 建 peer RankExecutor 线程<br/>(初始化完成后才借 Worker)
```

### 7.3 每步时序（ExecuteGroup）

```mermaid
sequenceDiagram
    participant ET as 引擎线程 (rank0)
    participant R1 as RankExecutor rank1..N-1
    participant G0 as GPU0 stream
    participant G1 as GPU1 stream

    ET->>R1: Submit(同一 SchedulerOutput)
    par 各 rank 并发跑同一 step
        ET->>G0: RunStep: InputBatch diff → H2D → BeginStep(元数据)
        Note over ET,G0: 逐层 forward:<br/>embedding(masked partial) → AllReduceSum<br/>attn: QKV列并行 → o_proj行并行 → AllReduceSum<br/>MLP/MoE: gate/up列并行 → down行并行 → AllReduceSum<br/>logits: vocab分片 → AllGatherLastDim
        ET->>G0: ComputeLogits → Sampler.Sample(仅rank0有sampler)<br/>→ D2H pinned staging + event 同步
    and
        R1->>G1: 同一 RunStep(同样的 ids/positions/块表)<br/>同样的 collective 序列
        Note over R1,G1: peer 无 sampler —— logits 算出但<br/>不采样, 只做普通全流 sync
        R1-->>ET: Wait() → ModelRunnerOutput(空samples)
    end
    alt 任一 rank 失败
        R1-->>ET: failure → abort_ → NcclWorld::Abort<br/>(其余 rank 由 CheckHealth 检出)
    end
    loop 每个采样 token
        ET->>R1: peer->ApplyAcceptedTokens(id, token)<br/>(含 AdvanceRngOffset — 各 rank<br/>InputBatch 与 RNG 状态保持一致)
    end
    ET->>ET: 返回 samples → UpdateFromOutput →<br/>PumpTokens(回到 §1 的单机路径)
```

要点：

- **采样是 driver 独占的**：`sampler_` 只在 rank0 分配；peer rank
  算完 logits 即弃，等 `ApplyAcceptedTokens` 把 rank0 抽中的 token
  喂进来——所以随机采样下各 rank 也走同一条轨迹（RNG offset 同步推进）。
- **collective 在 stream 上异步**：AllReduceSum/AllGatherLastDim 经
  `ncclGroupStart/End` 包进 rank 本地 stream；host 侧先做 rendezvous
  校验，单 rank 失败可让 peer 从阻塞中释放（NcclWorld::Abort）。
- **TP = 强制 eager**：`enable_cuda_graphs` 与 multi-rank 在
  `ModelRunner::Create` 直接 `UnimplementedError`（capture 内嵌
  NCCL 目前不支持）；§2 里的 graph replay 分支在 TP 下不存在。
- **NCCL 是运行时 dlopen**：libnccl 缺失 → `NewUniqueId`/`Join` 报
  NotFound，而非链接期失败；单卡世界用 `SingleRankComm`（恒等实现,
  TP 代码路径零开销复用）。
- 失败传播：Worker.ExecuteModel 捕获异常 → `failure_` + `abort_()` →
  `world->Abort` → 其余 rank 下次 `check_health_` 检出，不会留下
  挂在 collective 上的 rank。

### 7.4 与单 rank 的差异速查

| 维度 | 单 rank | TP (tp_size>1) |
|---|---|---|
| SchedulerOutput | 本 rank 一份 | 同一 plan 广播到所有 rank |
| 执行者 | 引擎线程内联 | rank0 内联 + peer RankExecutor 线程 |
| 层内 collective | SingleRankComm（恒等） | AllReduceSum(embedding/o_proj/down/moe)<br/>+ AllGatherLastDim(logits) |
| 采样 | rank0 Sampler | 仅 rank0；token 经 ApplyAcceptedTokens 扇回 |
| 读回 | pinned staging + event | rank0 同左；peer 无 host 值、全流 sync |
| CUDA graph | 可选(ladder 重放) | 禁止（UnimplementedError) |
| KV 预算 | 本 rank profiling | 各 rank profiling 取 min（集群外接 comm 时<br/>再加 AllReduceMin 协商) |
| 输出路径 | §1 全程 | 完全相同(只在 driver 侧存在) |


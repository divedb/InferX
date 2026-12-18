# InferX 请求链路目标 API 与使用示例

[快速开始](#快速开始) · [组件分工](#组件分工) · [约定](#约定) · [直接提交请求](#直接提交请求) · [Engine](#engine) · [Generate](#generate) · [Submit](#submit) · [Request](#request) · [Delivery](#delivery) · [RequestOutput](#requestoutput) · [RequestHandle](#requesthandle) · [RequestState](#requeststate) · [TaskPoster 与 TokenizerService](#taskposter-与-tokenizerservice) · [EngineLoop](#engineloop) · [OutputProcessor](#outputprocessor) · [Scheduler](#scheduler) · [RequestQueue](#requestqueue) · [StepExecutor](#stepexecutor) · [文件组织](#文件组织) · [HTTP 服务](#http-服务) · [使用示例](#使用示例) · [暂不提供](#暂不提供)

本文描述目标 API，省略命名空间、头文件和部分私有成员。普通 C++ 程序用 `Engine::Generate` 直接获取文本。HTTP 服务和需要自行控制 token、取消或背压的调用方使用 `Engine::Submit`。

## 快速开始

下面的程序从命令行读取模型目录和提示词。`Engine::Create(config)` 自动创建分词服务，引擎析构时负责停机。

```cpp
#include <iostream>
#include "inferx/engine/engine.h"

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  inferx::EngineConfig config;
  config.model.model_dir = argv[1];
  auto engine = inferx::Engine::Create(config);
  if (!engine.ok()) {
    std::cerr << engine.status() << '\n';
    return 1;
  }
  auto text = (*engine)->Generate(inferx::TextPrompt{argv[2]});
  if (!text.ok()) {
    std::cerr << text.status() << '\n';
    return 1;
  }
  std::cout << *text << '\n';
}
```

| 需求 | 入口 | 结果 |
|---|---|---|
| 一次获取完整文本 | `Generate(prompt, params)` | `StatusOr<std::string>` |
| 边生成边显示文本 | `Generate(prompt, params, on_text)` | 调用线程依次消费文本片段，函数返回最终 `Status` |
| 异步生成、输入 token ID 或计算向量 | `Submit(std::move(request), std::move(delivery))` | 受理时返回 `RequestHandle`，通过 `on_output` 交付 `RequestOutput` |

## 组件分工

```text
Engine::Generate ──▶ Engine::Submit ◀── HTTP / 异步调用方
                           │  InputProcessor：校验 → 编码 → RequestState
                  TokenizerService（输入 token ID 时跳过编码）
                           │
                      RequestState
                           │
                       EngineLoop
                      ├─ Scheduler        生成计划、更新请求和 KV
                      ├─ StepExecutor     调用 ModelRunner
                      ├─ OutputProcessor  请求级输出状态，装配 RequestOutput
                      └─ TaskPoster ──▶ on_output(RequestOutput)
```

两个 `Generate` 重载都复用 `Submit` 的受理、调度和终态交付流程。`EngineLoop` 管理调度线程和输出交付，`Scheduler` 在该线程内决定本步执行哪些请求。`TaskPoster` 和 `StepExecutor` 都是函数类型。入口侧的输入处理（校验、可选编码、构造 `RequestState`）和出口侧的 `OutputProcessor`（请求级输出状态、`RequestOutput` 装配）分别对应 vLLM 的 `Processor` 和 `OutputProcessor` 角色。

| 类型 | 使用范围 | 职责 |
|---|---|---|
| `Request` | 公共 | 描述输入、任务类型、采样参数和增量交付方式 |
| `Delivery` | 公共 | 指定输出回调 `on_output` 及其执行器 `poster` |
| `RequestHandle` | 公共 | 查询请求 ID、取消请求、确认流式增量 |
| `RequestOutput` | 公共 | 持有一批输出、累计用量、结束原因和错误 |
| `RequestState` | 引擎内部 | 保存已编码的 token、调度状态和 KV 计算进度 |
| `OutputProcessor` | 引擎内部 | 维护请求级输出状态，把步骤结果装配为 `RequestOutput` |

## 约定

### 线程与所有权

| 线程 | 职责 |
|---|---|
| 调用线程 | 调用 `Generate` 并消费文本，或异步提交 `Request` 并使用 `RequestHandle` |
| 分词线程 | `TokenizerService` 的工作线程，执行编码回调 |
| 调度线程 | `EngineLoop::Run` 所在线程，独占调度器和运行中的请求 |
| 回调执行器 | `TaskPoster` 指定的串行上下文，执行 `on_output` |

1. 调用方将 `Request` 和 `Delivery` 移入 `Engine::Submit`。即使同步拒绝，也不再使用已移走的请求和交付参数。
2. 文本和聊天输入交给分词服务，编码回调持有后续提交所需的参数和交付上下文。直接输入 token ID 时跳过编码。
3. 校验通过后，引擎用已有的 ID 和 token 构造 `RequestState`。成功入队后，只有调度线程可以修改它。
4. 每次投递都按值传递 `RequestOutput`。输出和句柄均不引用 `RequestState`，调用方可以把输出移出回调保存。

### 回调契约

以下约定适用于 `Submit` 的 `on_output`。使用 `Generate` 时，引擎在内部实现这些约定。

- 同步拒绝时，`Submit` 返回非 OK 状态，不触发回调。已受理的请求恰好交付一次终态，成功、失败、取消都一样。
- 非流式生成和向量请求只交付终态。流式生成先交付零到多次增量，再交付终态。终态可以携带最后一批 token，之后不会再调用 `on_output`。
- `poster` 必填。执行器须按投递顺序串行执行同一请求的所有任务，允许内联执行。引擎调用 `poster` 时不持有内部锁，投递终态前已回收该请求的调度资源。
- 回调可调用 `Submit`、`RequestHandle::Cancel` 和 `RequestStop`，不得调用 `WaitStopped` 或抛出异常。
- 回调可能早于 `Submit` 返回。此时通过 `output.Handle()` 取消或确认即可，避免捕获尚未赋值的提交返回值。

### 停机

`RequestStop` 可从任意线程调用，幂等，不阻塞。`WaitStopped` 可由多个线程重复调用，返回同一个终态，返回时保证：

- 自有线程已退出，不会再投递任务。
- 引擎额外保证不再有编码回调在途。
- 每个已受理请求的终态均已投递，可能还在执行器里排队。

`Engine::RequestStop` 先关闭受理入口，再通知 `EngineLoop` 停止。已经受理但仍在编码的请求由引擎交付终态，成功入队后交付责任转给循环。

`Engine::WaitStopped` 等待提交、编码和调度线程结束，也等待正在执行的 `Generate` 完成最后一次文本回调。随后引擎停止并等待自己创建的分词服务。外部注入的分词服务始终由调用方管理。

`on_text` 内不能调用 `WaitStopped` 或销毁引擎。异步 `Submit` 的外部回调可能仍在排队，捕获的状态和回调用到的外部分词服务必须活到执行器排空。析构等价于 `RequestStop` 加 `WaitStopped`。

### 请求 ID

- `Request::request_id` 是可选的调用方生成 ID（对应 vLLM 的 `request_id`），非空时在当前引擎内必须唯一，重复时 `Submit` 返回 `InvalidArgument`；HTTP 层用它回填 OpenAI 响应的 `id` 字段。为空时 `Engine::Submit` 在提交编码或调度前分配内部 ID。
- 内部 ID 由生成和向量请求共用，从 1 递增，允许同步拒绝留下空号。返回句柄和每次输出使用同一内部 ID；`request_id` 只随 `RequestOutput` 回显，不参与引擎内部标识。
- 直接测试调度器时由测试代码在构造 `RequestState` 时指定，必须非 0，并且在同一个 `Scheduler` 内唯一。

## 直接提交请求

需要原始 token 时，直接提交 `Request`。`Delivery` 指定输出回调及其执行器，下面的非流式请求在调用方指定的 `poster` 上一次收到完整结果。`Submit` 成功返回表示请求已受理。

```cpp
auto submitted = engine.Submit(
    Request::Generate(TextPrompt{"Hello"}, params),
    Delivery{poster, [](RequestOutput output) {
      if (!output.error.ok()) return ReportError(output.error);
      ConsumeTokens(output.token_ids);
    }});
if (!submitted.ok()) ReportError(submitted.status());
```

## 类 API

### Engine

```cpp
struct EngineConfig {
  ModelConfig model;
  CacheConfig cache;
  SchedulerConfig scheduler;
  ExecutionConfig execution;
  ParallelConfig parallel;
};

struct EngineStats {
  SchedulerStats scheduler;          // 包含 kv_cache_usage
  std::size_t num_encoding = 0;      // 本引擎等待编码或正在编码的请求数
  std::size_t num_queued = 0;        // EngineLoop 提交队列长度
};

class Engine {
 public:
  static StatusOr<std::unique_ptr<Engine>> Create(EngineConfig config);
  static StatusOr<std::unique_ptr<Engine>> Create(
      EngineConfig config, std::shared_ptr<TokenizerService> tokenizers);

  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  [[nodiscard]] StatusOr<std::string> Generate(
      Prompt prompt, sampling::SamplingParams params = {});
  [[nodiscard]] Status Generate(
      Prompt prompt, sampling::SamplingParams params,
      std::function<Status(std::string_view)> on_text);

  [[nodiscard]] StatusOr<RequestHandle> Submit(Request request, Delivery delivery);
  EngineStats Stats() const;
  bool IsRunning() const noexcept;
  void SetFailureHook(std::function<void(Status)> hook);
  void RequestStop() noexcept;
  [[nodiscard]] Status WaitStopped();

 private:
  friend class test::EnginePeer;
  class Impl;
  explicit Engine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};
```

#### 创建与分词服务

`Engine::Impl` 持有引擎配置、分词服务、一个 `EngineLoop`、请求 ID 序列和在途任务计数。两种 `Create` 成功返回时循环都已启动。

| 入口 | 创建方式 | 停止责任 |
|---|---|---|
| `Create(config)` | 根据 `config.model` 创建一个引擎内共享的 `TokenizerService`，默认 2 个分词线程、队列上限 64，沿用服务端默认值 | 引擎负责停止和等待，初始化失败时也回收已创建的资源 |
| `Create(config, tokenizers)` | 复用调用方提供的服务，空指针返回 `InvalidArgumentError` | 调用方负责停止和等待，`Engine` 仅持有共享引用 |

#### Generate

两个重载都接受 `Prompt` 的全部三种输入（`TextPrompt`、`TokensPrompt`、`ChatPrompt`）。`Engine::Generate` 阻塞调用线程直到本次生成结束。`Request::Generate` 只构造请求，供异步调用方配置。

- 完整文本重载通过流式重载拼接所有片段，成功时返回完整字符串，零输出时返回空字符串。失败时返回错误状态。
- 流式重载在调用线程串行调用 `on_text`，只交付非空片段。`std::string_view` 仅在本次回调内有效。回调不得抛异常，返回 `OkStatus()` 继续生成，返回非 OK 则提前结束消费。空回调在提交前返回 `InvalidArgumentError`。
- 每次调用在当前线程创建一个 `StreamDetokenizer`。创建失败时直接返回错误。将 `Prompt` 中具体的文本、token ID 或聊天输入移入 `Request::Generate`，以 `Generation::Stream::kAuto` 启用流式输出和自动确认，再连同携带内部 `poster`、`on_output` 的 `Delivery` 调用一次 `Submit`。同步拒绝时立即返回该状态。
- 内部 `poster` 把任务放入本次调用的 FIFO 队列并唤醒调用线程。调用线程用条件变量等待任务，在锁外执行解码和用户回调。每次调用无需创建执行器线程。每批任务返回后自动确认 token，慢消费者沿用现有背压限制。
- 每批先用 `Feed` 处理新增 token，包括终态中的最后一批。成功结束时再调用一次 `Flush`，交付剩余内容。生成失败时返回 `output.error`，已交付的文本保留。
- `on_text` 返回错误时保存首个错误，若请求尚未结束则调用 `Cancel()`。后续任务照常消费到终态，不再调用 `on_text`。若最后一批或 `Flush` 时出错，本次终态处理完即可返回原错误。`Generate` 返回后不会再访问调用方的回调状态。
- 在普通调用线程使用 `Generate`。调度线程、分词工作线程和 HTTP 连接的 I/O 线程使用异步 `Submit`，避免阻塞请求所依赖的执行上下文。

#### Submit

`Submit` 可从任意线程调用，按以下顺序处理。

1. 引擎已停止时返回 `UnavailableError`。
2. 校验 `delivery` 中的 `poster`、`on_output`，以及请求的输入。仅生成请求校验采样参数。非空 `request_id` 与在途请求重复时同样返回 `InvalidArgumentError`。
3. 分配 ID，记录到达时间，创建句柄和交付上下文。根据输入类型选择下面两条路径之一。

   - 直接输入 token ID 时，同步校验 token 范围和上下文长度，构造 `RequestState` 并调用 `EngineLoop::Submit`。入队成功即受理，失败则直接返回错误。
   - 文本和聊天输入调用 `SubmitEncode`，同步拒绝时直接返回错误，编码任务入队成功即受理。编码完成后校验 token 和上下文长度，构造 `RequestState` 并调用 `EngineLoop::Submit`。此路径中编码失败、校验失败和循环拒绝入队均通过 `on_output` 交付终态。

- 两种输入路径共用编码后的校验规则。生成请求按提示词长度加 `sampling.max_tokens` 校验上下文，向量请求只计算提示词长度。
- 步骤 2 和 3 构成引擎的输入处理段（input processing）：校验 → 可选编码 → 构造 `RequestState`，对应 vLLM 的 `Processor` 角色；`TokenizerService` 是它的编码后端。

#### 监控与故障

- `Stats` 将 `EngineLoop` 发布的调度快照和队列长度与本引擎的编码计数组合。各字段独立读取，只用于监控。
- `IsRunning` 在尚未 `RequestStop`、且调度线程没有因错误退出时为 true。
- 调度线程因致命错误退出时，在调度线程上调用一次 `SetFailureHook` 设置的钩子，同一个错误也由 `WaitStopped` 返回。`ServeApp` 用钩子触发排空。

### Request

```cpp
struct Request {
  enum class Type { kGenerate, kEmbedding };
  using Input = Prompt;  // TextPrompt | TokensPrompt | ChatPrompt

  struct Generation {
    enum class Stream : std::uint8_t { kOff, kAuto, kManualAck };

    sampling::SamplingParams sampling{};
    Stream stream = Stream::kOff;
    std::optional<TokenId> eos_token_id;  // 覆盖分词器 EOS；空则用默认值
  };

  struct Embedding {};

  static Request Generate(Input prompt, sampling::SamplingParams params = {},
                          Generation::Stream stream = Generation::Stream::kOff);
  static Request Embed(Input prompt);

  Input prompt;
  std::string request_id;      // 可选调用方 ID；空则由引擎分配
  std::string cache_salt;
  int priority = 0;            // 值小者先调度，相同按到达时间
  std::variant<Generation, Embedding> task;

  Type type() const noexcept;  // 由 task 推导
};
```

- `Request::Generate` 构造生成任务，`Request::Embed` 构造向量任务。两者都支持文本、token ID 和聊天消息。`Input` 即 `Prompt` union：`TextPrompt` 和 `TokensPrompt` 是纯输入数据；`ChatPrompt` 携带聊天模板选项。编码选项（特殊 token、截断）不属于 prompt，是 `TokenizerService::EncodeAsync` 的参数。`cache_salt` 用于隔离前缀缓存。
- `request_id`、`eos_token_id`、`priority` 和 `cache_salt` 对齐 vLLM `EngineCoreRequest` 的字段词汇表。`Generation::Stream` 是 InferX 的交付扩展，vLLM 无对应物。
- `Generation::eos_token_id` 非空时在停止判断中取代全局 EOS 集合；为空时沿用 `Scheduler` 构造时传入的集合。
- `task` 是 `std::variant<Generation, Embedding>`。向量任务只有一个空的 `Embedding`，不可能带上采样参数或流式选项；`Generation::Stream` 取代原来互相约束的 `streaming` 和 `manual_ack` 两个开关。
- `Request` 只描述要计算什么：没有 ID、引擎状态和回调，可以拷贝。区分任务时读 `type()`，它由 `task` 推导，不单独保存。输出回调放在 `Delivery` 中随 `Submit` 传入。

### Delivery

```cpp
struct RequestOutput;

using OutputCallback = std::move_only_function<void(RequestOutput)>;

struct Delivery {
  TaskPoster poster;
  OutputCallback on_output;
};
```

- `Delivery` 描述这一次提交如何回报，不属于请求内容，所以作为 `Submit` 的参数而不是 `Request` 的字段。`poster` 和 `on_output` 必填，`Submit` 在分配 ID 前校验。
- `Delivery` 因持有 `std::move_only_function` 只能移动。编码回调和输出任务共享交付上下文，同一请求始终调用同一个 `on_output` 实例。

### RequestOutput

```cpp
using RequestId = std::uint64_t;
enum class FinishReason : std::uint8_t { kStopped, kLengthCapped, kAborted, kError };

struct RequestOutput {
  RequestId id = 0;
  std::string request_id;      // Request 携带的调用方 ID，可为空
  std::vector<TokenId> token_ids;
  std::vector<float> embedding;

  int num_prompt_tokens = 0;
  int num_output_tokens = 0;
  int num_cached_tokens = 0;

  std::optional<FinishReason> finish_reason;
  Status error;

  bool Finished() const noexcept { return finish_reason.has_value(); }
  RequestHandle Handle() const noexcept;
};
```

`Finished()` 判断**本次输出**是否为终态。消费者先检查 `error`，成功时处理当前批次，再根据 `Finished()` 收尾。引擎按下表构造输出。

| 情形 | `token_ids` | `embedding` | `finish_reason` | `error` |
|---|---|---|---|---|
| 流式增量 | 新增 token | 空 | `nullopt` | OK |
| 流式生成成功 | 尚未交付的最后一批，可为空 | 空 | `kStopped` 或 `kLengthCapped` | OK |
| 非流式生成成功 | 完整生成序列 | 空 | `kStopped` 或 `kLengthCapped` | OK |
| 向量计算成功 | 空 | 向量结果 | `kStopped` | OK |
| 用户取消生效 | 空 | 空 | `kAborted` | `CancelledError` |
| 引擎停机时仍在途 | 空 | 空 | `kAborted` | `UnavailableError` |
| 受理后编码、调度或执行失败 | 空 | 空 | `kError` | 具体的非 OK 状态 |

- `token_ids` 不含提示词。流式生成成功时，按顺序拼接所有批次即可得到完整生成序列，每个生成 token 只交付一次。取消或失败不撤回已投递的增量。
- 三个计数均为截至本次输出的累计值。`num_prompt_tokens` 取最终编码长度，`num_output_tokens` 统计已生成的 token，`num_cached_tokens` 取首次调度命中的提示词 token 数。未取得的计数为 0，抢占重算不重复计数。向量请求的 `num_output_tokens` 为 0。
- `Handle()` 返回与 `Submit` 相同的控制句柄副本，`Handle().Id() == id`。句柄只共享控制状态，保存它无需保留本批输出。
- 向量后端未提供结果时，以 `kError` 和 `Unimplemented` 结束。若后端已返回具体错误，保留原错误。

### RequestHandle

```cpp
class RequestHandle {
 public:
  RequestId Id() const noexcept;
  void Cancel() const noexcept;
  bool IsFinished() const noexcept;
  std::int64_t PendingTokens() const noexcept;
  void Acknowledge(std::int64_t token_count) const noexcept;

 private:
  friend class Engine;
  struct Impl;
  explicit RequestHandle(std::shared_ptr<Impl> impl);
  std::shared_ptr<Impl> impl_;
};
```

- 句柄可复制、可跨线程使用。丢弃句柄不会取消请求，句柄也不会延长引擎或调度状态的生命周期。
- `Cancel()` 幂等。编码回调在提交调度器前检查取消，若已取消则跳过入队，直接交付取消终态。已入队的请求由调度线程在 `Schedule()` 开头处理取消。完成先发生时，取消不改变结果。
- `IsFinished()` 表示引擎已确定终态。此时执行器里可能还有未消费的增量，回调内须用 `output.Finished()` 判断当前批次是否为最后一批。
- 取消和确认通过弱引用唤醒调度线程。终态后的取消和迟到的确认不得访问已销毁的调度器。
- 仅流式生成累计未确认数。每次投递前加上 `output.token_ids.size()`，包括终态携带的 token。默认在回调返回后自动扣减。手动模式（`Generation::Stream::kManualAck`）下，消费者写完或丢弃每个非空批次后调用一次 `Acknowledge(n)`，`n` 取本批大小，不能使用累计的 `num_output_tokens`。空批次无需确认。
- 调度线程在每步开始前比较未确认数和 `SchedulerConfig::max_pending_tokens`，这是引擎级配置。达到上限时暂停该请求，降到上限的一半或以下时恢复。暂停的请求保留 KV 和已计算 token 数，只是不被调度。上限不大于 0 时关闭此机制。
- 暂停期间消费者必须持续确认或取消。终态投递不等待最后一批的确认，HTTP 写入排空由端点负责。

### RequestState

`RequestState` 是引擎内部的可移动类型，只接收已编码的输入。生成和向量请求共用此类型，调度器通过 `Request::Type` 选择执行路径。入队时它携带交付上下文。`EngineLoop` 在准入时取出回调并按 ID 保存，调度器只需访问流式配置和共享控制状态。以下声明省略这些内部绑定方法。

```cpp
enum class RequestStatus : std::uint8_t { kWaiting, kRunning, kFinished };

class RequestState {
 public:
  RequestState(RequestId id, std::vector<TokenId> tokens, Request::Type type,
               sampling::SamplingParams sampling = {},
               std::string cache_salt = {}, int priority = 0,
               double arrival_time = 0.0);
  RequestState(RequestState&&) noexcept;
  RequestState& operator=(RequestState&&) noexcept;
  RequestState(const RequestState&) = delete;
  RequestState& operator=(const RequestState&) = delete;

  RequestId GetRequestId() const noexcept;
  Request::Type GetType() const noexcept;
  const sampling::SamplingParams& GetSamplingParams() const noexcept;
  double ArrivalTime() const noexcept;
  const std::string& CacheSalt() const noexcept;
  int Priority() const noexcept;  // RequestQueue 的排序键之一
  absl::Span<const TokenId> Prompt() const noexcept;
  absl::Span<const TokenId> Output() const noexcept;
  absl::Span<const TokenId> AllTokenIds() const noexcept;
  int NumPromptTokens() const noexcept;
  int NumOutputTokens() const noexcept;
  int NumTokens() const noexcept;

  RequestStatus GetStatus() const noexcept;
  bool CancelRequested() const noexcept;
  std::int64_t PendingTokens() const noexcept;
  Status MarkRunning();
  Status Preempt();
  Status AppendOutput(absl::Span<const TokenId> token_ids);
  Status Finish(FinishReason reason, Status error = OkStatus());
  void SetEmbedding(std::vector<float> embedding);

  bool IsPaused() const noexcept;
  void SetPaused(bool paused) noexcept;
  int NumComputedTokens() const noexcept;
  void SetNumComputedTokens(int computed);
  int NumCachedTokens() const noexcept;  // 首次调度前为 -1
  void SetNumCachedTokens(int cached);
  int NumPreemptions() const noexcept;
};
```

- 提示词和生成 token 共用连续存储。`Prompt()`、`Output()` 和 `AllTokenIds()` 返回借用视图，只在本次调度操作中使用。
- `AppendOutput` 仅在生成请求处于 running 时追加 token。调度器追加后检查停止条件。若本步结束，将尚未交付的 token 写入成功终态。若仍在运行，只有流式请求产生增量。向量路径使用 `SetEmbedding` 保存后端结果。
- `Finish` 只记录内部终态，重复调用返回 `FailedPrecondition`。调度器负责回收 KV 并生成输出，`EngineLoop` 负责投递。已受理但尚未进入调度队列的请求若失败，引擎直接通过同一交付上下文完成请求。

| 调用 | 记录的结局 |
|---|---|
| `Finish(kStopped)`、`Finish(kLengthCapped)` | 原样记录，内部状态为 OK |
| `Finish(kAborted, reason)` | `kAborted`，内部状态为 `reason`，缺省是 `CancelledError` |
| 其他组合，`error` 非 OK | `kError`，内部状态为 `error` |
| 其他组合，`error` 为 OK | `kError`，内部状态为 `InternalError` |

状态只能按下面的方向流转，暂停是独立于状态的标志。任意非终态都可以直接 `Finish`。

```
kWaiting ──MarkRunning──▶ kRunning ──Finish──▶ kFinished
   ▲                         │
   └────────Preempt──────────┘
```

`Preempt` 把已计算 token 数归零、抢占次数加一，输出保留。

### TaskPoster 与 TokenizerService

```cpp
using Task = std::move_only_function<void()>;
using TaskPoster = std::function<void(Task)>;

class TokenizerService {
 public:
  static StatusOr<std::shared_ptr<TokenizerService>> Create(
      const ModelConfig&, std::size_t workers, std::size_t queue_limit);
  static StatusOr<std::shared_ptr<TokenizerService>> CreateForTest(
      std::shared_ptr<Tokenizer>, std::size_t queue_limit);

  Status SubmitEncode(Prompt prompt,
      std::function<void(StatusOr<std::vector<TokenId>>)> on_done,
      EncodeOptions options = {});
  EncodeAwaitable EncodeAsync(Prompt prompt, TaskPoster poster,
                              EncodeOptions options = {});
  StatusOr<std::string> Decode(std::span<const TokenId> ids, bool skip_special_tokens = true);
  StatusOr<StreamDetokenizer> CreateStreamDetokenizer();
  VocabInfo vocab_info() const;
  void RequestStop();
  void WaitStopped();
};

class StreamDetokenizer {
 public:
  explicit StreamDetokenizer(std::shared_ptr<Tokenizer> tokenizer);
  std::string Feed(std::span<const TokenId> tokens);
  std::string Flush();
};
```

- 通过 `poster(std::move(task))` 投递任务。`TaskPoster` 可以复制，每个 `Task` 只能移动，必须恰好执行一次。定时器由需要延时的调用方管理。
- `TaskPoster` 可从任意线程调用。它没有返回错误的通道，适配器必须保证可靠投递，执行器须保持运行直到所有终态任务执行完毕。底层若只接受可复制闭包，可在适配层用 `shared_ptr<Task>` 包装任务。测试可用 `TaskPoster poster = [](Task task) { task(); };` 内联执行。
- `SubmitEncode` 返回非 OK 时不调用 `on_done`，返回 OK 后在分词线程上恰好调用一次。已受理的编码在停机期间也会回调，所以 `WaitStopped` 返回后不再有编码回调在途。
- `EncodeAsync` 是 `SubmitEncode` 之上的协程封装，要求 `poster` 非空。拒绝时同步完成，受理后经 `poster` 恢复等待的协程。
- `EncodeOptions` 只作用于 `TextPrompt`。`ChatPrompt` 渲染结果始终按 `add_special_tokens=false` 编码（模板自带特殊 token），`TokensPrompt` 不经过 `Encode`，仅对照词表做范围校验后直通。
- `CreateStreamDetokenizer` 在调用线程上懒加载解码器，所以可能失败。解码器是每线程实例，在消费 token 的线程上创建，每个流式请求一个。使用流式解码器时，执行器须保证同一请求的回调固定在同一线程。
- 分词失败按请求交付，服务本身没有终态错误，所以 `WaitStopped` 返回 `void`。

### EngineLoop

`EngineLoop` 是引擎内部唯一驱动调度器的组件。它持有提交队列、调度线程、模型执行器和请求的输出回调。生产环境由 `Run` 循环调用 `StepOnce`，测试可在未启动线程时单独驱动同一个方法。

```cpp
class EngineLoop {
 public:
  using StepExecutor = std::move_only_function<
      StatusOr<ModelRunnerOutput>(const SchedulerOutput&)>;

  static StatusOr<std::unique_ptr<EngineLoop>> Create(const EngineConfig& config);
  ~EngineLoop();

  [[nodiscard]] Status Submit(RequestState&& request);  // 失败时不移走
  EngineStats Stats() const;
  bool IsRunning() const noexcept;
  void SetFailureHook(std::function<void(Status)> hook);
  void RequestStop() noexcept;
  [[nodiscard]] Status WaitStopped();

 private:
  friend class test::EngineLoopPeer;
  void Run();
  Status StepOnce();
  void DrainIncoming();
  void DispatchOutputs();
  void PublishStats();
  void WaitForWork(std::uint64_t observed_epoch);
  void Notify();
  void FinishAll(FinishReason reason, Status error);

  std::unique_ptr<ModelRunner> runner_;
  std::unique_ptr<Scheduler> scheduler_;
  StepExecutor execute_;

  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<RequestState> incoming_;
  std::uint64_t wake_epoch_ = 0;
  bool stopping_ = false;
  std::thread thread_;
};
```

- `Create` 先创建 `ModelRunner`，再用它的 `AttentionRuntime` 构造 `Scheduler`，绑定 `execute_` 后启动调度线程。析构前先停止并等待线程退出。成员按声明的逆序销毁，保证调度器释放 KV 时模型仍存活。
- `Submit` 可从任意线程调用。它在同一临界区检查停止标记和队列容量、绑定弱引用唤醒目标并入队，成功后唤醒循环。停止或队满分别返回 `UnavailableError` 和 `ResourceExhaustedError`。取消和确认直接更新句柄状态并唤醒循环，无需占用提交队列容量。
- `DrainIncoming` 在锁内交换出待提交请求，在锁外逐个调用 `Scheduler::AddRequest`。成功时按 ID 保存对应的 `poster` 和 `on_output`。拒绝时只向本次提交的回调交付 `kError`，保留同 ID 旧请求的关联。单个请求准入失败不终止循环。

#### 单步执行

```cpp
Status EngineLoop::StepOnce() {
  DrainIncoming();
  INFERX_ASSIGN_OR_RETURN(auto plan, scheduler_->Schedule());
  if (!plan.IsEmpty()) {
    INFERX_ASSIGN_OR_RETURN(auto result, execute_(plan));
    INFERX_RETURN_IF_ERROR(scheduler_->UpdateFromOutput(plan, result));
  }
  DispatchOutputs();
  PublishStats();
  return OkStatus();
}
```

- 仅含 `finished_request_ids` 或 `preempted_request_ids` 的计划仍需交给模型执行器清理各 rank 的持久批次。使用 `plan.IsEmpty()` 判断，不能只检查 `plan.scheduled.empty()`。
- 即使计划为空，也要在本轮交付取消等已产生的输出。`DispatchOutputs` 调用 `Scheduler::TakeOutputs` 取回 `RequestOutput`，经 `OutputProcessor` 做请求级加工后逐条按 ID 查找回调，更新流式未确认数，调用 `poster`。终态任务持有回调所需的上下文，投递后移除循环中的关联。
- `PublishStats` 在调度线程读取 `Scheduler::Stats()` 并发布快照。其他线程只读取快照和受保护的队列长度。

#### 等待与退出

- `Run` 有工作时持续执行单步。每轮在处理请求前记录唤醒序号。没有可推进的工作时，`WaitForWork` 在同一互斥锁下检查停止标记、提交队列和序号变化，再决定是否等待。`Notify` 在锁内递增序号并通知，避免取消或确认恰好发生在检查与入睡之间时丢失唤醒。
- `HasSchedulableRequests()` 为真时继续驱动下一步，包括清理模型状态。若运行槽全部被暂停请求占用且无需清理，等待队列非空也要休眠。KV 暂时不足且本步没有进展时，等待能改变资源状态的事件。单个请求即使独占整个 KV 池也无法执行时，应报告容量错误，避免无限等待。
- 正常停机关闭入队入口，当前模型调用返回后，对仍在途的请求执行 `FinishAll(kAborted, UnavailableError(...))`。致命错误关闭入口并执行 `FinishAll(kError, status)`，随后在调度线程上触发一次故障钩子。`WaitStopped` 返回同一故障状态。
- `EngineLoop::FinishAll` 处理尚未准入的请求，并调用 `Scheduler::FinishAll` 结束等待和运行中的请求。退出前执行 `DispatchOutputs` 和 `PublishStats`，保留已产生的终态，避免重复交付。

### OutputProcessor

`OutputProcessor` 是 `EngineLoop` 的输出加工组件，只由调度线程访问，对应 vLLM 的同名角色。它持有每个请求的输出状态——增量分词器（兼做 stop 字符串检查）和按需的 logprob 处理位置——对 `Scheduler::TakeOutputs` 产出的 `RequestOutput` 做投递前的加工。

```cpp
class OutputProcessor {
 public:
  void Admit(const RequestState& request);        // AddRequest 成功时建立状态
  void Drop(RequestId id);                        // 终态投递后回收
  // 加工一批待投递输出：stop 字符串、request_id 回填、logprob。
  void Process(std::vector<RequestOutput>& outputs);
};
```

- 输入态（`RequestState`）只管调度，输出态只管交付；`RequestOutput` 的装配（token 批次、计数、结束原因）仍归 `Scheduler`，`OutputProcessor` 只做依赖分词器或请求级状态的加工。
- stop 字符串在 `OutputProcessor` 检查：命中时截断本批 token、改写为 `FinishReason::kStopped` 终态，并向 `Scheduler` 注册停止（与取消走同一条路径，但完成原因为 `kStopped`）。EOS、`stop_token_ids` 和长度上限是 token 级条件，仍在 `Scheduler` 内判断。
- `request_id` 在这里回填，调度路径不需要携带这个字符串。
- `Generate` 的 `on_text` 解码仍在调用线程上用调用方自己的 `StreamDetokenizer`；`OutputProcessor` 的 detokenizer 只为 stop 字符串服务，两者互不相干。

### Scheduler

`Scheduler` 是单线程调度器。其所有方法由同一线程调用。它管理等待队列、运行集合、KV 分配、抢占和请求状态，输出缓存在内部，用户回调由 `EngineLoop` 投递。

```cpp
class Scheduler {
 public:
  Scheduler(SchedulerConfig config, std::vector<TokenId> eos_token_ids,
            attn::AttentionRuntime& attention);
  ~Scheduler();

  Status AddRequest(RequestState&& request);  // 失败时不移走
  StatusOr<SchedulerOutput> Schedule();
  Status UpdateFromOutput(const SchedulerOutput& plan, const ModelRunnerOutput& result);
  std::vector<RequestOutput> TakeOutputs();
  void FinishAll(FinishReason reason, Status error);

  bool HasRequests() const;
  bool HasSchedulableRequests() const;
  SchedulerStats Stats() const;

 private:
  void ProcessCancelled();
  void RefreshPaused();
  bool PreemptNewestAfter(std::size_t keep, std::vector<RequestId>* preempted);
  Status FinishRequest(RequestState& request, FinishReason reason, Status error);

  RequestQueue waiting_;
  std::vector<RequestState> running_;
  std::vector<RequestOutput> outputs_;
  std::vector<RequestId> pending_finish_notifications_;
};
```

- `AddRequest` 校验初始状态、ID 唯一性和等待队列容量。`Schedule` 先处理取消，再按未确认 token 数刷新暂停标记，最后根据 token 预算、可用运行槽和 KV 容量生成本步计划。
- `UpdateFromOutput` 只接受与本步计划匹配的结果。它更新计算进度，处理模型输出和停止条件，将增量或终态写入 `outputs_`。抢占后的重算不再次交付已有 token。
- `FinishRequest` 从调度集合移除请求，回收其 KV，记录终态并追加唯一的终态输出。另行记录需要通知模型清理的 ID。`FinishAll` 对仍在等待和运行的请求执行相同操作。
- `TakeOutputs` 按生成顺序移出并清空输出缓冲。它独立于发给模型的 `SchedulerOutput`，连续调用不会重复取到同一批结果。
- `HasRequests` 表示是否仍有等待或运行请求。`HasSchedulableRequests` 判断当前是否能推进调度或执行待清理通知。等待项必须未暂停且有可用运行槽才能参与准入。

### RequestQueue

```cpp
class RequestQueue {
 public:
  explicit RequestQueue(std::size_t capacity);
  Status Push(RequestState&& request);         // 满时不移动，调用方仍可 Finish
  void PushFront(RequestState request);        // 已出队的请求放回队首，不受容量限制
  StatusOr<RequestState> Pop();                // 按 (priority, 到达时间) 取首个未暂停项
  std::vector<RequestState> TakeCancelled();   // 取出已请求取消的项
  std::vector<RequestState> TakeAll();         // 取出全部，含暂停项
  bool HasUnpaused() const;
  bool empty() const;
  std::size_t size() const;
  std::size_t capacity() const;
};
```

`RequestQueue` 是调度线程独占的内部类型，不对外承诺。`Pop` 跳过暂停项，先按 `Request::priority`（值小者优先）再按到达时间取项；priority 全部为 0 时退化为 FCFS。暂停与否由 `Scheduler::RefreshPaused` 写在 `RequestState` 上，队列只读取标志。

### StepExecutor

`EngineLoop::StepExecutor` 是一次同步执行的函数类型，接收借用的 `SchedulerOutput` 并返回 `StatusOr<ModelRunnerOutput>`。生产环境直接在 `EngineLoop` 初始化时绑定已有的 `ModelRunner::ExecuteModel`。

```cpp
execute_ = [runner = runner_.get()](const SchedulerOutput& plan) {
  return runner->ExecuteModel(plan);
};
```

执行器须在返回前完成对本步借用视图的读取。跨 rank 协同由 `ModelRunner` 负责。执行器返回非 OK 时，循环按致命错误处理，避免重试可能已部分更新的模型状态。

#### 测试注入

调度策略测试直接构造 `Scheduler` 并按顺序调用 `AddRequest → Schedule → UpdateFromOutput → TakeOutputs`。循环测试使用 CPU attention runtime 和可注入的函数，例如第三次执行时返回错误。

```cpp
EngineLoop::StepExecutor execute =
    [calls = 0](const SchedulerOutput& plan) mutable -> StatusOr<ModelRunnerOutput> {
      if (++calls == 3) return InternalError("injected failure");
      ModelRunnerOutput result;
      for (const auto& item : plan.scheduled) {
        result.samples.push_back(
            SampledTokens{.request_id = item.request_id, .token_ids = {7}});
      }
      return result;
    };
```

- `test::EngineLoopPeer` 在测试代码中组装调度器和执行函数。确定性测试直接调用 `StepOnce`，线程测试启动 `Run` 验证唤醒、停机和故障排空。同一实例只能由一处驱动。测试夹具提供的 attention runtime 必须比调度器活得更久。
- `test::EnginePeer` 将测试用循环和分词服务注入 `Engine`。服务层测试注入已组装的引擎。生产接口无需暴露调度器或测试工厂。

### 文件组织

| 位置 | 内容 |
|---|---|
| `include/inferx/engine/engine.h` | `Engine`、`EngineConfig` 和对外统计快照 |
| `include/inferx/engine/request.h`、`request_types.h` | 请求、交付、句柄、输出和共享枚举 |
| `include/inferx/core/task_poster.h` | `Task` 和 `TaskPoster` |
| `src/engine/engine.cc` | `Engine::Impl`、同步文本生成、受理和分词衔接 |
| `src/engine/engine_loop.h`、`engine_loop.cc` | 提交队列、调度线程、`StepExecutor` 和输出交付 |
| `src/engine/output_processor.h`、`output_processor.cc` | 请求级输出状态：stop 字符串检查、`request_id` 回填、logprob 加工 |
| `src/engine/scheduler.*`、`request_state.*`、`request_queue.*` | 内部调度策略、请求运行状态和等待队列 |

`SchedulerStats` 的值类型放在公共统计声明中，避免 `engine.h` 依赖内部调度器头文件。迁移内部头文件时同步更新测试和引擎内的引用。

### HTTP 服务

```cpp
struct ServingDeps {
  TokenizerService& tokenizers;
  ServerState& state;
  Engine* engine = nullptr;             // 为空时不注册推理路由
  std::string served_model_name;
  sampling::SamplingParams default_sampling;
  std::uint32_t default_completion_max_tokens = 16;
};

class HttpServer {
 public:
  HttpServer(ServerConfig config, ServingDeps deps);
  ~HttpServer();
  [[nodiscard]] Status Run();           // 阻塞到排空完成
  void Shutdown();                      // 任意线程，幂等
 private:
  class Impl;
};

class ServeApp {
 public:
  static StatusOr<std::unique_ptr<ServeApp>> Create(const ServeConfig& config);
  ~ServeApp();
  Status Run();
  void Shutdown();
 private:
  class Impl;
};
```

- `ServeApp` 通过 `Engine::Create(config, tokenizers)` 向引擎注入共享分词服务。推理端点使用 `Submit`，并用连接的 `TaskPoster` 构造 `Delivery`。`HttpServer` 借用这些依赖。分词服务和引擎由 `ServeApp` 负责停止。
- `Run()` 阻塞调用线程直到排空完成，`Shutdown()` 可从任意线程发起排空。
- `default_sampling` 仅对生成端点生效。`default_completion_max_tokens` 只在 completions 端点使用，是请求未给出 `max_tokens` 时的兜底。
- 端点从 `RequestHandle::Id()` 或 `output.id` 取响应 ID，自行记录 `created`，用终态的累计计数生成用量。同步拒绝读取 `submitted.status()`，异步失败读取 `output.error`。
- 端点收到终态并排空写队列后释放连接相关状态。已开始流式响应时，通过流内错误消息报告失败。

## 使用示例

### C++ 流式生成

复用已创建的 `Engine`。调用方只需设置采样参数并消费文本。输出失败时返回错误，引擎负责取消和收尾。

```cpp
Status Generate(Engine& engine, std::string prompt, std::ostream& out) {
  sampling::SamplingParams params;
  params.temperature = 0;
  params.max_tokens = 32;

  return engine.Generate(TextPrompt{std::move(prompt)}, params,
      [&out](std::string_view text) {
        out << text << std::flush;
        if (!out) return InternalError("failed to write generated text");
        return OkStatus();
      });
}
```

### 聊天生成

`ChatPrompt` 沿用分词服务的聊天模板选项，渲染结果始终不添加特殊 token，也支持流式重载。

```cpp
auto reply = engine.Generate(ChatPrompt{messages_json}, params);
if (!reply.ok()) return reply.status();
std::cout << *reply << '\n';
```

### 输入 token ID 或请求向量

直接输入 token ID 时跳过分词。向量请求使用同一提交入口，从 `embedding` 读取结果。

```cpp
auto submitted = engine.Submit(
    Request::Generate(TokensPrompt{{42, 17}}, params),
    Delivery{poster, [](RequestOutput output) {
      if (!output.error.ok()) return ReportError(output.error);
      ConsumeTokens(output.token_ids);
    }});
if (!submitted.ok()) ReportError(submitted.status());
```

```cpp
auto submitted = engine.Submit(
    Request::Embed(TextPrompt{"hello"}),
    Delivery{poster, [](RequestOutput output) {
      if (!output.error.ok()) return ReportError(output.error);
      ConsumeVector(output.embedding);
    }});
if (!submitted.ok()) ReportError(submitted.status());
```

### HTTP 流式响应与断连取消

以下为连接 I/O 线程上的伪代码。`disconnected` 是断连时触发的 `std::stop_token`。`response` 串行写入，断连后丢弃数据。`Enqueue` 在写完或丢弃一批 token 后执行一次确认，`Finish` 把终态排在此前的写操作之后。

```cpp
if (disconnected.stop_requested()) co_return;

using Stream = Request::Generation::Stream;
auto request = Request::Generate(ChatPrompt{messages_json}, params, Stream::kManualAck);
auto delivery = Delivery{MakeTaskPoster(connection), [response](RequestOutput output) {
  if (!output.token_ids.empty()) {
    auto count = static_cast<std::int64_t>(output.token_ids.size());
    response->Enqueue(std::move(output.token_ids),
                      [handle = output.Handle(), count] {
                        handle.Acknowledge(count);
                      });
  }
  if (output.Finished()) response->Finish(std::move(output));
}};

auto submitted = engine.Submit(std::move(request), std::move(delivery));
if (!submitted.ok()) {
  if (!disconnected.stop_requested()) response->Reject(submitted.status());
  co_return;
}
std::stop_callback cancel(disconnected, [handle = *submitted] { handle.Cancel(); });
co_await response->WaitFinishedAndDrained();
```

若断连发生在提交期间，注册 `std::stop_callback` 时会立即调用 `Cancel()`。断连后仍须消费终态并排空写队列。`WaitFinishedAndDrained` 也要处理终态在等待开始前就已到达的情形。

## 暂不提供

相对现有代码，以下能力被移除或合并，实现时不保留：

- `kPreempted` 状态和 `MarkWaiting`：并入 `Preempt`，被抢占的请求直接回到 waiting。
- `Scheduler::PopFinished`、`AbortRequests`、`SetPaused` 和 `IsPaused`：由终态输出、`RequestHandle::Cancel` 和 `Scheduler::RefreshPaused` 取代。
- 旧版 `Request` 的 `StopReason` 暂不保留，具体停止原因属于输出。`Priority` 和 `EosTokenId` 以 vLLM 语义回归：优先级和 EOS 覆盖都是请求参数（`Request::priority`、`Generation::eos_token_id`）。
- `CompletionStream`、`EmbeddingStream`、`SessionFailurePhase`、`EngineCore` 和 `CommandQueue`：由 `Engine` 的请求入口、`EngineLoop` 内置的提交队列和 `on_output` 取代。
- vLLM 的 EngineCore 进程隔离（ZMQ 边界）不引入：单进程内 `Delivery`/`TaskPoster`/`RequestHandle` 的内存交付契约更轻，且天然支持背压。
- vLLM 的 async scheduling（第 N 步调度与第 N-1 步 GPU 执行 overlap）暂不引入，属于后续性能优化项而非结构差异。
- `SamplingParams.n` 的并行采样 fan-out、LoRA、structured output 和多模态输入暂不引入。

暂不单独提供协程版的生成入口。需要对接事件循环时使用 `Submit` 和 `TaskPoster`。

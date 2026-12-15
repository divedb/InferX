// Engine-loop tests: the real command queue + scheduler + output
// processor over a CPU attention runtime (the reference backend, the
// same fixture shape as scheduler_test.cc), driven by canned step
// executors. Deterministic cases call StepOnce directly; the Run()
// cases exercise the thread, the condvar wake-up, and cross-thread
// event delivery.

#include "inferx/engine/engine_loop.h"

#include <atomic>
#include <chrono>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "absl/synchronization/mutex.h"
#include "gtest/gtest.h"
#include "inferx/config/scheduler_config.h"
#include "inferx/core/status.h"
#include "inferx/core/task_poster.h"
#include "inferx/engine/request.h"
#include "inferx/engine/scheduler.h"
#include "inferx/ops/attention/registry.h"
#include "inferx/ops/attention/runtime.h"
#include "inferx/ops/attention/spec.h"

namespace inferx {
namespace {

constexpr TokenId kEos = 99;
constexpr TokenId kToken = 7;
constexpr int64_t kBlockSize = 4;

attn::AttentionSpec LayerSpec() {
  attn::AttentionSpec spec;
  spec.params = attn::DenseParams{.num_q_heads = 4, .num_kv_heads = 1, .head_dim = 8};
  spec.q_dtype = DataType::kBFloat16;
  spec.kv_dtype = DataType::kBFloat16;
  return spec;
}

std::unique_ptr<attn::AttentionRuntime> MakeRuntime() {
  auto registry = std::make_unique<attn::BackendRegistry>();
  attn::RegisterBuiltinBackends(*registry);
  attn::AttentionConfig config;
  config.block_size = kBlockSize;
  config.max_model_len = 4096;
  config.max_seqs = 256;
  config.max_batch_tokens = 4096;
  config.cache_bytes_budget = 64 * 256;  // 64 blocks x 256 bytes.
  config.device = Device::Cpu();
  config.enable_prefix_caching = false;
  config.forced_backend = "reference";
  const std::vector<attn::AttentionSpec> specs{LayerSpec(), LayerSpec()};
  return std::move(
      attn::AttentionRuntime::Create(std::move(registry), config, specs).value());
}

TaskPoster InlinePoster() {
  TaskPoster poster;
  poster.post = [](std::function<void()> fn) { fn(); };
  poster.post_after = [](std::function<void()> fn, double) { fn(); };
  return poster;
}

/// The canned executor: one token per scheduled request per step, with
/// optional failure injection. Samples for requests still inside their
/// prompt are dropped by the scheduler, so always emitting is safe.
class EchoExecutor final : public StepExecutor {
 public:
  explicit EchoExecutor(TokenId token) : token_(token) {}

  void FailAfter(int steps) { fail_after_ = steps; }

  StatusOr<ModelRunnerOutput> Execute(const SchedulerOutput& step) override {
    if (fail_after_ >= 0 && ++executed_ > fail_after_) {
      return InternalError("injected executor failure");
    }
    ModelRunnerOutput result;
    for (const ScheduledRequest& scheduled : step.scheduled) {
      result.samples.push_back(
          SampledTokens{.request_id = scheduled.request_id, .token_ids = {token_}});
    }
    return result;
  }

 private:
  TokenId token_;
  int fail_after_ = -1;
  int executed_ = 0;
};

/// A poster that queues work instead of running it inline, then runs
/// everything on demand — the loop's events land on this queue from
/// the engine thread, and the test drains it. This exercises the
/// cross-thread delivery path (the engine thread never runs the
/// consumer's resumption).
class QueuedPoster {
 public:
  TaskPoster poster() {
    TaskPoster p;
    p.post = [this](std::function<void()> fn) {
      absl::MutexLock lock(&mu_);
      work_.push_back(std::move(fn));
    };
    p.post_after = [this](std::function<void()> fn, double) {
      absl::MutexLock lock(&mu_);
      work_.push_back(std::move(fn));
    };
    return p;
  }

  void Drain() {
    std::vector<std::function<void()>> taken;
    {
      absl::MutexLock lock(&mu_);
      taken.swap(work_);
    }
    for (auto& fn : taken) fn();
  }

 private:
  absl::Mutex mu_;
  std::vector<std::function<void()>> work_ ABSL_GUARDED_BY(mu_);
};

class EngineLoopTest : public ::testing::Test {
 protected:
  EngineLoopTest()
      : runtime_(MakeRuntime()),
        loop_(std::make_unique<EngineLoop>(
            SchedulerConfig{}, std::vector<TokenId>{kEos}, *runtime_,
            std::make_unique<EchoExecutor>(kToken))) {}

  /// Pushes a submit command and returns the consumer stream.
  RequestStream Submit(RequestId id, std::vector<TokenId> prompt,
                       std::uint32_t max_tokens, TaskPoster poster) {
    sampling::SamplingParams params;
    params.max_tokens = max_tokens;
    RequestState request{id, std::move(prompt), std::move(params)};
    return loop_->Submit(std::move(request), std::move(poster)).value();
  }

  /// Drives StepOnce until the scheduler is empty or a bound fires.
  /// Returns the first fatal status if any.
  Status RunToQuiescence(int max_steps = 64) {
    for (int i = 0; i < max_steps; ++i) {
      const Status step = loop_->StepOnce();
      if (!step.ok()) return step;
      if (loop_->stop_requested()) return OkStatus();
      if (!loop_->scheduler().HasRequests()) return OkStatus();
    }
    return InternalError("engine loop did not reach quiescence");
  }

  std::optional<StreamEvent> Take(RequestStream& stream) {
    auto next = stream.Next();
    if (!next.await_ready()) return std::nullopt;
    return next.await_resume();
  }

  /// Collects a stream to its terminal: drains the poster (whose queue
  /// receives the engine thread's event deliveries), takes events as
  /// they arrive, and fails after `timeout_seconds`. Returns the
  /// terminal; `tokens` accumulates the token batches.
  std::optional<StreamEvent> CollectStream(RequestStream& stream,
                                           QueuedPoster& poster,
                                           std::vector<TokenId>& tokens,
                                           int timeout_seconds = 5) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(timeout_seconds);
    for (;;) {
      poster.Drain();
      while (auto event = Take(stream)) {
        if (event->terminal) return event;
        tokens.insert(tokens.end(), event->tokens.begin(), event->tokens.end());
      }
      if (std::chrono::steady_clock::now() >= deadline) return std::nullopt;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  std::unique_ptr<attn::AttentionRuntime> runtime_;
  std::unique_ptr<EngineLoop> loop_;
};

// ---- Deterministic StepOnce paths ---------------------------------------

TEST_F(EngineLoopTest, SubmitRunsToLengthTerminal) {
  RequestStream stream = Submit(1, {1, 2, 3}, /*max_tokens=*/2, InlinePoster());
  ASSERT_TRUE(RunToQuiescence().ok());

  // Two token batches, then the terminal with the prompt size.
  auto first = Take(stream);
  ASSERT_TRUE(first.has_value());
  EXPECT_FALSE(first->terminal);
  EXPECT_EQ(first->tokens, (std::vector<TokenId>{kToken}));
  auto second = Take(stream);
  ASSERT_TRUE(second.has_value());
  EXPECT_EQ(second->tokens, (std::vector<TokenId>{kToken}));
  auto terminal = Take(stream);
  ASSERT_TRUE(terminal.has_value());
  EXPECT_TRUE(terminal->terminal);
  EXPECT_EQ(terminal->reason, FinishReason::kLengthCapped);
  EXPECT_EQ(terminal->num_prompt_tokens, 3);
  EXPECT_TRUE(terminal->error.ok());
  EXPECT_TRUE(stream.finished());
}

TEST_F(EngineLoopTest, EosTokenStopsGeneration) {
  // The executor echoes kEos: the first sampled token finishes the
  // request with kStopped.
  loop_ = std::make_unique<EngineLoop>(
      SchedulerConfig{}, std::vector<TokenId>{kEos}, *runtime_,
      std::make_unique<EchoExecutor>(kEos));
  RequestStream stream = Submit(1, {1, 2}, /*max_tokens=*/10, InlinePoster());
  ASSERT_TRUE(RunToQuiescence().ok());

  auto token_event = Take(stream);
  ASSERT_TRUE(token_event.has_value());
  EXPECT_EQ(token_event->tokens, (std::vector<TokenId>{kEos}));
  auto terminal = Take(stream);
  ASSERT_TRUE(terminal.has_value());
  EXPECT_EQ(terminal->reason, FinishReason::kStopped);
  EXPECT_EQ(terminal->num_prompt_tokens, 2);
}

TEST_F(EngineLoopTest, CancelBeforeExecutionFinishesAborted) {
  QueuedPoster poster;
  RequestStream stream = Submit(1, {1, 2, 3}, /*max_tokens=*/8, poster.poster());
  stream.Cancel();

  // One step drains both commands: submit is admitted, then aborted
  // before anything executes. The plan is empty, but the finish pass
  // still delivers the terminal (the P0-3 shape).
  ASSERT_TRUE(loop_->StepOnce().ok());
  poster.Drain();

  auto terminal = Take(stream);
  ASSERT_TRUE(terminal.has_value());
  EXPECT_TRUE(terminal->terminal);
  EXPECT_EQ(terminal->reason, FinishReason::kAborted);
  EXPECT_FALSE(Take(stream).has_value());
}

TEST_F(EngineLoopTest, CancelAfterOneTokenFinishesAborted) {
  const auto free = runtime_->BlockPool()->NumFreeBlocks();
  RequestStream stream = Submit(1, {1, 2, 3}, /*max_tokens=*/8, InlinePoster());
  ASSERT_TRUE(loop_->StepOnce().ok());

  EXPECT_LT(runtime_->BlockPool()->NumFreeBlocks(), free);
  // One token out, then the consumer cancels.
  auto token_event = Take(stream);
  ASSERT_TRUE(token_event.has_value());
  EXPECT_EQ(token_event->tokens, (std::vector<TokenId>{kToken}));
  stream.Cancel();

  // The next step drains the cancel; the scheduler has no requests, so
  // the plan is empty — the terminal must still be delivered.
  ASSERT_TRUE(loop_->StepOnce().ok());
  auto terminal = Take(stream);
  ASSERT_TRUE(terminal.has_value());
  EXPECT_EQ(terminal->reason, FinishReason::kAborted);
  EXPECT_FALSE(loop_->scheduler().HasRequests());
  EXPECT_EQ(runtime_->BlockPool()->NumFreeBlocks(), free);
  EXPECT_FALSE(Take(stream));
}

TEST_F(EngineLoopTest, DroppingPausedStreamReleasesKvWithoutDraining) {
  SchedulerConfig config;
  config.max_pending_tokens = 2;
  loop_ = std::make_unique<EngineLoop>(
      config, std::vector<TokenId>{kEos}, *runtime_,
      std::make_unique<EchoExecutor>(kToken));
  const auto free = runtime_->BlockPool()->NumFreeBlocks();
  {
    auto stream = Submit(1, {1, 2}, 8, InlinePoster());
    for (int i = 0; i < 3; ++i) ASSERT_TRUE(loop_->StepOnce().ok());
    ASSERT_TRUE(loop_->scheduler().IsPaused(1));
    EXPECT_LT(runtime_->BlockPool()->NumFreeBlocks(), free);
  }
  ASSERT_TRUE(loop_->StepOnce().ok());
  EXPECT_FALSE(loop_->scheduler().HasRequests());
  EXPECT_EQ(loop_->outputs().PendingTokens(1), -1);
  EXPECT_EQ(runtime_->BlockPool()->NumFreeBlocks(), free);
}

TEST_F(EngineLoopTest, ReplacingConsumerAbortsOnlyItsPreviousRequest) {
  auto stream = Submit(1, {1}, 8, InlinePoster());
  stream = Submit(2, {2}, 1, InlinePoster());
  ASSERT_TRUE(loop_->StepOnce().ok());
  EXPECT_FALSE(loop_->scheduler().HasRequests());
  ASSERT_TRUE(Take(stream));
  auto terminal = Take(stream);
  ASSERT_TRUE(terminal);
  EXPECT_EQ(terminal->reason, FinishReason::kLengthCapped);
}

TEST_F(EngineLoopTest, RepeatedCancelQueuesOnceEvenWhenSubmitQueueFull) {
  SchedulerConfig config;
  config.queue_capacity = 1;
  loop_ = std::make_unique<EngineLoop>(
      config, std::vector<TokenId>{kEos}, *runtime_,
      std::make_unique<EchoExecutor>(kToken));
  auto stream = Submit(1, {1}, 8, InlinePoster());
  stream.Cancel();
  stream.Cancel();
  int cancels = 0;
  loop_->queue().DrainTo([&](EngineCommand& command) {
    if (auto* cancel = std::get_if<CancelCommand>(&command)) {
      EXPECT_EQ(cancel->id, 1u);
      ++cancels;
    }
  });
  EXPECT_EQ(cancels, 1);
}

TEST_F(EngineLoopTest, TerminalBeforeConsumptionSuppressesCancellation) {
  {
    auto stream = Submit(1, {1}, 1, InlinePoster());
    ASSERT_TRUE(loop_->StepOnce().ok());
    stream.Cancel();
  }
  loop_->queue().DrainTo([](EngineCommand&) { FAIL() << "unexpected command"; });
}

TEST_F(EngineLoopTest, StreamCanOutliveLoopAndDrainPausedBacklog) {
  SchedulerConfig config;
  config.max_pending_tokens = 2;
  loop_ = std::make_unique<EngineLoop>(
      config, std::vector<TokenId>{kEos}, *runtime_,
      std::make_unique<EchoExecutor>(kToken));
  auto stream = Submit(1, {1}, 8, InlinePoster());
  for (int i = 0; i < 3; ++i) ASSERT_TRUE(loop_->StepOnce().ok());
  ASSERT_TRUE(loop_->scheduler().IsPaused(1));
  loop_.reset();  // Neither a pending resume nor an abort can borrow the loop.
  for (int i = 0; i < 3; ++i) ASSERT_TRUE(Take(stream));
  stream.Cancel();
}

TEST_F(EngineLoopTest, EmptyStepStillDeliversFinish) {
  // Regression for the worker_main liveness bug (P0-3): the request
  // finishes on the final productive step; no further step may be
  // needed to deliver its terminal — the finish pass of the SAME
  // iteration delivers it, and a fully idle step after that is a
  // no-op (no duplicate terminal).
  RequestStream stream = Submit(1, {1, 2, 3}, /*max_tokens=*/1, InlinePoster());
  ASSERT_TRUE(loop_->StepOnce().ok());
  ASSERT_FALSE(loop_->scheduler().HasRequests());

  // The finishing step emits its token batch, then the terminal.
  auto token_event = Take(stream);
  ASSERT_TRUE(token_event.has_value());
  EXPECT_FALSE(token_event->terminal);
  EXPECT_EQ(token_event->tokens, (std::vector<TokenId>{kToken}));
  auto terminal = Take(stream);
  ASSERT_TRUE(terminal.has_value());
  EXPECT_EQ(terminal->reason, FinishReason::kLengthCapped);

  // A fully idle step (nothing queued, nothing scheduled) neither
  // duplicates nor drops anything.
  ASSERT_TRUE(loop_->StepOnce().ok());
  EXPECT_FALSE(Take(stream).has_value());
}

TEST_F(EngineLoopTest, CancelledDuplicateCannotAbortOriginalStream) {
  auto original = Submit(7, {1, 2}, 2, InlinePoster());
  ASSERT_TRUE(loop_->StepOnce().ok());
  auto duplicate = Submit(7, {3}, 8, InlinePoster());
  duplicate.Cancel();  // The rejection and this cancel drain together.
  ASSERT_TRUE(loop_->StepOnce().ok());

  auto rejected = Take(duplicate);
  ASSERT_TRUE(rejected);
  EXPECT_TRUE(rejected->terminal);
  EXPECT_EQ(rejected->reason, FinishReason::kError);
  EXPECT_EQ(rejected->error.code(), absl::StatusCode::kAlreadyExists);
  EXPECT_FALSE(Take(duplicate));

  for (int i = 0; i < 2; ++i) {
    auto token = Take(original);
    ASSERT_TRUE(token);
    EXPECT_EQ(token->tokens, std::vector<TokenId>{kToken});
  }
  auto terminal = Take(original);
  ASSERT_TRUE(terminal);
  EXPECT_EQ(terminal->reason, FinishReason::kLengthCapped);
  EXPECT_EQ(terminal->num_prompt_tokens, 2);
  EXPECT_EQ(loop_->outputs().NumLive(), 0u);
}

TEST_F(EngineLoopTest, InvalidStateRejectedWithoutRegisteringProducer) {
  RequestState request{4, {1, 2}};
  ASSERT_TRUE(request.MarkRunning().ok());
  auto stream = loop_->Submit(std::move(request), InlinePoster());
  ASSERT_TRUE(stream.ok());
  ASSERT_TRUE(loop_->StepOnce().ok());
  auto terminal = Take(*stream);
  ASSERT_TRUE(terminal);
  EXPECT_EQ(terminal->reason, FinishReason::kError);
  EXPECT_EQ(terminal->error.code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_FALSE(loop_->scheduler().HasRequests());
  EXPECT_EQ(loop_->outputs().NumLive(), 0u);
}

TEST_F(EngineLoopTest, AdmissionFailureDeliversErrorTerminal) {
  // The command queue empties at every drain, so a submit pushed
  // after a drain always enters the queue; the scheduler's waiting
  // queue is what must overflow — with one slot, after B occupies it.
  SchedulerConfig config;
  config.queue_capacity = 1;
  config.max_num_seqs = 1;  // Keeps B waiting while A runs.
  loop_ = std::make_unique<EngineLoop>(
      config, std::vector<TokenId>{kEos}, *runtime_,
      std::make_unique<EchoExecutor>(kToken));

  RequestStream first = Submit(1, {1, 2, 3}, /*max_tokens=*/4, InlinePoster());
  ASSERT_TRUE(loop_->StepOnce().ok());  // A drains and runs.
  RequestStream second = Submit(2, {4, 5, 6}, /*max_tokens=*/4, InlinePoster());
  ASSERT_TRUE(loop_->StepOnce().ok());  // B drains into the waiting queue.
  RequestStream third = Submit(3, {7, 8, 9}, /*max_tokens=*/4, InlinePoster());

  // C's drain overflows the waiting queue: the rejection must reach
  // the consumer through C's own stream terminal.
  ASSERT_TRUE(loop_->StepOnce().ok());
  auto rejection = Take(third);
  ASSERT_TRUE(rejection.has_value());
  EXPECT_TRUE(rejection->terminal);
  EXPECT_EQ(rejection->reason, FinishReason::kError);
  EXPECT_EQ(rejection->error.code(), absl::StatusCode::kResourceExhausted);

  // A and B still run to completion.
  ASSERT_TRUE(RunToQuiescence().ok());
  int terminals = 0;
  while (auto event = Take(first)) {
    if (event->terminal) ++terminals;
  }
  while (auto event = Take(second)) {
    if (event->terminal) ++terminals;
  }
  EXPECT_EQ(terminals, 2);
}

TEST_F(EngineLoopTest, CommandQueueFullRejectsSubmit) {
  SchedulerConfig config;
  config.queue_capacity = 1;
  loop_ = std::make_unique<EngineLoop>(
      config, std::vector<TokenId>{kEos}, *runtime_,
      std::make_unique<EchoExecutor>(kToken));

  RequestStream first = Submit(1, {1}, /*max_tokens=*/1, InlinePoster());
  // Reusing the ID here catches accidental aborts from a rejected stream.
  auto overflow = loop_->Submit(RequestState{1, {2}},
                                InlinePoster());
  ASSERT_FALSE(overflow.ok());
  EXPECT_EQ(overflow.status().code(), absl::StatusCode::kResourceExhausted);
  ASSERT_TRUE(RunToQuiescence().ok());
  // Token batch, then terminal.
  EXPECT_TRUE(Take(first).has_value());
  auto terminal = Take(first);
  ASSERT_TRUE(terminal.has_value());
  EXPECT_TRUE(terminal->terminal);
  EXPECT_EQ(terminal->reason, FinishReason::kLengthCapped);
}

TEST_F(EngineLoopTest, StopFailsPendingAndLiveStreams) {
  RequestStream stream = Submit(1, {1, 2, 3}, /*max_tokens=*/8, InlinePoster());
  ASSERT_TRUE(loop_->StepOnce().ok());  // Admitted, one token out.

  loop_->queue().RequestStop();
  stream.Cancel();  // Shutdown has already closed the queue.
  const Status step = loop_->StepOnce();  // Drains Stop; returns.
  ASSERT_TRUE(step.ok());
  EXPECT_TRUE(loop_->stop_requested());
  // Later submits are rejected outright — draining the stop stopped
  // the queue itself.
  const Status rejected =
      loop_->queue().Push(SubmitCommand{RequestState{2, {1}}, RequestStreamProducer{InlinePoster()}});
  EXPECT_EQ(rejected.code(), absl::StatusCode::kFailedPrecondition);

  // The live stream gets a shutdown terminal (exit cleanup happens in
  // Run(); emulate it here to keep the deterministic path).
  loop_->outputs().FailAll(FailedPreconditionError("engine is shutting down"));
  EXPECT_TRUE(Take(stream).has_value());  // The step's token batch.
  auto terminal = Take(stream);
  ASSERT_TRUE(terminal.has_value());
  EXPECT_EQ(terminal->reason, FinishReason::kError);
  EXPECT_EQ(terminal->error.code(), absl::StatusCode::kFailedPrecondition);
}

TEST_F(EngineLoopTest, ExecutorFailureReturnsFatalStatus) {
  auto* executor = new EchoExecutor(kToken);
  executor->FailAfter(0);  // Every execution fails.
  loop_ = std::make_unique<EngineLoop>(
      SchedulerConfig{}, std::vector<TokenId>{kEos}, *runtime_,
      std::unique_ptr<StepExecutor>(executor));

  RequestStream stream = Submit(1, {1, 2}, /*max_tokens=*/4, InlinePoster());
  const Status fatal = RunToQuiescence();
  ASSERT_FALSE(fatal.ok());
  EXPECT_EQ(fatal.message(), "injected executor failure");
}

TEST_F(EngineLoopTest, BackpressurePausesAndResumesOnDrain) {
  // docs/design_review.md §5.6: a stream backlog above
  // max_pending_tokens yields the request from scheduling; the
  // consumer draining below cap/2 fires the armed drain hook, which
  // resumes the request through the command queue.
  SchedulerConfig config;
  config.max_pending_tokens = 4;
  loop_ = std::make_unique<EngineLoop>(
      config, std::vector<TokenId>{kEos}, *runtime_,
      std::make_unique<EchoExecutor>(kToken));

  // QueuedPoster accumulates the events the engine pushes — pending
  // grows by one token per step, nothing is consumed.
  QueuedPoster poster;
  RequestStream stream = Submit(1, {1, 2, 3}, /*max_tokens=*/8, poster.poster());

  // Five steps put five tokens in flight (5 > cap 4): the loop pauses
  // the request and arms the drain hook at cap/2 = 2.
  for (int i = 0; i < 5; ++i) ASSERT_TRUE(loop_->StepOnce().ok());
  EXPECT_TRUE(loop_->scheduler().IsPaused(1));
  EXPECT_EQ(loop_->outputs().PendingTokens(1), 5);

  // A paused request yields the step — no new token lands, and with
  // nothing else runnable the engine would block on the command
  // queue (the resume arrives there, like any other command).
  ASSERT_TRUE(loop_->StepOnce().ok());
  EXPECT_EQ(loop_->outputs().PendingTokens(1), 5);
  EXPECT_FALSE(loop_->scheduler().HasSchedulableRequests());

  // Drain below cap/2: the fourth pop leaves 1 pending, firing the
  // hook once — it pushes the ResumeCommand onto the queue.
  for (int i = 0; i < 4; ++i) ASSERT_TRUE(Take(stream).has_value());
  EXPECT_EQ(loop_->outputs().PendingTokens(1), 1);

  // The resume drains with the next step; the request generates again.
  ASSERT_TRUE(loop_->StepOnce().ok());
  EXPECT_FALSE(loop_->scheduler().IsPaused(1));
  EXPECT_EQ(loop_->outputs().PendingTokens(1), 2);

  // The pause was a yield, not a preemption: the request still runs
  // to its normal length cap — 8 tokens total.
  ASSERT_TRUE(RunToQuiescence().ok());
  std::int64_t tokens = 4;  // Already popped above.
  std::optional<StreamEvent> terminal;
  while (auto event = Take(stream)) {
    tokens += static_cast<std::int64_t>(event->tokens.size());
    if (event->terminal) terminal = event;
  }
  ASSERT_TRUE(terminal.has_value());
  EXPECT_EQ(terminal->reason, FinishReason::kLengthCapped);
  EXPECT_EQ(tokens, 8);
}

TEST_F(EngineLoopTest, BackpressureDisabledNeverPauses) {
  // max_pending_tokens <= 0 turns the whole mechanism off.
  SchedulerConfig config;
  config.max_pending_tokens = 0;
  loop_ = std::make_unique<EngineLoop>(
      config, std::vector<TokenId>{kEos}, *runtime_,
      std::make_unique<EchoExecutor>(kToken));

  QueuedPoster poster;
  RequestStream stream = Submit(1, {1, 2, 3}, /*max_tokens=*/8, poster.poster());
  for (int i = 0; i < 8; ++i) ASSERT_TRUE(loop_->StepOnce().ok());
  EXPECT_FALSE(loop_->scheduler().IsPaused(1));
  EXPECT_TRUE(loop_->scheduler().HasSchedulableRequests() ||
              !loop_->scheduler().HasRequests());
}

// ---- The threaded Run() path ---------------------------------------------

TEST_F(EngineLoopTest, CancelWakesPausedEngineAndDeliversSingleTerminal) {
  SchedulerConfig config;
  config.max_pending_tokens = 2;
  loop_ = std::make_unique<EngineLoop>(
      config, std::vector<TokenId>{kEos}, *runtime_,
      std::make_unique<EchoExecutor>(kToken));
  QueuedPoster poster;
  auto stream = Submit(1, {1}, 8, poster.poster());
  for (int i = 0; i < 3; ++i) ASSERT_TRUE(loop_->StepOnce().ok());
  ASSERT_TRUE(loop_->scheduler().IsPaused(1));

  std::thread engine([this] { loop_->Run(); });
  stream.Cancel();
  std::vector<TokenId> tokens;
  auto terminal = CollectStream(stream, poster, tokens);
  loop_->queue().RequestStop();
  engine.join();

  ASSERT_TRUE(terminal);
  EXPECT_EQ(terminal->reason, FinishReason::kAborted);
  EXPECT_EQ(tokens.size(), 3u);
  EXPECT_FALSE(Take(stream));
  EXPECT_FALSE(loop_->scheduler().HasRequests());
}

TEST_F(EngineLoopTest, RunWakesOnSubmitAndDeliversAcrossThreads) {
  std::thread engine([this] { loop_->Run(); });

  QueuedPoster poster;
  RequestStream stream = Submit(1, {1, 2, 3}, /*max_tokens=*/2, poster.poster());

  // Events are pushed from the engine thread onto the poster's queue;
  // draining it delivers them here.
  std::vector<TokenId> tokens;
  auto terminal = CollectStream(stream, poster, tokens);
  ASSERT_TRUE(terminal.has_value()) << "engine did not deliver the stream";
  EXPECT_EQ(terminal->reason, FinishReason::kLengthCapped);
  EXPECT_EQ(terminal->num_prompt_tokens, 3);
  EXPECT_EQ(tokens, (std::vector<TokenId>{kToken, kToken}));

  loop_->queue().RequestStop();
  engine.join();
}

TEST_F(EngineLoopTest, RunFiresFailureHookAndFailsAllOnFatalError) {
  auto* executor = new EchoExecutor(kToken);
  executor->FailAfter(1);
  loop_ = std::make_unique<EngineLoop>(
      SchedulerConfig{}, std::vector<TokenId>{kEos}, *runtime_,
      std::unique_ptr<StepExecutor>(executor));

  std::atomic<int> hook_calls{0};
  loop_->SetFailureHook([&](const Status&) {
    EXPECT_EQ(loop_->outputs().NumLive(), 0u);
    hook_calls.fetch_add(1);
  });

  std::thread engine([this] { loop_->Run(); });

  QueuedPoster poster;
  RequestStream stream = Submit(1, {1, 2}, /*max_tokens=*/8, poster.poster());

  std::vector<TokenId> tokens;
  auto terminal = CollectStream(stream, poster, tokens);
  engine.join();

  EXPECT_EQ(hook_calls.load(), 1);
  ASSERT_TRUE(terminal.has_value()) << "engine did not fail the stream";
  EXPECT_EQ(terminal->reason, FinishReason::kError);
  EXPECT_EQ(terminal->error.message(), "injected executor failure");
  // The queue rejects submits after a fatal exit.
  const Status rejected =
      loop_->queue().Push(SubmitCommand{RequestState{9, {1}}, RequestStreamProducer{InlinePoster()}});
  EXPECT_EQ(rejected.code(), absl::StatusCode::kFailedPrecondition);
}

}  // namespace
}  // namespace inferx

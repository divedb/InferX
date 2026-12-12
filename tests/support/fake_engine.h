#ifndef INFERX_TESTS_SUPPORT_FAKE_ENGINE_H_
#define INFERX_TESTS_SUPPORT_FAKE_ENGINE_H_

#include <atomic>
#include <utility>
#include <vector>

#include "inferx/engine/inference_service.h"
#include "inferx/engine/request_stream.h"

namespace inferx {

/// \brief Deterministic InferenceService for session and handler tests:
///        Submit emits one token batch (the canned tokens) then a
///        kStopped terminal, synchronously — the consumer's Next() is
///        always ready and never suspends.
class FakeInferenceService : public InferenceService {
 public:
  /// \param tokens The output tokens every submission emits.
  explicit FakeInferenceService(std::vector<TokenId> tokens,
                                std::vector<float> embedding = {},
                                Status error = OkStatus())
      : tokens_(std::move(tokens)),
        embedding_(std::move(embedding)),
        error_(std::move(error)) {}

  RequestId AllocateId() override {
    return next_id_.fetch_add(1, std::memory_order_relaxed);
  }

  StatusOr<RequestStream> Submit(Request request,
                                 TaskPoster poster) override {
    RequestStreamProducer producer{std::move(poster)};
    RequestStream stream = producer.MakeStream();

    StreamEvent batch;
    batch.tokens = tokens_;
    producer.Push(std::move(batch));

    StreamEvent terminal;
    terminal.terminal = true;
    terminal.reason = error_.ok() ? FinishReason::kStopped : FinishReason::kError;
    terminal.embedding = embedding_;
    terminal.error = error_;
    terminal.num_prompt_tokens = request.NumPromptTokens();
    producer.Push(std::move(terminal));
    return stream;
  }

  void Cancel(RequestId) override {}

 private:
  std::vector<TokenId> tokens_;
  std::vector<float> embedding_;
  Status error_;
  std::atomic<RequestId> next_id_{1};
};

}  // namespace inferx

#endif  // INFERX_TESTS_SUPPORT_FAKE_ENGINE_H_

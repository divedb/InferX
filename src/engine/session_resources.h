#ifndef INFERX_ENGINE_SESSION_RESOURCES_H_
#define INFERX_ENGINE_SESSION_RESOURCES_H_

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "inferx/core/time.h"
#include "inferx/engine/engine_core.h"
#include "inferx/tokenizer/tokenizer_service.h"

namespace inferx {

struct SubmittedRequest {
  RequestId id;
  std::int64_t created;
  std::shared_ptr<RequestStream> tokens;
};

/// Engine-owned state retained by each suspended session.
struct SessionResources {
  SessionResources(std::shared_ptr<TokenizerService> service,
                   std::unique_ptr<EngineCore> backend)
      : tokenizers(std::move(service)),
        core(std::move(backend)),
        vocab(tokenizers->vocab_info()) {}

  std::shared_ptr<TokenizerService> tokenizers;
  std::unique_ptr<EngineCore> core;
  const VocabInfo vocab;
  std::atomic<bool> stopping{false};
  std::once_flag joined;
  std::atomic<RequestId> next_id{1};

  template <typename Event>
  StatusOr<SubmittedRequest> Submit(std::vector<TokenId> prompt,
                                    sampling::SamplingParams params,
                                    TaskPoster poster,
                                    EventStreamProducer<Event>& producer) {
    RequestId id;
    do {
      id = next_id.fetch_add(1, std::memory_order_relaxed);
    } while (id == 0);
    const auto created = NowUnixSeconds();
    INFERX_ASSIGN_OR_RETURN(
        auto stream, core->Submit(
            Request{id, std::move(prompt), std::move(params)}, std::move(poster)));
    auto tokens = std::make_shared<RequestStream>(std::move(stream));
    // Installing the hook also forwards cancellation racing with Submit.
    producer.SetAbortHook([tokens] { tokens->Cancel(); });
    return SubmittedRequest{id, created, std::move(tokens)};
  }
};

}  // namespace inferx

#endif  // INFERX_ENGINE_SESSION_RESOURCES_H_

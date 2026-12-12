#ifndef INFERX_ENGINE_SESSION_RESOURCES_H_
#define INFERX_ENGINE_SESSION_RESOURCES_H_

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "inferx/core/time.h"

#include "inferx/engine/inference_service.h"
#include "inferx/tokenizer/tokenizer_pool.h"

namespace inferx {

struct SubmittedRequest {
  RequestId id;
  std::int64_t created;
  std::shared_ptr<RequestStream> tokens;
};

/// Copied into each session coroutine so suspended work keeps its dependencies
/// alive. Both session types allocate IDs from the same backend.
struct SessionResources {
  std::shared_ptr<TokenizerPool> tokenizers;
  std::shared_ptr<InferenceService> engine;
  VocabInfo vocab;

  template <typename Event>
  StatusOr<SubmittedRequest> Submit(std::vector<TokenId> prompt,
                                    sampling::SamplingParams params,
                                    TaskPoster poster,
                                    EventStreamProducer<Event>& producer) const {
    const RequestId id = engine->AllocateId();
    const auto created = NowUnixSeconds();
    INFERX_ASSIGN_OR_RETURN(
        auto stream, engine->Submit(
            Request{id, std::move(prompt), std::move(params)}, std::move(poster)));
    auto tokens = std::make_shared<RequestStream>(std::move(stream));
    // Installing the hook also forwards cancellation racing with Submit.
    producer.SetAbortHook([tokens] { tokens->Cancel(); });
    return SubmittedRequest{id, created, std::move(tokens)};
  }
};

}  // namespace inferx

#endif  // INFERX_ENGINE_SESSION_RESOURCES_H_

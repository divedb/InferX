#ifndef INFERX_ENGINE_SESSION_RESOURCES_H_
#define INFERX_ENGINE_SESSION_RESOURCES_H_

#include <memory>

#include "inferx/engine/inference_service.h"
#include "inferx/tokenizer/tokenizer_pool.h"

namespace inferx {

class Engine;

/// Copied into each session coroutine so suspended work keeps its dependencies
/// alive. The services use From until their coroutines move into Engine.
struct SessionResources {
  std::shared_ptr<TokenizerPool> tokenizers;
  std::shared_ptr<InferenceService> engine;
  VocabInfo vocab;

  static SessionResources From(const Engine& engine);
};

}  // namespace inferx

#endif  // INFERX_ENGINE_SESSION_RESOURCES_H_

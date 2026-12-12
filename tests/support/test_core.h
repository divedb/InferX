#ifndef INFERX_TESTS_SUPPORT_TEST_CORE_H_
#define INFERX_TESTS_SUPPORT_TEST_CORE_H_

#include <functional>
#include <memory>
#include <vector>

#include "inferx/engine/command_queue.h"
#include "inferx/engine/engine_core.h"

namespace inferx::test {

// CPU attention and a deterministic executor on the production engine thread.
std::unique_ptr<EngineCore> MakeCore(Status failure = OkStatus());

// Drive the production queue explicitly to test exact cancellation boundaries
// and stream payloads that the model runner cannot produce yet.
std::unique_ptr<EngineCore> ManualCore(EngineCommandQueue*& queue,
                                       int capacity = 64);
std::unique_ptr<EngineCore> ScriptedCore(std::function<void(EngineCommand&)> handle);
std::unique_ptr<EngineCore> EmbeddingCore(std::vector<float> embedding,
                                         Status error = OkStatus());

}  // namespace inferx::test

#endif  // INFERX_TESTS_SUPPORT_TEST_CORE_H_

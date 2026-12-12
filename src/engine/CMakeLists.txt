# Engine owns the tokenizer pool and EngineCore. Public generation and
# embedding types live in session_types.h.
inferx_add_library(
  NAME engine
  SRCS
    request.cc
    request_queue.cc
    scheduler.cc
    model_runner.cc
    worker.cc
    input_batch.cc
    engine.cc
    generation.cc
    embedding.cc
    engine_core.cc
    engine_loop.cc
    output_processor.cc
    rank_executor.cc
  PRIVATE_INCLUDE_DIRS ${PROJECT_SOURCE_DIR}/src
  DEPS
    inferx::core
    inferx::tokenizer
    inferx::cache_manager
    inferx::models
    inferx::sampling
    inferx::comm
    absl::flat_hash_map
    absl::flat_hash_set
    absl::status
    absl::statusor
    absl::strings
    absl::strings
    absl::synchronization
  PRIVATE_DEPS inferx::async_simple
)

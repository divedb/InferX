# inferx_engine -- architecture, scheduling, and orchestration are ordinary
# C++. ModelRunner, Worker, persistent InputBatch state, and the request/
# queue types live here, plus the serving-facing client boundary
# (InferenceService/RequestStream in include/inferx/engine, EngineCore in
# engine_core.cc — the engine's public client API, docs/server_design.md
# §4). Tokenizer-facing serving components live in the server library
# under src/server.
inferx_add_library(
  NAME engine
  SRCS
    request.cc
    request_queue.cc
    scheduler.cc
    model_runner.cc
    worker.cc
    input_batch.cc
    engine_core.cc
    engine_loop.cc
    output_processor.cc
    rank_executor.cc
  PRIVATE_INCLUDE_DIRS ${PROJECT_SOURCE_DIR}/src
  DEPS
    inferx::core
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
)

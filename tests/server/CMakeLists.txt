# Serving tests (docs/server_design.md). The remaining legacy
# tests (openai_protocol, detokenizer, request_session, sse_sink) still
# target deleted pre-rewrite classes; they will be rewritten with their
# replacements (StreamDetokenizer, SseWriter, engine integration).
include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src)

inferx_add_test(
  NAME stream_detokenizer_test
  SRCS stream_detokenizer_test.cc
  DEPS inferx::server
  LABELS unit
)

inferx_add_test(
  NAME tokenizer_pool_test
  SRCS tokenizer_pool_test.cc
  DEPS inferx::server
  LABELS unit
)

inferx_add_test(
  NAME encode_awaiter_test
  SRCS encode_awaiter_test.cc
  DEPS inferx::server
  LABELS unit
)

inferx_add_test(
  NAME engine_core_test
  SRCS engine_core_test.cc
  DEPS inferx::server
  LABELS unit
)

# End-to-end over the real coro_http frontend (localhost sockets).
inferx_add_test(
  NAME http_server_test
  SRCS http_server_test.cc
  DEPS inferx::server inferx::yalantinglibs
  LABELS unit
)

# Assembly-level over ServeApp: construction order, failure-hook
# wiring, graceful teardown (localhost sockets).
inferx_add_test(
  NAME serve_app_test
  SRCS serve_app_test.cc
  DEPS inferx::server inferx::yalantinglibs
  LABELS unit
)

# CompletionService sessions over fake tokenizers/engines — no HTTP, no
# GPU: the serving-core test seam.
inferx_add_test(
  NAME completion_service_test
  SRCS completion_service_test.cc
  DEPS inferx::server inferx::yalantinglibs
  LABELS unit
)

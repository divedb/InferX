# Serving-stack tests (docs/server_design.md §12): the framework-free
# unit tier runs everywhere; the engine-core tier exercises the real
# model and is GPU-gated like tests/integration. The server's internal
# headers live beside their implementations under src/server, so tests
# receive the private source include path.
include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src)

inferx_add_test(
  NAME openai_protocol_test
  SRCS openai_protocol_test.cc
  DEPS inferx::server
  LABELS unit
)

inferx_add_test(
  NAME detokenizer_test
  SRCS detokenizer_test.cc
  DEPS inferx::server
  LABELS unit
)

inferx_add_test(
  NAME request_session_test
  SRCS request_session_test.cc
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
  NAME sse_sink_test
  SRCS http/sse_sink_test.cc
  DEPS inferx::server Drogon::Drogon
  LABELS unit
)

inferx_add_test(
  NAME engine_core_test
  SRCS engine_core_test.cc
  DEPS inferx::server inferx::tokenizer
  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
  TIMEOUT 300
  LABELS integration
  GPU
)

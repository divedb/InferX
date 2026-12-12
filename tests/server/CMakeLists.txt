include_directories(
  ${PROJECT_SOURCE_DIR}/tests/support
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/src
)

# End-to-end over the real coro_http frontend (localhost sockets).
inferx_add_test(
  NAME http_server_test
  SRCS http_server_test.cc
  DEPS inferx::server inferx::yalantinglibs inferx_test_core JsonCpp::JsonCpp
  LABELS unit
)

# Assembly-level over ServeApp: construction order, failure-hook
# wiring, graceful teardown (localhost sockets).
inferx_add_test(
  NAME serve_app_test
  SRCS serve_app_test.cc
  DEPS inferx::server inferx::yalantinglibs inferx_test_core
  LABELS unit
)
if(INFERX_ENABLE_TOKENIZERS)
  target_compile_definitions(inferx_serve_app_test PRIVATE
    INFERX_TEST_TOKENIZER_DIR="${PROJECT_SOURCE_DIR}/tests/testdata/tiny_tokenizer")
endif()

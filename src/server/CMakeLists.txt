# HTTP handlers use async_simple privately.
inferx_add_library(
  NAME server
  SRCS
    serve.cc
    server_state.cc
    serve_app.cc
    http/openai_format.cc
    http/http_server.cc
    http/respond.cc
    http/routes.cc
    http/tokenize_handler.cc
    http/detokenize_handler.cc
    http/embedding_handler.cc
    http/system_handler.cc
  PRIVATE_INCLUDE_DIRS ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/server
  DEPS
    inferx::config
    inferx::core
    inferx::sampling
  PRIVATE_DEPS
    inferx::engine
    inferx::yalantinglibs
    JsonCpp::JsonCpp
    absl::status
    absl::strings
)

# Dependency direction: the engine never links the serving stack.
inferx_assert_not_linked(FROM inferx_engine FORBIDDEN inferx_server)
inferx_assert_not_linked(FROM inferx_tokenizer FORBIDDEN inferx_server)
inferx_assert_not_linked(FROM inferx_tokenizer FORBIDDEN inferx_engine)

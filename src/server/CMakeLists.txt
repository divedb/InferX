# Session implementations and HTTP handlers use async_simple privately.
inferx_add_library(
  NAME server
  SRCS
    serve.cc
    server_state.cc
    serve_app.cc
    completion_service.cc
    embedding_service.cc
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
    inferx::engine
    inferx::tokenizer
    inferx::config
    inferx::core
    JsonCpp::JsonCpp
    absl::status
    absl::statusor
    absl::strings
    absl::synchronization
    absl::time
    absl::flat_hash_map
  PRIVATE_DEPS
    inferx::yalantinglibs
)

# Dependency direction: the engine never links the serving stack.
inferx_assert_not_linked(FROM inferx_engine FORBIDDEN inferx_server)
inferx_assert_not_linked(FROM inferx_tokenizer FORBIDDEN inferx_server)
inferx_assert_not_linked(FROM inferx_tokenizer FORBIDDEN inferx_engine)

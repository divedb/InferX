# inferx_server -- the serving stack over Drogon (docs/server_design.md).
# The framework-free core (engine loop, sessions, tokenization,
# detokenization, OpenAI protocol) lives in plain sources; only
# src/server/http touches drogon/trantor, and Drogon is a PRIVATE
# dependency, so no public header includes framework types.
inferx_add_library(
  NAME server
  SRCS
    serve.cc
    server_context.cc
    detokenizer.cc
    tokenizer_pool.cc
    request_session.cc
    engine_core.cc
    openai_protocol.cc
    http/http_server.cc
    http/openai_handlers.cc
    http/system_handlers.cc
    http/auth_filter.cc
    http/sse_sink.cc
    http/connection_registry.cc
  PRIVATE_INCLUDE_DIRS ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/server
  DEPS
    inferx::engine
    inferx::tokenizer
    inferx::config
    inferx::core
    absl::status
    absl::statusor
    absl::strings
    absl::synchronization
    absl::time
    absl::flat_hash_map
  PRIVATE_DEPS
    Drogon::Drogon
)

# Dependency direction: the engine never links the serving stack
# (docs/server_design.md §3.3, §11.3).
inferx_assert_not_linked(FROM inferx_engine FORBIDDEN inferx_server)
inferx_assert_not_linked(FROM inferx_tokenizer FORBIDDEN inferx_server)

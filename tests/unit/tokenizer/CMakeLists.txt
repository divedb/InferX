# Pool and streaming tests use test tokenizers even without tokenizers-cpp.
include_directories(${PROJECT_SOURCE_DIR}/tests/support)

inferx_add_test(
  NAME stream_detokenizer_test
  SRCS stream_detokenizer_test.cc
  DEPS inferx::tokenizer
  LABELS unit
)

inferx_add_test(
  NAME tokenizer_pool_test
  SRCS tokenizer_pool_test.cc
  DEPS inferx::tokenizer
  LABELS unit
)

inferx_add_test(
  NAME encode_awaiter_test
  SRCS encode_awaiter_test.cc
  DEPS inferx::tokenizer
  LABELS unit
)

target_include_directories(inferx_tokenizer_pool_test PRIVATE ${PROJECT_SOURCE_DIR}/src)

# Tokenizer subsystem tests: they exercise the real tokenizers-cpp backend
# and the minja renderer, so they are registered only when the backend is
# built. Fixtures are checked out under tests/testdata and referenced
# relative to the project root.
if(INFERX_ENABLE_TOKENIZERS)
  inferx_add_test(
    NAME hf_tokenizer_test
    SRCS hf_tokenizer_test.cc
    DEPS inferx::tokenizer
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    LABELS unit
  )

  target_include_directories(inferx_hf_tokenizer_test PRIVATE ${PROJECT_SOURCE_DIR}/src)

  # Golden parity: renders through the fixture's real chat template and
  # compares against transformers-captured outputs, including the
  # enable_thinking template kwarg.
  inferx_add_test(
    NAME chat_template_test
    SRCS chat_template_test.cc
    DEPS inferx::tokenizer nlohmann_json::nlohmann_json
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    LABELS unit
  )
endif()

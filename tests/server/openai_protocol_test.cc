#include <gtest/gtest.h>

#include "fake_tokenizer.h"
#include "server/openai_protocol.h"

namespace inferx::server::openai {
namespace {

TEST(OpenaiApiTest, ParsesChatCompletion) {
  auto request = ParseChatCompletion(R"({
    "model": "qwen",
    "messages": [
      {"role": "system", "content": "be brief"},
      {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "text", "text": " there"}]}
    ],
    "temperature": 0.5,
    "max_tokens": 7,
    "stop": ["END", 42],
    "stream": true,
    "stream_options": {"include_usage": true}
  })");
  ASSERT_TRUE(request.ok()) << request.status();
  EXPECT_EQ(request->model, "qwen");
  ASSERT_EQ(request->messages.size(), 2);
  EXPECT_EQ(request->messages[0].role, "system");
  EXPECT_EQ(request->messages[1].content, "hi there");  // Parts concatenated.
  EXPECT_FLOAT_EQ(*request->temperature, 0.5f);
  EXPECT_EQ(*request->max_tokens, 7u);
  ASSERT_EQ(request->stop_strings.size(), 1);
  EXPECT_EQ(request->stop_strings[0], "END");
  ASSERT_EQ(request->stop_token_ids.size(), 1);
  EXPECT_EQ(request->stop_token_ids[0], 42);
  EXPECT_TRUE(request->stream);
  EXPECT_TRUE(request->stream_options.include_usage);
  // The exact messages array survives for the chat template.
  EXPECT_NE(request->messages_json.find("be brief"), std::string::npos);
}

TEST(OpenaiApiTest, RejectsUnknownField) {
  auto request = ParseChatCompletion(R"({"messages": [], "tp": 0.7})");
  ASSERT_FALSE(request.ok());
  EXPECT_NE(request.status().message().find("unknown field 'tp'"),
            std::string::npos);
}

TEST(OpenaiApiTest, RejectsUnsupportedField) {
  auto request = ParseChatCompletion(
      R"({"messages": [{"role": "user", "content": "x"}], "logprobs": true})");
  ASSERT_FALSE(request.ok());
  EXPECT_NE(request.status().message().find("unsupported field 'logprobs'"),
            std::string::npos);
}

TEST(OpenaiApiTest, RejectsMutuallyExclusiveMaxTokens) {
  auto request = ParseChatCompletion(
      R"({"messages": [{"role": "user", "content": "x"}],)"
      R"("max_tokens": 5, "max_completion_tokens": 6})");
  ASSERT_FALSE(request.ok());
  EXPECT_NE(request.status().message().find("mutually exclusive"),
            std::string::npos);
}

TEST(OpenaiApiTest, ParsesCompletion) {
  auto request = ParseCompletion(
      R"({"model": "m", "prompt": "hello", "max_tokens": 3})");
  ASSERT_TRUE(request.ok()) << request.status();
  EXPECT_EQ(request->prompt, "hello");
  EXPECT_EQ(*request->max_tokens, 3u);
}

TEST(OpenaiApiTest, RejectsBatchedPrompt) {
  auto request = ParseCompletion(R"({"prompt": ["a", "b"]})");
  ASSERT_FALSE(request.ok());
  EXPECT_NE(request.status().message().find("prompt"),
            std::string::npos);
}

TEST(OpenaiApiTest, SerializesChatResponse) {
  ChatCompletionResponse response;
  response.id = "chatcmpl-1";
  response.model = "m";
  response.created = 123;
  response.content = "hello\nworld";
  response.finish_reason = "stop";
  response.usage = Usage{2, 5, 7};
  const std::string json = ToJson(response);
  EXPECT_NE(json.find("\"chat.completion\""), std::string::npos);
  EXPECT_NE(json.find("chatcmpl-1"), std::string::npos);
  EXPECT_NE(json.find("hello\\nworld"), std::string::npos);
  EXPECT_NE(json.find("\"finish_reason\":\"stop\""), std::string::npos);
  EXPECT_NE(json.find("\"total_tokens\":7"), std::string::npos);
}

TEST(OpenaiApiTest, SerializesChatChunkAndDone) {
  ChatChunk chunk;
  chunk.id = "chatcmpl-1";
  chunk.model = "m";
  chunk.delta_content = "he";
  const std::string delta = ToJson(chunk);
  EXPECT_NE(delta.find("\"chat.completion.chunk\""), std::string::npos);
  EXPECT_NE(delta.find("\"delta\":{\"content\":\"he\"}"), std::string::npos);

  ChatChunk finish;
  finish.id = "chatcmpl-1";
  finish.model = "m";
  finish.finish_reason = "stop";
  const std::string terminal = ToJson(finish);
  EXPECT_NE(terminal.find("\"finish_reason\":\"stop\""), std::string::npos);
}

TEST(OpenaiApiTest, SerializesErrorBody) {
  const std::string body =
      ErrorBody("boom", "invalid_request_error", "bad_key");
  EXPECT_NE(body.find("\"error\""), std::string::npos);
  EXPECT_NE(body.find("boom"), std::string::npos);
  EXPECT_NE(body.find("bad_key"), std::string::npos);
}

TEST(OpenaiApiTest, BuildSamplingParamsResolvesMaxTokens) {
  FakeTokenizer tokenizer;  // 256-piece byte vocabulary.
  {
    ChatCompletionRequest request;
    request.max_tokens = 9;
    sampling::SamplingParams defaults;
    sampling::SamplingParams params;
    ASSERT_TRUE(BuildSamplingParams(request, defaults, tokenizer,
                                    /*fallback=*/16, &params)
                    .ok());
    EXPECT_EQ(params.max_tokens, 9u);  // Request wins.
  }
  {
    ChatCompletionRequest request;  // No request value.
    sampling::SamplingParams defaults;
    defaults.max_tokens = 0;  // Generation config silent.
    sampling::SamplingParams params;
    ASSERT_TRUE(BuildSamplingParams(request, defaults, tokenizer,
                                    /*fallback=*/16, &params)
                    .ok());
    EXPECT_EQ(params.max_tokens, 16u);  // ServerConfig fallback.
  }
}

TEST(OpenaiApiTest, BuildSamplingParamsValidatesVocab) {
  FakeTokenizer tokenizer;  // MaxTokenId == 255.
  ChatCompletionRequest request;
  request.stop_token_ids = {300};  // Out of range.
  sampling::SamplingParams defaults;
  sampling::SamplingParams params;
  auto status = BuildSamplingParams(request, defaults, tokenizer, 16, &params);
  ASSERT_FALSE(status.ok());
  EXPECT_NE(status.message().find("outside the vocabulary"),
            std::string::npos);
}

}  // namespace
}  // namespace inferx::server::openai

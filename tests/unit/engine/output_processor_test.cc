// Unit tests for OutputProcessor: token-batch pumping, terminal
// delivery and forget semantics, and the error-fanout paths.

#include "inferx/engine/output_processor.h"

#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "inferx/core/task_poster.h"
#include "inferx/engine/request.h"

namespace inferx {
namespace {

TaskPoster InlinePoster() {
  TaskPoster poster;
  poster.post = [](std::function<void()> fn) { fn(); };
  poster.post_after = [](std::function<void()> fn, double) { fn(); };
  return poster;
}

/// Pulls one event if queued (never blocks: inline poster means every
/// push already resumed inline).
std::optional<StreamEvent> Take(RequestStream& stream) {
  auto next = stream.Next();
  if (!next.await_ready()) return std::nullopt;
  return next.await_resume();
}

Request MakeRequest(RequestId id, std::vector<TokenId> prompt, int max_tokens) {
  return Request(id, std::move(prompt), sampling::SamplingParams{
                                            .max_tokens = static_cast<std::uint32_t>(max_tokens),
                                        });
}

TEST(OutputProcessorTest, PumpTokensDeliversTokenBatches) {
  OutputProcessor outputs;
  RequestStreamProducer producer{InlinePoster()};
  RequestStream stream = producer.MakeStream();
  outputs.Register(7, producer);

  ModelRunnerOutput result;
  result.samples.push_back(SampledTokens{.request_id = 7, .token_ids = {11, 12}});
  result.samples.push_back(SampledTokens{.request_id = 8, .token_ids = {99}});  // Unknown.
  result.samples.push_back(SampledTokens{.request_id = 7, .token_ids = {}});   // Empty.

  outputs.PumpTokens(result);
  auto event = Take(stream);
  ASSERT_TRUE(event.has_value());
  EXPECT_FALSE(event->terminal);
  EXPECT_EQ(event->tokens, (std::vector<TokenId>{11, 12}));
  // Unknown ids and empty samples produce nothing more.
  EXPECT_FALSE(Take(stream).has_value());
}

TEST(OutputProcessorTest, FinishDeliversTerminalAndForgets) {
  OutputProcessor outputs;
  RequestStreamProducer producer{InlinePoster()};
  RequestStream stream = producer.MakeStream();
  outputs.Register(3, producer);

  Request request = MakeRequest(3, {1, 2, 3, 4}, /*max_tokens=*/2);
  ASSERT_TRUE(request.MarkRunning().ok());
  const std::vector<TokenId> output{5, 6};
  ASSERT_TRUE(request.AppendOutput(absl::MakeConstSpan(output)).ok());
  ASSERT_TRUE(request.Finish(FinishReason::kLengthCapped).ok());

  outputs.Finish(request);
  auto event = Take(stream);
  ASSERT_TRUE(event.has_value());
  EXPECT_TRUE(event->terminal);
  EXPECT_EQ(event->reason, FinishReason::kLengthCapped);
  EXPECT_EQ(event->num_prompt_tokens, 4);
  EXPECT_TRUE(event->error.ok());
  EXPECT_FALSE(outputs.Contains(3));

  // A second finish (or a FailAll afterwards) is a no-op: exactly one
  // terminal per request.
  outputs.Finish(request);
  EXPECT_FALSE(Take(stream).has_value());
}

TEST(OutputProcessorTest, ErrorFinishSynthesizesAStatus) {
  OutputProcessor outputs;
  RequestStreamProducer producer{InlinePoster()};
  RequestStream stream = producer.MakeStream();
  outputs.Register(1, producer);

  Request request = MakeRequest(1, {1}, 1);
  ASSERT_TRUE(request.MarkRunning().ok());
  ASSERT_TRUE(request.Finish(FinishReason::kError).ok());

  outputs.Finish(request);
  auto event = Take(stream);
  ASSERT_TRUE(event.has_value());
  EXPECT_EQ(event->reason, FinishReason::kError);
  EXPECT_FALSE(event->error.ok());
}

TEST(OutputProcessorTest, FailRequestDeliversErrorAndForgets) {
  OutputProcessor outputs;
  RequestStreamProducer producer{InlinePoster()};
  RequestStream stream = producer.MakeStream();
  outputs.Register(9, producer);

  outputs.FailRequest(9, InternalError("boom"));
  auto event = Take(stream);
  ASSERT_TRUE(event.has_value());
  EXPECT_TRUE(event->terminal);
  EXPECT_EQ(event->reason, FinishReason::kError);
  EXPECT_EQ(event->error.message(), "boom");
}

TEST(OutputProcessorTest, FailAllFansOutAndClears) {
  OutputProcessor outputs;
  std::vector<RequestStream> streams;
  for (RequestId id = 1; id <= 2; ++id) {
    RequestStreamProducer producer{InlinePoster()};
    streams.push_back(producer.MakeStream());
    outputs.Register(id, producer);
  }
  EXPECT_EQ(outputs.NumLive(), 2u);

  outputs.FailAll(InternalError("fatal"));
  for (auto& stream : streams) {
    auto event = Take(stream);
    ASSERT_TRUE(event.has_value());
    EXPECT_TRUE(event->terminal);
    EXPECT_EQ(event->reason, FinishReason::kError);
    EXPECT_FALSE(event->error.ok());
  }
  EXPECT_EQ(outputs.NumLive(), 0u);
  // Idempotent.
  outputs.FailAll(InternalError("again"));
  EXPECT_EQ(outputs.NumLive(), 0u);
}

TEST(OutputProcessorTest, DeliverErrorBypassesTheRegistry) {
  RequestStreamProducer producer{InlinePoster()};
  RequestStream stream = producer.MakeStream();

  OutputProcessor::DeliverError(producer, ResourceExhaustedError("full"));
  auto event = Take(stream);
  ASSERT_TRUE(event.has_value());
  EXPECT_TRUE(event->terminal);
  EXPECT_EQ(event->reason, FinishReason::kError);
  EXPECT_EQ(event->error.code(), absl::StatusCode::kResourceExhausted);
}

}  // namespace
}  // namespace inferx

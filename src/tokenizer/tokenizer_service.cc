#include "inferx/tokenizer/tokenizer_service.h"

#include "tokenizer_pool.h"

namespace inferx {

StatusOr<std::shared_ptr<TokenizerService>> TokenizerService::Create(
    const ModelConfig& model, std::size_t workers, std::size_t queue_limit) {
  if (queue_limit == 0) {
    return InvalidArgumentError("tokenizer queue limit must be positive");
  }
  INFERX_ASSIGN_OR_RETURN(auto pool, TokenizerPool::Create(model, workers, queue_limit));
  return std::shared_ptr<TokenizerService>(new TokenizerService(std::move(pool)));
}

StatusOr<std::shared_ptr<TokenizerService>> TokenizerService::CreateForTest(
    std::shared_ptr<Tokenizer> tokenizer, std::size_t queue_limit) {
  if (!tokenizer) return InvalidArgumentError("tokenizer is required");
  INFERX_ASSIGN_OR_RETURN(auto pool, TokenizerPool::CreateForTest(
                                        {std::move(tokenizer)}, queue_limit));
  return std::shared_ptr<TokenizerService>(new TokenizerService(std::move(pool)));
}

TokenizerService::TokenizerService(std::unique_ptr<TokenizerPool> pool)
    : pool_(std::move(pool)) {}

TokenizerService::~TokenizerService() = default;

EncodeAwaitable TokenizerService::EncodeAsync(Prompt prompt, TaskPoster poster,
                                              EncodeOptions options) {
  return EncodeAwaitable(*this, std::move(prompt), std::move(poster), options);
}

bool EncodeAwaitable::await_suspend(std::coroutine_handle<> waiter) {
  if (!poster_.post) {
    result_ = InvalidArgumentError("encoding requires a task poster");
    return false;
  }
  EncodeJob job;
  job.prompt = std::move(prompt_);
  job.options = options_;
  job.on_done = [this, waiter, post = std::move(poster_.post)](
                    StatusOr<std::vector<TokenId>> result) {
    result_ = std::move(result);
    post([waiter] { waiter.resume(); });
  };
  Status status = service_.pool_->Submit(std::move(job));
  if (status.ok()) return true;
  result_ = std::move(status);
  return false;
}

StatusOr<std::string> TokenizerService::Decode(std::span<const TokenId> ids,
                                                bool skip_special_tokens) {
  INFERX_ASSIGN_OR_RETURN(auto tokenizer, pool_->DecodeTokenizerForCurrentThread());
  return tokenizer->Decode(ids, skip_special_tokens);
}

StatusOr<StreamDetokenizer> TokenizerService::CreateStreamDetokenizer() {
  INFERX_ASSIGN_OR_RETURN(auto tokenizer, pool_->DecodeTokenizerForCurrentThread());
  return StreamDetokenizer(std::move(tokenizer));
}

VocabInfo TokenizerService::vocab_info() const { return pool_->vocab_info(); }

void TokenizerService::RequestStop() { pool_->RequestStop(); }

void TokenizerService::WaitStopped() { pool_->WaitStopped(); }

}  // namespace inferx

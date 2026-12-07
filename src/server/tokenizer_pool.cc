#include "server/tokenizer_pool.h"

#include <utility>

#include "inferx/core/logging.h"
#include "inferx/tokenizer/hf_tokenizer.h"

namespace inferx::server {

StatusOr<std::unique_ptr<TokenizerPool>> TokenizerPool::Create(
    const ModelConfig& model, std::size_t prompt_workers,
    std::size_t queue_limit, std::size_t decode_instances) {
  const std::string dir = model.ResolvedTokenizerDir();
  std::vector<std::shared_ptr<Tokenizer>> prompt;
  prompt.reserve(prompt_workers);
  for (std::size_t i = 0; i < prompt_workers; ++i) {
    INFERX_ASSIGN_OR_RETURN(auto instance, HFTokenizer::Load(dir));
    prompt.push_back(std::move(instance));
  }
  std::vector<std::shared_ptr<Tokenizer>> decode;
  decode.reserve(decode_instances);
  for (std::size_t i = 0; i < decode_instances; ++i) {
    INFERX_ASSIGN_OR_RETURN(auto instance, HFTokenizer::Load(dir));
    decode.push_back(std::move(instance));
  }
  return CreateWithTokenizers(std::move(prompt), std::move(decode),
                              queue_limit);
}

StatusOr<std::unique_ptr<TokenizerPool>> TokenizerPool::CreateWithTokenizers(
    std::vector<std::shared_ptr<Tokenizer>> prompt_instances,
    std::vector<std::shared_ptr<Tokenizer>> decode_instances,
    std::size_t queue_limit) {
  if (prompt_instances.empty()) {
    return InvalidArgumentError("tokenizer pool: no prompt instances");
  }
  auto pool = std::unique_ptr<TokenizerPool>(new TokenizerPool(
      prompt_instances.front(), queue_limit));
  pool->decode_ = std::move(decode_instances);
  pool->workers_.reserve(prompt_instances.size());
  for (auto& instance : prompt_instances) {
    pool->workers_.emplace_back(
        [pool = pool.get(), instance = std::move(instance)] {
          pool->WorkerLoop(std::move(instance));
        });
  }
  return pool;
}

TokenizerPool::TokenizerPool(std::shared_ptr<Tokenizer> primary,
                             std::size_t queue_limit)
    : queue_limit_(queue_limit), primary_(std::move(primary)) {}

TokenizerPool::~TokenizerPool() {
  {
    absl::MutexLock lock(&mu_);
    stopped_ = true;
  }
  for (auto& worker : workers_) {
    if (worker.joinable()) worker.join();
  }
}

Status TokenizerPool::Submit(TokenizeJob job) {
  absl::MutexLock lock(&mu_);
  return EnqueueLocked(std::move(job));
}

Status TokenizerPool::EnqueueLocked(TokenizeJob job) {
  if (stopped_) {
    return FailedPreconditionError("tokenizer pool: shutting down");
  }
  if (queue_.size() >= queue_limit_) {
    return ResourceExhaustedError("tokenizer queue full (limit ",
                                  queue_limit_, ")");
  }
  queue_.push_back(std::move(job));
  return OkStatus();
}

void TokenizerPool::WorkerLoop(std::shared_ptr<Tokenizer> tokenizer) {
  for (;;) {
    TokenizeJob job;
    {
      absl::MutexLock lock(&mu_);
      mu_.Await(absl::Condition(
          +[](void* p) {
            auto* self = static_cast<TokenizerPool*>(p);
            return self->stopped_ || !self->queue_.empty();
          },
          this));
      if (queue_.empty()) return;  // stopped_ with nothing pending.
      job = std::move(queue_.front());
      queue_.pop_front();
    }
    Process(job, *tokenizer);
  }
}

void TokenizerPool::Process(TokenizeJob& job, const Tokenizer& tokenizer) {
  StatusOr<std::vector<TokenId>> result =
      InvalidArgumentError("tokenizer job: empty payload");
  if (!job.messages_json.empty()) {
    // Chat completions: render the template, then encode WITHOUT adding
    // special tokens — the template already carries them (tokenizer.h
    // contract on ChatTemplateOptions).
    auto prompt = tokenizer.ApplyChatTemplate(job.messages_json,
                                              job.chat_options);
    if (!prompt.ok()) {
      job.on_done(std::move(prompt).status());
      return;
    }
    EncodeOptions options = job.encode_options;
    options.add_special_tokens = false;
    result = tokenizer.Encode(*prompt, options);
  } else if (!job.text.empty()) {
    result = tokenizer.Encode(job.text, job.encode_options);
  }
  job.on_done(std::move(result));
}

std::shared_ptr<Tokenizer> TokenizerPool::DecodeTokenizer(
    std::size_t index) const {
  if (decode_.empty() || index >= decode_.size()) return primary_;
  return decode_[index];
}

std::optional<int64_t> TokenizerPool::ModelMaxLength() const {
  return primary_->ModelMaxLength();
}

std::optional<TokenId> TokenizerPool::EosTokenId() const {
  return primary_->EosTokenId();
}

}  // namespace inferx::server

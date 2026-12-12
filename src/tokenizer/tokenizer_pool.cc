#include "inferx/tokenizer/tokenizer_pool.h"

#include <utility>

#include "inferx/tokenizer/hf_tokenizer.h"

namespace inferx {

StatusOr<std::unique_ptr<TokenizerPool>> TokenizerPool::Create(
    const ModelConfig& model, std::size_t workers, std::size_t queue_limit) {
  if (workers == 0) {
    return InvalidArgumentError("tokenizer pool: no prompt workers");
  }
  const std::string dir = model.ResolvedTokenizerDir();
  std::vector<std::shared_ptr<Tokenizer>> instances;
  instances.reserve(workers);
  for (std::size_t i = 0; i < workers; ++i) {
    INFERX_ASSIGN_OR_RETURN(auto instance, HFTokenizer::Load(dir));
    instances.push_back(std::move(instance));
  }
  // Decode instances load lazily per thread from the same directory.
  return CreateForTestWithFactory(
      std::move(instances),
      [dir] { return HFTokenizer::Load(dir); }, queue_limit);
}

StatusOr<std::unique_ptr<TokenizerPool>> TokenizerPool::CreateForTest(
    std::vector<std::shared_ptr<Tokenizer>> instances,
    std::size_t queue_limit) {
  if (instances.empty()) {
    return InvalidArgumentError("tokenizer pool: no instances");
  }
  auto shared = instances.front();
  return CreateForTestWithFactory(
      std::move(instances),
      [shared] { return StatusOr<std::shared_ptr<Tokenizer>>(shared); },
      queue_limit);
}

StatusOr<std::unique_ptr<TokenizerPool>> TokenizerPool::CreateForTestWithFactory(
    std::vector<std::shared_ptr<Tokenizer>> prompt_instances,
    std::function<StatusOr<std::shared_ptr<Tokenizer>>()> decode_factory,
    std::size_t queue_limit) {
  auto pool = std::unique_ptr<TokenizerPool>(new TokenizerPool(
      prompt_instances.front(), std::move(decode_factory), queue_limit));
  pool->workers_.reserve(prompt_instances.size());
  for (auto& instance : prompt_instances) {
    pool->workers_.emplace_back(
        [pool = pool.get(), instance = std::move(instance)] {
          pool->WorkerLoop(std::move(instance));
        });
  }
  return pool;
}

TokenizerPool::TokenizerPool(
    std::shared_ptr<Tokenizer> primary,
    std::function<StatusOr<std::shared_ptr<Tokenizer>>()> factory,
    std::size_t queue_limit)
    : queue_limit_(queue_limit),
      primary_(std::move(primary)),
      decode_factory_(std::move(factory)) {}

TokenizerPool::~TokenizerPool() {
  RequestStop();
  WaitStopped();
}

void TokenizerPool::RequestStop() {
  absl::MutexLock lock(mu_);
  stopped_ = true;
}

void TokenizerPool::WaitStopped() {
  for (auto& worker : workers_) {
    if (worker.joinable()) worker.join();
  }
}

EncodeAwaitable TokenizerPool::EncodeAsync(EncodeJob job, TaskPoster poster) {
  return EncodeAwaitable(this, std::move(job), std::move(poster));
}

Status TokenizerPool::Submit(EncodeJob job) {
  absl::MutexLock lock(mu_);
  return EnqueueLocked(std::move(job));
}

Status TokenizerPool::EnqueueLocked(EncodeJob job) {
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
    EncodeJob job;
    {
      absl::MutexLock lock(mu_);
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

void TokenizerPool::Process(EncodeJob& job, const Tokenizer& tokenizer) {
  StatusOr<std::vector<TokenId>> result =
      InvalidArgumentError("tokenizer job: empty payload");
  if (!job.messages_json.empty()) {
    // Chat completions: render the template, then encode WITHOUT adding
    // special tokens — the template already carries them (tokenizer.h
    // contract on ChatTemplateOptions).
    auto prompt =
        tokenizer.ApplyChatTemplate(job.messages_json, job.chat_options);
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

StatusOr<std::shared_ptr<Tokenizer>>
TokenizerPool::DecodeTokenizerForCurrentThread() {
  const auto thread = std::this_thread::get_id();
  {
    absl::MutexLock lock(mu_);
    if (stopped_) return FailedPreconditionError("tokenizer pool: shutting down");
    if (auto it = decoders_.find(thread); it != decoders_.end()) {
      return it->second;
    }
  }
  // Loading may read the model files. Keep the encode queue available.
  INFERX_ASSIGN_OR_RETURN(auto instance, decode_factory_());
  {
    absl::MutexLock lock(mu_);
    decoders_.emplace(thread, instance);
  }
  return instance;
}

VocabInfo TokenizerPool::vocab_info() const {
  VocabInfo vocab;
  vocab.max_token_id = primary_->MaxTokenId();
  vocab.eos_token_id = primary_->EosTokenId();
  vocab.model_max_len = primary_->ModelMaxLength().value_or(0);
  return vocab;
}

}  // namespace inferx

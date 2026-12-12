#ifndef INFERX_CONFIG_SCHEDULER_CONFIG_H_
#define INFERX_CONFIG_SCHEDULER_CONFIG_H_

namespace inferx {

/// \brief Tuning knobs of the scheduling policy.
struct SchedulerConfig {
  enum class Policy { kFCFS, kPriority, kFair, kWeightedFair };

  /// Token budget per step, across all scheduled requests.
  /// EXAMPLE: --max-num-batched-tokens 8192
  int max_num_batched_tokens = 4096;

  /// Upper bound on concurrently running requests.
  /// EXAMPLE: --max-num-seqs 64
  int max_num_seqs = 32;

  /// Bound on the waiting queue; admissions beyond it are rejected. Not
  /// exposed as a CLI flag yet.
  int queue_capacity = 64;

  /// Per-request output backpressure cap, in undelivered generated
  /// tokens (docs/design_review.md §5.6): above it the request is
  /// yielded from scheduling, and it resumes once the consumer drains
  /// below cap/2. <= 0 disables. Not exposed as a CLI flag yet.
  int64_t max_pending_tokens = 512;

  /// Whether a long prompt may be split across steps within the token budget. If false, a
  /// request with a prompt longer than the token budget is rejected.
  /// EXAMPLE: --no-enable-chunked-prefill
  bool enable_chunked_prefill = true;

  Policy policy = Policy::kFCFS;

  int64_t long_prefill_token_threshold = 0;
};

}  // namespace inferx

#endif  // INFERX_CONFIG_SCHEDULER_CONFIG_H_

#ifndef INFERX_SERVER_INFERENCE_SERVICE_H_
#define INFERX_SERVER_INFERENCE_SERVICE_H_

#include <cstdint>
#include <vector>

#include "inferx/core/status.h"
#include "inferx/engine/request_types.h"
#include "inferx/sampling/sampling_params.h"
#include "inferx/tokenizer/id.h"
#include "server/request_stream.h"
#include "server/serving_types.h"

namespace inferx::server {

/// \brief The immutable submission spec for one inference request: what
///        the serving layer hands the engine. The engine's internal
///        mutable Request (scheduler state machine) never crosses this
///        boundary — EngineCore translates between the two
///        (docs/server_design.md §12.2).
struct GenerateRequest {
  /// Engine-assigned unique id (InferenceService::AllocateId).
  RequestId id = 0;
  /// Prompt token ids; moved in and treated as immutable.
  std::vector<TokenId> prompt_tokens;
  /// Sampling parameters; max_tokens is the generation bound.
  sampling::SamplingParams sampling;
  /// Monotonic arrival timestamp in seconds (FCFS ordering, latency
  /// metrics, timeouts). 0.0 = unset today.
  double arrival_time = 0.0;
};

/// \brief The serving-side inference boundary: everything the endpoint
///        handlers see of the engine. EngineCore implements it
///        in-process; the API is complete enough that an IPC/RPC
///        implementation could replace it without touching the HTTP
///        layer (docs/server_design.md §12.2).
///
/// Threading: all methods are thread-safe.
class InferenceService {
 public:
  virtual ~InferenceService() = default;

  InferenceService() = default;
  InferenceService(const InferenceService&) = delete;
  InferenceService& operator=(const InferenceService&) = delete;

  /// \brief Mints request ids (thread-safe; monotonic from 1).
  virtual RequestId AllocateId() = 0;

  /// \brief Submits a request. \p poster pins the caller's event loop:
  ///        every event delivery and Next() resumption happens there.
  ///
  /// \return The pull-side stream, or a synchronous error (queue full →
  ///         ResourceExhausted, shutting down → FailedPrecondition).
  virtual StatusOr<RequestStream> Submit(GenerateRequest request,
                                         TaskPoster poster) = 0;

  /// \brief Cancels a request (idempotent; unknown ids ignored).
  virtual void Cancel(RequestId id) = 0;
};

}  // namespace inferx::server

#endif  // INFERX_SERVER_INFERENCE_SERVICE_H_

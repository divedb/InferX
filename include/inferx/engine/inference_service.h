#ifndef INFERX_ENGINE_INFERENCE_SERVICE_H_
#define INFERX_ENGINE_INFERENCE_SERVICE_H_

#include "inferx/core/status.h"
#include "inferx/core/task_poster.h"
#include "inferx/engine/request.h"
#include "inferx/engine/request_stream.h"

namespace inferx {

/// \brief The engine's client API: everything the serving layer sees
///        of the engine. EngineCore implements it in-process; the API
///        is complete enough that an IPC/RPC implementation could
///        replace it without touching the HTTP layer
///        (docs/server_design.md §4).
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

  /// \brief Takes ownership of a fresh Request with an ID from AllocateId().
  ///        Do not retain views into the moved request.
  ///        \p poster pins the caller's event loop:
  ///        every event delivery and Next() resumption happens there.
  ///
  /// \return The pull-side stream, or a synchronous error (queue full →
  ///         ResourceExhausted, shutting down → FailedPrecondition).
  virtual StatusOr<RequestStream> Submit(Request request,
                                         TaskPoster poster) = 0;

  /// \brief Cancels a request (idempotent; unknown ids ignored).
  virtual void Cancel(RequestId id) = 0;
};

}  // namespace inferx

#endif  // INFERX_ENGINE_INFERENCE_SERVICE_H_

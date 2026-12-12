#ifndef INFERX_SERVER_SERVER_STATE_H_
#define INFERX_SERVER_SERVER_STATE_H_

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <stop_token>

namespace inferx::server {

/// \brief The cross-request serving state shared by the HTTP layer:
///        the in-flight request count (admission + drain accounting)
///        and the drain phase (docs/server_design.md §12.2).
///
/// Threading: all methods are thread-safe. Admission runs on the
/// coro_http IO threads; BeginDrain() is called from the shutdown path
/// (signal thread, engine failure hook, admin endpoint).
class ServerState {
 public:
  /// \param max_inflight_requests Admission cap for gated (inference)
  ///                              requests; the ServerConfig field of
  ///                              the same name.
  explicit ServerState(std::size_t max_inflight_requests);

  ServerState(const ServerState&) = delete;
  ServerState& operator=(const ServerState&) = delete;

  /// \brief Transitions to draining (one-way for the lifetime of the
  ///        server): new requests are rejected, in-flight coroutines
  ///        keep running to completion.
  void BeginDrain();

  // Called on the Run thread after BeginDrain. At the deadline request
  // cancellation, then keep the IO pool alive through the last callback.
  void WaitForDrain(std::chrono::steady_clock::duration timeout);
  std::stop_token cancellation() const { return cancel_.get_token(); }

  bool draining() const;

  /// \brief Requests currently in flight (gated and ungated).
  std::size_t inflight() const;

  /// \brief RAII slot holder. Gated guards enforce the admission cap
  ///        (inference endpoints); ungated guards only track the
  ///        request for draining. Both reject work after BeginDrain().
  class Guard {
   public:
    /// \param state Shared serving state.
    /// \param gated Enforce max_inflight_requests (inference
    ///              endpoints). Ungated guards only track the request
    ///              for draining.
    Guard(ServerState& state, bool gated);

    ~Guard();  // Releases the slot when admitted.

    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;

    bool admitted() const { return admitted_; }

   private:
    ServerState& state_;
    bool admitted_ = false;
  };

 private:
  const std::size_t max_inflight_requests_;
  // Admission and BeginDrain must be ordered: shutdown may stop the IO
  // loop as soon as it observes zero in-flight requests after BeginDrain.
  mutable std::mutex mu_;
  std::condition_variable drained_;
  std::stop_source cancel_;
  std::size_t inflight_ = 0;
  bool draining_ = false;
};

}  // namespace inferx::server

#endif  // INFERX_SERVER_SERVER_STATE_H_

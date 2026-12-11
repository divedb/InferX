#include "server/server_state.h"

namespace inferx::server {

ServerState::ServerState(std::size_t max_inflight_requests)
    : max_inflight_requests_(max_inflight_requests) {}

bool ServerState::Admit() {
  if (draining()) return false;
  std::size_t current = inflight_.load(std::memory_order_relaxed);
  for (;;) {
    if (current >= max_inflight_requests_) return false;
    if (inflight_.compare_exchange_weak(current, current + 1,
                                        std::memory_order_acq_rel,
                                        std::memory_order_relaxed)) {
      return true;
    }
  }
}

void ServerState::BeginDrain() {
  draining_.store(true, std::memory_order_release);
}

bool ServerState::draining() const {
  return draining_.load(std::memory_order_acquire);
}

std::size_t ServerState::inflight() const {
  return inflight_.load(std::memory_order_relaxed);
}

ServerState::Guard::Guard(ServerState& state, bool gated) : state_(state) {
  if (gated) {
    admitted_ = state_.Admit();
  } else {
    state_.inflight_.fetch_add(1, std::memory_order_acq_rel);
    admitted_ = true;
  }
}

ServerState::Guard::~Guard() {
  if (admitted_) {
    state_.inflight_.fetch_sub(1, std::memory_order_acq_rel);
  }
}

}  // namespace inferx::server

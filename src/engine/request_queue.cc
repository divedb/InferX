#include "inferx/engine/request_queue.h"

#include <utility>

namespace inferx {

RequestQueue::RequestQueue(std::size_t capacity) : capacity_(capacity) {}

Status RequestQueue::Push(RequestState request) {
  if (requests_.size() >= capacity_) {
    return ResourceExhaustedError("waiting queue is full (capacity ",
                                  capacity_, ")");
  }
  requests_.push_back(std::move(request));
  return OkStatus();
}

StatusOr<RequestState> RequestQueue::Pop() {
  if (requests_.empty()) {
    return NotFoundError("waiting queue is empty");
  }
  RequestState front = std::move(requests_.front());
  requests_.pop_front();
  return front;
}

void RequestQueue::PushFront(RequestState request) {
  requests_.push_front(std::move(request));
}

std::optional<RequestState> RequestQueue::Erase(uint64_t request_id) {
  for (auto it = requests_.begin(); it != requests_.end(); ++it) {
    if (it->GetRequestId() == request_id) {
      RequestState removed = std::move(*it);
      requests_.erase(it);
      return removed;
    }
  }
  return std::nullopt;
}

RequestState* RequestQueue::Find(uint64_t request_id) {
  for (RequestState& request : requests_) {
    if (request.GetRequestId() == request_id) return &request;
  }
  return nullptr;
}

}  // namespace inferx

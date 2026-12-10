#include "inferx/dist/worker_ipc.h"

#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#include <ctime>
#include <memory>
#include <string>
#include <utility>

#include "absl/strings/str_cat.h"

namespace inferx {
namespace {

constexpr uint32_t kQueueDepth = 256;

// A bounded single-producer/single-consumer ring living in a POSIX shared
// memory object, so the queue is kernel-persistent and cross-process like
// the Boost.InterProcess message_queue it replaces. pthread objects are
// created PTHREAD_PROCESS_SHARED so workers in other processes can wait on
// them through the shared mapping.
struct ShmQueue {
  pthread_mutex_t mu;
  pthread_cond_t not_empty;
  pthread_cond_t not_full;
  uint32_t head;   // index of the next slot to read
  uint32_t count;  // messages currently queued
  uint8_t buf[kQueueDepth][sizeof(WireMessage)];
};

// shm_open names must start with '/' and contain no other slashes; the
// public channel names carry no slash, so prefix it here.
std::string ShmName(const std::string& name) { return "/" + name; }

Status ErrnoStatus(const char* what) {
  return InternalError("ipc ", what, ": ", std::strerror(errno));
}

}  // namespace

struct MessageChannel::Impl {
  std::string name;
  ShmQueue* queue = nullptr;
  bool owned = false;  // The creator removes the kernel object on teardown.

  ~Impl() {
    if (queue != nullptr) {
      ::munmap(queue, sizeof(ShmQueue));
    }
  }
};

IpcChannelNames MakeIpcChannelNames(uint64_t session) {
  const std::string prefix = absl::StrCat("inferx_dist_", session);
  return IpcChannelNames{prefix + "_commands", prefix + "_events"};
}

StatusOr<MessageChannel> MessageChannel::Create(const std::string& name) {
  // A crashed prior session may have left the kernel object behind; the
  // session id makes stale names foreign, and removing a name we are about
  // to create is harmless.
  const std::string shm_name = ShmName(name);
  ::shm_unlink(shm_name.c_str());

  const int fd = ::shm_open(shm_name.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  if (fd < 0) {
    return ErrnoStatus("create");
  }
  if (::ftruncate(fd, sizeof(ShmQueue)) != 0) {
    const int err = errno;
    ::close(fd);
    ::shm_unlink(shm_name.c_str());
    errno = err;
    return ErrnoStatus("create");
  }
  auto* queue = static_cast<ShmQueue*>(
      ::mmap(nullptr, sizeof(ShmQueue), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
  ::close(fd);
  if (queue == MAP_FAILED) {
    ::shm_unlink(shm_name.c_str());
    return ErrnoStatus("create");
  }

  pthread_mutexattr_t mutex_attr;
  pthread_condattr_t cond_attr;
  ::pthread_mutexattr_init(&mutex_attr);
  ::pthread_mutexattr_setpshared(&mutex_attr, PTHREAD_PROCESS_SHARED);
  ::pthread_condattr_init(&cond_attr);
  ::pthread_condattr_setpshared(&cond_attr, PTHREAD_PROCESS_SHARED);
  ::pthread_mutex_init(&queue->mu, &mutex_attr);
  ::pthread_cond_init(&queue->not_empty, &cond_attr);
  ::pthread_cond_init(&queue->not_full, &cond_attr);
  ::pthread_mutexattr_destroy(&mutex_attr);
  ::pthread_condattr_destroy(&cond_attr);
  queue->head = 0;
  queue->count = 0;

  auto impl = std::make_shared<Impl>();
  impl->name = name;
  impl->queue = queue;
  impl->owned = true;
  return MessageChannel(std::move(impl));
}

StatusOr<MessageChannel> MessageChannel::Open(const std::string& name) {
  const int fd = ::shm_open(ShmName(name).c_str(), O_RDWR | O_CLOEXEC, 0);
  if (fd < 0) {
    return ErrnoStatus("open");
  }
  auto* queue = static_cast<ShmQueue*>(
      ::mmap(nullptr, sizeof(ShmQueue), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
  ::close(fd);
  if (queue == MAP_FAILED) {
    return ErrnoStatus("open");
  }

  auto impl = std::make_shared<Impl>();
  impl->name = name;
  impl->queue = queue;
  return MessageChannel(std::move(impl));
}

Status MessageChannel::Send(const WireMessage& message) {
  ShmQueue* q = impl_->queue;
  ::pthread_mutex_lock(&q->mu);
  while (q->count == kQueueDepth) {
    ::pthread_cond_wait(&q->not_full, &q->mu);
  }
  std::memcpy(q->buf[(q->head + q->count) % kQueueDepth], &message, sizeof(WireMessage));
  ++q->count;
  ::pthread_cond_signal(&q->not_empty);
  ::pthread_mutex_unlock(&q->mu);
  return OkStatus();
}

bool MessageChannel::TryReceive(uint32_t timeout_ms, WireMessage* out) {
  timespec deadline{};
  ::clock_gettime(CLOCK_REALTIME, &deadline);
  deadline.tv_sec += timeout_ms / 1000;
  deadline.tv_nsec += static_cast<long>(timeout_ms % 1000) * 1000000L;
  if (deadline.tv_nsec >= 1000000000L) {
    deadline.tv_sec += 1;
    deadline.tv_nsec -= 1000000000L;
  }

  ShmQueue* q = impl_->queue;
  ::pthread_mutex_lock(&q->mu);
  while (q->count == 0) {
    if (::pthread_cond_timedwait(&q->not_empty, &q->mu, &deadline) == ETIMEDOUT) {
      ::pthread_mutex_unlock(&q->mu);
      return false;
    }
  }
  std::memcpy(out, q->buf[q->head], sizeof(WireMessage));
  q->head = (q->head + 1) % kQueueDepth;
  --q->count;
  ::pthread_cond_signal(&q->not_full);
  ::pthread_mutex_unlock(&q->mu);
  return true;
}

void MessageChannel::Remove() {
  if (impl_ && impl_->owned) {
    ::shm_unlink(ShmName(impl_->name).c_str());
    impl_->owned = false;
  }
}

}  // namespace inferx

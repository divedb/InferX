#include "inferx/models/loading/safe_tensors_reader.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#include <system_error>

namespace inferx {

std::expected<SafeTensorReader, SafeTensorError> SafeTensorReader::Open(
    const std::filesystem::path& path) {
  std::error_code ec;
  const std::uintmax_t file_size = std::filesystem::file_size(path, ec);

  if (ec) {
    return std::unexpected(SafeTensorError{
        .code = ec == std::errc::no_such_file_or_directory ? SafeTensorErrorCode::kFileNotFound
                                                           : SafeTensorErrorCode::kIoError,
        .message = "stat(" + path.string() + "): " + ec.message()});
  }

  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return std::unexpected(
        SafeTensorError{.code = SafeTensorErrorCode::kIoError,
                        .message = "open(" + path.string() + "): " + std::strerror(errno)});
  }

  // Covers, among other things, a zero-byte file: mapping an empty region
  // fails at this layer rather than reaching SafeTensorsView::Parse(), so
  // it surfaces as kIoError here instead of the more specific
  // kHeaderTooSmall Parse() would have reported for a merely-too-small
  // (but nonzero) file.
  void* addr =
      ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, /*offset=*/0);
  ::close(fd);
  if (addr == MAP_FAILED) {
    return std::unexpected(
        SafeTensorError{.code = SafeTensorErrorCode::kIoError,
                        .message = "mmap(" + path.string() + "): " + std::strerror(errno)});
  }

  SafeTensorReader reader;
  reader.mapping_ = Mapping(addr, file_size);

  const auto* base = static_cast<const std::byte*>(addr);
  const std::span<const std::byte> bytes(base, file_size);

  std::expected<SafeTensorsView, SafeTensorError> parsed = SafeTensorsView::Parse(bytes);

  if (!parsed.has_value()) {
    return std::unexpected(std::move(parsed.error()));
  }

  reader.view_ = std::move(*parsed);

  return reader;
}

}  // namespace inferx

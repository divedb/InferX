#include <sstream>

#include "generate.h"
#include "gtest/gtest.h"
#include "session_test_support.h"

namespace inferx::test {
namespace {

TEST(EngineExample, StreamsText) {
  auto engine = MakeEngine();
  std::ostringstream out;
  auto status = example::Run(*engine, "hello", out);
  ASSERT_TRUE(status.ok()) << status;
  EXPECT_EQ(out.str(), "ab");
}

TEST(EngineExample, ReportsFailureBeforeStart) {
  auto engine = MakeEngine();
  std::ostringstream out;
  auto status = example::Run(*engine, "", out);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_TRUE(out.str().empty());
}

TEST(EngineExample, ReportsBackendFailure) {
  auto engine = MakeEngine(MakeCore(InternalError("executor failed")));
  std::ostringstream out;
  auto status = example::Run(*engine, "hello", out);
  EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
  EXPECT_TRUE(out.str().empty());
}

}  // namespace
}  // namespace inferx::test

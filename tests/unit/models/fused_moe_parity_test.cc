// Numerics and parity gate for the MoE expert bank
// (docs/design_review.md 5.4): the device-side dispatch — grouped GEMM
// over device-resident descriptors, no host round-trip — must match the
// host reference loop (per-expert cuBLAS), and both must match an FP32
// CPU reference computed from the same BF16-rounded inputs. The
// dispatch primitives themselves (offsets, slot layout) must be
// bit-identical between the two paths.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "gtest/gtest.h"
#include "inferx/core/device_buffer.h"
#include "inferx/core/device_runtime.h"
#include "inferx/dist/comm.h"
#include "inferx/models/layers/fused_moe.h"
#include "inferx/models/scratch_arena.h"
#include "inferx/ops/moe.h"
#include "inferx/ops/op_context.h"

namespace inferx {
namespace models {
namespace {

constexpr int64_t kExperts = 8, kHidden = 64, kInter = 32, kRows = 24, kTopk = 2;
constexpr unsigned kSeed = 20261211;

uint16_t F32ToBf16(float f) {
  std::uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  const std::uint32_t lsb = (bits >> 16) & 1;
  const std::uint32_t rounding = 0x7fff + lsb;
  return static_cast<std::uint16_t>((bits + rounding) >> 16);
}

float Bf16ToF32(std::uint16_t u) {
  const std::uint32_t bits = static_cast<std::uint32_t>(u) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

struct Case {
  std::vector<std::int32_t> indices;  // [rows * topk] expert ids.
  std::vector<float> weights;         // [rows * topk] routing weights.
};

/// Uniform routing: every expert is hit; weights normalized per row.
Case UniformRouting() {
  Case c;
  for (int64_t r = 0; r < kRows; ++r) {
    const std::int32_t e0 = static_cast<std::int32_t>(r % kExperts);
    const std::int32_t e1 = static_cast<std::int32_t>((r + 3) % kExperts);
    c.indices.push_back(e0);
    c.indices.push_back(e1);
    c.weights.push_back(0.75f);
    c.weights.push_back(0.25f);
  }
  return c;
}

/// Skewed routing: expert 3 takes half the batch as the hot expert,
/// experts 1, 5, and 7 stay empty (their grouped-GEMM problems are m=0),
/// one slot weight is negative.
Case SkewedRouting() {
  Case c;
  for (int64_t r = 0; r < kRows; ++r) {
    std::int32_t e0, e1;
    if (r < kRows / 2) {
      e0 = 3;                                     // The hot expert.
      e1 = (r % 2 == 0) ? 2 : 4;
    } else {
      e0 = (r % 2 == 0) ? 0 : 2;
      e1 = (r % 3 == 0) ? 4 : 6;
    }
    c.indices.push_back(e0);
    c.indices.push_back(e1);
    c.weights.push_back(0.6f);
    c.weights.push_back(-0.4f);
  }
  return c;
}

class FusedMoeParityTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto runtime = RuntimeFor(Device::Cuda(0));
    ASSERT_TRUE(runtime.ok()) << runtime.status();
    runtime_ = *runtime;
    ASSERT_TRUE(runtime_->Activate().ok());
    auto stream = runtime_->Streams().CreateStream(StreamPriority::kNormal);
    ASSERT_TRUE(stream.ok());
    stream_ = std::move(*stream);
    op_ = std::make_unique<ops::OpContext>(*runtime_, stream_.Get());

    auto bank = FusedExperts::Create(kExperts, kHidden, kInter, /*tp_size=*/1,
                                     /*tp_rank=*/0, ops::Activation::kSilu,
                                     DataType::kBFloat16, Device::Cuda(0));
    ASSERT_TRUE(bank.ok()) << bank.status();
    bank_ = std::make_unique<FusedExperts>(std::move(*bank));

    // Deterministic weights and activations, rounded to BF16 once and
    // used in that rounded form everywhere (device and reference alike).
    std::mt19937 rng(kSeed);
    std::uniform_real_distribution<float> uniform(-1.f, 1.f);
    const float xavier = 1.f / std::sqrt(static_cast<float>(kHidden));
    const float down_scale = 1.f / std::sqrt(static_cast<float>(kInter));

    hidden_.resize(kRows * kHidden);
    for (float& v : hidden_) v = uniform(rng) * 0.2f;
    gate_up_.resize(kExperts * 2 * kInter * kHidden);
    for (float& v : gate_up_) v = uniform(rng) * xavier;
    down_.resize(kExperts * kHidden * kInter);
    for (float& v : down_) v = uniform(rng) * down_scale;

    hidden_bf16_.resize(hidden_.size());
    for (size_t i = 0; i < hidden_.size(); ++i) hidden_bf16_[i] = F32ToBf16(hidden_[i]);
    gate_up_bf16_.resize(gate_up_.size());
    for (size_t i = 0; i < gate_up_.size(); ++i) gate_up_bf16_[i] = F32ToBf16(gate_up_[i]);
    down_bf16_.resize(down_.size());
    for (size_t i = 0; i < down_.size(); ++i) down_bf16_[i] = F32ToBf16(down_[i]);

    // Keep the reference on the rounded values.
    for (size_t i = 0; i < hidden_.size(); ++i) hidden_[i] = Bf16ToF32(hidden_bf16_[i]);
    for (size_t i = 0; i < gate_up_.size(); ++i) gate_up_[i] = Bf16ToF32(gate_up_bf16_[i]);
    for (size_t i = 0; i < down_.size(); ++i) down_[i] = Bf16ToF32(down_bf16_[i]);

    Upload(bank_->MutableGateUpWeight(), gate_up_bf16_);
    Upload(bank_->MutableDownWeight(), down_bf16_);
  }

  void Upload(Tensor* tensor, const std::vector<std::uint16_t>& bits) {
    ASSERT_TRUE(tensor != nullptr);
    ASSERT_TRUE(runtime_
                    ->Memory()
                    .CopyAsync(tensor->Data(), bits.data(), bits.size() * sizeof(std::uint16_t),
                               CopyKind::kHostToDevice, stream_.Get())
                    .ok());
  }

  /// Runs the expert bank in the requested dispatch mode and returns the
  /// [rows, hidden] outputs as host floats.
  std::vector<float> RunForward(const Case& c, bool device_mode) {
    ::setenv("INFERX_MOE_DEVICE_DISPATCH", device_mode ? "1" : "0", /*overwrite=*/1);
    auto upload = [&](Tensor* tensor, const void* data, size_t bytes) -> bool {
      return runtime_->Memory()
          .CopyAsync(tensor->Data(), data, bytes, CopyKind::kHostToDevice, stream_.Get())
          .ok();
    };
    auto hidden = Tensor::Empty(DataType::kBFloat16, Shape({kRows, kHidden}), runtime_->device());
    auto indices =
        Tensor::Empty(DataType::kInt32, Shape({static_cast<int64_t>(c.indices.size())}),
                      runtime_->device());
    auto weights =
        Tensor::Empty(DataType::kFloat32, Shape({static_cast<int64_t>(c.weights.size())}),
                      runtime_->device());
    auto out = Tensor::Empty(DataType::kBFloat16, Shape({kRows, kHidden}), runtime_->device());
    if (!hidden.ok() || !indices.ok() || !weights.ok() || !out.ok()) {
      ADD_FAILURE() << "tensor allocation failed";
      return {};
    }
    if (!upload(&*hidden, hidden_bf16_.data(), hidden_bf16_.size() * sizeof(std::uint16_t)) ||
        !upload(&*indices, c.indices.data(), c.indices.size() * sizeof(std::int32_t)) ||
        !upload(&*weights, c.weights.data(), c.weights.size() * sizeof(float))) {
      ADD_FAILURE() << "upload failed";
      return {};
    }

    ScratchArena scratch = ScratchArena::Measuring(runtime_->device());
    SingleRankComm comm;
    const Status forward =
        bank_->Forward(*op_, scratch, comm, *hidden, *indices, *weights, *out);
    if (!forward.ok()) {
      ADD_FAILURE() << "FusedExperts::Forward failed: " << forward;
      return {};
    }
    if (!runtime_->Streams().SynchronizeStream(stream_.Get()).ok()) {
      ADD_FAILURE() << "stream sync failed";
      return {};
    }

    std::vector<std::uint16_t> out_bf16(hidden_bf16_.size());
    if (!runtime_->Memory()
             .CopyAsync(out_bf16.data(), out->Data(), out_bf16.size() * sizeof(std::uint16_t),
                        CopyKind::kDeviceToHost, stream_.Get())
             .ok() ||
        !runtime_->Streams().SynchronizeStream(stream_.Get()).ok()) {
      ADD_FAILURE() << "download failed";
      return {};
    }
    std::vector<float> result(out_bf16.size());
    for (size_t i = 0; i < out_bf16.size(); ++i) result[i] = Bf16ToF32(out_bf16[i]);
    return result;
  }

  /// FP32 CPU reference over the same BF16-rounded inputs.
  std::vector<float> Reference(const Case& c) const {
    std::vector<float> out(kRows * kHidden, 0.f);
    for (int64_t r = 0; r < kRows; ++r) {
      for (int k = 0; k < kTopk; ++k) {
        const int e = c.indices[r * kTopk + k];
        const float w = c.weights[r * kTopk + k];
        // gate/up: rows [e*2I, e*2I+I) and [e*2I+I, (e+1)*2I) of the stack.
        const float* gate_w = &gate_up_[(e * 2 * kInter) * kHidden];
        const float* up_w = &gate_up_[(e * 2 * kInter + kInter) * kHidden];
        const float* down_w = &down_[e * kHidden * kInter];
        const float* x = &hidden_[r * kHidden];
        float gated[kInter];
        for (int64_t i = 0; i < kInter; ++i) {
          float gate = 0.f, up = 0.f;
          for (int64_t h = 0; h < kHidden; ++h) {
            gate += x[h] * gate_w[i * kHidden + h];
            up += x[h] * up_w[i * kHidden + h];
          }
          gated[i] = gate / (1.f + std::exp(-gate)) * up;  // silu(gate) * up
        }
        for (int64_t h = 0; h < kHidden; ++h) {
          float y = 0.f;
          for (int64_t i = 0; i < kInter; ++i) y += gated[i] * down_w[h * kInter + i];
          out[r * kHidden + h] += w * y;
        }
      }
    }
    return out;
  }

  static void ExpectClose(const std::vector<float>& actual, const std::vector<float>& expected,
                          float atol, float rtol, const char* what) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
      const float tolerance = atol + rtol * std::fabs(expected[i]);
      ASSERT_LE(std::fabs(actual[i] - expected[i]), tolerance)
          << what << " mismatch at index " << i << ": actual " << actual[i] << " vs expected "
          << expected[i] << " (tolerance " << tolerance << ")";
    }
  }

  DeviceRuntime* runtime_ = nullptr;
  OwnedStream stream_ = OwnedStream(DeviceStream{}, nullptr);
  std::unique_ptr<ops::OpContext> op_;
  std::unique_ptr<FusedExperts> bank_;
  std::vector<float> hidden_, gate_up_, down_;
  std::vector<std::uint16_t> hidden_bf16_, gate_up_bf16_, down_bf16_;
};

TEST_F(FusedMoeParityTest, DeviceDispatchMatchesHostLoopAndReference) {
  for (const Case& c : {UniformRouting(), SkewedRouting()}) {
    const std::vector<float> reference = Reference(c);
    const std::vector<float> host = RunForward(c, /*device_mode=*/false);
    const std::vector<float> device = RunForward(c, /*device_mode=*/true);

    // Both dispatch paths track the FP32 reference.
    ExpectClose(host, reference, /*atol=*/5e-3f, /*rtol=*/5e-2f, "host loop vs reference");
    ExpectClose(device, reference, /*atol=*/5e-3f, /*rtol=*/5e-2f, "device path vs reference");
    // And each other (same fp32 accumulation, different tile order).
    ExpectClose(device, host, /*atol=*/5e-3f, /*rtol=*/5e-2f, "device path vs host loop");
  }
}

TEST_F(FusedMoeParityTest, DeviceDispatchOffsetsMatchHostOffsets) {
  const Case c = SkewedRouting();
  const int64_t total = static_cast<int64_t>(c.indices.size());

  auto upload = [&](Tensor* tensor, const void* data, size_t bytes) {
    EXPECT_TRUE(runtime_->Memory()
                    .CopyAsync(tensor->Data(), data, bytes, CopyKind::kHostToDevice,
                               stream_.Get())
                    .ok());
  };

  // Host reference dispatch.
  auto host_counts = Tensor::Empty(DataType::kInt32, Shape({kExperts}), runtime_->device());
  auto host_offsets_t = Tensor::Empty(DataType::kInt32, Shape({kExperts + 1}), runtime_->device());
  auto host_cursor = Tensor::Empty(DataType::kInt32, Shape({kExperts}), runtime_->device());
  auto host_indices =
      Tensor::Empty(DataType::kInt32, Shape({total}), runtime_->device());
  auto host_weights =
      Tensor::Empty(DataType::kFloat32, Shape({total}), runtime_->device());
  ASSERT_TRUE(host_counts.ok() && host_offsets_t.ok() && host_cursor.ok() &&
              host_indices.ok() && host_weights.ok());
  upload(&*host_indices, c.indices.data(), c.indices.size() * sizeof(std::int32_t));
  upload(&*host_weights, c.weights.data(), c.weights.size() * sizeof(float));
  auto host_offsets = ops::BuildExpertDispatch(*op_, *host_indices, *host_weights, kExperts,
                                               *host_counts, *host_offsets_t, *host_cursor,
                                               *host_indices, *host_weights);
  ASSERT_TRUE(host_offsets.ok()) << host_offsets.status();
  const std::vector<int64_t>& offsets = *host_offsets;

  // Device dispatch over fresh buffers.
  auto dev_counts = Tensor::Empty(DataType::kInt32, Shape({kExperts}), runtime_->device());
  auto dev_offsets_t = Tensor::Empty(DataType::kInt32, Shape({kExperts + 1}), runtime_->device());
  auto dev_cursor = Tensor::Empty(DataType::kInt32, Shape({kExperts}), runtime_->device());
  auto dev_indices = Tensor::Empty(DataType::kInt32, Shape({total}), runtime_->device());
  auto dev_weights = Tensor::Empty(DataType::kFloat32, Shape({total}), runtime_->device());
  ASSERT_TRUE(dev_counts.ok() && dev_offsets_t.ok() && dev_cursor.ok() && dev_indices.ok() &&
              dev_weights.ok());
  upload(&*dev_indices, c.indices.data(), c.indices.size() * sizeof(std::int32_t));
  upload(&*dev_weights, c.weights.data(), c.weights.size() * sizeof(float));
  EXPECT_TRUE(ops::BuildExpertDispatchDevice(*op_, *dev_indices, *dev_weights, kExperts,
                                             *dev_counts, *dev_offsets_t, *dev_cursor,
                                             *dev_indices, *dev_weights)
                  .ok());

  // Offsets must be bit-identical (the slot layout follows from them).
  std::vector<std::int32_t> device_offsets(kExperts + 1);
  ASSERT_TRUE(runtime_
                  ->Memory()
                  .CopyAsync(device_offsets.data(), dev_offsets_t->Data(),
                             device_offsets.size() * sizeof(std::int32_t), CopyKind::kDeviceToHost,
                             stream_.Get())
                  .ok());
  ASSERT_TRUE(runtime_->Streams().SynchronizeStream(stream_.Get()).ok());
  for (int64_t e = 0; e <= kExperts; ++e) {
    EXPECT_EQ(device_offsets[e], offsets[e]) << "offset " << e << " disagrees";
  }
  // Skewed case shape: three experts stay empty.
  EXPECT_EQ(offsets[2] - offsets[1], 0);
  EXPECT_EQ(offsets[6] - offsets[5], 0);
  EXPECT_EQ(offsets[8] - offsets[7], 0);
  EXPECT_GT(offsets[4] - offsets[3], 0);
}

}  // namespace
}  // namespace models
}  // namespace inferx

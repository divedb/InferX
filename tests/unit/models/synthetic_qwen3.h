#ifndef INFERX_TESTS_SYNTHETIC_QWEN3_H_
#define INFERX_TESTS_SYNTHETIC_QWEN3_H_

// Shared test fixture: a tiny synthetic Qwen3 checkpoint written to disk
// as BF16 safetensors (extracted from qwen3_forward_test.cc so the engine
// GPU tests can drive the same model through ModelRunner).

#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace inferx::models {

// ---- Tiny architecture ----------------------------------------------------

inline constexpr int64_t kSyntheticVocab = 96, kSyntheticHidden = 256,
                         kSyntheticLayers = 2, kSyntheticHeads = 4,
                         kSyntheticKvHeads = 2, kSyntheticHeadDim = 64,
                         kSyntheticInter = 512;
inline constexpr int64_t kSyntheticBlockSize = 16;
inline constexpr float kSyntheticEps = 1e-6f;

struct HostWeight {
  std::vector<int64_t> shape;
  std::vector<float> data;
};

using HostWeights = std::map<std::string, HostWeight>;

// ---- Synthetic checkpoint -------------------------------------------------

inline HostWeights MakeSyntheticWeights(unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> uniform(-1.f, 1.f);
  auto fill = [&](HostWeight& w, int64_t fan_in) {
    const float scale = 1.f / std::sqrt(static_cast<float>(fan_in));
    for (float& x : w.data) x = uniform(rng) * scale;
  };

  HostWeights weights;
  auto add = [&](const std::string& name, std::vector<int64_t> shape) -> HostWeight& {
    int64_t numel = 1;
    for (int64_t d : shape) numel *= d;
    return weights[name] = HostWeight{std::move(shape), std::vector<float>(numel)};
  };

  fill(add("model.embed_tokens.weight", {kSyntheticVocab, kSyntheticHidden}),
       kSyntheticHidden);
  for (int64_t layer = 0; layer < kSyntheticLayers; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer);
    fill(add(p + ".self_attn.q_proj.weight",
             {kSyntheticHeads * kSyntheticHeadDim, kSyntheticHidden}),
         kSyntheticHidden);
    fill(add(p + ".self_attn.k_proj.weight",
             {kSyntheticKvHeads * kSyntheticHeadDim, kSyntheticHidden}),
         kSyntheticHidden);
    fill(add(p + ".self_attn.v_proj.weight",
             {kSyntheticKvHeads * kSyntheticHeadDim, kSyntheticHidden}),
         kSyntheticHidden);
    fill(add(p + ".self_attn.o_proj.weight",
             {kSyntheticHidden, kSyntheticHeads * kSyntheticHeadDim}),
         kSyntheticHeads * kSyntheticHeadDim);
    fill(add(p + ".self_attn.q_norm.weight", {kSyntheticHeadDim}),
         kSyntheticHeadDim);
    fill(add(p + ".self_attn.k_norm.weight", {kSyntheticHeadDim}),
         kSyntheticHeadDim);
    fill(add(p + ".mlp.gate_proj.weight", {kSyntheticInter, kSyntheticHidden}),
         kSyntheticHidden);
    fill(add(p + ".mlp.up_proj.weight", {kSyntheticInter, kSyntheticHidden}),
         kSyntheticHidden);
    fill(add(p + ".mlp.down_proj.weight", {kSyntheticHidden, kSyntheticInter}),
         kSyntheticInter);
    fill(add(p + ".input_layernorm.weight", {kSyntheticHidden}), kSyntheticHidden);
    fill(add(p + ".post_attention_layernorm.weight", {kSyntheticHidden}),
         kSyntheticHidden);
  }
  fill(add("model.norm.weight", {kSyntheticHidden}), kSyntheticHidden);
  return weights;
}

inline void WriteSyntheticCheckpoint(const std::string& dir,
                                     const HostWeights& weights) {
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::string config = R"({
    "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
    "vocab_size": )" + std::to_string(kSyntheticVocab) + R"(,
    "hidden_size": )" + std::to_string(kSyntheticHidden) + R"(,
    "num_hidden_layers": )" + std::to_string(kSyntheticLayers) + R"(,
    "num_attention_heads": )" + std::to_string(kSyntheticHeads) + R"(,
    "num_key_value_heads": )" + std::to_string(kSyntheticKvHeads) + R"(,
    "head_dim": )" + std::to_string(kSyntheticHeadDim) + R"(,
    "intermediate_size": )" + std::to_string(kSyntheticInter) + R"(,
    "max_position_embeddings": 128, "rms_norm_eps": 1e-06,
    "rope_theta": 10000.0, "tie_word_embeddings": true,
    "eos_token_id": 95, "torch_dtype": "bfloat16"
  })";
  { std::ofstream(dir + "/config.json") << config; }

  // Every tensor stored BF16; the loader byte-copies into the model.
  std::string body, entries;
  int64_t offset = 0;
  for (const auto& [name, weight] : weights) {
    std::vector<uint16_t> bits(weight.data.size());
    for (size_t i = 0; i < weight.data.size(); ++i) {
      const uint32_t raw = std::bit_cast<uint32_t>(weight.data[i]);
      bits[i] = static_cast<uint16_t>((raw + 0x7fff + ((raw >> 16) & 1)) >> 16);
    }
    const int64_t bytes = static_cast<int64_t>(bits.size()) * 2;
    if (!entries.empty()) entries += ",";
    entries += "\"" + name + "\": {\"dtype\": \"BF16\", \"shape\": [";
    for (size_t d = 0; d < weight.shape.size(); ++d) {
      entries += (d ? "," : "") + std::to_string(weight.shape[d]);
    }
    entries += "], \"data_offsets\": [" + std::to_string(offset) + ", " +
               std::to_string(offset + bytes) + "]}";
    body.append(reinterpret_cast<const char*>(bits.data()), bits.size() * 2);
    offset += bytes;
  }
  const std::string header = "{" + entries + "}";
  const uint64_t header_size = header.size();
  std::string framed(8, '\0');
  std::memcpy(framed.data(), &header_size, 8);
  framed += header + body;
  std::ofstream(dir + "/model.safetensors", std::ios::binary) << framed;
}

}  // namespace inferx::models

#endif  // INFERX_TESTS_SYNTHETIC_QWEN3_H_

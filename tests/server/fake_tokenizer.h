#ifndef INFERX_TESTS_SERVER_FAKE_TOKENIZER_H_
#define INFERX_TESTS_SERVER_FAKE_TOKENIZER_H_

#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "inferx/tokenizer/tokenizer.h"

namespace inferx::server {

/// \brief Deterministic Tokenizer for unit tests: ids map to fixed pieces;
/// Decode concatenates them. Records chat-template calls and encode
/// options so pool tests can assert on them.
class FakeTokenizer final : public Tokenizer {
 public:
  explicit FakeTokenizer(std::vector<std::string> pieces = DefaultPieces())
      : pieces_(std::move(pieces)) {}

  void SetEos(TokenId id) { eos_ = id; }

  // Observations for assertions.
  struct Observations {
    std::mutex mu;
    std::vector<std::string> templates;   // messages_json per call.
    std::vector<bool> add_special;        // per Encode call.
  };
  Observations& observations() { return observations_; }

  const std::vector<std::string>& AllSpecialTokens() const noexcept override {
    static const std::vector<std::string> kEmpty;
    return kEmpty;
  }
  const std::vector<TokenId>& AllSpecialIds() const noexcept override {
    static const std::vector<TokenId> kEmpty;
    return kEmpty;
  }
  std::optional<TokenId> BosTokenId() const noexcept override {
    return std::nullopt;
  }
  std::optional<TokenId> EosTokenId() const noexcept override { return eos_; }
  std::optional<TokenId> PadTokenId() const noexcept override {
    return std::nullopt;
  }
  std::size_t VocabSize() const noexcept override { return pieces_.size(); }
  std::size_t Size() const noexcept override { return pieces_.size(); }
  TokenId MaxTokenId() const noexcept override {
    return static_cast<TokenId>(pieces_.size() - 1);
  }
  TruncationSide GetTruncationSide() const noexcept override {
    return TruncationSide::kRight;
  }
  std::optional<int64_t> ModelMaxLength() const noexcept override {
    return 8192;
  }
  bool IsSpecialTokenId(int32_t id) const noexcept override {
    return id >= 0 && static_cast<std::size_t>(id) < pieces_.size() &&
           pieces_[static_cast<std::size_t>(id)].empty();
  }
  const std::unordered_map<std::string, TokenId>& GetVocab() const override {
    static const std::unordered_map<std::string, TokenId> kEmpty;
    return kEmpty;
  }
  const std::unordered_map<std::string, TokenId>& GetAddedVocab()
      const override {
    static const std::unordered_map<std::string, TokenId> kEmpty;
    return kEmpty;
  }
  StatusOr<std::vector<TokenId>> Encode(
      std::string_view text, const EncodeOptions& options) const override {
    {
      std::lock_guard<std::mutex> lock(observations_.mu);
      observations_.add_special.push_back(options.add_special_tokens);
    }
    std::vector<TokenId> ids;
    for (const char c : text) {
      ids.push_back(static_cast<TokenId>(static_cast<unsigned char>(c) %
                                         pieces_.size()));
    }
    return ids;
  }
  StatusOr<std::vector<std::vector<TokenId>>> EncodeBatch(
      std::span<const std::string> texts,
      const EncodeOptions& options) const override {
    std::vector<std::vector<TokenId>> batch;
    for (const auto& text : texts) {
      INFERX_ASSIGN_OR_RETURN(auto ids, Encode(text, options));
      batch.push_back(std::move(ids));
    }
    return batch;
  }
  std::string Decode(std::span<const TokenId> ids,
                     bool /*skip_special_tokens*/ = false) const override {
    std::string text;
    for (const TokenId id : ids) {
      if (id >= 0 && static_cast<std::size_t>(id) < pieces_.size()) {
        text += pieces_[static_cast<std::size_t>(id)];
      }
    }
    return text;
  }
  std::vector<std::string> ConvertIdsToTokens(
      std::span<const TokenId> ids, bool) const override {
    std::vector<std::string> tokens;
    for (const TokenId id : ids) {
      tokens.push_back(id >= 0 && static_cast<std::size_t>(id) < pieces_.size()
                           ? pieces_[static_cast<std::size_t>(id)]
                           : "?");
    }
    return tokens;
  }
  StatusOr<std::vector<TokenId>> ConvertTokensToIds(
      std::span<const std::string> /*tokens*/) const override {
    return UnimplementedError("not needed in tests");
  }
  StatusOr<std::string> ConvertTokensToString(
      std::span<const std::string> /*tokens*/) const override {
    return UnimplementedError("not needed in tests");
  }
  StatusOr<std::string> ApplyChatTemplate(
      std::string_view messages_json,
      const ChatTemplateOptions&) const override {
    {
      std::lock_guard<std::mutex> lock(observations_.mu);
      observations_.templates.emplace_back(messages_json);
    }
    return "PROMPT[" + std::string(messages_json) + "]";
  }

  static std::vector<std::string> DefaultPieces() {
    // 256 byte-named pieces: id i decodes to the raw byte i.
    std::vector<std::string> pieces;
    pieces.reserve(256);
    for (int i = 0; i < 256; ++i) {
      pieces.emplace_back(1, static_cast<char>(i));
    }
    return pieces;
  }

 private:
  std::vector<std::string> pieces_;
  std::optional<TokenId> eos_;
  mutable Observations observations_;
};

}  // namespace inferx::server

#endif  // INFERX_TESTS_SERVER_FAKE_TOKENIZER_H_

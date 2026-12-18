#pragma once

#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include "inferx/core/status.h"
#include "inferx/tokenizer/id.h"
#include "inferx/tokenizer/tokenizer.h"

namespace inferx {

/// \brief A text prompt: input data only.
///
/// How the text is encoded (special-token insertion, truncation) is a
/// parameter of the encode call, not part of the prompt.
struct TextPrompt {
  std::string text;
};

/// \brief A pre-tokenized prompt.
///
/// Passes through the encode path unchanged; ids are range-checked
/// against the tokenizer's vocabulary.
struct TokensPrompt {
  std::vector<TokenId> prompt_token_ids;
};

/// \brief Chat messages rendered through the tokenizer's chat template
///        and then encoded.
///
/// The template supplies special tokens, so the rendered text is always
/// encoded with add_special_tokens=false.
struct ChatPrompt {
  std::string messages_json;
  ChatTemplateOptions options{};
};

using Prompt = std::variant<TextPrompt, TokensPrompt, ChatPrompt>;

/// Validate the payload before invoking the tokenizer or submitting generation.
/// TokensPrompt id-range checks need a tokenizer and happen in TokenizerPool.
inline Status ValidatePrompt(const Prompt& prompt) {
  return std::visit(
      [](const auto& p) -> Status {
        using T = std::decay_t<decltype(p)>;

        if constexpr (std::is_same_v<T, TextPrompt>) {
          if (p.text.empty()) {
            return InvalidArgumentError("prompt must not be empty");
          }
        } else if constexpr (std::is_same_v<T, TokensPrompt>) {
          if (p.prompt_token_ids.empty()) {
            return InvalidArgumentError("prompt_token_ids must not be empty");
          }
        } else {
          if (p.messages_json.empty()) {
            return InvalidArgumentError("messages_json must not be empty");
          }

          if (p.options.continue_final_message && p.options.add_generation_prompt) {
            return InvalidArgumentError("cannot continue a message and add a generation prompt");
          }
        }

        return OkStatus();
      },
      prompt);
}

}  // namespace inferx

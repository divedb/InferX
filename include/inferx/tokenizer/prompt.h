#pragma once

#include <string>
#include <variant>

#include "inferx/core/status.h"
#include "inferx/tokenizer/tokenizer.h"

namespace inferx {

struct TextPrompt {
  std::string text;
  EncodeOptions options{};
};

struct ChatPrompt {
  std::string messages_json;
  ChatTemplateOptions options{};
  /// Truncation applies after rendering. The template supplies special tokens.
  EncodeOptions encode_options{.add_special_tokens = false};
};

using Prompt = std::variant<TextPrompt, ChatPrompt>;

/// Validate the payload before invoking the tokenizer or submitting generation.
inline Status ValidatePrompt(const Prompt& prompt) {
  if (const auto* chat = std::get_if<ChatPrompt>(&prompt)) {
    if (chat->messages_json.empty()) {
      return InvalidArgumentError("messages_json must not be empty");
    }
    if (chat->options.continue_final_message && chat->options.add_generation_prompt) {
      return InvalidArgumentError("cannot continue a message and add a generation prompt");
    }
  } else if (std::get<TextPrompt>(prompt).text.empty()) {
    return InvalidArgumentError("prompt must not be empty");
  }
  return OkStatus();
}

}  // namespace inferx

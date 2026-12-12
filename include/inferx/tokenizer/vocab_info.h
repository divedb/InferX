#ifndef INFERX_TOKENIZER_VOCAB_INFO_H_
#define INFERX_TOKENIZER_VOCAB_INFO_H_

#include <cstdint>
#include <optional>

#include "inferx/tokenizer/id.h"

namespace inferx {

struct VocabInfo {
  TokenId max_token_id = 0;
  std::optional<TokenId> eos_token_id;
  std::int64_t model_max_len = 0;
};

}  // namespace inferx

#endif  // INFERX_TOKENIZER_VOCAB_INFO_H_

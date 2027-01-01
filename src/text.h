// text.h: Python's casefold, NFKD and isalnum for prompts.
#pragma once

#include "common.h"

namespace drumform {

using Text = std::vector<uint32_t>;             // code points
Text decode_utf8(const std::string& s);         // bad bytes become U+FFFD
std::string encode_utf8(const uint32_t* c, size_t n);
bool is_alnum(uint32_t c);
Text fold(const Text& s);                       // casefold, NFKD, no combining marks

std::vector<std::string> prompt_tokens(const Text& s); // language.tokens: words and , ; + / & . ! ?
std::string plain(const Text& s);                      // sentence.plain: words joined by spaces

} // namespace drumform

#include "text.h"
#include "tables_generated.h"

#include <iterator>

namespace drumform {

Text decode_utf8(const std::string& s) {
    Text out;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char)s[i++];
        const int more = c < 0x80 ? 0 : c >= 0xC2 && c < 0xE0 ? 1 : c >= 0xE0 && c < 0xF0 ? 2 : c >= 0xF0 && c < 0xF5 ? 3 : -1;
        uint32_t v = more < 0 ? 0xFFFD : more == 0 ? c : c & (0x3F >> more);
        for (int j = 0; j < more; j++) {
            if (i >= s.size() || ((unsigned char)s[i] & 0xC0) != 0x80) { v = 0xFFFD; break; }
            v = v << 6 | ((unsigned char)s[i++] & 0x3F);
        }
        const uint32_t least[4] = { 0, 0x80, 0x800, 0x10000 };
        if (more > 0 && (v < least[more] || v > 0x10FFFF || (v >= 0xD800 && v < 0xE000))) v = 0xFFFD;
        out.push_back(v);
    }
    return out;
}

std::string encode_utf8(const uint32_t* c, size_t n) {
    std::string s;
    for (size_t i = 0; i < n; i++) {
        const uint32_t v = c[i];
        if (v < 0x80) s += (char)v;
        else if (v < 0x800) s += { (char)(0xC0 | v >> 6), (char)(0x80 | (v & 63)) };
        else if (v < 0x10000) s += { (char)(0xE0 | v >> 12), (char)(0x80 | (v >> 6 & 63)), (char)(0x80 | (v & 63)) };
        else s += { (char)(0xF0 | v >> 18), (char)(0x80 | (v >> 12 & 63)), (char)(0x80 | (v >> 6 & 63)), (char)(0x80 | (v & 63)) };
    }
    return s;
}

bool is_alnum(uint32_t c) {
    if (c < 0x80) return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    const auto* end = std::end(tables::alnum_ranges);
    const auto* p = std::upper_bound(std::begin(tables::alnum_ranges), end, c); // starts and ends alternate
    const size_t i = p - std::begin(tables::alnum_ranges);
    return i % 2 == 1 || (i && p[-1] == c);
}

Text fold(const Text& s) {
    Text out;
    for (uint32_t c : s) {
        if (c < 0x80) {
            out.push_back(c >= 'A' && c <= 'Z' ? c + 32 : c);
        } else if (c >= 0xAC00 && c < 0xD7A4) { // Hangul syllables to their letters
            const uint32_t i = c - 0xAC00;
            out.push_back(0x1100 + i / 588);
            out.push_back(0x1161 + i % 588 / 28);
            if (i % 28) out.push_back(0x11A7 + i % 28);
        } else {
            const auto* end = std::end(tables::folds);
            const auto* f = std::lower_bound(std::begin(tables::folds), end, c, [](const tables::Fold& a, uint32_t v) { return a.code < v; });
            if (f != end && f->code == c) out.insert(out.end(), tables::fold_pool + f->at, tables::fold_pool + f->at + f->count);
            else out.push_back(c);
        }
    }
    return out;
}

static bool is_word(uint32_t c) { return c == '_' || is_alnum(c); }
static bool is_space(uint32_t c) { return c == ' ' || (c >= 9 && c <= 13) || (c >= 0x1C && c <= 0x1F) || c == 0x85 || c == 0x1680 || c == 0x2028 || c == 0x2029; }
static bool at(const Text& s, size_t i, const char* t) { // s continues with t at i
    for (; *t; i++, t++) if (i >= s.size() || s[i] != (unsigned char)*t) return false;
    return true;
}
static bool edge(const Text& s, size_t i) { return (i > 0 && is_word(s[i - 1])) != (i < s.size() && is_word(s[i])); }

// Replace every match. match(i) is the end of a match that starts at i, or i for none.
template <class F> static Text replace(const Text& s, const char* with, F match) {
    Text out;
    for (size_t i = 0; i < s.size();) {
        const size_t end = match(i);
        if (end == i) { out.push_back(s[i++]); continue; }
        for (const char* c = with; *c; c++) out.push_back((unsigned char)*c);
        i = end;
    }
    return out;
}

std::vector<std::string> prompt_tokens(const Text& text) {
    Text s = fold(text);
    for (auto& c : s) if (c == 0x2019) c = '\'';
    s = replace(s, "without", [&](size_t i) { // don't want, don't make, don't use
        if (!edge(s, i)) return i;
        size_t j = at(s, i, "don't") ? i + 5 : at(s, i, "dont") ? i + 4 : i;
        const size_t gap = j;
        while (j < s.size() && is_space(s[j])) j++;
        if (j == i || j == gap) return i;
        for (const char* w : { "want", "make", "use" })
            if (at(s, j, w) && edge(s, j + std::char_traits<char>::length(w))) return j + std::char_traits<char>::length(w);
        return i;
    });
    s = replace(s, "", [&](size_t i) { return i > 0 && is_word(s[i - 1]) && at(s, i, "'s") && edge(s, i + 2) ? i + 2 : i; });
    s = replace(s, "slightly", [&](size_t i) { // (a) (little) bit (of) a
        if (!edge(s, i)) return i;
        size_t j = i;
        if (at(s, j, "a ")) j += 2;
        if (at(s, j, "little ")) j += 7;
        if (!at(s, j, "bit ")) return i;
        j += 4;
        if (at(s, j, "of ")) j += 3;
        return at(s, j, "a") && edge(s, j + 1) ? j + 1 : i;
    });
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size(); i++) {
        size_t j = i;
        while (j < s.size() && is_alnum(s[j])) j++;
        if (j == i && s[i] < 0x80 && std::string(",;+/&.!?").find((char)s[i]) != std::string::npos && s[i]) j++;
        if (j > i) out.push_back(encode_utf8(&s[i], j - i)), i = j - 1;
    }
    return out;
}

std::string plain(const Text& text) {
    const Text s = fold(text);
    std::string out;
    for (size_t i = 0; i < s.size(); i++) {
        size_t j = i;
        while (j < s.size() && is_alnum(s[j])) j++;
        if (j == i) continue;
        if (j + 1 < s.size() && s[j] == '\'' && s[j + 1] >= 'a' && s[j + 1] <= 'z')
            for (j++; j < s.size() && s[j] >= 'a' && s[j] <= 'z';) j++;
        out += (out.empty() ? "" : " ") + encode_utf8(&s[i], j - i);
        i = j - 1;
    }
    return out;
}

} // namespace drumform

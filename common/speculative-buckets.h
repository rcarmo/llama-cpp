#pragma once

// Adapted from chonk.cpp (Copyright (c) 2026 V3sr, MIT; see licenses/LICENSE-chonk.cpp).
#include <algorithm>
#include <charconv>
#include <cstddef>
#include <string_view>
#include <vector>

inline std::vector<int> common_speculative_parse_buckets(std::string_view value) {
    constexpr std::string_view delimiters = " ,;\t\r\n";
    std::vector<int> widths;
    for (auto pos = value.find_first_not_of(delimiters); pos != value.npos; pos = value.find_first_not_of(delimiters)) {
        value.remove_prefix(pos);
        const auto part = value.substr(0, value.find_first_of(delimiters));
        int width = 0;
        const auto end = part.data() + part.size();
        const auto result = std::from_chars(part.data(), end, width);
        if (result.ec != std::errc{} || result.ptr != end || width < 1 || width > 1024) {
            return {};
        }
        widths.push_back(width);
        value.remove_prefix(part.size());
    }
    std::sort(widths.begin(), widths.end());
    widths.erase(std::unique(widths.begin(), widths.end()), widths.end());
    return widths;
}

inline size_t common_speculative_bucket_width(size_t limit, const std::vector<int> & widths) {
    const auto it = std::upper_bound(widths.begin(), widths.end(), limit,
            [](size_t n, int width) { return n < static_cast<size_t>(width); });
    return it == widths.begin() ? limit : static_cast<size_t>(*(it - 1));
}

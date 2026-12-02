#pragma once

#include <cstdio>
#include <string>

namespace vs::detail {

/// A number with a fixed number of decimals, for result tables and CSVs.
inline std::string fixed(double v, int precision = 4) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", precision, v);
    return buf;
}

/// A CSV field, quoted (with doubled quotes) when it contains a comma, quote or newline.
inline std::string csv_quote(const std::string& s) {
    if (s.find_first_of(",\"\n") == std::string::npos) return s;
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"') out += '"';
        out += c;
    }
    return out + "\"";
}

}  // namespace vs::detail

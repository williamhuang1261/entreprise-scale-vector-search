#include "vs/params.hpp"

#include <charconv>
#include <stdexcept>

namespace vs {
namespace {

std::string trim(std::string_view s) {
    const auto first = s.find_first_not_of(" \t");
    if (first == std::string_view::npos) return {};
    const auto last = s.find_last_not_of(" \t");
    return std::string(s.substr(first, last - first + 1));
}

std::vector<std::string> split(std::string_view s, char sep) {
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (true) {
        const auto pos = s.find(sep, start);
        parts.push_back(trim(s.substr(start, pos - start)));
        if (pos == std::string_view::npos) break;
        start = pos + 1;
    }
    return parts;
}

std::pair<std::string, std::string> split_key_value(const std::string& item) {
    const auto eq = item.find('=');
    if (eq == std::string::npos || eq == 0) throw std::invalid_argument("expected key=value, got '" + item + "'");
    return {trim(item.substr(0, eq)), trim(item.substr(eq + 1))};
}

}  // namespace

Params Params::parse(std::string_view spec) {
    Params p;
    if (trim(spec).empty()) return p;
    for (const auto& item : split(spec, ',')) {
        if (item.empty()) continue;
        auto [key, value] = split_key_value(item);
        if (p.has(key)) throw std::invalid_argument("duplicate parameter '" + key + "'");
        p.set(key, value);
    }
    return p;
}

std::string Params::get_string(const std::string& key, const std::string& fallback) const {
    used_.insert(key);
    const auto it = values_.find(key);
    return it == values_.end() ? fallback : it->second;
}

long long Params::get_int(const std::string& key, long long fallback) const {
    used_.insert(key);
    const auto it = values_.find(key);
    if (it == values_.end()) return fallback;
    long long value = 0;
    const auto& s = it->second;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), value);
    if (ec != std::errc() || ptr != s.data() + s.size())
        throw std::invalid_argument("parameter '" + key + "' expects an integer, got '" + s + "'");
    return value;
}

std::size_t Params::get_size(const std::string& key, std::size_t fallback) const {
    const long long v = get_int(key, static_cast<long long>(fallback));
    if (v < 0) throw std::invalid_argument("parameter '" + key + "' must be >= 0");
    return static_cast<std::size_t>(v);
}

double Params::get_double(const std::string& key, double fallback) const {
    used_.insert(key);
    const auto it = values_.find(key);
    if (it == values_.end()) return fallback;
    try {
        std::size_t consumed = 0;
        const double v = std::stod(it->second, &consumed);
        if (consumed != it->second.size()) throw std::invalid_argument("trailing characters");
        return v;
    } catch (const std::exception&) {
        throw std::invalid_argument("parameter '" + key + "' expects a number, got '" + it->second + "'");
    }
}

void Params::require_all_used(std::string_view context) const {
    std::string unknown;
    for (const auto& [key, value] : values_) {
        if (!used_.contains(key)) unknown += (unknown.empty() ? "" : ", ") + key;
    }
    if (!unknown.empty())
        throw std::invalid_argument(std::string(context) + ": unknown parameter(s): " + unknown);
}

std::string Params::to_string() const {
    std::string out;
    for (const auto& [key, value] : values_) out += (out.empty() ? "" : ",") + key + "=" + value;
    return out;
}

std::vector<Params> expand_sweep(std::string_view spec) {
    std::vector<Params> result{Params{}};
    if (trim(spec).empty()) return result;
    for (const auto& item : split(spec, ',')) {
        if (item.empty()) continue;
        auto [key, values] = split_key_value(item);
        std::vector<Params> next;
        for (const auto& base : result) {
            if (base.has(key)) throw std::invalid_argument("duplicate parameter '" + key + "'");
            for (const auto& v : split(values, '|')) {
                if (v.empty()) throw std::invalid_argument("empty value for parameter '" + key + "'");
                Params p;
                for (const auto& [k, val] : base.values()) p.set(k, val);
                p.set(key, v);
                next.push_back(std::move(p));
            }
        }
        result = std::move(next);
    }
    return result;
}

}  // namespace vs

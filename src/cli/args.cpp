#include "args.hpp"

#include <cstdlib>
#include <limits>
#include <stdexcept>

#include "vs/io.hpp"

namespace vs::cli {

Args::Args(int argc, char** argv, int first) {
    for (int i = first; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--", 0) == 0 && arg.size() > 2) {
            const auto eq = arg.find('=');
            const auto key = arg.substr(2, eq == std::string::npos ? std::string::npos : eq - 2);
            if (options_.contains(key)) throw std::invalid_argument("option --" + key + " given twice");
            options_[key] = eq == std::string::npos ? "true" : arg.substr(eq + 1);
        } else {
            positional_.push_back(arg);
        }
    }
}

bool Args::has(const std::string& key) const {
    used_.insert(key);
    return options_.contains(key);
}

std::string Args::get(const std::string& key, const std::string& fallback) const {
    used_.insert(key);
    const auto it = options_.find(key);
    return it == options_.end() ? fallback : it->second;
}

std::size_t parse_size(const std::string& value) {
    if (value == "all") return kAllRows;
    std::size_t consumed = 0;
    // Accept 1e6 / 10k / 1M / 2G style shorthands for sizes.
    double v = std::stod(value, &consumed);
    const auto suffix = value.substr(consumed);
    if (suffix == "k" || suffix == "K") v *= 1e3;
    else if (suffix == "m" || suffix == "M") v *= 1e6;
    else if (suffix == "b" || suffix == "B" || suffix == "g" || suffix == "G") v *= 1e9;
    else if (!suffix.empty()) throw std::invalid_argument("suffix");
    if (v < 0) throw std::invalid_argument("negative");
    return static_cast<std::size_t>(v);
}

std::size_t default_max_base() {
    const char* env = std::getenv("VS_MAX_BASE");
    if (env == nullptr || *env == '\0') return kDefaultMaxBase;
    try {
        return parse_size(env);
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string("VS_MAX_BASE expects a size or 'all', got '") + env + "'");
    }
}

std::size_t Args::get_size(const std::string& key, std::size_t fallback) const {
    const auto value = get(key);
    if (value.empty()) return fallback;
    try {
        return parse_size(value);
    } catch (const std::exception&) {
        throw std::invalid_argument("option --" + key + " expects a non-negative size, got '" + value + "'");
    }
}

double Args::get_double(const std::string& key, double fallback) const {
    const auto value = get(key);
    if (value.empty()) return fallback;
    try {
        return std::stod(value);
    } catch (const std::exception&) {
        throw std::invalid_argument("option --" + key + " expects a number, got '" + value + "'");
    }
}

std::vector<std::string> Args::get_list(const std::string& key, const std::string& fallback) const {
    const std::string list = get(key, fallback);
    std::vector<std::string> out;
    for (std::size_t start = 0;;) {
        const auto comma = list.find(',', start);
        out.push_back(list.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
        if (comma == std::string::npos) return out;
        start = comma + 1;
    }
}

std::vector<std::size_t> Args::get_sizes(const std::string& key, const std::string& fallback) const {
    std::vector<std::size_t> out;
    for (const auto& item : get_list(key, fallback)) {
        try {
            out.push_back(parse_size(item));
        } catch (const std::exception&) {
            throw std::invalid_argument("option --" + key + " expects a list of sizes, got '" + item + "'");
        }
    }
    return out;
}

std::vector<double> Args::get_doubles(const std::string& key, const std::string& fallback) const {
    std::vector<double> out;
    for (const auto& item : get_list(key, fallback)) {
        try {
            out.push_back(std::stod(item));
        } catch (const std::exception&) {
            throw std::invalid_argument("option --" + key + " expects a list of numbers, got '" + item + "'");
        }
    }
    return out;
}

bool Args::flag(const std::string& key) const {
    const auto value = get(key, "false");
    if (value == "true" || value == "1" || value == "yes") return true;
    if (value == "false" || value == "0" || value == "no") return false;
    throw std::invalid_argument("option --" + key + " is a flag, got '" + value + "'");
}

void Args::finish() const {
    std::string unknown;
    for (const auto& [key, value] : options_)
        if (!used_.contains(key)) unknown += (unknown.empty() ? "--" : ", --") + key;
    if (!unknown.empty()) throw std::invalid_argument("unknown option(s): " + unknown + " (see `vsearch help`)");
}

}  // namespace vs::cli

#pragma once

#include <cstddef>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace vs::cli {

/// "10000", "10k", "1M", "2G" -> count; "all" -> no limit (SIZE_MAX). Throws on anything else.
std::size_t parse_size(const std::string& value);

/// Default --max-base for every run: $VS_MAX_BASE if set (a size or "all"), else 10,000.
std::size_t default_max_base();
constexpr std::size_t kDefaultMaxBase = 10'000;

/// Minimal option parser. Options are `--key=value` or boolean `--flag`;
/// anything else is positional. Unknown options are reported by finish().
class Args {
public:
    Args(int argc, char** argv, int first);

    bool has(const std::string& key) const;
    std::string get(const std::string& key, const std::string& fallback = "") const;
    std::size_t get_size(const std::string& key, std::size_t fallback) const;
    double get_double(const std::string& key, double fallback) const;
    /// Comma-separated lists, e.g. --shards=1,2,4,8 (sizes accept the same shorthands as get_size).
    std::vector<std::string> get_list(const std::string& key, const std::string& fallback) const;
    std::vector<std::size_t> get_sizes(const std::string& key, const std::string& fallback) const;
    std::vector<double> get_doubles(const std::string& key, const std::string& fallback) const;
    bool flag(const std::string& key) const;
    const std::vector<std::string>& positional() const { return positional_; }

    /// Throw if an option was given that the command never read.
    void finish() const;

private:
    std::map<std::string, std::string> options_;
    std::vector<std::string> positional_;
    mutable std::set<std::string> used_;
};

}  // namespace vs::cli

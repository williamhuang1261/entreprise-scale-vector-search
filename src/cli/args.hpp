#pragma once

#include <cstddef>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace vs::cli {

/// Minimal option parser. Options are `--key=value` or boolean `--flag`;
/// anything else is positional. Unknown options are reported by finish().
class Args {
public:
    Args(int argc, char** argv, int first);

    bool has(const std::string& key) const;
    std::string get(const std::string& key, const std::string& fallback = "") const;
    std::size_t get_size(const std::string& key, std::size_t fallback) const;
    double get_double(const std::string& key, double fallback) const;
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

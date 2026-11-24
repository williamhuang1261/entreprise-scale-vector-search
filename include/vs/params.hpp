#pragma once

#include <cstddef>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace vs {

/// String key/value parameters for an index, parsed from "key=value,key2=value2".
///
/// Every getter records which keys were read, so a typo such as "nprob=8" is
/// reported by require_all_used() instead of silently producing a misleading
/// benchmark.
class Params {
public:
    Params() = default;
    static Params parse(std::string_view spec);

    bool has(const std::string& key) const { return values_.contains(key); }
    void set(const std::string& key, std::string value) { values_[key] = std::move(value); }

    std::string get_string(const std::string& key, const std::string& fallback) const;
    long long get_int(const std::string& key, long long fallback) const;
    std::size_t get_size(const std::string& key, std::size_t fallback) const;
    double get_double(const std::string& key, double fallback) const;

    /// Throws std::invalid_argument listing keys no getter asked for.
    void require_all_used(std::string_view context) const;

    /// Canonical "a=1,b=2" form (keys sorted). Empty string when no parameters.
    std::string to_string() const;
    const std::map<std::string, std::string>& values() const { return values_; }

private:
    std::map<std::string, std::string> values_;
    mutable std::set<std::string> used_;
};

/// Expand a sweep spec into the cartesian product of its values:
/// "nprobe=1|2|4,k=10" -> {nprobe=1,k=10}, {nprobe=2,k=10}, {nprobe=4,k=10}.
/// An empty spec yields a single empty Params.
std::vector<Params> expand_sweep(std::string_view spec);

}  // namespace vs

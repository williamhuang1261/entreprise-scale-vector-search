#include "vs/lsh_index.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>

#include "search_common.hpp"
#include "vs/flat_index.hpp"
#include "vs/parallel.hpp"
#include "vs/topk.hpp"

namespace vs {
namespace {

std::uint64_t mix(std::uint64_t h, std::uint64_t v) {
    // splitmix64-style combine of an integer into a running hash
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    h ^= h >> 31;
    h *= 0xbf58476d1ce4e5b9ull;
    return h ^ (h >> 29);
}

}  // namespace

LshIndex::LshIndex(IndexConfig config) : Index(std::move(config)) {
    const Params& p = config_.params;
    const auto family = p.get_string("family", metric() == Metric::L2 ? "pstable" : "simhash");
    if (family != "simhash" && family != "pstable") throw std::invalid_argument("lsh: family must be simhash or pstable");
    simhash_ = family == "simhash";
    tables_ = p.get_size("tables", 8);
    bits_ = p.get_size("bits", 16);
    w_factor_ = p.get_double("w_factor", 4.0);
    seed_ = static_cast<std::uint64_t>(p.get_int("seed", 42));
    p.require_all_used("lsh build");
    if (tables_ == 0 || bits_ == 0 || bits_ > 64) throw std::invalid_argument("lsh: need tables >= 1 and 1 <= bits <= 64");
}

std::size_t LshIndex::memory_bytes() const {
    std::size_t bytes = data_.bytes() + projections_.bytes() + offsets_.size() * sizeof(float);
    for (const auto& t : index_)
        bytes += t.keys.size() * sizeof(std::uint64_t) + t.offsets.size() * 4 + t.ids.size() * 4;
    return bytes;
}

std::map<std::string, double> LshIndex::stats() const {
    double buckets = 0, largest = 0;
    for (const auto& t : index_) {
        buckets += static_cast<double>(t.keys.size());
        for (std::size_t b = 0; b + 1 < t.offsets.size(); ++b)
            largest = std::max(largest, static_cast<double>(t.offsets[b + 1] - t.offsets[b]));
    }
    const double per_table = index_.empty() ? 0 : buckets / static_cast<double>(index_.size());
    return {{"tables", static_cast<double>(tables_)},
            {"bits", static_cast<double>(bits_)},
            {"w", w_},
            {"buckets_per_table", per_table},
            {"mean_bucket", per_table > 0 ? static_cast<double>(size()) / per_table : 0},
            {"max_bucket", largest}};
}

void LshIndex::make_hashes() {
    std::mt19937_64 rng(seed_);
    std::normal_distribution<float> normal;
    projections_ = Matrix<float>(tables_ * bits_, dim());
    for (std::size_t i = 0; i < projections_.rows() * dim(); ++i) projections_.data()[i] = normal(rng);
    offsets_.assign(tables_ * bits_, 0.0f);
    if (!simhash_) {
        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
        for (auto& b : offsets_) b = uni(rng);  // scaled by w at hashing time
    }
}

/// p-stable width: a projection of x - y is N(0, |x - y|^2), so the bucket width should be
/// a few nearest-neighbor distances. Estimate the median NN distance on a sample.
void LshIndex::estimate_width() {
    if (simhash_) return;
    const std::size_t n = data_.rows();
    const std::size_t sample = std::min<std::size_t>(n, 20000), probes = std::min<std::size_t>(n, 200);
    FlatIndex flat({Metric::L2, dim(), config_.threads, {}});
    flat.build(data_.view().slice(0, sample));
    std::mt19937_64 rng(seed_ + 1);
    std::uniform_int_distribution<std::size_t> pick(0, n - 1);
    Matrix<float> q(probes, dim());
    for (std::size_t i = 0; i < probes; ++i) std::copy_n(data_.row(pick(rng)), dim(), q.row(i));
    const auto r = flat.search(q, 2, {config_.threads, {}});
    std::vector<float> nn;
    for (std::size_t i = 0; i < probes; ++i) {
        // Skip the point itself (distance 0) when it happens to be in the sample.
        const float d0 = r.distances_row(i)[0], d1 = r.distances_row(i)[1];
        nn.push_back(std::sqrt(std::max(0.0f, d0 > 0 ? d0 : d1)));
    }
    std::nth_element(nn.begin(), nn.begin() + static_cast<std::ptrdiff_t>(nn.size() / 2), nn.end());
    w_ = std::max(1e-6f, static_cast<float>(w_factor_) * nn[nn.size() / 2]);
}

std::uint64_t LshIndex::key_of(const float* proj, std::size_t t) const {
    const float* p = proj + t * bits_;
    std::uint64_t key = 0;
    if (simhash_) {
        for (std::size_t j = 0; j < bits_; ++j) key |= static_cast<std::uint64_t>(p[j] > 0) << j;
        return key;
    }
    const float* b = offsets_.data() + t * bits_;
    for (std::size_t j = 0; j < bits_; ++j) {
        const auto h = static_cast<std::int64_t>(std::floor(p[j] / w_ + b[j]));
        key = mix(key, static_cast<std::uint64_t>(h));
    }
    return key;
}

/// Query-directed multi-probe: the buckets whose boundaries the query is closest to.
/// simhash flips the bits with the smallest |projection|; pstable moves one coordinate
/// to the neighboring slot, cheapest (closest boundary) first.
void LshIndex::probe_keys(const float* proj, std::size_t t, std::size_t probes, std::vector<std::uint64_t>& out) const {
    out.clear();
    const std::uint64_t base = key_of(proj, t);
    out.push_back(base);
    if (probes == 0) return;
    const float* p = proj + t * bits_;
    if (simhash_) {
        std::vector<std::pair<float, std::size_t>> margin(bits_);
        for (std::size_t j = 0; j < bits_; ++j) margin[j] = {std::fabs(p[j]), j};
        std::sort(margin.begin(), margin.end());
        for (std::size_t i = 0; i < std::min(probes, bits_); ++i) out.push_back(base ^ (1ull << margin[i].second));
        return;
    }
    const float* b = offsets_.data() + t * bits_;
    std::vector<std::int64_t> h(bits_);
    std::vector<std::tuple<float, std::size_t, int>> moves;  // (cost, coordinate, +-1)
    for (std::size_t j = 0; j < bits_; ++j) {
        const float v = p[j] / w_ + b[j];
        h[j] = static_cast<std::int64_t>(std::floor(v));
        const float f = v - std::floor(v);
        moves.emplace_back(f * f, j, -1);
        moves.emplace_back((1 - f) * (1 - f), j, +1);
    }
    std::sort(moves.begin(), moves.end());
    for (std::size_t i = 0; i < std::min(probes, moves.size()); ++i) {
        const auto [cost, j, delta] = moves[i];
        std::uint64_t key = 0;
        for (std::size_t c = 0; c < bits_; ++c) key = mix(key, static_cast<std::uint64_t>(h[c] + (c == j ? delta : 0)));
        out.push_back(key);
    }
}

void LshIndex::index_all() {
    const std::size_t n = data_.rows(), d = dim(), lk = tables_ * bits_;
    std::vector<std::vector<std::pair<std::uint64_t, std::uint32_t>>> entries(tables_, std::vector<std::pair<std::uint64_t, std::uint32_t>>(n));
    constexpr std::size_t kChunk = 16384;
    // Projections of all vectors are one GEMM per chunk: (rows x d) * (lk x d)^T.
    parallel_chunks(n, config_.threads, kChunk, [&](std::size_t b, std::size_t e) {
        std::vector<float> proj((e - b) * lk);
        detail::gemm_nt(e - b, lk, d, data_.row(b), projections_.data(), proj.data());
        for (std::size_t i = b; i < e; ++i)
            for (std::size_t t = 0; t < tables_; ++t)
                entries[t][i] = {key_of(proj.data() + (i - b) * lk, t), static_cast<std::uint32_t>(i)};
    });
    index_.assign(tables_, {});
    parallel_for(tables_, config_.threads, [&](std::size_t t) {
        auto& e = entries[t];
        std::sort(e.begin(), e.end());
        Table& table = index_[t];
        table.ids.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (i == 0 || e[i].first != e[i - 1].first) {
                table.keys.push_back(e[i].first);
                table.offsets.push_back(static_cast<std::uint32_t>(i));
            }
            table.ids[i] = e[i].second;
        }
        table.offsets.push_back(static_cast<std::uint32_t>(n));
        std::vector<std::pair<std::uint64_t, std::uint32_t>>().swap(e);
    });
}

void LshIndex::build(MatrixView<float> base) {
    build_owned(Matrix<float>(base.rows, base.dim, std::vector<float>(base.data, base.data + base.rows * base.dim)));
}

void LshIndex::build_owned(Matrix<float>&& base) {
    check_dim(base.dim(), "lsh build");
    if (base.rows() >= 0xffffffffu) throw std::invalid_argument("lsh: too many vectors");
    data_ = std::move(base);
    if (metric() == Metric::Cosine) normalize_rows(data_);
    make_hashes();
    estimate_width();
    index_all();
}

void LshIndex::add(MatrixView<float> vectors) {
    if (vectors.rows == 0) return;
    check_dim(vectors.dim, "lsh add");
    const std::size_t first = data_.rows();
    data_.append(vectors);
    if (metric() == Metric::Cosine)
        for (std::size_t i = first; i < data_.rows(); ++i) normalize(data_.row(i), dim());
    if (projections_.empty()) {
        make_hashes();
        estimate_width();
    }
    index_all();  // re-sorts every table; fine for a static benchmark index
}

SearchResult LshIndex::search(MatrixView<float> queries, std::size_t k, const SearchParams& sp) const {
    const std::size_t probes = sp.params.get_size("probes", 0);
    const bool prefetch = sp.params.get_int("prefetch", 1) != 0;
    const auto topk = parse_topk_mode(sp.params.get_string("topk", "buffer"));
    if (topk == TopKMode::Select) throw std::invalid_argument("lsh search: topk must be heap or buffer");
    sp.params.require_all_used("lsh search");
    check_dim(queries.dim, "lsh search");
    SearchResult result(queries.rows, k);
    if (k == 0 || queries.rows == 0 || data_.empty()) return result;

    const std::size_t d = dim(), n = data_.rows(), lk = tables_ * bits_;
    const bool l2 = metric() == Metric::L2;
    std::atomic<std::uint64_t> ndis{0};
    detail::with_topk(topk, [&](auto collector_type) {
        using C = typename decltype(collector_type)::type;
        if constexpr (!std::is_same_v<C, TopKSelect>) {
            // Each chunk allocates an n-sized visited array, so keep chunks large.
            const std::size_t grain = std::max<std::size_t>(8, queries.rows / (resolve_threads(sp.threads) * 4));
            parallel_chunks(queries.rows, sp.threads, grain, [&](std::size_t begin, std::size_t end) {
                C collector(k);
                std::vector<float> qn(d), proj(lk);
                std::vector<std::uint32_t> stamp(n, 0);  // per-thread visited marks
                std::vector<std::uint64_t> keys;
                std::vector<std::uint32_t> candidates;
                std::uint32_t gen = 0;
                std::uint64_t local = 0;
                for (std::size_t q = begin; q < end; ++q) {
                    const float* query = queries.row(q);
                    if (metric() == Metric::Cosine) {
                        std::copy_n(query, d, qn.begin());
                        normalize(qn.data(), d);
                        query = qn.data();
                    }
                    for (std::size_t j = 0; j < lk; ++j) proj[j] = -kernels::distance<kBestKernel, false>(query, projections_.row(j), d);
                    ++gen;
                    for (std::size_t t = 0; t < tables_; ++t) {
                        probe_keys(proj.data(), t, probes, keys);
                        const Table& table = index_[t];
                        for (const std::uint64_t key : keys) {
                            const auto it = std::lower_bound(table.keys.begin(), table.keys.end(), key);
                            if (it == table.keys.end() || *it != key) continue;
                            const auto bucket = static_cast<std::size_t>(it - table.keys.begin());
                            for (std::uint32_t p = table.offsets[bucket]; p < table.offsets[bucket + 1]; ++p) {
                                const std::uint32_t id = table.ids[p];
                                if (stamp[id] == gen) continue;
                                stamp[id] = gen;
                                candidates.push_back(id);
                            }
                        }
                    }
                    // Candidates are scattered rows, so each one is a cache miss. Prefetching a
                    // few rows ahead keeps several misses in flight instead of one at a time.
                    // (Sorting candidates for a forward sweep was measured slower: the sort
                    // costs more than the locality it buys.)
                    constexpr std::size_t kAhead = 16;
                    const std::size_t row_bytes = d * sizeof(float);
                    for (std::size_t c = 0; c < candidates.size(); ++c) {
                        if (prefetch && c + kAhead < candidates.size()) {
                            const char* ahead = reinterpret_cast<const char*>(data_.row(candidates[c + kAhead]));
                            for (std::size_t off = 0; off < row_bytes; off += 128) __builtin_prefetch(ahead + off);
                        }
                        const std::uint32_t id = candidates[c];
                        const float dist = l2 ? kernels::distance<kBestKernel, true>(query, data_.row(id), d)
                                              : kernels::distance<kBestKernel, false>(query, data_.row(id), d);
                        collector.push(dist, id);
                    }
                    local += candidates.size();
                    candidates.clear();
                    collector.write_sorted(result.distances_row(q), result.labels_row(q));
                }
                ndis += local;
            });
        }
    });
    result.distance_computations = ndis.load();
    return result;
}

void LshIndex::save_payload(BinaryWriter& out) const {
    out.pod(static_cast<std::uint64_t>(data_.rows()));
    out.array(data_.data(), data_.rows() * dim());
    out.array(projections_.data(), projections_.rows() * dim());
    out.array(offsets_.data(), offsets_.size());
    out.pod(w_);
}

void LshIndex::load_payload(BinaryReader& in) {
    const auto rows = static_cast<std::size_t>(in.pod<std::uint64_t>());
    data_ = Matrix<float>(rows, dim());
    in.array(data_.data(), rows * dim());
    projections_ = Matrix<float>(tables_ * bits_, dim());
    in.array(projections_.data(), tables_ * bits_ * dim());
    offsets_.resize(tables_ * bits_);
    in.array(offsets_.data(), offsets_.size());
    w_ = in.pod<float>();
    index_all();  // tables are cheap to rebuild from the stored hashes' parameters
}

}  // namespace vs

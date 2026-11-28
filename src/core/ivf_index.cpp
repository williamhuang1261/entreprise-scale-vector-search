#include "vs/ivf_index.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <numeric>
#include <stdexcept>

#include "search_common.hpp"
#include "vs/kmeans.hpp"
#include "vs/parallel.hpp"
#include "vs/system.hpp"
#include "vs/topk.hpp"

namespace vs {
namespace {

using detail::scan_ids;
using detail::with_bool;
using detail::with_kernel;
using detail::with_topk;

struct IvfJob {
    MatrixView<float> queries;
    std::size_t k, d, nprobe, threads, gemm_min;
    const SearchResult* probes;  // nq x nprobe list ids
    const std::size_t* offsets;
    const label_t* ids;
    const float* norms;
    std::size_t nlist;
    SearchResult* out;
    const Filter* filter = nullptr;      // optional attribute filter
    const char* deleted = nullptr;       // tombstones by label, or nullptr when there are none
};

/// Each query scans its own probed lists.
template <Kernel K, bool L2, typename T, typename C>
std::uint64_t ivf_by_query(const T* base, const IvfJob& job) {
    const std::size_t nq = job.queries.rows;
    std::atomic<std::uint64_t> ndis{0};
    const std::size_t grain = std::clamp<std::size_t>(nq / (resolve_threads(job.threads) * 8), 1, 16);
    parallel_chunks(nq, job.threads, grain, [&](std::size_t begin, std::size_t end) {
        C collector(job.k);
        std::uint64_t local = 0;
        for (std::size_t q = begin; q < end; ++q) {
            const label_t* lists = job.probes->labels_row(q);
            for (std::size_t j = 0; j < job.nprobe; ++j) {
                if (lists[j] < 0) continue;
                const auto l = static_cast<std::size_t>(lists[j]);
                if (job.filter == nullptr && job.deleted == nullptr) {
                    scan_ids<K, L2>(job.queries.row(q), base, job.d, job.offsets[l], job.offsets[l + 1], job.ids, collector);
                    local += job.offsets[l + 1] - job.offsets[l];
                    continue;
                }
                const T* x = base + job.offsets[l] * job.d;  // skip deleted and non-matching rows
                for (std::size_t i = job.offsets[l]; i < job.offsets[l + 1]; ++i, x += job.d) {
                    const label_t id = job.ids[i];
                    if (job.deleted && job.deleted[id]) continue;
                    if (job.filter && !job.filter->matches(id, q)) continue;
                    collector.push(kernels::distance<K, L2>(job.queries.row(q), x, job.d), id);
                    ++local;
                }
            }
            collector.write_sorted(job.out->distances_row(q), job.out->labels_row(q));
        }
        ndis += local;
    });
    return ndis.load();
}

/// Queries are grouped by the list they probe; a group of m queries against a list
/// of s vectors is one m x s GEMM, so each list is read from memory once per batch
/// instead of once per query. Per-list results are merged into per-query top-k.
template <Kernel K, bool L2, typename T, typename C>
std::uint64_t ivf_grouped(const T* base, const IvfJob& job) {
    const std::size_t nq = job.queries.rows, k = job.k, d = job.d;

    // CSR of queries per list.
    std::vector<std::size_t> qstart(job.nlist + 1, 0);
    for (std::size_t q = 0; q < nq; ++q)
        for (std::size_t j = 0; j < job.nprobe; ++j)
            if (const label_t l = job.probes->labels_row(q)[j]; l >= 0) ++qstart[static_cast<std::size_t>(l) + 1];
    std::partial_sum(qstart.begin(), qstart.end(), qstart.begin());
    std::vector<std::uint32_t> qlist(qstart.back());
    {
        std::vector<std::size_t> fill(qstart.begin(), qstart.end() - 1);
        for (std::size_t q = 0; q < nq; ++q)
            for (std::size_t j = 0; j < job.nprobe; ++j)
                if (const label_t l = job.probes->labels_row(q)[j]; l >= 0)
                    qlist[fill[static_cast<std::size_t>(l)]++] = static_cast<std::uint32_t>(q);
    }
    // Biggest jobs first for load balance.
    std::vector<std::uint32_t> order;
    for (std::size_t l = 0; l < job.nlist; ++l)
        if (qstart[l + 1] > qstart[l]) order.push_back(static_cast<std::uint32_t>(l));
    auto work = [&](std::size_t l) { return (qstart[l + 1] - qstart[l]) * (job.offsets[l + 1] - job.offsets[l]); };
    std::sort(order.begin(), order.end(), [&](auto a, auto b) { return work(a) > work(b); });

    std::vector<float> qnorms(nq, 0.0f);
    if constexpr (L2)
        for (std::size_t q = 0; q < nq; ++q) qnorms[q] = dot(job.queries.row(q), job.queries.row(q), d);

    std::vector<TopK> merged(nq, TopK(k));
    std::vector<std::mutex> locks(nq);
    std::atomic<std::uint64_t> ndis{0};
    constexpr std::size_t kTileRows = 1024;

    parallel_for(order.size(), job.threads, [&](std::size_t idx) {
        const std::size_t l = order[idx];
        const std::size_t lb = job.offsets[l], le = job.offsets[l + 1];
        const std::uint32_t* qs = qlist.data() + qstart[l];
        const std::size_t m = qstart[l + 1] - qstart[l];
        std::vector<C> collectors(m, C(k));
        if (m >= job.gemm_min && detail::have_gemm()) {
            std::vector<float> qblock(m * d), tile(m * kTileRows), scratch;
            for (std::size_t i = 0; i < m; ++i) std::copy_n(job.queries.row(qs[i]), d, qblock.data() + i * d);
            for (std::size_t x0 = lb; x0 < le; x0 += kTileRows) {
                const std::size_t nb = std::min(le, x0 + kTileRows) - x0;
                const float* block = detail::as_float_rows(base, d, x0, x0 + nb, scratch);
                detail::gemm_nt(m, nb, d, qblock.data(), block, tile.data());
                for (std::size_t i = 0; i < m; ++i) {
                    const float* row = tile.data() + i * nb;
                    C& c = collectors[i];
                    if constexpr (L2) {
                        const float qn = qnorms[qs[i]];
                        for (std::size_t j = 0; j < nb; ++j) c.push(qn + job.norms[x0 + j] - 2.0f * row[j], job.ids[x0 + j]);
                    } else {
                        for (std::size_t j = 0; j < nb; ++j) c.push(-row[j], job.ids[x0 + j]);
                    }
                }
            }
        } else {
            for (std::size_t i = 0; i < m; ++i) scan_ids<K, L2>(job.queries.row(qs[i]), base, d, lb, le, job.ids, collectors[i]);
        }
        std::vector<float> dist(k);
        std::vector<label_t> lab(k);
        for (std::size_t i = 0; i < m; ++i) {
            collectors[i].write_sorted(dist.data(), lab.data());
            std::lock_guard lock(locks[qs[i]]);
            for (std::size_t j = 0; j < k && lab[j] >= 0; ++j) merged[qs[i]].push(dist[j], lab[j]);
        }
        ndis += m * (le - lb);
    });
    parallel_for(nq, job.threads, [&](std::size_t q) { merged[q].write_sorted(job.out->distances_row(q), job.out->labels_row(q)); }, 64);
    return ndis.load();
}

}  // namespace

IvfIndex::IvfIndex(IndexConfig config) : Index(std::move(config)) {
    const Params& p = config_.params;
    nlist_param_ = p.get_size("nlist", 0);
    train_size_ = p.get_size("train_size", 0);
    iterations_ = p.get_size("iterations", 20);
    init_ = p.get_string("init", "random");
    minibatch_ = p.get_int("minibatch", 0) != 0;
    seed_ = static_cast<std::uint64_t>(p.get_int("seed", 1234));
    storage_ = parse_storage(p.get_string("storage", "fp32"));
    p.require_all_used("ivf build");
}

IvfIndex::~IvfIndex() = default;

std::size_t IvfIndex::memory_bytes() const {
    return f32_.bytes() + f16_.size() * sizeof(half_t) + ids_.size() * sizeof(label_t) + norms_.size() * sizeof(float) +
           centroids_.bytes() + offsets_.size() * sizeof(std::size_t);
}

std::map<std::string, double> IvfIndex::stats() const {
    std::map<std::string, double> s;
    s["nlist"] = static_cast<double>(nlist_);
    if (nlist_ == 0) return s;
    double sum = 0, sum_sq = 0;
    std::size_t largest = 0, empty = 0;
    for (std::size_t l = 0; l < nlist_; ++l) {
        const auto len = static_cast<double>(list_size(l));
        sum += len;
        sum_sq += len * len;
        largest = std::max(largest, list_size(l));
        empty += list_size(l) == 0;
    }
    // Imbalance factor (as in FAISS): expected scan cost relative to perfectly equal lists.
    s["imbalance"] = sum > 0 ? sum_sq * static_cast<double>(nlist_) / (sum * sum) : 0;
    s["max_list_ratio"] = sum > 0 ? static_cast<double>(largest) * static_cast<double>(nlist_) / sum : 0;
    s["empty_lists"] = static_cast<double>(empty);
    s["train_s"] = train_seconds_;
    s["train_points"] = static_cast<double>(train_points_);
    s["train_mse"] = train_objective_;
    return s;
}

void IvfIndex::make_quantizer() {
    // Cosine data is normalized and centroids are spherical, so inner product ranks
    // clusters exactly like cosine. L2 data uses L2.
    const Metric qm = metric() == Metric::L2 ? Metric::L2 : Metric::InnerProduct;
    quantizer_ = std::make_unique<FlatIndex>(IndexConfig{qm, dim(), config_.threads, {}});
    quantizer_->build(centroids_);
}

void IvfIndex::train_clusters(MatrixView<float> base) {
    nlist_ = nlist_param_ != 0 ? nlist_param_
                               : std::max<std::size_t>(1, static_cast<std::size_t>(std::lround(std::sqrt(static_cast<double>(base.rows)))));
    if (base.rows < nlist_)
        throw std::invalid_argument("ivf: " + std::to_string(base.rows) + " vectors cannot fill nlist=" + std::to_string(nlist_));
    KMeansOptions o;
    o.k = nlist_;
    o.iterations = iterations_;
    o.max_points = train_size_ != 0 ? train_size_ : 64 * nlist_;
    o.init = init_;
    o.minibatch = minibatch_;
    o.spherical = metric() == Metric::Cosine;
    o.seed = seed_;
    o.threads = config_.threads;
    auto r = kmeans(base, o);
    centroids_ = std::move(r.centroids);
    train_seconds_ = r.seconds;
    train_points_ = r.training_points;
    train_objective_ = r.objective.empty() ? 0 : r.objective.back();
    make_quantizer();
    offsets_.assign(nlist_ + 1, 0);
}

void IvfIndex::build(MatrixView<float> base) {
    Matrix<float> copy(base.rows, base.dim, std::vector<float>(base.data, base.data + base.rows * base.dim));
    build_owned(std::move(copy));
}

void IvfIndex::build_owned(Matrix<float>&& base_in) {
    Matrix<float> base = std::move(base_in);  // released when the build finishes
    check_dim(base.dim(), "ivf build");
    if (metric() == Metric::Cosine) normalize_rows(base);
    rows_ = 0;
    f32_ = Matrix<float>();
    f16_.clear();
    ids_.clear();
    norms_.clear();
    deleted_.clear();
    deleted_count_ = 0;
    train_clusters(base);
    insert(base);
}

void IvfIndex::add(MatrixView<float> vectors) {
    if (vectors.rows == 0) return;
    if (nlist_ == 0) return build(vectors);
    check_dim(vectors.dim, "ivf add");
    if (metric() == Metric::Cosine) {
        Matrix<float> copy(vectors.rows, vectors.dim, std::vector<float>(vectors.data, vectors.data + vectors.rows * vectors.dim));
        normalize_rows(copy);
        insert(copy);
    } else {
        insert(vectors);
    }
}

void IvfIndex::insert(MatrixView<float> vectors) {
    const std::size_t d = dim(), added = vectors.rows, old_rows = rows_;
    const auto assign = quantizer_->search(vectors, 1, {config_.threads, Params::parse(
        vectors.rows >= 16 && detail::have_gemm() ? "strategy=gemm,topk=buffer" : "strategy=query")});

    // New layout: each list keeps its old rows, followed by its new ones.
    std::vector<std::size_t> add_count(nlist_, 0);
    for (std::size_t i = 0; i < added; ++i) ++add_count[static_cast<std::size_t>(assign.labels[i])];
    std::vector<std::size_t> offsets(nlist_ + 1, 0);
    for (std::size_t l = 0; l < nlist_; ++l) offsets[l + 1] = offsets[l] + list_size(l) + add_count[l];
    const std::size_t total = offsets[nlist_];

    std::vector<label_t> ids(total);
    std::vector<float> norms(total);
    Matrix<float> f32(storage_ == Storage::F32 ? total : 0, d);
    std::vector<half_t> f16(storage_ == Storage::F16 ? total * d : 0);

    auto put = [&](std::size_t dst, const float* src, label_t id) {
        ids[dst] = id;
        if (storage_ == Storage::F32) {
            std::copy_n(src, d, f32.row(dst));
            norms[dst] = kernels::dot_scalar(src, src, d);
        } else {
            half_t* out = f16.data() + dst * d;
            float n2 = 0;
            for (std::size_t j = 0; j < d; ++j) {
                out[j] = float_to_half(src[j]);
                const float v = load_float(out[j]);
                n2 += v * v;
            }
            norms[dst] = n2;
        }
    };
    std::vector<float> row(d);
    std::vector<std::size_t> fill(nlist_);
    for (std::size_t l = 0; l < nlist_; ++l) {
        fill[l] = offsets[l];
        for (std::size_t r = offsets_[l]; r < offsets_[l + 1]; ++r) {
            const float* src = row.data();
            if (storage_ == Storage::F32) src = f32_.row(r);
            else
                for (std::size_t j = 0; j < d; ++j) row[j] = load_float(f16_[r * d + j]);
            put(fill[l]++, src, ids_[r]);
        }
    }
    for (std::size_t i = 0; i < added; ++i) {
        const auto l = static_cast<std::size_t>(assign.labels[i]);
        put(fill[l]++, vectors.row(i), static_cast<label_t>(old_rows + i));
    }
    offsets_ = std::move(offsets);
    ids_ = std::move(ids);
    deleted_.resize(total, 0);
    norms_ = std::move(norms);
    f32_ = std::move(f32);
    f16_ = std::move(f16);
    rows_ = total;
}

void IvfIndex::remove(const std::vector<label_t>& labels) {
    for (const label_t l : labels) {
        if (l < 0 || static_cast<std::size_t>(l) >= deleted_.size()) throw std::out_of_range("ivf remove: unknown label");
        if (!deleted_[static_cast<std::size_t>(l)]) {
            deleted_[static_cast<std::size_t>(l)] = 1;
            ++deleted_count_;
        }
    }
}

SearchResult IvfIndex::search(MatrixView<float> queries, std::size_t k, const SearchParams& sp) const {
    const Params& p = sp.params;
    const std::size_t nprobe = std::min(p.get_size("nprobe", 8), std::max<std::size_t>(nlist_, 1));
    const auto strategy = p.get_string("strategy", "query");
    if (strategy != "query" && strategy != "grouped")
        throw std::invalid_argument("ivf search: strategy must be query or grouped");
    const auto topk = parse_topk_mode(p.get_string("topk", "buffer"));
    if (topk == TopKMode::Select) throw std::invalid_argument("ivf search: topk must be heap or buffer");
    const Kernel kernel = parse_kernel(p.get_string("kernel", std::string(to_string(best_kernel()))));
    const std::size_t gemm_min = strategy == "grouped" ? std::max<std::size_t>(1, p.get_size("gemm_min", 8)) : 0;
    p.require_all_used("ivf search");
    check_dim(queries.dim, "ivf search");
    if (nprobe == 0) throw std::invalid_argument("ivf search: nprobe must be > 0");

    SearchResult result(queries.rows, k);
    if (k == 0 || queries.rows == 0 || rows_ == 0) return result;

    Matrix<float> normalized;
    if (metric() == Metric::Cosine) {
        normalized = Matrix<float>(queries.rows, queries.dim,
                                   std::vector<float>(queries.data, queries.data + queries.rows * queries.dim));
        normalize_rows(normalized);
        queries = normalized.view();
    }

    // Coarse step: nearest centroids, itself an exact flat search (GEMM for batches).
    const auto probes = quantizer_->search(queries, nprobe, {sp.threads, Params::parse(
        queries.rows >= 16 && detail::have_gemm() ? "strategy=gemm,topk=buffer" : "strategy=query")});

    const IvfJob job{queries, k, dim(), nprobe, sp.threads, gemm_min, &probes, offsets_.data(), ids_.data(),
                     norms_.data(), nlist_, &result, sp.filter, deleted_count_ > 0 ? deleted_.data() : nullptr};
    const bool grouped = strategy == "grouped" && sp.filter == nullptr && deleted_count_ == 0;
    std::uint64_t ndis = 0;
    auto run = [&](const auto* base) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(base)>>;
        with_bool(metric() == Metric::L2, [&](auto l2) {
            constexpr bool L2 = decltype(l2)::value;
            with_topk(topk, [&](auto collector_type) {
                using C = typename decltype(collector_type)::type;
                if constexpr (!std::is_same_v<C, TopKSelect>) {
                    with_kernel(kernel, [&](auto kern) {
                        constexpr Kernel K = decltype(kern)::value;
                        ndis = grouped ? ivf_grouped<K, L2, T, C>(base, job) : ivf_by_query<K, L2, T, C>(base, job);
                    });
                }
            });
        });
    };
    if (storage_ == Storage::F32) run(f32_.data());
    else run(f16_.data());
    result.distance_computations = ndis + static_cast<std::uint64_t>(queries.rows) * nlist_;
    return result;
}

void IvfIndex::save_payload(BinaryWriter& out) const {
    const std::size_t d = dim();
    out.pod(static_cast<std::uint64_t>(nlist_));
    out.pod(static_cast<std::uint64_t>(rows_));
    out.array(centroids_.data(), nlist_ * d);
    for (auto o : offsets_) out.pod(static_cast<std::uint64_t>(o));
    out.array(ids_.data(), rows_);
    if (storage_ == Storage::F32) out.array(f32_.data(), rows_ * d);
    else out.array(f16_.data(), rows_ * d);
    out.pod(train_seconds_);
    out.pod(train_objective_);
    out.pod(static_cast<std::uint64_t>(train_points_));
}

void IvfIndex::load_payload(BinaryReader& in) {
    const std::size_t d = dim();
    nlist_ = static_cast<std::size_t>(in.pod<std::uint64_t>());
    rows_ = static_cast<std::size_t>(in.pod<std::uint64_t>());
    centroids_ = Matrix<float>(nlist_, d);
    in.array(centroids_.data(), nlist_ * d);
    offsets_.resize(nlist_ + 1);
    for (auto& o : offsets_) o = static_cast<std::size_t>(in.pod<std::uint64_t>());
    if (offsets_.back() != rows_) throw std::runtime_error("ivf: corrupt list offsets");
    ids_.resize(rows_);
    in.array(ids_.data(), rows_);
    norms_.resize(rows_);
    if (storage_ == Storage::F32) {
        f32_ = Matrix<float>(rows_, d);
        in.array(f32_.data(), rows_ * d);
        for (std::size_t i = 0; i < rows_; ++i) norms_[i] = kernels::dot_scalar(f32_.row(i), f32_.row(i), d);
    } else {
        f16_.resize(rows_ * d);
        in.array(f16_.data(), rows_ * d);
        for (std::size_t i = 0; i < rows_; ++i) {
            float n2 = 0;
            for (std::size_t j = 0; j < d; ++j) n2 += load_float(f16_[i * d + j]) * load_float(f16_[i * d + j]);
            norms_[i] = n2;
        }
    }
    train_seconds_ = in.pod<double>();
    train_objective_ = in.pod<double>();
    train_points_ = static_cast<std::size_t>(in.pod<std::uint64_t>());
    deleted_.assign(rows_, 0);
    deleted_count_ = 0;
    make_quantizer();
}

}  // namespace vs

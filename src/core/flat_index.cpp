#include "vs/flat_index.hpp"

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <type_traits>

#include "search_common.hpp"
#include "vs/parallel.hpp"
#include "vs/topk.hpp"


namespace vs {
namespace {

enum class Strategy { Query, Database, Blocked, Gemm };

Strategy parse_strategy(const std::string& name) {
    if (name == "query") return Strategy::Query;
    if (name == "database") return Strategy::Database;
    if (name == "blocked") return Strategy::Blocked;
    if (name == "gemm") return Strategy::Gemm;
    throw std::invalid_argument("unknown strategy '" + name + "' (expected query, database, blocked or gemm)");
}

/// Everything a search strategy needs, independent of element type.
struct Job {
    MatrixView<float> queries;
    std::size_t k;
    std::size_t n;
    std::size_t d;
    std::size_t threads;
    std::size_t qblock;
    std::size_t dblock;
    bool blas_multi;
    const float* norms;
    SearchResult* out;
};

using detail::scan;
using detail::with_bool;
using detail::with_kernel;
using detail::with_topk;

// ---- strategies ---------------------------------------------------------------------

/// Threads take queries; each query streams the whole base set.
template <Kernel K, bool L2, typename T, typename C>
void search_by_query(const T* base, const Job& job) {
    const std::size_t nq = job.queries.rows;
    const std::size_t grain = std::clamp<std::size_t>(nq / (resolve_threads(job.threads) * 8), 1, 16);
    parallel_chunks(nq, job.threads, grain, [&](std::size_t begin, std::size_t end) {
        C collector(job.k);
        for (std::size_t q = begin; q < end; ++q) {
            scan<K, L2>(job.queries.row(q), base, job.d, 0, job.n, collector);
            collector.write_sorted(job.out->distances_row(q), job.out->labels_row(q));
        }
    });
}

/// Threads take slices of the base set (for all queries), then results are merged.
template <Kernel K, bool L2, typename T, typename C>
void search_by_database(const T* base, const Job& job) {
    const std::size_t nq = job.queries.rows, k = job.k;
    const std::size_t threads = resolve_threads(job.threads);
    const std::size_t chunks = std::min(job.n, threads == 1 ? std::size_t{1} : threads * 4);
    const std::size_t chunk_rows = (job.n + chunks - 1) / chunks;
    std::vector<float> part_dist(chunks * nq * k);
    std::vector<label_t> part_label(chunks * nq * k);

    parallel_for(chunks, threads, [&](std::size_t c) {
        const std::size_t begin = c * chunk_rows, end = std::min(job.n, begin + chunk_rows);
        C collector(k);
        for (std::size_t q = 0; q < nq; ++q) {
            if (begin < end) scan<K, L2>(job.queries.row(q), base, job.d, begin, end, collector);
            const std::size_t at = (c * nq + q) * k;
            collector.write_sorted(part_dist.data() + at, part_label.data() + at);
        }
    });
    parallel_for(nq, threads, [&](std::size_t q) {
        TopK top(k);
        for (std::size_t c = 0; c < chunks; ++c) {
            const std::size_t at = (c * nq + q) * k;
            for (std::size_t j = 0; j < k && part_label[at + j] >= 0; ++j) top.push(part_dist[at + j], part_label[at + j]);
        }
        top.write_sorted(job.out->distances_row(q), job.out->labels_row(q));
    });
}

/// Query blocks that fit the thread count; each block keeps one collector per query.
template <typename F>
void for_query_blocks(const Job& job, F&& f) {
    const std::size_t nq = job.queries.rows;
    const std::size_t threads = resolve_threads(job.threads);
    const std::size_t qb = std::max<std::size_t>(1, std::min(job.qblock, (nq + threads - 1) / threads));
    const std::size_t blocks = (nq + qb - 1) / qb;
    parallel_for(blocks, threads, [&](std::size_t b) { f(b * qb, std::min(nq, (b + 1) * qb)); });
}

/// Cache blocking: a block of base vectors is scanned by every query of a query block
/// while it is hot in cache, so memory traffic drops by roughly the query block size.
template <Kernel K, bool L2, typename T, typename C>
void search_blocked(const T* base, const Job& job) {
    for_query_blocks(job, [&](std::size_t q0, std::size_t q1) {
        std::vector<C> collectors(q1 - q0, C(job.k));
        for (std::size_t x0 = 0; x0 < job.n; x0 += job.dblock) {
            const std::size_t x1 = std::min(job.n, x0 + job.dblock);
            for (std::size_t q = q0; q < q1; ++q) scan<K, L2>(job.queries.row(q), base, job.d, x0, x1, collectors[q - q0]);
        }
        for (std::size_t q = q0; q < q1; ++q)
            collectors[q - q0].write_sorted(job.out->distances_row(q), job.out->labels_row(q));
    });
}

/// Blocked search where a block of dot products is one matrix multiply:
/// tile = Q_block * X_block^T, then L2 = |q|^2 + |x|^2 - 2 q.x.
template <bool L2, typename T, typename C>
void search_gemm(const T* base, const Job& job) {
#if VS_HAVE_ACCELERATE
    detail::set_blas_threading(job.blas_multi);
    const std::size_t d = job.d;
    std::vector<float> qnorms(job.queries.rows, 0.0f);
    if constexpr (L2) {
        for (std::size_t q = 0; q < job.queries.rows; ++q) qnorms[q] = dot(job.queries.row(q), job.queries.row(q), d);
    }
    for_query_blocks(job, [&](std::size_t q0, std::size_t q1) {
        const std::size_t m = q1 - q0;
        std::vector<C> collectors(m, C(job.k));
        std::vector<float> tile(m * job.dblock);
        std::vector<float> converted(std::is_same_v<T, float> ? 0 : job.dblock * d);
        for (std::size_t x0 = 0; x0 < job.n; x0 += job.dblock) {
            const std::size_t nb = std::min(job.n, x0 + job.dblock) - x0;
            const float* block = detail::as_float_rows(base, d, x0, x0 + nb, converted);
            detail::gemm_nt(m, nb, d, job.queries.row(q0), block, tile.data());
            for (std::size_t i = 0; i < m; ++i) {
                const float* row = tile.data() + i * nb;
                C& collector = collectors[i];
                if constexpr (L2) {
                    const float qn = qnorms[q0 + i];
                    const float* xn = job.norms + x0;
                    for (std::size_t j = 0; j < nb; ++j)
                        collector.push(qn + xn[j] - 2.0f * row[j], static_cast<label_t>(x0 + j));
                } else {
                    for (std::size_t j = 0; j < nb; ++j) collector.push(-row[j], static_cast<label_t>(x0 + j));
                }
            }
        }
        for (std::size_t q = q0; q < q1; ++q)
            collectors[q - q0].write_sorted(job.out->distances_row(q), job.out->labels_row(q));
    });
#else
    (void)base;
    (void)job;
    throw std::invalid_argument("strategy=gemm needs Apple Accelerate (macOS only)");
#endif
}

}  // namespace

FlatIndex::FlatIndex(IndexConfig config) : Index(std::move(config)) {
    storage_ = parse_storage(config_.params.get_string("storage", "fp32"));
    config_.params.require_all_used("flat build");
}

std::size_t FlatIndex::memory_bytes() const {
    return f32_.bytes() + f16_.size() * sizeof(half_t) + norms_.size() * sizeof(float);
}

void FlatIndex::clear() {
    rows_ = 0;
    deleted_.clear();
    deleted_count_ = 0;
    f32_ = Matrix<float>();
    f16_.clear();
    f16_.shrink_to_fit();
    norms_.clear();
    norms_.shrink_to_fit();
}

void FlatIndex::build(MatrixView<float> base) {
    clear();
    add(base);
}

void FlatIndex::build_owned(Matrix<float>&& base) {
    if (storage_ != Storage::F32) {
        // Take ownership so the float32 copy is released as soon as it is converted.
        const Matrix<float> owned = std::move(base);
        return build(owned.view());
    }
    check_dim(base.dim(), "flat build");
    clear();
    f32_ = std::move(base);
    rows_ = f32_.rows();
    if (metric() == Metric::Cosine) normalize_rows(f32_);
    deleted_.assign(rows_, 0);
    deleted_count_ = 0;
    compute_norms(0);
}

void FlatIndex::add(MatrixView<float> vectors) {
    if (vectors.rows == 0) return;
    check_dim(vectors.dim, "flat add");
    const std::size_t first = rows_, d = dim();
    if (storage_ == Storage::F32) {
        f32_.append(vectors);
        if (metric() == Metric::Cosine)
            for (std::size_t i = first; i < f32_.rows(); ++i) normalize(f32_.row(i), d);
    } else {
        f16_.resize((first + vectors.rows) * d);
        std::vector<float> tmp(d);
        for (std::size_t r = 0; r < vectors.rows; ++r) {
            std::copy_n(vectors.row(r), d, tmp.begin());
            if (metric() == Metric::Cosine) normalize(tmp.data(), d);
            half_t* out = f16_.data() + (first + r) * d;
            for (std::size_t j = 0; j < d; ++j) out[j] = float_to_half(tmp[j]);
        }
    }
    rows_ = first + vectors.rows;
    deleted_.resize(rows_, 0);
    compute_norms(first);
}

void FlatIndex::compute_norms(std::size_t first) {
    const std::size_t d = dim();
    norms_.resize(rows_);
    for (std::size_t i = first; i < rows_; ++i) {
        norms_[i] = storage_ == Storage::F32 ? kernels::dot_scalar(f32_.row(i), f32_.row(i), d) : [&] {
            float s = 0;
            const half_t* x = f16_.data() + i * d;
            for (std::size_t j = 0; j < d; ++j) s += load_float(x[j]) * load_float(x[j]);
            return s;
        }();
    }
}

void FlatIndex::remove(const std::vector<label_t>& labels) {
    for (const label_t l : labels) {
        if (l < 0 || static_cast<std::size_t>(l) >= rows_) throw std::out_of_range("flat remove: unknown label");
        if (!deleted_[static_cast<std::size_t>(l)]) {
            deleted_[static_cast<std::size_t>(l)] = 1;
            ++deleted_count_;
        }
    }
}

SearchResult FlatIndex::search(MatrixView<float> queries, std::size_t k, const SearchParams& sp) const {
    const Params& p = sp.params;
    const auto strategy = parse_strategy(p.get_string("strategy", "query"));
    const auto topk = parse_topk_mode(p.get_string("topk", "heap"));
    Kernel kernel = best_kernel();
    if (strategy != Strategy::Gemm) kernel = parse_kernel(p.get_string("kernel", std::string(to_string(best_kernel()))));
    const std::size_t elem = storage_ == Storage::F32 ? sizeof(float) : sizeof(half_t);
    std::size_t qblock = 0, dblock = 0;
    bool blas_multi = false;
    if (strategy == Strategy::Blocked || strategy == Strategy::Gemm) {
        qblock = p.get_size("qblock", 64);
        // Default base block: 256 KiB, small enough to stay in the core's L2 slice.
        dblock = p.get_size("dblock", std::max<std::size_t>(64, (256 * 1024) / (dim() * elem)));
        if (qblock == 0 || dblock == 0) throw std::invalid_argument("flat search: qblock and dblock must be > 0");
        if (topk == TopKMode::Select)
            throw std::invalid_argument("flat search: topk=select keeps every candidate, use it with query or database");
    }
    if (strategy == Strategy::Gemm) {
        const auto blas = p.get_string("blas", "single");
        if (blas != "single" && blas != "multi") throw std::invalid_argument("flat search: blas must be single or multi");
        blas_multi = blas == "multi";
    }
    p.require_all_used("flat search");
    check_dim(queries.dim, "flat search");

    SearchResult result(queries.rows, k);
    if (k == 0 || queries.rows == 0 || rows_ == 0) return result;

    Matrix<float> normalized;
    if (metric() == Metric::Cosine) {
        normalized = Matrix<float>(queries.rows, queries.dim,
                                   std::vector<float>(queries.data, queries.data + queries.rows * queries.dim));
        normalize_rows(normalized);
        queries = normalized.view();
    }

    if (sp.filter != nullptr || deleted_count_ > 0) {
        // Exact search over live, matching rows only (the "pre-filter" baseline): the attribute is
        // checked for every row, the distance only computed for rows that pass.
        std::atomic<std::uint64_t> ndis{0};
        const std::size_t d = dim();
        parallel_chunks(queries.rows, sp.threads, 4, [&](std::size_t begin, std::size_t end) {
            TopK top(k);
            std::uint64_t local = 0;
            for (std::size_t q = begin; q < end; ++q) {
                const float* query = queries.row(q);
                for (std::size_t i = 0; i < rows_; ++i) {
                    if (deleted_count_ > 0 && deleted_[i]) continue;
                    if (sp.filter && !sp.filter->matches(static_cast<label_t>(i), q)) continue;
                    // L2 for l2 and for cosine (unit vectors: same order); negated dot product for ip.
                    const bool l2 = metric() != Metric::InnerProduct;
                    float dist;
                    if (storage_ == Storage::F32)
                        dist = l2 ? kernels::distance<kBestKernel, true>(query, f32_.row(i), d)
                                  : kernels::distance<kBestKernel, false>(query, f32_.row(i), d);
                    else
                        dist = l2 ? kernels::distance<kBestKernel, true>(query, f16_.data() + i * d, d)
                                  : kernels::distance<kBestKernel, false>(query, f16_.data() + i * d, d);
                    top.push(dist, static_cast<label_t>(i));
                    ++local;
                }
                top.write_sorted(result.distances_row(q), result.labels_row(q));
            }
            ndis += local;
        });
        if (metric() == Metric::Cosine) {  // ranked by L2 on unit vectors above; report -cos like the other paths
            for (std::size_t i = 0; i < result.distances.size(); ++i)
                if (result.labels[i] >= 0) result.distances[i] = result.distances[i] / 2 - 1;
        }
        result.distance_computations = ndis.load();
        return result;
    }

    const Job job{queries, k, rows_, dim(), sp.threads, qblock, dblock, blas_multi, norms_.data(), &result};
    auto run = [&](const auto* base) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(base)>>;
        with_bool(metric() == Metric::L2, [&](auto l2) {
            constexpr bool L2 = decltype(l2)::value;
            with_topk(topk, [&](auto collector_type) {
                using C = typename decltype(collector_type)::type;
                constexpr bool select = std::is_same_v<C, TopKSelect>;  // rejected above for blocked/gemm
                if (strategy == Strategy::Gemm) {
                    if constexpr (!select) search_gemm<L2, T, C>(base, job);
                    return;
                }
                with_kernel(kernel, [&](auto kern) {
                    constexpr Kernel K = decltype(kern)::value;
                    if (strategy == Strategy::Query) search_by_query<K, L2, T, C>(base, job);
                    else if (strategy == Strategy::Database) search_by_database<K, L2, T, C>(base, job);
                    else if constexpr (!select) search_blocked<K, L2, T, C>(base, job);
                });
            });
        });
    };
    if (storage_ == Storage::F32) run(f32_.data());
    else run(f16_.data());
    result.distance_computations = static_cast<std::uint64_t>(queries.rows) * rows_;
    return result;
}

void FlatIndex::save_payload(BinaryWriter& out) const {
    out.pod(static_cast<std::uint64_t>(rows_));
    if (storage_ == Storage::F32) out.array(f32_.data(), rows_ * dim());
    else out.array(f16_.data(), rows_ * dim());
}

void FlatIndex::load_payload(BinaryReader& in) {
    clear();
    const auto rows = static_cast<std::size_t>(in.pod<std::uint64_t>());
    if (storage_ == Storage::F32) {
        Matrix<float> data(rows, dim());
        in.array(data.data(), rows * dim());
        f32_ = std::move(data);
    } else {
        f16_.resize(rows * dim());
        in.array(f16_.data(), rows * dim());
    }
    rows_ = rows;
    deleted_.assign(rows_, 0);
    deleted_count_ = 0;
    compute_norms(0);
}

}  // namespace vs

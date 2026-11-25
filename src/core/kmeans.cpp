#include "vs/kmeans.hpp"

#include <algorithm>
#include <numeric>
#include <random>
#include <limits>
#include <stdexcept>

#include "search_common.hpp"
#include "vs/distance.hpp"
#include "vs/flat_index.hpp"
#include "vs/parallel.hpp"
#include "vs/system.hpp"

namespace vs {
namespace {

Matrix<float> sample_rows(MatrixView<float> data, std::size_t count, std::mt19937_64& rng) {
    if (count >= data.rows) return Matrix<float>(data.rows, data.dim, std::vector<float>(data.data, data.data + data.rows * data.dim));
    // Partial Fisher-Yates over row indices, then copy rows in sorted order (sequential reads).
    std::vector<std::uint32_t> idx(data.rows);
    std::iota(idx.begin(), idx.end(), 0u);
    for (std::size_t i = 0; i < count; ++i) {
        std::uniform_int_distribution<std::size_t> pick(i, data.rows - 1);
        std::swap(idx[i], idx[pick(rng)]);
    }
    idx.resize(count);
    std::sort(idx.begin(), idx.end());
    Matrix<float> out(count, data.dim);
    for (std::size_t i = 0; i < count; ++i) std::copy_n(data.row(idx[i]), data.dim, out.row(i));
    return out;
}

Matrix<float> init_random(const Matrix<float>& train, std::size_t k, std::mt19937_64& rng) {
    std::vector<std::uint32_t> idx(train.rows());
    std::iota(idx.begin(), idx.end(), 0u);
    std::shuffle(idx.begin(), idx.end(), rng);
    Matrix<float> c(k, train.dim());
    for (std::size_t i = 0; i < k; ++i) std::copy_n(train.row(idx[i]), train.dim(), c.row(i));
    return c;
}

/// k-means++: each new centroid is drawn with probability proportional to the squared
/// distance to the nearest centroid chosen so far. O(n * k * d).
Matrix<float> init_kmeanspp(const Matrix<float>& train, std::size_t k, std::size_t threads, std::mt19937_64& rng) {
    const std::size_t n = train.rows(), d = train.dim();
    Matrix<float> c(k, d);
    std::vector<float> nearest(n, std::numeric_limits<float>::infinity());
    std::uniform_int_distribution<std::size_t> first(0, n - 1);
    std::copy_n(train.row(first(rng)), d, c.row(0));
    for (std::size_t j = 1; j <= k; ++j) {
        const float* latest = c.row(j - 1);
        parallel_chunks(n, threads, 4096, [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i)
                nearest[i] = std::min(nearest[i], kernels::distance<kBestKernel, true>(latest, train.row(i), d));
        });
        if (j == k) break;
        const double total = std::accumulate(nearest.begin(), nearest.end(), 0.0);
        std::size_t chosen = first(rng);
        if (total > 0) {
            double r = std::uniform_real_distribution<double>(0, total)(rng);
            for (std::size_t i = 0; i < n; ++i) {
                r -= nearest[i];
                if (r <= 0) {
                    chosen = i;
                    break;
                }
            }
        }
        std::copy_n(train.row(chosen), d, c.row(j));
    }
    return c;
}

void normalize_centroids(Matrix<float>& c) {
    for (std::size_t i = 0; i < c.rows(); ++i) normalize(c.row(i), c.dim());
}

/// Give each empty cluster half of the largest cluster: copy its centroid and nudge
/// the two copies apart (the strategy FAISS uses).
std::size_t split_empty(Matrix<float>& c, std::vector<std::size_t>& counts, std::mt19937_64& rng) {
    std::size_t splits = 0;
    const std::size_t d = c.dim();
    for (std::size_t j = 0; j < counts.size(); ++j) {
        if (counts[j] > 0) continue;
        const std::size_t big = static_cast<std::size_t>(std::max_element(counts.begin(), counts.end()) - counts.begin());
        if (counts[big] < 2) break;
        std::copy_n(c.row(big), d, c.row(j));
        std::uniform_int_distribution<int> coin(0, 1);
        constexpr float eps = 1.0f / 1024;
        for (std::size_t t = 0; t < d; ++t) {
            const float s = coin(rng) ? eps : -eps;
            c.row(j)[t] *= 1 + s;
            c.row(big)[t] *= 1 - s;
        }
        counts[j] = counts[big] / 2;
        counts[big] -= counts[j];
        ++splits;
    }
    return splits;
}

}  // namespace

void assign_nearest(MatrixView<float> data, MatrixView<float> centroids, std::size_t threads,
                    std::vector<std::uint32_t>& assignment, std::vector<float>* distances) {
    assignment.resize(data.rows);
    if (distances) distances->resize(data.rows);
    // Small codebooks (PQ sub-quantizers: 16-256 centroids of a few dimensions): a direct
    // loop beats setting up a GEMM search for every iteration.
    if (centroids.rows * centroids.dim <= 4096) {
        parallel_chunks(data.rows, threads, 2048, [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) {
                const float* x = data.row(i);
                float best = std::numeric_limits<float>::infinity();
                std::uint32_t arg = 0;
                for (std::size_t c = 0; c < centroids.rows; ++c) {
                    const float d = kernels::l2_scalar(x, centroids.row(c), data.dim);
                    if (d < best) {
                        best = d;
                        arg = static_cast<std::uint32_t>(c);
                    }
                }
                assignment[i] = arg;
                if (distances) (*distances)[i] = best;
            }
        });
        return;
    }
    IndexConfig config{Metric::L2, centroids.dim, threads, {}};
    FlatIndex quantizer(config);
    quantizer.build(centroids);
    // GEMM is the fastest exact search for batches; a single row is faster with NEON.
    const char* spec = data.rows >= 16 && detail::have_gemm() ? "strategy=gemm,topk=buffer" : "strategy=query,topk=buffer";
    const auto result = quantizer.search(data, 1, {threads, Params::parse(spec)});
    assignment.resize(data.rows);
    for (std::size_t i = 0; i < data.rows; ++i) assignment[i] = static_cast<std::uint32_t>(result.labels[i]);
    if (distances) distances->assign(result.distances.begin(), result.distances.end());
}

KMeansResult kmeans(MatrixView<float> data, const KMeansOptions& o) {
    if (o.k == 0) throw std::invalid_argument("kmeans: k must be > 0");
    if (data.rows < o.k) throw std::invalid_argument("kmeans: fewer points than clusters");
    if (o.init != "random" && o.init != "kmeans++") throw std::invalid_argument("kmeans: init must be random or kmeans++");
    Timer timer;
    std::mt19937_64 rng(o.seed);
    const std::size_t want = o.max_points == 0 ? data.rows : std::max(o.max_points, o.k);
    const Matrix<float> train = sample_rows(data, want, rng);
    const std::size_t n = train.rows(), d = train.dim(), k = o.k;

    KMeansResult r;
    r.training_points = n;
    r.centroids = o.init == "kmeans++" ? init_kmeanspp(train, k, o.threads, rng) : init_random(train, k, rng);
    if (o.spherical) normalize_centroids(r.centroids);

    std::vector<std::uint32_t> assignment;
    std::vector<float> dist;
    if (!o.minibatch) {
        std::vector<std::uint32_t> order(n);
        std::vector<std::size_t> start(k + 1);
        for (std::size_t it = 0; it < o.iterations; ++it) {
            assign_nearest(train, r.centroids, o.threads, assignment, &dist);
            r.objective.push_back(std::accumulate(dist.begin(), dist.end(), 0.0) / static_cast<double>(n));

            // Group points by cluster (counting sort), then average each group in parallel.
            std::vector<std::size_t> counts(k, 0);
            for (auto a : assignment) ++counts[a];
            start[0] = 0;
            for (std::size_t j = 0; j < k; ++j) start[j + 1] = start[j] + counts[j];
            std::vector<std::size_t> fill(start.begin(), start.end() - 1);
            for (std::size_t i = 0; i < n; ++i) order[fill[assignment[i]]++] = static_cast<std::uint32_t>(i);
            parallel_for(k, o.threads, [&](std::size_t j) {
                if (counts[j] == 0) return;
                std::vector<double> sum(d, 0.0);
                for (std::size_t p = start[j]; p < start[j + 1]; ++p) {
                    const float* x = train.row(order[p]);
                    for (std::size_t t = 0; t < d; ++t) sum[t] += x[t];
                }
                float* c = r.centroids.row(j);
                for (std::size_t t = 0; t < d; ++t) c[t] = static_cast<float>(sum[t] / static_cast<double>(counts[j]));
            }, 16);
            r.empty_cluster_splits += split_empty(r.centroids, counts, rng);
            if (o.spherical) normalize_centroids(r.centroids);
        }
        assign_nearest(train, r.centroids, o.threads, assignment, &dist);
        r.objective.push_back(std::accumulate(dist.begin(), dist.end(), 0.0) / static_cast<double>(n));
    } else {
        // Mini-batch k-means (Sculley 2010): per-centroid learning rate 1 / (points seen).
        std::vector<std::size_t> seen(k, 0);
        std::uniform_int_distribution<std::size_t> pick(0, n - 1);
        const std::size_t b = std::min(o.batch_size, n);
        Matrix<float> batch(b, d);
        for (std::size_t it = 0; it < o.iterations; ++it) {
            for (std::size_t i = 0; i < b; ++i) std::copy_n(train.row(pick(rng)), d, batch.row(i));
            assign_nearest(batch, r.centroids, o.threads, assignment);
            for (std::size_t i = 0; i < b; ++i) {
                const std::uint32_t j = assignment[i];
                const float eta = 1.0f / static_cast<float>(++seen[j]);
                float* c = r.centroids.row(j);
                const float* x = batch.row(i);
                for (std::size_t t = 0; t < d; ++t) c[t] += eta * (x[t] - c[t]);
            }
            if (o.spherical) normalize_centroids(r.centroids);
        }
        assign_nearest(train, r.centroids, o.threads, assignment, &dist);
        r.objective.push_back(std::accumulate(dist.begin(), dist.end(), 0.0) / static_cast<double>(n));
    }
    r.seconds = timer.seconds();
    return r;
}

}  // namespace vs

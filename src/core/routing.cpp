// Routing queries to partitions (Phase 8): which k-means partitions hold a query's nearest
// neighbors, and how few can be probed without losing them?

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <tuple>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

#include "format.hpp"
#include "search_common.hpp"
#include "vs/experiments.hpp"
#include "vs/flat_index.hpp"
#include "vs/kmeans.hpp"
#include "vs/metrics.hpp"
#include "vs/system.hpp"

namespace vs {
namespace {

using detail::fixed;

/// C (m x n) = op(A) op(B) + beta C, row-major.
void gemm(bool ta, bool tb, std::size_t m, std::size_t n, std::size_t k, const float* a, const float* b, float* c,
          float beta = 0) {
#if VS_HAVE_ACCELERATE
    cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans, static_cast<int>(m),
                static_cast<int>(n), static_cast<int>(k), 1.0f, a, static_cast<int>(ta ? m : k), b,
                static_cast<int>(tb ? k : n), beta, c, static_cast<int>(n));
#else
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            float s = 0;
            for (std::size_t p = 0; p < k; ++p) s += (ta ? a[p * m + i] : a[i * k + p]) * (tb ? b[j * k + p] : b[p * n + j]);
            c[i * n + j] = s + beta * c[i * n + j];
        }
#endif
}

/// A two-layer network: x -> ReLU(x W1 + b1) -> softmax(h W2 + b2), trained with Adam on
/// soft labels (the share of a point's neighbors held by each partition).
class Mlp {
public:
    Mlp(std::size_t in, std::size_t hidden, std::size_t out, std::uint64_t seed)
        : in_(in), hidden_(hidden), out_(out), w1_(in * hidden), b1_(hidden, 0), w2_(hidden * out), b2_(out, 0) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> n1(0, std::sqrt(2.0f / static_cast<float>(in)));
        std::normal_distribution<float> n2(0, std::sqrt(1.0f / static_cast<float>(hidden)));
        for (auto& w : w1_) w = n1(rng);
        for (auto& w : w2_) w = n2(rng);
        for (auto* p : {&w1_, &b1_, &w2_, &b2_}) {
            m_.emplace_back(p->size(), 0.0f);
            v_.emplace_back(p->size(), 0.0f);
        }
    }

    /// Mean cross-entropy against soft targets.
    double loss(const Matrix<float>& x, const Matrix<float>& target) const {
        const auto p = predict(x);
        double total = 0;
        for (std::size_t i = 0; i < x.rows() * out_; ++i)
            if (target.data()[i] > 0) total -= target.data()[i] * std::log(std::max(p.data()[i], 1e-12f));
        return total / static_cast<double>(x.rows());
    }

    /// Adam on mini-batches, keeping the weights of the epoch with the lowest validation loss
    /// (early stopping: with only thousands of training points the network overfits quickly).
    /// Returns that epoch (1-based).
    std::size_t fit(const Matrix<float>& x, const Matrix<float>& target, const Matrix<float>& vx, const Matrix<float>& vt,
                    std::size_t epochs, std::size_t batch, float lr, std::uint64_t seed) {
        double best_loss = loss(vx, vt);
        std::size_t best_epoch = 0;
        auto best = std::make_tuple(w1_, b1_, w2_, b2_);
        std::vector<std::uint32_t> order(x.rows());
        std::iota(order.begin(), order.end(), 0u);
        std::mt19937_64 rng(seed);
        std::vector<float> xb, tb, h, p, dz2, dh;
        std::vector<float> gw1(w1_.size()), gb1(b1_.size()), gw2(w2_.size()), gb2(b2_.size());
        for (std::size_t e = 0; e < epochs; ++e) {
            std::shuffle(order.begin(), order.end(), rng);
            for (std::size_t s = 0; s < order.size(); s += batch) {
                const std::size_t b = std::min(batch, order.size() - s);
                xb.resize(b * in_);
                tb.resize(b * out_);
                for (std::size_t i = 0; i < b; ++i) {
                    std::copy_n(x.row(order[s + i]), in_, xb.data() + i * in_);
                    std::copy_n(target.row(order[s + i]), out_, tb.data() + i * out_);
                }
                forward(xb.data(), b, h, p);
                // Softmax + cross-entropy: dL/dz2 = (p - t) / b.
                dz2.resize(b * out_);
                for (std::size_t i = 0; i < b * out_; ++i) dz2[i] = (p[i] - tb[i]) / static_cast<float>(b);
                gemm(true, false, hidden_, out_, b, h.data(), dz2.data(), gw2.data());
                std::fill(gb2.begin(), gb2.end(), 0.0f);
                for (std::size_t i = 0; i < b; ++i)
                    for (std::size_t j = 0; j < out_; ++j) gb2[j] += dz2[i * out_ + j];
                dh.resize(b * hidden_);
                gemm(false, true, b, hidden_, out_, dz2.data(), w2_.data(), dh.data());
                for (std::size_t i = 0; i < b * hidden_; ++i)
                    if (h[i] <= 0) dh[i] = 0;  // ReLU
                gemm(true, false, in_, hidden_, b, xb.data(), dh.data(), gw1.data());
                std::fill(gb1.begin(), gb1.end(), 0.0f);
                for (std::size_t i = 0; i < b; ++i)
                    for (std::size_t j = 0; j < hidden_; ++j) gb1[j] += dh[i * hidden_ + j];
                ++step_;
                adam(0, w1_, gw1, lr);
                adam(1, b1_, gb1, lr);
                adam(2, w2_, gw2, lr);
                adam(3, b2_, gb2, lr);
            }
            const double l = loss(vx, vt);
            if (l < best_loss) {
                best_loss = l;
                best_epoch = e + 1;
                best = std::make_tuple(w1_, b1_, w2_, b2_);
            }
        }
        std::tie(w1_, b1_, w2_, b2_) = best;
        return best_epoch;
    }

    /// Probabilities over the partitions for each row of x.
    Matrix<float> predict(const Matrix<float>& x) const {
        std::vector<float> h, p;
        forward(x.data(), x.rows(), h, p);
        return Matrix<float>(x.rows(), out_, std::move(p));
    }

private:
    void forward(const float* x, std::size_t b, std::vector<float>& h, std::vector<float>& p) const {
        h.resize(b * hidden_);
        for (std::size_t i = 0; i < b; ++i) std::copy(b1_.begin(), b1_.end(), h.begin() + static_cast<std::ptrdiff_t>(i * hidden_));
        gemm(false, false, b, hidden_, in_, x, w1_.data(), h.data(), 1.0f);
        for (auto& v : h) v = std::max(v, 0.0f);
        p.resize(b * out_);
        for (std::size_t i = 0; i < b; ++i) std::copy(b2_.begin(), b2_.end(), p.begin() + static_cast<std::ptrdiff_t>(i * out_));
        gemm(false, false, b, out_, hidden_, h.data(), w2_.data(), p.data(), 1.0f);
        for (std::size_t i = 0; i < b; ++i) {
            float* z = p.data() + i * out_;
            const float mx = *std::max_element(z, z + out_);
            float sum = 0;
            for (std::size_t j = 0; j < out_; ++j) sum += z[j] = std::exp(z[j] - mx);
            for (std::size_t j = 0; j < out_; ++j) z[j] /= sum;
        }
    }

    void adam(std::size_t slot, std::vector<float>& w, const std::vector<float>& g, float lr) {
        constexpr float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        const float c1 = 1 - std::pow(b1, static_cast<float>(step_)), c2 = 1 - std::pow(b2, static_cast<float>(step_));
        auto& m = m_[slot];
        auto& v = v_[slot];
        for (std::size_t i = 0; i < w.size(); ++i) {
            m[i] = b1 * m[i] + (1 - b1) * g[i];
            v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
            w[i] -= lr * (m[i] / c1) / (std::sqrt(v[i] / c2) + eps);
        }
    }

    std::size_t in_, hidden_, out_, step_ = 0;
    std::vector<float> w1_, b1_, w2_, b2_;
    std::vector<std::vector<float>> m_, v_;
};

/// L2 distances (squared) from each row of x to each centroid; cosine data is already normalized.
Matrix<float> distances_to(const Matrix<float>& x, const Matrix<float>& c) {
    Matrix<float> d(x.rows(), c.rows());
    for (std::size_t i = 0; i < x.rows(); ++i)
        for (std::size_t j = 0; j < c.rows(); ++j) d.row(i)[j] = l2_sqr(x.row(i), c.row(j), x.dim());
    return d;
}

/// Exact k nearest neighbors of every row of `base` among the other rows.
Matrix<std::int32_t> self_neighbors(const Matrix<float>& base, std::size_t k, std::size_t threads) {
    FlatIndex flat({Metric::L2, base.dim(), threads, {}});
    flat.build(base);
    const auto r = flat.search(base, k + 1, {threads, {}});
    Matrix<std::int32_t> out(base.rows(), k);
    for (std::size_t i = 0; i < base.rows(); ++i) {
        std::size_t j = 0;
        for (std::size_t c = 0; c <= k && j < k; ++c) {
            const label_t l = r.labels_row(i)[c];
            if (l >= 0 && static_cast<std::size_t>(l) != i) out.row(i)[j++] = static_cast<std::int32_t>(l);
        }
        for (; j < k; ++j) out.row(i)[j] = -1;
    }
    return out;
}

/// Per query, how the partitions are ranked and which are probed.
struct Probe {
    std::vector<std::vector<std::uint32_t>> parts;  ///< per query: probed partitions
};

ExperimentRow evaluate(const Dataset& ds, std::size_t parts, const std::string& router, const std::string& policy,
                                    const std::string& setting, const Probe& probe, const std::vector<std::uint32_t>& owner,
                                    std::size_t k, double train_s, const std::string& epochs = "") {
    const std::size_t nq = probe.parts.size();
    double recall = 0, fanout = 0;
    std::vector<double> fan;
    std::vector<std::size_t> load(parts, 0);
    std::vector<char> on(parts);
    for (std::size_t q = 0; q < nq; ++q) {
        std::fill(on.begin(), on.end(), 0);
        for (const auto p : probe.parts[q]) {
            on[p] = 1;
            ++load[p];
        }
        std::size_t hit = 0;
        for (std::size_t j = 0; j < k; ++j) {
            const auto g = ds.groundtruth.row(q)[j];
            hit += g >= 0 && on[owner[static_cast<std::size_t>(g)]];
        }
        recall += static_cast<double>(hit) / static_cast<double>(k);
        fanout += static_cast<double>(probe.parts[q].size());
        fan.push_back(static_cast<double>(probe.parts[q].size()));
    }
    std::sort(fan.begin(), fan.end());
    const double mean_load = static_cast<double>(std::accumulate(load.begin(), load.end(), std::size_t{0})) / static_cast<double>(parts);
    const double imbalance = mean_load > 0 ? static_cast<double>(*std::max_element(load.begin(), load.end())) / mean_load : 0;
    return {{"dataset", ds.name}, {"partitions", std::to_string(parts)}, {"router", router}, {"policy", policy},
             {"setting", setting}, {"recall@10", fixed(recall / static_cast<double>(nq))},
             {"fanout", fixed(fanout / static_cast<double>(nq), 3)}, {"fanout_p99", fixed(quantile(fan, 0.99), 0)},
             {"load_imbalance", fixed(imbalance, 3)}, {"train_s", fixed(train_s, 2)}, {"epochs", epochs}};
}

/// Rank partitions by score (higher first) and probe the top p.
Probe top_p(const Matrix<float>& score, std::size_t p) {
    Probe out;
    std::vector<std::uint32_t> idx(score.dim());
    for (std::size_t q = 0; q < score.rows(); ++q) {
        std::iota(idx.begin(), idx.end(), 0u);
        const float* s = score.row(q);
        std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(p), idx.end(),
                          [&](std::uint32_t a, std::uint32_t b) { return s[a] > s[b]; });
        out.parts.emplace_back(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(p));
    }
    return out;
}

/// Nearest centroid: score = -distance to the partition's centroid.
Matrix<float> centroid_scores(const Matrix<float>& queries, const Matrix<float>& centroids) {
    Matrix<float> score = distances_to(queries, centroids);
    for (std::size_t i = 0; i < score.rows() * score.dim(); ++i) score.data()[i] = -score.data()[i];
    return score;
}

/// Routing table: several centroids per partition (k-means inside each), so a partition's shape
/// is described by more than its mean. Score = -distance to the nearest of them.
Matrix<float> routing_table_scores(const Matrix<float>& base, const std::vector<std::uint32_t>& owner, std::size_t parts,
                                   const Matrix<float>& queries, KMeansOptions km) {
    constexpr std::size_t kPerPartition = 16;
    const std::size_t n = base.rows(), d = base.dim();
    Matrix<float> table(parts * kPerPartition, d);
    std::vector<std::uint32_t> table_owner;
    std::size_t used = 0;
    for (std::size_t p = 0; p < parts; ++p) {
        std::vector<std::uint32_t> members;
        for (std::size_t i = 0; i < n; ++i)
            if (owner[i] == p) members.push_back(static_cast<std::uint32_t>(i));
        if (members.empty()) continue;
        Matrix<float> part(members.size(), d);
        for (std::size_t i = 0; i < members.size(); ++i) std::copy_n(base.row(members[i]), d, part.row(i));
        km.k = std::min(kPerPartition, members.size());
        const Matrix<float> c = km.k == members.size() ? part : kmeans(part, km).centroids;
        for (std::size_t j = 0; j < km.k; ++j) {
            std::copy_n(c.row(j), d, table.row(used++));
            table_owner.push_back(static_cast<std::uint32_t>(p));
        }
    }
    table.truncate(used);
    const auto dist = distances_to(queries, table);
    Matrix<float> score(queries.rows(), parts);
    for (std::size_t q = 0; q < queries.rows(); ++q) {
        float* s = score.row(q);
        std::fill(s, s + parts, -std::numeric_limits<float>::infinity());
        for (std::size_t j = 0; j < table.rows(); ++j) s[table_owner[j]] = std::max(s[table_owner[j]], -dist.row(q)[j]);
    }
    return score;
}

struct LearnedRouter {
    Matrix<float> scores;  ///< per query, the predicted share of its neighbors in each partition
    double train_s = 0;
    std::size_t epochs = 0;
};

/// The learned router. Input: the query, standardized. Target: the share of its k nearest
/// neighbors in each partition. Trained on the base vectors as pseudo-queries (no query log),
/// with 10% held out to choose when to stop.
LearnedRouter learned_scores(const Matrix<float>& base, const Matrix<std::int32_t>& neighbors,
                             const std::vector<std::uint32_t>& owner, std::size_t parts, const Matrix<float>& queries,
                             const RoutingOptions& o) {
    const std::size_t n = base.rows(), d = base.dim();
    Timer timer;
    std::vector<float> mean(d, 0), scale(d, 0);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < d; ++j) mean[j] += base.row(i)[j] / static_cast<float>(n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < d; ++j) scale[j] += (base.row(i)[j] - mean[j]) * (base.row(i)[j] - mean[j]) / static_cast<float>(n);
    for (auto& s : scale) s = std::sqrt(s) + 1e-6f;
    auto standardize = [&](const Matrix<float>& m) {
        Matrix<float> out(m.rows(), d);
        for (std::size_t i = 0; i < m.rows(); ++i)
            for (std::size_t j = 0; j < d; ++j) out.row(i)[j] = (m.row(i)[j] - mean[j]) / scale[j];
        return out;
    };
    Matrix<float> target(n, parts);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < o.k; ++j) {
            const auto g = neighbors.row(i)[j];
            if (g >= 0) target.row(i)[owner[static_cast<std::size_t>(g)]] += 1.0f / static_cast<float>(o.k);
        }
    std::vector<std::uint32_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0u);
    std::shuffle(perm.begin(), perm.end(), std::mt19937_64(o.seed));
    const std::size_t nval = std::max<std::size_t>(1, n / 10);
    const Matrix<float> xs = standardize(base);
    auto subset = [&](const Matrix<float>& m, std::size_t b, std::size_t e) {
        Matrix<float> out(e - b, m.dim());
        for (std::size_t i = b; i < e; ++i) std::copy_n(m.row(perm[i]), m.dim(), out.row(i - b));
        return out;
    };
    Mlp mlp(d, o.hidden, parts, o.seed);
    LearnedRouter r;
    r.epochs = mlp.fit(subset(xs, nval, n), subset(target, nval, n), subset(xs, 0, nval), subset(target, 0, nval), o.epochs,
                       256, 1e-3f, o.seed);
    r.train_s = timer.seconds();
    r.scores = mlp.predict(standardize(queries));
    return r;
}

/// Distance routers with a variable fan-out: every partition within (1 + tau) of the nearest one
/// (scores are negated squared distances).
Probe within_ratio(const Matrix<float>& score, double tau) {
    Probe out;
    for (std::size_t q = 0; q < score.rows(); ++q) {
        const float* s = score.row(q);
        const double best = std::sqrt(std::max(0.0f, -*std::max_element(s, s + score.dim())));
        std::vector<std::uint32_t> chosen;
        for (std::size_t p = 0; p < score.dim(); ++p)
            if (std::sqrt(std::max(0.0f, -s[p])) <= (1 + tau) * best + 1e-9) chosen.push_back(static_cast<std::uint32_t>(p));
        out.parts.push_back(std::move(chosen));
    }
    return out;
}

/// Learned router with a variable fan-out: partitions in order of predicted share, until the
/// predicted share of neighbors covered reaches t.
Probe until_coverage(const Matrix<float>& share, double t) {
    Probe out;
    std::vector<std::uint32_t> idx(share.dim());
    for (std::size_t q = 0; q < share.rows(); ++q) {
        const float* s = share.row(q);
        std::iota(idx.begin(), idx.end(), 0u);
        std::sort(idx.begin(), idx.end(), [&](std::uint32_t a, std::uint32_t b) { return s[a] > s[b]; });
        std::vector<std::uint32_t> chosen;
        double covered = 0;
        for (const auto p : idx) {
            chosen.push_back(p);
            covered += s[p];
            if (covered >= t) break;
        }
        out.parts.push_back(std::move(chosen));
    }
    return out;
}

}  // namespace

std::vector<ExperimentRow> run_routing_experiment(const Dataset& ds, const RoutingOptions& o) {
    if (ds.groundtruth.empty() || ds.groundtruth.dim() < o.k) throw std::invalid_argument("routing: the dataset needs ground truth");
    if (ds.metric == Metric::InnerProduct) throw std::invalid_argument("routing: l2 or cosine datasets only");
    Matrix<float> base = ds.base, queries = ds.queries;
    if (ds.metric == Metric::Cosine) {
        normalize_rows(base);
        normalize_rows(queries);
    }
    // Training labels for the learned router: where each base vector's own neighbors live.
    const auto neighbors = self_neighbors(base, o.k, o.threads);
    std::vector<ExperimentRow> rows;
    for (const std::size_t parts : o.partitions) {
        KMeansOptions km;
        km.k = parts;
        km.seed = o.seed;
        km.threads = o.threads;
        km.spherical = ds.metric == Metric::Cosine;
        const auto centroids = kmeans(base, km).centroids;
        std::vector<std::uint32_t> owner;
        assign_nearest(base, centroids, o.threads, owner);

        const Matrix<float> centroid = centroid_scores(queries, centroids);
        const Matrix<float> table = routing_table_scores(base, owner, parts, queries, km);
        const LearnedRouter learned = learned_scores(base, neighbors, owner, parts, queries, o);
        auto add = [&](const std::string& router, const std::string& policy, const std::string& setting, const Probe& probe) {
            const bool is_learned = router == "learned";
            rows.push_back(evaluate(ds, parts, router, policy, setting, probe, owner, o.k, is_learned ? learned.train_s : 0,
                                    is_learned ? std::to_string(learned.epochs) : ""));
        };
        const std::vector<std::pair<std::string, const Matrix<float>*>> distance_routers{{"centroid", &centroid},
                                                                                         {"routing table", &table}};

        // Fixed fan-out: the top p partitions of each ranking (p = 1, 2, 3, 4, 8, 16, ...).
        std::vector<std::size_t> ps;
        for (std::size_t p = 1; p <= parts; p = p < 4 ? p + 1 : p * 2) ps.push_back(p);
        if (ps.back() != parts) ps.push_back(parts);
        for (const auto p : ps) {
            for (const auto& [name, score] : distance_routers) add(name, "top-p", "p=" + std::to_string(p), top_p(*score, p));
            add("learned", "top-p", "p=" + std::to_string(p), top_p(learned.scores, p));
        }
        // Variable fan-out.
        for (const double tau : {0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5})
            for (const auto& [name, score] : distance_routers) add(name, "distance ratio", "tau=" + fixed(tau, 2), within_ratio(*score, tau));
        for (const double t : {0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.999})
            add("learned", "predicted coverage", "t=" + fixed(t, 3), until_coverage(learned.scores, t));
    }
    return rows;
}

}  // namespace vs

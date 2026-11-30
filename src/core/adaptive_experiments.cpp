#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numeric>
#include <stdexcept>

#include "vs/adaptive.hpp"
#include "vs/experiments.hpp"
#include "vs/hnsw_index.hpp"
#include "vs/metrics.hpp"
#include "vs/system.hpp"

namespace vs {
namespace {

std::string f(double v, int precision = 4) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", precision, v);
    return buf;
}

/// Recall of one query's labels against the first k ground-truth neighbors.
double recall_of(const label_t* labels, std::size_t n, const std::int32_t* gt, std::size_t k) {
    std::size_t hit = 0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < k; ++j)
            if (labels[i] >= 0 && labels[i] == gt[j]) {
                ++hit;
                break;
            }
    return static_cast<double>(hit) / static_cast<double>(k);
}

struct Split {
    Matrix<float> queries;
    Matrix<std::int32_t> gt;
};
Split take(const Dataset& ds, std::size_t begin, std::size_t end) {
    Split s{Matrix<float>(end - begin, ds.queries.dim()), Matrix<std::int32_t>(end - begin, ds.groundtruth.dim())};
    for (std::size_t q = begin; q < end; ++q) {
        std::copy_n(ds.queries.row(q), ds.queries.dim(), s.queries.row(q - begin));
        std::copy_n(ds.groundtruth.row(q), ds.groundtruth.dim(), s.gt.row(q - begin));
    }
    return s;
}

/// Per query: the first trace step whose recall reaches `target`, or, for a query that never
/// reaches it, the first step that reaches the best recall it ever gets: searching beyond that
/// buys nothing (some neighbors are unreachable in the graph), so it is not "needed".
std::vector<std::size_t> needed_steps(const AdaptiveResult& trace, const Split& split, std::size_t k, double target) {
    std::vector<std::size_t> out;
    for (std::size_t q = 0; q < trace.trace_labels.size(); ++q) {
        const auto& steps = trace.trace_labels[q];
        std::vector<double> recall;
        for (const auto& labels : steps) recall.push_back(recall_of(labels.data(), labels.size(), split.gt.row(q), k));
        const double goal = std::min(target, *std::max_element(recall.begin(), recall.end()));
        std::size_t step = steps.size() - 1;
        for (std::size_t i = 0; i < steps.size(); ++i)
            if (recall[i] >= goal - 1e-9) {
                step = i;
                break;
            }
        out.push_back(step);
    }
    return out;
}

/// Summary of one method on the test queries.
struct Outcome {
    std::vector<double> recall, cost;
    double p50_ms = 0;
};
ExperimentRow row(const Dataset& ds, const std::string& method, const std::string& setting, const Outcome& o,
                  std::size_t nq_train) {
    std::vector<double> sorted = o.recall;
    std::sort(sorted.begin(), sorted.end());
    const std::size_t tenth = std::max<std::size_t>(1, sorted.size() / 10);
    const double worst = std::accumulate(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(tenth), 0.0) /
                         static_cast<double>(tenth);
    std::vector<double> cost = o.cost;
    std::sort(cost.begin(), cost.end());
    const double mean = [](const std::vector<double>& v) {
        return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(std::max<std::size_t>(1, v.size()));
    }(o.recall);
    const double mean_cost = std::accumulate(cost.begin(), cost.end(), 0.0) / static_cast<double>(std::max<std::size_t>(1, cost.size()));
    std::size_t perfect = 0;
    for (const double r : o.recall) perfect += r >= 1.0 - 1e-9;
    return {{"dataset", ds.name}, {"method", method}, {"setting", setting}, {"train_queries", std::to_string(nq_train)},
            {"test_queries", std::to_string(o.recall.size())}, {"recall@10", f(mean)}, {"worst10pct_recall", f(worst)},
            {"queries_all_found", f(static_cast<double>(perfect) / static_cast<double>(o.recall.size()), 4)},
            {"dist_per_query", f(mean_cost, 1)}, {"dist_p99", f(quantile(cost, 0.99), 0)},
            {"lat_p50_ms", o.p50_ms > 0 ? f(o.p50_ms, 4) : ""}};
}

/// One query at a time, one thread: median latency of `search(q)`.
template <typename Search>
double p50_latency(std::size_t nq, Search&& search) {
    for (std::size_t q = 0; q < std::min<std::size_t>(nq, 50); ++q) search(q);  // warm-up
    std::vector<double> lat;
    for (std::size_t q = 0; q < nq; ++q) {
        Timer t;
        search(q);
        lat.push_back(t.seconds());
    }
    return latency_stats(lat).p50_ms;
}

struct Setup {
    std::unique_ptr<HnswIndex> index;
    Split train, test;
    AdaptiveResult train_trace, test_trace;
    EffortModel model, progressive;  ///< from stage-1 features; from the features at every step
    std::vector<std::size_t> test_needed;
};

Setup prepare(const Dataset& ds, const AdaptiveExperimentOptions& o) {
    if (ds.groundtruth.empty() || ds.groundtruth.dim() < o.k) throw std::invalid_argument("adaptive: the dataset needs ground truth");
    const std::size_t nq = ds.queries.rows(), half = nq / 2;
    if (half < 10) throw std::invalid_argument("adaptive: need at least 20 queries");
    Setup s{std::make_unique<HnswIndex>(IndexConfig{ds.metric, ds.base.dim(), o.threads, Params::parse(o.build_spec)}),
            take(ds, 0, half), take(ds, half, nq), {}, {}, {}, {}, {}};
    s.index->build(ds.base);
    AdaptiveOptions trace;
    trace.ef0 = o.ef0;
    trace.trace = o.grid;
    s.train_trace = s.index->search_adaptive(s.train.queries, o.k, trace, o.threads);
    s.test_trace = s.index->search_adaptive(s.test.queries, o.k, trace, o.threads);
    const auto steps = needed_steps(s.train_trace, s.train, o.k, o.target);
    std::vector<double> y;
    for (const auto st : steps) y.push_back(std::log2(static_cast<double>(o.grid[st])));
    s.model.fit(s.train_trace.features, y);
    // Progressive model: one sample per (query, checkpoint), same target.
    std::vector<QueryFeatures> xs;
    std::vector<double> ys;
    for (std::size_t q = 0; q < steps.size(); ++q)
        for (const auto& feat : s.train_trace.trace_features[q]) {
            xs.push_back(feat);
            ys.push_back(y[q]);
        }
    s.progressive.fit(xs, ys);
    s.test_needed = needed_steps(s.test_trace, s.test, o.k, o.target);
    return s;
}

std::vector<ExperimentRow> effort(const Dataset& ds, const AdaptiveExperimentOptions& o, Setup& s) {
    const std::size_t nq = s.test.queries.rows(), ntrain = s.train.queries.rows();
    std::vector<ExperimentRow> rows;
    auto from_result = [&](const SearchResult& r) {
        Outcome out;
        for (std::size_t q = 0; q < nq; ++q) {
            out.recall.push_back(recall_of(r.labels_row(q), o.k, s.test.gt.row(q), o.k));
            out.cost.push_back(static_cast<double>(r.query_distances[q]));
        }
        return out;
    };
    // Fixed beam width: the ordinary search path.
    for (const std::size_t ef : o.grid) {
        const SearchParams sp{o.threads, Params::parse("ef=" + std::to_string(ef))};
        Outcome out = from_result(s.index->search(s.test.queries, o.k, sp));
        out.p50_ms = p50_latency(nq, [&](std::size_t q) {
            (void)s.index->search(s.test.queries.view().slice(q, q + 1), o.k, {1, Params::parse("ef=" + std::to_string(ef))});
        });
        rows.push_back(row(ds, "fixed ef", "ef=" + std::to_string(ef), out, ntrain));
    }
    // Early termination: wide beam, stop when the top k stops changing.
    const std::size_t wide = o.grid.back();
    for (const std::size_t p : o.patience) {
        const std::string spec = "ef=" + std::to_string(wide) + ",patience=" + std::to_string(p);
        Outcome out = from_result(s.index->search(s.test.queries, o.k, {o.threads, Params::parse(spec)}));
        out.p50_ms = p50_latency(nq, [&](std::size_t q) {
            (void)s.index->search(s.test.queries.view().slice(q, q + 1), o.k, {1, Params::parse(spec)});
        });
        rows.push_back(row(ds, "patience", "patience=" + std::to_string(p), out, ntrain));
    }
    // Learned per-query beam width: stage 1 at ef0, then 2^(predicted log2 ef + margin).
    for (const double m : o.margins) {
        AdaptiveOptions a;
        a.ef0 = o.ef0;
        a.ef_max = wide;
        a.choose_ef = [&, m](const QueryFeatures& feat) {
            return static_cast<std::size_t>(std::lround(std::exp2(s.model.predict(feat) + m)));
        };
        const auto r = s.index->search_adaptive(s.test.queries, o.k, a, o.threads);
        Outcome out = from_result(r.result);
        out.p50_ms = p50_latency(nq, [&](std::size_t q) { (void)s.index->search_adaptive(s.test.queries.view().slice(q, q + 1), o.k, a, 1); });
        rows.push_back(row(ds, "learned ef", "margin=" + f(m, 1), out, ntrain));
    }
    // Progressive: widen step by step while the model, fed the features at the current
    // checkpoint, predicts that more is needed.
    for (const double m : o.margins) {
        AdaptiveOptions a;
        a.ef0 = o.ef0;
        a.ef_max = wide;
        a.steps = o.grid;
        a.choose_ef = [&, m](const QueryFeatures& feat) {
            return static_cast<std::size_t>(std::lround(std::exp2(s.progressive.predict(feat) + m)));
        };
        const auto r = s.index->search_adaptive(s.test.queries, o.k, a, o.threads);
        Outcome out = from_result(r.result);
        out.p50_ms = p50_latency(nq, [&](std::size_t q) { (void)s.index->search_adaptive(s.test.queries.view().slice(q, q + 1), o.k, a, 1); });
        rows.push_back(row(ds, "learned stop", "margin=" + f(m, 1), out, ntrain));
    }
    // Oracle: each query gets the smallest traced ef that reaches the target (a lower bound).
    for (const double target : {0.8, 0.9, 1.0}) {
        const auto steps = needed_steps(s.test_trace, s.test, o.k, target);
        Outcome out;
        for (std::size_t q = 0; q < nq; ++q) {
            const auto& labels = s.test_trace.trace_labels[q][steps[q]];
            out.recall.push_back(recall_of(labels.data(), labels.size(), s.test.gt.row(q), o.k));
            out.cost.push_back(static_cast<double>(s.test_trace.trace_cost[q][steps[q]]));
        }
        rows.push_back(row(ds, "oracle ef", "target=" + f(target, 1), out, ntrain));
    }
    return rows;
}

std::vector<ExperimentRow> difficulty(const Dataset& ds, const AdaptiveExperimentOptions& o, Setup& s) {
    const std::size_t nq = s.test.queries.rows();
    std::vector<ExperimentRow> rows;
    auto add = [&](const std::string& kind, const std::string& key, double value) {
        rows.push_back({{"dataset", ds.name}, {"target", f(o.target, 2)}, {"kind", kind}, {"key", key}, {"value", f(value)}});
    };
    // Cumulative share of queries that need at most each beam width.
    // Queries that never reach the target within the largest beam.
    std::vector<char> reached(nq);
    std::size_t never = 0;
    for (std::size_t q = 0; q < nq; ++q) {
        const auto& last = s.test_trace.trace_labels[q].back();
        reached[q] = recall_of(last.data(), last.size(), s.test.gt.row(q), o.k) >= o.target - 1e-9;
        never += !reached[q];
    }
    for (std::size_t i = 0; i < o.grid.size(); ++i) {
        std::size_t count = 0;
        for (std::size_t q = 0; q < nq; ++q) count += reached[q] && s.test_needed[q] <= i;
        add("share_needing_at_most", std::to_string(o.grid[i]), static_cast<double>(count) / static_cast<double>(nq));
    }
    add("share_never_reaching", std::to_string(o.grid.back()), static_cast<double>(never) / static_cast<double>(nq));
    // What predicts the needed effort: correlation of each feature with log2(ef needed), and the
    // model's R² on the held-out queries.
    std::vector<double> y;
    for (const auto st : s.test_needed) y.push_back(std::log2(static_cast<double>(o.grid[st])));
    auto pearson = [](const std::vector<double>& a, const std::vector<double>& b) {
        const double ma = std::accumulate(a.begin(), a.end(), 0.0) / static_cast<double>(a.size());
        const double mb = std::accumulate(b.begin(), b.end(), 0.0) / static_cast<double>(b.size());
        double sab = 0, saa = 0, sbb = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            sab += (a[i] - ma) * (b[i] - mb);
            saa += (a[i] - ma) * (a[i] - ma);
            sbb += (b[i] - mb) * (b[i] - mb);
        }
        return saa > 0 && sbb > 0 ? sab / std::sqrt(saa * sbb) : 0.0;
    };
    for (std::size_t j = 0; j < QueryFeatures::kCount; ++j) {
        std::vector<double> x;
        for (const auto& feat : s.test_trace.features) x.push_back(feat.v[j]);
        if (std::all_of(x.begin(), x.end(), [&](double v) { return v == x.front(); })) continue;  // constant at stage 1
        add("correlation", QueryFeatures::kNames[j], pearson(x, y));
    }
    std::vector<double> pred;
    for (const auto& feat : s.test_trace.features) pred.push_back(s.model.predict(feat));
    const double my = std::accumulate(y.begin(), y.end(), 0.0) / static_cast<double>(y.size());
    double ss_res = 0, ss_tot = 0;
    for (std::size_t i = 0; i < y.size(); ++i) {
        ss_res += (y[i] - pred[i]) * (y[i] - pred[i]);
        ss_tot += (y[i] - my) * (y[i] - my);
    }
    add("model_r2", "test", ss_tot > 0 ? 1 - ss_res / ss_tot : 0);
    add("model_prediction_correlation", "test", pearson(pred, y));
    // Progressive model, at each checkpoint: how well does it separate "done" from "not yet"?
    // A checkpoint is done when its beam width already reaches what the query needs.
    std::size_t correct = 0, total = 0;
    for (std::size_t q = 0; q < nq; ++q)
        for (std::size_t i = 0; i < s.test_trace.trace_features[q].size(); ++i) {
            const bool done = i >= s.test_needed[q];
            const bool predicted_done = s.progressive.predict(s.test_trace.trace_features[q][i]) <= std::log2(static_cast<double>(o.grid[i]));
            correct += done == predicted_done;
            ++total;
        }
    add("progressive_stop_accuracy", "test", static_cast<double>(correct) / static_cast<double>(total));
    return rows;
}

}  // namespace

std::vector<std::vector<ExperimentRow>> run_adaptive_experiments(const Dataset& ds, const std::vector<std::string>& experiments,
                                                                 const AdaptiveExperimentOptions& o) {
    for (const auto& e : experiments)
        if (e != "effort" && e != "difficulty")
            throw std::invalid_argument("adaptive: unknown experiment '" + e + "' (effort, difficulty)");
    Setup s = prepare(ds, o);
    std::vector<std::vector<ExperimentRow>> out;
    for (const auto& e : experiments) out.push_back(e == "effort" ? effort(ds, o, s) : difficulty(ds, o, s));
    return out;
}

}  // namespace vs

#include "vs/experiments.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "vs/flat_index.hpp"
#include "vs/index.hpp"
#include "vs/kmeans.hpp"
#include "vs/metrics.hpp"
#include "vs/system.hpp"
#include "vs/text.hpp"
#include "vs/wal.hpp"

namespace vs {
namespace fs = std::filesystem;
namespace {

std::string f(double v, int precision = 4) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", precision, v);
    return buf;
}

std::string csv_cell(const std::string& s) {
    if (s.find_first_of(",\"\n") == std::string::npos) return s;
    std::string out = "\"";
    for (char c : s) out += c == '"' ? std::string("\"\"") : std::string(1, c);
    return out + "\"";
}

/// Batch throughput (one timed run after a warm-up) and single-thread latency of a search call.
struct Timing {
    SearchResult result;
    double qps = 0, p50_ms = 0;
};
template <typename Search>
Timing time_search(Search&& search, std::size_t nq, std::size_t latency_queries) {
    Timing t;
    (void)search(0, nq, 0);
    Timer timer;
    t.result = search(0, nq, 0);
    t.qps = static_cast<double>(nq) / timer.seconds();
    std::vector<double> lat;
    for (std::size_t q = 0; q < std::min(latency_queries, nq); ++q) {
        Timer one;
        (void)search(q, q + 1, 1);
        lat.push_back(one.seconds());
    }
    t.p50_ms = latency_stats(lat).p50_ms;
    return t;
}

std::string with_param(const std::string& spec, const std::string& key, const std::string& value) {
    Params p = Params::parse(spec);
    p.set(key, value);
    return p.to_string();
}

double returned_fraction(const SearchResult& r) {
    std::size_t n = 0;
    for (const auto l : r.labels) n += l >= 0;
    return static_cast<double>(n) / static_cast<double>(std::max<std::size_t>(1, r.labels.size()));
}

std::map<std::string, std::string> read_ini(const fs::path& path) {
    std::map<std::string, std::string> kv;
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) {
        const auto eq = line.find('=');
        if (eq != std::string::npos && line[0] != '#') kv[line.substr(0, eq)] = line.substr(eq + 1);
    }
    return kv;
}

std::vector<std::string> split_tabs(const std::string& line) {
    std::vector<std::string> out;
    std::size_t start = 0;
    while (true) {
        const auto tab = line.find('\t', start);
        out.push_back(line.substr(start, tab == std::string::npos ? std::string::npos : tab - start));
        if (tab == std::string::npos) break;
        start = tab + 1;
    }
    return out;
}

}  // namespace

void append_rows_csv(const fs::path& path, const std::vector<ExperimentRow>& rows) {
    if (rows.empty()) return;
    if (path.has_parent_path()) fs::create_directories(path.parent_path());
    const bool fresh = !fs::exists(path) || fs::file_size(path) == 0;
    std::ofstream out(path, std::ios::app);
    if (fresh) {
        std::string header;
        for (const auto& [k, v] : rows.front()) header += (header.empty() ? "" : ",") + k;
        out << header << "\n";
    }
    for (const auto& row : rows) {
        std::string line;
        for (const auto& [k, v] : row) line += (line.empty() ? "" : ",") + csv_cell(v);
        out << line << "\n";
    }
}

std::string format_rows(const std::vector<ExperimentRow>& rows) {
    if (rows.empty()) return "";
    std::vector<std::size_t> width;
    for (const auto& [k, v] : rows.front()) width.push_back(k.size());
    for (const auto& row : rows)
        for (std::size_t c = 0; c < row.size(); ++c) width[c] = std::max(width[c], row[c].second.size());
    std::ostringstream out;
    for (std::size_t c = 0; c < rows.front().size(); ++c)
        out << rows.front()[c].first << std::string(width[c] - rows.front()[c].first.size() + 2, ' ');
    out << "\n";
    for (const auto& row : rows) {
        for (std::size_t c = 0; c < row.size(); ++c) out << row[c].second << std::string(width[c] - row[c].second.size() + 2, ' ');
        out << "\n";
    }
    return out.str();
}

// ---- filtered search ------------------------------------------------------------------------------

std::vector<ExperimentRow> run_filter_experiment(const Dataset& ds, const FilterOptions& o) {
    const std::size_t n = ds.base.rows(), d = ds.base.dim(), nq = ds.queries.rows();
    FlatIndex flat({ds.metric, d, o.threads, {}});
    flat.build(ds.base);
    auto ann = make_index(o.index_type, {ds.metric, d, o.threads, Params::parse(o.build_spec)});
    ann->build(ds.base);
    if (!ann->supports_filters()) throw std::invalid_argument("filter: index '" + o.index_type + "' does not support filters");
    const bool graph = ann->type() == "hnsw" || ann->type() == "vamana";
    const std::size_t ef = Params::parse(o.search_spec).get_size("ef", 64);
    std::mt19937_64 rng(o.seed);

    std::vector<ExperimentRow> rows;
    for (const double s : o.selectivities) {
        const auto categories = static_cast<std::int32_t>(std::max(1.0, std::round(1.0 / s)));
        std::vector<std::int32_t> attr(n), qcat(nq);
        if (o.mode == "random") {
            for (auto& a : attr) a = static_cast<std::int32_t>(rng() % static_cast<std::uint64_t>(categories));
            for (auto& c : qcat) c = static_cast<std::int32_t>(rng() % static_cast<std::uint64_t>(categories));
        } else if (o.mode == "near" || o.mode == "far") {
            // Categories are k-means regions: a filter selects one region of the space.
            KMeansOptions km;
            km.k = std::min<std::size_t>(static_cast<std::size_t>(categories), n);
            km.iterations = 10;
            km.threads = o.threads;
            km.seed = o.seed;
            const auto centroids = kmeans(ds.base, km).centroids;
            std::vector<std::uint32_t> a, qa;
            assign_nearest(ds.base, centroids, o.threads, a);
            assign_nearest(ds.queries, centroids, o.threads, qa);
            for (std::size_t i = 0; i < n; ++i) attr[i] = static_cast<std::int32_t>(a[i]);
            for (std::size_t q = 0; q < nq; ++q)
                qcat[q] = o.mode == "near" ? static_cast<std::int32_t>(qa[q])
                                           : static_cast<std::int32_t>(rng() % static_cast<std::uint64_t>(km.k));
        } else {
            throw std::invalid_argument("filter: mode must be random, near or far");
        }
        Filter filter{&attr, qcat, qcat};
        std::unordered_map<std::int32_t, std::size_t> count;
        for (const auto a : attr) ++count[a];
        double sel = 0;
        for (const auto c : qcat) sel += static_cast<double>(count[c]) / static_cast<double>(n);
        sel /= static_cast<double>(nq);

        auto slice_filter = [&](std::size_t b, std::size_t e) {
            Filter part{&attr, {qcat.begin() + static_cast<std::ptrdiff_t>(b), qcat.begin() + static_cast<std::ptrdiff_t>(e)}, {}};
            part.hi = part.lo;
            return part;
        };
        auto run = [&](const Index& index, const std::string& spec) {
            return [&, spec](std::size_t b, std::size_t e, std::size_t threads) {
                const Filter part = slice_filter(b, e);
                return index.search(ds.queries.view().slice(b, e), o.k, {threads ? threads : o.threads, Params::parse(spec), &part});
            };
        };
        const SearchResult gt_result = flat.search(ds.queries, o.k, {o.threads, {}, &filter});
        Matrix<std::int32_t> gt(nq, o.k);
        for (std::size_t i = 0; i < nq * o.k; ++i) gt.data()[i] = static_cast<std::int32_t>(gt_result.labels[i]);

        auto add_row = [&](const std::string& strategy, const std::string& spec, const Timing& t) {
            rows.push_back({{"dataset", ds.name}, {"mode", o.mode}, {"index", o.index_type}, {"selectivity", f(sel, 5)},
                            {"strategy", strategy}, {"search", spec}, {"recall@10", f(recall_at_k(t.result, gt, o.k))},
                            {"returned", f(returned_fraction(t.result), 3)},
                            {"dist_per_query", f(static_cast<double>(t.result.distance_computations) / static_cast<double>(nq), 1)},
                            {"qps", f(t.qps, 1)}, {"lat_p50_ms", f(t.p50_ms, 4)}});
        };
        const Timing pre = time_search(run(flat, ""), nq, o.latency_queries);
        add_row("pre-filter (exact)", "", pre);
        const std::string in_spec = graph ? with_param(o.search_spec, "filter_mode", "in") : o.search_spec;
        const Timing in = time_search(run(*ann, in_spec), nq, o.latency_queries);
        add_row(graph ? "in-filter" : "filtered scan", in_spec, in);
        if (graph) {
            // Post-filtering must over-fetch about k / selectivity candidates to keep k matches.
            const auto ef_post = std::min<std::size_t>(n, static_cast<std::size_t>(std::ceil(static_cast<double>(o.k) / sel * 1.5)));
            const std::string post_spec = with_param(with_param(o.search_spec, "filter_mode", "post"), "ef", std::to_string(std::max(ef, ef_post)));
            add_row("post-filter", post_spec, time_search(run(*ann, post_spec), nq, o.latency_queries));
        }
        add_row(sel < o.adaptive_threshold ? "adaptive (chose pre)" : "adaptive (chose index)", sel < o.adaptive_threshold ? "" : in_spec,
                sel < o.adaptive_threshold ? pre : in);
    }
    return rows;
}

// ---- update churn ----------------------------------------------------------------------------------

std::vector<ExperimentRow> run_churn_experiment(const Dataset& ds, const ChurnOptions& o) {
    const std::size_t n = ds.base.rows(), d = ds.base.dim(), nq = ds.queries.rows();
    std::mt19937_64 rng(o.seed);
    std::vector<std::uint32_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0u);
    std::shuffle(perm.begin(), perm.end(), rng);
    const auto initial = static_cast<std::size_t>(static_cast<double>(n) * o.initial_fraction);
    auto gather = [&](const std::vector<std::uint32_t>& rows_of) {
        Matrix<float> m(rows_of.size(), d);
        for (std::size_t i = 0; i < rows_of.size(); ++i) std::copy_n(ds.base.row(rows_of[i]), d, m.row(i));
        return m;
    };

    const IndexConfig config{ds.metric, d, o.threads, Params::parse(o.build_spec)};
    auto index = make_index(o.index_type, config);
    if (!index->supports_deletes()) throw std::invalid_argument("churn: index '" + o.index_type + "' does not support deletes");
    std::vector<std::uint32_t> row_of_label(perm.begin(), perm.begin() + static_cast<std::ptrdiff_t>(initial));
    std::vector<label_t> live(initial);
    std::iota(live.begin(), live.end(), 0);
    std::vector<std::uint32_t> pool(perm.begin() + static_cast<std::ptrdiff_t>(initial), perm.end());
    index->build(gather(row_of_label));
    const Params search = Params::parse(o.search_spec);

    std::vector<ExperimentRow> rows;
    double update_s = 0, consolidate_s = 0;
    for (std::size_t round = 0; round <= o.rounds; ++round) {
        if (round > 0) {
            const std::size_t churn = static_cast<std::size_t>(static_cast<double>(live.size()) * o.churn_fraction);
            std::shuffle(live.begin(), live.end(), rng);
            std::vector<label_t> gone(live.end() - static_cast<std::ptrdiff_t>(churn), live.end());
            live.resize(live.size() - churn);
            for (const auto l : gone) pool.push_back(row_of_label[static_cast<std::size_t>(l)]);
            std::shuffle(pool.begin(), pool.end(), rng);
            std::vector<std::uint32_t> fresh(pool.end() - static_cast<std::ptrdiff_t>(churn), pool.end());
            pool.resize(pool.size() - churn);
            Timer t;
            index->remove(gone);
            const auto first = static_cast<label_t>(index->size());
            index->add(gather(fresh));
            update_s = t.seconds();
            for (std::size_t i = 0; i < fresh.size(); ++i) {
                row_of_label.push_back(fresh[i]);
                live.push_back(first + static_cast<label_t>(i));
            }
            consolidate_s = 0;
            if (o.consolidate_every > 0 && round % o.consolidate_every == 0) {
                Timer c;
                index->consolidate();
                consolidate_s = c.seconds();
            }
        }
        // Exact neighbors of the live set, in label space.
        std::vector<std::uint32_t> live_rows;
        for (const auto l : live) live_rows.push_back(row_of_label[static_cast<std::size_t>(l)]);
        const auto live_matrix = gather(live_rows);
        FlatIndex exact({ds.metric, d, o.threads, {}});
        exact.build(live_matrix);
        const auto truth = exact.search(ds.queries, o.k, {o.threads, {}});
        Matrix<std::int32_t> gt(nq, o.k), gt_local(nq, o.k);
        for (std::size_t i = 0; i < nq * o.k; ++i) {
            gt_local.data()[i] = static_cast<std::int32_t>(truth.labels[i]);
            gt.data()[i] = truth.labels[i] < 0 ? -1 : static_cast<std::int32_t>(live[static_cast<std::size_t>(truth.labels[i])]);
        }
        Timer t;
        const auto r = index->search(ds.queries, o.k, {o.threads, search});
        const double qps = static_cast<double>(nq) / t.seconds();
        double rebuild_recall = -1;
        if (o.compare_rebuild) {
            auto fresh_index = make_index(o.index_type, config);
            fresh_index->build(live_matrix);
            rebuild_recall = recall_at_k(fresh_index->search(ds.queries, o.k, {o.threads, search}), gt_local, o.k);
        }
        const auto st = index->stats();
        rows.push_back({{"dataset", ds.name}, {"index", o.index_type}, {"search", o.search_spec},
                        {"consolidate_every", std::to_string(o.consolidate_every)},
                        {"round", std::to_string(round)}, {"live", std::to_string(index->live_size())},
                        {"deleted_total", std::to_string(index->size() - index->live_size())},
                        {"churned", f(static_cast<double>(round) * o.churn_fraction, 2)},
                        {"recall@10", f(recall_at_k(r, gt, o.k))}, {"rebuild_recall@10", f(rebuild_recall)},
                        {"dist_per_query", f(static_cast<double>(r.distance_computations) / static_cast<double>(nq), 1)},
                        {"qps", f(qps, 1)}, {"update_s", f(update_s, 4)}, {"consolidate_s", f(consolidate_s, 4)},
                        {"reachable", st.contains("reachable") ? f(st.at("reachable")) : ""}});
    }
    return rows;
}

// ---- hybrid keyword + vector ----------------------------------------------------------------------

std::vector<ExperimentRow> run_hybrid_experiment(const fs::path& data_dir, const std::string& name, Dataset& ds,
                                                 const HybridOptions& o) {
    const auto ini = read_ini(data_dir / name / "dataset.ini");
    for (const char* key : {"docs", "text_queries", "qrels"})
        if (!ini.contains(key)) throw std::invalid_argument("hybrid: dataset '" + name + "' has no " + key + "= (see scripts/prepare_beir.py)");
    const std::size_t n = ds.base.rows(), nq = ds.queries.rows();
    std::vector<std::string> doc_ids, docs;
    {
        std::ifstream in(data_dir / name / ini.at("docs"));
        for (std::string line; std::getline(in, line) && doc_ids.size() < n;) {
            const auto cols = split_tabs(line);
            doc_ids.push_back(cols[0]);
            docs.push_back((cols.size() > 1 ? cols[1] : "") + " " + (cols.size() > 2 ? cols[2] : ""));
        }
    }
    std::vector<std::string> query_ids, queries;
    {
        std::ifstream in(data_dir / name / ini.at("text_queries"));
        for (std::string line; std::getline(in, line) && query_ids.size() < nq;) {
            const auto cols = split_tabs(line);
            query_ids.push_back(cols[0]);
            queries.push_back(cols.size() > 1 ? cols[1] : "");
        }
    }
    if (doc_ids.size() != n || query_ids.size() != nq) throw std::runtime_error("hybrid: text and vector files disagree");
    std::unordered_map<std::string, std::uint32_t> doc_index;
    for (std::uint32_t i = 0; i < doc_ids.size(); ++i) doc_index[doc_ids[i]] = i;
    std::unordered_map<std::string, std::unordered_map<std::uint32_t, int>> judged;
    std::size_t dropped = 0;
    {
        std::ifstream in(data_dir / name / ini.at("qrels"));
        for (std::string line; std::getline(in, line);) {
            const auto cols = split_tabs(line);
            if (cols.size() < 3) continue;
            const auto it = doc_index.find(cols[1]);
            if (it == doc_index.end()) {
                ++dropped;  // the document is outside the (capped) collection
                continue;
            }
            judged[cols[0]][it->second] = std::stoi(cols[2]);
        }
    }

    // Retrievers: BM25 and vector search, each returning `depth` candidates.
    Timer t;
    Bm25Index bm25;
    bm25.build(docs);
    const double bm25_build = t.seconds();
    t.reset();
    std::vector<std::vector<Ranked>> keyword(nq);
    for (std::size_t q = 0; q < nq; ++q) keyword[q] = bm25.search(queries[q], o.depth);
    const double bm25_ms = t.seconds() * 1e3 / static_cast<double>(nq);
    auto index = make_index(o.index_type, {ds.metric, ds.base.dim(), o.threads, Params::parse(o.build_spec)});
    index->build(ds.base);
    t.reset();
    const auto vr = index->search(ds.queries, o.depth, {1, Params::parse(o.search_spec)});
    const double vector_ms = t.seconds() * 1e3 / static_cast<double>(nq);
    std::vector<std::vector<Ranked>> semantic(nq);
    for (std::size_t q = 0; q < nq; ++q)
        for (std::size_t j = 0; j < o.depth; ++j)
            if (vr.labels_row(q)[j] >= 0)  // distances are "smaller is better": negate for a score
                semantic[q].push_back({static_cast<std::uint32_t>(vr.labels_row(q)[j]), -vr.distances_row(q)[j]});

    std::vector<ExperimentRow> rows;
    auto evaluate = [&](const std::string& method, double ms, auto&& rank) {
        double ndcg = 0, recall = 0, mrr = 0;
        std::size_t counted = 0;
        Timer fuse;
        for (std::size_t q = 0; q < nq; ++q) {
            const auto it = judged.find(query_ids[q]);
            if (it == judged.end()) continue;
            const auto ranking = rank(q);
            ndcg += ndcg_at_k(ranking, it->second, 10);
            recall += relevant_recall_at_k(ranking, it->second, 100);
            mrr += mrr_at_k(ranking, it->second, 10);
            ++counted;
        }
        const double fuse_ms = fuse.seconds() * 1e3 / static_cast<double>(nq);
        const double c = static_cast<double>(std::max<std::size_t>(1, counted));
        rows.push_back({{"dataset", name}, {"docs", std::to_string(n)}, {"queries", std::to_string(counted)},
                        {"method", method}, {"ndcg@10", f(ndcg / c)}, {"recall@100", f(recall / c)}, {"mrr@10", f(mrr / c)},
                        {"ms_per_query", f(ms + (method == "bm25" || method == "vector" ? 0 : fuse_ms), 3)},
                        {"index", o.index_type}, {"judgments_dropped", std::to_string(dropped)},
                        {"bm25_build_s", f(bm25_build, 3)}, {"vocabulary", std::to_string(bm25.vocabulary())}});
    };
    evaluate("bm25", bm25_ms, [&](std::size_t q) { return keyword[q]; });
    evaluate("vector", vector_ms, [&](std::size_t q) { return semantic[q]; });
    evaluate("rrf", bm25_ms + vector_ms, [&](std::size_t q) { return rrf_fuse({keyword[q], semantic[q]}, o.depth); });
    for (const double w : o.weights)
        evaluate("linear w=" + f(w, 1), bm25_ms + vector_ms,
                 [&](std::size_t q) { return linear_fuse(semantic[q], keyword[q], w, o.depth); });
    return rows;
}

// ---- write-ahead log durability cost -----------------------------------------------------------------

std::vector<ExperimentRow> run_wal_benchmark(const WalBenchOptions& o) {
    std::vector<ExperimentRow> rows;
    std::mt19937 rng(5);
    std::normal_distribution<float> normal;
    Matrix<float> vec(1, o.dim);
    for (std::size_t j = 0; j < o.dim; ++j) vec.row(0)[j] = normal(rng);
    if (fs::path(o.path).has_parent_path()) fs::create_directories(fs::path(o.path).parent_path());
    for (const auto& mode_name : o.modes) {
        const SyncMode mode = parse_sync_mode(mode_name);
        for (const std::size_t group : o.groups) {
            if (mode == SyncMode::None && group != o.groups.front()) continue;  // grouping is irrelevant without syncs
            fs::remove(o.path);
            std::vector<double> lat;
            Timer total;
            {
                WalWriter wal(o.path, mode, group);
                for (std::size_t i = 0; i < o.records; ++i) {
                    Timer one;
                    wal.append_insert(vec);
                    lat.push_back(one.seconds());
                }
            }
            const double secs = total.seconds();
            FlatIndex check({Metric::L2, o.dim, 1, {}});
            const auto replay = replay_wal(o.path, check);
            const auto st = latency_stats(lat);
            rows.push_back({{"mode", mode_name}, {"group", std::to_string(mode == SyncMode::None ? 0 : group)},
                            {"records", std::to_string(o.records)}, {"inserts_per_s", f(static_cast<double>(o.records) / secs, 0)},
                            {"p50_us", f(st.p50_ms * 1e3, 1)}, {"p99_us", f(st.p99_ms * 1e3, 1)},
                            {"max_us", f(st.max_ms * 1e3, 1)}, {"replayed", std::to_string(replay.inserted)},
                            {"torn_tail", replay.torn_tail ? "yes" : "no"}});
        }
    }
    fs::remove(o.path);
    return rows;
}

}  // namespace vs

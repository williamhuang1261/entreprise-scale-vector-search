#include "vs/text.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <unordered_set>

namespace vs {
namespace {

const std::unordered_set<std::string>& stopwords() {
    static const std::unordered_set<std::string> words = {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have", "in", "is", "it", "its",
        "of", "on", "or", "that", "the", "their", "there", "these", "this", "to", "was", "were", "which", "with", "we",
        "our", "not", "no", "can", "may", "been", "than", "into", "such", "also", "both", "between", "after", "during"};
    return words;
}

std::vector<Ranked> top_k(std::vector<Ranked> all, std::size_t k) {
    auto better = [](const Ranked& x, const Ranked& y) { return x.score > y.score || (x.score == y.score && x.doc < y.doc); };
    if (all.size() > k) {
        std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k), all.end(), better);
        all.resize(k);
    } else {
        std::sort(all.begin(), all.end(), better);
    }
    return all;
}

}  // namespace

std::vector<std::string> tokenize(std::string_view text) {
    std::vector<std::string> out;
    std::string cur;
    auto flush = [&] {
        if (cur.size() > 1 && !stopwords().contains(cur)) out.push_back(cur);
        cur.clear();
    };
    for (const char ch : text) {
        const auto c = static_cast<unsigned char>(ch);
        if (std::isalnum(c)) cur.push_back(static_cast<char>(std::tolower(c)));
        else flush();
    }
    flush();
    return out;
}

void Bm25Index::build(const std::vector<std::string>& docs) {
    vocab_.clear();
    postings_.clear();
    doc_length_.assign(docs.size(), 0);
    double total = 0;
    std::unordered_map<std::uint32_t, std::uint32_t> counts;
    for (std::uint32_t d = 0; d < docs.size(); ++d) {
        counts.clear();
        const auto tokens = tokenize(docs[d]);
        for (const auto& t : tokens) {
            auto [it, inserted] = vocab_.try_emplace(t, static_cast<std::uint32_t>(vocab_.size()));
            if (inserted) postings_.emplace_back();
            ++counts[it->second];
        }
        for (const auto& [term, tf] : counts) postings_[term].push_back({d, tf});
        doc_length_[d] = static_cast<float>(tokens.size());
        total += static_cast<double>(tokens.size());
    }
    avg_length_ = docs.empty() ? 0 : total / static_cast<double>(docs.size());
}

std::size_t Bm25Index::postings() const {
    std::size_t n = 0;
    for (const auto& p : postings_) n += p.size();
    return n;
}

std::vector<Ranked> Bm25Index::search(std::string_view query, std::size_t k) const {
    std::vector<float> score(doc_length_.size(), 0.0f);
    std::vector<std::uint32_t> touched;
    auto terms = tokenize(query);
    std::sort(terms.begin(), terms.end());
    terms.erase(std::unique(terms.begin(), terms.end()), terms.end());
    const double n = static_cast<double>(doc_length_.size());
    for (const auto& t : terms) {
        const auto it = vocab_.find(t);
        if (it == vocab_.end()) continue;
        const auto& list = postings_[it->second];
        const double df = static_cast<double>(list.size());
        const double idf = std::log(1.0 + (n - df + 0.5) / (df + 0.5));
        for (const Posting& p : list) {
            const double tf = p.tf;
            const double norm = k1_ * (1 - b_ + b_ * doc_length_[p.doc] / avg_length_);
            if (score[p.doc] == 0.0f) touched.push_back(p.doc);
            score[p.doc] += static_cast<float>(idf * tf * (k1_ + 1) / (tf + norm));
        }
    }
    std::vector<Ranked> all;
    all.reserve(touched.size());
    for (const auto d : touched) all.push_back({d, score[d]});
    return top_k(std::move(all), k);
}

std::vector<Ranked> rrf_fuse(const std::vector<std::vector<Ranked>>& rankings, std::size_t k, double c) {
    std::unordered_map<std::uint32_t, double> fused;
    for (const auto& ranking : rankings)
        for (std::size_t r = 0; r < ranking.size(); ++r) fused[ranking[r].doc] += 1.0 / (c + static_cast<double>(r + 1));
    std::vector<Ranked> all;
    all.reserve(fused.size());
    for (const auto& [d, s] : fused) all.push_back({d, static_cast<float>(s)});
    return top_k(std::move(all), k);
}

std::vector<Ranked> linear_fuse(const std::vector<Ranked>& a, const std::vector<Ranked>& b, double weight, std::size_t k) {
    auto normalized = [](const std::vector<Ranked>& r) {
        std::unordered_map<std::uint32_t, double> out;
        if (r.empty()) return out;
        double lo = r.front().score, hi = r.front().score;
        for (const auto& x : r) {
            lo = std::min<double>(lo, x.score);
            hi = std::max<double>(hi, x.score);
        }
        for (const auto& x : r) out[x.doc] = hi > lo ? (x.score - lo) / (hi - lo) : 1.0;
        return out;
    };
    const auto na = normalized(a), nb = normalized(b);
    std::unordered_map<std::uint32_t, double> fused;
    for (const auto& [d, s] : na) fused[d] += weight * s;
    for (const auto& [d, s] : nb) fused[d] += (1 - weight) * s;
    std::vector<Ranked> all;
    for (const auto& [d, s] : fused) all.push_back({d, static_cast<float>(s)});
    return top_k(std::move(all), k);
}

double ndcg_at_k(const std::vector<Ranked>& ranking, const std::unordered_map<std::uint32_t, int>& relevant, std::size_t k) {
    double dcg = 0;
    for (std::size_t i = 0; i < std::min(k, ranking.size()); ++i) {
        const auto it = relevant.find(ranking[i].doc);
        if (it != relevant.end() && it->second > 0) dcg += it->second / std::log2(static_cast<double>(i) + 2.0);
    }
    std::vector<int> gains;
    for (const auto& [d, g] : relevant)
        if (g > 0) gains.push_back(g);
    std::sort(gains.rbegin(), gains.rend());
    double ideal = 0;
    for (std::size_t i = 0; i < std::min(k, gains.size()); ++i) ideal += gains[i] / std::log2(static_cast<double>(i) + 2.0);
    return ideal > 0 ? dcg / ideal : 0;
}

double relevant_recall_at_k(const std::vector<Ranked>& ranking, const std::unordered_map<std::uint32_t, int>& relevant,
                            std::size_t k) {
    std::size_t total = 0, found = 0;
    for (const auto& [d, g] : relevant) total += g > 0;
    for (std::size_t i = 0; i < std::min(k, ranking.size()); ++i) {
        const auto it = relevant.find(ranking[i].doc);
        found += it != relevant.end() && it->second > 0;
    }
    return total ? static_cast<double>(found) / static_cast<double>(total) : 0;
}

double mrr_at_k(const std::vector<Ranked>& ranking, const std::unordered_map<std::uint32_t, int>& relevant, std::size_t k) {
    for (std::size_t i = 0; i < std::min(k, ranking.size()); ++i) {
        const auto it = relevant.find(ranking[i].doc);
        if (it != relevant.end() && it->second > 0) return 1.0 / static_cast<double>(i + 1);
    }
    return 0;
}

}  // namespace vs

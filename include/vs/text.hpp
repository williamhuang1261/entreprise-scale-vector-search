#pragma once

// Keyword search (BM25) and hybrid fusion with vector search, plus graded-relevance metrics.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace vs {

/// Lowercase ASCII words and numbers; punctuation separates tokens. Common English stopwords
/// and single characters are dropped. No stemming: "vegetables" and "veggies" stay different,
/// which is exactly the gap vector search closes.
std::vector<std::string> tokenize(std::string_view text);

struct Ranked {
    std::uint32_t doc;
    float score;  ///< higher is better
};

/// Okapi BM25 over an inverted index (Lucene's idf: log(1 + (N - df + 0.5) / (df + 0.5))).
class Bm25Index {
public:
    explicit Bm25Index(double k1 = 1.2, double b = 0.75) : k1_(k1), b_(b) {}
    void build(const std::vector<std::string>& docs);
    std::vector<Ranked> search(std::string_view query, std::size_t k) const;
    std::size_t size() const { return doc_length_.size(); }
    std::size_t vocabulary() const { return vocab_.size(); }
    std::size_t postings() const;

private:
    struct Posting {
        std::uint32_t doc;
        std::uint32_t tf;
    };
    double k1_, b_, avg_length_ = 0;
    std::unordered_map<std::string, std::uint32_t> vocab_;
    std::vector<std::vector<Posting>> postings_;
    std::vector<float> doc_length_;
};

/// Reciprocal rank fusion: score(d) = sum over rankings of 1 / (c + rank(d)), rank from 1.
std::vector<Ranked> rrf_fuse(const std::vector<std::vector<Ranked>>& rankings, std::size_t k, double c = 60);
/// Weighted sum of min-max normalized scores: weight * a + (1 - weight) * b.
std::vector<Ranked> linear_fuse(const std::vector<Ranked>& a, const std::vector<Ranked>& b, double weight, std::size_t k);

/// nDCG@k with graded relevance (gain = relevance), ideal ranking from the judgments.
double ndcg_at_k(const std::vector<Ranked>& ranking, const std::unordered_map<std::uint32_t, int>& relevant, std::size_t k);
/// Fraction of the relevant documents found in the top k.
double relevant_recall_at_k(const std::vector<Ranked>& ranking, const std::unordered_map<std::uint32_t, int>& relevant,
                            std::size_t k);
/// Reciprocal rank of the first relevant document within the top k (0 if none).
double mrr_at_k(const std::vector<Ranked>& ranking, const std::unordered_map<std::uint32_t, int>& relevant, std::size_t k);

}  // namespace vs

#include "vs/flat_index.hpp"

#include "vs/parallel.hpp"
#include "vs/topk.hpp"

namespace vs {

FlatIndex::FlatIndex(IndexConfig config) : Index(std::move(config)) {
    config_.params.require_all_used("flat build");
}

void FlatIndex::build(MatrixView<float> base) {
    data_ = Matrix<float>();
    add(base);
}

void FlatIndex::add(MatrixView<float> vectors) {
    if (vectors.rows == 0) return;
    check_dim(vectors.dim, "flat add");
    const std::size_t first = data_.rows();
    data_.append(vectors);
    if (metric() == Metric::Cosine) {
        for (std::size_t i = first; i < data_.rows(); ++i) normalize(data_.row(i), dim());
    }
}

SearchResult FlatIndex::search(MatrixView<float> queries, std::size_t k, const SearchParams& params) const {
    params.params.require_all_used("flat search");
    check_dim(queries.dim, "flat search");
    SearchResult result(queries.rows, k);
    if (k == 0 || queries.rows == 0) return result;

    const std::size_t d = dim();
    const std::size_t n = data_.rows();
    const Metric m = metric();
    parallel_for(queries.rows, params.threads, [&](std::size_t q) {
        const float* query = queries.row(q);
        std::vector<float> normalized;
        if (m == Metric::Cosine) {
            normalized.assign(query, query + d);
            normalize(normalized.data(), d);
            query = normalized.data();
        }
        TopK top(k);
        for (std::size_t i = 0; i < n; ++i) top.push(distance(m, query, data_.row(i), d), static_cast<label_t>(i));
        top.write_sorted(result.distances_row(q), result.labels_row(q));
    });
    return result;
}

void FlatIndex::save_payload(BinaryWriter& out) const {
    out.pod(static_cast<std::uint64_t>(data_.rows()));
    out.array(data_.data(), data_.rows() * data_.dim());
}

void FlatIndex::load_payload(BinaryReader& in) {
    const auto rows = static_cast<std::size_t>(in.pod<std::uint64_t>());
    Matrix<float> data(rows, dim());
    in.array(data.data(), rows * dim());
    data_ = std::move(data);
}

}  // namespace vs

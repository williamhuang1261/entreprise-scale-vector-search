#include "vs/quant_index.hpp"

#include <algorithm>
#include <atomic>
#include <random>
#include <stdexcept>

#include "vs/kernels.hpp"
#include "vs/parallel.hpp"
#include "vs/system.hpp"
#include "vs/topk.hpp"

namespace vs {
namespace {

/// A random sample of up to `count` rows (all rows if fewer).
Matrix<float> sample_rows(MatrixView<float> x, std::size_t count, std::uint64_t seed) {
    if (count >= x.rows) return Matrix<float>(x.rows, x.dim, std::vector<float>(x.data, x.data + x.rows * x.dim));
    std::mt19937_64 rng(seed);
    std::vector<std::size_t> idx(x.rows);
    for (std::size_t i = 0; i < x.rows; ++i) idx[i] = i;
    for (std::size_t i = 0; i < count; ++i) std::swap(idx[i], idx[std::uniform_int_distribution<std::size_t>(i, x.rows - 1)(rng)]);
    idx.resize(count);
    std::sort(idx.begin(), idx.end());
    Matrix<float> out(count, x.dim);
    for (std::size_t i = 0; i < count; ++i) std::copy_n(x.row(idx[i]), x.dim, out.row(i));
    return out;
}

}  // namespace

QuantIndex::QuantIndex(IndexConfig config) : Index(std::move(config)) {
    if (metric() == Metric::InnerProduct) throw std::invalid_argument("quant: inner product is not supported (use l2 or cosine)");
    const Params& p = config_.params;
    kind_ = p.get_string("q", "pq");
    train_size_ = p.get_size("train_size", 65536);
    keep_raw_ = p.get_int("keep_raw", 1) != 0;
    quantizer_ = make_quantizer(kind_, dim(), p);
    p.require_all_used("quant build");
}

QuantIndex::~QuantIndex() = default;

bool QuantIndex::fastscan() const {
    const auto* pq = dynamic_cast<const ProductQuantizer*>(quantizer_.get());
    return pq != nullptr && pq->nbits() == 4;
}

std::size_t QuantIndex::memory_bytes() const { return codes_.size() + blocks_.size() + raw_.bytes(); }

std::map<std::string, double> QuantIndex::stats() const {
    const double cs = static_cast<double>(quantizer_->code_size());
    return {{"code_bytes", cs},
            {"compression", static_cast<double>(dim() * sizeof(float)) / cs},
            {"keep_raw", keep_raw_ ? 1.0 : 0.0},
            {"train_s", train_seconds_}};
}

void QuantIndex::build(MatrixView<float> base) {
    build_owned(Matrix<float>(base.rows, base.dim, std::vector<float>(base.data, base.data + base.rows * base.dim)));
}

void QuantIndex::build_owned(Matrix<float>&& base_in) {
    Matrix<float> base = std::move(base_in);
    check_dim(base.dim(), "quant build");
    if (metric() == Metric::Cosine) normalize_rows(base);
    Timer t;
    const auto sample = sample_rows(base, train_size_, 99);
    quantizer_->train(sample, config_.threads);
    train_seconds_ = t.seconds();
    n_ = 0;
    codes_.clear();
    blocks_.clear();
    raw_ = Matrix<float>();
    append_codes(base);
    if (keep_raw_) raw_ = std::move(base);
}

void QuantIndex::add(MatrixView<float> vectors) {
    if (vectors.rows == 0) return;
    check_dim(vectors.dim, "quant add");
    if (n_ == 0 && codes_.empty() && blocks_.empty() && train_seconds_ == 0) return build(vectors);
    Matrix<float> copy(vectors.rows, vectors.dim, std::vector<float>(vectors.data, vectors.data + vectors.rows * vectors.dim));
    if (metric() == Metric::Cosine) normalize_rows(copy);
    append_codes(copy);
    if (keep_raw_) raw_.append(copy);
}

void QuantIndex::append_codes(MatrixView<float> x) {
    const std::size_t cs = quantizer_->code_size(), first = n_;
    std::vector<std::uint8_t> codes(x.rows * cs);
    quantizer_->encode(x, codes.data(), config_.threads);
    n_ += x.rows;
    if (!fastscan()) {
        codes_.insert(codes_.end(), codes.begin(), codes.end());
        return;
    }
    const auto& pq = static_cast<const ProductQuantizer&>(*quantizer_);
    blocks_.resize(fastscan::blocks_for(n_) * fastscan::block_bytes(pq.m()), 0);
    std::vector<std::uint8_t> nibbles(pq.m());
    for (std::size_t i = 0; i < x.rows; ++i) {
        for (std::size_t j = 0; j < pq.m(); ++j) nibbles[j] = pq.subcode(codes.data() + i * cs, j);
        fastscan::put(blocks_.data(), pq.m(), first + i, nibbles.data());
    }
}

SearchResult QuantIndex::search(MatrixView<float> queries, std::size_t k, const SearchParams& sp) const {
    const std::size_t rerank = sp.params.get_size("rerank", 0);
    sp.params.require_all_used("quant search");
    check_dim(queries.dim, "quant search");
    if (rerank > 0 && !keep_raw_) throw std::invalid_argument("quant search: rerank needs keep_raw=1");
    SearchResult result(queries.rows, k);
    if (k == 0 || queries.rows == 0 || n_ == 0) return result;

    const std::size_t d = dim(), cs = quantizer_->code_size();
    const std::size_t pool = rerank > 0 ? std::min(n_, rerank * k) : k;
    const bool cosine = metric() == Metric::Cosine;
    std::atomic<std::uint64_t> ndis{0};
    parallel_chunks(queries.rows, sp.threads, 4, [&](std::size_t begin, std::size_t end) {
        TopKBuffer candidates(pool);
        std::vector<float> qn(d), dist(1024), cand_d(pool);
        std::vector<label_t> cand_l(pool);
        std::vector<std::uint16_t> acc;
        std::uint64_t local = 0;
        for (std::size_t qi = begin; qi < end; ++qi) {
            std::copy_n(queries.row(qi), d, qn.begin());
            if (cosine) normalize(qn.data(), d);
            if (fastscan()) {
                const auto& pq = static_cast<const ProductQuantizer&>(*quantizer_);
                std::vector<float> table(pq.m() * 16);
                std::vector<std::uint8_t> lut(pq.m() * 16);
                pq.compute_table(qn.data(), table.data());
                float bias, scale;
                fastscan::quantize_table(table.data(), pq.m(), lut.data(), bias, scale);
                const std::size_t nblocks = fastscan::blocks_for(n_);
                acc.resize(nblocks * 32);
                fastscan::scan(blocks_.data(), nblocks, pq.m(), lut.data(), acc.data());
                for (std::size_t i = 0; i < n_; ++i) candidates.push(bias + scale * static_cast<float>(acc[i]), static_cast<label_t>(i));
            } else {
                const auto scorer = quantizer_->scorer(qn.data());
                for (std::size_t b = 0; b < n_; b += dist.size()) {
                    const std::size_t m = std::min(dist.size(), n_ - b);
                    scorer->distances(codes_.data() + b * cs, m, dist.data());
                    for (std::size_t i = 0; i < m; ++i) candidates.push(dist[i], static_cast<label_t>(b + i));
                }
            }
            local += n_;
            candidates.write_sorted(cand_d.data(), cand_l.data());
            float* out_d = result.distances_row(qi);
            label_t* out_l = result.labels_row(qi);
            if (rerank == 0) {
                std::copy_n(cand_d.data(), k, out_d);
                std::copy_n(cand_l.data(), k, out_l);
                continue;
            }
            TopK exact(k);
            for (std::size_t c = 0; c < pool && cand_l[c] >= 0; ++c) {
                exact.push(kernels::distance<kBestKernel, true>(qn.data(), raw_.row(static_cast<std::size_t>(cand_l[c])), d), cand_l[c]);
                ++local;
            }
            exact.write_sorted(out_d, out_l);
            if (cosine)
                for (std::size_t j = 0; j < k; ++j)
                    if (out_l[j] >= 0) out_d[j] = out_d[j] / 2 - 1;  // report -cos like the other indexes
        }
        ndis += local;
    });
    result.distance_computations = ndis.load();
    return result;
}

void QuantIndex::save_payload(BinaryWriter& out) const {
    quantizer_->save(out);
    out.pod(static_cast<std::uint64_t>(n_));
    out.pod(static_cast<std::uint64_t>(codes_.size()));
    out.array(codes_.data(), codes_.size());
    out.pod(static_cast<std::uint64_t>(blocks_.size()));
    out.array(blocks_.data(), blocks_.size());
    out.pod(static_cast<std::uint64_t>(raw_.rows()));
    out.array(raw_.data(), raw_.rows() * raw_.dim());
    out.pod(train_seconds_);
}

void QuantIndex::load_payload(BinaryReader& in) {
    quantizer_->load(in);
    n_ = static_cast<std::size_t>(in.pod<std::uint64_t>());
    codes_.resize(static_cast<std::size_t>(in.pod<std::uint64_t>()));
    in.array(codes_.data(), codes_.size());
    blocks_.resize(static_cast<std::size_t>(in.pod<std::uint64_t>()));
    in.array(blocks_.data(), blocks_.size());
    const auto raw_rows = static_cast<std::size_t>(in.pod<std::uint64_t>());
    raw_ = Matrix<float>(raw_rows, raw_rows ? dim() : 0);
    in.array(raw_.data(), raw_rows * dim());
    train_seconds_ = in.pod<double>();
}

}  // namespace vs

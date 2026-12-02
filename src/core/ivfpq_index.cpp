#include "vs/ivfpq_index.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

#include "search_common.hpp"
#include "vs/disk.hpp"
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <unistd.h>
#include "vs/kmeans.hpp"
#include "vs/parallel.hpp"
#include "vs/system.hpp"
#include "vs/topk.hpp"

namespace vs {

IvfPqIndex::IvfPqIndex(IndexConfig config) : Index(std::move(config)) {
    if (metric() == Metric::InnerProduct) throw std::invalid_argument("ivfpq: inner product is not supported (use l2 or cosine)");
    const Params& p = config_.params;
    nlist_param_ = p.get_size("nlist", 0);
    m_ = p.get_size("M", 16);
    nbits_ = p.get_size("nbits", 8);
    train_size_ = p.get_size("train_size", 0);
    iterations_ = p.get_size("iterations", 20);
    pq_iterations_ = p.get_size("pq_iterations", 25);
    keep_raw_ = p.get_int("keep_raw", 0) != 0;
    precompute_mb_ = p.get_size("precompute_mb", 256);
    const auto raw = p.get_string("raw", "memory");
    if (raw != "memory" && raw != "disk") throw std::invalid_argument("ivfpq: raw must be memory or disk");
    raw_disk_ = raw == "disk";
    raw_path_ = p.get_string("raw_file", "");
    seed_ = static_cast<std::uint64_t>(p.get_int("seed", 1234));
    p.require_all_used("ivfpq build");
    pq_ = std::make_unique<ProductQuantizer>(dim(), m_, nbits_, pq_iterations_, seed_);  // validates M, nbits
}

IvfPqIndex::~IvfPqIndex() {
    if (raw_fd_ >= 0) ::close(raw_fd_);
    raw_file_.close();
    if (raw_temporary_ && !raw_path_.empty()) std::filesystem::remove(raw_path_);
}

std::size_t IvfPqIndex::memory_bytes() const {
    std::size_t bytes = centroids_.bytes() + precomputed_.size() * sizeof(float) + raw_.bytes() +
                        m_ * pq_->ksub() * pq_->dsub() * sizeof(float);
    for (const auto& l : lists_) bytes += l.codes.size() + l.ids.size() * sizeof(std::uint32_t);
    return bytes;
}

std::map<std::string, double> IvfPqIndex::stats() const {
    std::map<std::string, double> s{{"nlist", static_cast<double>(nlist_)},
                                    {"precomputed", precomputed_.empty() ? 0.0 : 1.0},
                                    {"code_bytes", static_cast<double>(pq_->code_size())},
                                    {"bytes_per_vector", n_ ? static_cast<double>(memory_bytes()) / static_cast<double>(n_) : 0},
                                    {"train_s", train_seconds_}};
    double sum = 0, sum_sq = 0;
    for (const auto& l : lists_) {
        const auto len = static_cast<double>(l.ids.size());
        sum += len;
        sum_sq += len * len;
    }
    if (sum > 0) s["imbalance"] = sum_sq * static_cast<double>(nlist_) / (sum * sum);
    return s;
}

void IvfPqIndex::normalize_copy(MatrixView<float> x, Matrix<float>& out) const {
    out = Matrix<float>(x.rows, x.dim, std::vector<float>(x.data, x.data + x.rows * x.dim));
    if (metric() == Metric::Cosine) normalize_rows(out);
}

void IvfPqIndex::train(MatrixView<float> sample_in) {
    check_dim(sample_in.dim, "ivfpq train");
    Timer t;
    Matrix<float> sample;
    normalize_copy(sample_in, sample);
    nlist_ = nlist_param_ ? nlist_param_
                          : std::max<std::size_t>(1, static_cast<std::size_t>(std::lround(std::sqrt(static_cast<double>(sample.rows())))));
    if (sample.rows() < nlist_) throw std::invalid_argument("ivfpq: training sample smaller than nlist");

    KMeansOptions o;
    o.k = nlist_;
    o.iterations = iterations_;
    o.max_points = train_size_ ? train_size_ : std::max<std::size_t>(64 * nlist_, 65536);
    o.spherical = metric() == Metric::Cosine;
    o.seed = seed_;
    o.threads = config_.threads;
    centroids_ = kmeans(sample, o).centroids;
    coarse_ = std::make_unique<FlatIndex>(IndexConfig{Metric::L2, dim(), config_.threads, {}});
    coarse_->build(centroids_);

    // PQ on residuals of (a sample of) the training data.
    const std::size_t pq_rows = std::min(sample.rows(), train_size_ ? train_size_ : std::max<std::size_t>(65536, 64 * nlist_));
    Matrix<float> residuals(pq_rows, dim());
    std::vector<std::uint32_t> assign;
    assign_nearest(sample.view().slice(0, pq_rows), centroids_, config_.threads, assign);
    for (std::size_t r = 0; r < pq_rows; ++r)
        for (std::size_t j = 0; j < dim(); ++j) residuals.row(r)[j] = sample.row(r)[j] - centroids_.row(assign[r])[j];
    pq_->train(residuals, config_.threads);
    std::vector<std::uint32_t> all_assign;
    assign_nearest(sample, centroids_, config_.threads, all_assign);
    shares_.assign(nlist_, 0.0);
    for (auto a : all_assign) shares_[a] += 1.0 / static_cast<double>(all_assign.size());
    finish_training();
    if (raw_disk_ && keep_raw_) {  // start a fresh vector file, written without filling the file cache
        if (raw_fd_ >= 0) ::close(raw_fd_);
        raw_file_.close();
        if (raw_path_.empty() || raw_temporary_) {
            if (raw_temporary_ && !raw_path_.empty()) std::filesystem::remove(raw_path_);
            std::random_device rd;
            raw_path_ = (std::filesystem::temp_directory_path() / ("vsearch-ivfpq-raw-" + std::to_string(rd()) + ".bin")).string();
            raw_temporary_ = true;
        }
        raw_fd_ = ::open(raw_path_.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (raw_fd_ < 0) throw std::runtime_error("ivfpq: cannot create '" + raw_path_ + "'");
#if defined(__APPLE__)
        ::fcntl(raw_fd_, F_NOCACHE, 1);
#endif
    }
    train_seconds_ = t.seconds();
}

/// |q - c - y|^2 = |q - c|^2 + (|y|^2 + 2 <c, y>) - 2 <q, y>: the middle term depends only on
/// the list and the code, so it is precomputed; per query only <q, y> is needed once.
void IvfPqIndex::finish_training() {
    const std::size_t ks = pq_->ksub(), ds = pq_->dsub();
    lists_.assign(nlist_, {});
    n_ = 0;
    raw_ = Matrix<float>();
    precomputed_.clear();

    if (nlist_ * m_ * ks * sizeof(float) > precompute_mb_ * (std::size_t{1} << 20)) return;  // computed per list at search time
    precomputed_.assign(nlist_ * m_ * ks, 0.0f);
    parallel_for(nlist_, config_.threads, [&](std::size_t l) {
        for (std::size_t j = 0; j < m_; ++j) {
            const float* cj = centroids_.row(l) + j * ds;
            for (std::size_t c = 0; c < ks; ++c) {
                const float* y = pq_->centroids(j) + c * ds;
                float yy = 0, cy = 0;
                for (std::size_t t = 0; t < ds; ++t) {
                    yy += y[t] * y[t];
                    cy += cj[t] * y[t];
                }
                precomputed_[(l * m_ + j) * ks + c] = yy + 2 * cy;
            }
        }
    }, 16);
}

void IvfPqIndex::reserve(std::size_t total_rows) {
    // Size each list for its expected share (+10%), so streaming adds do not double buffers.
    if (shares_.size() != nlist_) return;
    for (std::size_t l = 0; l < nlist_; ++l) {
        const auto expect = static_cast<std::size_t>(shares_[l] * static_cast<double>(total_rows) * 1.1) + 64;
        lists_[l].ids.reserve(expect);
        lists_[l].codes.reserve(nbits_ == 8 ? expect * pq_->code_size() : fastscan::blocks_for(expect) * fastscan::block_bytes(m_));
    }
}

void IvfPqIndex::build(MatrixView<float> base) {
    Matrix<float> copy(base.rows, base.dim, std::vector<float>(base.data, base.data + base.rows * base.dim));
    build_owned(std::move(copy));
}

void IvfPqIndex::build_owned(Matrix<float>&& base_in) {
    Matrix<float> base = std::move(base_in);
    check_dim(base.dim(), "ivfpq build");
    // Train on a random sample (the data may be sorted), then add everything.
    const std::size_t want = std::min(base.rows(), train_size_ ? train_size_ : std::max<std::size_t>(65536, 64 * (nlist_param_ ? nlist_param_ : 1)));
    std::vector<std::size_t> idx(base.rows());
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937_64 rng(seed_);
    for (std::size_t i = 0; i < want; ++i) std::swap(idx[i], idx[std::uniform_int_distribution<std::size_t>(i, idx.size() - 1)(rng)]);
    Matrix<float> sample(want, base.dim());
    for (std::size_t i = 0; i < want; ++i) std::copy_n(base.row(idx[i]), base.dim(), sample.row(i));
    if (nlist_param_ == 0) nlist_param_ = std::max<std::size_t>(1, static_cast<std::size_t>(std::lround(std::sqrt(static_cast<double>(base.rows())))));
    train(sample);
    add(base);
}

void IvfPqIndex::add(MatrixView<float> vectors) {
    if (vectors.rows == 0) return;
    check_dim(vectors.dim, "ivfpq add");
    if (nlist_ == 0) throw std::invalid_argument("ivfpq: train() before add()");
    if (n_ + vectors.rows >= 0xffffffffull) throw std::invalid_argument("ivfpq: more than 4G vectors");
    Matrix<float> x;
    normalize_copy(vectors, x);
    std::vector<std::uint32_t> assign;
    assign_nearest(x, centroids_, config_.threads, assign);
    const std::size_t d = dim();
    parallel_chunks(x.rows(), config_.threads, 4096, [&](std::size_t b, std::size_t e) {
        for (std::size_t r = b; r < e; ++r)
            for (std::size_t j = 0; j < d; ++j) x.row(r)[j] -= centroids_.row(assign[r])[j];
    });
    const std::size_t cs = pq_->code_size();
    std::vector<std::uint8_t> codes(x.rows() * cs);
    pq_->encode(x, codes.data(), config_.threads);

    std::vector<std::uint8_t> nibbles(m_);
    for (std::size_t r = 0; r < x.rows(); ++r) {
        List& list = lists_[assign[r]];
        const std::size_t pos = list.ids.size();
        list.ids.push_back(static_cast<std::uint32_t>(n_ + r));
        if (nbits_ == 8) {
            list.codes.insert(list.codes.end(), codes.data() + r * cs, codes.data() + (r + 1) * cs);
        } else {
            list.codes.resize(fastscan::blocks_for(pos + 1) * fastscan::block_bytes(m_), 0);
            for (std::size_t j = 0; j < m_; ++j) nibbles[j] = pq_->subcode(codes.data() + r * cs, j);
            fastscan::put(list.codes.data(), m_, pos, nibbles.data());
        }
    }
    if (keep_raw_) {
        Matrix<float> raw;
        normalize_copy(vectors, raw);
        if (raw_disk_) {
            const std::size_t bytes = raw.rows() * raw.dim() * sizeof(float);
            if (::write(raw_fd_, raw.data(), bytes) != static_cast<ssize_t>(bytes)) throw std::runtime_error("ivfpq: write failed");
        } else {
            raw_.append(raw);
        }
    }
    n_ += x.rows();
}

SearchResult IvfPqIndex::search(MatrixView<float> queries, std::size_t k, const SearchParams& sp) const {
    const std::size_t nprobe = std::min(sp.params.get_size("nprobe", 8), std::max<std::size_t>(1, nlist_));
    const std::size_t rerank = sp.params.get_size("rerank", 0);
    const std::string io = raw_disk_ ? sp.params.get_string("io", "parallel") : "memory";
    const std::string cache = raw_disk_ ? sp.params.get_string("cache", "nocache") : "os";
    sp.params.require_all_used("ivfpq search");
    if (raw_disk_ && io != "parallel" && io != "pool" && io != "sync") throw std::invalid_argument("ivfpq: io must be parallel, pool or sync");
    if (raw_disk_ && cache != "nocache" && cache != "os") throw std::invalid_argument("ivfpq: cache must be nocache or os");
    if (raw_disk_ && keep_raw_) {
        std::lock_guard lock(raw_mutex_);
        if (!raw_file_.is_open() || raw_file_.size() != static_cast<std::uint64_t>(n_) * dim() * sizeof(float)) {
            if (raw_fd_ >= 0) ::fsync(raw_fd_);
            raw_file_.open(raw_path_);
        }
        raw_file_.set_bypass_cache(cache == "nocache");
    }
    const std::uint64_t reads_before = raw_file_.reads(), bytes_before = raw_file_.bytes_read();
    check_dim(queries.dim, "ivfpq search");
    if (rerank > 0 && !keep_raw_) throw std::invalid_argument("ivfpq search: rerank needs keep_raw=1");
    SearchResult result(queries.rows, k);
    if (k == 0 || queries.rows == 0 || n_ == 0) return result;

    Matrix<float> q;
    normalize_copy(queries, q);
    const auto probes = coarse_->search(q, nprobe, {sp.threads, Params::parse(
        q.rows() >= 16 && detail::have_gemm() ? "strategy=gemm,topk=buffer" : "strategy=query")});

    const std::size_t d = dim(), ks = pq_->ksub(), ds = pq_->dsub(), cs = pq_->code_size();
    const std::size_t pool = rerank > 0 ? rerank * k : k;
    const bool cosine = metric() == Metric::Cosine;
    std::atomic<std::uint64_t> ndis{0}, rounds{0};
    parallel_chunks(q.rows(), sp.threads, 2, [&](std::size_t begin, std::size_t end) {
        TopKBuffer candidates(pool);
        std::vector<float> qy(m_ * ks), table(m_ * ks), cand_d(pool), dist;
        std::vector<label_t> cand_l(pool);
        std::vector<std::uint8_t> lut(m_ * 16);
        std::vector<std::uint16_t> acc;
        std::vector<float> residual(d);
        std::vector<BlockFile::Request> requests;
        std::vector<std::uint64_t> offsets;
        std::vector<std::vector<std::uint8_t>> buffers;
        std::uint64_t local = 0, local_rounds = 0;
        for (std::size_t qi = begin; qi < end; ++qi) {
            const float* query = q.row(qi);
            if (!precomputed_.empty())
            for (std::size_t j = 0; j < m_; ++j)  // <q_j, y_jc>, once per query
                for (std::size_t c = 0; c < ks; ++c)
                    qy[j * ks + c] = kernels::dot_scalar(query + j * ds, pq_->centroids(j) + c * ds, ds);
            for (std::size_t p = 0; p < nprobe; ++p) {
                const label_t l = probes.labels_row(qi)[p];
                if (l < 0) continue;
                const List& list = lists_[static_cast<std::size_t>(l)];
                const std::size_t len = list.ids.size();
                if (len == 0) continue;
                float base_dist = probes.distances_row(qi)[p];  // |q - c|^2
                if (!precomputed_.empty()) {
                    const float* pre = precomputed_.data() + static_cast<std::size_t>(l) * m_ * ks;
                    for (std::size_t t = 0; t < m_ * ks; ++t) table[t] = pre[t] - 2 * qy[t];
                } else {  // direct table on the residual q - c
                    for (std::size_t t = 0; t < d; ++t) residual[t] = query[t] - centroids_.row(static_cast<std::size_t>(l))[t];
                    pq_->compute_table(residual.data(), table.data());
                    base_dist = 0;
                }
                if (nbits_ == 8) {
                    dist.resize(len);
                    const float* tb = table.data();
                    for (std::size_t i = 0; i < len; ++i) {
                        const std::uint8_t* c = list.codes.data() + i * cs;
                        float s0 = base_dist, s1 = 0;
                        std::size_t j = 0;
                        for (; j + 2 <= m_; j += 2) {
                            s0 += tb[j * 256 + c[j]];
                            s1 += tb[(j + 1) * 256 + c[j + 1]];
                        }
                        if (j < m_) s0 += tb[j * 256 + c[j]];
                        candidates.push(s0 + s1, list.ids[i]);
                    }
                } else {
                    float bias, scale;
                    fastscan::quantize_table(table.data(), m_, lut.data(), bias, scale);
                    const std::size_t nblocks = fastscan::blocks_for(len);
                    acc.resize(nblocks * 32);
                    fastscan::scan(list.codes.data(), nblocks, m_, lut.data(), acc.data());
                    for (std::size_t i = 0; i < len; ++i)
                        candidates.push(base_dist + bias + scale * static_cast<float>(acc[i]), list.ids[i]);
                }
                local += len;
            }
            candidates.write_sorted(cand_d.data(), cand_l.data());
            float* out_d = result.distances_row(qi);
            label_t* out_l = result.labels_row(qi);
            if (rerank == 0) {
                std::copy_n(cand_d.data(), k, out_d);
                std::copy_n(cand_l.data(), k, out_l);
            } else if (!raw_disk_) {
                TopK exact(k);
                for (std::size_t c = 0; c < pool && cand_l[c] >= 0; ++c) {
                    exact.push(kernels::distance<kBestKernel, true>(query, raw_.row(static_cast<std::size_t>(cand_l[c])), d), cand_l[c]);
                    ++local;
                }
                exact.write_sorted(out_d, out_l);
            } else {
                // Read the 4 KB sectors holding the candidates (one batch), then rank exactly.
                const std::size_t row_bytes = d * sizeof(float), sector = 4096;
                const std::size_t span = ((row_bytes + sector - 1) / sector + 1) * sector;  // a row may straddle sectors
                requests.clear();
                offsets.clear();
                std::size_t used = 0;
                for (std::size_t c = 0; c < pool && cand_l[c] >= 0; ++c) {
                    const std::uint64_t start = static_cast<std::uint64_t>(cand_l[c]) * row_bytes;
                    const std::uint64_t aligned = start / sector * sector;
                    const std::uint64_t stop = std::min<std::uint64_t>(raw_file_.size(), (start + row_bytes + sector - 1) / sector * sector);
                    if (used == buffers.size()) buffers.emplace_back(span);
                    requests.push_back({aligned, static_cast<std::size_t>(stop - aligned), buffers[used].data()});
                    offsets.push_back(start - aligned);
                    ++used;
                }
                if (io == "pool") raw_file_.read_batch_pool(requests.data(), requests.size());
                else raw_file_.read_batch(requests.data(), requests.size(), io == "parallel");
                if (!requests.empty()) ++local_rounds;
                TopK exact(k);
                for (std::size_t c = 0; c < requests.size(); ++c) {
                    const auto* vec = reinterpret_cast<const float*>(static_cast<const std::uint8_t*>(requests[c].dst) + offsets[c]);
                    exact.push(kernels::distance<kBestKernel, true>(query, vec, d), cand_l[c]);
                    ++local;
                }
                exact.write_sorted(out_d, out_l);
            }
            if (cosine)
                for (std::size_t j = 0; j < k; ++j)
                    if (out_l[j] >= 0) out_d[j] = out_d[j] / 2 - 1;
        }
        ndis += local;
        rounds += local_rounds;
    });
    result.distance_computations = ndis.load() + static_cast<std::uint64_t>(q.rows()) * nlist_;
    result.io_reads = raw_file_.reads() - reads_before;
    result.io_bytes = raw_file_.bytes_read() - bytes_before;
    result.io_rounds = rounds.load();
    return result;
}

void IvfPqIndex::save_payload(BinaryWriter& out) const {
    out.pod(static_cast<std::uint64_t>(nlist_));
    out.pod(static_cast<std::uint64_t>(n_));
    out.array(centroids_.data(), nlist_ * dim());
    pq_->save(out);
    for (const auto& l : lists_) {
        out.pod(static_cast<std::uint64_t>(l.ids.size()));
        out.array(l.ids.data(), l.ids.size());
        out.pod(static_cast<std::uint64_t>(l.codes.size()));
        out.array(l.codes.data(), l.codes.size());
    }
    out.pod(static_cast<std::uint64_t>(raw_.rows()));
    out.array(raw_.data(), raw_.rows() * dim());
    out.pod(train_seconds_);
    out.string(raw_disk_ ? std::filesystem::absolute(raw_path_).string() : std::string());
    if (raw_disk_ && raw_fd_ >= 0) ::fsync(raw_fd_);
    const_cast<IvfPqIndex*>(this)->raw_temporary_ = false;  // a saved index keeps its vector file
}

void IvfPqIndex::load_payload(BinaryReader& in) {
    nlist_ = static_cast<std::size_t>(in.pod<std::uint64_t>());
    const auto n = static_cast<std::size_t>(in.pod<std::uint64_t>());
    centroids_ = Matrix<float>(nlist_, dim());
    in.array(centroids_.data(), nlist_ * dim());
    pq_->load(in);
    coarse_ = std::make_unique<FlatIndex>(IndexConfig{Metric::L2, dim(), config_.threads, {}});
    coarse_->build(centroids_);
    finish_training();
    for (auto& l : lists_) {
        l.ids.resize(static_cast<std::size_t>(in.pod<std::uint64_t>()));
        in.array(l.ids.data(), l.ids.size());
        l.codes.resize(static_cast<std::size_t>(in.pod<std::uint64_t>()));
        in.array(l.codes.data(), l.codes.size());
    }
    const auto raw_rows = static_cast<std::size_t>(in.pod<std::uint64_t>());
    raw_ = Matrix<float>(raw_rows, raw_rows ? dim() : 0);
    in.array(raw_.data(), raw_rows * dim());
    n_ = n;
    train_seconds_ = in.pod<double>();
    const std::string path = in.string();
    if (raw_disk_ && keep_raw_) {
        if (raw_fd_ >= 0) ::close(raw_fd_);
        raw_fd_ = -1;
        raw_path_ = path;
        raw_temporary_ = false;
        raw_file_.open(raw_path_);
    }
}

}  // namespace vs

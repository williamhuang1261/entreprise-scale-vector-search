#include "vs/quantizers.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

#include "search_common.hpp"
#include "vs/kernels.hpp"
#include "vs/kmeans.hpp"
#include "vs/parallel.hpp"

namespace vs {
namespace {

constexpr std::size_t kChunk = 4096;

/// C (d x d) = A^T B for row-major A, B with n rows each.
void gemm_tn(std::size_t n, std::size_t d, const float* a, const float* b, float* c) {
#if VS_HAVE_ACCELERATE
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, static_cast<int>(d), static_cast<int>(d), static_cast<int>(n),
                1.0f, a, static_cast<int>(d), b, static_cast<int>(d), 0.0f, c, static_cast<int>(d));
#else
    std::fill(c, c + d * d, 0.0f);
    for (std::size_t r = 0; r < n; ++r)
        for (std::size_t i = 0; i < d; ++i)
            for (std::size_t j = 0; j < d; ++j) c[i * d + j] += a[r * d + i] * b[r * d + j];
#endif
}

/// rows x d matrix times the transpose of an orthonormal d x d matrix whose rows are the new axes.
void rotate(const float* x, std::size_t rows, std::size_t d, const std::vector<float>& rot, float* out) {
    detail::gemm_nt(rows, d, d, x, rot.data(), out);
}

/// Random orthonormal d x d matrix (Gram-Schmidt on Gaussian rows).
std::vector<float> random_rotation(std::size_t d, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal;
    std::vector<double> m(d * d);
    for (auto& v : m) v = normal(rng);
    for (std::size_t i = 0; i < d; ++i) {
        double* ri = m.data() + i * d;
        for (int pass = 0; pass < 2; ++pass)  // re-orthogonalize once for stability
            for (std::size_t j = 0; j < i; ++j) {
                const double* rj = m.data() + j * d;
                double proj = 0;
                for (std::size_t k = 0; k < d; ++k) proj += ri[k] * rj[k];
                for (std::size_t k = 0; k < d; ++k) ri[k] -= proj * rj[k];
            }
        double norm = 0;
        for (std::size_t k = 0; k < d; ++k) norm += ri[k] * ri[k];
        norm = std::sqrt(norm);
        for (std::size_t k = 0; k < d; ++k) ri[k] /= norm;
    }
    return std::vector<float>(m.begin(), m.end());
}

void write_vec(BinaryWriter& out, const std::vector<float>& v) {
    out.pod(static_cast<std::uint64_t>(v.size()));
    out.array(v.data(), v.size());
}
std::vector<float> read_vec(BinaryReader& in) {
    std::vector<float> v(static_cast<std::size_t>(in.pod<std::uint64_t>()));
    in.array(v.data(), v.size());
    return v;
}

// ---- scalar quantization -----------------------------------------------------------------

class ScalarQuantizer final : public Quantizer {
public:
    ScalarQuantizer(std::size_t dim, int bits) : Quantizer(dim), bits_(bits), levels_((1 << bits) - 1) {}
    std::string name() const override { return bits_ == 8 ? "sq8" : "sq4"; }
    std::size_t code_size() const override { return bits_ == 8 ? dim_ : (dim_ + 1) / 2; }

    void train(MatrixView<float> s, std::size_t) override {
        lo_.assign(dim_, std::numeric_limits<float>::infinity());
        std::vector<float> hi(dim_, -std::numeric_limits<float>::infinity());
        for (std::size_t r = 0; r < s.rows; ++r)
            for (std::size_t j = 0; j < dim_; ++j) {
                lo_[j] = std::min(lo_[j], s.row(r)[j]);
                hi[j] = std::max(hi[j], s.row(r)[j]);
            }
        step_.resize(dim_);
        for (std::size_t j = 0; j < dim_; ++j) {
            const float range = hi[j] - lo_[j];
            step_[j] = range > 0 ? range / static_cast<float>(levels_) : 1.0f;
        }
    }

    void encode(MatrixView<float> x, std::uint8_t* codes, std::size_t threads) const override {
        parallel_chunks(x.rows, threads, kChunk, [&](std::size_t b, std::size_t e) {
            for (std::size_t r = b; r < e; ++r) {
                std::uint8_t* c = codes + r * code_size();
                if (bits_ == 4) std::fill(c, c + code_size(), 0);
                for (std::size_t j = 0; j < dim_; ++j) {
                    const float level = std::round((x.row(r)[j] - lo_[j]) / step_[j]);
                    const auto v = static_cast<std::uint8_t>(std::clamp(level, 0.0f, static_cast<float>(levels_)));
                    if (bits_ == 8) c[j] = v;
                    else c[j / 2] |= static_cast<std::uint8_t>(v << (4 * (j % 2)));
                }
            }
        });
    }

    void decode(const std::uint8_t* c, float* out) const override {
        for (std::size_t j = 0; j < dim_; ++j) out[j] = lo_[j] + step_[j] * static_cast<float>(level(c, j));
    }

    std::unique_ptr<QueryScorer> scorer(const float* q) const override {
        // |q - (lo + step*c)|^2 = sum step^2 * ((q - lo)/step - c)^2
        auto s = std::make_unique<Scorer>(*this);
        s->qp.resize(dim_);
        s->w.resize(dim_);
        for (std::size_t j = 0; j < dim_; ++j) {
            s->qp[j] = (q[j] - lo_[j]) / step_[j];
            s->w[j] = step_[j] * step_[j];
        }
        return s;
    }

    void save(BinaryWriter& out) const override {
        write_vec(out, lo_);
        write_vec(out, step_);
    }
    void load(BinaryReader& in) override {
        lo_ = read_vec(in);
        step_ = read_vec(in);
    }

private:
    int level(const std::uint8_t* c, std::size_t j) const {
        return bits_ == 8 ? c[j] : (c[j / 2] >> (4 * (j % 2))) & 0xF;
    }

    struct Scorer final : QueryScorer {
        explicit Scorer(const ScalarQuantizer& q) : sq(q) {}
        const ScalarQuantizer& sq;
        std::vector<float> qp, w;
        void distances(const std::uint8_t* codes, std::size_t n, float* out) const override {
            const std::size_t d = sq.dim_, cs = sq.code_size();
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint8_t* c = codes + i * cs;
                if (sq.bits_ == 8) {
                    out[i] = sq8_distance(c, d);
                } else {
                    float s = 0;
                    for (std::size_t j = 0; j < d; ++j) {
                        const float diff = qp[j] - static_cast<float>((c[j / 2] >> (4 * (j % 2))) & 0xF);
                        s += w[j] * diff * diff;
                    }
                    out[i] = s;
                }
            }
        }
        float sq8_distance(const std::uint8_t* c, std::size_t d) const {
            std::size_t j = 0;
            float s = 0;
#if VS_HAVE_NEON
            float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0), acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
            for (; j + 16 <= d; j += 16) {
                const uint8x16_t v = vld1q_u8(c + j);
                const uint16x8_t lo = vmovl_u8(vget_low_u8(v)), hi = vmovl_high_u8(v);
                const float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo)));
                const float32x4_t f1 = vcvtq_f32_u32(vmovl_high_u16(lo));
                const float32x4_t f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi)));
                const float32x4_t f3 = vcvtq_f32_u32(vmovl_high_u16(hi));
                const float32x4_t d0 = vsubq_f32(vld1q_f32(qp.data() + j), f0);
                const float32x4_t d1 = vsubq_f32(vld1q_f32(qp.data() + j + 4), f1);
                const float32x4_t d2 = vsubq_f32(vld1q_f32(qp.data() + j + 8), f2);
                const float32x4_t d3 = vsubq_f32(vld1q_f32(qp.data() + j + 12), f3);
                acc0 = vfmaq_f32(acc0, vmulq_f32(d0, d0), vld1q_f32(w.data() + j));
                acc1 = vfmaq_f32(acc1, vmulq_f32(d1, d1), vld1q_f32(w.data() + j + 4));
                acc2 = vfmaq_f32(acc2, vmulq_f32(d2, d2), vld1q_f32(w.data() + j + 8));
                acc3 = vfmaq_f32(acc3, vmulq_f32(d3, d3), vld1q_f32(w.data() + j + 12));
            }
            s = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#endif
            for (; j < d; ++j) {
                const float diff = qp[j] - static_cast<float>(c[j]);
                s += w[j] * diff * diff;
            }
            return s;
        }
    };

    int bits_, levels_;
    std::vector<float> lo_, step_;
};

// ---- binary (sign) quantization ---------------------------------------------------------------

class BinaryQuantizer final : public Quantizer {
public:
    explicit BinaryQuantizer(std::size_t dim) : Quantizer(dim) {}
    std::string name() const override { return "bin"; }
    std::size_t code_size() const override { return (dim_ + 7) / 8; }

    void train(MatrixView<float> s, std::size_t) override {
        mean_.assign(dim_, 0.0f);
        for (std::size_t r = 0; r < s.rows; ++r)
            for (std::size_t j = 0; j < dim_; ++j) mean_[j] += s.row(r)[j] / static_cast<float>(s.rows);
    }
    void encode(MatrixView<float> x, std::uint8_t* codes, std::size_t threads) const override {
        parallel_chunks(x.rows, threads, kChunk, [&](std::size_t b, std::size_t e) {
            for (std::size_t r = b; r < e; ++r) bits(x.row(r), codes + r * code_size());
        });
    }
    void decode(const std::uint8_t* c, float* out) const override {
        for (std::size_t j = 0; j < dim_; ++j) out[j] = mean_[j] + ((c[j / 8] >> (j % 8)) & 1 ? 1.0f : -1.0f);
    }
    std::unique_ptr<QueryScorer> scorer(const float* q) const override {
        auto s = std::make_unique<Scorer>();
        s->bits.assign(code_size(), 0);
        bits(q, s->bits.data());
        return s;
    }
    void save(BinaryWriter& out) const override { write_vec(out, mean_); }
    void load(BinaryReader& in) override { mean_ = read_vec(in); }

private:
    void bits(const float* x, std::uint8_t* c) const {
        std::fill(c, c + code_size(), 0);
        for (std::size_t j = 0; j < dim_; ++j)
            if (x[j] > mean_[j]) c[j / 8] |= static_cast<std::uint8_t>(1u << (j % 8));
    }
    struct Scorer final : QueryScorer {
        std::vector<std::uint8_t> bits;
        void distances(const std::uint8_t* codes, std::size_t n, float* out) const override {
            const std::size_t cs = bits.size();
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint8_t* c = codes + i * cs;
                std::size_t j = 0;
                int h = 0;
                for (; j + 8 <= cs; j += 8) {
                    std::uint64_t a, b;
                    std::memcpy(&a, c + j, 8);
                    std::memcpy(&b, bits.data() + j, 8);
                    h += __builtin_popcountll(a ^ b);
                }
                for (; j < cs; ++j) h += __builtin_popcount(static_cast<unsigned>(c[j] ^ bits[j]));
                out[i] = static_cast<float>(h);  // Hamming distance: a ranking, not a squared L2
            }
        }
    };
    std::vector<float> mean_;
};

// ---- RaBitQ -------------------------------------------------------------------------------------

class RaBitQuantizer final : public Quantizer {
public:
    RaBitQuantizer(std::size_t dim, std::uint64_t seed) : Quantizer(dim), seed_(seed) {}
    std::string name() const override { return "rabitq"; }
    std::size_t bit_bytes() const { return (dim_ + 7) / 8; }
    std::size_t code_size() const override { return bit_bytes() + 2 * sizeof(float); }

    void train(MatrixView<float> s, std::size_t) override {
        center_.assign(dim_, 0.0f);
        for (std::size_t r = 0; r < s.rows; ++r)
            for (std::size_t j = 0; j < dim_; ++j) center_[j] += s.row(r)[j] / static_cast<float>(s.rows);
        rot_ = random_rotation(dim_, seed_);
    }

    void encode(MatrixView<float> x, std::uint8_t* codes, std::size_t threads) const override {
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(dim_));
        parallel_chunks(x.rows, threads, 1024, [&](std::size_t b, std::size_t e) {
            const std::size_t rows = e - b;
            std::vector<float> centered(rows * dim_), rotated(rows * dim_);
            for (std::size_t r = 0; r < rows; ++r)
                for (std::size_t j = 0; j < dim_; ++j) centered[r * dim_ + j] = x.row(b + r)[j] - center_[j];
            rotate(centered.data(), rows, dim_, rot_, rotated.data());
            for (std::size_t r = 0; r < rows; ++r) {
                const float* o = rotated.data() + r * dim_;
                std::uint8_t* c = codes + (b + r) * code_size();
                std::fill(c, c + bit_bytes(), 0);
                float norm = 0, abs_sum = 0;
                for (std::size_t j = 0; j < dim_; ++j) {
                    norm += o[j] * o[j];
                    abs_sum += std::fabs(o[j]);
                    if (o[j] > 0) c[j / 8] |= static_cast<std::uint8_t>(1u << (j % 8));
                }
                norm = std::sqrt(norm);
                // <x_bar, o_unit> with x_bar = sign(o) / sqrt(d): how well the bits align with o.
                const float ip = norm > 0 ? abs_sum / norm * inv_sqrt_d : 1.0f;
                std::memcpy(c + bit_bytes(), &norm, sizeof(float));
                std::memcpy(c + bit_bytes() + sizeof(float), &ip, sizeof(float));
            }
        });
    }

    void decode(const std::uint8_t* c, float* out) const override {
        float norm;
        std::memcpy(&norm, c + bit_bytes(), sizeof(float));
        const float v = norm / std::sqrt(static_cast<float>(dim_));
        std::vector<float> rotated(dim_);
        for (std::size_t j = 0; j < dim_; ++j) rotated[j] = (c[j / 8] >> (j % 8)) & 1 ? v : -v;
        for (std::size_t k = 0; k < dim_; ++k) {  // inverse rotation: x = rot^T y
            float s = 0;
            for (std::size_t j = 0; j < dim_; ++j) s += rot_[j * dim_ + k] * rotated[j];
            out[k] = center_[k] + s;
        }
    }

    std::unique_ptr<QueryScorer> scorer(const float* q) const override {
        auto s = std::make_unique<Scorer>(*this);
        std::vector<float> centered(dim_), qr(dim_);
        for (std::size_t j = 0; j < dim_; ++j) centered[j] = q[j] - center_[j];
        rotate(centered.data(), 1, dim_, rot_, qr.data());
        float qn = 0;
        for (float v : qr) qn += v * v;
        qn = std::sqrt(qn);
        s->qnorm = qn;
        if (qn > 0)
            for (auto& v : qr) v /= qn;
        s->qsum = std::accumulate(qr.begin(), qr.end(), 0.0f);
        // table[j][byte] = sum of qr over the bits set in byte j: one lookup per 8 dimensions.
        const std::size_t nb = bit_bytes();
        s->table.assign(nb * 256, 0.0f);
        for (std::size_t jb = 0; jb < nb; ++jb) {
            float* t = s->table.data() + jb * 256;
            for (unsigned byte = 1; byte < 256; ++byte) {
                const unsigned low = static_cast<unsigned>(__builtin_ctz(byte));
                const std::size_t dimension = jb * 8 + low;
                t[byte] = t[byte & (byte - 1)] + (dimension < dim_ ? qr[dimension] : 0.0f);
            }
        }
        return s;
    }

    void save(BinaryWriter& out) const override {
        write_vec(out, center_);
        write_vec(out, rot_);
    }
    void load(BinaryReader& in) override {
        center_ = read_vec(in);
        rot_ = read_vec(in);
    }

private:
    struct Scorer final : QueryScorer {
        explicit Scorer(const RaBitQuantizer& r) : rq(r) {}
        const RaBitQuantizer& rq;
        std::vector<float> table;
        float qnorm = 0, qsum = 0;
        void distances(const std::uint8_t* codes, std::size_t n, float* out) const override {
            const std::size_t nb = rq.bit_bytes(), cs = rq.code_size();
            const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(rq.dim_));
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint8_t* c = codes + i * cs;
                float s0 = 0, s1 = 0;
                std::size_t jb = 0;
                for (; jb + 2 <= nb; jb += 2) {
                    s0 += table[jb * 256 + c[jb]];
                    s1 += table[(jb + 1) * 256 + c[jb + 1]];
                }
                if (jb < nb) s0 += table[jb * 256 + c[jb]];
                float norm, ip;
                std::memcpy(&norm, c + nb, sizeof(float));
                std::memcpy(&ip, c + nb + sizeof(float), sizeof(float));
                const float xq = (2 * (s0 + s1) - qsum) * inv_sqrt_d;  // <x_bar, q_unit>
                const float est = ip > 0 ? xq / ip : 0.0f;               // estimate of <o_unit, q_unit>
                out[i] = norm * norm + qnorm * qnorm - 2 * norm * qnorm * est;
            }
        }
    };
    std::uint64_t seed_;
    std::vector<float> center_, rot_;
};

// ---- OPQ ------------------------------------------------------------------------------------------

#if VS_HAVE_ACCELERATE
/// Orthogonal Procrustes: the rotation (rows = new axes) minimizing |X R^T... - Y|, i.e.
/// R_m = U V^T for X^T Y = U S V^T, returned transposed so that y = gemm_nt(x, rot).
std::vector<float> procrustes(const std::vector<float>& xty, std::size_t d) {
    // LAPACK is column-major: pass A_cm with A_cm[i + j*d] = xty[i*d + j].
    std::vector<float> a(d * d), s(d), u(d * d), vt(d * d);
    for (std::size_t i = 0; i < d; ++i)
        for (std::size_t j = 0; j < d; ++j) a[i + j * d] = xty[i * d + j];
    __LAPACK_int n = static_cast<__LAPACK_int>(d), lwork = -1, info = 0;
    char job = 'A';
    float query = 0;
    sgesvd_(&job, &job, &n, &n, a.data(), &n, s.data(), u.data(), &n, vt.data(), &n, &query, &lwork, &info);
    lwork = static_cast<__LAPACK_int>(query);
    std::vector<float> work(static_cast<std::size_t>(lwork));
    sgesvd_(&job, &job, &n, &n, a.data(), &n, s.data(), u.data(), &n, vt.data(), &n, work.data(), &lwork, &info);
    if (info != 0) throw std::runtime_error("opq: SVD failed");
    std::vector<float> rot(d * d);
    for (std::size_t i = 0; i < d; ++i)
        for (std::size_t j = 0; j < d; ++j) {
            float v = 0;  // R_m[i][j] = sum_k U[i][k] VT[k][j]
            for (std::size_t k = 0; k < d; ++k) v += u[i + k * d] * vt[k + j * d];
            rot[j * d + i] = v;
        }
    return rot;
}
#endif

class OpqQuantizer final : public Quantizer {
public:
    OpqQuantizer(std::size_t dim, std::size_t m, std::size_t nbits, std::size_t iterations, std::size_t opq_iters,
                 std::uint64_t seed)
        : Quantizer(dim), pq_(dim, m, nbits, iterations, seed), opq_iters_(opq_iters), m_(m), nbits_(nbits), seed_(seed) {}
    std::string name() const override { return "opq"; }
    std::size_t code_size() const override { return pq_.code_size(); }

    void train(MatrixView<float> s, std::size_t threads) override {
#if VS_HAVE_ACCELERATE
        const std::size_t n = s.rows, d = dim_;
        rot_.assign(d * d, 0.0f);
        for (std::size_t i = 0; i < d; ++i) rot_[i * d + i] = 1.0f;
        std::vector<float> xr(n * d), y(n * d), xty(d * d);
        std::vector<std::uint8_t> codes(n * pq_.code_size());
        for (std::size_t it = 0; it < opq_iters_; ++it) {
            rotate(s.data, n, d, rot_, xr.data());
            ProductQuantizer quick(d, m_, nbits_, 10, seed_ + it);
            quick.train({xr.data(), n, d}, threads);
            quick.encode({xr.data(), n, d}, codes.data(), threads);
            for (std::size_t r = 0; r < n; ++r) quick.decode(codes.data() + r * quick.code_size(), y.data() + r * d);
            gemm_tn(n, d, s.data, y.data(), xty.data());
            rot_ = procrustes(xty, d);
        }
        rotate(s.data, n, d, rot_, xr.data());
        pq_.train({xr.data(), n, d}, threads);
#else
        (void)s;
        (void)threads;
        throw std::invalid_argument("opq needs LAPACK (Apple Accelerate)");
#endif
    }
    void encode(MatrixView<float> x, std::uint8_t* codes, std::size_t threads) const override {
        for (std::size_t b = 0; b < x.rows; b += 65536) {
            const std::size_t rows = std::min(x.rows, b + 65536) - b;
            std::vector<float> xr(rows * dim_);
            rotate(x.row(b), rows, dim_, rot_, xr.data());
            pq_.encode({xr.data(), rows, dim_}, codes + b * code_size(), threads);
        }
    }
    void decode(const std::uint8_t* c, float* out) const override {
        std::vector<float> y(dim_);
        pq_.decode(c, y.data());
        for (std::size_t k = 0; k < dim_; ++k) {
            float s = 0;
            for (std::size_t j = 0; j < dim_; ++j) s += rot_[j * dim_ + k] * y[j];
            out[k] = s;
        }
    }
    std::unique_ptr<QueryScorer> scorer(const float* q) const override {
        std::vector<float> qr(dim_);
        rotate(q, 1, dim_, rot_, qr.data());
        return pq_.scorer(qr.data());
    }
    void save(BinaryWriter& out) const override {
        write_vec(out, rot_);
        pq_.save(out);
    }
    void load(BinaryReader& in) override {
        rot_ = read_vec(in);
        pq_.load(in);
    }

private:
    ProductQuantizer pq_;
    std::size_t opq_iters_, m_, nbits_;
    std::uint64_t seed_;
    std::vector<float> rot_;
};

}  // namespace

// ---- product quantizer ------------------------------------------------------------------------

ProductQuantizer::ProductQuantizer(std::size_t dim, std::size_t m, std::size_t nbits, std::size_t iterations,
                                   std::uint64_t seed)
    : Quantizer(dim), m_(m), nbits_(nbits), dsub_(m ? dim / m : 0), iterations_(iterations), seed_(seed) {
    if (m == 0 || dim % m != 0)
        throw std::invalid_argument("pq: M=" + std::to_string(m) + " must divide the dimension " + std::to_string(dim));
    if (nbits != 8 && nbits != 4) throw std::invalid_argument("pq: nbits must be 8 or 4");
}

void ProductQuantizer::train(MatrixView<float> s, std::size_t threads) {
    if (s.rows < ksub()) throw std::invalid_argument("pq: need at least " + std::to_string(ksub()) + " training vectors");
    centroids_.assign(m_ * ksub() * dsub_, 0.0f);
    Matrix<float> sub(s.rows, dsub_);
    for (std::size_t j = 0; j < m_; ++j) {
        for (std::size_t r = 0; r < s.rows; ++r) std::copy_n(s.row(r) + j * dsub_, dsub_, sub.row(r));
        KMeansOptions o;
        o.k = ksub();
        o.iterations = iterations_;
        o.seed = seed_ + j;
        o.threads = threads;
        const auto result = kmeans(sub, o);
        std::copy_n(result.centroids.data(), ksub() * dsub_, centroids_.data() + j * ksub() * dsub_);
    }
}

void ProductQuantizer::encode(MatrixView<float> x, std::uint8_t* codes, std::size_t threads) const {
    // Nearest centroid per sub-vector via one GEMM per sub-quantizer and chunk:
    // argmin |x - c|^2 = argmin (|c|^2 - 2 x.c).
    const std::size_t k = ksub();
    std::vector<float> cnorm(m_ * k);
    for (std::size_t j = 0; j < m_; ++j)
        for (std::size_t c = 0; c < k; ++c) {
            const float* v = centroids(j) + c * dsub_;
            cnorm[j * k + c] = std::inner_product(v, v + dsub_, v, 0.0f);
        }
    parallel_chunks(x.rows, threads, kChunk, [&](std::size_t b, std::size_t e) {
        const std::size_t rows = e - b;
        std::vector<float> sub(rows * dsub_), dots(rows * k);
        std::vector<std::uint8_t> best(rows * m_);
        for (std::size_t j = 0; j < m_; ++j) {
            for (std::size_t r = 0; r < rows; ++r) std::copy_n(x.row(b + r) + j * dsub_, dsub_, sub.data() + r * dsub_);
            detail::gemm_nt(rows, k, dsub_, sub.data(), centroids(j), dots.data());
            for (std::size_t r = 0; r < rows; ++r) {
                const float* dr = dots.data() + r * k;
                std::size_t arg = 0;
                float bestv = cnorm[j * k] - 2 * dr[0];
                for (std::size_t c = 1; c < k; ++c) {
                    const float v = cnorm[j * k + c] - 2 * dr[c];
                    if (v < bestv) {
                        bestv = v;
                        arg = c;
                    }
                }
                best[r * m_ + j] = static_cast<std::uint8_t>(arg);
            }
        }
        for (std::size_t r = 0; r < rows; ++r) {
            std::uint8_t* out = codes + (b + r) * code_size();
            if (nbits_ == 8) {
                std::copy_n(best.data() + r * m_, m_, out);
            } else {
                std::fill(out, out + code_size(), 0);
                for (std::size_t j = 0; j < m_; ++j) out[j / 2] |= static_cast<std::uint8_t>(best[r * m_ + j] << (4 * (j % 2)));
            }
        }
    });
}

void ProductQuantizer::decode(const std::uint8_t* code, float* out) const {
    for (std::size_t j = 0; j < m_; ++j) std::copy_n(centroids(j) + subcode(code, j) * dsub_, dsub_, out + j * dsub_);
}

void ProductQuantizer::compute_table(const float* q, float* table) const {
    const std::size_t k = ksub();
    for (std::size_t j = 0; j < m_; ++j) {
        const float* qj = q + j * dsub_;
        const float* c = centroids(j);
        for (std::size_t i = 0; i < k; ++i) table[j * k + i] = kernels::l2_scalar(qj, c + i * dsub_, dsub_);
    }
}

namespace {
struct PqScorer final : QueryScorer {
    const ProductQuantizer& pq;
    std::vector<float> table;
    explicit PqScorer(const ProductQuantizer& p) : pq(p), table(p.m() * p.ksub()) {}
    void distances(const std::uint8_t* codes, std::size_t n, float* out) const override {
        const std::size_t m = pq.m(), cs = pq.code_size();
        const float* t = table.data();
        if (pq.nbits() == 8) {
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint8_t* c = codes + i * cs;
                float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                std::size_t j = 0;
                for (; j + 4 <= m; j += 4) {
                    s0 += t[j * 256 + c[j]];
                    s1 += t[(j + 1) * 256 + c[j + 1]];
                    s2 += t[(j + 2) * 256 + c[j + 2]];
                    s3 += t[(j + 3) * 256 + c[j + 3]];
                }
                for (; j < m; ++j) s0 += t[j * 256 + c[j]];
                out[i] = (s0 + s1) + (s2 + s3);
            }
        } else {
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint8_t* c = codes + i * cs;
                float s = 0;
                for (std::size_t j = 0; j < m; ++j) s += t[j * 16 + pq.subcode(c, j)];
                out[i] = s;
            }
        }
    }
};
}  // namespace

std::unique_ptr<QueryScorer> ProductQuantizer::scorer(const float* q) const {
    auto s = std::make_unique<PqScorer>(*this);
    compute_table(q, s->table.data());
    return s;
}

void ProductQuantizer::save(BinaryWriter& out) const { write_vec(out, centroids_); }
void ProductQuantizer::load(BinaryReader& in) { centroids_ = read_vec(in); }

// ---- fast-scan -------------------------------------------------------------------------------------

namespace fastscan {

void put(std::uint8_t* blocks, std::size_t m, std::size_t index, const std::uint8_t* nibbles) {
    std::uint8_t* base = blocks + (index / 32) * block_bytes(m);
    const std::size_t lane = index % 32;
    for (std::size_t j = 0; j < m; ++j) {
        std::uint8_t& byte = base[j * 16 + lane % 16];
        if (lane < 16) byte = static_cast<std::uint8_t>((byte & 0xF0) | (nibbles[j] & 0x0F));
        else byte = static_cast<std::uint8_t>((byte & 0x0F) | (nibbles[j] << 4));
    }
}

void quantize_table(const float* table, std::size_t m, std::uint8_t* lut8, float& bias, float& scale) {
    bias = 0;
    float widest = 0;
    for (std::size_t j = 0; j < m; ++j) {
        const float* t = table + j * 16;
        const float lo = *std::min_element(t, t + 16), hi = *std::max_element(t, t + 16);
        bias += lo;
        widest = std::max(widest, hi - lo);
    }
    scale = widest > 0 ? widest / 255.0f : 1.0f;
    for (std::size_t j = 0; j < m; ++j) {
        const float* t = table + j * 16;
        const float lo = *std::min_element(t, t + 16);
        for (std::size_t c = 0; c < 16; ++c)
            lut8[j * 16 + c] = static_cast<std::uint8_t>(std::clamp(std::round((t[c] - lo) / scale), 0.0f, 255.0f));
    }
}

void scan(const std::uint8_t* blocks, std::size_t nblocks, std::size_t m, const std::uint8_t* lut8, std::uint16_t* out) {
    for (std::size_t b = 0; b < nblocks; ++b) {
        const std::uint8_t* base = blocks + b * block_bytes(m);
        std::uint16_t* o = out + b * 32;
#if VS_HAVE_NEON
        uint16x8_t a0 = vdupq_n_u16(0), a1 = vdupq_n_u16(0), a2 = vdupq_n_u16(0), a3 = vdupq_n_u16(0);
        const uint8x16_t mask = vdupq_n_u8(0x0F);
        for (std::size_t j = 0; j < m; ++j) {
            const uint8x16_t lut = vld1q_u8(lut8 + j * 16);
            const uint8x16_t codes = vld1q_u8(base + j * 16);
            const uint8x16_t lo = vqtbl1q_u8(lut, vandq_u8(codes, mask));     // vectors 0..15
            const uint8x16_t hi = vqtbl1q_u8(lut, vshrq_n_u8(codes, 4));      // vectors 16..31
            a0 = vaddw_u8(a0, vget_low_u8(lo));
            a1 = vaddw_high_u8(a1, lo);
            a2 = vaddw_u8(a2, vget_low_u8(hi));
            a3 = vaddw_high_u8(a3, hi);
        }
        vst1q_u16(o, a0);
        vst1q_u16(o + 8, a1);
        vst1q_u16(o + 16, a2);
        vst1q_u16(o + 24, a3);
#else
        for (std::size_t lane = 0; lane < 32; ++lane) {
            std::uint16_t s = 0;
            for (std::size_t j = 0; j < m; ++j) {
                const std::uint8_t byte = base[j * 16 + lane % 16];
                s = static_cast<std::uint16_t>(s + lut8[j * 16 + (lane < 16 ? byte & 0xF : byte >> 4)]);
            }
            o[lane] = s;
        }
#endif
    }
}

}  // namespace fastscan

std::unique_ptr<Quantizer> make_quantizer(const std::string& kind, std::size_t dim, const Params& p) {
    const auto seed = static_cast<std::uint64_t>(p.get_int("seed", 1234));
    if (kind == "sq8") return std::make_unique<ScalarQuantizer>(dim, 8);
    if (kind == "sq4") return std::make_unique<ScalarQuantizer>(dim, 4);
    if (kind == "bin") return std::make_unique<BinaryQuantizer>(dim);
    if (kind == "rabitq") return std::make_unique<RaBitQuantizer>(dim, seed);
    if (kind == "pq" || kind == "opq") {
        const std::size_t m = p.get_size("M", 16), nbits = p.get_size("nbits", 8), iters = p.get_size("iterations", 25);
        if (kind == "pq") return std::make_unique<ProductQuantizer>(dim, m, nbits, iters, seed);
        return std::make_unique<OpqQuantizer>(dim, m, nbits, iters, p.get_size("opq_iters", 8), seed);
    }
    throw std::invalid_argument("unknown quantizer '" + kind + "' (expected sq8, sq4, bin, pq, opq, rabitq)");
}

}  // namespace vs

#include "vs/synthetic.hpp"

#include <random>
#include <stdexcept>

#include "vs/dataset.hpp"
#include "vs/flat_index.hpp"
#include "vs/io.hpp"

namespace vs {
namespace {

constexpr double kCenterScale = 4.0;  // std-dev of cluster centers, relative to cluster_spread = 1

std::mt19937_64 make_rng(std::uint64_t seed, std::uint64_t stream) {
    std::seed_seq seq{static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32),
                      static_cast<std::uint32_t>(stream), static_cast<std::uint32_t>(stream >> 32)};
    return std::mt19937_64(seq);
}

}  // namespace

Matrix<float> generate_vectors(const SyntheticSpec& spec, std::size_t rows, std::uint64_t stream) {
    if (spec.dim == 0) throw std::invalid_argument("synthetic: dim must be > 0");
    if (stream == 0) throw std::invalid_argument("synthetic: stream 0 is reserved for cluster centers");
    std::normal_distribution<float> normal(0.0f, 1.0f);
    Matrix<float> out(rows, spec.dim);

    if (spec.kind == "gaussian") {
        auto rng = make_rng(spec.seed, stream);
        for (std::size_t i = 0; i < rows * spec.dim; ++i) out.data()[i] = normal(rng);
        return out;
    }
    if (spec.kind == "clustered") {
        if (spec.clusters == 0) throw std::invalid_argument("synthetic: clusters must be > 0");
        // Centers come from their own stream so base and queries share them.
        auto center_rng = make_rng(spec.seed, 0);
        Matrix<float> centers(spec.clusters, spec.dim);
        for (std::size_t i = 0; i < centers.rows() * spec.dim; ++i)
            centers.data()[i] = static_cast<float>(kCenterScale) * normal(center_rng);

        auto rng = make_rng(spec.seed, stream);
        std::uniform_int_distribution<std::size_t> pick(0, spec.clusters - 1);
        const auto spread = static_cast<float>(spec.cluster_spread);
        for (std::size_t r = 0; r < rows; ++r) {
            const float* c = centers.row(pick(rng));
            float* v = out.row(r);
            for (std::size_t j = 0; j < spec.dim; ++j) v[j] = c[j] + spread * normal(rng);
        }
        return out;
    }
    throw std::invalid_argument("synthetic: unknown kind '" + spec.kind + "' (expected gaussian or clustered)");
}

void write_synthetic_dataset(const std::filesystem::path& data_dir, const std::string& name,
                             const SyntheticSpec& spec, std::size_t gt_k, std::size_t threads) {
    DatasetManifest m;
    m.dir = data_dir / name;
    m.name = name;
    m.metric = spec.metric;
    m.base = "base.fbin";
    m.queries = "query.fbin";
    m.groundtruth = "groundtruth.ibin";
    m.description = "synthetic " + spec.kind + " n=" + std::to_string(spec.n) + " nq=" + std::to_string(spec.nq) +
                    " dim=" + std::to_string(spec.dim) +
                    (spec.kind == "clustered" ? " clusters=" + std::to_string(spec.clusters) : "") +
                    " seed=" + std::to_string(spec.seed);

    // Write the base set, then hand it to the exact index without a copy so that
    // generating a dataset needs about 1x its size in memory, not 2x.
    auto base = generate_vectors(spec, spec.n, 1);
    write_bin<float>(m.dir / m.base, base);
    FlatIndex index({spec.metric, spec.dim, threads, {}});
    index.build_owned(std::move(base));

    const auto queries = generate_vectors(spec, spec.nq, 2);
    write_bin<float>(m.dir / m.queries, queries);
    const auto result = index.search(queries, std::min(gt_k, spec.n), {threads, {}});
    Matrix<std::int32_t> gt(queries.rows(), result.k);
    for (std::size_t i = 0; i < result.labels.size(); ++i) gt.data()[i] = static_cast<std::int32_t>(result.labels[i]);
    write_bin<std::int32_t>(m.dir / m.groundtruth, gt);
    write_manifest(m);
}

}  // namespace vs

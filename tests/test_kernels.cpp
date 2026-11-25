#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "test_util.hpp"
#include "vs/kernels.hpp"
#include "vs/topk.hpp"

#include <cmath>

using namespace vs;
using Catch::Approx;

namespace {
template <Kernel K, bool L2, typename T>
float run(const float* q, const T* x, std::size_t d) {
    return kernels::distance<K, L2>(q, x, d);
}
}  // namespace

TEST_CASE("every kernel matches the scalar reference for awkward dimensions") {
    // Dimensions exercise the 16-wide body, the 4-wide tail and the scalar tail.
    for (std::size_t d : {1, 3, 4, 15, 16, 17, 31, 100, 128, 129, 1536}) {
        const auto a = vs::test::random_matrix(1, d, 11);
        const auto b = vs::test::random_matrix(1, d, 12);
        std::vector<half_t> bh(d);
        for (std::size_t i = 0; i < d; ++i) bh[i] = float_to_half(b.data()[i]);
        const float* q = a.data();
        const float* x = b.data();

        const float l2 = run<Kernel::Scalar, true>(q, x, d);
        const float ip = run<Kernel::Scalar, false>(q, x, d);
        const float l2h = run<Kernel::Scalar, true>(q, bh.data(), d);
        const float iph = run<Kernel::Scalar, false>(q, bh.data(), d);
        const double tol = 1e-4 * std::sqrt(static_cast<double>(d));
        CHECK(run<Kernel::Autovec, true>(q, x, d) == Approx(l2).epsilon(tol));
        CHECK(run<Kernel::Autovec, false>(q, x, d) == Approx(ip).epsilon(tol).margin(tol));
        CHECK(run<Kernel::Autovec, true>(q, bh.data(), d) == Approx(l2h).epsilon(tol));
#if VS_HAVE_NEON
        CHECK(run<Kernel::Neon, true>(q, x, d) == Approx(l2).epsilon(tol));
        CHECK(run<Kernel::Neon, false>(q, x, d) == Approx(ip).epsilon(tol).margin(tol));
        CHECK(run<Kernel::Neon, true>(q, bh.data(), d) == Approx(l2h).epsilon(tol));
        CHECK(run<Kernel::Neon, false>(q, bh.data(), d) == Approx(iph).epsilon(tol).margin(tol));
#endif
        // fp16 storage stays close to fp32.
        CHECK(l2h == Approx(l2).epsilon(1e-2));
    }
}

TEST_CASE("half precision conversion") {
    for (float f : {0.0f, 1.0f, -2.5f, 0.1f, 1000.0f, 6.1e-5f}) CHECK(half_to_float(float_to_half(f)) == Approx(f).epsilon(1e-3));
    CHECK(parse_storage("fp16") == Storage::F16);
    CHECK(parse_kernel(to_string(Kernel::Autovec)) == Kernel::Autovec);
    CHECK_THROWS(parse_kernel("avx512"));
    CHECK(kernel_available(best_kernel()));
}

namespace {
template <typename C>
std::vector<label_t> collect(std::size_t k, const std::vector<float>& d) {
    C c(k);
    for (std::size_t i = 0; i < d.size(); ++i) c.push(d[i], static_cast<label_t>(i));
    std::vector<float> dist(k);
    std::vector<label_t> lab(k);
    c.write_sorted(dist.data(), lab.data());
    return lab;
}
}  // namespace

TEST_CASE("all top-k collectors agree, including ties and reuse") {
    std::mt19937 rng(3);
    std::uniform_int_distribution<int> coarse(0, 50);  // many ties
    for (std::size_t k : {1, 5, 10, 64}) {
        std::vector<float> d(2000);
        for (auto& v : d) v = static_cast<float>(coarse(rng));
        const auto heap = collect<TopK>(k, d);
        CHECK(collect<TopKBuffer>(k, d) == heap);
        CHECK(collect<TopKSelect>(k, d) == heap);
    }
    // Fewer candidates than k pads with -1, and a collector is reusable after write_sorted.
    TopKBuffer buf(4);
    buf.push(2.0f, 0);
    float dist[4];
    label_t lab[4];
    buf.write_sorted(dist, lab);
    CHECK(lab[1] == -1);
    buf.push(1.0f, 7);
    buf.write_sorted(dist, lab);
    CHECK(lab[0] == 7);
    CHECK(lab[1] == -1);
}

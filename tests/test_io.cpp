#include <catch2/catch_test_macros.hpp>

#include "test_util.hpp"
#include "vs/io.hpp"

#include <fstream>

using namespace vs;
using vs::test::TempDir;

namespace {
template <typename T>
bool same(const Matrix<T>& a, const Matrix<T>& b) {
    return a.rows() == b.rows() && a.dim() == b.dim() && std::equal(a.data(), a.data() + a.rows() * a.dim(), b.data());
}
}  // namespace

TEST_CASE("vector formats round-trip") {
    TempDir tmp;
    const auto m = vs::test::random_matrix(37, 5);
    for (const char* name : {"a.fvecs", "a.fbin"}) {
        const auto path = tmp.path() / name;
        save_vectors(path, m);
        CHECK(same(load_vectors(path), m));
        CHECK(count_rows(path) == 37);
        const auto head = load_vectors(path, 10);
        CHECK(head.rows() == 10);
        CHECK(std::equal(head.data(), head.data() + 50, m.data()));
    }
}

TEST_CASE("integer and byte formats round-trip") {
    TempDir tmp;
    Matrix<std::int32_t> gt(4, 3, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
    for (const char* name : {"gt.ivecs", "gt.ibin"}) {
        save_neighbors(tmp.path() / name, gt);
        CHECK(same(load_neighbors(tmp.path() / name), gt));
    }
    Matrix<std::uint8_t> bytes(2, 3, {1, 2, 3, 250, 251, 252});
    write_bvecs(tmp.path() / "b.bvecs", bytes);
    write_bin<std::uint8_t>(tmp.path() / "b.u8bin", bytes);
    for (const char* name : {"b.bvecs", "b.u8bin"}) {
        const auto f = load_vectors(tmp.path() / name);
        CHECK(f.rows() == 2);
        CHECK(f.row(1)[2] == 252.0f);
    }
}

TEST_CASE("corrupt files are rejected") {
    TempDir tmp;
    const auto path = tmp.path() / "bad.fvecs";
    {
        std::ofstream out(path, std::ios::binary);
        const std::int32_t dim = 4;
        out.write(reinterpret_cast<const char*>(&dim), 4);
        const float partial[2] = {1, 2};
        out.write(reinterpret_cast<const char*>(partial), sizeof(partial));
    }
    CHECK_THROWS(read_fvecs(path));
    CHECK_THROWS(load_vectors(tmp.path() / "x.csv"));
    CHECK_THROWS(load_vectors(tmp.path() / "missing.fbin"));

    const auto short_bin = tmp.path() / "short.fbin";
    {
        std::ofstream out(short_bin, std::ios::binary);
        const std::uint32_t header[2] = {100, 8};
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
    }
    CHECK_THROWS(read_bin<float>(short_bin));
}

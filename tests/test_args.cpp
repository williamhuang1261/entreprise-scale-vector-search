#include <catch2/catch_test_macros.hpp>

#include "args.hpp"
#include "vs/io.hpp"

using vs::cli::Args;

TEST_CASE("CLI options") {
    const char* argv[] = {"vsearch", "bench", "--k=10", "--max-base=1M", "--no-csv", "--search=nprobe=1|2"};
    Args args(6, const_cast<char**>(argv), 2);
    CHECK(args.get_size("k", 0) == 10);
    CHECK(args.get_size("max-base", 0) == 1'000'000);
    CHECK(args.flag("no-csv"));
    CHECK(args.get("search") == "nprobe=1|2");
    CHECK_NOTHROW(args.finish());

    const char* typo[] = {"vsearch", "bench", "--repeat=3"};
    Args bad(3, const_cast<char**>(typo), 2);
    (void)bad.get_size("repeats", 3);
    CHECK_THROWS(bad.finish());

    const char* sizes[] = {"vsearch", "x", "--a=10k", "--b=abc", "--c=all", "--d=-3"};
    Args sz(6, const_cast<char**>(sizes), 2);
    CHECK(sz.get_size("a", 0) == 10'000);
    CHECK_THROWS(sz.get_size("b", 0));
    CHECK(sz.get_size("c", 0) == vs::kAllRows);
    CHECK_THROWS(sz.get_size("d", 0));
}

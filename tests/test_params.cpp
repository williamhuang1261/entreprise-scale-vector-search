#include <catch2/catch_test_macros.hpp>

#include "vs/params.hpp"

#include <stdexcept>

using namespace vs;

TEST_CASE("Params parse and typed getters") {
    const auto p = Params::parse("nprobe=8, ef = 64,name=ivf");
    CHECK(p.get_int("nprobe", 0) == 8);
    CHECK(p.get_size("ef", 0) == 64);
    CHECK(p.get_string("name", "") == "ivf");
    CHECK(p.get_double("missing", 1.5) == 1.5);
    CHECK(p.to_string() == "ef=64,name=ivf,nprobe=8");
    CHECK_NOTHROW(p.require_all_used("test"));
}

TEST_CASE("Params report typos and bad values") {
    const auto p = Params::parse("nprob=8");
    (void)p.get_int("nprobe", 1);
    CHECK_THROWS_AS(p.require_all_used("ivf search"), std::invalid_argument);
    CHECK_THROWS_AS(Params::parse("a=1,a=2"), std::invalid_argument);
    CHECK_THROWS_AS(Params::parse("novalue"), std::invalid_argument);
    CHECK_THROWS_AS(Params::parse("x=abc").get_int("x", 0), std::invalid_argument);
    CHECK_THROWS_AS(Params::parse("x=-1").get_size("x", 0), std::invalid_argument);
    CHECK(Params::parse("").to_string().empty());
}

TEST_CASE("expand_sweep builds the cartesian product") {
    const auto sweep = expand_sweep("nprobe=1|2|4,k=10|20");
    REQUIRE(sweep.size() == 6);
    CHECK(sweep[0].to_string() == "k=10,nprobe=1");
    CHECK(sweep[5].to_string() == "k=20,nprobe=4");
    CHECK(expand_sweep("").size() == 1);
    CHECK_THROWS_AS(expand_sweep("a=1|"), std::invalid_argument);
}

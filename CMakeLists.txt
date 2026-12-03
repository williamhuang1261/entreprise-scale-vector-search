cmake_minimum_required(VERSION 3.24)
project(enterprise_scale_vector_search LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    # Benchmarks are meaningless in Debug; default to optimized builds.
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(VS_NATIVE "Tune code generation for the host CPU" ON)
option(VS_BUILD_TESTS "Build unit tests" ON)

# WebAssembly build (emcmake cmake -S . -B build-wasm): the core library plus the dashboard's
# search engine, single-threaded, for the browser. No CLI, tests or host-specific tuning.
if(EMSCRIPTEN)
    set(VS_NATIVE OFF)
    set(VS_BUILD_TESTS OFF)
    # C++ exceptions report bad parameters; WebAssembly exception handling keeps them cheap.
    add_compile_options(-msimd128 -fwasm-exceptions)
    add_link_options(-fwasm-exceptions)
else()
    find_package(Threads REQUIRED)
endif()

# Record the commit in every benchmark row so results stay reproducible.
execute_process(
    COMMAND git rev-parse --short HEAD
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE VS_GIT_COMMIT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
if(NOT VS_GIT_COMMIT)
    set(VS_GIT_COMMIT "unknown")
endif()

add_library(vs_core STATIC
    src/core/adaptive.cpp
    src/core/adaptive_experiments.cpp
    src/core/bench.cpp
    src/core/cluster.cpp
    src/core/cluster_experiments.cpp
    src/core/dataset.cpp
    src/core/disk.cpp
    src/core/diskann_index.cpp
    src/core/distance.cpp
    src/core/experiments.cpp
    src/core/flat_index.cpp
    src/core/hnsw_index.cpp
    src/core/index.cpp
    src/core/io.cpp
    src/core/ivf_index.cpp
    src/core/ivfpq_index.cpp
    src/core/kdtree_index.cpp
    src/core/kernels.cpp
    src/core/kmeans.cpp
    src/core/lsh_index.cpp
    src/core/membw.cpp
    src/core/metrics.cpp
    src/core/parallel.cpp
    src/core/params.cpp
    src/core/quant_index.cpp
    src/core/quantizers.cpp
    src/core/routing.cpp
    src/core/synthetic.cpp
    src/core/stream.cpp
    src/core/system.cpp
    src/core/text.cpp
    src/core/vamana_index.cpp
    src/core/wal.cpp)
target_include_directories(vs_core PUBLIC include)
if(NOT EMSCRIPTEN)
    target_link_libraries(vs_core PUBLIC Threads::Threads)
endif()
if(APPLE)
    # BLAS (cblas_sgemm) for the flat index's gemm strategy; runs on the matrix units.
    target_link_libraries(vs_core PUBLIC "-framework Accelerate")
endif()
target_compile_definitions(vs_core PRIVATE VS_GIT_COMMIT="${VS_GIT_COMMIT}")
target_compile_options(vs_core PUBLIC -Wall -Wextra -Wpedantic)
if(VS_NATIVE)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        target_compile_options(vs_core PUBLIC -mcpu=native)
    else()
        target_compile_options(vs_core PUBLIC -march=native)
    endif()
endif()

if(EMSCRIPTEN)
    # dashboard/wasm/vs_engine.{js,wasm}: an ES module exporting createEngine().
    add_executable(vs_engine src/wasm/engine.cpp)
    target_link_libraries(vs_engine PRIVATE vs_core)
    set_target_properties(vs_engine PROPERTIES SUFFIX ".js")
    target_link_options(vs_engine PRIVATE
        -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createEngine
        -sENVIRONMENT=web,worker,node -sALLOW_MEMORY_GROWTH=1
        "-sEXPORTED_FUNCTIONS=_vs_index_types,_vs_dataset_load,_vs_index_build,_vs_index_info,_vs_search_bench,_vs_search_query,_vs_search_vector,_vs_partition,_vs_index_free,_vs_last_error,_malloc,_free"
        "-sEXPORTED_RUNTIME_METHODS=ccall,cwrap,UTF8ToString,stringToNewUTF8,HEAPF32,HEAP32")
    return()
endif()

add_executable(vsearch src/cli/main.cpp src/cli/args.cpp)
target_link_libraries(vsearch PRIVATE vs_core)

if(VS_BUILD_TESTS)
    include(FetchContent)
    FetchContent_Declare(Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG v3.7.1
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(Catch2)

    add_executable(vs_tests
        tests/test_bench.cpp
        tests/test_dataset.cpp
        tests/test_disk.cpp
        tests/test_distance_topk.cpp
        tests/test_flat_index.cpp
        tests/test_graph.cpp
        tests/test_io.cpp
        tests/test_kernels.cpp
        tests/test_metrics.cpp
        tests/test_params.cpp
        tests/test_quant.cpp
        tests/test_realworld.cpp
        tests/test_cluster.cpp
        tests/test_adaptive.cpp
        src/cli/args.cpp
        tests/test_ann.cpp
        tests/test_args.cpp)
    target_include_directories(vs_tests PRIVATE src/cli)
    target_link_libraries(vs_tests PRIVATE vs_core Catch2::Catch2WithMain)

    include(CTest)
    include(Catch)
    catch_discover_tests(vs_tests)
endif()

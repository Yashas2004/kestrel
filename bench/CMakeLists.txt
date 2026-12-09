# Run from a Release build without sanitizers, for example:
#   cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DKESTREL_SANITIZE=OFF
#   cmake --build build-release
#   ./build-release/bench/kestrel_bench
add_executable(kestrel_bench ops_bench.cpp bandwidth_bench.cpp)
target_link_libraries(kestrel_bench PRIVATE kestrel kestrel_warnings kestrel_sanitizers kestrel_native
    benchmark::benchmark_main)

# The bandwidth benchmarks use OpenMP directly to run their loops on many threads.
if(KESTREL_OPENMP)
    target_link_libraries(kestrel_bench PRIVATE OpenMP::OpenMP_CXX)
endif()

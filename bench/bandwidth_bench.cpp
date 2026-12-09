// STREAM-style memory bandwidth benchmarks: a ceiling to compare GEMV
// against. Each array is 128 MiB, far larger than the 20 MiB L3, so every
// pass goes to DRAM.
//
// Bytes are counted the STREAM way: each element read or written once. Real
// traffic for kernels that write is higher, because a store first pulls its
// cache line in (write-allocate): copy moves ~3 bytes per 2 counted, triad
// ~4 per 3. Read has no stores, so it is the closest match to GEMV, which
// only reads the weights.
#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

constexpr std::size_t kElements = std::size_t{1} << 25;  // 32 Mi floats = 128 MiB

// All arrays are allocated and first touched in parallel with the same static
// schedule as the kernels, so each thread's pages are already mapped.
struct StreamArrays {
    std::vector<float> a;
    std::vector<float> b;
    std::vector<float> c;

    explicit StreamArrays(int threads) : a(kElements), b(kElements), c(kElements) {
        [[maybe_unused]] const int n_threads = threads;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
        for (std::size_t i = 0; i < kElements; ++i) {
            a[i] = 1.0f;
            b[i] = 2.0f;
            c[i] = 0.5f;
        }
    }
};

void set_bytes_counter(benchmark::State& state, double bytes_per_iter) {
    state.counters["BW"] = benchmark::Counter(
        bytes_per_iter * static_cast<double>(state.iterations()), benchmark::Counter::kIsRate);
}

// Sum of a: reads only. Each thread keeps 16 partial sums for its whole
// share of the array and combines them once at the end. The 16 independent
// sums let the compiler use SIMD adds; a single running float sum would be
// one long dependency chain and would measure add latency, not memory.
void BM_StreamRead(benchmark::State& state) {
    [[maybe_unused]] const int n_threads = static_cast<int>(state.range(0));
    StreamArrays arr(n_threads);
    const float* a = arr.a.data();
    for (auto _ : state) {
        float total = 0.0f;
#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads) reduction(+ : total)
#endif
        {
            float partial[16] = {};
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::size_t block = 0; block < kElements / 16; ++block) {
                for (std::size_t j = 0; j < 16; ++j) {
                    partial[j] += a[block * 16 + j];
                }
            }
            for (std::size_t j = 0; j < 16; ++j) {
                total += partial[j];
            }
        }
        benchmark::DoNotOptimize(total);
    }
    set_bytes_counter(state, 1.0 * kElements * sizeof(float));
}

// b = a: one read, one write.
void BM_StreamCopy(benchmark::State& state) {
    [[maybe_unused]] const int n_threads = static_cast<int>(state.range(0));
    StreamArrays arr(n_threads);
    const float* a = arr.a.data();
    float* b = arr.b.data();
    for (auto _ : state) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
        for (std::size_t i = 0; i < kElements; ++i) {
            b[i] = a[i];
        }
        benchmark::ClobberMemory();
    }
    set_bytes_counter(state, 2.0 * kElements * sizeof(float));
}

// a = b + s * c: two reads, one write.
void BM_StreamTriad(benchmark::State& state) {
    [[maybe_unused]] const int n_threads = static_cast<int>(state.range(0));
    StreamArrays arr(n_threads);
    float* a = arr.a.data();
    const float* b = arr.b.data();
    const float* c = arr.c.data();
    const float scalar = 3.0f;
    for (auto _ : state) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
        for (std::size_t i = 0; i < kElements; ++i) {
            a[i] = b[i] + scalar * c[i];
        }
        benchmark::ClobberMemory();
    }
    set_bytes_counter(state, 3.0 * kElements * sizeof(float));
}

}  // namespace

BENCHMARK(BM_StreamRead)
    ->ArgName("threads")
    ->Arg(1)
    ->Arg(6)
    ->Arg(16)
    ->UseRealTime()
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_StreamCopy)
    ->ArgName("threads")
    ->Arg(1)
    ->Arg(6)
    ->Arg(16)
    ->UseRealTime()
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_StreamTriad)
    ->ArgName("threads")
    ->Arg(1)
    ->Arg(6)
    ->Arg(16)
    ->UseRealTime()
    ->Unit(benchmark::kMillisecond);

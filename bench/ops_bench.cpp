#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "kestrel/ops.hpp"
#include "kestrel/tensor.hpp"
#include "kestrel/threading.hpp"

using kestrel::Tensor;
namespace ops = kestrel::ops;

namespace {

// A tensor of uniform random floats in [-1, 1). The fixed seed makes every
// run use the same inputs, so results are comparable between runs.
Tensor random_tensor(const Tensor::Shape& shape, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    Tensor t(shape);
    for (std::size_t i = 0; i < t.numel(); ++i) {
        t.data()[i] = dist(rng);
    }
    return t;
}

// Shared body for the matmul benchmarks: N x N times N x N.
template <Tensor (*MatmulFn)(const Tensor&, const Tensor&)>
void run_matmul(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const Tensor a = random_tensor({n, n}, 1);
    const Tensor b = random_tensor({n, n}, 2);

    for (auto _ : state) {
        Tensor c = MatmulFn(a, b);
        benchmark::DoNotOptimize(c.data());
    }

    // Each output element needs N multiplies and N adds: 2 * N^3 in total.
    const double flops_per_iter =
        2.0 * static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);
    const double total_flops = flops_per_iter * static_cast<double>(state.iterations());
    state.counters["FLOPS"] = benchmark::Counter(total_flops, benchmark::Counter::kIsRate);
}

void BM_MatmulNaive(benchmark::State& state) { run_matmul<ops::matmul_naive>(state); }
BENCHMARK(BM_MatmulNaive)->Arg(128)->Arg(256)->Arg(512)->Arg(1024)->Unit(benchmark::kMillisecond);

void BM_MatmulBlocked(benchmark::State& state) { run_matmul<ops::matmul_blocked>(state); }
BENCHMARK(BM_MatmulBlocked)->Arg(128)->Arg(256)->Arg(512)->Arg(1024)->Unit(benchmark::kMillisecond);

// ops::matmul: the packed AVX2/FMA micro-kernel in native builds. Pinned to
// one thread so it stays comparable with naive/blocked and earlier results.
void BM_MatmulPacked(benchmark::State& state) {
    kestrel::set_num_threads(1);
    run_matmul<ops::matmul>(state);
}
BENCHMARK(BM_MatmulPacked)->Arg(128)->Arg(256)->Arg(512)->Arg(1024)->Unit(benchmark::kMillisecond);

// Packed matmul with an explicit thread count: args are {N, threads}.
// UseRealTime: with several threads, CPU time adds up every thread's time,
// so only wall-clock time says how long the caller waited.
void BM_MatmulThreads(benchmark::State& state) {
    kestrel::set_num_threads(static_cast<int>(state.range(1)));
    run_matmul<ops::matmul>(state);
}
BENCHMARK(BM_MatmulThreads)
    ->ArgNames({"N", "threads"})
    ->ArgsProduct({{512, 1024, 2048}, {1, 6, 16}})
    ->UseRealTime()
    ->Unit(benchmark::kMillisecond);

// Decode-style GEMV through ops::matmul (M == 1): x[1, 4096] * W[4096, N].
// Args are {N, threads}. W is 64 MiB (N = 4096) or 172 MiB (N = 11008), far
// larger than L3, so this measures how fast W streams from memory. The BW
// counter is weight bytes read per second (K * N * 4 per call); compare it
// with BM_StreamRead.
void BM_Gemv(benchmark::State& state) {
    constexpr std::size_t k = 4096;
    const auto n = static_cast<std::size_t>(state.range(0));
    kestrel::set_num_threads(static_cast<int>(state.range(1)));
    const Tensor x = random_tensor({1, k}, 6);
    const Tensor w = random_tensor({k, n}, 7);

    for (auto _ : state) {
        Tensor y = ops::matmul(x, w);
        benchmark::DoNotOptimize(y.data());
    }

    const double weight_bytes = static_cast<double>(k) * static_cast<double>(n) * sizeof(float);
    state.counters["BW"] = benchmark::Counter(
        weight_bytes * static_cast<double>(state.iterations()), benchmark::Counter::kIsRate);
}
BENCHMARK(BM_Gemv)
    ->ArgNames({"N", "threads"})
    ->ArgsProduct({{4096, 11008}, {1, 2, 4, 6, 8, 16}})
    ->UseRealTime()
    ->Unit(benchmark::kMicrosecond);

// Row-dot matvec on [out, in] weights: W[N, 4096] * x[4096]. Same weight
// bytes as BM_Gemv with the same N, so the BW counters compare directly.
void BM_Matvec(benchmark::State& state) {
    constexpr std::size_t in = 4096;
    const auto out = static_cast<std::size_t>(state.range(0));
    kestrel::set_num_threads(static_cast<int>(state.range(1)));
    const Tensor w = random_tensor({out, in}, 8);
    const Tensor x = random_tensor({in}, 9);

    for (auto _ : state) {
        Tensor y = ops::matvec(w, x);
        benchmark::DoNotOptimize(y.data());
    }

    const double weight_bytes = static_cast<double>(in) * static_cast<double>(out) * sizeof(float);
    state.counters["BW"] = benchmark::Counter(
        weight_bytes * static_cast<double>(state.iterations()), benchmark::Counter::kIsRate);
}
BENCHMARK(BM_Matvec)
    ->ArgNames({"N", "threads"})
    ->ArgsProduct({{4096, 11008}, {1, 6}})
    ->UseRealTime()
    ->Unit(benchmark::kMicrosecond);

void BM_Softmax(benchmark::State& state) {
    const Tensor x = random_tensor({64, 4096}, 3);
    for (auto _ : state) {
        Tensor y = ops::softmax(x);
        benchmark::DoNotOptimize(y.data());
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(x.numel()));
}
BENCHMARK(BM_Softmax)->Unit(benchmark::kMicrosecond);

void BM_Rmsnorm(benchmark::State& state) {
    const Tensor x = random_tensor({64, 4096}, 4);
    const Tensor weight = random_tensor({4096}, 5);
    for (auto _ : state) {
        Tensor y = ops::rmsnorm(x, weight);
        benchmark::DoNotOptimize(y.data());
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(x.numel()));
}
BENCHMARK(BM_Rmsnorm)->Unit(benchmark::kMicrosecond);

}  // namespace

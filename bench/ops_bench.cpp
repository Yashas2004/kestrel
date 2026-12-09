#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "kestrel/ops.hpp"
#include "kestrel/quant.hpp"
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

// Number of weight copies to cycle through so each iteration reads from DRAM,
// as a decode step does, rather than from the 20 MiB L3: at least 160 MB in all.
std::size_t copies_to_defeat_cache(std::size_t bytes_per_copy) {
    constexpr std::size_t kTotalBytes = 160u * 1000u * 1000u;
    return (kTotalBytes + bytes_per_copy - 1) / bytes_per_copy;
}

// Q8_0 weights [out, in] times a pre-quantized activation; BW counts weight
// bytes read (34 bytes per 32 weights). Shapes are TinyLlama's ffn_down
// [2048, 5632] and output [32000, 2048]. Weights are cycled through enough
// copies to exceed L3 (see copies_to_defeat_cache).
void BM_MatvecQ8_0(benchmark::State& state) {
    const auto out = static_cast<std::size_t>(state.range(0));
    const auto in = static_cast<std::size_t>(state.range(1));
    kestrel::set_num_threads(static_cast<int>(state.range(2)));
    const Tensor w_float = random_tensor({out, in}, 10);
    const Tensor x_float = random_tensor({in}, 11);
    const std::size_t blocks_per_row = in / kestrel::kQ8_0BlockValues;
    std::vector<kestrel::BlockQ8_0> w(out * blocks_per_row);
    for (std::size_t o = 0; o < out; ++o) {
        ops::quantize_row_q8_0(w_float.data() + o * in, w.data() + o * blocks_per_row, in);
    }
    const std::size_t weight_bytes = w.size() * sizeof(kestrel::BlockQ8_0);
    const std::vector<std::vector<kestrel::BlockQ8_0>> copies(copies_to_defeat_cache(weight_bytes),
                                                              w);
    std::vector<kestrel::BlockQ8_0> x(blocks_per_row);
    ops::quantize_row_q8_0(x_float.data(), x.data(), in);
    std::vector<float> y(out);

    std::size_t next = 0;
    for (auto _ : state) {
        ops::matvec_q8_0(copies[next].data(), x.data(), y.data(), out, in);
        benchmark::DoNotOptimize(y.data());
        benchmark::ClobberMemory();
        next = (next + 1) % copies.size();
    }

    state.counters["BW"] = benchmark::Counter(
        static_cast<double>(weight_bytes) * static_cast<double>(state.iterations()),
        benchmark::Counter::kIsRate);
}
BENCHMARK(BM_MatvecQ8_0)
    ->ArgNames({"out", "in", "threads"})
    ->Args({2048, 5632, 1})
    ->Args({2048, 5632, 6})
    ->Args({32000, 2048, 1})
    ->Args({32000, 2048, 6})
    ->UseRealTime()
    ->Unit(benchmark::kMicrosecond);

// The f32 matvec on the same shapes and with the same cache defeat, for
// comparison (4 bytes per weight).
void BM_MatvecF32Shapes(benchmark::State& state) {
    const auto out = static_cast<std::size_t>(state.range(0));
    const auto in = static_cast<std::size_t>(state.range(1));
    kestrel::set_num_threads(static_cast<int>(state.range(2)));
    const Tensor w = random_tensor({out, in}, 12);
    const std::vector<float> w_values(w.data(), w.data() + out * in);
    const std::size_t weight_bytes = out * in * sizeof(float);
    const std::vector<std::vector<float>> copies(copies_to_defeat_cache(weight_bytes), w_values);
    const Tensor x = random_tensor({in}, 13);
    std::vector<float> y(out);

    std::size_t next = 0;
    for (auto _ : state) {
        ops::matvec(copies[next].data(), x.data(), y.data(), out, in);
        benchmark::DoNotOptimize(y.data());
        benchmark::ClobberMemory();
        next = (next + 1) % copies.size();
    }

    state.counters["BW"] = benchmark::Counter(
        static_cast<double>(weight_bytes) * static_cast<double>(state.iterations()),
        benchmark::Counter::kIsRate);
}
BENCHMARK(BM_MatvecF32Shapes)
    ->ArgNames({"out", "in", "threads"})
    ->Args({2048, 5632, 1})
    ->Args({2048, 5632, 6})
    ->Args({32000, 2048, 1})
    ->Args({32000, 2048, 6})
    ->UseRealTime()
    ->Unit(benchmark::kMicrosecond);

// Quantizing one activation vector, done once per matvec input.
void BM_QuantizeRowQ8_0(benchmark::State& state) {
    const auto n = static_cast<std::size_t>(state.range(0));
    const Tensor x = random_tensor({n}, 14);
    std::vector<kestrel::BlockQ8_0> blocks(n / kestrel::kQ8_0BlockValues);
    for (auto _ : state) {
        ops::quantize_row_q8_0(x.data(), blocks.data(), n);
        benchmark::DoNotOptimize(blocks.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(n));
}
BENCHMARK(BM_QuantizeRowQ8_0)->Arg(2048)->Arg(5632)->Unit(benchmark::kMicrosecond);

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

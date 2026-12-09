#include "kestrel/ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define KESTREL_HAVE_AVX2_FMA 1
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace kestrel::ops {

namespace {

// Formats a shape as "[2, 3]" for error messages.
std::string shape_to_string(const Tensor::Shape& shape) {
    std::string text = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            text += ", ";
        }
        text += std::to_string(shape[i]);
    }
    text += "]";
    return text;
}

void require_same_shape(const char* op, const Tensor& a, const Tensor& b) {
    if (a.shape() != b.shape()) {
        throw std::invalid_argument(std::string(op) + ": shape mismatch " +
                                    shape_to_string(a.shape()) + " vs " +
                                    shape_to_string(b.shape()));
    }
}

void require_ndim(const char* op, const char* name, const Tensor& t, std::size_t ndim) {
    if (t.ndim() != ndim) {
        throw std::invalid_argument(std::string(op) + ": " + name + " must be " +
                                    std::to_string(ndim) + "D, got shape " +
                                    shape_to_string(t.shape()));
    }
}

// Checks a [M, K] x [K, N] matmul and returns {M, K, N}.
struct MatmulDims {
    std::size_t m;
    std::size_t k;
    std::size_t n;
};

MatmulDims check_matmul_shapes(const char* op, const Tensor& a, const Tensor& b) {
    require_ndim(op, "a", a, 2);
    require_ndim(op, "b", b, 2);
    if (b.shape()[0] != a.shape()[1]) {
        throw std::invalid_argument(std::string(op) + ": inner dimensions differ, " +
                                    shape_to_string(a.shape()) + " x " +
                                    shape_to_string(b.shape()));
    }
    return MatmulDims{a.shape()[0], a.shape()[1], b.shape()[1]};
}

// Block sizes for the cache-blocked matmul. Each block of work multiplies a
// kBlockM x kBlockK tile of A by a kBlockK x kBlockN tile of B into a
// kBlockM x kBlockN tile of C. With floats (4 bytes) that is:
//
//   C tile: 64 x 64  =  16 KiB  -> fits in L1 data cache (48 KiB on the dev
//                                   machine) with room to spare, so the C row
//                                   being updated stays in L1 across the k loop.
//   B tile: 256 x 64 =  64 KiB  -> too big for L1 but well inside L2
//                                   (1.25 MiB). It is re-read once for every
//                                   row i of the tile, so those re-reads hit L2
//                                   instead of main memory.
//   A tile: 64 x 256 =  64 KiB  -> each A element is loaded once per j-tile
//                                   and kept in a register for the inner loop.
//
// Together A, B and C tiles are ~144 KiB, comfortably inside L2. A row of the
// B tile and of the C tile is 64 floats = 256 bytes = 4 cache lines, long
// enough for SIMD and the hardware prefetcher to be effective.
constexpr std::size_t kBlockM = 64;
constexpr std::size_t kBlockK = 256;
constexpr std::size_t kBlockN = 64;

// Inner kernel: C[i0:i_end, j0:j_end] += A[i0:i_end, k0:k_end] * B[k0:k_end, j0:j_end].
// lda/ldb/ldc are row lengths (the leading dimension) of each full matrix.
//
// __restrict__ promises the compiler that A, B and C do not overlap, so a
// store to C cannot change a value already loaded from A or B. Without it the
// compiler must assume they might alias and is much more reluctant to
// vectorize the j loop.
void matmul_tile(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                 std::size_t lda, std::size_t ldb, std::size_t ldc, std::size_t i0,
                 std::size_t i_end, std::size_t k0, std::size_t k_end, std::size_t j0,
                 std::size_t j_end) {
    for (std::size_t i = i0; i < i_end; ++i) {
        for (std::size_t k = k0; k < k_end; ++k) {
            const float a_ik = A[i * lda + k];
            for (std::size_t j = j0; j < j_end; ++j) {
                C[i * ldc + j] += a_ik * B[k * ldb + j];
            }
        }
    }
}

// Cache-blocked matmul without packing or SIMD intrinsics (see matmul_tile).
Tensor matmul_blocked_impl(const Tensor& a, const Tensor& b, const MatmulDims& dims) {
    const std::size_t M = dims.m;
    const std::size_t K = dims.k;
    const std::size_t N = dims.n;

    Tensor out(Tensor::Shape{M, N});  // starts at zero, tiles accumulate into it

    // Walk the output in tiles. The last tile in each direction may be
    // smaller than the block size when a dimension is not a multiple of it;
    // std::min clamps the tile end to the matrix edge.
    for (std::size_t i0 = 0; i0 < M; i0 += kBlockM) {
        const std::size_t i_end = std::min(i0 + kBlockM, M);
        for (std::size_t k0 = 0; k0 < K; k0 += kBlockK) {
            const std::size_t k_end = std::min(k0 + kBlockK, K);
            for (std::size_t j0 = 0; j0 < N; j0 += kBlockN) {
                const std::size_t j_end = std::min(j0 + kBlockN, N);
                matmul_tile(a.data(), b.data(), out.data(), K, N, N, i0, i_end, k0, k_end, j0,
                            j_end);
            }
        }
    }
    return out;
}

// Below this many multiply-adds (M * N * K) matmul runs on one thread.
// 64^3 = 262,144 multiply-adds take roughly 4 microseconds on one core at
// ~120 GFLOP/s. Starting an OpenMP team and the barrier after every packed
// block each cost a few microseconds, so threading a problem this size
// spends about as long coordinating as computing.
constexpr std::size_t kParallelMinWork = 64 * 64 * 64;

// ---------------------------------------------------------------------------
// GEMV fast path for M == 1 (one token during decode): y[1, N] = x[1, K] * W[K, N].
//
// Each weight is used exactly once, so there is no reuse for packing or
// register blocking to exploit: the time is set by how fast W streams in from
// memory. This path skips packing and just streams W.

// Columns of y per work unit. A multiple of 64 floats (256 bytes, 4 cache
// lines), so each unit reads 1 KiB contiguous runs of every W row.
constexpr std::size_t kGemvChunk = 256;
static_assert(kGemvChunk % 64 == 0, "kGemvChunk must be a multiple of 64 floats");

// y[j0 : j0 + width] = x * W[:, j0 : j0 + width] (width <= kGemvChunk).
//
// The unit accumulates into a local 64-byte-aligned buffer and writes y once
// at the end. Tensor storage is only guaranteed 16-byte alignment, so a
// chunk boundary in y could fall inside a cache line; because each unit
// touches y just once, two threads can never fight over a line of y inside
// the K loop (no false sharing), whatever y's alignment.
void gemv_chunk(const float* x, const float* W, std::size_t K, std::size_t N, std::size_t j0,
                std::size_t width, float* y) {
    alignas(64) float acc[kGemvChunk] = {};

    for (std::size_t k = 0; k < K; ++k) {
        const float x_k = x[k];
        const float* w_row = W + k * N + j0;
        std::size_t j = 0;
#if defined(KESTREL_HAVE_AVX2_FMA)
        const __m256 x_vec = _mm256_set1_ps(x_k);
        for (; j + 8 <= width; j += 8) {
            const __m256 w_vec = _mm256_loadu_ps(w_row + j);
            const __m256 sum = _mm256_fmadd_ps(x_vec, w_vec, _mm256_load_ps(acc + j));
            _mm256_store_ps(acc + j, sum);
        }
#endif
        // Scalar tail (and the whole loop without AVX2/FMA).
        for (; j < width; ++j) {
            acc[j] += x_k * w_row[j];
        }
    }

    for (std::size_t j = 0; j < width; ++j) {
        y[j0 + j] = acc[j];
    }
}

Tensor gemv_impl(const Tensor& a, const Tensor& b, const MatmulDims& dims) {
    const std::size_t K = dims.k;
    const std::size_t N = dims.n;
    Tensor out(Tensor::Shape{1, N});
    if (K == 0 || N == 0) {
        return out;
    }

    const float* x = a.data();
    const float* W = b.data();
    float* y = out.data();
    const std::size_t num_chunks = (N + kGemvChunk - 1) / kGemvChunk;
    // Same threshold as matmul, counted in weights: below 64^3 = 262,144
    // weights (1 MiB), W fits in L2/L3 and one thread finishes in a few
    // microseconds, about the cost of starting the thread team.
    [[maybe_unused]] const bool use_threads = K * N >= kParallelMinWork;

    // Each thread owns whole column chunks of y for all of K, so threads
    // never write the same output and need no synchronization. Chunk
    // boundaries do not depend on the thread count, so results are
    // bit-for-bit identical for any number of threads. dynamic, 1 for the
    // same reason as matmul: P-cores and E-cores finish chunks at different
    // speeds.
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (use_threads)
#endif
    for (std::size_t chunk = 0; chunk < num_chunks; ++chunk) {
        const std::size_t j0 = chunk * kGemvChunk;
        gemv_chunk(x, W, K, N, j0, std::min(kGemvChunk, N - j0), y);
    }
    return out;
}

#if defined(KESTREL_HAVE_AVX2_FMA)

// ---------------------------------------------------------------------------
// Packed, register-blocked matmul (BLIS / GotoBLAS structure).
//
// Micro-kernel size: a 6 x 16 block of C lives in 12 AVX2 registers
// (6 rows x 2 registers of 8 floats) for the whole K loop. Each step loads
// 16 floats of B (2 registers), broadcasts 6 floats of A, and does 12 FMAs.
// That is 8 loads for 12 FMAs instead of 2 loads + 1 store per FMA in the
// blocked kernel, and 12 accumulators + 2 B registers + 1 A register = 15 of
// the 16 YMM registers.
constexpr std::size_t kMR = 6;
constexpr std::size_t kNR = 16;

// Cache blocking around the micro-kernel (dev machine: L1d 48 KiB, L2 1.25 MiB,
// L3 20 MiB shared):
//
//   kKC = 256: depth of one packed panel. One B micro-panel is KC x NR =
//              256 x 16 floats = 16 KiB and one A micro-panel is MR x KC =
//              6 KiB; together they sit in L1 while the micro-kernel streams
//              through them.
//   kMC = 72:  rows of A packed at a time (a multiple of MR). The packed A
//              block is MC x KC = 72 x 256 floats = 72 KiB, which stays in L2
//              and is reused for every NR-wide column panel of B.
//   kNC = 4080: columns of B packed at a time (a multiple of NR). The packed B
//              block is KC x NC = 256 x 4080 floats ~= 4 MiB, which stays in
//              L3 and is reused for every MC-row block of A.
constexpr std::size_t kMC = 72;
constexpr std::size_t kKC = 256;
constexpr std::size_t kNC = 4080;
static_assert(kMC % kMR == 0, "kMC must be a multiple of kMR");
static_assert(kNC % kNR == 0, "kNC must be a multiple of kNR");

std::size_t round_up(std::size_t value, std::size_t multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

// A grow-only float buffer aligned to 64 bytes (one cache line, and enough
// for aligned 32-byte AVX loads). Freed automatically when it is destroyed.
class AlignedBuffer {
   public:
    // Returns storage for at least `count` floats. Reallocates only when the
    // buffer is too small; the old contents are not kept.
    float* reserve(std::size_t count) {
        if (count > capacity_) {
            // std::aligned_alloc needs the byte size to be a multiple of the alignment.
            const std::size_t bytes = round_up(count * sizeof(float), kAlignment);
            void* raw = std::aligned_alloc(kAlignment, bytes);
            if (raw == nullptr) {
                throw std::bad_alloc();
            }
            ptr_.reset(static_cast<float*>(raw));
            capacity_ = bytes / sizeof(float);
        }
        return ptr_.get();
    }

   private:
    static constexpr std::size_t kAlignment = 64;

    struct FreeDeleter {
        void operator()(float* p) const { std::free(p); }
    };
    std::unique_ptr<float, FreeDeleter> ptr_;
    std::size_t capacity_ = 0;
};

// Copies one NR-wide column panel of B into dst: kc rows of `width` columns
// starting at `b` (row length ldb). Stored row by row, NR floats per row,
// so the micro-kernel reads it front to back. Columns past `width` (the
// ragged right edge of B) are filled with zero, so the micro-kernel can
// always read a full panel.
void pack_b_panel(const float* b, std::size_t ldb, std::size_t kc, std::size_t width, float* dst) {
    for (std::size_t p = 0; p < kc; ++p) {
        const float* src_row = b + p * ldb;
        for (std::size_t j = 0; j < width; ++j) {
            dst[j] = src_row[j];
        }
        for (std::size_t j = width; j < kNR; ++j) {
            dst[j] = 0.0f;
        }
        dst += kNR;
    }
}

// Copies the mc x kc block of A starting at `a` (row length lda) into
// MR-tall row panels. Panel p holds rows [p*MR, p*MR + MR), stored column by
// column: for each of the kc columns, MR consecutive floats (one per row).
// Rows past mc are filled with zero.
void pack_a(const float* a, std::size_t lda, std::size_t mc, std::size_t kc, float* dst) {
    for (std::size_t i0 = 0; i0 < mc; i0 += kMR) {
        const std::size_t height = std::min(kMR, mc - i0);
        for (std::size_t p = 0; p < kc; ++p) {
            for (std::size_t i = 0; i < height; ++i) {
                dst[i] = a[(i0 + i) * lda + p];
            }
            for (std::size_t i = height; i < kMR; ++i) {
                dst[i] = 0.0f;
            }
            dst += kMR;
        }
    }
}

// C[0:6, 0:16] += A_panel (6 x kc) * B_panel (kc x 16).
// a: packed A micro-panel, b: packed B micro-panel (64-byte aligned),
// c: top-left of the C block, ldc: row length of C.
// C is loaded once before the K loop and stored once after it.
void micro_kernel_6x16(std::size_t kc, const float* __restrict__ a, const float* __restrict__ b,
                       float* __restrict__ c, std::size_t ldc) {
    __m256 acc[kMR][2];
    for (std::size_t i = 0; i < kMR; ++i) {
        acc[i][0] = _mm256_loadu_ps(c + i * ldc);
        acc[i][1] = _mm256_loadu_ps(c + i * ldc + 8);
    }

    for (std::size_t p = 0; p < kc; ++p) {
        const __m256 b_lo = _mm256_load_ps(b + p * kNR);
        const __m256 b_hi = _mm256_load_ps(b + p * kNR + 8);
        for (std::size_t i = 0; i < kMR; ++i) {
            const __m256 a_i = _mm256_broadcast_ss(a + p * kMR + i);
            acc[i][0] = _mm256_fmadd_ps(a_i, b_lo, acc[i][0]);
            acc[i][1] = _mm256_fmadd_ps(a_i, b_hi, acc[i][1]);
        }
    }

    for (std::size_t i = 0; i < kMR; ++i) {
        _mm256_storeu_ps(c + i * ldc, acc[i][0]);
        _mm256_storeu_ps(c + i * ldc + 8, acc[i][1]);
    }
}

// Edge version: the C block is only mr x nr (mr <= 6, nr <= 16). Copies the
// valid part of C into a full 6 x 16 scratch block, runs the normal kernel on
// it, and copies the valid part back. The packed panels are zero-padded, so
// the extra rows and columns just compute zeros that are thrown away.
void micro_kernel_edge(std::size_t kc, const float* a, const float* b, float* c, std::size_t ldc,
                       std::size_t mr, std::size_t nr) {
    alignas(64) float scratch[kMR * kNR] = {};
    for (std::size_t i = 0; i < mr; ++i) {
        for (std::size_t j = 0; j < nr; ++j) {
            scratch[i * kNR + j] = c[i * ldc + j];
        }
    }

    micro_kernel_6x16(kc, a, b, scratch, kNR);

    for (std::size_t i = 0; i < mr; ++i) {
        for (std::size_t j = 0; j < nr; ++j) {
            c[i * ldc + j] = scratch[i * kNR + j];
        }
    }
}

Tensor matmul_packed_impl(const Tensor& a, const Tensor& b, const MatmulDims& dims) {
    const std::size_t M = dims.m;
    const std::size_t K = dims.k;
    const std::size_t N = dims.n;

    Tensor out(Tensor::Shape{M, N});  // starts at zero; every pc block accumulates into it
    if (M == 0 || N == 0 || K == 0) {
        return out;
    }

    const float* A = a.data();
    const float* B = b.data();
    float* C = out.data();

    const std::size_t kc_max = std::min(kKC, K);
    const std::size_t num_a_panels = (M + kMR - 1) / kMR;
    const std::size_t num_ic_blocks = (M + kMC - 1) / kMC;
    [[maybe_unused]] const bool use_threads = M * N * K >= kParallelMinWork;

    // Both packed buffers are shared by all threads.
    //
    // Work is split over (ic, jr) tile pairs, so several threads work on the
    // same MC-row block of A at once, each against a different NR-wide panel
    // of B. Two ways to give them packed A:
    //
    //   (a) each thread packs the A block of whatever tile it takes into a
    //       private buffer. With dynamic scheduling, consecutive tiles of
    //       one A block go to different threads, so the same A block gets
    //       repacked up to ceil(N / NR) times per K block: wasted copying
    //       that grows with N.
    //   (b) all threads pack all of A for the current K block together, once,
    //       then compute. Every A element is packed exactly once. The cost is
    //       a shared buffer of round_up(M, MR) x KC floats (M KiB, e.g. 2 MiB
    //       for M = 2048) that lives in L3 instead of each core's L2; the
    //       72 KiB block a tile actually uses is pulled into that core's L2
    //       on first use and reused for the tile's whole ir loop.
    //
    // We use (b): it never does redundant work, and the extra memory is small
    // next to the matrices themselves.
    //
    // The buffers are kept between calls (per calling thread) instead of
    // allocated per call. Together they are about 1 MiB at N = 512; glibc
    // returns memory that large to the OS when it is freed, so a fresh
    // allocation every call paid for page faults and page zeroing each time,
    // which cost ~20% of a single-threaded 512^3 matmul. The memory stays
    // allocated until the calling thread exits: M KiB for A plus up to 4 MiB
    // for B.
    //
    // thread_local resolves to the *current* thread's copy, and OpenMP
    // workers are different threads, so take plain pointers here and use
    // only those inside the parallel region.
    thread_local AlignedBuffer packed_a_storage;
    thread_local AlignedBuffer packed_b_storage;
    float* const packed_a = packed_a_storage.reserve(num_a_panels * kMR * kc_max);
    float* const packed_b = packed_b_storage.reserve(kc_max * round_up(std::min(kNC, N), kNR));

    // One parallel region for the whole call. Every thread runs the jc and pc
    // loops itself (same values, same order); the `omp for` loops inside
    // divide the work, and their implicit barriers keep the threads in step.
#ifdef _OPENMP
#pragma omp parallel if (use_threads)
#endif
    {
        for (std::size_t jc = 0; jc < N; jc += kNC) {
            const std::size_t nc = std::min(kNC, N - jc);
            const std::size_t num_b_panels = (nc + kNR - 1) / kNR;
            const std::size_t num_tiles = num_ic_blocks * num_b_panels;

            for (std::size_t pc = 0; pc < K; pc += kKC) {
                const std::size_t kc = std::min(kKC, K - pc);

                // Pack B and A cooperatively, one panel per iteration. The B
                // loop has nowait because packing A does not depend on it; the
                // barrier at the end of the A loop then guarantees both are
                // complete before any thread starts computing.
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                for (std::size_t panel = 0; panel < num_b_panels; ++panel) {
                    const std::size_t j0 = panel * kNR;
                    pack_b_panel(B + pc * N + jc + j0, N, kc, std::min(kNR, nc - j0),
                                 packed_b + panel * kc * kNR);
                }

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (std::size_t panel = 0; panel < num_a_panels; ++panel) {
                    const std::size_t i0 = panel * kMR;
                    pack_a(A + i0 * K + pc, K, std::min(kMR, M - i0), kc,
                           packed_a + panel * kc * kMR);
                }

                // Each tile is one MC-row block of A times one NR-wide panel
                // of B, and writes its own MC x NR block of C. Tiles are
                // numbered row-block by row-block, so threads that pick up
                // neighbouring tiles share the same A block.
                //
                // dynamic, 1: a thread takes the next tile as soon as it
                // finishes one. This CPU mixes fast P-cores with slower
                // E-cores (and hyperthreads that share a core's FMA units),
                // so equal-sized tiles finish at very different times.
                // schedule(static) would give each thread a fixed equal share
                // up front, and every thread would then wait at the barrier
                // for the slowest core to finish its share. With many small
                // tiles (N = 512 gives 8 x 32 = 256 of them) dynamic can keep
                // every core busy until the end. Its cost is one atomic
                // counter update per tile, tiny next to the tile's work.
                //
                // The implicit barrier at the end also matters: no thread
                // may repack A or B for the next pc while others still read it.
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (std::size_t tile = 0; tile < num_tiles; ++tile) {
                    const std::size_t ic = (tile / num_b_panels) * kMC;
                    const std::size_t jr = (tile % num_b_panels) * kNR;
                    const std::size_t mc = std::min(kMC, M - ic);
                    const std::size_t nr = std::min(kNR, nc - jr);
                    const float* b_panel = packed_b + (jr / kNR) * kc * kNR;

                    for (std::size_t ir = 0; ir < mc; ir += kMR) {
                        const std::size_t mr = std::min(kMR, mc - ir);
                        const float* a_panel = packed_a + ((ic + ir) / kMR) * kc * kMR;
                        float* c_block = C + (ic + ir) * N + (jc + jr);

                        if (mr == kMR && nr == kNR) {
                            micro_kernel_6x16(kc, a_panel, b_panel, c_block, N);
                        } else {
                            micro_kernel_edge(kc, a_panel, b_panel, c_block, N, mr, nr);
                        }
                    }
                }
            }
        }
    }
    return out;
}

#endif  // KESTREL_HAVE_AVX2_FMA

// ---------------------------------------------------------------------------
// Row-dot matvec for weights stored [out, in] (the llama2.c layout):
// y[o] = dot(W[o, :], x).

// Dot product of two length-n float arrays. With AVX2/FMA it keeps four
// independent 8-wide accumulators: one accumulator would make every FMA wait
// for the previous one (4-cycle latency), and for small matrices that stay in
// cache that latency, not memory, would set the speed.
float dot(const float* __restrict__ a, const float* __restrict__ b, std::size_t n) {
    std::size_t i = 0;
    float total = 0.0f;
#if defined(KESTREL_HAVE_AVX2_FMA)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    // Add the four accumulators, then the 8 lanes of the result.
    const __m256 sum4 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, sum4);
    for (std::size_t lane = 0; lane < 8; ++lane) {
        total += lanes[lane];
    }
#endif
    // Scalar tail (and the whole loop without AVX2/FMA).
    for (; i < n; ++i) {
        total += a[i] * b[i];
    }
    return total;
}

}  // namespace

void add(const float* a, const float* b, float* out, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

Tensor add(const Tensor& a, const Tensor& b) {
    require_same_shape("add", a, b);
    Tensor out(a.shape());
    add(a.data(), b.data(), out.data(), a.numel());
    return out;
}

Tensor mul(const Tensor& a, const Tensor& b) {
    require_same_shape("mul", a, b);
    Tensor out(a.shape());
    for (std::size_t i = 0; i < a.numel(); ++i) {
        out.data()[i] = a.data()[i] * b.data()[i];
    }
    return out;
}

Tensor matmul_naive(const Tensor& a, const Tensor& b) {
    const MatmulDims dims = check_matmul_shapes("matmul_naive", a, b);
    const std::size_t M = dims.m;
    const std::size_t K = dims.k;
    const std::size_t N = dims.n;

    const float* A = a.data();
    const float* B = b.data();
    Tensor out(Tensor::Shape{M, N});  // starts at zero, we accumulate into it
    float* C = out.data();

    // Loop order i-k-j rather than the textbook i-j-k.
    //
    // In i-j-k, the innermost loop walks k, reading B[k][j] for k = 0, 1, 2...
    // Those elements are N floats apart in memory (one per row of B), so every
    // step touches a different cache line and the cache gets little reuse.
    //
    // In i-k-j, the innermost loop walks j instead. A[i][k] is fixed for the
    // whole loop, and both B[k][j] and C[i][j] are read one element after the
    // next along a row, which is contiguous memory. That uses every float of
    // each cache line fetched, lets the hardware prefetcher stream rows ahead,
    // and is easy for the compiler to vectorize.
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t k = 0; k < K; ++k) {
            const float a_ik = A[i * K + k];
            for (std::size_t j = 0; j < N; ++j) {
                C[i * N + j] += a_ik * B[k * N + j];
            }
        }
    }
    return out;
}

Tensor matmul_blocked(const Tensor& a, const Tensor& b) {
    const MatmulDims dims = check_matmul_shapes("matmul_blocked", a, b);
    return matmul_blocked_impl(a, b, dims);
}

Tensor matmul(const Tensor& a, const Tensor& b) {
    const MatmulDims dims = check_matmul_shapes("matmul", a, b);
    if (dims.m == 1) {
        // A single row (decode): memory-bound, packing would only add work.
        return gemv_impl(a, b, dims);
    }
#if defined(KESTREL_HAVE_AVX2_FMA)
    return matmul_packed_impl(a, b, dims);
#else
    // Built without AVX2/FMA (e.g. a Debug build without -march=native):
    // fall back to the portable cache-blocked version.
    return matmul_blocked_impl(a, b, dims);
#endif
}

// matvec threads at a much smaller size than matmul (64^3). In a decode
// loop, matvec calls come back to back, so libgomp's worker threads are
// still spin-waiting from the previous call and join a new parallel region
// in well under a microsecond; the "starting a team costs microseconds"
// argument behind kParallelMinWork does not apply. Measured on stories15M
// (288x288 and 768x288 matrices, 83K-221K multiply-adds) at 6 threads:
// threshold 64^3 gave 531 tok/s, 32Ki gave 783, 8Ki gave 776; 1 thread was
// unchanged. A coarse sweep on one model, so a starting point, not a tuned
// value.
constexpr std::size_t kMatvecParallelMinWork = 32 * 1024;

void matvec(const float* W, const float* x, float* y, std::size_t out, std::size_t in) {
    // Each thread takes a contiguous range of output rows (schedule(static)).
    // Unlike the column-chunk gemv, a row's result is written to y exactly
    // once, after its whole dot product is done. Two threads only share a
    // cache line of y where their ranges meet, and each writes that line a
    // handful of times per call, so false sharing costs nothing measurable.
    // static (not dynamic) is fine: every row is the same amount of work, and
    // with no reuse between rows there is nothing for a smarter split to gain.
    [[maybe_unused]] const bool use_threads = out * in >= kMatvecParallelMinWork;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (use_threads)
#endif
    for (std::size_t o = 0; o < out; ++o) {
        y[o] = dot(W + o * in, x, in);
    }
}

Tensor matvec(const Tensor& W, const Tensor& x) {
    require_ndim("matvec", "W", W, 2);
    require_ndim("matvec", "x", x, 1);
    const std::size_t out = W.shape()[0];
    const std::size_t in = W.shape()[1];
    if (x.shape()[0] != in) {
        throw std::invalid_argument("matvec: W " + shape_to_string(W.shape()) +
                                    " needs x of length " + std::to_string(in) + ", got " +
                                    shape_to_string(x.shape()));
    }
    Tensor y(Tensor::Shape{out});
    matvec(W.data(), x.data(), y.data(), out, in);
    return y;
}

Tensor softmax(const Tensor& x) {
    require_ndim("softmax", "x", x, 2);
    const std::size_t rows = x.shape()[0];
    const std::size_t cols = x.shape()[1];
    Tensor out(x.shape());

    for (std::size_t r = 0; r < rows; ++r) {
        const float* in_row = x.data() + r * cols;
        float* out_row = out.data() + r * cols;

        // Subtracting the row max makes the largest exponent exp(0) = 1, so
        // exp() can't overflow to inf for large inputs. The result is
        // unchanged because the factor exp(-max) cancels in the division.
        float row_max = -INFINITY;
        for (std::size_t c = 0; c < cols; ++c) {
            if (in_row[c] > row_max) {
                row_max = in_row[c];
            }
        }

        // Accumulate in double: adding thousands of floats one at a time
        // loses precision as the running total grows.
        double sum = 0.0;
        for (std::size_t c = 0; c < cols; ++c) {
            out_row[c] = std::exp(in_row[c] - row_max);
            sum += static_cast<double>(out_row[c]);
        }

        for (std::size_t c = 0; c < cols; ++c) {
            out_row[c] = static_cast<float>(static_cast<double>(out_row[c]) / sum);
        }
    }
    return out;
}

void rmsnorm(const float* x, const float* weight, float* out, std::size_t dim, float eps) {
    // Accumulate in double for the same reason as softmax.
    double sum_squares = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const double v = static_cast<double>(x[i]);
        sum_squares += v * v;
    }
    const double mean_square = sum_squares / static_cast<double>(dim);
    const float inv_rms =
        static_cast<float>(1.0 / std::sqrt(mean_square + static_cast<double>(eps)));

    // Every x[i] is read before out[i] is written, so out may be x.
    for (std::size_t i = 0; i < dim; ++i) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

Tensor rmsnorm(const Tensor& x, const Tensor& weight, float eps) {
    require_ndim("rmsnorm", "x", x, 2);
    require_ndim("rmsnorm", "weight", weight, 1);
    const std::size_t rows = x.shape()[0];
    const std::size_t dim = x.shape()[1];
    if (weight.shape()[0] != dim) {
        throw std::invalid_argument("rmsnorm: weight shape " + shape_to_string(weight.shape()) +
                                    " does not match last dimension of x " +
                                    shape_to_string(x.shape()));
    }

    Tensor out(x.shape());
    for (std::size_t r = 0; r < rows; ++r) {
        rmsnorm(x.data() + r * dim, weight.data(), out.data() + r * dim, dim, eps);
    }
    return out;
}

Tensor silu(const Tensor& x) {
    Tensor out(x.shape());
    for (std::size_t i = 0; i < x.numel(); ++i) {
        const float v = x.data()[i];
        const float sigmoid = 1.0f / (1.0f + std::exp(-v));
        out.data()[i] = v * sigmoid;
    }
    return out;
}

}  // namespace kestrel::ops

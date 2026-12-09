# kestrel

[![CI](https://github.com/Yashas2004/kestrel/actions/workflows/ci.yml/badge.svg)](https://github.com/Yashas2004/kestrel/actions/workflows/ci.yml)

kestrel is a small LLM inference engine written from scratch in C++20. It loads Llama-architecture
models from GGUF files (F32 or Q8_0 weights) and from Karpathy's llama2.c checkpoints, memory-maps
the weights, and generates text greedily on the CPU. The hot paths are hand-written: an AVX2/FMA
packed matmul micro-kernel, row-dot matvecs for decode, and Q8_0 kernels that quantize activations
and match ggml bit for bit, all parallelized with OpenMP. Its output is checked token for token
against llama2.c and llama.cpp. There are no dependencies beyond the C++ standard library and OpenMP
(GoogleTest and Google Benchmark are fetched for tests and benchmarks).

## Build

Requirements: Linux x86-64, CMake 3.25+, Ninja, a C++20 compiler (developed with GCC 13), OpenMP
(optional). AVX2/FMA kernels are used when the build targets a CPU that has them
(`-DKESTREL_NATIVE=ON`, the default for Release); otherwise portable scalar code runs.

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release
ctest --test-dir build-release
```

| Option | Default | Effect |
|---|---|---|
| `KESTREL_NATIVE` | ON for Release | `-march=native` (AVX2, FMA, F16C) |
| `KESTREL_OPENMP` | ON | multithreaded kernels |
| `KESTREL_SANITIZE` | ON for Debug | AddressSanitizer + UndefinedBehaviorSanitizer |

A Debug build (`-DCMAKE_BUILD_TYPE=Debug`) is unoptimized and sanitized; use Release for anything
timed.

## Quick start

`tools/download_models.sh` downloads the models into `models/` (gitignored, about 1.2 GB):

- `stories15M.bin` and `tokenizer.bin`, a tiny story model in llama2.c format;
- `tinyllama-1.1b-chat-v1.0.Q8_0.gguf`, TinyLlama 1.1B Chat in GGUF Q8_0.

It also clones and builds the two reference implementations into `tools/ref/` (gitignored, used
only for verification): llama2.c and llama.cpp (CPU, Release).

```sh
tools/download_models.sh

# GGUF: the tokenizer comes from the file's metadata
./build-release/kestrel_cli --model models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf \
    --prompt "Once upon a time" --steps 40 --threads 6

# llama2.c checkpoint: needs its tokenizer.bin
./build-release/kestrel_cli --model models/stories15M.bin --tokenizer models/tokenizer.bin \
    --prompt "Once upon a time" --steps 60
```

Text streams to stdout as it is generated; speed goes to stderr. TinyLlama, 6 threads:

```text
Once upon a time, there was a young woman named Lily. She lived in a small village, surrounded by
fields and forests. Lily was a kind and gentle person, always looking for
```
```text
achieved tok/s: 38.933611
decode: 35 tokens in 0.899 s = 38.94 tok/s, 42.8 GB/s of weights (1099.4 MB per token)
```

`kestrel_cli` options:

| Flag | Meaning |
|---|---|
| `--model PATH` | llama2.c checkpoint or GGUF file (detected from the file's magic) |
| `--tokenizer PATH` | llama2.c `tokenizer.bin`; llama2.c models only |
| `--prompt TEXT` | prompt to continue (default: empty) |
| `--steps N` | positions to run, prompt included (default 256; 0 means the context size) |
| `--ctx N` | KV cache size in positions (default 2048, or the model's training context if smaller) |
| `--threads N` | threads for the kernels (default: all) |
| `--debug-logits` | print prompt/generated token ids and the top-2 logits of every step to stderr |
| `--version`, `--help` | |

Generation is greedy (argmax). It stops after `--steps` positions, or at end of sequence (EOS for
GGUF models, BOS for llama2.c models, as run.c does). `achieved tok/s` is timed from the first
token, like run.c; `decode` counts only the steps after the prompt, like llama.cpp's "eval time".

Other tools: `build-release/gguf_dump FILE [--all]` prints a GGUF file's metadata and tensor table;
`build-release/bench/kestrel_bench` runs the kernel benchmarks.

## How correctness is verified

kestrel is checked against reference implementations, not only against itself. The references
are built locally by `tools/download_models.sh`; no reference code is part of this repository.

**stories15M vs llama2.c.** For each prompt in [tests/data/stories15M_golden.txt](tests/data/stories15M_golden.txt),
kestrel's text is byte-identical to Karpathy's `run.c` (greedy, 64 steps) at 1, 6 and 16 threads, and
the prompt token ids are identical. kestrel's arithmetic is not bit-identical to run.c (FMA,
several partial sums, double-precision norm sums), so this holds because those last-bit
differences never change the argmax on these prompts.

**TinyLlama 1.1B Q8_0 vs llama.cpp.** Prompt "Once upon a time", 64 greedy tokens:

- Prompt token ids are identical (`1 9038 2501 263 931`), and so are llama-tokenize's ids for 10
  more strings: punctuation, digits, newlines, accented and CJK text, an emoji needing byte
  fallback, an unknown character, leading and double spaces. (Prompt text that spells a special
  token, such as `</s>`, is not parsed as one, as in run.c; llama.cpp parses it.)
- Stock `llama-simple` stores its KV cache in F16 (with flash attention). Its output and kestrel's
  agree for the first 31 generated tokens and then take different sides of a near-tie between
  " girl" and " person":

  | step 31 | top-1 logit | runner-up | margin |
  |---|---|---|---|
  | llama.cpp, F16 KV cache (stock) | girl 17.2488 | person 17.2332 | 0.0156 |
  | llama.cpp, F32 KV cache | person 17.3264 | girl 17.2324 | 0.0941 |
  | kestrel (F32 KV cache) | person 17.3259 | girl 17.2841 | 0.0418 |

  With its KV cache switched to F32 (a local patch, never committed), llama.cpp produces exactly
  kestrel's 64 tokens. Those are the golden tokens in
  [tests/data/tinyllama_q8_0_golden.txt](tests/data/tinyllama_q8_0_golden.txt). Logits are close
  but not bit-identical (mean top-1 difference about 0.03): ggml's elementwise ops (SiLU, softmax,
  RoPE angles) round differently.
- RoPE was checked in llama.cpp's source rather than assumed: the `llama` architecture uses ggml's
  normal mode, which rotates adjacent pairs, as kestrel does.

**Q8_0 kernels vs ggml.** Quantization (scale `amax/127` stored as fp16, round half to even) and
the dot product (the sign trick with `maddubs`, per-block FMA, ggml's lane summation order) follow
ggml's AVX2 code. A local program linked against llama.cpp's `libggml-cpu` compared them on 2,000
random rows and 1,999 matvec rows (every row-tail case of the 4-row kernel): 0 bit differences.
In the repository, tests check the SIMD kernels bit for bit against a plain scalar reference, and
check that results are identical at every thread count.

**Golden-token tests.** `ctest` runs the stories15M cases at 1 thread and at all threads, and the
TinyLlama case: tokenizer ids always, and all 64 generated tokens whenever the AVX2 kernels are
built in (skipped in a plain Debug build, where the scalar fallback would take minutes). Tests
that need a model skip cleanly when `models/` is empty.

**Build configurations.** All 98 tests pass in four configurations:

| Configuration | Purpose |
|---|---|
| Debug + ASan/UBSan | memory and undefined-behaviour errors, scalar fallback paths |
| Debug + ASan/UBSan + `-march=native` | the AVX2/F16C paths under sanitizers |
| Release, native | the configuration that is benchmarked |
| Release, `KESTREL_OPENMP=OFF` | single-threaded build compiles and behaves the same |

Unit tests cover the rest: the GGUF parser (every metadata type, alignment edge cases, every
truncation of a file throws), shape validation of models, fp16 conversion (every half value, and
all rounding cases against F16C), and the kernels against naive references.

## Performance

Machine: Intel Core i5-13450HX laptop (6 P-cores with Hyper-Threading + 4 E-cores, 16 threads,
20 MiB L3), 7 GiB of RAM visible to WSL2 on Windows, GCC 13.3, Release with `-march=native`.
Raw results and commands are in [docs/bench/](docs/bench/).

Caveats, honestly: this is one laptop under WSL2. The CPU clock is not fixed and was not measured,
and Windows schedules the threads across P and E cores. Single-thread numbers repeat within a few
percent; 6-thread numbers swing by 10 to 20% between runs. Later comparisons therefore run
variants interleaved and report medians, but differences of a few percent at 6 threads are within
noise.

### Matmul (prefill-style), single precision

N x N x N, GFLOP/s. Single-core peak is taken as 147 GFLOP/s: 2 FMA units x 8 floats x 2 FLOP x
4.6 GHz (the P-core maximum turbo in Intel's specification).

| Version | N=1024 | % of 1-core peak | Source |
|---|---|---|---|
| naive i-k-j loop, `-O3` | 19.8 | 13% | [baseline](docs/bench/baseline.txt) |
| naive, `-march=native` | 25.9 | 18% | [02-blocked](docs/bench/02-blocked.txt) |
| cache-blocked (64 x 256 x 64) | 27.1 | 18% | [03-microkernel](docs/bench/03-microkernel.txt) |
| packed A/B + AVX2/FMA 6x16 micro-kernel | 131.1 | 89% | [06-regression](docs/bench/06-regression.txt) |
| same, OpenMP 2D tile split, 6 threads | 472.9 | 3.6x one thread | [06-regression](docs/bench/06-regression.txt) |
| same, 16 threads, N=2048 | 573.2 | 4.5x one thread | [05-2d-split-gemv](docs/bench/05-2d-split-gemv.txt) |

### Matrix-vector (decode), against memory bandwidth

Decode multiplies every weight once per token, so it is limited by memory bandwidth. The ceiling
is a measured read-only STREAM-style benchmark: **58.5 GB/s** at 6 threads (24.2 GB/s at 1 thread;
more threads are slower) ([05-2d-split-gemv](docs/bench/05-2d-split-gemv.txt)). GB/s counts weight
bytes read, and every matrix here is larger than L3, or cycled through copies that are.

| Kernel | Shape [out, in] | 1 thread | 6 threads | 6 threads, % of 58.5 | Source |
|---|---|---|---|---|---|
| f32 GEMV, x[1,in] W[in,out], column chunks | [11008, 4096] | 16.1 | 42.3 | 72% | [07-matvec](docs/bench/07-matvec.txt) |
| f32 row-dot matvec, W[out,in] | [4096, 4096] | 19.6 | 57.6 | 98% | [07-matvec](docs/bench/07-matvec.txt) |
| f32 row-dot matvec | [11008, 4096] | 21.5 | 53.0 | 91% | [07-matvec](docs/bench/07-matvec.txt) |
| Q8_0, first version | [32000, 2048] | 14.0 | 47.4 | 81% | [10-q8_0-multirow](docs/bench/10-q8_0-multirow.txt) |
| Q8_0, 4 rows/pass + prefetch + dynamic chunks | [32000, 2048] | 18.3 | 53.6 | 92% | [10-q8_0-multirow](docs/bench/10-q8_0-multirow.txt) |

Q8_0 stores 34 bytes per 32 weights instead of 128, so at the same GB/s it is 3.8x faster than f32.
At 1 thread the Q8_0 kernel is limited by compute, not bandwidth.

### TinyLlama 1.1B Q8_0 decode vs llama.cpp

Prompt "Once upon a time", 64 generated tokens; decode-only speed over the 63 steps after the
first token (llama.cpp's "eval time"), median of 3 interleaved runs. 1,099.4 MB of weights are read
per token. llama.cpp is commit 279ba5e, CPU Release build with `GGML_NATIVE=ON`, stock settings
([10-q8_0-multirow](docs/bench/10-q8_0-multirow.txt), earlier run in
[09-tinyllama-decode](docs/bench/09-tinyllama-decode.txt)).

| Threads | kestrel tok/s | kestrel GB/s | llama.cpp tok/s | llama.cpp GB/s | kestrel / llama.cpp |
|---|---|---|---|---|---|
| 1 | 17.77 | 19.5 (33% of 58.5) | 14.57 | 16.0 (27%) | 1.22 |
| 6 | 43.81 | 48.2 (82%) | 47.67 | 52.4 (90%) | 0.92 |

At 1 thread kestrel is faster: its Q8_0 kernel does the same arithmetic as ggml's, but four rows
share each activation block and the weights are prefetched. At 6 threads llama.cpp gets closer to
the memory ceiling.

## Architecture

### Source layout

| Files | Contents |
|---|---|
| `include/kestrel/`, `src/` | the library (`libkestrel`) |
| `tensor` | owning n-d float tensor with shape and strides (tests, activations) |
| `ops` | add/mul, softmax, RMSNorm, SiLU; packed AVX2/FMA matmul; f32 matvec and GEMV |
| `quant` | fp16 conversion; Q8_0 quantize/dequantize, dot product and multi-row matvec |
| `llama_ops` | RoPE, KV cache, grouped-query attention, SwiGLU |
| `model` | mmap wrapper; llama2.c checkpoint loader |
| `gguf`, `gguf_model` | GGUF v3 parser; Llama model from GGUF metadata and tensors |
| `weights` | format-neutral weight views (`Matrix`: F32 or Q8_0, `LlamaWeights`) |
| `tokenizer` | SentencePiece-style BPE, from llama2.c's `tokenizer.bin` or GGUF metadata |
| `transformer` | the forward pass and greedy generation |
| `src/main.cpp` | `kestrel_cli` |
| `tools/` | `download_models.sh`, `gguf_dump` |
| `tests/`, `bench/` | GoogleTest suites with golden data; Google Benchmark kernels |

### One decode step

`Transformer::forward(token, pos)` for the next position:

1. The token's embedding row becomes the residual stream `x` (dequantized if Q8_0).
2. For each layer:
   - RMSNorm of `x`; quantize it to Q8_0 once (if any weight is Q8_0); q, k, v = three matvecs.
   - RoPE on q and k; store k, v in the KV cache at `pos`.
   - Attention over positions 0..pos, heads in parallel, with each KV head shared by a group of
     query heads; output matvec; add to `x`.
   - RMSNorm; quantize once; gate and up matvecs; SwiGLU; quantize; down matvec; add to `x`.
3. Final RMSNorm, then the output matvec gives the logits; generation takes the argmax.

The same pass runs llama2.c and GGUF models: loaders produce weight views, and each matrix
dispatches to the f32 or the Q8_0 matvec.

### Design decisions

- **Weights are memory-mapped, never copied.** Loaders validate every size and offset, then hand
  out pointers into the mapping, so loading is near-instant and the page cache is shared.
- **Matrices are [out, in] and multiplied as row dot products.** This is how both file formats
  store them. Each output is one contiguous dot product: no transpose, no reduction across
  threads, and results that do not depend on the thread count. (The earlier column-chunk GEMV
  reached 72% of the bandwidth ceiling; row-dot reached 91-98%.)
- **Activations are quantized to Q8_0, as ggml does.** A Q8_0 matrix multiplies the Q8_0 version
  of its input, so the inner loop is an int8 dot product. Each input is quantized once and shared
  by every matrix that reads it (q/k/v, gate/up).
- **Bit-exact with ggml where it matters.** The Q8_0 kernels keep ggml's operation order, even
  when a faster order exists (two accumulators was measured and rejected), so disagreements with
  llama.cpp come from elsewhere and can be explained.
- **No allocation in the decode loop.** Activation buffers and the KV cache are allocated once;
  matmul packing buffers are thread-local and grow-only. Allocating them per call made a
  one-thread N=512 matmul 18% slower (111 vs 136 GFLOP/s,
  [05](docs/bench/05-2d-split-gemv.txt) vs [06](docs/bench/06-regression.txt)).
- **Dynamic scheduling for hybrid cores.** Q8_0 matvec rows are handed out in 64-row chunks, so
  threads on fast P-cores take more work instead of waiting for a thread on an E-core (+7-10% at
  6 threads over equal static shares). Small matvecs stay on one thread, because waking OpenMP
  workers costs more than the work.

## Limitations and roadmap

- **Q4_0 / K-quants.** Only F32 and Q8_0 weights; F16 and smaller quantizations are refused with
  a clear error.
- **Batched prefill.** Prompts are fed one token at a time. The packed matmul (89% of single-core
  peak) is benchmarked but not yet used: prefill as one matmul per weight would use it.
- **Sampling.** Greedy only: no temperature, top-k, top-p or repetition penalty.
- **F16 KV cache.** The cache is f32, twice the memory of llama.cpp's default. An F16 option
  would halve it, and would remove the main known source of disagreement with stock llama.cpp
  (the step-31 near-tie above).
- **Chat template.** Prompts are raw text: no chat template, and special-token text is not parsed.
- Llama architecture only; Linux x86-64 only; AVX2 for speed.

## License

MIT, see [LICENSE](LICENSE).

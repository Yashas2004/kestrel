# kestrel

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

## License

MIT, see [LICENSE](LICENSE).

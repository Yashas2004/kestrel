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

## License

MIT, see [LICENSE](LICENSE).

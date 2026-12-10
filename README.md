# kestrel

[![CI](https://github.com/Yashas2004/kestrel/actions/workflows/ci.yml/badge.svg)](https://github.com/Yashas2004/kestrel/actions/workflows/ci.yml)

kestrel is a small LLM inference engine written from scratch in C++20. It loads Llama-architecture
models from GGUF files (F32, Q8_0, Q4_0 or Q6_K weights) and from Karpathy's llama2.c checkpoints,
memory-maps the weights, and generates text on the CPU: greedily, by temperature and top-p
sampling, or as an interactive chat with the model's chat template. The hot paths are hand-written:
an AVX2/FMA packed matmul micro-kernel, row-dot matvecs for decode, and quantized kernels (Q8_0,
Q4_0, Q6_K) that quantize activations and match ggml bit for bit, all parallelized with OpenMP. Its
output is checked token for token against llama2.c and llama.cpp. There are no dependencies beyond
the C++ standard library and OpenMP (GoogleTest and Google Benchmark are fetched for tests and
benchmarks).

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

`tools/download_models.sh` downloads the models into `models/` (gitignored, about 1.8 GB):

- `stories15M.bin` and `tokenizer.bin`, a tiny story model in llama2.c format;
- `tinyllama-1.1b-chat-v1.0.Q8_0.gguf` and `.Q4_0.gguf`, TinyLlama 1.1B Chat in GGUF Q8_0 and
  Q4_0.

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
prefill: 5 tokens in 0.042 s = 119.77 tok/s
decode: 35 tokens in 0.809 s = 43.28 tok/s, 47.6 GB/s of weights (1099.4 MB per token)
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
| `--kv-type T` | KV cache element type: `f32` (default) or `f16`, half the memory (llama.cpp's default) |
| `--batch N` | prompt tokens processed together (default 512; 1: one at a time; the logits are the same) |
| `--temp T` | sampling temperature (default 0: greedy argmax) |
| `--top-p P` | nucleus sampling threshold in [0, 1] (default 0.9; 0 or 1 samples from the whole distribution) |
| `--seed N` | RNG seed for sampling (default 0: the current time, as run.c) |
| `--chat` | interactive chat using the GGUF file's chat template; `--steps` then limits each reply (0: no limit) |
| `--system TEXT` | system prompt for `--chat` |
| `--debug-logits` | print prompt/generated token ids and the top-2 logits of every step to stderr |
| `--version`, `--help` | |

Generation is greedy (argmax) by default. With `--temp` above 0 it samples exactly as run.c does:
logits divided by the temperature, softmax, one random draw from run.c's xorshift generator, then
top-p (nucleus) sampling, or sampling from the whole distribution when top-p is 0 or 1. The same
`--seed` gives the same text as run.c's `-s` (see verification below). Generation stops after
`--steps` positions, or when the model generates EOS (llama2.c models also stop at BOS, as run.c
does). `prefill` times the prompt, up to the first generated token; `decode` counts only the steps
after it, like llama.cpp's "eval time".

The prompt is processed in batches (`Transformer::prefill`): all its tokens go through each layer
together, so each weight matrix is read once per batch instead of once per token, with the K/V rows
of the whole batch written before each token attends to the positions up to its own. The logits
are bit-identical to feeding the prompt one token at a time (`--batch 1`), which the tests check
on every model.

The KV cache holds f32 by default, as run.c's does. `--kv-type f16` stores keys and values as fp16
(46.1 MB instead of 92.3 MB for TinyLlama's 2048 positions); attention converts each row back to
f32 as it reads it, so the arithmetic after the rounding is unchanged. With `--debug-logits` the
cache type and size are printed to stderr.

```sh
# sampled, reproducible: the same text as llama2.c's  run stories15M.bin -t 1.0 -p 0.9 -s 42
./build-release/kestrel_cli --model models/stories15M.bin --tokenizer models/tokenizer.bin \
    --temp 1.0 --top-p 0.9 --seed 42
```

### Chat

`--chat` reads one message per line from stdin and streams each reply. The conversation's KV cache
is kept between turns, so each turn processes only its new tokens. `/reset` starts a new
conversation and `/exit` (or Ctrl-D) quits. When the context is full, kestrel says so: a reply that
fills it is cut off, and a message that no longer fits is refused until `/reset`. (`--ctx` sets
the context size.)

```text
$ ./build-release/kestrel_cli --model models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf --chat \
      --system "You are a helpful assistant. Keep answers short."
chat: 2048 positions of context. /reset starts a new conversation, /exit or Ctrl-D quits.
> What is the capital of France?
The capital of France is Paris.
> And what is it famous for? Answer in one sentence.
France is famous for its cuisine, culture, art, and history.
> /reset
(new conversation)
> What did I ask you before?
I don't have access to your previous conversation with me. Please provide me with the conversation you want to ask me about.
```

The chat template is read from the GGUF metadata (`tokenizer.chat_template`). kestrel has no Jinja
engine: it recognizes TinyLlama's Zephyr-style template and implements it directly, inserting
`</s>` as the EOS token id rather than parsing it from text, and refuses other templates with an
error.

Other tools: `build-release/gguf_dump FILE [--all]` prints a GGUF file's metadata and tensor table;
`build-release/bench/kestrel_bench` runs the kernel benchmarks.

## How correctness is verified

kestrel's output is checked token for token against llama2.c (stories15M, greedy and seeded
sampling) and llama.cpp (TinyLlama Q8_0 and Q4_0, including the two near-ties where they part),
its quantized kernels match ggml bit for bit, and batched prefill matches token-by-token prefill
bit for bit. All 161 tests pass in four build configurations, two of them sanitized. The full
account is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#verification).

## Performance

Benchmarks, against memory bandwidth and against llama.cpp, are in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#performance); raw results and commands are in
[docs/bench/](docs/bench/).

## Architecture

Source layout, the forward pass, batched prefill, and how each kernel works:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Limitations and roadmap

- **Other quantizations.** F32, Q8_0, Q4_0 and Q6_K weight matrices only (Q6_K exactly as far
  as TinyLlama Q4_0's output layer needs it); F16 matrices and the other K-quants are refused
  with a clear error. The Q6_K matvec is one row at a time, without the multi-row treatment.
- **f32 operations differ from ggml in the last bits.** The quantized kernels match ggml exactly;
  RMSNorm, RoPE, softmax and SiLU do not, which decides near-ties such as Q4_0's step 41.
- **Prefill speed.** Batched prefill keeps ggml's per-block dot-product order so that it is
  bit-identical to token-by-token, and reaches 45-72% of llama.cpp's prompt speed. A GEMM-style
  kernel (more tokens per loaded block, or the packed f32 matmul on dequantized tiles) would be
  faster but would change the rounding, so the logits would then depend on the batch size.
- **Q4_0 decode.** Compute-bound on nibble unpacking at 1 thread (0.72x llama.cpp).
- **Sampling.** Temperature and top-p (as llama2.c); no top-k, min-p or repetition penalty.
- **Chat templates.** Only TinyLlama's Zephyr-style template is recognized; there is no Jinja
  engine. Outside chat mode, special-token text in a prompt is not parsed.
- Llama architecture only; Linux x86-64 only; AVX2 for speed.

## License

MIT, see [LICENSE](LICENSE).

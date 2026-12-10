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
- Chat prompts: for a one-turn conversation, with and without a system message, and a two-turn
  one, kestrel's chat-template token ids are identical to llama-tokenize's on the rendered text
  (`<|system|>\n...</s>\n<|user|>\n...</s>\n<|assistant|>\n`, special tokens parsed). The
  rendering is the template's own (Hugging Face's `trim_blocks`, as llama.cpp's Jinja engine
  renders it).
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
- The F16 KV cache does not explain the step-31 disagreement. With `--kv-type f16` kestrel still
  picks " person" (17.2949 vs 17.2584, margin 0.0366, against 0.0418 with an f32 cache), so it
  still differs from stock llama.cpp there. Rounding q to fp16 as well, as ggml's flash attention
  does, was tried locally and still gave " person" (margin 0.0482). There is therefore no F16
  golden file. Stories15M with an F16 cache still produces run.c's greedy tokens for every golden
  prompt (a test). With an F16 cache, TinyLlama also differs from kestrel's own f32 run at step 62,
  another near-tie (" but" by 0.0657, where the f32 cache gives " with" by 0.0188).
- RoPE was checked in llama.cpp's source rather than assumed: the `llama` architecture uses ggml's
  normal mode, which rotates adjacent pairs, as kestrel does.

**Sampling vs llama2.c.** The sampler is a port of run.c's, kept in its float arithmetic and
operation order: the same xorshift RNG, division by the temperature, run.c's softmax, one coin per
token, and run.c's top-p cutoff, sort and truncation (glibc's `qsort` is a stable merge sort, so a
stable sort keeps the same order for equal probabilities). On stories15M with `-t 1.0 -p 0.9
-s 42 -n 256` and the default empty prompt, kestrel's output is byte-identical to run.c's (688
bytes, 170 tokens up to run.c's BOS stop), at 1, 16 and all threads; so is a 256-step case with
top-p 0.95. Exact agreement is a property of these cases, not a guarantee: kestrel's logits differ
from run.c's in the last bits. Top-p cuts off the long tail, which keeps the margins wide. Sampling from
the whole distribution (top-p 0 or 1) is fragile: with the coin near 1 it picks a tail token after
summing about 32,000 probabilities. Of three such runs tried, one matched, and two diverged
partway, for example `-t 1.2 -p 1.0 -s 123` at generated step 81, where the two cumulative sums
differed by 5.4e-7 at a coin of 0.99925858. The details are in
[tests/data/stories15M_sampled_golden.txt](tests/data/stories15M_sampled_golden.txt).

**Q8_0 kernels vs ggml.** Quantization (scale `amax/127` stored as fp16, round half to even) and
the dot product (the sign trick with `maddubs`, per-block FMA, ggml's lane summation order) follow
ggml's AVX2 code. A local program linked against llama.cpp's `libggml-cpu` compared them on 2,000
random rows and 1,999 matvec rows (every row-tail case of the 4-row kernel): 0 bit differences.
In the repository, tests check the SIMD kernels bit for bit against a plain scalar reference, and
check that results are identical at every thread count.

**TinyLlama 1.1B Q4_0 vs llama.cpp.** The Q4_0 file stores every layer matrix and the token
embedding as Q4_0 and only `output.weight` as Q6_K. Q4_0 weights multiply Q8_0 activations; Q6_K
weights multiply Q8_K activations (one float scale and 16 group sums per 256 values), as in ggml.
The same local program against `libggml-cpu` found 0 bit differences in Q4_0 dequantization
(5.5M values), the Q4_0 x Q8_0 dot product (2,000 rows) and matvec (1,999 rows), Q8_K
quantization (22,980 blocks, 7,660 with exact .5 ties), and Q6_K dequantization (5.9M values),
dot product (2,000 rows) and matvec (33,999 rows). Q8_K quantization only matched once
`src/quant.cpp` was built with `-ffp-contract=off`: GCC fuses `iscale * x + 12582912.f` into an FMA
even in ISO C++ mode, which skips a rounding ggml's C code does and changes ties.

By default llama.cpp repacks Q4_0 matrices for its own 8x8 GEMV kernels, which round differently;
with repacking off (`use_extra_bufts = false`) decode runs exactly the ggml kernels above. All three
llama.cpp runs (no repack, repack, stock F16 KV cache) give the same 64 tokens. kestrel matches
the first 41 generated tokens, then takes the other side of a near-tie after "...decided to take
her to the park":

| step 41 | top-1 logit | runner-up | margin |
|---|---|---|---|
| llama.cpp, F32 KV cache, no repack | . 16.7808 | for 16.7654 | 0.0155 |
| llama.cpp, F32 KV cache, repack | . 16.7557 | for 16.7347 | 0.0210 |
| llama.cpp, F16 KV cache (stock) | . 16.7754 | for 16.7514 | 0.0240 |
| kestrel (F32 KV cache) | for 16.7779 | . 16.7200 | 0.0578 |

The weight kernels agree exactly, so the gap comes from the f32 operations (RMSNorm, RoPE,
softmax, SiLU, attention), which move the top logit by 0.022 in the median over steps 0-40, as
much as for Q8_0 (0.024). That is more than llama.cpp's own margin here. Feeding llama.cpp the prompt
one token at a time instead of as a batch changes no logit. The golden test checks the 41
matching tokens ([tests/data/tinyllama_q4_0_golden.txt](tests/data/tinyllama_q4_0_golden.txt)).

**Golden-token tests.** `ctest` runs the stories15M cases at 1 thread and at all threads, the
three seeded sampling cases against run.c's tokens, the chat-template ids against llama-tokenize,
and the TinyLlama cases: tokenizer ids and weight types always, and the generated tokens (all 64
for Q8_0 plus a chat reply that must stop at EOS, the 41 before the near-tie for Q4_0) whenever
the AVX2 kernels are built in (skipped in a plain Debug build, where the scalar fallback would take
minutes). Tests that need a model skip cleanly when `models/` is empty.

**Build configurations.** All 155 tests pass in four configurations:

| Configuration | Purpose |
|---|---|
| Debug + ASan/UBSan | memory and undefined-behaviour errors, scalar fallback paths |
| Debug + ASan/UBSan + `-march=native` | the AVX2/F16C paths under sanitizers |
| Release, native | the configuration that is benchmarked |
| Release, `KESTREL_OPENMP=OFF` | single-threaded build compiles and behaves the same |

Unit tests cover the rest: the sampler's pieces (RNG values from run.c's functions, the
multinomial and top-p boundaries, ties, sampling frequencies), chat sessions (a second turn over
the kept KV cache equals feeding the whole conversation from position 0; the context-limit error
and `/reset`), the GGUF parser (every metadata type, alignment edge cases, every truncation of a
file throws), shape validation of models, fp16 conversion (every half value, and
all rounding cases against F16C, one value and whole rows), the F16 KV cache (attention equals an
f32 cache holding the fp16-rounded values, bit for bit, at any thread count), and the kernels
against naive references.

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
| `quant` | fp16 conversion; Q8_0/Q8_K activations; Q8_0, Q4_0, Q6_K dequantize, dot product, matvec |
| `llama_ops` | RoPE, KV cache, grouped-query attention, SwiGLU |
| `model` | mmap wrapper; llama2.c checkpoint loader |
| `gguf`, `gguf_model` | GGUF v3 parser; Llama model from GGUF metadata and tensors |
| `weights` | format-neutral weight views (`Matrix`: F32, Q8_0, Q4_0 or Q6_K, `LlamaWeights`) |
| `tokenizer` | SentencePiece-style BPE, from llama2.c's `tokenizer.bin` or GGUF metadata |
| `transformer` | the forward pass and the generation loop |
| `sampler` | run.c's RNG and sampler: greedy, temperature, top-p |
| `chat` | the chat template (TinyLlama's) and multi-turn chat sessions over one KV cache |
| `src/main.cpp` | `kestrel_cli` |
| `tools/` | `download_models.sh`, `gguf_dump` |
| `tests/`, `bench/` | GoogleTest suites with golden data; Google Benchmark kernels |

### One decode step

`Transformer::forward(token, pos)` for the next position:

1. The token's embedding row becomes the residual stream `x` (dequantized if quantized).
2. For each layer:
   - RMSNorm of `x`; quantize it once, to Q8_0 for Q8_0/Q4_0 weights or Q8_K for Q6_K weights
     (only the formats the next matrices need); q, k, v = three matvecs.
   - RoPE on q and k; store k, v in the KV cache at `pos`.
   - Attention over positions 0..pos, heads in parallel, with each KV head shared by a group of
     query heads; output matvec; add to `x`.
   - RMSNorm; quantize once; gate and up matvecs; SwiGLU; quantize; down matvec; add to `x`.
3. Final RMSNorm, then the output matvec gives the logits; the sampler picks the next token
   (argmax when greedy).

The same pass runs llama2.c and GGUF models: loaders produce weight views, and each matrix
dispatches on its type to the f32, Q8_0, Q4_0 or Q6_K matvec.

### Design decisions

- **Weights are memory-mapped, never copied.** Loaders validate every size and offset, then hand
  out pointers into the mapping, so loading is near-instant and the page cache is shared.
- **Matrices are [out, in] and multiplied as row dot products.** This is how both file formats
  store them. Each output is one contiguous dot product: no transpose, no reduction across
  threads, and results that do not depend on the thread count. (The earlier column-chunk GEMV
  reached 72% of the bandwidth ceiling; row-dot reached 91-98%.)
- **Activations are quantized, as ggml does.** A Q8_0 or Q4_0 matrix multiplies the Q8_0 version
  of its input, a Q6_K matrix the Q8_K version, so the inner loop is an integer dot product. Each input is quantized once and shared
  by every matrix that reads it (q/k/v, gate/up).
- **Bit-exact with ggml where it matters.** The quantized kernels keep ggml's operation order, even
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

- **Other quantizations.** F32, Q8_0, Q4_0 and Q6_K weight matrices only (Q6_K exactly as far
  as TinyLlama Q4_0's output layer needs it); F16 matrices and the other K-quants are refused
  with a clear error. The Q6_K matvec is one row at a time, without the multi-row treatment.
- **f32 operations differ from ggml in the last bits.** The quantized kernels match ggml exactly;
  RMSNorm, RoPE, softmax and SiLU do not, which decides near-ties such as Q4_0's step 41.
- **Batched prefill.** Prompts are fed one token at a time. The packed matmul (89% of single-core
  peak) is benchmarked but not yet used: prefill as one matmul per weight would use it.
- **Sampling.** Temperature and top-p (as llama2.c); no top-k, min-p or repetition penalty.
- **Chat templates.** Only TinyLlama's Zephyr-style template is recognized; there is no Jinja
  engine. Outside chat mode, special-token text in a prompt is not parsed.
- Llama architecture only; Linux x86-64 only; AVX2 for speed.

## License

MIT, see [LICENSE](LICENSE).

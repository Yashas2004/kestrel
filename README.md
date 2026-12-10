# kestrel

[![CI](https://github.com/Yashas2004/kestrel/actions/workflows/ci.yml/badge.svg)](https://github.com/Yashas2004/kestrel/actions/workflows/ci.yml)

A from-scratch C++20 LLM inference engine for CPUs: hand-written AVX2 kernels, verified token for
token against llama2.c and llama.cpp.

kestrel loads Llama-architecture models from GGUF files (F32, Q8_0, Q4_0 or Q6_K weights) and
from llama2.c checkpoints, memory-maps the weights, and generates text greedily, by temperature
and top-p sampling, or as a multi-turn chat. Its only dependencies are the C++ standard library
and OpenMP.

## Highlights

- **131 GFLOP/s single-threaded f32 GEMM**, 89% of the core's 147 GFLOP/s peak, from a packed
  6x16 AVX2/FMA micro-kernel.
- **Decode at 79% of measured memory bandwidth**: 46.4 of 58.5 GB/s on TinyLlama 1.1B Q8_0 at
  6 threads. The Q8_0 matvec kernel alone reaches 92%.
- **1.19x llama.cpp's single-thread Q8_0 decode** (17.75 vs 14.86 tok/s), with the same
  arithmetic.
- **Bit-exact with ggml**: 0 differences from ggml's Q8_0, Q4_0, Q6_K and Q8_K kernels. Batched
  prefill gives the same logits, bit for bit, as feeding the prompt one token at a time.
- **161 tests**, passing in four build configurations, two under ASan/UBSan. The golden tests
  reproduce llama2.c's text byte for byte and llama.cpp's tokens.

## Example

TinyLlama 1.1B Chat Q8_0, 6 threads. Text streams to stdout; the timing goes to stderr.

```text
$ ./build-release/kestrel_cli --model models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf \
      --prompt "Once upon a time" --steps 40 --threads 6
Once upon a time, there was a young woman named Lily. She lived in a small village, surrounded by
fields and forests. Lily was a kind and gentle person, always looking for
prefill: 5 tokens in 0.042 s = 119.77 tok/s
decode: 35 tokens in 0.809 s = 43.28 tok/s, 47.6 GB/s of weights (1099.4 MB per token)
```

## Quick start

You need Linux x86-64, CMake 3.25+, Ninja, a C++20 compiler (developed with GCC 13) and,
optionally, OpenMP. Release builds use `-march=native`. Without AVX2/FMA, portable scalar code
runs.

```sh
# Build and test
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release
ctest --test-dir build-release

# Models into models/ (about 1.8 GB): stories15M (llama2.c format) and
# TinyLlama 1.1B Chat in Q8_0 and Q4_0. Also builds llama2.c and llama.cpp
# into tools/ref/, used only for verification.
tools/download_models.sh

# Generate (GGUF: the tokenizer comes from the file)
./build-release/kestrel_cli --model models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf \
    --prompt "Once upon a time" --steps 40 --threads 6

# llama2.c checkpoint, sampled: the same text as llama2.c's  run stories15M.bin -t 1.0 -p 0.9 -s 42
./build-release/kestrel_cli --model models/stories15M.bin --tokenizer models/tokenizer.bin \
    --temp 1.0 --top-p 0.9 --seed 42
```

Chat reads one message per line, keeps the KV cache between turns, and understands `/reset` and
`/exit`:

```text
$ ./build-release/kestrel_cli --model models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf --chat \
      --system "You are a helpful assistant. Keep answers short."
chat: 2048 positions of context. /reset starts a new conversation, /exit or Ctrl-D quits.
> What is the capital of France?
The capital of France is Paris.
> And what is it famous for? Answer in one sentence.
France is famous for its cuisine, culture, art, and history.
```

<details>
<summary>All <code>kestrel_cli</code> options</summary>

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

`prefill` times the prompt up to the first generated token. `decode` counts only the steps after
it, like llama.cpp's "eval time". Build options: `KESTREL_NATIVE` (`-march=native`, on for
Release), `KESTREL_OPENMP` (on), `KESTREL_SANITIZE` (ASan + UBSan, on for Debug). Other tools:
`build-release/gguf_dump FILE [--all]` prints a GGUF file's metadata and tensors, and
`build-release/bench/kestrel_bench` runs the kernel benchmarks.

</details>

## How it works

The loaders map the weights without copying them. The Transformer runs prefill and decode, and
it dispatches every matrix multiply to a kernel by weight type. The sampler picks each next
token.

```mermaid
flowchart LR
    CLI["kestrel_cli<br/>generate · chat"]
    subgraph LOAD["Loaders: mmap, zero-copy"]
        direction TB
        GGUF["GGUF v3<br/>F32 · Q8_0 · Q4_0 · Q6_K"]
        L2C["llama2.c checkpoint<br/>F32"]
    end
    TOK["Tokenizer<br/>BPE"]
    TF["Transformer<br/>batched prefill · decode<br/>N decoder layers"]
    SAMP["Sampler<br/>greedy · temperature + top-p"]
    OUT["streamed text"]
    subgraph KERN["Kernels: AVX2/FMA + scalar fallback"]
        direction TB
        MV["matvec: Q8_0 · Q4_0 · Q6_K · F32"]
        MM["batched matmul: Q8_0 · Q4_0"]
        ATT["attention · RoPE · RMSNorm · SwiGLU"]
        GEMM["packed F32 GEMM 6x16<br/>(benchmarked, not on the model path)"]
    end
    KV[("KV cache<br/>f32 or f16")]
    OMP{{"OpenMP<br/>dynamic chunks<br/>for P/E cores"}}

    CLI -- "model path" --> LOAD
    CLI -- "prompt" --> TOK
    LOAD -- "vocabulary" --> TOK
    LOAD -- "typed weight views" --> TF
    TOK -- "token ids" --> TF
    TF -- "logits" --> SAMP
    SAMP -- "next token" --> TF
    SAMP -- "decoded piece" --> OUT
    TF --> KERN
    TF <--> KV
    OMP -.-> KERN
```

One decode step (`Transformer::forward`) for a single token. Batched prefill runs the same layers
over up to 512 prompt tokens at once:

```mermaid
flowchart LR
    T(["token id"]) --> EMB["embedding row<br/>→ residual x"]
    EMB --> ATTB
    subgraph ATTB["attention block (each layer)"]
        direction TB
        N1["RMSNorm"] --> Q1["quantize once<br/>Q8_0 or Q8_K"]
        Q1 --> QKV["q, k, v matvecs"]
        QKV --> ROPE["RoPE on q, k"]
        ROPE --> KVW[("write k, v to<br/>KV cache at pos")]
        KVW --> ATTN["attention over 0..pos<br/>grouped-query heads"]
        ATTN --> WO["quantize → Wo matvec"]
        WO --> R1(("x +="))
    end
    ATTB --> FFNB
    subgraph FFNB["feed-forward block (each layer)"]
        direction TB
        N2["RMSNorm"] --> Q2["quantize once"]
        Q2 --> GU["gate, up matvecs"]
        GU --> SW["SwiGLU"]
        SW --> DN["quantize → down matvec"]
        DN --> R2(("x +="))
    end
    FFNB -- "next layer" --> ATTB
    FFNB -- "after the last layer" --> FN["final RMSNorm"]
    FN --> LOG["output matvec<br/>→ logits"]
    LOG --> S(["sampler<br/>→ next token"])
```

The [architecture document](docs/ARCHITECTURE.md) covers the forward pass, batched prefill, each
kernel, and the full verification record, with diagrams of the GEMM loop nest, the quantized
matvec and the verification strategy.

## Results

TinyLlama 1.1B against llama.cpp (commit 279ba5e, `llama-bench`, stock settings), in tokens per
second, median of 5 interleaved rounds. Machine: Intel Core i5-13450HX laptop (6 P-cores + 4
E-cores), WSL2, GCC 13.3. Memory bandwidth ceiling: 58.5 GB/s, measured.

**Decode** (64 tokens):

| Model | Threads | kestrel | llama.cpp | kestrel / llama.cpp | kestrel GB/s (% of ceiling) |
|---|---|---|---|---|---|
| Q8_0 | 1 | 17.75 | 14.86 | **1.19** | 19.5 (33%) |
| Q8_0 | 6 | 42.20 | 46.11 | 0.92 | 46.4 (79%) |
| Q4_0 | 1 | 17.33 | 24.07 | 0.72 | 10.4 (18%) |
| Q4_0 | 6 | 60.07 | 77.22 | 0.78 | 36.0 (62%) |

**Prefill** (128-token prompt):

| Model | Threads | kestrel batched | kestrel token by token | llama.cpp | kestrel / llama.cpp |
|---|---|---|---|---|---|
| Q8_0 | 1 | 39.0 | 17.8 | 56.0 | 0.70 |
| Q8_0 | 6 | 127.0 | 42.5 | 177.4 | 0.72 |
| Q4_0 | 1 | 36.8 | 17.2 | 76.3 | 0.48 |
| Q4_0 | 6 | 119.2 | 59.1 | 267.2 | 0.45 |

Noise: one laptop under WSL2 with an unpinned clock; 6-thread results swing by 10-20% between
runs.

llama.cpp wins on Q4_0 and on prefill with repacked layouts and GEMM kernels that round in a
different order. kestrel keeps ggml's `vec_dot` order to stay bit-exact (see
[design decisions](#design-decisions)). The analysis, the f32 GEMM and matvec-vs-bandwidth
progressions, and every raw run are in [ARCHITECTURE.md](docs/ARCHITECTURE.md#performance) and
[docs/bench/](docs/bench/); these tables come from [11-final.txt](docs/bench/11-final.txt).

## Correctness

kestrel is checked against reference implementations, built locally by
`tools/download_models.sh`, not only against itself:

- **llama2.c, byte-identical.** On stories15M, kestrel's greedy text equals Karpathy's `run.c` for
  every golden prompt at 1, 6 and 16 threads. Seeded sampling (`-t 1.0 -p 0.9 -s 42`) gives the
  same 688 bytes, because the sampler is a port of run.c's in the same float operation order.
- **llama.cpp, token-identical.** TinyLlama Q8_0 produces exactly llama.cpp's 64 greedy tokens
  when llama.cpp's KV cache is F32. Q4_0 matches the first 41 tokens. The tokenizer and
  chat-template token ids match llama-tokenize's.
- **Near-ties explain where they part.** At Q8_0 step 31, stock llama.cpp (F16 KV cache) picks
  " girl" over " person" by a margin of 0.0156 logits, and kestrel picks " person". At Q4_0
  step 41, llama.cpp's own margin is 0.0155. The weight kernels agree bit for bit, so the gap
  comes from the f32 elementwise ops (RMSNorm, RoPE, softmax, SiLU). They round differently from
  ggml's and move the top logit by about 0.02 in the median, more than these margins.
- **ggml kernels, bit-exact.** A local program linked against llama.cpp's `libggml-cpu` found 0
  bit differences in Q8_0, Q4_0, Q6_K and Q8_K quantization, dequantization, dot products and
  matvecs (millions of values, tens of thousands of rows). Q8_K matched ties only once
  `-ffp-contract=off` was set.
- **Prefill, bit-identical.** Tests check that batched prefill's logits equal token-by-token
  prefill's on stories15M, TinyLlama Q8_0 and TinyLlama Q4_0.
- **Sanitizers.** All 161 tests pass in Debug + ASan/UBSan (scalar and AVX2 paths), Release native
  and Release without OpenMP. CI runs three of these on every push, plus clang-format.

The full record, with the logit tables, is in
[ARCHITECTURE.md](docs/ARCHITECTURE.md#verification).

## Design decisions

**Memory-mapped `[out, in]` weights, multiplied as row dot products.**
- *Why:* both file formats store matrices `[out, in]`, so nothing is copied or transposed and
  loading is near-instant. Each output is one contiguous dot product: there is no reduction
  across threads, and results do not depend on the thread count. Row-dot matvec reached 91-98% of
  the bandwidth ceiling, where a column-chunked GEMV reached 72%.
- *Trade-off:* the kernels must read the file's layout as it is. kestrel cannot interleave rows
  into a kernel-friendly layout the way llama.cpp repacks Q4_0.

**Quantize activations, as ggml does.**
- *Why:* a Q8_0 or Q4_0 matrix multiplies the Q8_0 version of its input, and a Q6_K matrix the
  Q8_K version, so the inner loop is an integer dot product. Each input is quantized once (2.6 µs
  for 2048 values) and shared by every matrix that reads it: q/k/v, gate/up.
- *Trade-off:* the products are those of 8-bit activations, not exact f32. This is llama.cpp's
  arithmetic, which is what makes token-for-token comparison possible.

**Bit-exact over fastest.**
- *Why:* when kestrel and llama.cpp disagree, the cause can be traced to a specific operation
  rather than lost in kernel rounding. Batched prefill keeps the single-token order, so logits do
  not depend on the batch size, and the golden tests cover prompt processing too.
- *Trade-off:*
  - A second accumulator (+3-4%) was rejected.
  - Q4_0 decode is 0.72-0.78x llama.cpp, which uses a repacked layout with different rounding.
  - Prefill is 0.45-0.72x llama.cpp, whose GEMM kernels accumulate in another order.

**Dynamic scheduling for hybrid P/E cores.**
- *Why:* this CPU mixes P- and E-cores, and WSL2 does not pin threads. With equal static shares
  the slowest thread sets the finish time. Matvec rows go out in 64-row chunks and GEMM tiles one
  at a time, so fast cores take more. For the matvec that was 7-10% faster at 6 threads than static
  shares.
- *Trade-off:* one atomic per chunk. TinyLlama's 256-row K/V projections are only 4 chunks, so 2
  of 6 threads idle there. Matvecs below 32K multiply-adds stay on one thread, because waking the
  workers costs more than the work.

**Reuse packing buffers.**
- *Why:* the GEMM's packing buffers are thread-local and grow-only. Allocating them per call made
  a single-threaded N=512 matmul 18% slower (111 vs 136 GFLOP/s): glibc returned the memory to
  the OS, and each call paid for page faults again. Nothing is allocated in the decode loop either.
- *Trade-off:* the memory stays allocated until the calling thread exits: up to about 4 MiB for B
  plus M KiB for A.

## Limitations and roadmap

- **Formats.** Only F32, Q8_0, Q4_0 and Q6_K weight matrices are supported. Q6_K is supported only
  as far as TinyLlama Q4_0's output layer needs it. F16 matrices and the other K-quants are
  refused with a clear error.
- **Q4_0 decode is compute-bound on nibble unpacking** at 1 thread: 0.72x llama.cpp, no faster
  than Q8_0 while reading 45% fewer bytes. A faster unpack that keeps ggml's order is the next
  kernel to try.
- **Prefill reaches 45-72% of llama.cpp.** A GEMM-style kernel would be faster, but it would
  change the rounding and make logits depend on the batch size. An opt-in fast path is possible;
  it is not built.
- **f32 ops differ from ggml in the last bits.** This decides near-ties such as Q4_0's step 41.
- **The Q6_K matvec is one row at a time**, without the multi-row and prefetch treatment.
- **Sampling and chat.** Sampling offers temperature and top-p only, with no top-k, min-p or
  repetition penalty. Chat recognizes only TinyLlama's Zephyr-style template, since there is no
  Jinja engine. Outside chat, special-token text in a prompt is not parsed.
- **Platform.** Llama architecture only, Linux x86-64 only, and AVX2 is needed for speed.
- **Benchmarks.** Results come from one laptop under WSL2, with no pinned clock and no other CPUs
  measured.

## License

MIT, see [LICENSE](LICENSE).

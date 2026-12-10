# kestrel architecture

This is the detailed companion to the [README](../README.md). It covers how the engine is put
together, how each kernel works, how correctness is verified against the reference
implementations, and the full benchmark results. Raw benchmark output and commands are in
[bench/](bench/).

- [Source layout](#source-layout)
- [Loading models](#loading-models)
- [The forward pass](#the-forward-pass)
- [Kernels](#kernels)
- [Sampling and chat](#sampling-and-chat)
- [Verification](#verification)
- [Performance](#performance)

## Source layout

| Files | Contents |
|---|---|
| `include/kestrel/`, `src/` | the library (`libkestrel`) |
| `tensor` | owning n-d float tensor with shape and strides (tests, activations) |
| `ops` | add/mul, softmax, RMSNorm, SiLU; packed AVX2/FMA matmul; f32 matvec and GEMV |
| `quant` | fp16 conversion; Q8_0/Q8_K activations; Q8_0, Q4_0, Q6_K dequantize, dot product, matvec, batched matmul |
| `llama_ops` | RoPE, KV cache, grouped-query attention, SwiGLU |
| `model` | mmap wrapper; llama2.c checkpoint loader |
| `gguf`, `gguf_model` | GGUF v3 parser; Llama model from GGUF metadata and tensors |
| `weights` | format-neutral weight views (`Matrix`: F32, Q8_0, Q4_0 or Q6_K, `LlamaWeights`) |
| `tokenizer` | SentencePiece-style BPE, from llama2.c's `tokenizer.bin` or GGUF metadata |
| `transformer` | the forward pass, batched prefill and the generation loop |
| `sampler` | run.c's RNG and sampler: greedy, temperature, top-p |
| `chat` | the chat template (TinyLlama's) and multi-turn chat sessions over one KV cache |
| `src/main.cpp` | `kestrel_cli` |
| `tools/` | `download_models.sh`, `gguf_dump` |
| `tests/`, `bench/` | GoogleTest suites with golden data; Google Benchmark kernels |

## Loading models

Both loaders memory-map the file, validate every size and offset against the file length, and
then hand out pointers into the mapping. No weight is copied, so loading is near-instant and the
page cache is shared between runs.

- **llama2.c checkpoints** (`model`): a fixed header, then f32 tensors in run.c's order.
- **GGUF v3** (`gguf`, `gguf_model`): the parser reads every metadata type and the tensor table.
  The model reads its hyperparameters and tokenizer from the metadata. It refuses tensor types it
  cannot multiply (F16 matrices, K-quants other than Q6_K) with a clear error.

Both produce the same `LlamaWeights`: one `Matrix` view per weight, carrying its type (F32, Q8_0,
Q4_0 or Q6_K) and its `[out, in]` shape. That is the layout both file formats use. The forward
pass is format-neutral: each matrix multiply dispatches on the weight's type.

### Quantized block formats

The quantized formats are ggml's, byte for byte (`static_assert`ed in
`include/kestrel/quant.hpp`):

| Format | Values per block | Bytes | Layout | Value |
|---|---|---|---|---|
| Q8_0 (weights, activations) | 32 | 34 | `d` fp16, `qs[32]` int8 | `d * q` |
| Q4_0 (weights) | 32 | 18 | `d` fp16, `qs[16]`: byte j holds element j (low nibble) and j + 16 (high nibble) | `d * (q - 8)` |
| Q6_K (weights) | 256 | 210 | `ql[128]` low 4 bits, `qh[64]` high 2 bits, `scales[16]` int8 (one per 16 values), `d` fp16 | `d * scale * (q - 32)` |
| Q8_K (activations) | 256 | 292 | `d` float, `qs[256]` int8, `bsums[16]` int16 sums of each 16 q | `d * q` |

Byte offsets within one block:

```mermaid
flowchart LR
    subgraph Q80["Q8_0: 34 bytes, 32 values"]
        direction LR
        a1["0-1<br/>d (fp16)"] --- a2["2-33<br/>qs[32]: int8, one per value"]
    end
    subgraph Q40["Q4_0: 18 bytes, 32 values"]
        direction LR
        b1["0-1<br/>d (fp16)"] --- b2["2-17<br/>qs[16]: byte j = element j (low nibble)<br/>and element j+16 (high nibble)"]
    end
    subgraph Q6K["Q6_K: 210 bytes, 256 values"]
        direction LR
        c1["0-127<br/>ql[128]: low 4 bits"] --- c2["128-191<br/>qh[64]: high 2 bits"] --- c3["192-207<br/>scales[16]: int8,<br/>one per 16 values"] --- c4["208-209<br/>d (fp16)"]
    end
    Q80 ~~~ Q40 ~~~ Q6K
```

## The forward pass

### One decode step

`Transformer::forward(token, pos)` for the next position:

1. The token's embedding row becomes the residual stream `x` (dequantized if quantized).
2. For each layer:
   - RMSNorm of `x`. Quantize it once: to Q8_0 for Q8_0/Q4_0 weights, or to Q8_K for Q6_K weights
     (only the formats the next matrices need). q, k and v are three matvecs.
   - RoPE on q and k; store k and v in the KV cache at `pos`.
   - Attention over positions 0..pos. Heads run in parallel, and each KV head is shared by a
     group of query heads. Then the output matvec, added to `x`.
   - RMSNorm; quantize once; gate and up matvecs; SwiGLU; quantize; down matvec; add to `x`.
3. Final RMSNorm, then the output matvec gives the logits. The sampler picks the next token
   (argmax when greedy).

The same pass runs llama2.c and GGUF models. Each matrix dispatches on its type to the f32, Q8_0,
Q4_0 or Q6_K matvec.

### Batched prefill

`Transformer::prefill(tokens, n, pos)` runs the prompt through the same steps in batches of up to
512 tokens (`--batch N`). In each layer, every weight matrix is applied to all the batch's rows at
once with the batched kernels (`matmul_q8_0`, `matmul_q4_0`). RoPE and the KV-cache writes are
then done for the whole batch, and each token attends to the positions up to its own. Only the
last token's logits are computed.

F32 weights (stories15M) and Q6_K weights (only TinyLlama Q4_0's output matrix, which prefill
applies to the last token alone) go through one matvec per token. There is no batched kernel for
them that keeps the matvec's summation order.

The logits after a batched prefill are bit-identical to feeding the prompt one token at a time.
Tests check this on stories15M, TinyLlama Q8_0 and Q4_0, and synthetic models.

### KV cache

The cache holds `[layer][position][kv_dim]` keys and values, allocated once for the context size
(`--ctx`, default 2048 or the model's training context if smaller). It holds f32 by default, as
run.c's does. `--kv-type f16` stores fp16 instead: 46.1 MB rather than 92.3 MB for TinyLlama's
2048 positions. Attention converts each row back to f32 as it reads it, so the arithmetic after
the rounding is unchanged. A test checks that attention over an F16 cache equals attention over an
f32 cache holding the fp16-rounded values, bit for bit, at any thread count.

## Kernels

All hot kernels have AVX2/FMA paths, used when the build targets a CPU that has them
(`-DKESTREL_NATIVE=ON`, the default for Release), and portable scalar fallbacks. Threading is
OpenMP. Activation buffers and the KV cache are allocated once, so nothing is allocated in the
decode loop.

### Quantized matvec (decode)

Decode multiplies every weight once per token, so it is limited by memory bandwidth. Every matrix
is stored `[out, in]` and multiplied as row dot products. Each output is one contiguous dot
product: there is no transpose and no reduction across threads, and the result does not depend
on the thread count.

The input vector is quantized first, as ggml does: to Q8_0 for Q8_0 and Q4_0 weights, to Q8_K for
Q6_K weights. The inner loop is then an integer dot product. Each input is quantized once and
shared by every matrix that reads it (q/k/v, gate/up). Quantizing a 2048-wide row takes about
2.6 µs ([08-q8_0](bench/08-q8_0.txt)), negligible next to the matvec.

The Q8_0 and Q4_0 matvec (`matvec_rows` in `src/quant.cpp`):

```mermaid
flowchart LR
    X["x: f32 activations<br/>[in]"] --> QZ["quantize once<br/>Q8_0 blocks (32 values, fp16 scale)<br/>or Q8_K blocks (256 values)"]
    W[("W: [out, in] weight rows<br/>mmap'd, file layout")] --> SPLIT
    SPLIT["rows split into 64-row chunks<br/>schedule(dynamic): next free thread<br/>takes the next chunk"] --> GRP
    QZ --> GRP
    subgraph GRP["per thread: groups of 4 rows"]
        direction TB
        PF["prefetch 272 B ahead<br/>on each of the 4 row streams"] --> LD["load x block once,<br/>convert its scale once"]
        LD --> DOT["4 × int8 dot:<br/>sign trick, maddubs, madd"]
        DOT --> FMA["acc[r] += d_w · d_x · sum<br/>(one FMA per block)"]
        FMA -- "next block" --> PF
    end
    GRP --> HS["hsum in ggml's<br/>hsum_float_8 order"]
    HS --> Y["y[o .. o+3]"]
```

- **4 rows per pass.** Each activation block is loaded and its scale converted once for 4 weight
  rows. 4 beat 1 and 2 ([10-q8_0-multirow](bench/10-q8_0-multirow.txt)).
- **Software prefetch 272 bytes (8 Q8_0 blocks) ahead** along each of the 4 row streams. With 4
  streams per thread the hardware prefetcher alone falls behind. 8 blocks measured best of 4, 8
  and 16.
- **Dynamic scheduling in 64-row chunks.** This CPU mixes P- and E-cores, and WSL2 does not pin
  threads. With equal static shares the slowest thread sets the finish time; 64-row chunks let the
  fast threads take more. At 6 threads this was 7-10% faster than static shares, and faster than
  128-row chunks.
- **Small matvecs stay on one thread** (below 32K multiply-adds), because waking the OpenMP
  workers costs more than the work.
- **The per-block arithmetic is ggml's**: the sign trick with `maddubs`, one FMA per block scaled
  by `d_w * d_x`, and ggml's `hsum_float_8` lane order at the end. That makes every row
  bit-identical to `ggml_vec_dot_q8_0_q8_0` / `ggml_vec_dot_q4_0_q8_0`. A second accumulator to
  break the FMA chain gained only 3-4% at 1 thread ([08-q8_0](bench/08-q8_0.txt)) and would change
  the summation order, so it was not kept.

The Q6_K matvec runs one row at a time with the same dynamic chunks. Only TinyLlama Q4_0's output
matrix is Q6_K, so it did not get the multi-row and prefetch treatment.

### Batched quantized matmul (prefill)

`matmul_q8_0` and `matmul_q4_0` compute `[P, out]` from `[P, in]` Q8_0 activations. Weight rows
are handed out in the same dynamic 64-row chunks, 4 rows per group. For each group, the tokens go
through in tiles of 4 (`dot_tile<4, 4>`): each weight block is loaded and expanded once and feeds
16 accumulators, 4 rows by 4 tokens. A group's weights (at most about 24 KB for 5632-wide rows)
stay in L1 while every token passes over them. Of 1 to 4 tokens per tile, 4 was best or tied.

Each (row, token) accumulator receives exactly the single-token kernel's per-block operations in
the same order. Every result is therefore bit-identical to the decode matvec, and the logits do
not depend on the batch size. The cost is speed: a GEMM-style kernel with a different
accumulation order would be faster (see [Performance](#performance)).

### Packed f32 GEMM

`ops::matmul` is a BLIS/GotoBLAS-style packed matmul. It is a kernel exercise: the forward pass
does not use it, because quantized prefill uses the bit-exact batched kernels above.

The loop nest as `src/ops.cpp` runs it, with where each packed block lives:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    JC["for jc in 0..N step NC = 4080<br/>(column block of B and C)"] --> PC
    PC["for pc in 0..K step KC = 256<br/>(depth block)"] --> PB
    PB["pack B: KC × NC → 16-wide panels<br/>~4 MiB, lives in L3<br/>omp for static, nowait"] --> PA
    PA["pack ALL of A for this pc: round_up(M, 6) × KC<br/>shared by every thread, each panel packed once<br/>omp for static, then barrier"] --> TILES
    TILES["omp for schedule(dynamic, 1) over (ic, jr) tiles<br/>ic step MC = 72 rows, jr step NR = 16 columns<br/>tile's A block 72 KiB → that core's L2"] --> IR
    IR["for ir in 0..MC step MR = 6"] --> UK
    UK["6x16 micro-kernel<br/>C tile in 12 YMM registers<br/>A micro-panel 6 KiB + B micro-panel 16 KiB in L1<br/>12 FMAs per k step"]
    UK -. "next ir" .-> IR
    IR -. "next tile" .-> TILES
    TILES -. "barrier, next pc" .-> PC
    PC -. "next jc" .-> JC
```

Textbook BLIS nests `jc → pc → pack B → ic → pack A → jr → ir`, packing one A block per ic. Here
A is packed for all ic at once, cooperatively, before the (ic, jr) tiles are handed out. The
reasons are below.

- **Micro-kernel 6x16.** A 6 x 16 block of C lives in 12 AVX2 registers for the whole K loop. Each
  step loads 16 floats of B (2 registers), broadcasts 6 floats of A and does 12 FMAs: 15 of the 16
  YMM registers.
- **Cache blocking** for the development machine (L1d 48 KiB, L2 1.25 MiB, L3 20 MiB):
  - `KC = 256`: a B micro-panel (KC x 16 floats, 16 KiB) and an A micro-panel (6 x KC, 6 KiB)
    sit in L1.
  - `MC = 72`: the A block a tile uses (72 x 256 floats, 72 KiB) stays in L2.
  - `NC = 4080`: the packed B block (256 x 4080 floats, about 4 MiB) stays in L3.
- **Threading.** One parallel region for the call. For each (jc, pc) block, all threads pack the
  B panels and then all of A for that K block together, each element exactly once. They then take
  (ic, jr) tiles, one MC-row block of A times one 16-wide panel of B, with `schedule(dynamic, 1)`.
  This differs from the textbook BLIS nest, which packs one A block per ic inside the jc/pc loops:
  with tiles split across threads, that would repack the same A block up to N / 16 times per K
  block.
- **Packing buffers are thread-local and grow-only.** Allocating them per call made a
  single-threaded N = 512 matmul 18% slower (111 vs 136 GFLOP/s, [05](bench/05-2d-split-gemv.txt) vs
  [06](bench/06-regression.txt)), because glibc returns large blocks to the OS and each fresh
  allocation paid for page faults.

### Attention

Attention runs heads in parallel over positions 0..pos. Each KV head serves its group of query
heads (grouped-query attention). Each score is divided by sqrt(head_dim). The softmax subtracts
the maximum and sums the exponentials in double, and the values are summed in position order.
Each head writes only its own output row, so the result does not depend on the thread count.
With an F16 cache each key and value row is converted to f32 as it is read.

## Sampling and chat

Generation is greedy (argmax) by default. With `--temp` above 0 it samples exactly as run.c does:
the logits are divided by the temperature, then softmax, one random draw from run.c's xorshift
generator, then top-p (nucleus) sampling. It samples from the whole distribution when top-p is 0
or 1. The sampler is a port of run.c's, kept in its float arithmetic and operation order. That
includes run.c's top-p cutoff, sort and truncation: glibc's `qsort` is a stable merge sort, so a
stable sort keeps the same order for equal probabilities. The same `--seed` gives the same text
as run.c's `-s`. Generation stops after `--steps` positions or when the model generates EOS.
llama2.c models also stop at BOS, as run.c does.

`--chat` keeps the conversation's KV cache between turns, so each turn prefills only its new
tokens. The chat template is read from the GGUF metadata (`tokenizer.chat_template`). kestrel has
no Jinja engine. It recognizes TinyLlama's Zephyr-style template and implements it directly,
inserting `</s>` as the EOS token id rather than parsing it from text. Other templates are refused
with an error. When the context is full, a reply that fills it is cut off, and a message that no
longer fits is refused until `/reset`.

## Verification

kestrel is checked against reference implementations, not only against itself. The references
are built locally by `tools/download_models.sh`; no reference code is part of this repository.

Each reference, what it checks, and the test that keeps it checked:

```mermaid
flowchart LR
    subgraph REF["Reference"]
        direction TB
        RC["llama2.c run.c"]
        LC["llama.cpp 279ba5e"]
        GG["ggml libggml-cpu"]
        SELF["kestrel itself"]
    end
    subgraph WHAT["What must agree"]
        direction TB
        W1["stories15M greedy text, byte for byte"]
        W2["seeded sampling: RNG, temperature, top-p"]
        W3["tokenizer ids, chat-template ids"]
        W4["TinyLlama Q8_0: 64 greedy tokens<br/>Q4_0: 41 tokens, up to the near-tie"]
        W5["Q8_0 / Q4_0 / Q6_K / Q8_K kernels:<br/>0 bit differences"]
        W6["SIMD kernels = scalar reference, bit for bit"]
        W7["batched prefill = token-by-token, bit for bit"]
        W8["results identical at every thread count"]
    end
    subgraph TEST["Where it is checked"]
        direction TB
        T1["Stories15MTest.GreedyGenerationMatchesLlama2c"]
        T2["Stories15MTest.SampledGenerationMatchesLlama2c<br/>Rng.MatchesLlama2c*"]
        T3["TinyLlamaTest.TokenizerMatchesLlamaCpp<br/>TinyLlamaChatTest.*"]
        T4["TinyLlamaTest.GreedyGenerationMatchesLlamaCpp<br/>TinyLlamaQ4_0Test.GreedyGenerationMatchesLlamaCpp"]
        T5["local program linked to libggml-cpu<br/>(not in the repo)"]
        T6["DotQ8_0.MatchesScalarReferenceExactly<br/>Q4_0, Q6_K .DotMatchesReferenceExactly<br/>Q8_K.ScaleSignTiesAndSums"]
        T7["*.PrefillMatchesForwardBitForBit<br/>MatmulQuantized.EveryTokenMatchesMatvecBitForBit"]
        T8["MatvecQ8_0Test.IdenticalAcrossThreadCounts<br/>Attention.MatchesNaiveWhenThreaded"]
    end
    RC --> W1 --> T1
    RC --> W2 --> T2
    LC --> W3 --> T3
    LC --> W4 --> T4
    GG --> W5 --> T5
    W5 -. "pinned in the repo by" .-> T6
    SELF --> W6 --> T6
    SELF --> W7 --> T7
    SELF --> W8 --> T8
```

Every test runs under four build configurations, two of them with ASan/UBSan (see
[Tests](#tests)).

### stories15M vs llama2.c

For each prompt in [stories15M_golden.txt](../tests/data/stories15M_golden.txt), kestrel's text
is byte-identical to Karpathy's `run.c` (greedy, 64 steps) at 1, 6 and 16 threads. The prompt
token ids are identical too. kestrel's arithmetic is not bit-identical to run.c: it uses FMA,
several partial sums and double-precision norm sums. So this holds because those last-bit
differences never change the argmax on these prompts.

### TinyLlama 1.1B Q8_0 vs llama.cpp

Prompt "Once upon a time", 64 greedy tokens.

- **Tokenizer.** The prompt token ids are identical (`1 9038 2501 263 931`). So are
  llama-tokenize's ids for 10 more strings: punctuation, digits, newlines, accented and CJK text,
  an emoji needing byte fallback, an unknown character, and leading and double spaces. Prompt
  text that spells a special token, such as `</s>`, is not parsed as one, as in run.c; llama.cpp
  parses it.
- **Chat prompts.** kestrel's chat-template token ids are identical to llama-tokenize's on the
  rendered text (`<|system|>\n...</s>\n<|user|>\n...</s>\n<|assistant|>\n`, special tokens
  parsed). This holds for one turn with and without a system message, and for two turns. The
  rendering is the template's own: Hugging Face's `trim_blocks`, as llama.cpp's Jinja engine
  renders it.
- **Generation.** Stock `llama-simple` stores its KV cache in F16, with flash attention. Its
  output and kestrel's agree for the first 31 generated tokens. They then take different sides of
  a near-tie between " girl" and " person":

  | step 31 | top-1 logit | runner-up | margin |
  |---|---|---|---|
  | llama.cpp, F16 KV cache (stock) | girl 17.2488 | person 17.2332 | 0.0156 |
  | llama.cpp, F32 KV cache | person 17.3264 | girl 17.2324 | 0.0941 |
  | kestrel (F32 KV cache) | person 17.3259 | girl 17.2841 | 0.0418 |

  With its KV cache switched to F32 (a local patch, never committed), llama.cpp produces exactly
  kestrel's 64 tokens. Those are the golden tokens in
  [tinyllama_q8_0_golden.txt](../tests/data/tinyllama_q8_0_golden.txt). The logits are close but
  not bit-identical (mean top-1 difference about 0.03), because ggml's elementwise ops (SiLU,
  softmax, RoPE angles) round differently.
- **The F16 KV cache does not explain step 31.** With `--kv-type f16` kestrel still picks
  " person" (17.2949 vs 17.2584, margin 0.0366, against 0.0418 with an f32 cache), so it still
  differs from stock llama.cpp there. Rounding q to fp16 as well, as ggml's flash attention does,
  was tried locally and still gave " person" (margin 0.0482). There is therefore no F16 golden
  file. With an F16 cache, stories15M still produces run.c's greedy tokens for every golden prompt
  (a test). With an F16 cache, TinyLlama also differs from kestrel's own f32 run at step 62,
  another near-tie: " but" by 0.0657, where the f32 cache gives " with" by 0.0188.
- **RoPE convention.** This was checked in llama.cpp's source rather than assumed: the `llama`
  architecture uses ggml's normal mode, which rotates adjacent pairs, as kestrel does.

### TinyLlama 1.1B Q4_0 vs llama.cpp

The Q4_0 file stores every layer matrix and the token embedding as Q4_0, and only
`output.weight` as Q6_K. By default llama.cpp repacks Q4_0 matrices for its own 8x8 GEMV kernels,
which round differently. With repacking off (`use_extra_bufts = false`), decode runs exactly the
ggml kernels kestrel matches. All three llama.cpp runs (no repack, repack, stock F16 KV cache)
give the same 64 tokens. kestrel matches the first 41 generated tokens, then takes the other side
of a near-tie after "...decided to take her to the park":

| step 41 | top-1 logit | runner-up | margin |
|---|---|---|---|
| llama.cpp, F32 KV cache, no repack | . 16.7808 | for 16.7654 | 0.0155 |
| llama.cpp, F32 KV cache, repack | . 16.7557 | for 16.7347 | 0.0210 |
| llama.cpp, F16 KV cache (stock) | . 16.7754 | for 16.7514 | 0.0240 |
| kestrel (F32 KV cache) | for 16.7779 | . 16.7200 | 0.0578 |

The weight kernels agree exactly (below), so the gap comes from the f32 operations: RMSNorm,
RoPE, softmax, SiLU and attention. Over steps 0-40 they move the top logit by 0.022 in the median,
about as much as for Q8_0 (0.024), and more than llama.cpp's own margin at step 41. Feeding
llama.cpp the prompt one token at a time instead of as a batch changes no logit. The golden test
checks the 41 matching tokens ([tinyllama_q4_0_golden.txt](../tests/data/tinyllama_q4_0_golden.txt)).

### Quantized kernels vs ggml

Quantization and the dot products follow ggml's AVX2 code. For Q8_0 that means a scale of
`amax/127` stored as fp16, round half to even, the sign trick with `maddubs`, a per-block FMA and
ggml's lane summation order. A local program linked against llama.cpp's `libggml-cpu` compared
kestrel's kernels with ggml's and found 0 bit differences in:

| Kernel | Cases compared |
|---|---|
| Q8_0 quantize, dot product | 2,000 random rows |
| Q8_0 matvec | 1,999 rows (every row-tail case of the 4-row kernel) |
| Q4_0 dequantize | 5.5M values |
| Q4_0 x Q8_0 dot product, matvec | 2,000 rows, 1,999 rows |
| Q8_K quantize | 22,980 blocks, 7,660 with exact .5 ties |
| Q6_K dequantize | 5.9M values |
| Q6_K x Q8_K dot product, matvec | 2,000 rows, 33,999 rows |

Q8_K quantization only matched once `src/quant.cpp` was built with `-ffp-contract=off`. GCC fuses
`iscale * x + 12582912.f` into an FMA even in ISO C++ mode, which skips a rounding that ggml's C
code does and changes ties.

That program is not in the repository. In the repository, tests check the SIMD kernels bit for
bit against plain scalar references, and check that results are identical at every thread count.

### Sampling vs llama2.c

On stories15M with `-t 1.0 -p 0.9 -s 42 -n 256` and the default empty prompt, kestrel's output is
byte-identical to run.c's: 688 bytes, 170 tokens up to run.c's BOS stop, at 1, 16 and all
threads. So is a 256-step case with top-p 0.95.

Exact agreement is a property of these cases, not a guarantee, because kestrel's logits differ
from run.c's in the last bits. Top-p cuts off the long tail, which keeps the margins wide.
Sampling from the whole distribution (top-p 0 or 1) is fragile: with the coin near 1 it picks a
tail token after summing about 32,000 probabilities. Of three such runs tried, one matched and
two diverged partway. For example, `-t 1.2 -p 1.0 -s 123` diverged at generated step 81, where the
two cumulative sums differed by 5.4e-7 at a coin of 0.99925858. The details are in
[stories15M_sampled_golden.txt](../tests/data/stories15M_sampled_golden.txt).

### Tests

`ctest` runs 161 tests. With models present, the golden tests cover:

- the stories15M cases at 1 thread and at all threads;
- the three seeded sampling cases against run.c's tokens;
- the chat-template ids against llama-tokenize;
- the TinyLlama cases. Tokenizer ids and weight types are always checked. The generated tokens
  are checked whenever the AVX2 kernels are built in: all 64 for Q8_0, plus a chat reply that must
  stop at EOS, and the 41 before the near-tie for Q4_0. They are skipped in a plain Debug build,
  where the scalar fallback would take minutes.

Prefill tests check that batched prefill gives bit-identical logits to token-by-token prefill on
every model.

Unit tests cover the rest:

- the sampler's pieces: RNG values from run.c's functions, the multinomial and top-p boundaries,
  ties, sampling frequencies;
- chat sessions: a second turn over the kept KV cache equals feeding the whole conversation from
  position 0; the context-limit error and `/reset`;
- the GGUF parser: every metadata type, alignment edge cases, every truncation of a file throws;
- shape validation of models;
- fp16 conversion: every half value, and all rounding cases against F16C, for one value and for
  whole rows;
- the F16 KV cache;
- the kernels against naive references.

Tests that need a model skip cleanly when `models/` is empty, as in CI.

All 161 tests pass in four configurations:

| Configuration | Purpose |
|---|---|
| Debug + ASan/UBSan | memory and undefined-behaviour errors, scalar fallback paths |
| Debug + ASan/UBSan + `-march=native` | the AVX2/F16C paths under sanitizers |
| Release, native | the configuration that is benchmarked |
| Release, `KESTREL_OPENMP=OFF` | the single-threaded build compiles and behaves the same |

CI runs the first, third and fourth (without models), plus a clang-format check.

## Performance

Machine: Intel Core i5-13450HX laptop (6 P-cores with Hyper-Threading + 4 E-cores, 16 threads,
20 MiB L3), 7 GiB of RAM visible to WSL2 on Windows, GCC 13.3, Release with `-march=native`.

This is one laptop under WSL2. The CPU clock is not fixed and was not measured, and Windows
schedules the threads across P- and E-cores. kestrel's single-thread numbers repeat within a few
percent; llama.cpp's varied by up to 14% in the final pass. 6-thread numbers swing by 10 to 20%
between runs. Later comparisons therefore run variants interleaved and report medians, but
differences of a few percent at 6 threads are within noise.

### Matmul, single precision

N x N x N, GFLOP/s. Single-core peak is taken as 147 GFLOP/s: 2 FMA units x 8 floats x 2 FLOP x
4.6 GHz, the P-core maximum turbo in Intel's specification.

| Version | N=1024 | % of 1-core peak | Source |
|---|---|---|---|
| naive i-k-j loop, `-O3` | 19.8 | 13% | [baseline](bench/baseline.txt) |
| naive, `-march=native` | 25.9 | 18% | [02-blocked](bench/02-blocked.txt) |
| cache-blocked (64 x 256 x 64) | 27.1 | 18% | [03-microkernel](bench/03-microkernel.txt) |
| packed A/B + AVX2/FMA 6x16 micro-kernel | 131.1 | 89% | [06-regression](bench/06-regression.txt) |
| same, OpenMP 2D tile split, 6 threads | 472.9 | 3.6x one thread | [06-regression](bench/06-regression.txt) |
| same, 16 threads, N=2048 | 573.2 | 4.5x one thread | [05-2d-split-gemv](bench/05-2d-split-gemv.txt) |

### Matrix-vector (decode), against memory bandwidth

The ceiling is a measured read-only STREAM-style benchmark: **58.5 GB/s** at 6 threads (24.2 GB/s
at 1 thread; more threads are slower) ([05-2d-split-gemv](bench/05-2d-split-gemv.txt)). GB/s counts
the weight bytes read. Every matrix here is larger than L3, or cycled through copies that are.

| Kernel | Shape [out, in] | 1 thread | 6 threads | 6 threads, % of 58.5 | Source |
|---|---|---|---|---|---|
| f32 GEMV, x[1,in] W[in,out], column chunks | [11008, 4096] | 16.1 | 42.3 | 72% | [07-matvec](bench/07-matvec.txt) |
| f32 row-dot matvec, W[out,in] | [4096, 4096] | 19.6 | 57.6 | 98% | [07-matvec](bench/07-matvec.txt) |
| f32 row-dot matvec | [11008, 4096] | 21.5 | 53.0 | 91% | [07-matvec](bench/07-matvec.txt) |
| Q8_0, first version | [32000, 2048] | 14.0 | 47.4 | 81% | [10-q8_0-multirow](bench/10-q8_0-multirow.txt) |
| Q8_0, 4 rows/pass + prefetch + dynamic chunks | [32000, 2048] | 18.3 | 53.6 | 92% | [10-q8_0-multirow](bench/10-q8_0-multirow.txt) |

Q8_0 stores 34 bytes per 32 weights instead of 128, so at the same GB/s it is 3.8x faster than
f32. At 1 thread the Q8_0 kernel is limited by compute, not bandwidth.

### TinyLlama 1.1B vs llama.cpp: decode

These are the final numbers from one interleaved pass ([11-final](bench/11-final.txt)): 5 rounds,
each running every configuration once, median of the 5, with nothing else running.

- **llama.cpp setup.** Commit 279ba5e (CPU Release build, `GGML_NATIVE=ON`) through `llama-bench`
  with stock settings: F16 KV cache, flash attention, and Q4_0 matrices repacked for its own 8x8
  kernels.
- **kestrel setup.** Its f32 KV cache.
- **What is timed.** Decode is 64 generated tokens (`llama-bench -n 64`); kestrel times the 63
  steps after the first.
- **GB/s.** The weight bytes read per step (1,099.4 MB for Q8_0, 599.1 MB for Q4_0) times tok/s,
  as a share of the 58.5 GB/s ceiling.

| Model | Threads | kestrel tok/s | kestrel GB/s | llama.cpp tok/s | llama.cpp GB/s | kestrel / llama.cpp |
|---|---|---|---|---|---|---|
| Q8_0 | 1 | 17.75 | 19.5 (33%) | 14.86 | 16.3 (28%) | 1.19 |
| Q8_0 | 6 | 42.20 | 46.4 (79%) | 46.11 | 50.7 (87%) | 0.92 |
| Q4_0 | 1 | 17.33 | 10.4 (18%) | 24.07 | 14.4 (25%) | 0.72 |
| Q4_0 | 6 | 60.07 | 36.0 (62%) | 77.22 | 46.3 (79%) | 0.78 |

- **Q8_0 at 1 thread, kestrel is faster.** Its kernel does the same arithmetic as ggml's, but four
  rows share each activation block and the weights are prefetched.
- **Q8_0 at 6 threads, llama.cpp gets closer to the memory ceiling.**
- **Q4_0, llama.cpp is faster at both thread counts.** At 1 thread kestrel's Q4_0 kernel is
  compute-bound on unpacking nibbles: it decodes no faster than Q8_0 while reading 45% fewer
  bytes. llama.cpp's repacked Q4_0 layout feeds its kernels more efficiently, but it rounds
  differently from `vec_dot`. kestrel keeps `vec_dot`'s order to stay bit-exact, so it does not
  use that layout.
- **The earlier Q8_0 numbers hold.** In [10](bench/10-q8_0-multirow.txt) Q8_0 decoded at
  17.77 / 43.81 tok/s. The 6-thread figure is now 3.7% lower, but llama.cpp's is 3.3% lower than
  in that run too, so this is the machine's state.
- **`-ffp-contract=off` costs nothing.** It is set on `src/quant.cpp` for bit-exact Q8_K. Builds
  with and without it decode Q8_0 within 1% of each other (noise), and their Q8_0 and Q4_0
  kernels compile to identical instructions.

### TinyLlama 1.1B vs llama.cpp: prefill

A 128-token prompt (127 tokens of text plus BOS). kestrel is measured with batched prefill and
with `--batch 1` (one token at a time); llama.cpp with `llama-bench -p 128`. Both report prompt
tokens per second.

| Model | Threads | kestrel batched | kestrel token by token | batched speedup | llama.cpp | kestrel / llama.cpp |
|---|---|---|---|---|---|---|
| Q8_0 | 1 | 39.0 | 17.8 | 2.20x | 56.0 | 0.70 |
| Q8_0 | 6 | 127.0 | 42.5 | 2.99x | 177.4 | 0.72 |
| Q4_0 | 1 | 36.8 | 17.2 | 2.14x | 76.3 | 0.48 |
| Q4_0 | 6 | 119.2 | 59.1 | 2.02x | 267.2 | 0.45 |

- **Batching is 2-3x faster than token-by-token prefill.** Each weight matrix is read once per
  batch, and each loaded weight block serves 4 tokens.
- **llama.cpp is still faster.** Its prompt path uses GEMM kernels, each with its own accumulation
  order: llamafile's tinyBLAS for Q8_0, and the repacked Q4_0 GEMM.
- **kestrel's batched kernel keeps `vec_dot`'s per-block order for every (row, token).** That is
  why batched logits equal token-by-token logits bit for bit. With that arithmetic the kernel is
  compute-bound.
- **The run-to-run spread is wide.** kestrel's 1-thread runs repeat within about 5%. llama.cpp's
  1-thread decode varied by up to 14%. One of the five rounds was slow for every 6-thread
  configuration, which the medians absorb.

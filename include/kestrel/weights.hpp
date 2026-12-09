#pragma once

// Weight views shared by every model format: the Transformer runs on these,
// whether they come from a llama2.c checkpoint or a GGUF file.

#include <cstddef>
#include <vector>

#include "kestrel/quant.hpp"

namespace kestrel {

enum class WeightType { F32, Q8_0, Q4_0, Q6_K };

// A row-major matrix [rows, cols] (= [out, in] for a matvec) that lives in
// someone else's memory, usually a memory-mapped model file. A quantized row
// is cols / 32 blocks (Q8_0, Q4_0) or cols / 256 super-blocks (Q6_K).
struct Matrix {
    WeightType type = WeightType::F32;
    const void* data = nullptr;
    std::size_t rows = 0;
    std::size_t cols = 0;

    const float* f32() const { return static_cast<const float*>(data); }
    const BlockQ8_0* q8_0() const { return static_cast<const BlockQ8_0*>(data); }
    const BlockQ4_0* q4_0() const { return static_cast<const BlockQ4_0*>(data); }
    const BlockQ6_K* q6_K() const { return static_cast<const BlockQ6_K*>(data); }

    // Values per block of this type (1 for F32).
    std::size_t block_values() const;

    // Writes row `r` as cols floats (dequantizing quantized rows).
    void row(std::size_t r, float* out) const;
};

// One decoder layer. Norm weights are always f32 vectors.
struct LayerMatrices {
    const float* attn_norm = nullptr;  // [dim]
    Matrix wq;                         // [dim, dim]
    Matrix wk;                         // [kv_dim, dim]
    Matrix wv;                         // [kv_dim, dim]
    Matrix wo;                         // [dim, dim]
    const float* ffn_norm = nullptr;   // [dim]
    Matrix w_gate;                     // [hidden_dim, dim]  (llama2.c w1)
    Matrix w_down;                     // [dim, hidden_dim]  (llama2.c w2)
    Matrix w_up;                       // [hidden_dim, dim]  (llama2.c w3)
};

struct LlamaWeights {
    Matrix token_embedding;  // [vocab, dim]
    std::vector<LayerMatrices> layers;
    const float* output_norm = nullptr;  // [dim]
    Matrix output;                       // [vocab, dim]
};

// Bytes of a matrix's data (34 bytes per 32 values for Q8_0, 18 for Q4_0,
// 210 per 256 for Q6_K).
std::size_t matrix_bytes(const Matrix& m);

// Weight bytes one decode step reads: every matrix and norm once, but only
// one row of the token embedding (unless it is also the output matrix, which
// is then read in full as the output). Decode is bandwidth-bound, so this over
// the time per token is the achieved weight bandwidth.
std::size_t bytes_per_token(const LlamaWeights& weights);

}  // namespace kestrel

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "kestrel/tensor.hpp"

// Building blocks for Llama-style decoder layers, for one token at a time
// (decode). Shape problems throw std::invalid_argument; out-of-range layers
// or positions throw std::out_of_range.
namespace kestrel::ops {

// Rotary position embedding, applied in place to x = q or k for one token.
// x is [n_heads, head_dim]; head_dim must equal x.shape()[1] and be even.
//
// Follows the llama2.c convention: within each head, adjacent pairs
// (x[2i], x[2i+1]) are rotated by the angle pos * freq_i, where
// freq_i = 1 / theta^(2i / head_dim).
void rope(Tensor& x, std::size_t pos, std::size_t head_dim, float theta = 10000.0f);

// Element type of the KV cache. F16 halves its memory (llama.cpp's default);
// values are rounded to nearest even when written, so keys or values beyond
// fp16's range (|x| > 65504) become infinite.
enum class KVType { F32, F16 };

// "f32" or "f16".
const char* kv_type_name(KVType type);

// Key/value cache for every layer of a model, allocated once up front.
// K and V each live in one contiguous buffer laid out as
// [n_layers][max_seq_len][n_kv_heads][head_dim], zero-initialized, with
// elements of type `type`.
class KVCache {
   public:
    KVCache(std::size_t n_layers, std::size_t max_seq_len, std::size_t n_kv_heads,
            std::size_t head_dim, KVType type = KVType::F32);

    std::size_t n_layers() const { return n_layers_; }
    std::size_t max_seq_len() const { return max_seq_len_; }
    std::size_t n_kv_heads() const { return n_kv_heads_; }
    std::size_t head_dim() const { return head_dim_; }
    KVType type() const { return type_; }

    // Bytes of K and V storage together.
    std::size_t bytes() const;

    // Stores this token's k and v (each [n_kv_heads, head_dim]) at `pos`,
    // converting to fp16 for an F16 cache.
    void write(std::size_t layer, std::size_t pos, const Tensor& k, const Tensor& v);

    // Read-only views of one position's keys / values: n_kv_heads * head_dim
    // elements, head after head. The float views need an F32 cache, the
    // fp16 views (raw half bits) an F16 cache; the other type throws
    // std::logic_error.
    const float* key_at(std::size_t layer, std::size_t pos) const;
    const float* value_at(std::size_t layer, std::size_t pos) const;
    const std::uint16_t* key_at_f16(std::size_t layer, std::size_t pos) const;
    const std::uint16_t* value_at_f16(std::size_t layer, std::size_t pos) const;

    // Copies of a layer's keys / values for positions 0..pos (inclusive),
    // shaped [pos + 1, n_kv_heads, head_dim], as floats for either type.
    Tensor read_keys(std::size_t layer, std::size_t pos) const;
    Tensor read_values(std::size_t layer, std::size_t pos) const;

   private:
    // Index of the first element of (layer, pos) in the K / V buffers.
    std::size_t offset(std::size_t layer, std::size_t pos) const;
    void require(KVType type, const char* caller) const;
    Tensor read(bool keys, std::size_t layer, std::size_t pos) const;

    std::size_t n_layers_;
    std::size_t max_seq_len_;
    std::size_t n_kv_heads_;
    std::size_t head_dim_;
    KVType type_;
    // Only the pair matching type_ is allocated.
    std::vector<float> keys_;
    std::vector<float> values_;
    std::vector<std::uint16_t> keys_f16_;
    std::vector<std::uint16_t> values_f16_;
};

// Causal self-attention for the token at `pos`, reading keys and values for
// positions 0..pos from `cache` at `layer`. q is [n_heads, head_dim]; returns
// [n_heads, head_dim].
//
// Grouped-query attention: n_heads must be a multiple of n_kv_heads, and
// query head h uses kv head h / (n_heads / n_kv_heads). n_kv_heads must match
// the cache. Heads are computed in parallel with OpenMP.
//
// Works on either cache type. An F16 cache's rows are converted to f32 as
// they are read and then go through the same f32 arithmetic (softmax sum in
// double), so the result equals that of an F32 cache holding the same
// fp16-rounded keys and values, bit for bit.
Tensor attention(const Tensor& q, const KVCache& cache, std::size_t layer, std::size_t pos,
                 std::size_t n_kv_heads);

// Same, writing into `out`, which must already be [n_heads, head_dim]. Does
// not allocate once each thread's score buffer has grown to pos + 1 floats.
void attention(const Tensor& q, const KVCache& cache, std::size_t layer, std::size_t pos,
               std::size_t n_kv_heads, Tensor& out);

// SwiGLU gate: silu(gate) * up, elementwise. Shapes must match exactly.
Tensor swiglu(const Tensor& gate, const Tensor& up);

// Raw-array version: out[i] = silu(gate[i]) * up[i] for i < n. out may be gate.
void swiglu(const float* gate, const float* up, float* out, std::size_t n);

}  // namespace kestrel::ops

#include "kestrel/llama_ops.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "kestrel/quant.hpp"

namespace kestrel::ops {

namespace {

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

// Below this many multiply-adds per call, attention runs on one thread.
// Same reasoning as matmul's threshold: 64^3 = 262,144 multiply-adds is a
// few microseconds of work, about what starting a thread team costs. For a
// 32-head, head_dim 128 model (2 * 32 * 128 = 8,192 multiply-adds per
// position for scores and values) threads start helping around pos 32.
constexpr std::size_t kAttentionParallelMinWork = 64 * 64 * 64;

}  // namespace

// --- RoPE ----------------------------------------------------------------------

void rope(Tensor& x, std::size_t pos, std::size_t head_dim, float theta) {
    if (x.ndim() != 2 || x.shape()[1] != head_dim) {
        throw std::invalid_argument("rope: x must be [n_heads, " + std::to_string(head_dim) +
                                    "], got " + shape_to_string(x.shape()));
    }
    if (head_dim % 2 != 0) {
        throw std::invalid_argument("rope: head_dim must be even, got " + std::to_string(head_dim));
    }

    const std::size_t n_heads = x.shape()[0];
    for (std::size_t i = 0; i < head_dim; i += 2) {
        // i is the even index 2 * pair, so i / head_dim is the 2i / head_dim
        // of the formula. The angle is computed in double: pos * freq for
        // pos in the thousands would lose digits in float.
        const double freq = 1.0 / std::pow(static_cast<double>(theta),
                                           static_cast<double>(i) / static_cast<double>(head_dim));
        const double angle = static_cast<double>(pos) * freq;
        const float cos_a = static_cast<float>(std::cos(angle));
        const float sin_a = static_cast<float>(std::sin(angle));

        for (std::size_t h = 0; h < n_heads; ++h) {
            float* pair = x.data() + h * head_dim + i;
            const float x0 = pair[0];
            const float x1 = pair[1];
            pair[0] = x0 * cos_a - x1 * sin_a;
            pair[1] = x0 * sin_a + x1 * cos_a;
        }
    }
}

// --- KV cache ------------------------------------------------------------------

const char* kv_type_name(KVType type) {
    return type == KVType::F16 ? "f16" : "f32";
}

KVCache::KVCache(std::size_t n_layers, std::size_t max_seq_len, std::size_t n_kv_heads,
                 std::size_t head_dim, KVType type)
    : n_layers_(n_layers),
      max_seq_len_(max_seq_len),
      n_kv_heads_(n_kv_heads),
      head_dim_(head_dim),
      type_(type) {
    const std::size_t n = n_layers * max_seq_len * n_kv_heads * head_dim;
    if (type == KVType::F16) {
        keys_f16_.assign(n, 0);  // 0x0000 is +0.0
        values_f16_.assign(n, 0);
    } else {
        keys_.assign(n, 0.0f);
        values_.assign(n, 0.0f);
    }
}

std::size_t KVCache::bytes() const {
    return keys_.size() * sizeof(float) + values_.size() * sizeof(float) +
           keys_f16_.size() * sizeof(std::uint16_t) + values_f16_.size() * sizeof(std::uint16_t);
}

std::size_t KVCache::offset(std::size_t layer, std::size_t pos) const {
    if (layer >= n_layers_) {
        throw std::out_of_range("KVCache: layer " + std::to_string(layer) + " out of range (" +
                                std::to_string(n_layers_) + " layers)");
    }
    if (pos >= max_seq_len_) {
        throw std::out_of_range("KVCache: position " + std::to_string(pos) +
                                " out of range (max_seq_len " + std::to_string(max_seq_len_) + ")");
    }
    const std::size_t token_size = n_kv_heads_ * head_dim_;
    return (layer * max_seq_len_ + pos) * token_size;
}

void KVCache::require(KVType type, const char* caller) const {
    if (type_ != type) {
        throw std::logic_error(std::string("KVCache::") + caller + " needs an " +
                               kv_type_name(type) + " cache, this one is " + kv_type_name(type_));
    }
}

void KVCache::write(std::size_t layer, std::size_t pos, const Tensor& k, const Tensor& v) {
    const Tensor::Shape expected{n_kv_heads_, head_dim_};
    if (k.shape() != expected || v.shape() != expected) {
        throw std::invalid_argument("KVCache::write: k and v must be " + shape_to_string(expected) +
                                    ", got " + shape_to_string(k.shape()) + " and " +
                                    shape_to_string(v.shape()));
    }
    const std::size_t start = offset(layer, pos);
    if (type_ == KVType::F16) {
        fp32_to_fp16_row(k.data(), keys_f16_.data() + start, k.numel());
        fp32_to_fp16_row(v.data(), values_f16_.data() + start, v.numel());
        return;
    }
    for (std::size_t i = 0; i < k.numel(); ++i) {
        keys_[start + i] = k.data()[i];
        values_[start + i] = v.data()[i];
    }
}

const float* KVCache::key_at(std::size_t layer, std::size_t pos) const {
    require(KVType::F32, "key_at");
    return keys_.data() + offset(layer, pos);
}

const float* KVCache::value_at(std::size_t layer, std::size_t pos) const {
    require(KVType::F32, "value_at");
    return values_.data() + offset(layer, pos);
}

const std::uint16_t* KVCache::key_at_f16(std::size_t layer, std::size_t pos) const {
    require(KVType::F16, "key_at_f16");
    return keys_f16_.data() + offset(layer, pos);
}

const std::uint16_t* KVCache::value_at_f16(std::size_t layer, std::size_t pos) const {
    require(KVType::F16, "value_at_f16");
    return values_f16_.data() + offset(layer, pos);
}

Tensor KVCache::read(bool keys, std::size_t layer, std::size_t pos) const {
    const std::size_t start = offset(layer, 0);
    offset(layer, pos);  // bounds check for pos
    Tensor out(Tensor::Shape{pos + 1, n_kv_heads_, head_dim_});
    if (type_ == KVType::F16) {
        const std::vector<std::uint16_t>& src = keys ? keys_f16_ : values_f16_;
        fp16_to_fp32_row(src.data() + start, out.data(), out.numel());
    } else {
        const std::vector<float>& src = keys ? keys_ : values_;
        for (std::size_t i = 0; i < out.numel(); ++i) {
            out.data()[i] = src[start + i];
        }
    }
    return out;
}

Tensor KVCache::read_keys(std::size_t layer, std::size_t pos) const {
    return read(true, layer, pos);
}

Tensor KVCache::read_values(std::size_t layer, std::size_t pos) const {
    return read(false, layer, pos);
}

// --- Attention -----------------------------------------------------------------

namespace {

// A key or value row as floats: an f32 row is used in place, an fp16 row is
// converted into `scratch` (head_dim floats) first. Either way the attention
// arithmetic below is the same, so an F16 cache gives exactly the result of
// an F32 cache holding the fp16-rounded values.
inline const float* row_f32(const float* row, float* /*scratch*/, std::size_t /*n*/) {
    return row;
}
inline const float* row_f32(const std::uint16_t* row, float* scratch, std::size_t n) {
    fp16_to_fp32_row(row, scratch, n);
    return scratch;
}

// The attention loop for cache elements of type T (float or fp16 bits).
// Arguments are already validated; keys / values point at position 0 of the
// layer.
template <typename T>
void attention_heads(const Tensor& q, const T* keys, const T* values, std::size_t seq_len,
                     std::size_t n_kv_heads, std::size_t head_dim, Tensor& out) {
    const std::size_t n_heads = q.shape()[0];
    const std::size_t heads_per_kv = n_heads / n_kv_heads;
    const std::size_t token_size = n_kv_heads * head_dim;
    // Divide by sqrt(head_dim) rather than multiply by its reciprocal: the
    // two round differently in the last bit, and dividing matches llama2.c.
    const float sqrt_head_dim = std::sqrt(static_cast<float>(head_dim));

    [[maybe_unused]] const bool use_threads =
        2 * n_heads * seq_len * head_dim >= kAttentionParallelMinWork;

    // Each head is independent and writes only its own row of out, so heads
    // can run on any thread in any order; the result does not depend on the
    // thread count.
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (use_threads)
#endif
    for (std::size_t h = 0; h < n_heads; ++h) {
        const std::size_t kv_head = h / heads_per_kv;
        const float* q_h = q.data() + h * head_dim;
        // Per-thread buffers, reused across calls (they only grow), so
        // steady-state decoding does not allocate. Inside the parallel loop
        // thread_local is each worker's own buffer, which is what we want.
        // `row` holds one converted fp16 row (unused for an f32 cache).
        thread_local std::vector<float> scores;
        thread_local std::vector<float> row;
        if (scores.size() < seq_len) {
            scores.resize(seq_len);
        }
        if (row.size() < head_dim) {
            row.resize(head_dim);
        }

        // scores[t] = q_h . k_t / sqrt(head_dim), tracking the max for softmax.
        float max_score = -INFINITY;
        for (std::size_t t = 0; t < seq_len; ++t) {
            const float* k_t =
                row_f32(keys + t * token_size + kv_head * head_dim, row.data(), head_dim);
            float dot = 0.0f;
            for (std::size_t d = 0; d < head_dim; ++d) {
                dot += q_h[d] * k_t[d];
            }
            scores[t] = dot / sqrt_head_dim;
            if (scores[t] > max_score) {
                max_score = scores[t];
            }
        }

        // Softmax over t: subtract the max so exp cannot overflow, and add
        // up the exponentials in double (seq_len can be in the thousands).
        double sum = 0.0;
        for (std::size_t t = 0; t < seq_len; ++t) {
            scores[t] = std::exp(scores[t] - max_score);
            sum += static_cast<double>(scores[t]);
        }
        for (std::size_t t = 0; t < seq_len; ++t) {
            scores[t] = static_cast<float>(static_cast<double>(scores[t]) / sum);
        }

        // out_h = sum over t of weight[t] * v_t.
        float* out_h = out.data() + h * head_dim;
        for (std::size_t d = 0; d < head_dim; ++d) {
            out_h[d] = 0.0f;
        }
        for (std::size_t t = 0; t < seq_len; ++t) {
            const float* v_t =
                row_f32(values + t * token_size + kv_head * head_dim, row.data(), head_dim);
            const float weight = scores[t];
            for (std::size_t d = 0; d < head_dim; ++d) {
                out_h[d] += weight * v_t[d];
            }
        }
    }
}

}  // namespace

void attention(const Tensor& q, const KVCache& cache, std::size_t layer, std::size_t pos,
               std::size_t n_kv_heads, Tensor& out) {
    if (n_kv_heads != cache.n_kv_heads()) {
        throw std::invalid_argument("attention: n_kv_heads " + std::to_string(n_kv_heads) +
                                    " does not match the cache's " +
                                    std::to_string(cache.n_kv_heads()));
    }
    const std::size_t head_dim = cache.head_dim();
    if (q.ndim() != 2 || q.shape()[1] != head_dim) {
        throw std::invalid_argument("attention: q must be [n_heads, " + std::to_string(head_dim) +
                                    "], got " + shape_to_string(q.shape()));
    }
    const std::size_t n_heads = q.shape()[0];
    if (n_kv_heads == 0 || n_heads % n_kv_heads != 0) {
        throw std::invalid_argument("attention: n_heads " + std::to_string(n_heads) +
                                    " must be a multiple of n_kv_heads " +
                                    std::to_string(n_kv_heads));
    }
    if (out.shape() != Tensor::Shape{n_heads, head_dim}) {
        throw std::invalid_argument("attention: out must be " +
                                    shape_to_string(Tensor::Shape{n_heads, head_dim}) + ", got " +
                                    shape_to_string(out.shape()));
    }

    // Keys and values for one layer are contiguous across positions, so
    // position t of kv head g starts at base + t * token_size + g * head_dim.
    // Fetching position `pos` first bounds-checks layer and pos before going
    // parallel.
    if (cache.type() == KVType::F16) {
        cache.key_at_f16(layer, pos);
        attention_heads(q, cache.key_at_f16(layer, 0), cache.value_at_f16(layer, 0), pos + 1,
                        n_kv_heads, head_dim, out);
    } else {
        cache.key_at(layer, pos);
        attention_heads(q, cache.key_at(layer, 0), cache.value_at(layer, 0), pos + 1, n_kv_heads,
                        head_dim, out);
    }
}

Tensor attention(const Tensor& q, const KVCache& cache, std::size_t layer, std::size_t pos,
                 std::size_t n_kv_heads) {
    if (q.ndim() != 2) {
        throw std::invalid_argument("attention: q must be 2D, got " + shape_to_string(q.shape()));
    }
    Tensor out(Tensor::Shape{q.shape()[0], cache.head_dim()});
    attention(q, cache, layer, pos, n_kv_heads, out);
    return out;
}

// --- SwiGLU --------------------------------------------------------------------

void swiglu(const float* gate, const float* up, float* out, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        const float g = gate[i];
        // silu(g) = g * sigmoid(g), written as llama2.c does (multiply by the
        // reciprocal) so the rounding matches.
        const float silu_g = g * (1.0f / (1.0f + std::exp(-g)));
        out[i] = silu_g * up[i];
    }
}

Tensor swiglu(const Tensor& gate, const Tensor& up) {
    if (gate.shape() != up.shape()) {
        throw std::invalid_argument("swiglu: shape mismatch " + shape_to_string(gate.shape()) +
                                    " vs " + shape_to_string(up.shape()));
    }
    Tensor out(gate.shape());
    swiglu(gate.data(), up.data(), out.data(), gate.numel());
    return out;
}

}  // namespace kestrel::ops

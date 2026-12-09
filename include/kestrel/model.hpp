#pragma once

#include <cstddef>
#include <string>

#include "kestrel/weights.hpp"

namespace kestrel {

// A read-only memory mapping of a whole file. The mapping is removed when the
// object is destroyed. Movable, not copyable.
class MappedFile {
   public:
    // Maps `path`. Throws std::runtime_error if the file cannot be opened,
    // stat'ed or mapped, or is empty.
    explicit MappedFile(const std::string& path);
    ~MappedFile();

    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    const unsigned char* data() const { return data_; }
    std::size_t size() const { return size_; }

   private:
    void release();

    const unsigned char* data_ = nullptr;
    std::size_t size_ = 0;
};

// Llama hyperparameters. A llama2.c checkpoint header gives the integers;
// the rest keep llama2.c's fixed values. A GGUF file gives all of them.
struct ModelConfig {
    std::size_t dim = 0;         // transformer width
    std::size_t hidden_dim = 0;  // FFN width
    std::size_t n_layers = 0;
    std::size_t n_heads = 0;     // query heads
    std::size_t n_kv_heads = 0;  // key/value heads (< n_heads for grouped-query attention)
    std::size_t vocab_size = 0;
    std::size_t seq_len = 0;        // maximum sequence length
    bool shared_classifier = true;  // logits use the token embedding table
    float rope_theta = 10000.0f;    // RoPE base frequency
    float norm_eps = 1e-5f;         // RMSNorm epsilon

    std::size_t head_dim() const { return dim / n_heads; }
    std::size_t kv_dim() const { return n_kv_heads * head_dim(); }
};

// One layer's weights. Matrices are row-major [out, in], ready for ops::matvec.
struct LayerWeights {
    const float* rms_att;  // [dim]
    const float* wq;       // [dim, dim]
    const float* wk;       // [kv_dim, dim]
    const float* wv;       // [kv_dim, dim]
    const float* wo;       // [dim, dim]
    const float* rms_ffn;  // [dim]
    const float* w1;       // [hidden_dim, dim]  (gate)
    const float* w2;       // [dim, hidden_dim]  (down)
    const float* w3;       // [hidden_dim, dim]  (up)
};

// A llama2.c checkpoint (the format read by Karpathy's run.c), memory-mapped.
// All weight pointers point straight into the mapping; nothing is copied.
//
// File layout: a 7 x int32 header (dim, hidden_dim, n_layers, n_heads,
// n_kv_heads, vocab_size, seq_len; a negative vocab_size means the classifier
// has its own weights), then float32 arrays in this order: token embedding,
// rms_att, wq, wk, wv, wo, rms_ffn, w1, w2, w3 (each for all layers),
// rms_final, two legacy RoPE tables (skipped), and the classifier if not shared.
class Model {
   public:
    // Loads and validates `path`. Throws std::runtime_error on I/O errors, a
    // malformed header, or a file size that does not match the header.
    explicit Model(const std::string& path);

    const ModelConfig& config() const { return config_; }

    const float* token_embedding() const { return token_embedding_; }  // [vocab, dim]
    LayerWeights layer(std::size_t l) const;
    const float* rms_final() const { return rms_final_; }    // [dim]
    const float* classifier() const { return classifier_; }  // [vocab, dim]

    // All weights as format-independent views (all F32), for the Transformer.
    LlamaWeights weights() const;

   private:
    MappedFile file_;
    ModelConfig config_;
    const float* token_embedding_ = nullptr;
    const float* rms_att_ = nullptr;
    const float* wq_ = nullptr;
    const float* wk_ = nullptr;
    const float* wv_ = nullptr;
    const float* wo_ = nullptr;
    const float* rms_ffn_ = nullptr;
    const float* w1_ = nullptr;
    const float* w2_ = nullptr;
    const float* w3_ = nullptr;
    const float* rms_final_ = nullptr;
    const float* classifier_ = nullptr;
};

}  // namespace kestrel

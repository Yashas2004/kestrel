#pragma once

#include <cstddef>
#include <string>

#include "kestrel/gguf.hpp"
#include "kestrel/model.hpp"
#include "kestrel/weights.hpp"

namespace kestrel {

// A Llama-architecture model (general.architecture = "llama") in a GGUF
// file, memory-mapped. Weight matrices may be F32 or Q8_0; norms must be
// F32. Weight views point straight into the mapping.
//
// Hyperparameters come from metadata: llama.embedding_length, block_count,
// attention.head_count, attention.head_count_kv (default: head_count),
// feed_forward_length, rope.freq_base (default 10000),
// attention.layer_norm_rms_epsilon and context_length (as seq_len). The
// vocabulary size is token_embd.weight's row count. Without output.weight,
// the output layer shares token_embd.weight (shared_classifier).
class GgufModel {
   public:
    // Throws std::runtime_error for a missing key or tensor, a tensor whose
    // shape does not match the hyperparameters, an unsupported tensor type,
    // or features kestrel does not implement (partial RoPE, RoPE scaling).
    explicit GgufModel(const std::string& path);

    GgufModel(const GgufModel&) = delete;
    GgufModel& operator=(const GgufModel&) = delete;

    const GgufFile& file() const { return file_; }
    const ModelConfig& config() const { return config_; }
    const LlamaWeights& weights() const { return weights_; }

   private:
    GgufFile file_;
    ModelConfig config_;
    LlamaWeights weights_;
};

}  // namespace kestrel

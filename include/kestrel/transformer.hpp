#pragma once

#include <cstddef>
#include <functional>
#include <initializer_list>
#include <vector>

#include "kestrel/llama_ops.hpp"
#include "kestrel/model.hpp"
#include "kestrel/quant.hpp"
#include "kestrel/sampler.hpp"  // argmax
#include "kestrel/tensor.hpp"
#include "kestrel/tokenizer.hpp"
#include "kestrel/weights.hpp"

namespace kestrel {

// Runs a Llama model one token at a time (run.c's forward(), which is also
// what llama.cpp computes for the "llama" architecture). Weight matrices may
// be F32, Q8_0, Q4_0 or Q6_K, each independently. As in ggml, a Q8_0 or Q4_0
// matrix multiplies the Q8_0 quantization of its input, a Q6_K matrix the
// Q8_K quantization. All activation buffers and the KV cache are allocated
// once, in the constructor; forward() does not allocate.
//
// The weights' memory (the Model or GgufModel) must outlive the Transformer.
class Transformer {
   public:
    // `max_positions` sizes the KV cache: forward() accepts positions below
    // it. 0 means config.seq_len. `kv_type` is the cache's element type (F16
    // halves its memory, as llama.cpp's default cache does). Throws
    // std::invalid_argument if a weight's shape does not match the config.
    Transformer(const ModelConfig& config, LlamaWeights weights, std::size_t max_positions = 0,
                ops::KVType kv_type = ops::KVType::F32);

    // A llama2.c checkpoint, with a KV cache of its full seq_len.
    explicit Transformer(const Model& model);

    // The model's config, except that seq_len is the KV cache size.
    const ModelConfig& config() const { return config_; }

    // Feeds `token` at position `pos` (0-based) and returns the logits for
    // the next token: vocab_size floats, valid until the next forward() call.
    // Positions must be fed in order 0, 1, 2, ... (each step reads the KV
    // cache entries of every earlier position). Throws std::out_of_range for
    // a token outside the vocabulary or pos >= config().seq_len.
    const float* forward(int token, std::size_t pos);

    // The KV cache's element type and size in bytes.
    ops::KVType kv_type() const { return cache_.type(); }
    std::size_t kv_cache_bytes() const { return cache_.bytes(); }

    // The logits from the last forward() call.
    const float* logits() const { return logits_.data(); }

   private:
    // A matvec input: the floats, and their Q8_0 / Q8_K blocks when one of
    // the matrices it feeds needs them.
    struct Activation {
        const float* values = nullptr;
        const BlockQ8_0* q8_0 = nullptr;
        const BlockQ8_K* q8_K = nullptr;
    };

    // Quantizes x (n floats) into the shared block buffers, to whichever
    // formats the `consumers` (the matrices x is about to multiply) need.
    // The returned Activation is valid until the next prepare() call.
    Activation prepare(const float* x, std::size_t n,
                       std::initializer_list<const Matrix*> consumers);
    static void matvec(const Matrix& w, const Activation& x, float* y);

    ModelConfig config_;
    LlamaWeights weights_;
    ops::KVCache cache_;
    Tensor x_;                       // [dim] residual stream
    Tensor xb_;                      // [dim] normalized input / branch output
    Tensor xb2_;                     // [dim] attention output projection
    Tensor q_;                       // [n_heads, head_dim]
    Tensor k_;                       // [n_kv_heads, head_dim]
    Tensor v_;                       // [n_kv_heads, head_dim]
    Tensor attn_out_;                // [n_heads, head_dim]
    Tensor hb_;                      // [hidden_dim] FFN gate, then silu(gate) * up
    Tensor hb2_;                     // [hidden_dim] FFN up
    Tensor logits_;                  // [vocab_size]
    std::vector<BlockQ8_0> x_q8_0_;  // quantized matvec input, max(dim, hidden_dim) / 32
    std::vector<BlockQ8_K> x_q8_K_;  // the same for Q6_K weights, max(dim, hidden_dim) / 256
};

// The two largest logits (first index wins ties), for checking how close a
// greedy choice was.
struct TopTwo {
    int first = 0;
    float first_logit = 0.0f;
    int second = 0;
    float second_logit = 0.0f;
};
TopTwo top_two(const float* logits, std::size_t n);

// run.c's generate() loop. Starting from prompt_tokens[0] at position 0, it
// forwards one token per step; while the prompt lasts the next token is the
// next prompt token, after that sampler.sample(logits) chooses it. It stops
// after `steps` steps (0 or more than config().seq_len means
// config().seq_len, as in run.c) or when a generated (not prompt) token is
// in `stop_tokens` (by default BOS, where run.c stops, and EOS;
// Tokenizer::stop_ids() gives a model's own).
//
// on_token(prev, next) is called for every next token that does not stop
// generation, right after it is chosen (transformer.logits() still holds
// the logits it came from), so callers can stream text.
//
// Returns the token at every position: prompt_tokens[0] followed by each
// next token, including a final stop token if that is what ended
// generation. The number of forward() calls is the returned size minus one.
std::vector<int> generate(Transformer& transformer, const std::vector<int>& prompt_tokens,
                          std::size_t steps, Sampler& sampler,
                          const std::function<void(int prev, int next)>& on_token = {},
                          const std::vector<int>& stop_tokens = {Tokenizer::kBos, Tokenizer::kEos});

// generate() with greedy sampling (argmax).
std::vector<int> generate_greedy(Transformer& transformer, const std::vector<int>& prompt_tokens,
                                 std::size_t steps,
                                 const std::function<void(int prev, int next)>& on_token = {},
                                 const std::vector<int>& stop_tokens = {Tokenizer::kBos,
                                                                        Tokenizer::kEos});

}  // namespace kestrel

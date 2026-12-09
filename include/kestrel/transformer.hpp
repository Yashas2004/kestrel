#pragma once

#include <cstddef>
#include <functional>
#include <vector>

#include "kestrel/llama_ops.hpp"
#include "kestrel/model.hpp"
#include "kestrel/tensor.hpp"

namespace kestrel {

// Runs a Model one token at a time, following llama2.c's run.c forward().
// All activation buffers and the KV cache are allocated once, in the
// constructor; forward() itself does not allocate.
//
// The Model must outlive the Transformer.
class Transformer {
   public:
    explicit Transformer(const Model& model);

    const ModelConfig& config() const { return model_.config(); }

    // Feeds `token` at position `pos` (0-based) and returns the logits for
    // the next token: vocab_size floats, valid until the next forward() call.
    // Positions must be fed in order 0, 1, 2, ... (each step reads the KV
    // cache entries of every earlier position). Throws std::out_of_range for
    // a token outside the vocabulary or pos >= seq_len.
    const float* forward(int token, std::size_t pos);

   private:
    const Model& model_;
    ops::KVCache cache_;
    Tensor x_;         // [dim] residual stream
    Tensor xb_;        // [dim] normalized input / branch output
    Tensor xb2_;       // [dim] attention output projection
    Tensor q_;         // [n_heads, head_dim]
    Tensor k_;         // [n_kv_heads, head_dim]
    Tensor v_;         // [n_kv_heads, head_dim]
    Tensor attn_out_;  // [n_heads, head_dim]
    Tensor hb_;        // [hidden_dim] FFN gate, then silu(gate) * up
    Tensor hb2_;       // [hidden_dim] FFN up
    Tensor logits_;    // [vocab_size]
};

// Index of the largest of n logits; the first one on ties (like run.c).
int argmax(const float* logits, std::size_t n);

// run.c's generate() loop with greedy sampling. Starting from
// prompt_tokens[0] at position 0, it forwards one token per step; while the
// prompt lasts the next token is the next prompt token, after that it is the
// argmax of the logits. It stops after `steps` steps (0 or more than seq_len
// means seq_len, as in run.c) or when the next token is BOS.
//
// on_token(prev, next) is called for every next token that is not BOS,
// right after it is chosen, so callers can stream text.
//
// Returns the token at every position: prompt_tokens[0] followed by each
// next token, including a final BOS if that is what stopped generation.
// The number of forward() calls is the returned size minus one.
std::vector<int> generate_greedy(Transformer& transformer, const std::vector<int>& prompt_tokens,
                                 std::size_t steps,
                                 const std::function<void(int prev, int next)>& on_token = {});

}  // namespace kestrel

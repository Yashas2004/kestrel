#include "kestrel/transformer.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

#include "kestrel/ops.hpp"
#include "kestrel/tokenizer.hpp"

namespace kestrel {

Transformer::Transformer(const Model& model)
    : model_(model),
      cache_(model.config().n_layers, model.config().seq_len, model.config().n_kv_heads,
             model.config().head_dim()),
      x_(Tensor::Shape{model.config().dim}),
      xb_(Tensor::Shape{model.config().dim}),
      xb2_(Tensor::Shape{model.config().dim}),
      q_(Tensor::Shape{model.config().n_heads, model.config().head_dim()}),
      k_(Tensor::Shape{model.config().n_kv_heads, model.config().head_dim()}),
      v_(Tensor::Shape{model.config().n_kv_heads, model.config().head_dim()}),
      attn_out_(Tensor::Shape{model.config().n_heads, model.config().head_dim()}),
      hb_(Tensor::Shape{model.config().hidden_dim}),
      hb2_(Tensor::Shape{model.config().hidden_dim}),
      logits_(Tensor::Shape{model.config().vocab_size}) {}

const float* Transformer::forward(int token, std::size_t pos) {
    const ModelConfig& c = model_.config();
    if (token < 0 || static_cast<std::size_t>(token) >= c.vocab_size) {
        throw std::out_of_range("Transformer::forward: token " + std::to_string(token) +
                                " outside vocabulary of " + std::to_string(c.vocab_size));
    }
    if (pos >= c.seq_len) {
        throw std::out_of_range("Transformer::forward: position " + std::to_string(pos) +
                                " past seq_len " + std::to_string(c.seq_len));
    }

    const std::size_t dim = c.dim;
    const std::size_t kv_dim = c.kv_dim();
    const std::size_t hidden = c.hidden_dim;
    float* x = x_.data();

    // The residual stream starts as the token's embedding row.
    std::memcpy(x, model_.token_embedding() + static_cast<std::size_t>(token) * dim,
                dim * sizeof(float));

    for (std::size_t l = 0; l < c.n_layers; ++l) {
        const LayerWeights w = model_.layer(l);

        // Attention block: x += wo * attention(rope(wq * norm(x)), rope(wk * norm(x)), ...)
        ops::rmsnorm(x, w.rms_att, xb_.data(), dim);
        ops::matvec(w.wq, xb_.data(), q_.data(), dim, dim);
        ops::matvec(w.wk, xb_.data(), k_.data(), kv_dim, dim);
        ops::matvec(w.wv, xb_.data(), v_.data(), kv_dim, dim);
        ops::rope(q_, pos, c.head_dim());
        ops::rope(k_, pos, c.head_dim());
        cache_.write(l, pos, k_, v_);
        ops::attention(q_, cache_, l, pos, c.n_kv_heads, attn_out_);
        ops::matvec(w.wo, attn_out_.data(), xb2_.data(), dim, dim);
        ops::add(x, xb2_.data(), x, dim);

        // Feed-forward block: x += w2 * (silu(w1 * norm(x)) * (w3 * norm(x)))
        ops::rmsnorm(x, w.rms_ffn, xb_.data(), dim);
        ops::matvec(w.w1, xb_.data(), hb_.data(), hidden, dim);
        ops::matvec(w.w3, xb_.data(), hb2_.data(), hidden, dim);
        ops::swiglu(hb_.data(), hb2_.data(), hb_.data(), hidden);
        ops::matvec(w.w2, hb_.data(), xb_.data(), dim, hidden);
        ops::add(x, xb_.data(), x, dim);
    }

    ops::rmsnorm(x, model_.rms_final(), x, dim);
    ops::matvec(model_.classifier(), x, logits_.data(), c.vocab_size, dim);
    return logits_.data();
}

int argmax(const float* logits, std::size_t n) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < n; ++i) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return static_cast<int>(best);
}

std::vector<int> generate_greedy(Transformer& transformer, const std::vector<int>& prompt_tokens,
                                 std::size_t steps,
                                 const std::function<void(int prev, int next)>& on_token) {
    if (prompt_tokens.empty()) {
        throw std::invalid_argument("generate_greedy: need at least one prompt token");
    }
    const std::size_t seq_len = transformer.config().seq_len;
    if (steps == 0 || steps > seq_len) {
        steps = seq_len;
    }
    const std::size_t vocab = transformer.config().vocab_size;

    std::vector<int> tokens{prompt_tokens[0]};
    int token = prompt_tokens[0];
    for (std::size_t pos = 0; pos < steps; ++pos) {
        const float* logits = transformer.forward(token, pos);
        const int next =
            pos + 1 < prompt_tokens.size() ? prompt_tokens[pos + 1] : argmax(logits, vocab);
        tokens.push_back(next);
        if (next == Tokenizer::kBos) {
            break;  // BOS marks the start of a new sequence: stop, like run.c
        }
        if (on_token) {
            on_token(token, next);
        }
        token = next;
    }
    return tokens;
}

}  // namespace kestrel

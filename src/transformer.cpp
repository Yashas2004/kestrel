#include "kestrel/transformer.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "kestrel/ops.hpp"

namespace kestrel {

namespace {

void check_matrix(const Matrix& m, const char* name, std::size_t rows, std::size_t cols) {
    if (m.data == nullptr || m.rows != rows || m.cols != cols) {
        throw std::invalid_argument(std::string("Transformer: ") + name + " is [" +
                                    std::to_string(m.rows) + ", " + std::to_string(m.cols) +
                                    "], expected [" + std::to_string(rows) + ", " +
                                    std::to_string(cols) + "]");
    }
    if (m.type == WeightType::Q8_0 && cols % kQ8_0BlockValues != 0) {
        throw std::invalid_argument(std::string("Transformer: Q8_0 matrix ") + name +
                                    " needs a multiple of 32 columns");
    }
}

ModelConfig with_seq_len(ModelConfig config, std::size_t max_positions) {
    if (max_positions != 0) {
        config.seq_len = max_positions;
    }
    return config;
}

}  // namespace

Transformer::Transformer(const ModelConfig& config, LlamaWeights weights, std::size_t max_positions,
                         ops::KVType kv_type)
    : config_(with_seq_len(config, max_positions)),
      weights_(std::move(weights)),
      cache_(config_.n_layers, config_.seq_len, config_.n_kv_heads, config_.head_dim(), kv_type),
      x_(Tensor::Shape{config_.dim}),
      xb_(Tensor::Shape{config_.dim}),
      xb2_(Tensor::Shape{config_.dim}),
      q_(Tensor::Shape{config_.n_heads, config_.head_dim()}),
      k_(Tensor::Shape{config_.n_kv_heads, config_.head_dim()}),
      v_(Tensor::Shape{config_.n_kv_heads, config_.head_dim()}),
      attn_out_(Tensor::Shape{config_.n_heads, config_.head_dim()}),
      hb_(Tensor::Shape{config_.hidden_dim}),
      hb2_(Tensor::Shape{config_.hidden_dim}),
      logits_(Tensor::Shape{config_.vocab_size}) {
    const ModelConfig& c = config_;
    if (weights_.layers.size() != c.n_layers) {
        throw std::invalid_argument("Transformer: " + std::to_string(weights_.layers.size()) +
                                    " layers of weights for n_layers " +
                                    std::to_string(c.n_layers));
    }
    if (weights_.output_norm == nullptr) {
        throw std::invalid_argument("Transformer: missing output norm");
    }
    check_matrix(weights_.token_embedding, "token_embedding", c.vocab_size, c.dim);
    check_matrix(weights_.output, "output", c.vocab_size, c.dim);
    std::vector<const Matrix*> matrices = {&weights_.output};
    for (const LayerMatrices& l : weights_.layers) {
        if (l.attn_norm == nullptr || l.ffn_norm == nullptr) {
            throw std::invalid_argument("Transformer: missing layer norm");
        }
        check_matrix(l.wq, "wq", c.dim, c.dim);
        check_matrix(l.wk, "wk", c.kv_dim(), c.dim);
        check_matrix(l.wv, "wv", c.kv_dim(), c.dim);
        check_matrix(l.wo, "wo", c.dim, c.dim);
        check_matrix(l.w_gate, "w_gate", c.hidden_dim, c.dim);
        check_matrix(l.w_down, "w_down", c.dim, c.hidden_dim);
        check_matrix(l.w_up, "w_up", c.hidden_dim, c.dim);
        for (const Matrix* m : {&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_down, &l.w_up}) {
            matrices.push_back(m);
        }
    }
    for (const Matrix* m : matrices) {
        if (m->type == WeightType::Q8_0) {
            any_q8_0_ = true;
        }
    }
    if (any_q8_0_) {
        x_blocks_.resize(std::max(c.dim, c.hidden_dim) / kQ8_0BlockValues);
    }
}

Transformer::Transformer(const Model& model) : Transformer(model.config(), model.weights()) {}

Transformer::Activation Transformer::prepare(const float* x, std::size_t n) {
    Activation a;
    a.values = x;
    if (any_q8_0_) {
        ops::quantize_row_q8_0(x, x_blocks_.data(), n);
        a.blocks = x_blocks_.data();
    }
    return a;
}

void Transformer::matvec(const Matrix& w, const Activation& x, float* y) {
    if (w.type == WeightType::F32) {
        ops::matvec(w.f32(), x.values, y, w.rows, w.cols);
    } else {
        ops::matvec_q8_0(w.q8_0(), x.blocks, y, w.rows, w.cols);
    }
}

const float* Transformer::forward(int token, std::size_t pos) {
    const ModelConfig& c = config_;
    if (token < 0 || static_cast<std::size_t>(token) >= c.vocab_size) {
        throw std::out_of_range("Transformer::forward: token " + std::to_string(token) +
                                " outside vocabulary of " + std::to_string(c.vocab_size));
    }
    if (pos >= c.seq_len) {
        throw std::out_of_range("Transformer::forward: position " + std::to_string(pos) +
                                " past the KV cache size " + std::to_string(c.seq_len));
    }

    const std::size_t dim = c.dim;
    const std::size_t hidden = c.hidden_dim;
    float* x = x_.data();

    // The residual stream starts as the token's embedding row.
    weights_.token_embedding.row(static_cast<std::size_t>(token), x);

    for (std::size_t l = 0; l < c.n_layers; ++l) {
        const LayerMatrices& w = weights_.layers[l];

        // Attention block: x += wo * attention(rope(wq * norm(x)), rope(wk * norm(x)), ...)
        ops::rmsnorm(x, w.attn_norm, xb_.data(), dim, c.norm_eps);
        const Activation normed = prepare(xb_.data(), dim);
        matvec(w.wq, normed, q_.data());
        matvec(w.wk, normed, k_.data());
        matvec(w.wv, normed, v_.data());
        ops::rope(q_, pos, c.head_dim(), c.rope_theta);
        ops::rope(k_, pos, c.head_dim(), c.rope_theta);
        cache_.write(l, pos, k_, v_);
        ops::attention(q_, cache_, l, pos, c.n_kv_heads, attn_out_);
        matvec(w.wo, prepare(attn_out_.data(), dim), xb2_.data());
        ops::add(x, xb2_.data(), x, dim);

        // Feed-forward block: x += down * (silu(gate * norm(x)) * (up * norm(x)))
        ops::rmsnorm(x, w.ffn_norm, xb_.data(), dim, c.norm_eps);
        const Activation ffn_in = prepare(xb_.data(), dim);
        matvec(w.w_gate, ffn_in, hb_.data());
        matvec(w.w_up, ffn_in, hb2_.data());
        ops::swiglu(hb_.data(), hb2_.data(), hb_.data(), hidden);
        matvec(w.w_down, prepare(hb_.data(), hidden), xb_.data());
        ops::add(x, xb_.data(), x, dim);
    }

    ops::rmsnorm(x, weights_.output_norm, x, dim, c.norm_eps);
    matvec(weights_.output, prepare(x, dim), logits_.data());
    return logits_.data();
}

TopTwo top_two(const float* logits, std::size_t n) {
    TopTwo top;
    top.first = argmax(logits, n);
    top.first_logit = logits[top.first];
    bool have_second = false;
    for (std::size_t i = 0; i < n; ++i) {
        if (static_cast<int>(i) == top.first) {
            continue;
        }
        if (!have_second || logits[i] > top.second_logit) {
            top.second = static_cast<int>(i);
            top.second_logit = logits[i];
            have_second = true;
        }
    }
    return top;
}

std::vector<int> generate(Transformer& transformer, const std::vector<int>& prompt_tokens,
                          std::size_t steps, Sampler& sampler,
                          const std::function<void(int prev, int next)>& on_token,
                          const std::vector<int>& stop_tokens) {
    if (prompt_tokens.empty()) {
        throw std::invalid_argument("generate: need at least one prompt token");
    }
    if (sampler.vocab_size() != transformer.config().vocab_size) {
        throw std::invalid_argument("generate: sampler and model vocab sizes differ");
    }
    const std::size_t seq_len = transformer.config().seq_len;
    if (steps == 0 || steps > seq_len) {
        steps = seq_len;
    }

    std::vector<int> tokens{prompt_tokens[0]};
    int token = prompt_tokens[0];
    for (std::size_t pos = 0; pos < steps; ++pos) {
        const float* logits = transformer.forward(token, pos);
        const bool in_prompt = pos + 1 < prompt_tokens.size();
        const int next = in_prompt ? prompt_tokens[pos + 1] : sampler.sample(logits);
        tokens.push_back(next);
        // Only a generated token stops: a prompt may contain stop tokens
        // (a chat prompt has an EOS after every message).
        if (!in_prompt &&
            std::find(stop_tokens.begin(), stop_tokens.end(), next) != stop_tokens.end()) {
            break;
        }
        if (on_token) {
            on_token(token, next);
        }
        token = next;
    }
    return tokens;
}

std::vector<int> generate_greedy(Transformer& transformer, const std::vector<int>& prompt_tokens,
                                 std::size_t steps,
                                 const std::function<void(int prev, int next)>& on_token,
                                 const std::vector<int>& stop_tokens) {
    Sampler greedy(transformer.config().vocab_size);
    return generate(transformer, prompt_tokens, steps, greedy, on_token, stop_tokens);
}

}  // namespace kestrel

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
    if (cols % m.block_values() != 0) {
        throw std::invalid_argument(std::string("Transformer: quantized matrix ") + name +
                                    " needs a multiple of " + std::to_string(m.block_values()) +
                                    " columns");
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
    }
    // Sized for any input; a format's buffer is only written when some
    // matrix needs it, and check_matrix made those inputs whole blocks.
    const std::size_t widest = std::max(c.dim, c.hidden_dim);
    x_q8_0_.resize(widest / kQ8_0BlockValues);
    x_q8_K_.resize(widest / kQK_K);
}

Transformer::Transformer(const Model& model) : Transformer(model.config(), model.weights()) {}

Transformer::Activation Transformer::prepare(const float* x, std::size_t n,
                                             std::initializer_list<const Matrix*> consumers) {
    bool need_q8_0 = false;
    bool need_q8_K = false;
    for (const Matrix* m : consumers) {
        need_q8_0 = need_q8_0 || m->type == WeightType::Q8_0 || m->type == WeightType::Q4_0;
        need_q8_K = need_q8_K || m->type == WeightType::Q6_K;
    }
    Activation a;
    a.values = x;
    if (need_q8_0) {
        ops::quantize_row_q8_0(x, x_q8_0_.data(), n);
        a.q8_0 = x_q8_0_.data();
    }
    if (need_q8_K) {
        ops::quantize_row_q8_K(x, x_q8_K_.data(), n);
        a.q8_K = x_q8_K_.data();
    }
    return a;
}

void Transformer::matvec(const Matrix& w, const Activation& x, float* y) {
    switch (w.type) {
        case WeightType::F32:
            ops::matvec(w.f32(), x.values, y, w.rows, w.cols);
            break;
        case WeightType::Q8_0:
            ops::matvec_q8_0(w.q8_0(), x.q8_0, y, w.rows, w.cols);
            break;
        case WeightType::Q4_0:
            ops::matvec_q4_0(w.q4_0(), x.q8_0, y, w.rows, w.cols);
            break;
        case WeightType::Q6_K:
            ops::matvec_q6_K(w.q6_K(), x.q8_K, y, w.rows, w.cols);
            break;
    }
}

Transformer::Activation Transformer::prepare_batch(const float* x, std::size_t cols,
                                                   std::size_t n_tokens,
                                                   std::initializer_list<const Matrix*> consumers) {
    bool need_q8_0 = false;
    bool need_q8_K = false;
    for (const Matrix* m : consumers) {
        need_q8_0 = need_q8_0 || m->type == WeightType::Q8_0 || m->type == WeightType::Q4_0;
        need_q8_K = need_q8_K || m->type == WeightType::Q6_K;
    }
    Activation a;
    a.values = x;
    // Row by row, exactly as prepare() quantizes a single token.
    if (need_q8_0) {
        const std::size_t blocks = cols / kQ8_0BlockValues;
        for (std::size_t t = 0; t < n_tokens; ++t) {
            ops::quantize_row_q8_0(x + t * cols, batch_q8_0_.data() + t * blocks, cols);
        }
        a.q8_0 = batch_q8_0_.data();
    }
    if (need_q8_K) {
        const std::size_t blocks = cols / kQK_K;
        for (std::size_t t = 0; t < n_tokens; ++t) {
            ops::quantize_row_q8_K(x + t * cols, batch_q8_K_.data() + t * blocks, cols);
        }
        a.q8_K = batch_q8_K_.data();
    }
    return a;
}

void Transformer::matmul(const Matrix& w, const Activation& x, std::size_t n_tokens, float* y) {
    switch (w.type) {
        case WeightType::Q8_0:
            ops::matmul_q8_0(w.q8_0(), x.q8_0, y, w.rows, w.cols, n_tokens);
            return;
        case WeightType::Q4_0:
            ops::matmul_q4_0(w.q4_0(), x.q8_0, y, w.rows, w.cols, n_tokens);
            return;
        case WeightType::F32:
            // One matvec per token (no batched f32 kernel with the matvec's
            // summation order; f32 models here are tiny).
            for (std::size_t t = 0; t < n_tokens; ++t) {
                ops::matvec(w.f32(), x.values + t * w.cols, y + t * w.rows, w.rows, w.cols);
            }
            return;
        case WeightType::Q6_K:
            // Likewise: Q6_K only appears as TinyLlama Q4_0's output matrix,
            // which prefill multiplies for the last token only.
            for (std::size_t t = 0; t < n_tokens; ++t) {
                ops::matvec_q6_K(w.q6_K(), x.q8_K + t * (w.cols / kQK_K), y + t * w.rows, w.rows,
                                 w.cols);
            }
            return;
    }
}

void Transformer::reserve_batch(std::size_t n) {
    if (n <= batch_capacity_) {
        return;
    }
    const ModelConfig& c = config_;
    batch_x_.resize(n * c.dim);
    batch_xb_.resize(n * c.dim);
    batch_q_.resize(n * c.dim);
    batch_k_.resize(n * c.kv_dim());
    batch_v_.resize(n * c.kv_dim());
    batch_att_.resize(n * c.dim);
    batch_hb_.resize(n * c.hidden_dim);
    batch_hb2_.resize(n * c.hidden_dim);
    const std::size_t widest = std::max(c.dim, c.hidden_dim);
    batch_q8_0_.resize(n * (widest / kQ8_0BlockValues));
    batch_q8_K_.resize(n * (widest / kQK_K));
    batch_capacity_ = n;
}

const float* Transformer::prefill(const int* tokens, std::size_t n, std::size_t pos) {
    const ModelConfig& c = config_;
    if (n == 0) {
        throw std::invalid_argument("Transformer::prefill: no tokens");
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (tokens[i] < 0 || static_cast<std::size_t>(tokens[i]) >= c.vocab_size) {
            throw std::out_of_range("Transformer::prefill: token " + std::to_string(tokens[i]) +
                                    " outside vocabulary of " + std::to_string(c.vocab_size));
        }
    }
    if (pos + n > c.seq_len) {
        throw std::out_of_range("Transformer::prefill: positions " + std::to_string(pos) + ".." +
                                std::to_string(pos + n - 1) + " past the KV cache size " +
                                std::to_string(c.seq_len));
    }
    for (std::size_t start = 0; start < n; start += max_batch_) {
        const std::size_t count = std::min(max_batch_, n - start);
        const bool last = start + count == n;
        if (count == 1) {
            forward(tokens[start], pos + start);
        } else {
            prefill_batch(tokens + start, count, pos + start, last);
        }
    }
    return logits_.data();
}

void Transformer::prefill_batch(const int* tokens, std::size_t n, std::size_t pos, bool logits) {
    const ModelConfig& c = config_;
    const std::size_t dim = c.dim;
    const std::size_t kv_dim = c.kv_dim();
    const std::size_t hidden = c.hidden_dim;
    reserve_batch(n);
    float* x = batch_x_.data();
    float* xb = batch_xb_.data();

    // Every step below is forward()'s, applied to each token's row; only the
    // weight matrices see all rows at once (matmul).
    for (std::size_t t = 0; t < n; ++t) {
        weights_.token_embedding.row(static_cast<std::size_t>(tokens[t]), x + t * dim);
    }

    for (std::size_t l = 0; l < c.n_layers; ++l) {
        const LayerMatrices& w = weights_.layers[l];

        // Attention block.
        for (std::size_t t = 0; t < n; ++t) {
            ops::rmsnorm(x + t * dim, w.attn_norm, xb + t * dim, dim, c.norm_eps);
        }
        const Activation normed = prepare_batch(xb, dim, n, {&w.wq, &w.wk, &w.wv});
        matmul(w.wq, normed, n, batch_q_.data());
        matmul(w.wk, normed, n, batch_k_.data());
        matmul(w.wv, normed, n, batch_v_.data());
        // RoPE and the cache writes for every token first, so that the
        // whole batch's keys and values are in place...
        for (std::size_t t = 0; t < n; ++t) {
            std::copy_n(batch_q_.data() + t * dim, dim, q_.data());
            std::copy_n(batch_k_.data() + t * kv_dim, kv_dim, k_.data());
            std::copy_n(batch_v_.data() + t * kv_dim, kv_dim, v_.data());
            ops::rope(q_, pos + t, c.head_dim(), c.rope_theta);
            ops::rope(k_, pos + t, c.head_dim(), c.rope_theta);
            cache_.write(l, pos + t, k_, v_);
            std::copy_n(q_.data(), dim, batch_q_.data() + t * dim);
        }
        // ...then each query attends to the positions up to its own.
        for (std::size_t t = 0; t < n; ++t) {
            std::copy_n(batch_q_.data() + t * dim, dim, q_.data());
            ops::attention(q_, cache_, l, pos + t, c.n_kv_heads, attn_out_);
            std::copy_n(attn_out_.data(), dim, batch_att_.data() + t * dim);
        }
        matmul(w.wo, prepare_batch(batch_att_.data(), dim, n, {&w.wo}), n, xb);
        for (std::size_t t = 0; t < n; ++t) {
            ops::add(x + t * dim, xb + t * dim, x + t * dim, dim);
        }

        // Feed-forward block.
        for (std::size_t t = 0; t < n; ++t) {
            ops::rmsnorm(x + t * dim, w.ffn_norm, xb + t * dim, dim, c.norm_eps);
        }
        const Activation ffn_in = prepare_batch(xb, dim, n, {&w.w_gate, &w.w_up});
        matmul(w.w_gate, ffn_in, n, batch_hb_.data());
        matmul(w.w_up, ffn_in, n, batch_hb2_.data());
        for (std::size_t t = 0; t < n; ++t) {
            ops::swiglu(batch_hb_.data() + t * hidden, batch_hb2_.data() + t * hidden,
                        batch_hb_.data() + t * hidden, hidden);
        }
        matmul(w.w_down, prepare_batch(batch_hb_.data(), hidden, n, {&w.w_down}), n, xb);
        for (std::size_t t = 0; t < n; ++t) {
            ops::add(x + t * dim, xb + t * dim, x + t * dim, dim);
        }
    }

    if (logits) {
        // Only the last token's logits are needed, as forward() makes them.
        float* last = x_.data();
        std::copy_n(x + (n - 1) * dim, dim, last);
        ops::rmsnorm(last, weights_.output_norm, last, dim, c.norm_eps);
        matvec(weights_.output, prepare(last, dim, {&weights_.output}), logits_.data());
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
        const Activation normed = prepare(xb_.data(), dim, {&w.wq, &w.wk, &w.wv});
        matvec(w.wq, normed, q_.data());
        matvec(w.wk, normed, k_.data());
        matvec(w.wv, normed, v_.data());
        ops::rope(q_, pos, c.head_dim(), c.rope_theta);
        ops::rope(k_, pos, c.head_dim(), c.rope_theta);
        cache_.write(l, pos, k_, v_);
        ops::attention(q_, cache_, l, pos, c.n_kv_heads, attn_out_);
        matvec(w.wo, prepare(attn_out_.data(), dim, {&w.wo}), xb2_.data());
        ops::add(x, xb2_.data(), x, dim);

        // Feed-forward block: x += down * (silu(gate * norm(x)) * (up * norm(x)))
        ops::rmsnorm(x, w.ffn_norm, xb_.data(), dim, c.norm_eps);
        const Activation ffn_in = prepare(xb_.data(), dim, {&w.w_gate, &w.w_up});
        matvec(w.w_gate, ffn_in, hb_.data());
        matvec(w.w_up, ffn_in, hb2_.data());
        ops::swiglu(hb_.data(), hb2_.data(), hb_.data(), hidden);
        matvec(w.w_down, prepare(hb_.data(), hidden, {&w.w_down}), xb_.data());
        ops::add(x, xb_.data(), x, dim);
    }

    ops::rmsnorm(x, weights_.output_norm, x, dim, c.norm_eps);
    matvec(weights_.output, prepare(x, dim, {&weights_.output}), logits_.data());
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

    // The prompt positions (as many as `steps` allows) in one prefill(); its
    // logits are those of the last prompt token, the only prompt position
    // whose logits are sampled from.
    const std::size_t prefilled = std::min(prompt_tokens.size(), steps);
    const float* logits = transformer.prefill(prompt_tokens.data(), prefilled, 0);

    std::vector<int> tokens{prompt_tokens[0]};
    int token = prompt_tokens[0];
    for (std::size_t pos = 0; pos < steps; ++pos) {
        if (pos >= prefilled) {
            logits = transformer.forward(token, pos);
        }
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

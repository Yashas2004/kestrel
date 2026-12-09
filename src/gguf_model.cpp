#include "kestrel/gguf_model.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace kestrel {

namespace {

std::runtime_error model_error(const std::string& message) {
    return std::runtime_error("GGUF model: " + message);
}

std::string dims_text(const std::vector<std::uint64_t>& dims) {
    std::string text = "[";
    for (std::size_t i = 0; i < dims.size(); ++i) {
        if (i > 0) {
            text += ", ";
        }
        text += std::to_string(dims[i]);
    }
    return text + "]";
}

std::size_t positive(const GgufFile& file, const std::string& key) {
    const std::uint64_t value = file.get(key).as_uint();
    if (value == 0) {
        throw model_error(key + " must be positive");
    }
    return static_cast<std::size_t>(value);
}

// A weight matrix with `rows` rows of `cols` values: ggml dims {cols, rows}.
Matrix load_matrix(const GgufFile& file, const std::string& name, std::size_t rows,
                   std::size_t cols) {
    const GgufTensor& t = file.tensor(name);
    if (t.dims.size() != 2 || t.dims[0] != cols || t.dims[1] != rows) {
        throw model_error("tensor " + name + " has dims " + dims_text(t.dims) + ", expected [" +
                          std::to_string(cols) + ", " + std::to_string(rows) + "]");
    }
    Matrix m;
    if (t.type == GgmlType::F32) {
        m.type = WeightType::F32;
    } else if (t.type == GgmlType::Q8_0) {
        m.type = WeightType::Q8_0;
    } else if (t.type == GgmlType::Q4_0) {
        m.type = WeightType::Q4_0;
    } else if (t.type == GgmlType::Q6_K) {
        m.type = WeightType::Q6_K;
    } else {
        throw model_error("tensor " + name + " is " + ggml_type_name(t.type) +
                          "; weight matrices must be F32, Q8_0, Q4_0 or Q6_K");
    }
    m.data = t.data;
    m.rows = rows;
    m.cols = cols;
    return m;
}

const float* load_vector(const GgufFile& file, const std::string& name, std::size_t n) {
    const GgufTensor& t = file.tensor(name);
    if (t.dims.size() != 1 || t.dims[0] != n) {
        throw model_error("tensor " + name + " has dims " + dims_text(t.dims) + ", expected [" +
                          std::to_string(n) + "]");
    }
    if (t.type != GgmlType::F32) {
        throw model_error("tensor " + name + " is " + ggml_type_name(t.type) +
                          "; norm weights must be F32");
    }
    return static_cast<const float*>(t.data);
}

ModelConfig read_config(const GgufFile& file) {
    const std::string arch = file.get("general.architecture").as_string();
    if (arch != "llama") {
        throw model_error("architecture is '" + arch + "', only 'llama' is supported");
    }

    ModelConfig c;
    c.dim = positive(file, "llama.embedding_length");
    c.n_layers = positive(file, "llama.block_count");
    c.n_heads = positive(file, "llama.attention.head_count");
    c.n_kv_heads = file.has("llama.attention.head_count_kv")
                       ? positive(file, "llama.attention.head_count_kv")
                       : c.n_heads;
    c.hidden_dim = positive(file, "llama.feed_forward_length");
    c.seq_len = positive(file, "llama.context_length");
    c.rope_theta = file.has("llama.rope.freq_base")
                       ? static_cast<float>(file.get("llama.rope.freq_base").as_float())
                       : 10000.0f;
    c.norm_eps = static_cast<float>(file.get("llama.attention.layer_norm_rms_epsilon").as_float());

    if (c.dim % c.n_heads != 0) {
        throw model_error("embedding_length " + std::to_string(c.dim) +
                          " is not a multiple of head_count " + std::to_string(c.n_heads));
    }
    if (c.n_heads % c.n_kv_heads != 0) {
        throw model_error("head_count " + std::to_string(c.n_heads) +
                          " is not a multiple of head_count_kv " + std::to_string(c.n_kv_heads));
    }
    if (c.head_dim() % 2 != 0) {
        throw model_error("head size " + std::to_string(c.head_dim()) + " is odd");
    }
    // kestrel rotates every dimension of each head with unscaled positions.
    if (file.has("llama.rope.dimension_count") &&
        file.get("llama.rope.dimension_count").as_uint() != c.head_dim()) {
        throw model_error(
            "rope.dimension_count differs from the head size: partial RoPE "
            "is not supported");
    }
    if (file.has("llama.rope.scaling.type") &&
        file.get("llama.rope.scaling.type").as_string() != "none") {
        throw model_error("RoPE scaling is not supported");
    }
    for (const char* key : {"llama.attention.key_length", "llama.attention.value_length"}) {
        if (file.has(key) && file.get(key).as_uint() != c.head_dim()) {
            throw model_error(std::string(key) + " differs from embedding_length / head_count");
        }
    }
    return c;
}

}  // namespace

GgufModel::GgufModel(const std::string& path) : file_(path), config_(read_config(file_)) {
    ModelConfig& c = config_;
    const GgufTensor& embedding = file_.tensor("token_embd.weight");
    if (embedding.dims.size() != 2 || embedding.dims[1] == 0) {
        throw model_error("tensor token_embd.weight has dims " + dims_text(embedding.dims) +
                          ", expected [embedding_length, vocab]");
    }
    c.vocab_size = static_cast<std::size_t>(embedding.dims[1]);
    c.shared_classifier = !file_.has_tensor("output.weight");

    LlamaWeights& w = weights_;
    w.token_embedding = load_matrix(file_, "token_embd.weight", c.vocab_size, c.dim);
    for (std::size_t l = 0; l < c.n_layers; ++l) {
        const std::string prefix = "blk." + std::to_string(l) + ".";
        LayerMatrices m;
        m.attn_norm = load_vector(file_, prefix + "attn_norm.weight", c.dim);
        m.wq = load_matrix(file_, prefix + "attn_q.weight", c.dim, c.dim);
        m.wk = load_matrix(file_, prefix + "attn_k.weight", c.kv_dim(), c.dim);
        m.wv = load_matrix(file_, prefix + "attn_v.weight", c.kv_dim(), c.dim);
        m.wo = load_matrix(file_, prefix + "attn_output.weight", c.dim, c.dim);
        m.ffn_norm = load_vector(file_, prefix + "ffn_norm.weight", c.dim);
        m.w_gate = load_matrix(file_, prefix + "ffn_gate.weight", c.hidden_dim, c.dim);
        m.w_down = load_matrix(file_, prefix + "ffn_down.weight", c.dim, c.hidden_dim);
        m.w_up = load_matrix(file_, prefix + "ffn_up.weight", c.hidden_dim, c.dim);
        w.layers.push_back(m);
    }
    w.output_norm = load_vector(file_, "output_norm.weight", c.dim);
    w.output = c.shared_classifier ? w.token_embedding
                                   : load_matrix(file_, "output.weight", c.vocab_size, c.dim);
}

}  // namespace kestrel

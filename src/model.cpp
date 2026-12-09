#include "kestrel/model.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace kestrel {

// --- MappedFile ------------------------------------------------------------------

namespace {

std::runtime_error io_error(const std::string& what, const std::string& path) {
    return std::runtime_error(what + " '" + path + "': " + std::strerror(errno));
}

}  // namespace

MappedFile::MappedFile(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd == -1) {
        throw io_error("cannot open", path);
    }
    struct stat info {};
    if (::fstat(fd, &info) != 0) {
        const std::runtime_error error = io_error("cannot stat", path);
        ::close(fd);
        throw error;
    }
    if (info.st_size <= 0) {
        ::close(fd);
        throw std::runtime_error("file is empty: '" + path + "'");
    }
    const auto size = static_cast<std::size_t>(info.st_size);
    void* mapping = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    // The mapping stays valid after the descriptor is closed.
    ::close(fd);
    if (mapping == MAP_FAILED) {
        throw io_error("cannot mmap", path);
    }
    data_ = static_cast<const unsigned char*>(mapping);
    size_ = size;
}

MappedFile::~MappedFile() { release(); }

MappedFile::MappedFile(MappedFile&& other) noexcept : data_(other.data_), size_(other.size_) {
    other.data_ = nullptr;
    other.size_ = 0;
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        release();
        data_ = other.data_;
        size_ = other.size_;
        other.data_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

void MappedFile::release() {
    if (data_ != nullptr) {
        ::munmap(const_cast<unsigned char*>(data_), size_);
        data_ = nullptr;
        size_ = 0;
    }
}

// --- Model -----------------------------------------------------------------------

namespace {

constexpr std::size_t kHeaderInts = 7;
constexpr std::size_t kHeaderBytes = kHeaderInts * sizeof(std::int32_t);

// a * b, throwing instead of silently wrapping around. A corrupt header can
// hold values whose products do not fit in 64 bits.
std::size_t checked_mul(std::size_t a, std::size_t b) {
    std::size_t result = 0;
    if (__builtin_mul_overflow(a, b, &result)) {
        throw std::runtime_error("checkpoint header: sizes overflow");
    }
    return result;
}

std::size_t checked_add(std::size_t a, std::size_t b) {
    std::size_t result = 0;
    if (__builtin_add_overflow(a, b, &result)) {
        throw std::runtime_error("checkpoint header: sizes overflow");
    }
    return result;
}

std::size_t positive(std::int32_t value, const char* name) {
    if (value <= 0) {
        throw std::runtime_error(std::string("checkpoint header: ") + name +
                                 " must be positive, got " + std::to_string(value));
    }
    return static_cast<std::size_t>(value);
}

ModelConfig parse_header(const MappedFile& file, const std::string& path) {
    if (file.size() < kHeaderBytes) {
        throw std::runtime_error("checkpoint '" + path + "' is too small for its header (" +
                                 std::to_string(file.size()) + " bytes)");
    }
    std::int32_t header[kHeaderInts];
    std::memcpy(header, file.data(), kHeaderBytes);

    ModelConfig config;
    config.dim = positive(header[0], "dim");
    config.hidden_dim = positive(header[1], "hidden_dim");
    config.n_layers = positive(header[2], "n_layers");
    config.n_heads = positive(header[3], "n_heads");
    config.n_kv_heads = positive(header[4], "n_kv_heads");
    // A negative vocab_size is llama2.c's signal for an unshared classifier.
    if (header[5] == 0 || header[5] == INT32_MIN) {
        throw std::runtime_error("checkpoint header: invalid vocab_size " +
                                 std::to_string(header[5]));
    }
    config.shared_classifier = header[5] > 0;
    config.vocab_size = static_cast<std::size_t>(header[5] > 0 ? header[5] : -header[5]);
    config.seq_len = positive(header[6], "seq_len");

    if (config.dim % config.n_heads != 0) {
        throw std::runtime_error("checkpoint header: dim " + std::to_string(config.dim) +
                                 " is not a multiple of n_heads " + std::to_string(config.n_heads));
    }
    if (config.n_heads % config.n_kv_heads != 0) {
        throw std::runtime_error("checkpoint header: n_heads " + std::to_string(config.n_heads) +
                                 " is not a multiple of n_kv_heads " +
                                 std::to_string(config.n_kv_heads));
    }
    if (config.head_dim() % 2 != 0) {
        throw std::runtime_error("checkpoint header: head_dim " +
                                 std::to_string(config.head_dim()) + " must be even for RoPE");
    }
    return config;
}

}  // namespace

Model::Model(const std::string& path) : file_(path), config_(parse_header(file_, path)) {
    const ModelConfig& c = config_;
    const std::size_t L = c.n_layers;

    // Sizes in floats, in file order (matches memory_map_weights in run.c).
    const std::size_t embedding = checked_mul(c.vocab_size, c.dim);
    const std::size_t rms_att = checked_mul(L, c.dim);
    const std::size_t wq = checked_mul(checked_mul(L, c.dim), c.dim);
    const std::size_t wk = checked_mul(checked_mul(L, c.dim), c.kv_dim());
    const std::size_t wv = wk;
    const std::size_t wo = wq;
    const std::size_t rms_ffn = rms_att;
    const std::size_t w1 = checked_mul(checked_mul(L, c.dim), c.hidden_dim);
    const std::size_t w2 = w1;
    const std::size_t w3 = w1;
    const std::size_t rms_final = c.dim;
    // Legacy freq_cis_real and freq_cis_imag tables, each seq_len * head_dim / 2.
    const std::size_t rope_table = checked_mul(c.seq_len, c.head_dim()) / 2;
    const std::size_t classifier = c.shared_classifier ? 0 : embedding;

    const std::size_t sizes[] = {embedding, rms_att,    wq,         wk,        wv,
                                 wo,        rms_ffn,    w1,         w2,        w3,
                                 rms_final, rope_table, rope_table, classifier};
    std::size_t total_floats = 0;
    for (std::size_t size : sizes) {
        total_floats = checked_add(total_floats, size);
    }
    const std::size_t expected_bytes =
        checked_add(kHeaderBytes, checked_mul(total_floats, sizeof(float)));
    if (file_.size() != expected_bytes) {
        throw std::runtime_error("checkpoint '" + path + "' is " + std::to_string(file_.size()) +
                                 " bytes, but its header describes " +
                                 std::to_string(expected_bytes) + " bytes");
    }

    // The header is 28 bytes, so the floats start 4-byte aligned (mmap
    // returns a page-aligned address).
    const float* ptr = reinterpret_cast<const float*>(file_.data() + kHeaderBytes);
    token_embedding_ = ptr;
    ptr += embedding;
    rms_att_ = ptr;
    ptr += rms_att;
    wq_ = ptr;
    ptr += wq;
    wk_ = ptr;
    ptr += wk;
    wv_ = ptr;
    ptr += wv;
    wo_ = ptr;
    ptr += wo;
    rms_ffn_ = ptr;
    ptr += rms_ffn;
    w1_ = ptr;
    ptr += w1;
    w2_ = ptr;
    ptr += w2;
    w3_ = ptr;
    ptr += w3;
    rms_final_ = ptr;
    ptr += rms_final;
    ptr += 2 * rope_table;  // skip the legacy RoPE tables
    classifier_ = c.shared_classifier ? token_embedding_ : ptr;
}

LayerWeights Model::layer(std::size_t l) const {
    if (l >= config_.n_layers) {
        throw std::out_of_range("Model::layer: layer " + std::to_string(l) + " out of range (" +
                                std::to_string(config_.n_layers) + " layers)");
    }
    const ModelConfig& c = config_;
    const std::size_t dim_sq = c.dim * c.dim;
    const std::size_t kv_size = c.dim * c.kv_dim();
    const std::size_t ffn_size = c.dim * c.hidden_dim;
    return LayerWeights{
        rms_att_ + l * c.dim, wq_ + l * dim_sq,   wk_ + l * kv_size,
        wv_ + l * kv_size,    wo_ + l * dim_sq,   rms_ffn_ + l * c.dim,
        w1_ + l * ffn_size,   w2_ + l * ffn_size, w3_ + l * ffn_size,
    };
}

}  // namespace kestrel

namespace kestrel {

namespace {

Matrix f32_matrix(const float* data, std::size_t rows, std::size_t cols) {
    Matrix m;
    m.type = WeightType::F32;
    m.data = data;
    m.rows = rows;
    m.cols = cols;
    return m;
}

}  // namespace

LlamaWeights Model::weights() const {
    const ModelConfig& c = config_;
    LlamaWeights w;
    w.token_embedding = f32_matrix(token_embedding_, c.vocab_size, c.dim);
    for (std::size_t l = 0; l < c.n_layers; ++l) {
        const LayerWeights lw = layer(l);
        LayerMatrices m;
        m.attn_norm = lw.rms_att;
        m.wq = f32_matrix(lw.wq, c.dim, c.dim);
        m.wk = f32_matrix(lw.wk, c.kv_dim(), c.dim);
        m.wv = f32_matrix(lw.wv, c.kv_dim(), c.dim);
        m.wo = f32_matrix(lw.wo, c.dim, c.dim);
        m.ffn_norm = lw.rms_ffn;
        m.w_gate = f32_matrix(lw.w1, c.hidden_dim, c.dim);
        m.w_down = f32_matrix(lw.w2, c.dim, c.hidden_dim);
        m.w_up = f32_matrix(lw.w3, c.hidden_dim, c.dim);
        w.layers.push_back(m);
    }
    w.output_norm = rms_final_;
    w.output = f32_matrix(classifier_, c.vocab_size, c.dim);
    return w;
}

}  // namespace kestrel

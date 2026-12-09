#include "kestrel/weights.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

namespace kestrel {

void Matrix::row(std::size_t r, float* out) const {
    if (r >= rows) {
        throw std::out_of_range("Matrix::row: row " + std::to_string(r) + " of " +
                                std::to_string(rows));
    }
    if (type == WeightType::F32) {
        std::memcpy(out, f32() + r * cols, cols * sizeof(float));
    } else {
        const std::size_t blocks_per_row = cols / kQ8_0BlockValues;
        ops::dequantize_row_q8_0(q8_0() + r * blocks_per_row, out, cols);
    }
}

std::size_t matrix_bytes(const Matrix& m) {
    if (m.type == WeightType::F32) {
        return m.rows * m.cols * sizeof(float);
    }
    return m.rows * (m.cols / kQ8_0BlockValues) * sizeof(BlockQ8_0);
}

std::size_t bytes_per_token(const LlamaWeights& weights) {
    const Matrix& embedding = weights.token_embedding;
    const std::size_t dim = embedding.cols;
    std::size_t bytes = matrix_bytes(embedding) / embedding.rows;  // one row
    for (const LayerMatrices& l : weights.layers) {
        bytes += 2 * dim * sizeof(float);  // attn_norm, ffn_norm
        for (const Matrix* m : {&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_down, &l.w_up}) {
            bytes += matrix_bytes(*m);
        }
    }
    bytes += dim * sizeof(float);  // output_norm
    bytes += matrix_bytes(weights.output);
    return bytes;
}

}  // namespace kestrel

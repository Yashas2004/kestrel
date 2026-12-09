#include "kestrel/weights.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

namespace kestrel {

std::size_t Matrix::block_values() const {
    switch (type) {
        case WeightType::F32:
            return 1;
        case WeightType::Q8_0:
            return kQ8_0BlockValues;
        case WeightType::Q4_0:
            return kQ4_0BlockValues;
        case WeightType::Q6_K:
            return kQK_K;
    }
    return 1;
}

void Matrix::row(std::size_t r, float* out) const {
    if (r >= rows) {
        throw std::out_of_range("Matrix::row: row " + std::to_string(r) + " of " +
                                std::to_string(rows));
    }
    const std::size_t blocks_per_row = cols / block_values();
    switch (type) {
        case WeightType::F32:
            std::memcpy(out, f32() + r * cols, cols * sizeof(float));
            break;
        case WeightType::Q8_0:
            ops::dequantize_row_q8_0(q8_0() + r * blocks_per_row, out, cols);
            break;
        case WeightType::Q4_0:
            ops::dequantize_row_q4_0(q4_0() + r * blocks_per_row, out, cols);
            break;
        case WeightType::Q6_K:
            ops::dequantize_row_q6_K(q6_K() + r * blocks_per_row, out, cols);
            break;
    }
}

std::size_t matrix_bytes(const Matrix& m) {
    const std::size_t blocks = m.rows * (m.cols / m.block_values());
    switch (m.type) {
        case WeightType::F32:
            return blocks * sizeof(float);
        case WeightType::Q8_0:
            return blocks * sizeof(BlockQ8_0);
        case WeightType::Q4_0:
            return blocks * sizeof(BlockQ4_0);
        case WeightType::Q6_K:
            return blocks * sizeof(BlockQ6_K);
    }
    return 0;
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

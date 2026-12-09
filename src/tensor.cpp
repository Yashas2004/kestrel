#include "kestrel/tensor.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace kestrel {

namespace {

// Number of elements a tensor of this shape holds.
// A shape with no dimensions (a scalar) holds one element.
std::size_t count_elements(const Tensor::Shape& shape) {
    std::size_t count = 1;
    for (std::size_t dim : shape) {
        count *= dim;
    }
    return count;
}

// Row-major strides: the last dimension has stride 1, and each earlier
// dimension's stride is the product of all the dimensions after it.
// Example: shape {2, 3, 4} gives strides {12, 4, 1}.
Tensor::Shape row_major_strides(const Tensor::Shape& shape) {
    Tensor::Shape strides(shape.size());
    std::size_t step = 1;
    for (std::size_t i = shape.size(); i > 0; --i) {
        strides[i - 1] = step;
        step *= shape[i - 1];
    }
    return strides;
}

}  // namespace

Tensor::Tensor(Shape shape)
    : shape_(std::move(shape)),
      strides_(row_major_strides(shape_)),
      data_(count_elements(shape_), 0.0f) {}

Tensor::Tensor(Shape shape, std::vector<float> data)
    : shape_(std::move(shape)), strides_(row_major_strides(shape_)), data_(std::move(data)) {
    std::size_t expected = count_elements(shape_);
    if (data_.size() != expected) {
        throw std::invalid_argument("Tensor: data has " + std::to_string(data_.size()) +
                                    " elements but shape needs " + std::to_string(expected));
    }
}

Tensor Tensor::zeros(const Shape& shape) { return Tensor(shape); }

Tensor Tensor::ones(const Shape& shape) { return full(shape, 1.0f); }

Tensor Tensor::full(const Shape& shape, float value) {
    return Tensor(shape, std::vector<float>(count_elements(shape), value));
}

float& Tensor::at(std::initializer_list<std::size_t> idx) { return data_[offset(idx)]; }

float Tensor::at(std::initializer_list<std::size_t> idx) const { return data_[offset(idx)]; }

std::size_t Tensor::offset(std::initializer_list<std::size_t> idx) const {
    if (idx.size() != ndim()) {
        throw std::out_of_range("Tensor::at: got " + std::to_string(idx.size()) +
                                " indices for a tensor with " + std::to_string(ndim()) +
                                " dimensions");
    }

    std::size_t position = 0;
    std::size_t dim = 0;
    for (std::size_t i : idx) {
        if (i >= shape_[dim]) {
            throw std::out_of_range("Tensor::at: index " + std::to_string(i) +
                                    " is out of range for dimension " + std::to_string(dim) +
                                    " of size " + std::to_string(shape_[dim]));
        }
        position += i * strides_[dim];
        ++dim;
    }
    return position;
}

}  // namespace kestrel

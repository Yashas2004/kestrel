#pragma once

#include <cstddef>
#include <initializer_list>
#include <vector>

namespace kestrel {

// A dense, row-major, float32 tensor that owns its storage.
class Tensor {
   public:
    using Shape = std::vector<std::size_t>;

    // Creates a tensor of the given shape with every element set to 0.
    explicit Tensor(Shape shape);

    // Creates a tensor of the given shape that takes ownership of `data`.
    // Throws std::invalid_argument if data.size() != number of elements in shape.
    Tensor(Shape shape, std::vector<float> data);

    static Tensor zeros(const Shape& shape);
    static Tensor ones(const Shape& shape);
    static Tensor full(const Shape& shape, float value);

    const Shape& shape() const { return shape_; }
    const Shape& strides() const { return strides_; }
    std::size_t ndim() const { return shape_.size(); }
    std::size_t numel() const { return data_.size(); }

    float* data() { return data_.data(); }
    const float* data() const { return data_.data(); }

    // Element access by multi-dimensional index, e.g. t.at({1, 2}).
    // Throws std::out_of_range if the index has the wrong rank or any
    // coordinate is past the end of its dimension.
    float& at(std::initializer_list<std::size_t> idx);
    float at(std::initializer_list<std::size_t> idx) const;

   private:
    // Converts a multi-dimensional index to a position in data_.
    std::size_t offset(std::initializer_list<std::size_t> idx) const;

    Shape shape_;
    Shape strides_;
    std::vector<float> data_;
};

}  // namespace kestrel

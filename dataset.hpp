#ifndef DATASET_HPP
#define DATASET_HPP

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <numeric>
#include <vector>

#include "matrix.hpp"
#include "random.hpp"

template <typename T>
struct Batch {
    Matrix<T> input;
    Matrix<T> expected;
};

template <typename T>
class Dataset {
public:
    Dataset(const Matrix<T>& input, const Matrix<T>& expected);

    std::vector<Batch<T>> getBatches(std::size_t batch_size) const;
    const Matrix<T>& getInput() const { return input; }
    const Matrix<T>& getExpected() const { return expected; }

private:
    Matrix<T> input;
    Matrix<T> expected;
};

template <typename T>
Dataset<T>::Dataset(const Matrix<T>& input, const Matrix<T>& expected) 
    : input{ input }, 
      expected{ expected } {

    if (input.getCols() != expected.getCols()) {
        throw std::invalid_argument("Input matrix and expected matrix do not have the same number of columns.");
    }
}

template <typename T>
std::vector<Batch<T>> Dataset<T>::getBatches(std::size_t batch_size) const {

    if (batch_size == 0 || batch_size > input.getCols()) {
        throw std::out_of_range("Batch size is invalid.");
    }

    std::vector<std::size_t> indeces(input.getCols());
    std::iota(indeces.begin(), indeces.end(), 0);
    std::shuffle(indeces.begin(), indeces.end(), Random::generator);

    std::vector<Batch<T>> batches{};

    for (std::size_t i{}; i < input.getCols(); i += batch_size) {
        std::size_t size{ std::min(batch_size, input.getCols() - i) };

        Matrix<T> batch_input(input.getRows(), size);
        Matrix<T> batch_expected(expected.getRows(), size);

        for (std::size_t j{}; j < size; j++) {
            for (std::size_t k{}; k < input.getRows(); k++) {
                batch_input.get(k, j) = input.get(k, indeces[i + j]);
            }

            for (std::size_t k{}; k < expected.getRows(); k++) {
                batch_expected.get(k, j) = expected.get(k, indeces[i + j]);
            }
        }

        batches.emplace_back(batch_input, batch_expected);
    }

    return batches;
}

#endif
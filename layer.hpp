#ifndef LAYER_HPP
#define LAYER_HPP

#include <cmath>
#include <stdexcept>
#include <random>

#include "functions.hpp"
#include "matrix.hpp"
#include "random.hpp"

template <typename T>
class Layer {
public:
    Layer(std::size_t input_nodes, std::size_t output_nodes, Activations::Activation<T> activation);

    Matrix<T>& getWeights() { return weights; }
    const Matrix<T>& getWeights() const { return weights; }
    Matrix<T>& getBiases() { return biases; }
    const Matrix<T>& getBiases() const { return biases; }
    const Activations::Activation<T>& getActivation() const { return activation; }

    Matrix<T> preactivations(const Matrix<T>& input) const;
    Matrix<T> forward(const Matrix<T>& input) const;

private:
    Matrix<T> weights;
    Matrix<T> biases;
    Activations::Activation<T> activation;
};

template <typename T>
Layer<T>::Layer(std::size_t input_nodes, std::size_t output_nodes, Activations::Activation<T> activation)
    : weights{ output_nodes, input_nodes },
      biases{ output_nodes, 1 },
      activation{ activation } {

    T limit{ std::sqrt(T{ 6 } / input_nodes) };
    std::uniform_real_distribution<T> distribution(-limit, limit);

    for (T& weight : weights.getEntries()) {
        weight = distribution(Random::generator);
    }
}

template <typename T>
Matrix<T> Layer<T>::preactivations(const Matrix<T>& input) const {

    if (input.getRows() != weights.getCols() || input.getCols() < 1) {
        throw std::invalid_argument("Input matrix has invalid dimensions.");
    }

    Matrix<T> output{ weights * input };

    for (std::size_t i{}; i < output.getRows(); i++) {
        for (std::size_t j{}; j < output.getCols(); j++) {
            output.get(i, j) += biases.get(i, 0);
        }
    }

    return output;
}

template <typename T>
Matrix<T> Layer<T>::forward(const Matrix<T>& input) const {

    return activation.function(preactivations(input));
}

#endif
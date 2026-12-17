#ifndef NETWORK_CPP
#define NETWORK_CPP

#include <iostream>
#include <initializer_list>
#include <vector>

#include "functions.hpp"
#include "layer.hpp"
#include "matrix.hpp"
#include "dataset.hpp"

template<typename T>
using Gradient = std::vector<Matrix<T>>;

template <typename T>
class Network {
public:
    Network(const std::initializer_list<std::size_t>& values, const std::vector<Activations::Activation<T>>& activations);

    Matrix<T> forward(const Matrix<T>& input) const;
    void backpropagate(const Matrix<T>& input, const Matrix<T>& expected, T learning_rate);
    void train(const Dataset<T>& dataset, T learning_rate, std::size_t epochs, std::size_t batch_size);

private:
    void applyGradient(const Gradient<T>& gradient, T learning_rate);
    Gradient<T> calculateGradient(const Matrix<T>& input, const Matrix<T>& expected) const;

    std::vector<Layer<T>> layers;
};

template <typename T>
Network<T>::Network(const std::initializer_list<std::size_t>& values, const std::vector<Activations::Activation<T>>& activations)
    : layers() {

    std::vector<std::size_t> inputs = values;

    if (inputs.size() < 2) {
        throw std::invalid_argument("Architecture size invalid");
    }

    if (activations.size() != inputs.size() - 1) {
        throw std::invalid_argument("Activation vector dimensions are incorrect.");
    }

    for (std::size_t i = 1; i < inputs.size(); i++) {
        layers.emplace_back(inputs.at(i - 1), inputs.at(i), activations[i - 1]);
    }
}

template <typename T>
Matrix<T> Network<T>::forward(const Matrix<T>& input) const {

    Matrix<T> output(input);

    for (std::size_t i = 0; i < layers.size(); i++) {
        output = layers[i].forward(output);
    }

    return output;
}

template <typename T>
void Network<T>::applyGradient(const Gradient<T>& gradient, T learning_rate) {

    if (layers.size() * 2 != gradient.size()) {
        throw std::invalid_argument("Gradient does not match network dimensions.");
    }

    for (std::size_t i = 0; i < layers.size(); i++) {
        layers[layers.size() - 1 - i].getWeights() += gradient[i * 2] * -learning_rate;
        layers[layers.size() - 1 - i].getBiases() += gradient[i * 2 + 1] * -learning_rate;
    }
}

template <typename T>
Gradient<T> Network<T>::calculateGradient(const Matrix<T>& input, const Matrix<T>& expected) const {
    
    std::vector<Matrix<T>> preactivations;
    std::vector<Matrix<T>> activations;

    Matrix<T> output = input;

    preactivations.push_back(output);
    activations.push_back(output);

    for (const Layer<T>& layer : layers) {
        output = layer.preactivations(output);
        preactivations.push_back(output);
        output = layer.getActivation().function(output);
        activations.push_back(output);
    }

    std::vector<Matrix<T>> gradient;
    Matrix<T> delta = output - expected;

    gradient.push_back(delta * activations[activations.size() - 2].transpose() * (1.0 / input.getCols()));
    gradient.push_back(delta.sumRows() * (1.0 / input.getCols()));

    for (std::size_t i = 1; i < layers.size(); i++) {
        delta = layers[layers.size() - i - 1].getActivation().derivative(preactivations[preactivations.size() - i - 1]).elementwiseMultiply(layers[layers.size() - i].getWeights().transpose() * delta);
        gradient.push_back(delta * activations[activations.size() - i - 2].transpose() * (1.0 / input.getCols()));
        gradient.push_back(delta.sumRows() * (1.0 / input.getCols()));
    }

    return gradient;
}

template <typename T>
void Network<T>::backpropagate(const Matrix<T>& input, const Matrix<T>& expected, T learning_rate) {
    
    Gradient<T> gradient = calculateGradient(input, expected);
    applyGradient(gradient, learning_rate);
}

template <typename T>
void Network<T>::train(const Dataset<T>& dataset, T learning_rate, std::size_t epochs, std::size_t batch_size) {

    if (dataset.getInput().getRows() != layers.front().getWeights().getCols() || dataset.getExpected().getRows() != layers.back().getBiases().getRows()) {
        throw std::invalid_argument("Dataset dimensions do not fit the network.");
    }

    for (std::size_t epoch = 1; epoch <= epochs; epoch++) {
        std::vector<Batch<T>> batches = dataset.getBatches(batch_size);

        for (const Batch<T>& batch : batches) {
            backpropagate(batch.input, batch.expected, learning_rate);
        }

        if (epoch == 1 || epoch % (epochs / 10) == 0) {
            std::cout << "epoch " << std::setw(5) << epoch << " | MSE: " << Loss::MSE(forward(dataset.getInput()), dataset.getExpected()) << '\n';
        }
    }
}

#endif
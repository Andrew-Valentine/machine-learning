#ifndef FUNCTIONS_HPP
#define FUNCTIONS_HPP

#include <cmath>

#include "matrix.hpp"

namespace Activations {
    template <typename T>
    struct Activation {
        Matrix<T> (*function)(const Matrix<T>& matrix);
        Matrix<T> (*derivative)(const Matrix<T>& matrix);
    };

    template <typename T>
    constexpr Activation<T> ReLU = {
        [] (const Matrix<T>& matrix) {

            Matrix<T> result(matrix);

            for (T& entry : result.getEntries()) {
                entry = entry < 0 ? 0 : entry;
            }

            return result;
        },
        [] (const Matrix<T>& matrix) {

            Matrix<T> result(matrix);

            for (T& entry : result.getEntries()) {
                entry = entry <= 0 ? 0 : 1;
            }

            return result;
        }
    };

    template <typename T>
    constexpr Activation<T> Softmax = {
        [] (const Matrix<T>& matrix) {

            T sum;
            Matrix<T> result(matrix);

            for (std::size_t i = 0; i < result.getCols(); i++) {
                sum = 0;
                for (std::size_t j = 0; j < result.getRows(); j++) {
                    sum += std::exp(result.get(j, i));
                }
                for (std::size_t j = 0; j < result.getRows(); j++) {
                    result.get(j, i) = std::exp(result.get(j, i)) / sum;
                }
            }

            return result;
        },
        nullptr
    };
}

namespace Loss {
    template <typename T>
    T MSE(const Matrix<T>& predicted, const Matrix<T>& expected) {
        T sum = 0;
        Matrix<T> residuals = predicted - expected;
        
        for (const T& entry : residuals.getEntries()) {
            sum += entry * entry;
        }

        return sum / residuals.getEntries().size();
    }
}

#endif
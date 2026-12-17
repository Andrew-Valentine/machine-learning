#ifndef MATRIX_HPP
#define MATRIX_HPP

#include <cstddef>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <vector>

template<typename T>
class Matrix;

template <typename T>
std::ostream& operator<<(std::ostream& out, const Matrix<T>& matrix);

template <typename T>
class Matrix {
public:
    Matrix(std::size_t rows, std::size_t cols);
    Matrix(std::size_t rows, std::size_t cols, const std::initializer_list<T>& values);

    constexpr std::size_t getRows() const noexcept { return rows; }
    constexpr std::size_t getCols() const noexcept { return cols; }
    std::vector<T>& getEntries() { return entries; }
    const std::vector<T>& getEntries() const { return entries; }
    constexpr std::size_t size() const noexcept;
    T& get(std::size_t row, std::size_t col);
    const T& get(std::size_t row, std::size_t col) const;

    Matrix<T>& operator+=(const Matrix<T>& matrix);
    Matrix<T> operator+(const Matrix<T>& matrix) const;
    Matrix<T>& operator-=(const Matrix<T>& matrix);
    Matrix<T> operator-(const Matrix<T>& matrix) const;
    template <typename U>
    Matrix<T> operator*(U scalar) const;
    Matrix<T> operator*(const Matrix<T>& matrix) const;

    Matrix<T> transpose() const;
    Matrix<T> elementwiseMultiply(const Matrix<T>& matrix) const;
    Matrix<T> sumRows() const;

    friend std::ostream& operator<<<T>(std::ostream& out, const Matrix<T>& matrix);

private:
    std::size_t rows;
    std::size_t cols;
    std::vector<T> entries;
};

template <typename T>
Matrix<T>::Matrix(std::size_t rows, std::size_t cols)
    : rows{ rows }, cols{ cols } {

    if (rows == 0 || cols == 0) {
        throw std::invalid_argument("Matrix dimensions must be nonzero.");
    }

    entries.resize(static_cast<std::size_t>(rows) * cols);
}

template <typename T>
Matrix<T>::Matrix(std::size_t rows, std::size_t cols, const std::initializer_list<T>& values)
    : rows{ rows },
      cols{ cols },
      entries{ values } {

    if (rows == 0 || cols == 0) {
        throw std::invalid_argument("Matrix dimensions must be nonzero.");
    }

    if (rows * cols != values.size()) {
        throw std::invalid_argument("Matrix dimensions do not match size of input.");
    }
}

template <typename T>
constexpr std::size_t Matrix<T>::size() const {
    return rows * cols;
}

template <typename T>
T& Matrix<T>::get(std::size_t row, std::size_t col) {

    if (row >= rows || col >= cols) {
        throw std::out_of_range("Matrix entry out of bounds");
    }

    return entries[row * cols + col];
}

template <typename T>
const T& Matrix<T>::get(std::size_t row, std::size_t col) const {

    if (row >= rows || col >= cols) {
        throw std::out_of_range("Matrix entry out of bounds");
    }

    return entries[row * cols + col];
}

template <typename T>
Matrix<T>& Matrix<T>::operator+=(const Matrix<T>& matrix) {

    if (rows != matrix.rows || cols != matrix.cols) {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }

    for (std::size_t i = 0; i < entries.size(); i++) {
        entries[i] += matrix.entries[i];
    }

    return *this;
}

template <typename T>
Matrix<T> Matrix<T>::operator+(const Matrix<T>& matrix) const {

    if (rows != matrix.rows || cols != matrix.cols) {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }

    Matrix<T> result{ *this };
    result += matrix;

    return result;
}

template <typename T>
Matrix<T>& Matrix<T>::operator-=(const Matrix<T>& matrix) {

    if (rows != matrix.rows || cols != matrix.cols) {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }

    for (std::size_t i = 0; i < entries.size(); i++) {
        entries[i] -= matrix.entries[i];
    }

    return *this;
}

template <typename T>
Matrix<T> Matrix<T>::operator-(const Matrix<T>& matrix) const {

    if (rows != matrix.rows || cols != matrix.cols) {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }

    Matrix<T> result{ *this };
    result -= matrix;

    return result;
}

template <typename T>
template <typename U>
Matrix<T> Matrix<T>::operator*(U scalar) const {

    Matrix<T> result{ *this };

    for (std::size_t i = 0; i < size(); i++) {
        result.entries[i] *= scalar;
    }

    return result;
}

template <typename T>
Matrix<T> Matrix<T>::operator*(const Matrix<T>& matrix) const {

    if (cols != matrix.rows) {
        throw std::invalid_argument("Matrix dimensions incompatible for multiplication.");
    }

    Matrix<T> result{ rows, matrix.cols };

    for (std::size_t i = 0; i < result.rows; i++) {
        for (std::size_t j = 0; j < result.cols; j++) {
            T sum {};

            for (std::size_t k = 0; k < cols; k++) {
                sum += entries[i * cols + k] * matrix.entries[k * matrix.cols + j];
            }

            result.entries[i * result.cols + j] = sum;
        }
    }

    return result;
}

template <typename T>
Matrix<T> Matrix<T>::transpose() const {

    Matrix<T> result{ cols, rows };

    for (std::size_t i = 0; i < result.rows; i++) {
        for (std::size_t j = 0; j < result.cols; j++) {
            result.entries[i * result.cols + j] = entries[j * cols + i];
        }
    }

    return result;
}

template <typename T>
Matrix<T> Matrix<T>::elementwiseMultiply(const Matrix<T>& matrix) const {

    if (rows != matrix.rows || cols != matrix.cols) {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }

    Matrix<T> result{ *this };

    for (std::size_t i = 0; i < rows; i++) {
        for (std::size_t j = 0; j < cols; j++) {
            result.entries[i * cols + j] *= matrix.entries[i * cols + j];
        }
    }

    return result;
}

template <typename T>
Matrix<T> Matrix<T>::sumRows() const {

    Matrix<T> result{ rows, 1 };

    for (std::size_t i = 0; i < rows; i++) {
        for (std::size_t j = 0; j < cols; j++) {
            result.entries[i] += entries[i * cols + j];
        }
    }

    return result;
}

template <typename T>
std::ostream& operator<<(std::ostream& out, const Matrix<T>& matrix) {

    for (std::size_t i{}; i < matrix.rows; i++) {
        out << "| ";

        for (std::size_t j{}; j < matrix.cols; j++) {
            out << matrix.entries[i * matrix.cols + j] << ' ';
        }

        out << "|\n";
    }

    return out;
}

#endif
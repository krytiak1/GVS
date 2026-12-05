#include "matrix.hpp"
#include <iostream>

int main() {
    const Matrix<float> a(2, 3, {1, 2, 3, 4, 5, 6});
    const Matrix<float> b(3, 2, {7, 8, 9, 10, 11, 12});
    const auto c = a * b;
    const auto values = c.to_host();
    std::cout << "Result (2x2):\n";
    for (std::size_t r = 0; r < c.nrows(); ++r) {
        for (std::size_t col = 0; col < c.ncols(); ++col) std::cout << values[r * c.ncols() + col] << (col + 1 == c.ncols() ? '\n' : ' ');
    }
}

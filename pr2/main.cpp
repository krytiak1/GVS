#include "matrix.hpp"
#include <iostream>
#include <vector>

int main() {
    Matrix<float> a(2, 3), b(3, 2);
    const std::vector<float> host_a{1, 2, 3, 4, 5, 6};
    const std::vector<float> host_b{7, 8, 9, 10, 11, 12};
    a.data().copy_from_host(host_a.data());
    b.data().copy_from_host(host_b.data());
    Matrix<float> c = a * b;
    std::vector<float> host_c(c.size());
    c.data().copy_to_host(host_c.data());
    std::cout << "Result (2x2):\n";
    for (std::size_t i = 0; i < c.nrows(); ++i) {
        for (std::size_t j = 0; j < c.ncols(); ++j)
            std::cout << host_c[i * c.ncols() + j] << ' ';
        std::cout << '\n';
    }
}

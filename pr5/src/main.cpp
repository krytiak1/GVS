#include "vector.hpp"

#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    const std::vector<float> values{
        1.0f, 2.0f, 3.0f, 4.0f, 5.0f, -1.0f, -2.0f
    };

    try {
        const float noBr = reduceVector(values, ReductionAlgorithm::NoBR);
        const float br = reduceVector(values, ReductionAlgorithm::BR);

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Input elements: " << values.size() << '\n';
        std::cout << "NoBR sum:       " << noBr << '\n';
        std::cout << "BR sum:         " << br << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }

    return 0;
}

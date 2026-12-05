
#include "vector.hpp"

#include <iostream>
#include <vector>

int main() {
    try {
        std::vector<float> valuesA = {1, 2, 3, 4};
        std::vector<float> valuesB = {5, 6, 7, 8};

        Vector<float> a(4);
        Vector<float> b(4);

        a.copyFromHost(valuesA);
        b.copyFromHost(valuesB);

        Vector<float> result = a + b;

        std::vector<float> output = result.copyToHost();

        std::cout << "Result: ";

        for (float value : output) {
            std::cout << value << " ";
        }

        std::cout << std::endl;
    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}

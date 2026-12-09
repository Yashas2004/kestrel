#include <iostream>

#include "kestrel/version.hpp"

int main() {
    std::cout << "kestrel " << kestrel::version() << '\n';
    return 0;
}

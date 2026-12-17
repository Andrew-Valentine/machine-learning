#ifndef RANDOM_HPP
#define RANDOM_HPP

#include <random>

namespace Random {
    inline const std::mt19937 generator(std::random_device{}());
}

#endif
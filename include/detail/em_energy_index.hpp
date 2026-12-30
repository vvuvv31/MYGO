#pragma once
#include <algorithm>
#include <bit>

namespace carbon {
// A row stores lower bounds for increasing positive node energies. Bucket
// edges use the exponent and seven mantissa bits. The two outer buckets
// extend outside the usual table domain; interpolation stays on native nodes.
template<unsigned Exponents>
struct EmEnergyIndex {
    static constexpr unsigned buckets = Exponents << 7;
    static constexpr unsigned stride = buckets + 1;

    static unsigned bucket(float energy) {
        constexpr unsigned first = (127 - 20) << 7;
        const unsigned key = std::bit_cast<unsigned>(energy) >> (23 - 7);
        return std::clamp(key, first, first + buckets - 1) - first;
    }

    template<class Node>
    static void build_row(unsigned* row, const Node* nodes, unsigned count) {
        unsigned cursor = 0;
        for (unsigned b = 0; b < buckets; ++b) {
            row[b] = cursor;
            while (cursor < count && bucket(nodes[cursor].energy) == b)
                ++cursor;
        }
        row[buckets] = count;
    }
};
}

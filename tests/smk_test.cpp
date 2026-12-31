#include "smk.hpp"
#include <cassert>
#include <cmath>
#include <iostream>

using namespace carbon;

int main() {
    const auto table = SmkTable::load("examples/SMK_table.txt");
    assert(table.offsets.size() == 11);
    const SmkView view{table.offsets.data(), table.points.data(), 10};
    assert(view.lookup(1, 0).zd == 78.6524f);
    assert(view.lookup(12, 1200).zn == 0.0108227f);
    assert(view.lookup(6, 0.1125f).zd == 680.369f);
    assert(std::abs(view.lookup(1, std::sqrt(.1f * .1125f)).zd -
                    (78.6524f + 77.0909f) / 2) < 1.e-4f);
    const SmkPoint linear[] = {{0,1,1,0}, {1,3,2,0}};
    const int range[] = {0,2};
    const SmkView fallback{range, linear, 1};
    assert(fallback.lookup(1, .5f).zd == 2);

    const auto constant = SmkTable::load("tests/smk_constant.txt");
    assert(constant.points.size() == 2);
    std::cout << "SMK lookup tests passed\n";
}

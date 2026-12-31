#pragma once
#include <cmath>
#include <filesystem>
#include <vector>

namespace carbon {
struct SmkPoint {
    float energy, zd, zd_star, zn; // MeV/u, Gy, Gy, Gy
};
struct SmkTable {
    std::vector<int> offsets; // half-open row ranges indexed by Z - 1
    std::vector<SmkPoint> points;
    static SmkTable load(const std::filesystem::path& path);
};

// The same lookup runs on device and in host tests. As in the TOPAS scorer,
// heavier ions use the last tabulated element. Energy tails use endpoints.
struct SmkView {
    const int* offsets{};
    const SmkPoint* points{};
    int max_z{};
    SmkPoint lookup(int z, float e) const {
        if (z > max_z) z = max_z;
        int lo = offsets[z - 1], hi = offsets[z] - 1;
        if (e <= points[lo].energy) return points[lo];
        if (e >= points[hi].energy) return points[hi];
        while (hi - lo > 1) {
            const int mid = lo + (hi - lo) / 2;
            if (points[mid].energy < e) lo = mid;
            else hi = mid;
        }
        const auto a = points[lo], b = points[hi];
        const float t = a.energy > 0
            ? std::log(e / a.energy) / std::log(b.energy / a.energy)
            : (e - a.energy) / (b.energy - a.energy);
        return {e, a.zd + t * (b.zd - a.zd), a.zd_star + t * (b.zd_star - a.zd_star),
                a.zn + t * (b.zn - a.zn)};
    }
};
}

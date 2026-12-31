#include "io.hpp"
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>

using namespace carbon;
namespace fs = std::filesystem;

int main(int argc, char** argv) {
    // Supply a new scratch directory. The fixture uses 1 mm^3 water voxels.
    if (argc != 2 || !fs::create_directory(argv[1])) return 2;
    const fs::path root(argv[1]);
    TransportConfig c;
    c.voxel_bins_x = 2;
    c.voxel_bins_y = 2;
    c.voxel_bins_z = 1;
    c.voxel_size_x_mm = c.voxel_size_y_mm = c.voxel_size_z_mm = 1;
    c.number_of_histories = 10;
    TransportResult r;
    r.voxel_deposited_energy_MeV = {0, 10, 0.01f, 5};
    auto write = [&](const char* name, double loss, std::uint64_t budget) {
        return write_sparse_dij_column(root/name/"dose.bin", c, r, 0.1, loss, budget);
    };
    auto dose = write("dose", 0.01, 48);
    assert(dose.bytes == 48 && dose.nnz == 2 && !fs::exists(root/"dose/smk.bin"));
#ifdef CARBON_ENABLE_SMK
    c.smk = SmkTable::load("tests/smk_constant.txt");
    r.smk_ad = {0, 40, 0.04f, 20};
    r.smk_ad_star = {0, 20, 0.02f, 10};
    r.smk_an = {0, 0.625f, 0.000625f, 0.3125f};
    bool refused = false;
    try { write("limit", 0.01, 71); }
    catch (const std::runtime_error&) { refused = true; }
    assert(refused && !fs::exists(root/"limit"));
    const auto stats = write("smk", 0.01, 72);
    assert(stats.bytes == 72 && stats.nnz == 2);
    assert(fs::file_size(root/"smk/smk.bin") == 24);
    std::ifstream moments(root/"smk/smk.bin", std::ios::binary);
    for (double energy : {10., 5.}) {
        for (double weight : {4., 2., .0625}) {
            float value{};
            moments.read(reinterpret_cast<char*>(&value), sizeof(value));
            const double expected = energy * weight * 1.602176634e-13 / 1.e-6 / 10;
            assert(moments && std::abs(value / expected - 1) < 1.e-6);
        }
    }
    auto full = write("fallback", 0, 92);
    assert(full.nnz == 3 && full.bytes == 92);
    r.voxel_deposited_energy_MeV.assign(4, 0);
    r.smk_ad = r.smk_ad_star = r.smk_an = r.voxel_deposited_energy_MeV;
    auto empty = write("empty", 0, 32);
    assert(empty.nnz == 0 && fs::file_size(root/"empty/smk.bin") == 0);
#endif
    std::cout << "Sparse column tests passed\n";
}

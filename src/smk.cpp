#include "smk.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace carbon {
SmkTable SmkTable::load(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open SMK table: " + path.string());
    SmkTable table;
    // pyMKM lists consecutive elements from H, with ascending MeV/u in each block.
    for (std::string line; std::getline(in, line);) {
        if (line.starts_with("Fragment")) {
            table.offsets.push_back(static_cast<int>(table.points.size()));
        } else {
            SmkPoint p;
            if (std::istringstream(line) >> p.energy >> p.zd >> p.zd_star >> p.zn)
                table.points.push_back(p);
        }
    }
    table.offsets.push_back(static_cast<int>(table.points.size()));
    if (table.offsets.size() < 2 || table.offsets.front() != 0)
        throw std::runtime_error("Missing SMK Fragment header: " + path.string());
    for (std::size_t i = 1; i < table.offsets.size(); ++i)
        if (table.offsets[i] - table.offsets[i-1] < 2)
            throw std::runtime_error("SMK fragment requires at least two rows: " + path.string());
    return table;
}
}

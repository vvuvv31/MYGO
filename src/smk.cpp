#include "smk.hpp"
#include <fstream>
#include <sstream>

namespace carbon {
SmkTable SmkTable::load(const std::filesystem::path& path) {
    std::ifstream in(path);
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
    return table;
}
}

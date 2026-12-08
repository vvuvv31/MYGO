#pragma once
#include "transport_config.hpp"
#include <filesystem>
namespace carbon {
struct CliState {
    std::filesystem::path config_path{"examples/proton_water_broadbeam.yaml"};
    std::size_t batch_count{}, histories_per_batch{};
    std::filesystem::path batch_output{};
    std::filesystem::path dij_output{};
    std::size_t histories_per_spot{1000000};
    double dij_relative_cutoff{1.e-6}, dij_discarded_fraction{1.e-5};
    double dij_max_gib{100}, dij_min_free_gib{20};
    bool help{}, histories_overridden{};
    std::size_t histories{};
    bool seed_overridden{};
    std::uint64_t seed{};
};
CliState parse_cli(int argc,char** argv);
void print_usage();
}

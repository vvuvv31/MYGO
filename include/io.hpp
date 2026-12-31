#pragma once
#include "transport.hpp"
#include <filesystem>
#include <future>
namespace carbon {
// Each retained dose row carries its index once, plus optional SMK values.
inline std::uint64_t dij_record_bytes(const TransportConfig& config) {
#ifdef CARBON_ENABLE_SMK
    if (!config.smk.points.empty()) return 20;
#else
    (void)config;
#endif
    return 8;
}
struct DijColumnStats { std::uint64_t nnz{}, bytes{}; double peak{}, discarded_energy_fraction{}; };
DijColumnStats write_sparse_dij_column(const std::filesystem::path&,
    const TransportConfig&,const TransportResult&,double relative_cutoff,
    double max_discarded_fraction,std::uint64_t max_bytes);
#ifdef CARBON_ENABLE_SMK
void write_smk_mhd(const std::filesystem::path& directory, const TransportConfig& config,
                   const TransportResult& result);
#endif
#ifdef CARBON_ENABLE_LETD
void write_dense_voxel_let_mhd(const std::filesystem::path& prefix,
                              const TransportConfig& config,
                              const TransportResult& result);
#endif
std::future<void> write_dense_voxel_dose_mhd(const std::filesystem::path&,
    const TransportConfig&, std::vector<float> energy, std::launch policy);
void write_dense_voxel_dose_mhd(const std::filesystem::path& mhd_path,
                                const TransportConfig& config,
                                const TransportResult& result);
void write_energy_ledger_json(const std::filesystem::path& path,
                              const TransportConfig& config,
                              const TransportResult& result);
void write_schneider_miss_log_json(const std::filesystem::path& path,
                                   const TransportResult& result);
void write_schneider_unsupported_tracks_json(const std::filesystem::path& path,
                                             const TransportResult& result);
}

#pragma once
#include "transport.hpp"
#include <filesystem>
#include <future>
namespace carbon {
struct DijColumnStats { std::uint64_t nnz{}, bytes{}; double peak{}, discarded_energy_fraction{}; };
DijColumnStats write_sparse_dij_column(const std::filesystem::path&,
    const TransportConfig&,const TransportResult&,double relative_cutoff,
    double max_discarded_fraction,std::uint64_t max_bytes);
void write_smk_mhd(const std::filesystem::path& directory, const TransportConfig& config,
                   const TransportResult& result);
void write_dense_voxel_let_mhd(const std::filesystem::path& prefix,
                              const TransportConfig& config,
                              const TransportResult& result);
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

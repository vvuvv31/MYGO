#pragma once

#include "transport_config.hpp"

#include <cstddef>
#include <filesystem>
#include <limits>
#include <vector>

namespace carbon {

class StoppingPowerTable;

struct TpsDirection3F {
    float x{0.0F};
    float y{0.0F};
    float z{1.0F};
};

// Compose a beam-local direction in transport coordinates. Shared by the
// device kernel and host phase-space diagnostics so a basis component cannot
// silently diverge between them.
inline constexpr TpsDirection3F compose_tps_direction(
    const float local_dx, const float local_dy, const float local_dz,
    const float ux_x, const float ux_y, const float ux_z,
    const float uy_x, const float uy_y, const float uy_z,
    const float uz_x, const float uz_y, const float uz_z) noexcept {
    return {
        ux_x * local_dx + uy_x * local_dy + uz_x * local_dz,
        ux_y * local_dx + uy_y * local_dy + uz_y * local_dz,
        ux_z * local_dx + uy_z * local_dy + uz_z * local_dz,
    };
}

// Clinical source geometry is expressed in the same DICOM LPS patient frame
// as CtGrid: +X left, +Y posterior, +Z superior. The beam has its own local
// orthonormal frame (u, v, w); w is the propagation direction. Gantry/couch/
// collimator settings rotate this beam frame while the patient CT stays fixed.
struct TpsSpot {
    int spot_id{0};
    // Total ion kinetic energy for CSV and generated central spots.
    double energy_total_MeV{0.0};
    double x_mm{0.0};
    double y_mm{0.0};
    double mu_weight{1.0};
    // NaN means inherit the corresponding TransportConfig source value.
    double energy_spread_percent{std::numeric_limits<double>::quiet_NaN()};
    double sigma_x_mm{std::numeric_limits<double>::quiet_NaN()};
    double sigma_y_mm{std::numeric_limits<double>::quiet_NaN()};
    double sigma_x_prime{std::numeric_limits<double>::quiet_NaN()};
    double sigma_y_prime{std::numeric_limits<double>::quiet_NaN()};
    double correlation_x{std::numeric_limits<double>::quiet_NaN()};
    double correlation_y{std::numeric_limits<double>::quiet_NaN()};
    // Optional per-control-point angles. NaN inherits the YAML default, which
    // permits one CSV to contain several fields at arbitrary angles.
    double gantry_angle_deg{std::numeric_limits<double>::quiet_NaN()};
    double couch_angle_deg{std::numeric_limits<double>::quiet_NaN()};
    double collimator_angle_deg{std::numeric_limits<double>::quiet_NaN()};
    // Optional deterministic source pose. These six values are supplied
    // together by phase-space replay CSVs and bypass the machine/TPS pose.
    double source_x_mm{std::numeric_limits<double>::quiet_NaN()};
    double source_y_mm{std::numeric_limits<double>::quiet_NaN()};
    double source_z_mm{std::numeric_limits<double>::quiet_NaN()};
    double direction_x{std::numeric_limits<double>::quiet_NaN()};
    double direction_y{std::numeric_limits<double>::quiet_NaN()};
    double direction_z{std::numeric_limits<double>::quiet_NaN()};
};

struct TpsSourcePose {
    double origin_x_mm{0.0}, origin_y_mm{0.0}, origin_z_mm{0.0};
    // Local scanning axes u/v and propagation axis w, all in DICOM LPS.
    double ux_x{1.0}, ux_y{0.0}, ux_z{0.0};
    double uy_x{0.0}, uy_y{0.0}, uy_z{1.0};
    double uz_x{0.0}, uz_y{1.0}, uz_z{0.0};
};

struct TpsSourcePlan {
    std::vector<TpsSpot> spots{};
    double total_mu{0.0};

    [[nodiscard]] static TpsSourcePlan from_config(const TransportConfig& config, bool allow_zero_weight=false);
    [[nodiscard]] static TpsSourcePlan from_csv(const std::filesystem::path& path, bool allow_zero_weight=false);
    void apply_beam_model(const std::filesystem::path& path);
    [[nodiscard]] TpsSourcePose pose_for_spot(const TransportConfig& config,
                                              const TpsSpot& spot) const;
    [[nodiscard]] std::vector<std::size_t> allocate_histories(
        std::size_t total_histories) const;
    [[nodiscard]] std::vector<PrimarySpotBatchEntry> make_primary_batch(
        const TransportConfig& config,
        const StoppingPowerTable* upstream_air_stopping_power = nullptr) const;
    [[nodiscard]] std::size_t active_spot_count() const noexcept;
};

}  // namespace carbon

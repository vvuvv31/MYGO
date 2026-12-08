#pragma once

#include "schneider_rate_table.hpp"
#include "inelastic_package_v3.hpp"
#include <array>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace carbon {

struct SchneiderTargetSamplerDeviceTable {
    // v3 only: raw partials [section][target][energy] + per-target domain.
    // Apply masks at query energy; interpolated node totals would leak
    // across domain boundaries.
    const float* partial_rates{nullptr};
    const float* domain_emin{nullptr};
    const float* domain_emax{nullptr};
    const unsigned char* domain_has{nullptr};
    std::size_t num_sections{25};
    std::size_t num_energies{921};
    std::size_t num_targets{13};
    float energy_min_MeV_per_u{0.1F};
    float energy_step_MeV_per_u{0.5F};
    float inverse_energy_step{2.0F};
};

class SchneiderTargetSampler {
public:
    SchneiderTargetSampler() = default;
    explicit SchneiderTargetSampler(const SchneiderRateTable& rate_table);

    [[nodiscard]] const std::vector<float>& partial_rates() const noexcept { return partial_rates_; }
    [[nodiscard]] const std::vector<float>& domain_emin() const noexcept { return domain_emin_; }
    [[nodiscard]] const std::vector<float>& domain_emax() const noexcept { return domain_emax_; }
    [[nodiscard]] const std::vector<unsigned char>& domain_has() const noexcept { return domain_has_; }

    [[nodiscard]] SchneiderTargetSamplerDeviceTable device_table() const noexcept {
        SchneiderTargetSamplerDeviceTable t;
        t.partial_rates = partial_rates_.data();
        t.domain_emin = domain_emin_.data();
        t.domain_emax = domain_emax_.data();
        t.domain_has = domain_has_.data();
        t.num_sections = num_sections_;
        t.num_energies = num_energies_;
        t.num_targets = num_targets_;
        t.energy_min_MeV_per_u = static_cast<float>(energy_min_MeV_per_u_);
        t.energy_step_MeV_per_u = static_cast<float>(energy_step_MeV_per_u_);
        t.inverse_energy_step = static_cast<float>(1.0 / energy_step_MeV_per_u_);
        return t;
    }

private:
    std::size_t num_sections_{25};
    std::size_t num_energies_{921};
    std::size_t num_targets_{13};
    double energy_min_MeV_per_u_{0.1};
    double energy_step_MeV_per_u_{0.5};
    // v3: raw partials [section][target][energy] + per-target domain.
    std::vector<float> partial_rates_;
    std::vector<float> domain_emin_;
    std::vector<float> domain_emax_;
    std::vector<unsigned char> domain_has_;
};

// Masked primary rates: strict domains, no endpoint clamping.
struct SchneiderMaskedRates {
    float partials[13];
    float total{0.0F};
};

// v3 masked partial computation for the C12 primary rate. Per-target domain
// applied BEFORE interpolation: unsupported channels, or queries outside a
// channel's [emin, emax], contribute EXACTLY 0. total is the masked sum, so
// the hazard can never fire where no channel has support. Strict zero
// outside the global grid; no clamp, no extrapolation.
inline SchneiderMaskedRates schneider_masked_rates_device(
    const SchneiderTargetSamplerDeviceTable& table,
    std::size_t section_id,
    float energy_MeV_per_u) noexcept {
    SchneiderMaskedRates out;
    for (std::size_t k = 0; k < 13; ++k) {
        out.partials[k] = 0.0F;
    }
    if (section_id >= table.num_sections || table.partial_rates == nullptr ||
        table.domain_emin == nullptr || table.domain_emax == nullptr ||
        table.domain_has == nullptr || table.num_energies < 2) {
        return out;
    }
    const float e_max = table.energy_min_MeV_per_u +
                        static_cast<float>(table.num_energies - 1) / table.inverse_energy_step;
    const float e = energy_MeV_per_u;
    if (!(e >= table.energy_min_MeV_per_u) || !(e <= e_max)) {
        return out;
    }
    float node_flt = (e - table.energy_min_MeV_per_u) * table.inverse_energy_step;
    auto node_idx = static_cast<int>(node_flt);
    if (node_idx < 0) node_idx = 0;
    if (node_idx >= static_cast<int>(table.num_energies) - 1) {
        node_idx = static_cast<int>(table.num_energies) - 2;
    }
    const float frac = node_flt - static_cast<float>(node_idx);
    float sum = 0.0F;
    for (std::size_t k = 0; k < 13; ++k) {
        if (table.domain_has[k] == 0 || e < table.domain_emin[k] ||
            e > table.domain_emax[k]) {
            out.partials[k] = 0.0F;
            continue;
        }
        const std::size_t base =
            section_id * (13 * table.num_energies) + k * table.num_energies +
            static_cast<std::size_t>(node_idx);
        float v = table.partial_rates[base] +
                  frac * (table.partial_rates[base + 1] - table.partial_rates[base]);
        if (v < 0.0F) v = 0.0F;
        out.partials[k] = v;
        sum += v;
    }
    // Same hazard/sampler unity as the secondary path (see above).
    if (!(sum > 1.0e-12F)) {
        for (std::size_t k = 0; k < 13; ++k) {
            out.partials[k] = 0.0F;
        }
        sum = 0.0F;
    }
    out.total = sum;
    return out;
}

// Categorical draw from v3 masked primary partials. Zero-weight channels are
// never selected; an all-zero row returns invalid target 0.
inline int sample_masked_schneider_target_device(const float (&partials)[13],
                                                 float u01) noexcept {
    float sum = 0.0F;
    for (std::size_t k = 0; k < 13; ++k) {
        sum += partials[k];
    }
    if (sum <= 1.0e-12F) {
        return 0;
    }
    const float u = (u01 < 0.0F ? 0.0F : (u01 >= 1.0F ? 0.9999999F : u01)) * sum;
    float cum = 0.0F;
    int last_positive = -1;
    for (std::size_t k = 0; k < 13; ++k) {
        if (partials[k] > 0.0F) {
            last_positive = static_cast<int>(k);
            cum += partials[k];
            if (u < cum) {
                return kSchneiderCanonicalZ[k];
            }
        }
    }
    return last_positive >= 0 ? kSchneiderCanonicalZ[static_cast<std::size_t>(last_positive)] : 0;
}

} // namespace carbon

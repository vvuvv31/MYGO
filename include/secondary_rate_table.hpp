#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace carbon {

constexpr std::size_t kSecondaryNumSections = 25;
constexpr std::size_t kSecondaryNumTargets = 13;
// v2 grid: 921 nodes over [0.1, 460.1], step 0.5. The v2.1 data product
// covers the full chain scope so device lookup needs no clamp: outside
// [emin, emax] the rate is exactly 0 (no hazard -> no query -> no miss).
constexpr std::size_t kSecondaryV2NumEnergies = 921;
constexpr double kSecondaryV2EnergyMin = 0.1;
constexpr double kSecondaryV2EnergyMax = 460.1;
constexpr double kSecondaryEnergyStep = 0.5;

#pragma pack(push, 1)
struct SecondaryRateHeader {
    char magic[8];             // "SCHN2RAT"
    uint32_t version;          // 1
    uint32_t num_projectiles;  // 13
    uint32_t num_sections;     // 25
    uint32_t num_targets;      // 13
    uint32_t num_energies;     // 921
    double energy_min_mevu;    // 0.1
    double energy_max_mevu;    // 460.1
    double energy_step_mevu;   // 0.5
};

struct SecondaryProjectileKey {
    int32_t z;
    int32_t a;
};

// v3 per-(projectile, target) valid-domain entry appended after the totals
// payload. has_support==1 iff the event package carries that channel;
// [emin, emax] are the package channel bounds. Queries outside the channel
// domain MUST yield exactly 0 (mask before interpolation, never after).
struct SecondaryRateDomainEntry {
    double energy_min_mevu;
    double energy_max_mevu;
    std::uint8_t has_support;
    std::uint8_t reserved[7];
};
#pragma pack(pop)
static_assert(sizeof(SecondaryRateDomainEntry) == 24,
              "SecondaryRateDomainEntry must be 24 bytes");

// Read only the binary header and projectile keys for post-run coverage audits.
std::vector<SecondaryProjectileKey> read_secondary_rate_projectiles(const std::filesystem::path& path);

class SecondaryRateTable {
public:
    SecondaryRateTable() = default;

    static SecondaryRateTable from_binary(
        const std::filesystem::path& binary_path);

    [[nodiscard]] double energy_min_mevu() const noexcept { return energy_min_mevu_; }
    [[nodiscard]] double energy_max_mevu() const noexcept { return energy_max_mevu_; }
    [[nodiscard]] double energy_step_mevu() const noexcept { return energy_step_mevu_; }
    [[nodiscard]] std::size_t num_projectiles() const noexcept { return num_projectiles_; }
    [[nodiscard]] std::size_t num_energies() const noexcept { return num_energies_; }
    [[nodiscard]] std::uint32_t binary_version() const noexcept { return binary_version_; }

    [[nodiscard]] int projectile_index(int proj_z, int proj_a) const noexcept;
    [[nodiscard]] static std::size_t target_index_from_z(int target_z);

    [[nodiscard]] double mass_partial_rate(std::size_t proj_idx, std::size_t section_id, std::size_t target_idx, std::size_t energy_idx) const;
    [[nodiscard]] double mass_total_rate(std::size_t proj_idx, std::size_t section_id, std::size_t energy_idx) const;

    [[nodiscard]] const std::vector<SecondaryProjectileKey>& projectiles() const noexcept { return projectiles_; }
    [[nodiscard]] const std::vector<double>& mass_partial_rates() const noexcept { return mass_partial_rates_; }
    [[nodiscard]] const std::vector<double>& mass_total_rates() const noexcept { return mass_total_rates_; }
    // v3 only: per-(projectile, target) valid domain, np*nt entries in
    // [proj][target] order. Required in the current schema.
    [[nodiscard]] bool has_channel_domains() const noexcept { return !channel_domains_.empty(); }
    [[nodiscard]] const std::vector<SecondaryRateDomainEntry>& channel_domains() const noexcept {
        return channel_domains_;
    }
    [[nodiscard]] const SecondaryRateDomainEntry& channel_domain(std::size_t proj_idx,
                                                                std::size_t target_idx) const {
        if (proj_idx >= num_projectiles_ || target_idx >= kSecondaryNumTargets ||
            channel_domains_.size() != num_projectiles_ * kSecondaryNumTargets) {
            throw std::out_of_range("SecondaryRateTable::channel_domain: index out of range");
        }
        return channel_domains_[proj_idx * kSecondaryNumTargets + target_idx];
    }
    // v3 masked partial at an energy node (host mirror of the device mask):
    // exactly 0 outside the channel domain, raw node value inside.
    [[nodiscard]] double masked_partial_at_node(std::size_t proj_idx, std::size_t section_id,
                                               std::size_t target_idx, std::size_t energy_idx) const {
        const SecondaryRateDomainEntry& dom = channel_domain(proj_idx, target_idx);
        if (!dom.has_support) {
            return 0.0;
        }
        const double e = energy_min_mevu_ + static_cast<double>(energy_idx) * energy_step_mevu_;
        if (e < dom.energy_min_mevu || e > dom.energy_max_mevu) {
            return 0.0;
        }
        return mass_partial_rate(proj_idx, section_id, target_idx, energy_idx);
    }

private:
    uint32_t num_projectiles_{0};
    uint32_t binary_version_{3};
    std::size_t num_energies_{kSecondaryV2NumEnergies};
    double energy_min_mevu_{kSecondaryV2EnergyMin};
    double energy_max_mevu_{kSecondaryV2EnergyMax};
    double energy_step_mevu_{0.5};
    std::vector<SecondaryProjectileKey> projectiles_;
    std::array<int32_t, 13> canonical_targets_{};
    std::vector<double> mass_partial_rates_;
    std::vector<double> mass_total_rates_;
    std::vector<SecondaryRateDomainEntry> channel_domains_;
};

// Current domain-masked rate API: no hardcoded registry or endpoint clamp.

// ---- v3 data-driven path (binary version 3 only) ----

// Projectile registry lookup over the uploaded binary-ordered key list
// (layout [z0,a0,z1,a1,...], np entries). No hardcoded isotopes: any
// (Z,A) absent from the list returns -1: its nuclear inelastic channel is
// unavailable. Charged EM transport continues under the em_only policy.
inline int secondary_projectile_lut_index_device(const std::int32_t* keys,
                                                 std::uint32_t num_projectiles,
                                                 int pz, int pa) noexcept {
    if (keys == nullptr) {
        return -1;
    }
    for (std::uint32_t i = 0; i < num_projectiles; ++i) {
        if (keys[2 * i] == pz && keys[2 * i + 1] == pa) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

struct SecondaryMaskedRates {
    float partials[13];
    float total{0.0F};
};

// v3 masked partial computation. The per-channel domain is applied BEFORE
// interpolation: any channel without support, or queried outside its
// [emin, emax], contributes EXACTLY 0 (no boundary-interpolation leak).
// total is the sum of the masked partials, so the hazard can never fire
// where no channel has support. Strict global-grid zero outside
// [grid_emin, grid_emax]; no clamp, no extrapolation. Domain arrays are
// [proj][target] row-major with num_projectiles rows.
inline SecondaryMaskedRates secondary_masked_rates_device(
    const float* sec_partial_rates,
    const float* dom_emin,
    const float* dom_emax,
    const unsigned char* dom_has,
    std::uint32_t num_projectiles,
    int proj_idx,
    std::size_t section_id,
    float energy_mevu,
    float grid_emin,
    float inv_energy_step,
    std::uint32_t num_energies) noexcept {
    SecondaryMaskedRates out;
    for (std::size_t t = 0; t < 13; ++t) {
        out.partials[t] = 0.0F;
    }
    if (sec_partial_rates == nullptr || dom_emin == nullptr || dom_emax == nullptr ||
        dom_has == nullptr || proj_idx < 0 ||
        static_cast<std::uint32_t>(proj_idx) >= num_projectiles || section_id >= 25 ||
        num_energies < 2) {
        return out;
    }
    const float e_max =
        grid_emin + static_cast<float>(num_energies - 1) / inv_energy_step;
    const float e = energy_mevu;
    if (!(e >= grid_emin) || !(e <= e_max)) {
        return out;
    }
    float node_flt = (e - grid_emin) * inv_energy_step;
    auto node_idx = static_cast<int>(node_flt);
    if (node_idx < 0) node_idx = 0;
    if (node_idx >= static_cast<int>(num_energies) - 1) {
        node_idx = static_cast<int>(num_energies) - 2;
    }
    const float frac = node_flt - static_cast<float>(node_idx);

    const std::size_t proj_sec_base =
        (static_cast<std::size_t>(proj_idx) * 25 + section_id) *
        (13 * static_cast<std::size_t>(num_energies));
    const std::size_t dom_base = static_cast<std::size_t>(proj_idx) * 13;
    float sum = 0.0F;
    for (std::size_t t = 0; t < 13; ++t) {
        if (dom_has[dom_base + t] == 0 || e < dom_emin[dom_base + t] ||
            e > dom_emax[dom_base + t]) {
            out.partials[t] = 0.0F;
            continue;
        }
        const std::size_t base = proj_sec_base +
                                 t * static_cast<std::size_t>(num_energies) +
                                 static_cast<std::size_t>(node_idx);
        float v = sec_partial_rates[base] +
                  frac * (sec_partial_rates[base + 1] - sec_partial_rates[base]);
        if (v < 0.0F) v = 0.0F;
        out.partials[t] = v;
        sum += v;
    }
    // Hazard/sampler threshold unity: a total at or below the sampler's
    // all-zero cutoff is exactly zero, so a hazard can never fire where the
    // sampler draws empty at the same energy (float-sliver guard).
    if (!(sum > 1.0e-12F)) {
        for (std::size_t t = 0; t < 13; ++t) {
            out.partials[t] = 0.0F;
        }
        sum = 0.0F;
    }
    out.total = sum;
    return out;
}

// Categorical draw from v3 masked partials. Zero-weight channels are never
// selected; an all-zero row returns invalid target 0.
inline int sample_masked_secondary_target_device(const float (&partials)[13],
                                                 float u01) noexcept {
    constexpr int kTargets[13] = {1, 6, 7, 8, 12, 15, 16, 17, 18, 20, 11, 19, 22};
    float sum = 0.0F;
    for (std::size_t t = 0; t < 13; ++t) {
        sum += partials[t];
    }
    if (sum <= 1.0e-12F) {
        return 0;
    }
    const float u = (u01 < 0.0F ? 0.0F : (u01 >= 1.0F ? 0.9999999F : u01)) * sum;
    float cum = 0.0F;
    int last_positive = -1;
    for (std::size_t t = 0; t < 13; ++t) {
        if (partials[t] > 0.0F) {
            last_positive = static_cast<int>(t);
            cum += partials[t];
            if (u < cum) {
                return kTargets[t];
            }
        }
    }
    return last_positive >= 0 ? kTargets[static_cast<std::size_t>(last_positive)] : 0;
}

}  // namespace carbon

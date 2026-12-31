// SYCL transport helpers for Unified EM and independent beamline/recoil modules. Do not compile this file as a standalone translation unit.
//
// Include context (required):
//   - inside `namespace carbon` (NOT the anonymous namespace)
//   - SYCL headers and carbon/* headers already included by the parent .cpp

// Device dose buffers and atomics use FP32. Host TransportResult remains double.
using DoseAtomicT = float;
using DepthAtomicT = DoseAtomicT;

#ifdef CARBON_ENABLE_LETD
// Both LET estimators score finite charged-particle steps in water/CT.
// Nuclear-vertex and zero-path cutoff deposits have no associated track
// length and are excluded. Upstream Cu/air segments are not scored here.
// Merge additive moments across spots, fields, devices and batches before
// taking the ratio, never average their per-batch LET values.
inline bool let_particle_included(bool proton_source, int z, int a) {
    return !proton_source || (z == 1 && a == 1);
}

inline void score_let_moments(float* numerator, float* denominator,
                              std::size_t voxel, float let_MeV_per_mm,
                              float energy_MeV) {
    using Atomic = sycl::atomic_ref<float, sycl::memory_order::relaxed,
        sycl::memory_scope::device, sycl::access::address_space::global_space>;
    Atomic(numerator[voxel]).fetch_add(energy_MeV * let_MeV_per_mm);
    Atomic(denominator[voxel]).fetch_add(energy_MeV);
}

inline void score_electronic_let(float* numerator, float* denominator,
                                 std::size_t voxel, float stopping_MeV_per_mm,
                                 float true_path_mm) {
    if (numerator == nullptr || !(stopping_MeV_per_mm > 0.0F) ||
        !(true_path_mm > 0.0F)) return;
    const float energy = stopping_MeV_per_mm * true_path_mm;
    score_let_moments(numerator, denominator, voxel, stopping_MeV_per_mm, energy);
}

inline void score_deposition_let(float* numerator, float* denominator,
                                 std::size_t voxel, float deposited_MeV,
                                 float true_path_mm) {
    if (numerator == nullptr || !(deposited_MeV > 0.0F) ||
        !(true_path_mm > 0.0F)) return;
    // Use the sampled loss actually deposited by this step, including any
    // continuous nuclear stopping of extra recoils. Never infer it from S_e.
    const float step_let = deposited_MeV / true_path_mm;
    score_let_moments(numerator, denominator, voxel, step_let, deposited_MeV);
}
#endif

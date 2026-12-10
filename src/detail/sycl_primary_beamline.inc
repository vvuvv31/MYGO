// Shared source, Cu/air transport, and medium-entry handoff.
// Included inside the primary kernel; all step/RNG/ledger operations stay inline.
// kUrbanBeamlinePath describes upstream physics, independent of water/CT downstream.
// Include contract: inside the primary device kernel, before medium transport.
// Advance through slit air/Cu, create Cu child tasks, and preserve the original
// history/seed in the medium-entry record. Cu/air electronic and recoil losses stay in the
// beamline sink; this fragment must not score them into the patient dose grid.
                if constexpr (kPrimaryStage != primary_stage::medium) {
                const bool beamline_resume=kKernelStage == primary_stage::beamline_queued_children && use_beamline_continuation && beamline_resuming;
                // Source draws are stateless functions of the original spot
                // seed/history. Re-evaluating them on resume preserves source
                // identity and incident energy; transport resumes from saved
                // coordinates/energy below and never repeats pre-block air.
                const PrimarySpotBatchEntry* spot = nullptr;
                std::uint64_t rng_history = global_history;
                if constexpr (!kLocalProtonWaterPath) {
                if (primary_spot_count > 0) {
                    std::size_t lower = 0;
                    std::size_t upper = primary_spot_count;
                    while (lower + 1 < upper) {
                        const auto middle = lower + (upper - lower) / 2;
                        if (global_history < primary_spots_device[middle].history_begin) {
                            upper = middle;
                        } else {
                            lower = middle;
                        }
                    }
                    spot = primary_spots_device + lower;
                    rng_history = global_history - spot->history_begin;
                }
                }
                const auto spot_seed = spot != nullptr ? spot->random_seed : random_seed;
                const auto spot_initial_energy_MeV =
                    spot != nullptr ? spot->initial_energy_MeV() : initial_energy_MeV;
                const auto spot_energy_spread =
                    spot != nullptr ? spot->beam_energy_spread() : beam_energy_spread;

                auto energy_MeV = spot_initial_energy_MeV;
                if (spot_energy_spread > 0.0F) {
                    const auto u0 = sycl::fmax(
                        rng::uniform01(spot_seed, rng_history, 0, 40), 1.0e-12F);
                    const auto u1 = rng::uniform01(spot_seed, rng_history, 0, 41);
                    constexpr float two_pi = 6.2831853071795864769F;
                    const auto gauss =
                        sycl::sqrt(-2.0F * sycl::log(u0)) * sycl::cos(two_pi * u1);
                    energy_MeV =
                        spot_initial_energy_MeV * (1.0F + spot_energy_spread * gauss);
                    if (energy_MeV < energy_cutoff_MeV) {
                        energy_MeV = energy_cutoff_MeV;
                    }
                }

                const auto sampled_initial_energy_MeVu = energy_MeV * inverse_mass_number;
                // Store the energy actually transported after source sampling/cutoff.
                // This does not consume RNG or change the source distribution.
                if (!beamline_resume) hist_energy_add_device(hist_energy_ledger_device, kHistSampledIncident, global_history, static_cast<DeviceReal>(energy_MeV));
                auto local_x_mm = 0.0F;
                auto local_y_mm = 0.0F;
                auto local_dx = 0.0F;
                auto local_dy = 0.0F;
                auto local_dz = 1.0F;
                if (enable_flat_source) {
                    local_x_mm = flat_source_half_width_x_mm *
                                 (2.0F * rng::uniform01(spot_seed, rng_history, 0, 34) - 1.0F);
                    local_y_mm = flat_source_half_width_y_mm *
                                 (2.0F * rng::uniform01(spot_seed, rng_history, 0, 35) - 1.0F);
                } else if constexpr (!kLocalProtonWaterPath) if (enable_emittance_source) {
                    const auto u0 = sycl::fmax(
                        rng::uniform01(spot_seed, rng_history, 0, 30), 1.0e-12F);
                    const auto u1 = rng::uniform01(spot_seed, rng_history, 0, 31);
                    const auto u2 = sycl::fmax(
                        rng::uniform01(spot_seed, rng_history, 0, 32), 1.0e-12F);
                    const auto u3 = rng::uniform01(spot_seed, rng_history, 0, 33);
                    constexpr float two_pi = 6.2831853071795864769F;
                    const auto g0 = sycl::sqrt(-2.0F * sycl::log(u0)) * sycl::cos(two_pi * u1);
                    const auto g1 = sycl::sqrt(-2.0F * sycl::log(u0)) * sycl::sin(two_pi * u1);
                    const auto g2 = sycl::sqrt(-2.0F * sycl::log(u2)) * sycl::cos(two_pi * u3);
                    const auto g3 = sycl::sqrt(-2.0F * sycl::log(u2)) * sycl::sin(two_pi * u3);
                    const auto sigma_x = spot != nullptr ? spot->emittance_sigma_x_mm() : emittance_sigma_x_mm;
                    const auto sigma_y = spot != nullptr ? spot->emittance_sigma_y_mm() : emittance_sigma_y_mm;
                    const auto sigma_x_prime =
                        spot != nullptr ? spot->emittance_sigma_x_prime() : emittance_sigma_x_prime;
                    const auto sigma_y_prime =
                        spot != nullptr ? spot->emittance_sigma_y_prime() : emittance_sigma_y_prime;
                    local_x_mm = sigma_x * g0;
                    local_y_mm = sigma_y * g2;
                    const auto rho_x = sycl::clamp(
                        spot != nullptr ? spot->emittance_correlation_x() : emittance_correlation_x,
                        -0.9999F, 0.9999F);
                    const auto rho_y = sycl::clamp(
                        spot != nullptr ? spot->emittance_correlation_y() : emittance_correlation_y,
                        -0.9999F, 0.9999F);
                    const auto x_prime =
                        sigma_x_prime * (rho_x * g0 + sycl::sqrt(1.0F - rho_x * rho_x) * g1);
                    const auto y_prime =
                        sigma_y_prime * (rho_y * g2 + sycl::sqrt(1.0F - rho_y * rho_y) * g3);
                    // Sample angular emittance in the current spot beam frame.
                    auto slope_x = x_prime;
                    auto slope_y = y_prime;

                    const auto inv_norm =
                        sycl::rsqrt(1.0F + slope_x * slope_x + slope_y * slope_y);
                    local_dx = slope_x * inv_norm;
                    local_dy = slope_y * inv_norm;
                    local_dz = inv_norm;
                }

                const auto origin_x = spot != nullptr ? spot->source_origin_x_mm() : source_origin_x_mm;
                const auto origin_y = spot != nullptr ? spot->source_origin_y_mm() : source_origin_y_mm;
                const auto origin_z = spot != nullptr ? spot->source_origin_z_mm() : source_origin_z_mm;
                const auto ux_x = spot != nullptr ? spot->beam_ux_x() : beam_ux_x;
                const auto ux_y = spot != nullptr ? spot->beam_ux_y() : beam_ux_y;
                const auto ux_z = spot != nullptr ? spot->beam_ux_z() : beam_ux_z;
                const auto uy_x = spot != nullptr ? spot->beam_uy_x() : beam_uy_x;
                const auto uy_y = spot != nullptr ? spot->beam_uy_y() : beam_uy_y;
                const auto uy_z = spot != nullptr ? spot->beam_uy_z() : beam_uy_z;
                const auto uz_x = spot != nullptr ? spot->beam_uz_x() : beam_uz_x;
                const auto uz_y = spot != nullptr ? spot->beam_uz_y() : beam_uz_y;
                const auto uz_z = spot != nullptr ? spot->beam_uz_z() : beam_uz_z;

                auto position_x_mm = origin_x + ux_x * local_x_mm + uy_x * local_y_mm;
                auto position_y_mm = origin_y + ux_y * local_x_mm + uy_y * local_y_mm;
                auto position_z_mm = origin_z + ux_z * local_x_mm + uy_z * local_y_mm;
                const auto composed_direction = compose_tps_direction(
                    local_dx, local_dy, local_dz, ux_x, ux_y, ux_z,
                    uy_x, uy_y, uy_z, uz_x, uz_y, uz_z);
                auto direction_x = composed_direction.x;
                auto direction_y = composed_direction.y;
                auto direction_z = composed_direction.z;

                {
                    const auto inv_n = sycl::rsqrt(sycl::fmax(
                        1.0e-20F, direction_x * direction_x + direction_y * direction_y +
                                      direction_z * direction_z));
                    direction_x *= inv_n;
                    direction_y *= inv_n;
                    direction_z *= inv_n;
                }

                if constexpr (!BroadBeam) {
                beamline_frame.to_local(position_x_mm,position_y_mm,position_z_mm,
                                        direction_x,direction_y,direction_z);
                float beamline_air_loss_MeV = 0.0F;
                const auto minibeam_block_entrance_z =
                    minibeam_block_center_z - 0.5F * minibeam_block_thickness;
                const auto minibeam_block_exit_z =
                    minibeam_block_center_z + 0.5F * minibeam_block_thickness;
                UrbanV2TrackState air_urban_state{};
                std::uint64_t air_urban_step = 0;

                bool air_urban_boundary = true;
                auto advance_air = [&](const float boundary_path, const UrbanV2SafetyCtx& safety, const float ceiling) {
                    UrbanV2Material material{};
                    const auto reference = air_urban_device.materials[0];
                    material.loss_context = air_urban_device.at(0, air_urban_projectile, energy_MeV);
                    material.zeff = reference.zeff;
                    material.radlen_mm = reference.radiation_length_mm;
                    material.density_g_per_cm3 = reference.density;
                    material.projectile_z = primary_atomic_number;
                    material.projectile_a = primary_mass_number;
                    material.mass_mev = air_urban_device.species[air_urban_projectile].mass_mev;
                    material.loss_context.beamline_point = beamline_em.at(1,beamline_primary);
                    const auto step = urban_v2_propose_and_sample(
                        Direction3F{direction_x,direction_y,direction_z}, energy_MeV,
                        ceiling, boundary_path, position_x_mm,position_y_mm,position_z_mm,
                        direction_x,direction_y,direction_z,safety,air_urban_boundary,air_urban_state,
                        material,1.0F,spot_seed ^ 0xA17B09D5C628E341ULL,rng_history,air_urban_step++,0U,50);
                    const int reason = step.limit_reason < 0 ? -step.limit_reason : urban_step_field_reason(step);
                    if (reason || step.numeric_guard_tripped || air_urban_step >= 100000U) {
                        urban_record_first_failure(minibeam_event_counts_device,rng_history,
                            air_urban_step,0U,reason ? reason : 104);
                        return false;
                    }
                    position_x_mm += step.final_geom_path_mm*direction_x + step.displacement_mm.x;
                    position_y_mm += step.final_geom_path_mm*direction_y + step.displacement_mm.y;
                    position_z_mm += step.final_geom_path_mm*direction_z + step.displacement_mm.z;
                    direction_x=step.direction.x; direction_y=step.direction.y; direction_z=step.direction.z;
                    air_urban_boundary=step.boundary_crossed;
                    const auto response=material.loss_context.beamline_point;
                    const auto mean=response.mean_loss_with_range(energy_MeV,
                        step.final_true_path_mm,step.current_range_mm);
                    std::uint64_t draw_index=0;
                    // Step-keyed stream (same Philox key as the legacy air draws).
                    const auto air_loss_key=rng::fluctuation_step_key(
                        spot_seed ^ 0xA17B09D5C628E341ULL,rng_history,air_urban_step);
                    auto uniform=[&](){return rng::splitmix_unit24(air_loss_key,draw_index++);};
                    const auto draw=sample_beamline_fluctuation(energy_MeV,primary_rest_mass_MeV,
                        primary_atomic_number,primary_mass_number,mean,step.final_true_path_mm,
                        response,minibeam_copper_enable_energy_straggling,uniform);
                    if(!draw.valid){urban_record_first_failure(minibeam_event_counts_device,
                        rng_history,air_urban_step,0U,107);return false;}
                    auto loss=sycl::fmin(energy_MeV,draw.loss);
                    if (energy_MeV-loss <= energy_cutoff_MeV) loss=energy_MeV;
                    energy_MeV-=loss; beamline_air_loss_MeV+=loss;
                    return true;
                };
                auto advance_air_to_plane = [&](const float target_z) {
                    UrbanV2SafetyCtx safety{}; safety.kind=1;
                    safety.box = UrbanV2BoxCtx{-3000.0F, 3000.0F, -3000.0F, 3000.0F, position_z_mm, target_z, 0.0F, 0.0F, 0.0F, 0.0F};
                    air_urban_boundary=true;
                    while (position_z_mm < target_z-1.0e-6F && direction_z>1.0e-8F && energy_MeV>energy_cutoff_MeV) {
                        const float boundary=(target_z-position_z_mm)/direction_z;
                        safety.box_boundary_path_mm=boundary;
                        if (!advance_air(boundary,safety,1.0e6F)) return false;
                    }
                    return true;
                };
                if(beamline_resume) {
                    const auto& saved=beamline_states[global_history-hist_offset];
                    energy_MeV=saved.energy_MeV;position_x_mm=saved.position_x_mm;position_y_mm=saved.position_y_mm;position_z_mm=saved.position_z_mm;
                    direction_x=saved.direction_x;direction_y=saved.direction_y;direction_z=saved.direction_z;
                    beamline_air_loss_MeV=saved.air_loss_MeV;air_urban_state=saved.air_urban_state;air_urban_step=saved.air_urban_step;
                    air_urban_boundary=saved.air_boundary;
                }
                if (minibeam_air_urban && !beamline_resume) {
                    if (!advance_air_to_plane(minibeam_block_entrance_z)) energy_MeV=0.0F;
                }
                const auto minibeam_hits_copper = enable_minibeam &&
                    minibeam_ray_hits_copper(
                        position_x_mm, position_y_mm, position_z_mm,
                        direction_x, direction_y, direction_z,
                        minibeam_cos, minibeam_sin, minibeam_body,
                        minibeam_block_center_z,
                        minibeam_block_thickness, minibeam_slit_count,
                        minibeam_slit_width, minibeam_slit_pitch,
                        0.5F * minibeam_slit_length,
                        minibeam_slit_thickness, minibeam_slit_offset);

                // Track actual copper contact for the beamline energy ledger.
                auto beamline_ever_in_copper_hist = false;
                float beamline_removed_hist_val = 0.0F;

                if (minibeam_copper_transport && (minibeam_hits_copper || minibeam_air_urban || beamline_resume) &&
                    direction_z > 1.0e-8F) {
                    auto incident_beamline_energy = energy_MeV;
                    auto air_loss_at_block_entry = beamline_air_loss_MeV;
                    const auto block_entrance_z = minibeam_block_entrance_z;
                    const auto block_exit_z = minibeam_block_exit_z;
                    const auto to_entrance =
                        (block_entrance_z - position_z_mm) / direction_z;
                    if (!beamline_resume && to_entrance >= 0.0F) {
                        position_x_mm += to_entrance * direction_x;
                        position_y_mm += to_entrance * direction_y;
                        position_z_mm = block_entrance_z;
                    }
                    float removed_energy = 0.0F;
                    std::uint64_t beamline_step = 0;
                    float copper_nuclear_tau_remaining = 0.0F;
                    bool copper_nuclear_tau_active = false;
                    // Urban v2 fMinimal state (Phase 2/5): persists across the
                    // steps of one Cu traversal; at_boundary marks steps that
                    // start at the block entrance or a material interface.
                    UrbanV2TrackState urban_v2_state{};
                    bool urban_v2_at_boundary = true;
                    bool urban_v2_prev_in_cu = false;
                    UrbanV2GeomCtx urban_v2_geom{};
                    urban_v2_geom.cos_a = minibeam_cos;
                    urban_v2_geom.sin_a = minibeam_sin;
                    urban_v2_geom.body = minibeam_body;
                    urban_v2_geom.slit_count = minibeam_slit_count;
                    urban_v2_geom.slit_width_mm = minibeam_slit_width;
                    urban_v2_geom.slit_pitch_mm = minibeam_slit_pitch;
                    urban_v2_geom.slit_half_len_mm = 0.5F * minibeam_slit_length;
                    urban_v2_geom.slit_offset_mm = minibeam_slit_offset;
                    urban_v2_geom.block_entrance_z_mm = minibeam_block_entrance_z;
                    urban_v2_geom.block_exit_z_mm = minibeam_block_exit_z;
                    UrbanLossContext copper_loss_context{};
                    const int cu_urban_material = urban_device.material(-2, minibeam_copper_density);
                    const int cu_urban_ion = urban_device.projectile(primary_atomic_number, primary_mass_number);
                    const auto cu_beamline_point = beamline_em.at(0, beamline_primary);
                    // (touch accumulators live at history scope:
                    // beamline_ever_in_copper_hist / beamline_cu_true_path_hist_mm)
                    if(beamline_resume) {
                        const auto& saved=beamline_states[global_history-hist_offset];
                        beamline_ever_in_copper_hist=saved.ever_in_copper;
                        incident_beamline_energy=saved.incident_energy_MeV;air_loss_at_block_entry=saved.air_loss_at_entry_MeV;removed_energy=saved.removed_energy_MeV;
                        beamline_step=saved.beamline_step;copper_nuclear_tau_remaining=saved.nuclear_tau_remaining;copper_nuclear_tau_active=saved.nuclear_tau_active;
                        urban_v2_state=saved.copper_urban_state;urban_v2_at_boundary=saved.copper_boundary;urban_v2_prev_in_cu=saved.previous_in_copper;
                    }
                    unsigned beamline_segment_iterations=0;
                    constexpr std::uint64_t maximum_beamline_steps = 100000;
                    while (energy_MeV > energy_cutoff_MeV &&
                           direction_z > 1.0e-8F &&
                           position_z_mm < block_exit_z - 1.0e-6F &&
                           beamline_step < maximum_beamline_steps) {

                        if constexpr(kKernelStage == primary_stage::beamline_queued_children) {
                            if(use_beamline_continuation && beamline_segment_iterations++>=beamline_segment_steps) {
                                const auto slot=static_cast<std::uint32_t>(global_history-hist_offset);
                                auto& saved=beamline_states[slot];
                                saved.energy_MeV=energy_MeV;saved.position_x_mm=position_x_mm;saved.position_y_mm=position_y_mm;saved.position_z_mm=position_z_mm;
                                saved.direction_x=direction_x;saved.direction_y=direction_y;saved.direction_z=direction_z;
                                saved.air_loss_MeV=beamline_air_loss_MeV;saved.air_urban_state=air_urban_state;saved.air_urban_step=air_urban_step;
                                saved.air_boundary=air_urban_boundary;saved.ever_in_copper=beamline_ever_in_copper_hist;
                                saved.incident_energy_MeV=incident_beamline_energy;saved.air_loss_at_entry_MeV=air_loss_at_block_entry;saved.removed_energy_MeV=removed_energy;
                                saved.beamline_step=beamline_step;saved.nuclear_tau_remaining=copper_nuclear_tau_remaining;saved.nuclear_tau_active=copper_nuclear_tau_active;
                                saved.copper_urban_state=urban_v2_state;saved.copper_boundary=urban_v2_at_boundary;saved.previous_in_copper=urban_v2_prev_in_cu;
                                const auto cu=minibeam_point_in_copper(position_x_mm+1.0e-5F*direction_x,position_y_mm+1.0e-5F*direction_y,
                                    minibeam_cos,minibeam_sin,minibeam_body,minibeam_slit_count,minibeam_slit_width,
                                    minibeam_slit_pitch,0.5F*minibeam_slit_length,minibeam_slit_offset);
                                const auto energy=sycl::min(15U,static_cast<unsigned>(sycl::fmax(0.F,energy_MeV)/continuation_max_energy*16));
                                saved.order_bucket=(cu?16:0)+energy;
                                const auto rank=atomic_add_relaxed<std::uint32_t>(*beamline_resume_count, 1U);
                                if(rank<chunk_count)beamline_resume_output[rank]=slot;
                                return;
                            }
                        }
                        // Limit the transported path, not only its axial
                        // projection. This keeps the Poisson tail truncation
                        // and every material interaction bounded for oblique
                        // slit-edge tracks.
                        const bool starts_in_copper = minibeam_point_in_copper(
                            position_x_mm+1.0e-5F*direction_x,position_y_mm+1.0e-5F*direction_y,
                            minibeam_cos,minibeam_sin,minibeam_body,minibeam_slit_count,
                            minibeam_slit_width,minibeam_slit_pitch,0.5F*minibeam_slit_length,minibeam_slit_offset);
                        const auto nominal_path_step = sycl::fmin(
                            minibeam_air_urban && !starts_in_copper ? 1.0e6F : minibeam_copper_max_step,
                            (block_exit_z - position_z_mm) / direction_z);
                        const auto path_step = minibeam_air_urban
                            ? minibeam_path_to_surface_interval(
                                  position_x_mm,position_y_mm,direction_x,direction_y,
                                  minibeam_cos,minibeam_sin,minibeam_body,minibeam_slit_count,
                                  minibeam_slit_width,minibeam_slit_pitch,0.5F*minibeam_slit_length,
                                  minibeam_slit_offset,nominal_path_step)
                            : minibeam_copper_exact_material_boundaries
                            ? minibeam_path_to_material_boundary(
                                  position_x_mm, position_y_mm, direction_x,
                                  direction_y, minibeam_cos, minibeam_sin,
                                  minibeam_body, minibeam_slit_count,
                                  minibeam_slit_width, minibeam_slit_pitch,
                                  0.5F * minibeam_slit_length,
                                  minibeam_slit_offset, nominal_path_step)
                            : nominal_path_step;
                        const auto midpoint_x =
                            position_x_mm + 0.5F * path_step * direction_x;
                        const auto midpoint_y =
                            position_y_mm + 0.5F * path_step * direction_y;
                        const auto in_copper = minibeam_point_in_copper(
                            midpoint_x, midpoint_y, minibeam_cos, minibeam_sin,
                            minibeam_body,
                            minibeam_slit_count, minibeam_slit_width,
                            minibeam_slit_pitch, 0.5F * minibeam_slit_length,
                            minibeam_slit_offset);
                        if (!in_copper) {
                            UrbanV2SafetyCtx safety{};safety.kind=0;safety.cu=urban_v2_geom;
                            air_urban_boundary=air_urban_boundary||urban_v2_prev_in_cu;
                            if(!advance_air(path_step,safety,air_slit_max_step))break;
                            ++beamline_step;urban_v2_prev_in_cu=false;continue;
                        }
                        if (minibeam_air_urban) { air_urban_boundary=true; beamline_ever_in_copper_hist=true; }

                        const auto energy_u = energy_MeV * inverse_mass_number;
                        copper_loss_context = urban_device.at(cu_urban_material, cu_urban_ion, energy_MeV);
                        copper_loss_context.beamline_point = cu_beamline_point;
                        const auto rate_elastic_index = minibeam_elastic_nearest_bracketed(
                            minibeam_copper_elastic_device,
                            minibeam_copper_elastic_count, energy_u,
                            minibeam_copper_elastic_brackets_device,
                            minibeam_copper_elastic_bracket_bins,
                            minibeam_copper_elastic_bracket_first_energy,
                            minibeam_copper_elastic_bracket_inverse_width);
                        const auto rate_elastic = minibeam_copper_enable_elastic
                            ? minibeam_copper_elastic_device[
                                  rate_elastic_index].macroscopic_rate_per_mm
                            : 0.0F;
                        const auto rate_inelastic = (minibeam_copper_enable_inelastic &&
                                                     energy_u >= minibeam_copper_primary_min_energy_u)
                            ? minibeam_linear_table(
                                  minibeam_copper_xs_energies_device,
                                  minibeam_copper_xs_values_device,
                                  minibeam_copper_xs_count, energy_u)
                            : 0.0F;
                        const auto rate_total = rate_elastic + rate_inelastic;
                        if (rate_total > 0.0F && !copper_nuclear_tau_active) {
                            // FP32 midpoint conversion can round the largest
                            // 24-bit draw to 1.0. Keep the exponential variate
                            // strictly positive; all other draws are unchanged.
                            const auto optical_uniform = sycl::fmin(
                                0x1.fffffep-1F, sycl::fmax(
                                    1.0e-7F, rng::uniform01(
                                        spot_seed, rng_history, beamline_step, 60)));
                            copper_nuclear_tau_remaining = -sycl::log(optical_uniform);
                            copper_nuclear_tau_active = true;
                        }
                        auto collision_in_step = rate_total > 0.0F &&
                            copper_nuclear_tau_active &&
                            copper_nuclear_tau_remaining <= rate_total * path_step;
                        const auto transport_path = collision_in_step
                            ? copper_nuclear_tau_remaining / rate_total
                            : path_step;
                        const Direction3F pre_scatter_direction{
                            direction_x, direction_y, direction_z};
                        auto correlated_scattering = CorrelatedScatteringStep{
                            pre_scatter_direction, Direction3F{0.0F, 0.0F, 0.0F}};
                        if (minibeam_copper_enable_mcs &&
                            energy_MeV > energy_cutoff_MeV) {
                            {
                                // Re-entry after air also starts at a
                                // geometry boundary (reference stepStatus).
                                urban_v2_at_boundary = urban_v2_at_boundary ||
                                    !urban_v2_prev_in_cu;
                                // Phase 5: external TRUE candidate (user
                                // ceiling) -> fMinimal limit -> true->geom ->
                                // geometry truncation -> final true -> scatter.
                                // boundary_path_mm is the geometry-reachable
                                // length (exact material boundaries honored).
                                // currentRange comes from the packaged loss context.
                                // copper_loss_context already prepared at current energy_MeV above.
                                correlated_scattering =
                                    copper_urban_v2_propose_and_sample(
                                        pre_scatter_direction, energy_MeV,
                                        primary_atomic_number, primary_mass_number,
                                        (kUrbanBeamlinePath || global_urban) && rate_total > 0.0F
                                            ? sycl::fmin(minibeam_copper_max_step,
                                                copper_nuclear_tau_remaining / rate_total)
                                            : minibeam_copper_max_step,
                                        (kUrbanBeamlinePath || global_urban) ? path_step : transport_path,
                                        position_x_mm, position_y_mm,
                                        position_z_mm, direction_x, direction_y,
                                        direction_z, urban_v2_geom,
                                        urban_v2_at_boundary, urban_v2_state,
                                        copper_loss_context,
                                        minibeam_copper_density,
                                        minibeam_copper_radiation_length,
                                        minibeam_copper_mcs_scale, spot_seed,
                                        rng_history, beamline_step, 0U, 50, primary_copper_scattering_mass_MeV);
                                urban_v2_at_boundary =
                                    correlated_scattering.boundary_crossed;
                                urban_v2_prev_in_cu = true;
                            }
                        }
                        // R4: explicit step proposal/finalization contract for
                        // Update the Urban v2 track state.
                        // Geometry consumes final g; loss/fluctuation and the
                        // reaction path below consume final t.  No post-hoc
                        // t/g rescaling of the ledger.
                        const auto urban_v2_proposal =
                            correlated_scattering.proposal_valid;
                        // An invalid Urban proposal must fail the
                        // run and stop this history (flag + record; the host
                        // throws). The old code advanced the full path
                        // unscattered; a failed proposal must never continue
                        // as normal transport. Field contract reasons 1-5,8
                        // (no segment loop here: single advance, so no
                        // progress reasons; overshoot is structural).
                        {
                            const int cu_reason = correlated_scattering.limit_reason < 0
                                ? -correlated_scattering.limit_reason
                                : urban_step_field_reason(correlated_scattering);
                            if (correlated_scattering.numeric_guard_tripped &&
                                minibeam_event_counts_device != nullptr) {
                                urban_record_guard_evidence(
                                    minibeam_event_counts_device, 1ULL,
                                    energy_MeV,
                                    correlated_scattering
                                        .proposed_true_path_mm,
                                    correlated_scattering
                                        .final_geom_path_mm);
                                atomic_add_relaxed<std::uint64_t>(minibeam_event_counts_device [minibeam_urban_numeric_guard_slot], 1U);
                            }
                            if (cu_reason != 0) {
                                urban_record_first_failure(
                                    minibeam_event_counts_device, rng_history,
                                    beamline_step, 0U, cu_reason);
                                break;
                            }
                        }
                        // (fatal++ is done inside urban_record_first_failure.)
                        const auto geom_advance_mm = urban_v2_proposal
                            ? correlated_scattering.final_geom_path_mm
                            : transport_path;
                        const auto true_loss_path_mm = urban_v2_proposal
                            ? correlated_scattering.final_true_path_mm
                            : transport_path;
                        if ((kUrbanBeamlinePath || global_urban) && urban_v2_proposal) {
                            // Compete on the accepted TRUE path. Geometry/MSC
                            // can shorten a nuclear candidate, never advance it.
                            collision_in_step = rate_total > 0.0F &&
                                copper_nuclear_tau_active &&
                                true_loss_path_mm >= copper_nuclear_tau_remaining / rate_total;
                        }
                        position_x_mm += geom_advance_mm * direction_x +
                            correlated_scattering.displacement_mm.x;
                        position_y_mm += geom_advance_mm * direction_y +
                            correlated_scattering.displacement_mm.y;
                        position_z_mm += geom_advance_mm * direction_z +
                            correlated_scattering.displacement_mm.z;
                        const auto response=copper_loss_context.beamline_point;
                        const auto range=urban_v2_proposal ? correlated_scattering.current_range_mm :
                            response.range(energy_MeV);
                        if(true_loss_path_mm>=range){removed_energy+=energy_MeV;energy_MeV=0;break;}
                        const auto mean_loss=response.mean_loss_with_range(
                            energy_MeV,true_loss_path_mm,range);
                        std::uint64_t draw_index=0;
                        // Step-keyed stream (same Philox key as copper_loss_u32).
                        const auto copper_loss_key=rng::fluctuation_step_key(
                            spot_seed ^ 0xC05F9D7A6B3E2149ULL,rng_history,beamline_step);
                        auto uniform=[&](){return rng::splitmix_unit24(copper_loss_key,draw_index++);};
                        const auto draw=sample_beamline_fluctuation<
                            std::is_same_v<Pipeline,pipelines::ProtonMinibeam>>(
                            energy_MeV,primary_rest_mass_MeV,primary_atomic_number,primary_mass_number,
                            mean_loss,true_loss_path_mm,response,minibeam_copper_enable_energy_straggling,uniform);
                        atomic_add_relaxed<std::uint64_t>(minibeam_event_counts_device[draw.valid?copper_proton_primary_loss_slot:copper_proton_loss_failure_slot], 1U);
                        if(!draw.valid)break;
                        const auto proposed_loss=draw.loss;
                        if (proposed_loss >=
                            energy_MeV - energy_cutoff_MeV) {
                            removed_energy += energy_MeV;
                            energy_MeV = 0.0F;
                            break;
                        }
                        const auto loss = proposed_loss;
                        energy_MeV -= loss;
                        removed_energy += loss;
                        if (rate_total > 0.0F && copper_nuclear_tau_active) {
                            copper_nuclear_tau_remaining = (kUrbanBeamlinePath || global_urban)
                                ? sycl::fmax(0.0F,
                                    copper_nuclear_tau_remaining / rate_total - true_loss_path_mm) * rate_total
                                : sycl::fmax(0.0F, copper_nuclear_tau_remaining -
                                    rate_total * true_loss_path_mm);
                        }
                        if (in_copper) {
                            beamline_ever_in_copper_hist = true;

                        }
                        if (minibeam_copper_enable_mcs) {
                            direction_x = correlated_scattering.direction.x;
                            direction_y = correlated_scattering.direction.y;
                            direction_z = correlated_scattering.direction.z;
                        }
                        // Post-loss rates are used only to select a real nuclear candidate.
                        if (collision_in_step) {
                            const auto collision_energy_u = energy_MeV * inverse_mass_number;
                            const auto elastic_index = minibeam_elastic_nearest(
                                minibeam_copper_elastic_device,
                                minibeam_copper_elastic_count, collision_energy_u);
                            const auto elastic_rate = minibeam_copper_enable_elastic
                                ? minibeam_copper_elastic_device[
                                      elastic_index].macroscopic_rate_per_mm
                                : 0.0F;
                            const auto inelastic_rate = (minibeam_copper_enable_inelastic &&
                                                         collision_energy_u >= minibeam_copper_primary_min_energy_u)
                                ? minibeam_linear_table(
                                      minibeam_copper_xs_energies_device,
                                      minibeam_copper_xs_values_device,
                                      minibeam_copper_xs_count, collision_energy_u)
                                : 0.0F;
                            const auto total_nuclear_rate = elastic_rate + inelastic_rate;
                            if (total_nuclear_rate > 0.0F) {
                                copper_nuclear_tau_active = false;
                                const auto choose = rng::uniform01(
                                    spot_seed, rng_history, beamline_step, 61) *
                                    total_nuclear_rate;
                                if (choose < elastic_rate) {

                                    const auto sample_index = minibeam_elastic_local_sample(
                                        minibeam_copper_elastic_device,
                                        minibeam_copper_elastic_count, collision_energy_u,
                                        rng::uniform01(spot_seed, rng_history,
                                                       beamline_step, 63));
                                    const auto& sample = minibeam_copper_elastic_device[
                                        sample_index];
                                    const auto outcome = elastic_two_body<DeviceReal>(
                                        energy_MeV, direction_x, direction_y, direction_z,
                                        DeviceReal(1) - DeviceReal(2) * sample.transfer_fraction,
                                        rng::uniform01(spot_seed, rng_history,
                                                       beamline_step, 62),
                                        primary_rest_mass_MeV, sample.target_mass_MeV);
                                    removed_energy += outcome.recoil_ke_MeV;
                                    energy_MeV = outcome.projectile_ke_MeV;
                                    direction_x = outcome.proj_dir_x;
                                    direction_y = outcome.proj_dir_y;
                                    direction_z = outcome.proj_dir_z;
                                } else {

                                    atomic_add_relaxed<std::uint64_t>(minibeam_event_counts_device[0], 1U);
                                    const auto lookup = cinel03_lookup_event_device(
                                        minibeam_copper_nodes_device,
                                        minibeam_copper_node_count,
                                        minibeam_copper_offsets_device,
                                        minibeam_copper_indices_device,
                                        minibeam_copper_event_count,
                                        primary_atomic_number, primary_mass_number,
                                        29, collision_energy_u,
                                        rng::uniform01(spot_seed, rng_history,
                                                       beamline_step, 63),
                                        rng::uniform01(spot_seed, rng_history,
                                                       beamline_step, 64));
                                    if (lookup.status != Cinel03LookupStatus::Hit) {
                                        atomic_add_relaxed<std::uint64_t>(minibeam_event_counts_device[copper_primary_lookup_failure_slot], 1U);
                                    }
                                    float queued_energy = 0.0F;
                                    if (lookup.status == Cinel03LookupStatus::Hit) {
                                        const auto& event = minibeam_copper_interactions_device[
                                            lookup.event_index];
                                        atomic_add_relaxed<std::uint64_t>(minibeam_event_counts_device[1], event.direct_product_count);
                                        const auto phi = 6.2831853071795864769F *
                                            rng::uniform01(spot_seed, rng_history,
                                                           beamline_step, 65);
                                        const auto event_cos = sycl::cos(phi);
                                        const auto event_sin = sycl::sin(phi);
                                        for (std::uint32_t product_index = 0;
                                             product_index < event.direct_product_count;
                                             ++product_index) {
                                            const auto flat_index =
                                                event.product_offset + product_index;
                                            if (flat_index >= minibeam_copper_product_count) break;
                                            const auto& product =
                                                minibeam_copper_products_device[flat_index];
                                            if ((product.role != 0 && product.role != 1) ||
                                                product.z <= 0 || product.a <= 0 ||
                                                product.kinetic_energy_MeV <= energy_cutoff_MeV) {
                                                continue;
                                            }
                                            if constexpr (kQueueCopperChildren) {
                                                const auto slot=atomic_add_relaxed<std::uint32_t>(copper_primary_child_counts[0], 1U);
                                                if(slot<copper_primary_child_capacity) {
                                                    copper_primary_child_tasks[slot]={global_history,rng_history,spot_seed,beamline_step,
                                                        flat_index,product_index,position_x_mm,position_y_mm,position_z_mm,
                                                        direction_x,direction_y,direction_z,event_cos,event_sin};
                                                }
                                            } else {
                                                constexpr bool kChildContinuation=false;
                                                constexpr bool child_resuming=false;
                                                constexpr unsigned child_segment_steps=100000U;
                                                CopperChildContinuation* child_state=nullptr;
                                                std::uint32_t* child_count=nullptr;
                                                std::uint32_t* child_output=nullptr;
                                                std::uint32_t* child_histogram=nullptr;
                                                constexpr std::uint32_t slot=0;
#include "detail/sycl_copper_primary_child.inc"
                                            }
                                        }
                                    }
                                    removed_energy = sycl::fmax(
                                        removed_energy,
                                        incident_beamline_energy - queued_energy -
                                        (beamline_air_loss_MeV-air_loss_at_block_entry));
                                    energy_MeV = 0.0F;
                                    break;
                                }
                            }
                        }
                        ++beamline_step;
                    }
                    if (energy_MeV > 0.0F) {
                        removed_energy = sycl::fmax(
                            0.0F, incident_beamline_energy - energy_MeV -
                            (beamline_air_loss_MeV-air_loss_at_block_entry));
                    }
                    beamline_removed_hist_val =
                        minibeam_air_urban && !beamline_ever_in_copper_hist ? 0.0F :
                        sycl::fmax(0.0F, removed_energy);
                    hist_energy_add_device(hist_energy_ledger_device, kHistBeamlineRemoved,
                        global_history, static_cast<DeviceReal>(beamline_removed_hist_val));
                }

                if (minibeam_air_urban && energy_MeV>energy_cutoff_MeV) {
                    if (!advance_air_to_plane(0.0F)) energy_MeV=0.0F;
                }
                if (enable_minibeam) {
                    hist_energy_add_device(hist_energy_ledger_device, kHistBeamlineAirLoss,
                        global_history, static_cast<DeviceReal>(beamline_air_loss_MeV));
                    if (beamline_removed_hist_val > 0.0F)
                        hist_count_add_device(hist_count_ledger_device, kHistMinibeamCopperTouched, global_history, 1U);
                    if (energy_MeV > energy_cutoff_MeV) {
                        const DeviceReal ed = static_cast<DeviceReal>(energy_MeV);
                        hist_count_add_device(hist_count_ledger_device, kHistMinibeamPrimarySurvivors, global_history, 1U);
                        hist_energy_add_device(hist_energy_ledger_device, kHistMinibeamEnergySum, global_history, ed);
                        hist_energy_add_device(hist_energy_ledger_device, kHistMinibeamEnergySqSum, global_history, ed * ed);
                        if (beamline_removed_hist_val == 0.0F) {
                            hist_count_add_device(hist_count_ledger_device, kHistMinibeamDirectSurvivors, global_history, 1U);
                            hist_energy_add_device(hist_energy_ledger_device, kHistMinibeamDirectEnergy, global_history, ed);
                        } else {
                            hist_energy_add_device(hist_energy_ledger_device, kHistMinibeamTouchedEnergy, global_history, ed);
                            const auto hbin = sycl::min<std::uint32_t>(
                                static_cast<std::uint32_t>(ed / DeviceReal(200)),
                                static_cast<std::uint32_t>(MinibeamDiagnostics::touched_energy_bin_count - 1));
                            hist_count_add_device(hist_count_ledger_device,
                                static_cast<std::uint32_t>(kHistMinibeamTouchedHistBase) + hbin, global_history, 1U);
                        }
                    }
                }

                beamline_frame.to_patient(position_x_mm,position_y_mm,position_z_mm,
                                          direction_x,direction_y,direction_z);
                } // if constexpr (!BroadBeam)
                if constexpr (!kLocalProtonWaterPath) {
                if (enable_tps_source) {
                    auto t_enter = 0.0F;
                    auto t_exit = 1.0e30F;
                    auto hit = true;
                    auto intersect_slab = [&](const float position, const float direction,
                                              const float lower, const float upper) {
                        if (sycl::fabs(direction) < 1.0e-8F) {
                            if (position < lower || position >= upper) {
                                hit = false;
                            }
                            return;
                        }
                        auto first = (lower - position) / direction;
                        auto second = (upper - position) / direction;
                        if (first > second) {
                            const auto temporary = first;
                            first = second;
                            second = temporary;
                        }
                        t_enter = sycl::fmax(t_enter, first);
                        t_exit = sycl::fmin(t_exit, second);
                        if (t_exit < t_enter) {
                            hit = false;
                        }
                    };
                    if ((kUniformWaterPrimaryPath || global_urban) && !enable_ct_grid) {
                        // A scoring strip is a region inside the physical water box,
                        // not a transport entrance. Intersect the physical box so
                        // water loss and scattering precede any later ROI entry.
                        intersect_slab(position_x_mm, direction_x,
                                       -urban_water_half_width_mm, urban_water_half_width_mm);
                        intersect_slab(position_y_mm, direction_y,
                                       -urban_water_half_width_mm, urban_water_half_width_mm);
                    } else if (enable_voxel_scoring) {
                        intersect_slab(position_x_mm, direction_x, voxel_min_x_mm, voxel_max_x_mm);
                        intersect_slab(position_y_mm, direction_y, voxel_min_y_mm, voxel_max_y_mm);
                    }
                    intersect_slab(position_z_mm, direction_z, 0.0F, phantom_length_mm);
                    if (hit && t_exit >= t_enter) {
                        const auto entry = t_enter + 1.0e-4F;
                        position_x_mm += entry * direction_x;
                        position_y_mm += entry * direction_y;
                        position_z_mm += entry * direction_z;
                    }
                } else {
                    if (position_z_mm < 0.0F && sycl::fabs(direction_z) > 1.0e-8F) {
                        const auto t_plane = -position_z_mm / direction_z;
                        position_x_mm += t_plane * direction_x;
                        position_y_mm += t_plane * direction_y;
                        position_z_mm = 0.0F;
                    }
                }
                } else {
                    if (position_z_mm < 0.0F && sycl::fabs(direction_z) > 1.0e-8F) {
                        const auto t_plane = -position_z_mm / direction_z;
                        position_x_mm += t_plane * direction_x;
                        position_y_mm += t_plane * direction_y;
                        position_z_mm = 0.0F;
                    }
                }

                entry = {rng_history, spot_seed, global_history, spot_initial_energy_MeV, energy_MeV, sampled_initial_energy_MeVu, position_x_mm, position_y_mm, position_z_mm, direction_x, direction_y, direction_z};

                }

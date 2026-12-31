// Include contract: last phase inside transport_pipeline<Pipeline>.
// Read device scores/counters after transport completion, widen FP32 scores to
// host results, and reject failed coverage/completion/overflow audits. Scores
// remain deposited energy in MeV here; io.cpp converts voxel energy to Gy.
    runtime_steps.finish();
    RuntimeScope runtime_post("transport_readback_and_host_finalize");
    // Issue all unconditional device->host readbacks asynchronously, then fence once.
    const auto copy_vec = [&]<class T>(const T* src, std::size_t count) {
        std::vector<T> dst;
        if (src != nullptr && count > 0) {
            dst.resize(count);
            queue.copy(src, dst.data(), count);
        }
        return dst;
    };
    const auto copy_into = [&](const auto* src, auto& dst) {
        if (src != nullptr) queue.copy(src, dst.data(), dst.size());
    };

    auto dose_device_host = copy_vec(dose_device, number_of_bins);
    copy_into(voxel_dose_device, voxel_dose_device_host);
    auto in_fov_device_host = enable_voxel_scoring ? copy_vec(in_fov_dose_device, number_of_bins) : std::vector<DepthAtomicT>{};
    auto let_numerator_host = copy_vec(let_numerator_device, number_of_voxels);
    auto let_denominator_host = copy_vec(let_denominator_device, number_of_voxels);

    std::array<std::uint32_t, 12> elastic_counts_host{};
    std::array<float, 3> elastic_energy_host{};
    if (use_all_elastic) {
        copy_into(elastic_audit, elastic_counts_host);
        copy_into(elastic_energy, elastic_energy_host);
    }

    std::array<DeviceReal, kHistEnergySlotCount * kHistoryEnergyShards> hist_energy_host{};
    std::array<DeviceCounterT, kHistCountSlotCount * kHistoryLedgerShards> hist_count_host{};
    copy_into(hist_energy_ledger_device, hist_energy_host);
    copy_into(hist_count_ledger_device, hist_count_host);

    std::array<std::uint64_t, minibeam_event_counter_count> minibeam_event_counts_host{};
    copy_into(minibeam_event_counts_device, minibeam_event_counts_host);
    std::vector<std::uint64_t> minibeam_fragment_miss_joint_counts_host;
    std::vector<std::uint64_t> minibeam_fragment_miss_joint_energy_host;
    std::vector<std::uint64_t> minibeam_fragment_miss_joint_depth_host;
    std::vector<std::uint64_t> minibeam_fragment_miss_joint_remaining_host;

    auto urban_counts_host = uses_urban_package ? copy_vec(urban_step_counts, 2 * urban_species_host.size()) : std::vector<std::uint64_t>{};

    std::array<DeviceCounterT, kUnifiedEmAuditCounters * kUnifiedEmAuditShards> shard_audit{};
    copy_into(unified_audit, shard_audit);
    std::array<float, kUnifiedEmAuditShards> shard_audit_loss_mev{};
    if (unified_audit_loss_mev != nullptr) copy_into(unified_audit_loss_mev, shard_audit_loss_mev);

    DeviceCounterT schneider_inelastic_host = 0;
    if (schneider_inelastic_device != nullptr) queue.copy(schneider_inelastic_device, &schneider_inelastic_host, 1);
    std::array<DeviceCounterT, primary_terminal::count> terminal_counts_host{};
    copy_into(primary_terminal_counts_device, terminal_counts_host);

    std::array<float, kIonSpeciesEnergySlots> ion_species_energy_host{};
    std::array<DeviceCounterT, kIonSpeciesTerminalSlots> ion_species_terminal_host{};
    copy_into(ion_species_energy_device, ion_species_energy_host);
    copy_into(ion_species_terminal_device, ion_species_terminal_host);

    std::array<DeviceCounterT, kSchneiderDiagSlots> schneider_diag_host{};
    static_assert(kSchneiderDiagSlots == static_cast<std::size_t>(SchneiderDiagSlot::Count),
                  "Schneider host mirror must match the device schema");
    std::array<float, 12> schneider_float_host{};
    static_assert(12 == static_cast<std::size_t>(SchneiderFloatSlot::Count),
                  "Schneider float mirror must match the device schema");
    std::array<float, 3> schneider_sub_energy_host{};
    copy_into(schneider_diag_device, schneider_diag_host);
    copy_into(schneider_float_device, schneider_float_host);
    if (schneider_sub_energy_device != nullptr) copy_into(schneider_sub_energy_device, schneider_sub_energy_host);
    std::array<std::uint32_t, 2> schneider_miss_counts_host{0, 0};
    std::array<std::uint32_t, 2> schneider_track_counts_host{0, 0};
    copy_into(schneider_miss_count_device, schneider_miss_counts_host);
    copy_into(schneider_track_count_device, schneider_track_counts_host);
    uint32_t overflow_count_host = 0;
    float overflow_energy_host = 0.0F;
    if (secondary_overflow_count_device != nullptr) {
        queue.copy(secondary_overflow_count_device, &overflow_count_host, 1);
        queue.copy(secondary_overflow_energy_device, &overflow_energy_host, 1);
    }

    // Single synchronization fence for all readbacks above.
    queue.wait_and_throw();

    std::vector<double> dose_host(number_of_bins);
    std::transform(dose_device_host.begin(), dose_device_host.end(), dose_host.begin(),
                   [](DoseAtomicT val) { return static_cast<double>(val); });

    // voxel_dose_device_host is already float (DoseAtomicT); move directly to result.

    std::vector<double> in_fov_dose_host;
    if (enable_voxel_scoring && in_fov_dose_device != nullptr) {
        in_fov_dose_host.resize(number_of_bins);
        std::transform(in_fov_device_host.begin(), in_fov_device_host.end(),
                       in_fov_dose_host.begin(),
                       [](DoseAtomicT val) { return static_cast<double>(val); });
    }

    if (use_all_elastic) {
        const auto& counts = elastic_counts_host;
        std::cout << "[all-ion-elastic] primary=" << counts[0] << " secondary=" << counts[1]
                  << " bad_queries=" << counts[2] << " unsupported_recoils=" << counts[3] << '\n';
        std::cout << "[elastic-failure-sites] primary_rate=" << counts[4] << " primary_draw=" << counts[5]
                  << " recoil_stopping=" << counts[6] << " secondary_rate=" << counts[7]
                  << " secondary_draw=" << counts[8] << " null_post_em=" << counts[9] << '\n';
        if (counts[2] || counts[3])
            throw std::runtime_error("All-ion elastic coverage failure: missing bank query or recoil transport; dose rejected");
    }

    if (minibeam_event_counts_device != nullptr) {
        if (minibeam_event_counts_host[copper_primary_lookup_failure_slot])
            throw std::runtime_error("Cu primary final-state lookup/coverage failure; reject partial dose");
        std::cout << (primary_atomic_number == 1 && primary_mass_number == 1
                         ? "COPPER_PROTON_LOSS_QUALITY failures=" : "COPPER_ION_LOSS_QUALITY failures=")
                  << minibeam_event_counts_host[copper_proton_loss_failure_slot]
                  << " primary=" << minibeam_event_counts_host[copper_proton_primary_loss_slot]
                  << " fragment=" << minibeam_event_counts_host[copper_proton_fragment_loss_slot] << '\n';
        if (minibeam_event_counts_host[copper_proton_loss_failure_slot])
            throw std::runtime_error("Invalid copper ion fluctuation draw: reject partial dose");

        if (copper_native_fragment_transport) {
            const auto* iso =
                minibeam_event_counts_host.data() + copper_fragment_isotope_fallback_slot;
            if (iso[0] > 0) {
                std::cout << "COPPER_ION_ISOTOPE_FALLBACK lookups=" << iso[0]
                    << " first_Z=" << iso[1]
                    << " first_A=" << iso[2]
                    << " mapped_A=" << iso[3] << '\n';
            }
            std::cout << "COPPER_ION_TRANSPORT_QUALITY failures="
                << minibeam_event_counts_host[copper_ion_transport_failure_slot]
                << " fragment_urban=" << minibeam_event_counts_host[copper_fragment_urban_slot]
                << " fragment_elastic=" << minibeam_event_counts_host[copper_fragment_elastic_slot]
                << " post_loss_null=" << minibeam_event_counts_host[copper_fragment_post_loss_null_slot] << '\n';
            if (minibeam_event_counts_host[copper_ion_transport_failure_slot]) {
                const auto* failure =
                    minibeam_event_counts_host.data() + copper_ion_first_failure_slot;
                const auto decode_fp32 = [](std::uint64_t bits) {
                    const auto word = static_cast<std::uint32_t>(bits);
                    float value;
                    std::memcpy(&value, &word, sizeof(value));
                    return value;
                };
                std::cout << "COPPER_ION_FIRST_FAILURE reason="
                    << failure[copper_failure_field::reason]
                    << " Z=" << failure[copper_failure_field::atomic_number]
                    << " A=" << failure[copper_failure_field::mass_number]
                    << " energy=" << decode_fp32(failure[copper_failure_field::energy])
                    << " step=" << failure[copper_failure_field::step]
                    << " path=" << decode_fp32(failure[copper_failure_field::path])
                    << " tau=" << decode_fp32(failure[copper_failure_field::optical_depth]) << '\n';
                throw std::runtime_error("Invalid Cu ion transport/coverage: reject partial dose");
            }
        }
    }

    if (uses_urban_package) {
        static const bool verbose_urban = [] {
            const char* env = std::getenv("CARBON_VERBOSE_URBAN_STEPS");
            return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
        }();
        for (unsigned i = 0; i < urban_species_host.size(); ++i) {
            if (!verbose_urban && urban_counts_host[2 * i] == 0 && urban_counts_host[2 * i + 1] == 0)
                continue;
            std::cout << "[urban-v2-steps] Z=" << urban_species_host[i].z << " A=" << urban_species_host[i].a
                      << " primary=" << urban_counts_host[2 * i] << " secondary=" << urban_counts_host[2 * i + 1] << "\n";
        }
    }

    {
        std::uint64_t audit[kUnifiedEmAuditCounters]{};
        for (unsigned shard = 0; shard < kUnifiedEmAuditShards; ++shard)
            for (unsigned counter = 0; counter < kUnifiedEmAuditCounters; ++counter)
                audit[counter] += shard_audit[static_cast<std::size_t>(counter) * kUnifiedEmAuditShards + shard];
        if (unified_audit_loss_mev != nullptr) {
            double total_mev = 0.0;
            for (unsigned shard = 0; shard < kUnifiedEmAuditShards; ++shard)
                total_mev += shard_audit_loss_mev[shard];
            audit[3] = static_cast<std::uint64_t>(total_mev * 1.0e6);
        }
        std::cout << "[unified-em-audit]";
        for (auto count : audit) std::cout << " " << count;
        std::cout << "\n";
        if (audit[0]) {
            unsigned count = 0;
            queue.copy(unified_failure_count, &count, 1).wait_and_throw();
            std::vector<UnifiedEmFailureRecord> records(std::min(count, 16u));
            queue.copy(unified_failure_records, records.data(), records.size()).wait_and_throw();
            for (const auto& f : records)
                std::cerr << "[unified-em-failure] reason=" << f.reason << " section=" << f.section
                          << " Z=" << f.z << " A=" << f.a << " kinetic_MeV=" << f.energy
                          << " density=" << f.density << " step_mm=" << f.step
                          << " mean=" << f.d0 << " variance=" << f.d1 << " tmax=" << f.d2 << "\n";
            std::cerr << "[runtime-rejected-kernel] primary_s=" << primary_kernel_seconds
                      << " secondary_s=" << secondary_kernel_seconds << " histories=" << number_of_histories << "\n";
            throw std::runtime_error("Unified EM missing domain or sampling failure; dose rejected");
        }
        // Temporary unified-EM buffers are released with mem_tracker.free_all() below.
    }

    // Per-record Schneider logs: counts are exact after the fence above.
    std::vector<SchneiderMissRecord> schneider_miss_host;
    std::vector<SchneiderUnsupportedTrack> schneider_track_host;
    if (schneider_miss_device != nullptr && schneider_miss_counts_host[0] > 0) {
        const auto n_miss = std::min<std::uint32_t>(
            schneider_miss_counts_host[0], kSchneiderMissLogCap);
        schneider_miss_host.resize(n_miss);
        queue.copy(schneider_miss_device, schneider_miss_host.data(), n_miss);
    }
    if (schneider_track_log_device != nullptr && schneider_track_counts_host[0] > 0) {
        const auto n_trk = std::min<std::uint32_t>(
            schneider_track_counts_host[0], kSchneiderTrackLogCap);
        schneider_track_host.resize(n_trk);
        queue.copy(schneider_track_log_device, schneider_track_host.data(), n_trk);
    }
    bool copied_miss_joint = false;
    if (minibeam_event_counts_device != nullptr &&
        minibeam_fragment_miss_joint_counts_device != nullptr) {
        std::uint64_t total_cu_misses = 0;
        for (std::size_t m = 0; m < MinibeamDiagnostics::fragment_miss_reason_count; ++m)
            total_cu_misses += minibeam_event_counts_host[minibeam_fragment_cascade_miss_slot + m];
        if (total_cu_misses > 0) {
            minibeam_fragment_miss_joint_counts_host = copy_vec(
                minibeam_fragment_miss_joint_counts_device, minibeam_fragment_miss_joint_cell_count);
            minibeam_fragment_miss_joint_energy_host = copy_vec(
                minibeam_fragment_miss_joint_energy_device, minibeam_fragment_miss_joint_cell_count);
            minibeam_fragment_miss_joint_depth_host = copy_vec(
                minibeam_fragment_miss_joint_depth_device, minibeam_fragment_miss_joint_cell_count);
            minibeam_fragment_miss_joint_remaining_host = copy_vec(
                minibeam_fragment_miss_joint_remaining_device, minibeam_fragment_miss_joint_cell_count);
            copied_miss_joint = true;
        } else {
            minibeam_fragment_miss_joint_counts_host.assign(minibeam_fragment_miss_joint_cell_count, 0);
            minibeam_fragment_miss_joint_energy_host.assign(minibeam_fragment_miss_joint_cell_count, 0);
            minibeam_fragment_miss_joint_depth_host.assign(minibeam_fragment_miss_joint_cell_count, 0);
            minibeam_fragment_miss_joint_remaining_host.assign(minibeam_fragment_miss_joint_cell_count, 0);
        }
    }
    if (!schneider_miss_host.empty() || !schneider_track_host.empty() || copied_miss_joint) {
        queue.wait_and_throw();
    }

    // All readbacks have fenced; release every per-shard and non-resident
    // device buffer owned by mem_tracker (resident tables & cached CT arrays
    // are owned by SyclTransportContext and untouched).
    mem_tracker.free_all();

    TransportResult result;
    if constexpr(BroadBeam) result.ct_broadbeam_step_cap_enabled=enable_ct_grid;

    result.primary_elastic_interactions=elastic_counts_host[0];
    result.secondary_elastic_interactions=elastic_counts_host[1];
    result.elastic_post_em_null_collisions=elastic_counts_host[9]+elastic_counts_host[10];
    result.elastic_local_deposited_energy_MeV=elastic_energy_host[0];
    result.elastic_queued_charged_energy_MeV=elastic_energy_host[1];
    result.elastic_queue_overflow_energy_MeV=elastic_energy_host[2];
    result.elastic_queue_overflow=elastic_counts_host[11];
    result.schneider_miss_log = std::move(schneider_miss_host);

    result.schneider_unsupported_tracks = std::move(schneider_track_host);
    result.backend = "sycl-" + resolved_device_name +
                     (config.enable_energy_straggling ? "+straggling" : "");
    const auto batch_has_energy_spread = std::any_of(
        config.primary_spot_batch.begin(), config.primary_spot_batch.end(),
        [](const auto& spot) { return spot.beam_energy_spread() > 0.0F; });
    if (config.beam_energy_spread > 0.0 || batch_has_energy_spread) {
        result.backend += "+espread";
    }
    if (!config.primary_spot_batch.empty()) {
        result.backend += "+spot-batch";
    }
    if (config.enable_tps_source) {
        result.backend += "+tps-source";
    }
    if ((!BroadBeam && config.enable_minibeam)) {
        result.backend += "+minibeam-copper";
    }
    if (enable_multiple_scattering) {
        result.backend += "+multiple-scattering";
    }
    if (enable_ct_grid && enable_ct_material_mcs) {
        result.backend += "+ct-material-mcs";
    }
    if (enable_ct_grid) result.backend += "+ct-grid-unified-em+ct-dda";
    result.backend += "+fp32-dose";
    if (enable_voxel_scoring) {
        result.backend += "+voxel-scoring+scorer-decoupled";
    }

    result.deposited_energy_MeV = std::move(dose_host);
    result.voxel_deposited_energy_MeV = std::move(voxel_dose_device_host);
    result.voxel_let_numerator_MeV2_per_mm = std::move(let_numerator_host);
    result.voxel_let_denominator_MeV = std::move(let_denominator_host);

    result.in_fov_deposited_energy_MeV = std::move(in_fov_dose_host);

    const auto sum_hist_energy = [&](HistoryEnergySlot slot) {
        double acc = 0.0;
        const std::size_t base = static_cast<std::size_t>(slot) * kHistoryEnergyShards;
        for (std::size_t s = 0; s < kHistoryEnergyShards; ++s) acc += hist_energy_host[base + s];
        return acc;
    };
    const auto sum_hist_count = [&](HistoryCountSlot slot) {
        std::uint64_t acc = 0;
        const std::size_t base = static_cast<std::size_t>(slot) * kHistoryLedgerShards;
        for (std::size_t s = 0; s < kHistoryLedgerShards; ++s) acc += hist_count_host[base + s];
        return acc;
    };
    result.initial_energy_MeV = sum_hist_energy(kHistSampledIncident);
    result.total_deposited_energy_MeV = sum_hist_energy(kHistDeposited);
    result.escaped_energy_MeV = sum_hist_energy(kHistEscaped);

    result.untracked_nuclear_energy_MeV = sum_hist_energy(kHistUntrackedNuclear);
    result.primary_inelastic_terminated_count = terminal_counts_host[primary_terminal::inelastic];
    result.primary_escaped_ct_count = terminal_counts_host[primary_terminal::escaped_ct];
    result.primary_stopped_count = terminal_counts_host[primary_terminal::stopped];
    result.primary_other_terminal_count = terminal_counts_host[primary_terminal::other];
    result.primary_inelastic_removed_kinetic_MeV = result.untracked_nuclear_energy_MeV;
    result.primary_other_terminal_kinetic_MeV = sum_hist_energy(kHistOtherTerminal);
    result.primary_cutoff_stopped_energy_MeV = sum_hist_energy(kHistCutoffStopped);
    if ((!BroadBeam && config.enable_minibeam)) {
        result.beamline_removed_energy_MeV =
            sum_hist_energy(kHistBeamlineRemoved) + sum_hist_energy(kHistBeamlineAirLoss);
        const auto removed = sum_hist_count(kHistMinibeamCopperTouched);
        const auto primary_survivors = sum_hist_count(kHistMinibeamPrimarySurvivors);
        const auto direct_survivors = sum_hist_count(kHistMinibeamDirectSurvivors);
        result.minibeam.enabled = true;
        result.minibeam.incident_histories = number_of_histories;
        result.minibeam.copper_touched_histories = removed;
        result.minibeam.direct_air_slit_histories = direct_survivors;
        result.minibeam.water_entrance_primary = primary_survivors;
        result.minibeam.copper_nuclear_interactions = minibeam_event_counts_host[0];
        result.minibeam.copper_generated_direct_secondaries =
            minibeam_event_counts_host[1];
        result.minibeam.copper_charged_survivors = minibeam_event_counts_host[2];
        for (std::size_t category = 0; category < 9; ++category) {
            result.minibeam.copper_charged_survivors_by_species[category] =
                minibeam_event_counts_host[3 + category];
            result.minibeam.copper_charged_survivor_energy_by_species_MeV[
                category] = static_cast<double>(
                    minibeam_event_counts_host[12 + category]) / 1000.0;
            result.minibeam.copper_fragment_absorptions_by_species[category] =
                minibeam_event_counts_host[21 + category];
            result.minibeam
                .copper_fragment_absorbed_energy_by_species_MeV[category] =
                static_cast<double>(minibeam_event_counts_host[30 + category]) /
                1000.0;
            result.minibeam
                .copper_fragment_absorption_straight_copper_path_by_species_mm[
                    category] =
                static_cast<double>(minibeam_event_counts_host[39 + category]) /
                1000.0;
        }
        result.minibeam.copper_fragment_cascade_interactions =
            minibeam_event_counts_host[
                minibeam_fragment_cascade_interactions_slot];
        result.minibeam.copper_fragment_cascade_lookup_hits =
            minibeam_event_counts_host[minibeam_fragment_cascade_hits_slot];
        for (std::size_t generation = 0;
             generation < MinibeamDiagnostics::copper_cascade_generation_count;
             ++generation) {
            result.minibeam
                .copper_fragment_cascade_interactions_by_generation[
                    generation] = minibeam_event_counts_host[
                minibeam_fragment_generation_interaction_slot + generation];
            result.minibeam.copper_fragment_cascade_hits_by_generation[
                generation] = minibeam_event_counts_host[
                minibeam_fragment_generation_hit_slot + generation];
            result.minibeam.copper_fragment_cascade_misses_by_generation[
                generation] = minibeam_event_counts_host[
                minibeam_fragment_generation_miss_slot + generation];
        }
        for (std::size_t miss = 0; miss < 6; ++miss) {
            result.minibeam.copper_fragment_cascade_lookup_misses[miss] =
                minibeam_event_counts_host[
                    minibeam_fragment_cascade_miss_slot + miss];
        }
        result.minibeam.copper_fragment_cascade_generated_charged =
            minibeam_event_counts_host[
                minibeam_fragment_cascade_charged_slot];
        result.minibeam.copper_fragment_cascade_generated_neutral =
            minibeam_event_counts_host[
                minibeam_fragment_cascade_neutral_slot];
        result.minibeam.copper_fragment_cascade_generated_unsupported =
            minibeam_event_counts_host[
                minibeam_fragment_cascade_unsupported_slot];
        result.minibeam.copper_fragment_cascade_queue_overflows =
            minibeam_event_counts_host[
                minibeam_fragment_cascade_overflow_slot];
        result.minibeam.copper_fragment_cascade_local_energy_MeV =
            static_cast<double>(minibeam_event_counts_host[
                minibeam_fragment_cascade_local_keV_slot]) / 1000.0;
        result.minibeam.copper_fragment_cascade_untracked_energy_MeV =
            static_cast<double>(minibeam_event_counts_host[
                minibeam_fragment_cascade_untracked_keV_slot]) / 1000.0;
        for (std::size_t category = 0; category < 9; ++category) {
            result.minibeam
                .copper_fragment_ignored_nuclear_optical_depth_by_species[
                    category] =
                static_cast<double>(minibeam_event_counts_host[
                    minibeam_fragment_ignored_tau_micro_slot + category]) /
                1.0e6;
            result.minibeam.copper_fragment_terminal_tracks_by_species[
                category] = minibeam_event_counts_host[
                    minibeam_fragment_terminal_track_slot + category];
            result.minibeam
                .copper_fragment_ignored_reaction_probability_by_species[
                    category] =
                static_cast<double>(minibeam_event_counts_host[
                    minibeam_fragment_ignored_probability_micro_slot +
                    category]) /
                1.0e6;
            result.minibeam
                .copper_fragment_cascade_lookup_misses_by_species[category] =
                minibeam_event_counts_host[
                    minibeam_fragment_miss_species_slot + category];
        }
        for (std::size_t bin = 0;
             bin < MinibeamDiagnostics::fragment_lookup_energy_bin_count;
             ++bin) {
            result.minibeam
                .copper_fragment_cascade_lookup_misses_by_energy[bin] =
                minibeam_event_counts_host[
                minibeam_fragment_miss_energy_slot + bin];
        }
        result.minibeam.copper_fragment_miss_joint_counts =
            std::move(minibeam_fragment_miss_joint_counts_host);
        result.minibeam.copper_fragment_miss_joint_input_energy_keV =
            std::move(minibeam_fragment_miss_joint_energy_host);
        result.minibeam.copper_fragment_miss_joint_collision_depth_um =
            std::move(minibeam_fragment_miss_joint_depth_host);
        result.minibeam.copper_fragment_miss_joint_remaining_copper_um =
            std::move(minibeam_fragment_miss_joint_remaining_host);
        result.minibeam.copper_fragment_cascade_actual_input_energy_MeV =
            static_cast<double>(minibeam_event_counts_host[
                minibeam_fragment_actual_input_keV_slot]) / 1000.0;
        result.minibeam.copper_fragment_cascade_selected_input_energy_MeV =
            static_cast<double>(minibeam_event_counts_host[
                minibeam_fragment_selected_input_keV_slot]) / 1000.0;
        result.minibeam.copper_fragment_cascade_replay_output_energy_MeV =
            static_cast<double>(minibeam_event_counts_host[
                minibeam_fragment_replay_output_keV_slot]) / 1000.0;
        result.minibeam.copper_fragment_cascade_selection_mismatch_MeV =
            static_cast<double>(minibeam_event_counts_host[
                minibeam_fragment_selection_mismatch_keV_slot]) / 1000.0;
        result.minibeam.copper_fragment_cascade_closure_mismatch_MeV =
            static_cast<double>(minibeam_event_counts_host[
                minibeam_fragment_closure_mismatch_keV_slot]) / 1000.0;
        result.minibeam.copper_fragment_cascade_mass_energy_mismatch_MeV =
            static_cast<double>(minibeam_event_counts_host[
                minibeam_fragment_mass_energy_mismatch_keV_slot]) / 1000.0;
        result.minibeam.copper_fragment_cascade_baryon_mismatch =
            minibeam_event_counts_host[
                minibeam_fragment_baryon_mismatch_slot];
        result.minibeam.beamline_removed_energy_MeV =
            result.beamline_removed_energy_MeV;
        result.minibeam.energy_sum_MeV = sum_hist_energy(kHistMinibeamEnergySum);
        result.minibeam.energy_squared_sum_MeV2 = sum_hist_energy(kHistMinibeamEnergySqSum);
        result.minibeam.direct_air_primary_energy_MeV = sum_hist_energy(kHistMinibeamDirectEnergy);
        result.minibeam.copper_touched_primary_energy_MeV = sum_hist_energy(kHistMinibeamTouchedEnergy);
        for (std::size_t bin = 0; bin < MinibeamDiagnostics::touched_energy_bin_count; ++bin) {
            result.minibeam.copper_touched_primary_energy_histogram[bin] =
                sum_hist_count(static_cast<HistoryCountSlot>(
                    static_cast<std::uint32_t>(kHistMinibeamTouchedHistBase) + bin));
        }

    }
    result.secondary_queue_overflow = overflow_count_host;
    result.secondary_queue_overflow_energy_MeV = static_cast<double>(overflow_energy_host);
    // Copy the current shared species/grid measurements.
    for (std::size_t i = 0; i < kIonSpeciesEnergySlots; ++i) {
        result.ion_species_transport_ledger_MeV[i] =
            static_cast<double>(ion_species_energy_host[i]);
    }
    result.in_grid_deposited_energy_MeV = sum_hist_energy(kHistGridDepositedIn);
    result.outside_grid_deposited_energy_MeV = sum_hist_energy(kHistGridDepositedOut);
    for (std::size_t i = 0; i < kIonSpeciesTerminalSlots; ++i) {
        result.ion_species_terminal_reason_counts[i] = static_cast<std::uint64_t>(ion_species_terminal_host[i]);
    }

    // Aggregate the flat Schneider device schema into named diagnostics.
    {
        auto& sch = result.schneider_diagnostics;
        const auto slot = [&](SchneiderDiagSlot s) -> std::uint64_t {
            return schneider_diag_host[static_cast<std::uint32_t>(s)];
        };
        const auto fslot = [&](SchneiderFloatSlot s) -> double {
            return static_cast<double>(schneider_float_host[static_cast<std::uint32_t>(s)]);
        };
        sch.primary_rate_queries = slot(SchneiderDiagSlot::PrimaryRateQueries);
        sch.primary_hazards = slot(SchneiderDiagSlot::PrimaryHazards);
        sch.primary_exact_target_hits = slot(SchneiderDiagSlot::PrimaryExactTargetHits);
        sch.primary_missing_projectile = slot(SchneiderDiagSlot::PrimaryMissingProjectile);
        sch.primary_missing_target = slot(SchneiderDiagSlot::PrimaryMissingTarget);
        sch.primary_below_domain = slot(SchneiderDiagSlot::PrimaryBelowDomain);
        sch.primary_above_domain = slot(SchneiderDiagSlot::PrimaryAboveDomain);
        sch.primary_energy_gap_misses = slot(SchneiderDiagSlot::PrimaryEnergyGapMisses);
        sch.primary_empty_nodes = slot(SchneiderDiagSlot::PrimaryEmptyNodes);
        sch.primary_events_replayed = slot(SchneiderDiagSlot::PrimaryEventsReplayed);
        sch.primary_charged_products_born = slot(SchneiderDiagSlot::PrimaryChargedBorn);
        sch.primary_charged_products_queued = slot(SchneiderDiagSlot::PrimaryChargedQueued);
        sch.primary_charged_cutoff_kills = slot(SchneiderDiagSlot::PrimaryChargedCutoffKills);
        sch.primary_be6_kills = slot(SchneiderDiagSlot::PrimaryBe6Kills);
        sch.primary_queue_overflows = slot(SchneiderDiagSlot::PrimaryQueueOverflows);
        sch.secondary_tracks_started = slot(SchneiderDiagSlot::SecondaryTracksStarted);
        sch.secondary_steps = slot(SchneiderDiagSlot::SecondarySteps);
        sch.secondary_fe_c12_steps = slot(SchneiderDiagSlot::SecondaryFeC12Steps);
        sch.secondary_fe_he4_steps = slot(SchneiderDiagSlot::SecondaryFeHe4Steps);
        sch.secondary_fe_pdt_steps = slot(SchneiderDiagSlot::SecondaryFePdtSteps);
        sch.secondary_fe_other_charged_steps =
            slot(SchneiderDiagSlot::SecondaryFeOtherChargedSteps);
        sch.secondary_highland_steps =
            slot(SchneiderDiagSlot::SecondaryHighlandSteps);
        sch.secondary_rate_queries = slot(SchneiderDiagSlot::SecondaryRateQueries);
        sch.secondary_hazards = slot(SchneiderDiagSlot::SecondaryHazards);
        sch.secondary_exact_target_hits = slot(SchneiderDiagSlot::SecondaryExactTargetHits);
        sch.secondary_missing_projectile = slot(SchneiderDiagSlot::SecondaryMissingProjectile);
        sch.secondary_missing_target = slot(SchneiderDiagSlot::SecondaryMissingTarget);
        sch.secondary_below_domain = slot(SchneiderDiagSlot::SecondaryBelowDomain);
        sch.secondary_above_domain = slot(SchneiderDiagSlot::SecondaryAboveDomain);
        sch.secondary_energy_gap_misses = slot(SchneiderDiagSlot::SecondaryEnergyGapMisses);
        sch.secondary_empty_nodes = slot(SchneiderDiagSlot::SecondaryEmptyNodes);
        sch.secondary_events_replayed = slot(SchneiderDiagSlot::SecondaryEventsReplayed);
        sch.secondary_charged_products_born = slot(SchneiderDiagSlot::SecondaryChargedBorn);
        sch.secondary_charged_products_queued = slot(SchneiderDiagSlot::SecondaryChargedQueued);
        sch.secondary_charged_cutoff_kills = slot(SchneiderDiagSlot::SecondaryChargedCutoffKills);
        sch.secondary_be6_kills = slot(SchneiderDiagSlot::SecondaryBe6Kills);
        sch.secondary_queue_overflows = slot(SchneiderDiagSlot::SecondaryQueueOverflows);
        sch.secondary_stopped_before_replay = slot(SchneiderDiagSlot::SecondaryStoppedBeforeReplay);
        sch.secondary_post_em_null_collisions = slot(SchneiderDiagSlot::SecondaryPostEmNullCollisions);
        sch.secondary_post_em_null_energy_MeV = fslot(SchneiderFloatSlot::PostEmNullEnergy);
        sch.primary_post_em_null_collisions = slot(SchneiderDiagSlot::PrimaryPostEmNullCollisions);
        // Exact fixed-point secondary sub-ledger (micro-MeV -> MeV). These
        // fields were historically always zero (never assigned); on the
        // Schneider path they now accumulate every secondary deposit/escape
        // at the same sites as the per-history arrays.
        result.secondary_deposited_energy_MeV = schneider_sub_energy_device != nullptr
            ? static_cast<double>(schneider_sub_energy_host[0])
            : static_cast<double>(slot(SchneiderDiagSlot::SecondaryDepositedMicroMeV)) * 1.0e-6;
        result.secondary_escaped_energy_MeV = schneider_sub_energy_device != nullptr
            ? static_cast<double>(schneider_sub_energy_host[1])
            : static_cast<double>(slot(SchneiderDiagSlot::SecondaryEscapedMicroMeV)) * 1.0e-6;
        sch.be6_topas_compat_kills = slot(SchneiderDiagSlot::Be6TopasCompatKills);
        sch.unsupported_projectile_steps = slot(SchneiderDiagSlot::UnsupportedProjectileSteps);
        sch.unsupported_projectile_tracks = slot(SchneiderDiagSlot::UnsupportedProjectileTracks);
        sch.unsupported_be6_tracks = slot(SchneiderDiagSlot::UnsupportedBe6Tracks);
        sch.unsupported_projectile_birth_energy_MeV = schneider_sub_energy_device != nullptr
            ? static_cast<double>(schneider_sub_energy_host[2])
            : static_cast<double>(slot(SchneiderDiagSlot::UnsupportedProjectileBirthEnergyMicroMeV)) * 1.0e-6;
        // Dropped counts come from the log-count buffers (device-side
        // overflow tallies), not the diag slots (unused for these two).
        sch.miss_log_dropped = schneider_miss_counts_host[1];
        sch.unsupported_log_dropped = schneider_track_counts_host[1];
        sch.unsupported_targets = slot(SchneiderDiagSlot::UnsupportedTargets);
        sch.queue_overflows = slot(SchneiderDiagSlot::QueueOverflows);
        sch.primary_selected_energy_mismatch_sum = fslot(SchneiderFloatSlot::PrimaryMismatchSum);
        sch.primary_selected_energy_mismatch_max = fslot(SchneiderFloatSlot::PrimaryMismatchMax);
        sch.secondary_selected_energy_mismatch_sum = fslot(SchneiderFloatSlot::SecondaryMismatchSum);
        sch.secondary_selected_energy_mismatch_max = fslot(SchneiderFloatSlot::SecondaryMismatchMax);
        sch.lookup_failure_energy_MeV = fslot(SchneiderFloatSlot::LookupFailureEnergy);
        sch.be6_kill_energy_MeV = fslot(SchneiderFloatSlot::Be6KillEnergy);
        sch.neutral_product_kinetic_MeV = fslot(SchneiderFloatSlot::NeutralProductKinetic);
        sch.reaction_q_residual_MeV = fslot(SchneiderFloatSlot::ReactionQResidual);
    }

    // Charged birth energy and nuclear-vertex itemization
    result.energy_ledger.E_transported_secondaries = result.queued_secondary_energy_MeV;
    // Itemize executed nuclear vertices for auditing. These fields describe
    // energy already accounted for by transport; they are not extra deposits.
    // Untracked neutral energy remains a sink, never a dose correction.
    {
        const auto fslot = [&](SchneiderFloatSlot s) -> double {
            return static_cast<double>(schneider_float_host[static_cast<std::uint32_t>(s)]);
        };
        result.energy_ledger.E_be6_kill = fslot(SchneiderFloatSlot::Be6KillEnergy);
        result.energy_ledger.E_lookup_failure = fslot(SchneiderFloatSlot::LookupFailureEnergy);
        result.energy_ledger.E_neutral_product_kinetic =
            fslot(SchneiderFloatSlot::NeutralProductKinetic);
        result.energy_ledger.E_reaction_q_residual = fslot(SchneiderFloatSlot::ReactionQResidual);
        result.energy_ledger.E_unsupported_charged =
            fslot(SchneiderFloatSlot::UnsupportedProductEnergy);
        result.energy_ledger.E_out_of_domain = fslot(SchneiderFloatSlot::OutOfDomainEnergy);
        if (schneider_diag_device != nullptr) {
            result.energy_ledger.E_transported_secondaries =
                fslot(SchneiderFloatSlot::SecondaryTransportBirthEnergy);
        }
    }

    if (config.quality_reject_any_queue_overflow && overflow_count_host > 0) {
        throw std::runtime_error("Secondary particle queue overflow detected: discarded " +
                                 std::to_string(overflow_count_host) + " particles (" +
                                 std::to_string(overflow_energy_host) + " MeV). Shard must be split and rerun with fewer particles.");
    }

    result.nuclear_interactions =
        schneider_inelastic_host;
    result.total_steps = sum_hist_count(kHistTotalSteps);

    result.elapsed_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    result.primary_kernel_seconds = primary_kernel_seconds;
    result.secondary_kernel_seconds = secondary_kernel_seconds;
    return result;

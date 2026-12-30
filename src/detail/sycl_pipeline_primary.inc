    // Include contract: follows setup inside transport_pipeline<Pipeline>.
    // Advance source histories through the beamline and scoring medium; append
    // charged nuclear products for the secondary phase. Positions/paths are mm,
    // kinetic energies are total MeV, and directions are unit vectors.
    // A continuation suspends scheduling only: pending scores, optical depths,
    // MSC history and RNG counters must survive together without replaying a step.
    struct CopperChildContinuation {
        float energy, x, y, z;
        Direction3F direction;
        std::uint32_t step;
        float copper_path, nuclear_tau;
        UrbanV2TrackState urban_state;
        bool tau_active, at_boundary;
        unsigned bucket;
    };
    static_assert(std::is_trivially_copyable_v<CopperChildContinuation>);
    RuntimeScope runtime_steps("transport_loop_including_scoring_and_queue_transfers");
    double primary_kernel_seconds = 0.0;

#ifdef CARBON_INTEL_GPU_AOT
    // Arc has a smaller kernel-argument budget. Keep the immutable views in
    // device memory rather than decomposing their large by-value captures.
    // CUDA retains its established captures and arithmetic.
    struct IntelPrimaryContext {
        SchneiderCtDeviceContext nuclear;
        UnifiedEmDevice em;
        CondensedView condensed;
    };
    static_assert(std::is_trivially_copyable_v<IntelPrimaryContext>);
    const IntelPrimaryContext host_primary_context{schneider_ct_device_ctx, unified_device, condensed_device};
    auto *intel_primary_context = mem_tracker.allocate<IntelPrimaryContext>(1);
    if (intel_primary_context == nullptr)
        throw std::bad_alloc();
    queue.memcpy(intel_primary_context, &host_primary_context, sizeof(host_primary_context))
        .wait_and_throw();
#endif

    // Opt-in homogeneous-water Urban minibeam specialization. Eligibility
    // proves every compile-time substitution below against runtime settings.
    const bool use_minibeam_primary_path = config.minibeam_primary_specialization;
    if (use_minibeam_primary_path && !((!BroadBeam && config.enable_minibeam) && global_urban &&
                                       use_unified_water && !enable_ct_grid))
        throw std::invalid_argument(
            "Minibeam primary specialization requires uniform-water Urban minibeam");
    std::cout << "[minibeam-primary-specialization] " << use_minibeam_primary_path << "\n";
    std::cout << "[ct-minibeam-split] " << ct_minibeam_split << "\n";
    const bool primary_minibeam_enabled = (!BroadBeam && config.enable_minibeam);
    // Package models are the authority. Do not infer their behavior from Z/A alone.
    const bool nonion_primary = BroadBeam && config.primary_atomic_number == 1 &&
                                config.primary_mass_number == 1 && nonion_primary_package_safe;
    std::cout << "[nonion-primary] enabled=" << nonion_primary << "\n";

    // compact: a beamline launch writes one medium-entry record per history and
    // partitions survivors to the front; the medium launch transports only those.
    const bool compact_minibeam_primary = !BroadBeam && config.enable_minibeam;
    if (compact_minibeam_primary && !(global_urban && (enable_ct_grid || use_unified_water)))
        throw std::invalid_argument("Compact primary requires Urban water or CT minibeam");
    auto *primary_medium_entry = compact_minibeam_primary
                                     ? mem_tracker.allocate<PrimaryMediumEntryState>(history_chunk)
                                     : nullptr;
    auto *primary_entry_counts =
        compact_minibeam_primary ? mem_tracker.allocate<std::uint64_t>(2) : nullptr;
    if (compact_minibeam_primary && (!primary_medium_entry || !primary_entry_counts))
        throw std::bad_alloc();
    // Proton medium-entry records are ordered by entry energy before transport.
    const unsigned water_energy_buckets =
        compact_minibeam_primary && (use_minibeam_primary_path || ct_minibeam_split) &&
                config.primary_atomic_number == 1 && config.primary_mass_number == 1
            ? 16U
            : 0U;
    auto *water_energy_order =
        water_energy_buckets ? mem_tracker.allocate<std::uint32_t>(history_chunk) : nullptr;
    auto *water_energy_counts = water_energy_buckets
                                    ? mem_tracker.allocate<std::uint32_t>(water_energy_buckets + 1)
                                    : nullptr;
    auto *water_energy_offsets = water_energy_buckets
                                     ? mem_tracker.allocate<std::uint32_t>(water_energy_buckets + 1)
                                     : nullptr;
    if (water_energy_buckets &&
        (!water_energy_order || !water_energy_counts || !water_energy_offsets))
        throw std::bad_alloc();
    std::vector<sycl::event> water_order_events;
    std::cout << "[minibeam-candidates] water_energy_buckets=" << water_energy_buckets << '\n';
    // Beamline lane order: a straight-ray prediction from the sampled flat
    // source groups copper-bound histories (~600 Cu steps) apart from open-slit
    // ones (a few air steps), so fewer warps idle on a single long lane. Only
    // the lane->history map changes; every history keeps its index, RNG
    // stream and output slots.
    const bool order_beamline_lanes = compact_minibeam_primary && enable_minibeam &&
                                      enable_flat_source && !enable_emittance_source &&
                                      primary_spot_count == 0;
    auto *beamline_order =
        order_beamline_lanes ? mem_tracker.allocate<std::uint32_t>(history_chunk) : nullptr;
    auto *beamline_order_counts =
        order_beamline_lanes ? mem_tracker.allocate<std::uint32_t>(2) : nullptr;
    if (order_beamline_lanes && (!beamline_order || !beamline_order_counts))
        throw std::bad_alloc();
    std::cout << "[beamline-order] enabled=" << order_beamline_lanes << "\n";
    std::cout << "[primary-compact] enabled=" << compact_minibeam_primary
              << " entry_bytes=" << sizeof(PrimaryMediumEntryState) << "\n";
    // Exact host certificate, never a tolerance-based grid approximation.
    const bool primary_shared_ct_cell =
        enable_ct_grid && ct_nx == voxel_bins_x && ct_ny == voxel_bins_y &&
        ct_nz == number_of_bins && ct_spacing_x == voxel_size_x_mm &&
        ct_spacing_y == voxel_size_y_mm && ct_spacing_z == depth_bin_width_mm &&
        ct_origin_x == voxel_min_x_mm && ct_origin_y == voxel_min_y_mm && ct_origin_z == 0.0F;
    // Broadbeam and minibeam continuation. Pending scores and every
    // cross-step physics/RNG state survive without resampling or early scoring.
    struct PrimaryContinuation {
        PrimaryMediumEntryState entry{};
        float history_deposited_MeV{};
        DeviceReal grid_in_pending_MeV{};
        DeviceReal grid_out_pending_MeV{};
        std::uint64_t local_schneider_rate_queries{};
        std::uint32_t steps{};
        UrbanV2TrackState global_urban_state{};
        bool global_urban_boundary{};
        DeviceReal pending_primary_depth_MeV{};
        int pending_primary_bin{};
        DeviceReal pending_primary_voxel_MeV{};
        std::size_t pending_primary_voxel{};
        float nuclear_tau_remaining{};
        HadronicRateCache primary_hadronic_cache{};
        bool nuclear_tau_active{};
        std::uint32_t nuclear_tau_rng_step{};
        UnifiedEmState unified_primary_state{};
        std::uint64_t unified_primary_counter{};
        std::uint32_t interaction_section{};
        float interaction_density{};
    };
    static_assert(std::is_trivially_copyable_v<PrimaryContinuation>);
    const bool water_broadbeam = !kMetalTransport && BroadBeam && !enable_ct_grid && use_unified_water &&
        enable_voxel_scoring && enable_multiple_scattering && enable_inelastic &&
        use_schneider_primary_xs &&
        (std::is_same_v<Pipeline, pipelines::CarbonBroadbeam> ||
         (std::is_same_v<Pipeline, pipelines::ProtonBroadbeam> && nonion_primary && inverse_mass_number == 1.f));
    // Keep short water and carbon CT chunks on their original single launch.
    constexpr unsigned segment_min = 16384;
    const auto continuation_capacity = std::min<std::size_t>(history_chunk, number_of_histories);
    const bool shared_ct = broadbeam_ct_primary_specialize && primary_shared_ct_cell;
    constexpr bool dedicated_minibeam =
        std::is_same_v<Pipeline, pipelines::ProtonMinibeam> ||
        std::is_same_v<Pipeline, pipelines::CarbonMinibeam>;
    const bool water_mb = !kMetalTransport && dedicated_minibeam && compact_minibeam_primary && !enable_ct_grid &&
        use_unified_water && global_urban && continuation_capacity >= segment_min;
    const bool use_primary_continuation =
        water_mb || (dedicated_minibeam && enable_ct_grid) ||
        (std::is_same_v<Pipeline, pipelines::ProtonBroadbeam> && shared_ct) ||
        (!kMetalTransport && continuation_capacity >= segment_min &&
         (water_broadbeam || (std::is_same_v<Pipeline, pipelines::CarbonBroadbeam> && shared_ct)));
    const unsigned primary_segment_steps =
        water_broadbeam && std::is_same_v<Pipeline, pipelines::CarbonBroadbeam> ? 128U : 64U;
    auto *continuation_states = use_primary_continuation
                                    ? mem_tracker.allocate<PrimaryContinuation>(continuation_capacity)
                                    : nullptr;
    auto *continuation_input =
        use_primary_continuation ? mem_tracker.allocate<std::uint32_t>(continuation_capacity) : nullptr;
    auto *continuation_output =
        use_primary_continuation ? mem_tracker.allocate<std::uint32_t>(continuation_capacity) : nullptr;
    auto *continuation_count =
        use_primary_continuation ? mem_tracker.allocate<std::uint32_t>(1) : nullptr;
    constexpr unsigned continuation_buckets = 27 * 16;
    auto *continuation_histogram = use_primary_continuation
                                       ? mem_tracker.allocate<std::uint32_t>(continuation_buckets)
                                       : nullptr;
    auto *continuation_offsets = use_primary_continuation
                                     ? mem_tracker.allocate<std::uint32_t>(continuation_buckets)
                                     : nullptr;
    if (use_primary_continuation &&
        (!continuation_states || !continuation_input || !continuation_output ||
         !continuation_count || !continuation_histogram || !continuation_offsets))
        throw std::bad_alloc();
    float continuation_max_energy = initial_energy_MeV;
    for (const auto &spot : config.primary_spot_batch)
        continuation_max_energy = std::max(continuation_max_energy, spot.initial_energy_MeV());
    std::vector<sycl::event> continuation_extra_events;
    std::cout << "[primary-continuation] enabled=" << use_primary_continuation
              << " bytes=" << sizeof(PrimaryContinuation) << " segment_steps=" << primary_segment_steps << "\n";
    // Cu/air native-beamline_step continuation keeps both material states and clocks.
    // Checkpoints change scheduling only; terminated tracks still reach the
    // compact entry partition exactly once, including zero-energy_MeV records.
    struct BeamlineContinuation {
        float energy_MeV, position_x_mm, position_y_mm, position_z_mm, direction_x, direction_y,
            direction_z, air_loss_MeV;
        UrbanV2TrackState air_urban_state;
        std::uint64_t air_urban_step;
        bool air_boundary, ever_in_copper;
        float incident_energy_MeV, air_loss_at_entry_MeV, removed_energy_MeV;
        std::uint64_t beamline_step;
        float nuclear_tau_remaining;
        bool nuclear_tau_active;
        UrbanV2TrackState copper_urban_state;
        bool copper_boundary, previous_in_copper;
        unsigned order_bucket;
    };
    static_assert(std::is_trivially_copyable_v<BeamlineContinuation>);
    const bool use_beamline_continuation = (std::is_same_v<Pipeline, pipelines::ProtonMinibeam> ||
                                            std::is_same_v<Pipeline, pipelines::CarbonMinibeam>) &&
                                           queue_copper_primary_children;
    auto *beamline_states = use_beamline_continuation
                                ? mem_tracker.allocate<BeamlineContinuation>(history_chunk)
                                : nullptr;
    auto *beamline_resume_input =
        use_beamline_continuation ? mem_tracker.allocate<std::uint32_t>(history_chunk) : nullptr;
    auto *beamline_resume_output =
        use_beamline_continuation ? mem_tracker.allocate<std::uint32_t>(history_chunk) : nullptr;
    auto *beamline_resume_count =
        use_beamline_continuation ? mem_tracker.allocate<std::uint32_t>(1) : nullptr;
    constexpr unsigned beamline_energy_bins = kMetalTransport ? 16 : 128;
    constexpr unsigned beamline_buckets = (kMetalTransport ? 2 : 3) * beamline_energy_bins;
    auto *beamline_histogram =
        use_beamline_continuation ? mem_tracker.allocate<std::uint32_t>(beamline_buckets) : nullptr;
    auto *beamline_offsets =
        use_beamline_continuation ? mem_tracker.allocate<std::uint32_t>(beamline_buckets) : nullptr;
    if (use_beamline_continuation &&
        (!beamline_states || !beamline_resume_input || !beamline_resume_output ||
         !beamline_resume_count || !beamline_histogram || !beamline_offsets))
        throw std::bad_alloc();
    std::vector<sycl::event> beamline_extra_events, beamline_order_events;
    std::cout << "[beamline-continuation] enabled=" << use_beamline_continuation
              << " bytes=" << sizeof(BeamlineContinuation) << " segment=64\n";
    // Kernel closures stay in device memory: work-items read captured views
    // through one uniform pointer instead of a per-work-item stack copy. The
    // in-order queue orders each closure upload before its launch; host
    // staging copies stay alive until the pipeline has drained.
#if !defined(CARBON_INTEL_GPU_AOT) && !defined(MYGO_ADAPTIVECPP_METAL)
    struct ResidentClosureStorage {
        sycl::queue& queue;
        std::vector<std::unique_ptr<std::byte[]>> slabs;
        std::byte* cur_slab{nullptr};
        std::size_t cur_used{0}, cur_cap{0};

        std::byte* alloc_host(std::size_t bytes) {
            constexpr std::size_t kHostBlock = std::size_t{1} << 20;
            if (!cur_slab || cur_used + bytes > cur_cap) {
                cur_cap = std::max(kHostBlock, bytes);
                slabs.push_back(std::make_unique<std::byte[]>(cur_cap));
                cur_slab = slabs.back().get();
                cur_used = 0;
            }
            auto* ptr = cur_slab + cur_used;
            cur_used += bytes;
            return ptr;
        }
        ~ResidentClosureStorage() noexcept {
            try { queue.wait(); } catch (...) {}
        }
    } resident_closure_host{queue, {}, nullptr, 0, 0};
    std::byte* resident_closure_block = nullptr;
    std::size_t resident_closure_used = 0, resident_closure_cap = 0;
#endif
    const auto resident_launch = [&](auto name_tag, auto range, const auto& body) {
        using Name = typename decltype(name_tag)::type;
#if defined(CARBON_INTEL_GPU_AOT) || defined(MYGO_ADAPTIVECPP_METAL)
        // Metal's argument encoder maps captured SYCL pointers to GPU addresses.
        if constexpr (std::is_void_v<Name>) return queue.parallel_for(range, body);
        else return queue.parallel_for<Name>(range, body);
#else
        using Body = std::decay_t<decltype(body)>;
        static_assert(std::is_trivially_copyable_v<Body>);
        constexpr std::size_t kAlign = 256, kBlock = std::size_t{4} << 20;
        const std::size_t bytes = (sizeof(Body) + kAlign - 1) / kAlign * kAlign;
        if (resident_closure_block == nullptr || resident_closure_used + bytes > resident_closure_cap) {
            resident_closure_cap = std::max(kBlock, bytes);
            resident_closure_block = mem_tracker.allocate<std::byte>(resident_closure_cap);
            if (resident_closure_block == nullptr) throw std::bad_alloc();
            resident_closure_used = 0;
        }
        auto* device_body = reinterpret_cast<Body*>(resident_closure_block + resident_closure_used);
        resident_closure_used += bytes;
        auto* staged = resident_closure_host.alloc_host(bytes);
        std::memcpy(staged, static_cast<const void*>(&body), sizeof(Body));
        queue.memcpy(device_body, staged, sizeof(Body));
        const Body* resident_body = device_body;
        if constexpr (std::is_void_v<Name>) {
            if constexpr (std::is_same_v<decltype(range), sycl::nd_range<1>>)
                return queue.parallel_for(range, [resident_body](sycl::nd_item<1> item) { (*resident_body)(item); });
            else
                return queue.parallel_for(range, [resident_body](sycl::id<1> item) { (*resident_body)(item); });
        } else if constexpr (std::is_same_v<decltype(range), sycl::nd_range<1>>)
            return queue.parallel_for<Name>(range, [resident_body](sycl::nd_item<1> item) { (*resident_body)(item); });
        else
            return queue.parallel_for<Name>(range, [resident_body](sycl::id<1> item) { (*resident_body)(item); });
#endif
    };
    std::vector<DoseAtomicT> voxel_dose_device_host;
    std::vector<sycl::event> primary_events;
    primary_events.reserve((compact_minibeam_primary ? 2 : 1) *
                           ((number_of_histories + history_chunk - 1) / history_chunk));

    for (std::size_t hist_offset = 0;
         hist_offset < number_of_histories;
         hist_offset += history_chunk) {
        const auto chunk_count =
            std::min(history_chunk, number_of_histories - hist_offset);
        const auto chunk_global =
            ((chunk_count + local_size - 1) / local_size) * local_size;
        bool beamline_resuming=false;
        std::size_t beamline_lanes=chunk_count;
        unsigned beamline_segment_steps=64;
        std::size_t continuation_lanes=chunk_count;
        unsigned continuation_segment_steps=primary_segment_steps;
        const auto launch_primary_chunk = [&](auto uniform_water_path_tag, auto stage_tag) {
            // kKernelStage names a compiled launch/checkpoint policy.
            // kPrimaryStage below selects the shared physical body: continuation
            // and queued-child launches reuse it without changing process order.
            constexpr int kKernelStage = decltype(stage_tag)::value;
            constexpr bool kQueueCopperChildren =
                kKernelStage == primary_stage::beamline_queued_children;
            constexpr bool kMinibeamCtCache =
                (std::is_same_v<Pipeline, pipelines::ProtonMinibeam> ||
                 std::is_same_v<Pipeline, pipelines::CarbonMinibeam>);
            constexpr bool kSharedCtCell = primary_stage::uses_shared_ct_cell(kKernelStage);
            constexpr bool kLocalProtonCtPath = primary_stage::is_proton_ct(kKernelStage);
            constexpr bool kLocalProtonWaterPath = primary_stage::is_proton_water(kKernelStage);
            constexpr bool kLocalCarbonCtPath = primary_stage::is_carbon_ct(kKernelStage);
            constexpr bool kSpecializedCtPath = kLocalProtonCtPath || kLocalCarbonCtPath;
            constexpr bool kWater = decltype(uniform_water_path_tag)::value;
            constexpr bool kWaterBB = kLocalProtonWaterPath || (BroadBeam && kWater);
            constexpr bool kWaterProton = kWaterBB && std::is_same_v<Pipeline, pipelines::ProtonBroadbeam>;
            constexpr bool kSpecializedBB = kWaterBB || kSpecializedCtPath;
            constexpr bool kPrimaryElasticTotals =
                kLocalProtonCtPath || kLocalProtonWaterPath ||
                (kMinibeamCtCache && std::is_same_v<Pipeline, pipelines::ProtonMinibeam>);
            constexpr bool kSpeciesElasticTotals =
                kLocalCarbonCtPath ||
                (kMinibeamCtCache && std::is_same_v<Pipeline, pipelines::CarbonMinibeam>);
            constexpr bool kBroadBeamCtPath = kSpecializedCtPath;
            // Fold the host-checked projectile (proton / C12).
            constexpr int kFoldZ = (kLocalProtonCtPath || kWaterProton) ? 1 : kLocalCarbonCtPath ? 6 : 0;
            constexpr int kFoldA = (kLocalProtonCtPath || kWaterProton) ? 1 : kLocalCarbonCtPath ? 12 : 0;
            static_assert(!kBroadBeamCtPath || BroadBeam);
            static_assert(!kLocalProtonWaterPath || BroadBeam);
            constexpr bool kContinuation = primary_stage::is_continuation(kKernelStage);
            constexpr bool kResume = primary_stage::is_resume(kKernelStage);
            constexpr int kPrimaryStage = primary_stage::transport_body(kKernelStage, BroadBeam);
            // Only the minibeam water path selects Urban scattering.
            constexpr bool kUniformWaterPrimaryPath = !BroadBeam && kWater;
            constexpr bool kAllowUrban = !BroadBeam;
            constexpr bool kAllowCt = !kWaterBB && !kUniformWaterPrimaryPath;
            constexpr bool kAllowLet = !kLocalProtonWaterPath;
            // Host eligibility requires global Urban for every split beamline.
            // Downstream CT material handling must not select upstream physics.
            constexpr bool kUrbanBeamlinePath =
                kUniformWaterPrimaryPath || kPrimaryStage == primary_stage::beamline;
            const auto ct_runtime_global_urban = global_urban;
            const auto ct_runtime_enable_ct_grid = enable_ct_grid;
            const auto ct_runtime_use_unified_water = use_unified_water;
            const auto ct_runtime_enable_voxel_scoring = enable_voxel_scoring;
            const auto ct_runtime_enable_multiple_scattering = enable_multiple_scattering;
            const auto ct_runtime_enable_inelastic = enable_inelastic;
            const auto ct_runtime_use_schneider_primary_xs = use_schneider_primary_xs;
            const auto ct_runtime_primary_atomic_number = primary_atomic_number;
            const auto ct_runtime_primary_mass_number = primary_mass_number;
            const auto ct_runtime_inverse_mass_number = inverse_mass_number;

            auto submitted = resident_launch(std::type_identity<PrimaryTransportKernel<
                Pipeline, kWater, kKernelStage, BroadBeam>>{},
            sycl::nd_range<1>{
                sycl::range<1>{
                    kKernelStage == primary_stage::beamline_queued_children && use_beamline_continuation
                        ? ((beamline_lanes + local_size - 1) / local_size) * local_size
                        : kResume
                            ? ((continuation_lanes + local_size - 1) / local_size) * local_size
                            : chunk_global},
                sycl::range<1>{local_size}},
            [=](sycl::nd_item<1> item) {
                // Constexpr-selected values remove unused physics branches;
                // the host eligibility test proves their runtime equivalence.
                const auto global_urban = (BroadBeam ? false : ct_runtime_global_urban);
                const auto enable_ct_grid = kSpecializedBB ? kBroadBeamCtPath : ct_runtime_enable_ct_grid;
                const auto use_unified_water = kSpecializedBB ? kWaterBB : ct_runtime_use_unified_water;
                const auto enable_voxel_scoring = kSpecializedBB || ct_runtime_enable_voxel_scoring;
                const auto enable_multiple_scattering = kSpecializedBB || ct_runtime_enable_multiple_scattering;
                const auto enable_inelastic = kSpecializedBB || ct_runtime_enable_inelastic;
                const auto use_schneider_primary_xs = kSpecializedBB || ct_runtime_use_schneider_primary_xs;
                const auto primary_atomic_number = (kFoldZ ? kFoldZ : ct_runtime_primary_atomic_number);
                const auto primary_mass_number = (kFoldA ? kFoldA : ct_runtime_primary_mass_number);
                const auto inverse_mass_number = (kFoldA ? 1.0F / static_cast<float>(kFoldA) : ct_runtime_inverse_mass_number);
                const bool enable_minibeam = BroadBeam ? false : primary_minibeam_enabled;

                const auto lane = item.get_global_linear_id();
                if (lane >= (kKernelStage == primary_stage::beamline_queued_children && use_beamline_continuation
                                 ? beamline_lanes
                                 : kResume ? continuation_lanes : chunk_count)) {
                    return;
                }
#ifdef CARBON_INTEL_GPU_AOT
                const auto& schneider_ct_device_ctx = intel_primary_context->nuclear;
                const auto& unified_device = intel_primary_context->em;
                const auto& condensed_device = intel_primary_context->condensed;
#endif
                auto global_history = hist_offset + lane;
                if constexpr (kPrimaryStage == primary_stage::beamline) {
                    if (beamline_order != nullptr) global_history = hist_offset + beamline_order[lane];
                }

                if constexpr(kKernelStage == primary_stage::beamline_queued_children) {
                    if(use_beamline_continuation && beamline_resuming)global_history=hist_offset+beamline_resume_input[lane];
                }
                const auto continuation_slot=kResume?continuation_input[lane]:static_cast<std::uint32_t>(lane);
                PrimaryMediumEntryState entry{};
                if constexpr(!kResume) {
#include "detail/sycl_primary_beamline.inc"
                }
                if constexpr (kPrimaryStage == primary_stage::beamline) {
                    // Partition all histories, never discard a terminated track.
                    // The two ends cannot overlap: active + inactive <= chunk_count.
                    const bool active = entry.energy_MeV > energy_cutoff_MeV;
                    const auto rank = atomic_add_relaxed<std::uint64_t>(primary_entry_counts[active ? 0 : 1], 1U);
                    primary_medium_entry[active ? rank : chunk_count - 1 - rank] = entry;
                } else {
                    if constexpr(kResume) {
                        entry=continuation_states[continuation_slot].entry;
                        global_history=entry.global_history;
                    } else if constexpr (kPrimaryStage == primary_stage::medium) {
                        entry = primary_medium_entry[water_energy_order ? water_energy_order[lane] : lane];
                        global_history = entry.global_history;
                    }
                const auto rng_history = entry.rng_history;
                const auto spot_seed = entry.spot_seed;
                const auto spot_initial_energy_MeV = entry.spot_initial_energy_MeV;
                auto energy_MeV = entry.energy_MeV;
                auto position_x_mm = entry.position_x_mm;
                auto position_y_mm = entry.position_y_mm;
                auto position_z_mm = entry.position_z_mm;
                auto direction_x = entry.direction_x;
                auto direction_y = entry.direction_y;
                auto direction_z = entry.direction_z;
                auto history_deposited_MeV = 0.0F;
                // Broadbeam: the grid in/out energy ledgers are reduced per
                // history instead of one global atomic per step.
                DeviceReal grid_in_pending_MeV = 0.0F, grid_out_pending_MeV = 0.0F;
                auto grid_split = [&](bool in_grid, float value_MeV) {
                    if (sycl::isfinite(value_MeV) && value_MeV > 0.0F) {
                            if (in_grid) grid_in_pending_MeV += value_MeV;
                            else grid_out_pending_MeV += value_MeV;
                        }
                };
                std::uint64_t local_schneider_rate_queries = 0;
                std::uint32_t steps = 0;
                // Persistent Urban state per primary. Keep the step limiter
                // across physical steps; an entering track starts at a boundary.
                UrbanV2TrackState global_urban_state{};
                bool global_urban_boundary=true;
                const int global_urban_ion=(kUniformWaterPrimaryPath || global_urban)?urban_device.projectile(primary_atomic_number,primary_mass_number):-1;
                int cached_urban_section = -999;
                float cached_urban_density = -1.0F;
                int cached_urban_material = -1;
                // Terminal flags are set only immediately before leaving the
                // transport loop; a continuation checkpoint cannot carry them.
                bool water_urban_escaped_geometry = false;

                DeviceReal pending_primary_depth_MeV = 0.0F;
                int pending_primary_bin = 0;
                DeviceReal pending_primary_voxel_MeV = 0.0F;
                std::size_t pending_primary_voxel = number_of_voxels;
                DeviceReal pending_primary_in_fov_MeV = 0.0F;
                auto flush_primary_in_fov=[&]() {
                    if (pending_primary_in_fov_MeV != 0.0F && in_fov_dose_device != nullptr && pending_primary_bin >= 0 &&
                        pending_primary_bin < static_cast<int>(number_of_bins))
                        atomic_add_relaxed<DepthAtomicT>(in_fov_dose_device[pending_primary_bin], static_cast<DepthAtomicT>(pending_primary_in_fov_MeV));
                    pending_primary_in_fov_MeV = 0.0F;
                };

                float nuclear_tau_remaining = 0.0F;
                HadronicRateCache primary_hadronic_cache;
                bool nuclear_tau_active = false;
                std::uint32_t nuclear_tau_rng_step = 0;
                bool primary_inelastic_occurred = false;
                bool unified_primary_escaped_ct = false;
                UnifiedEmState unified_primary_state;

                std::uint64_t unified_primary_counter=0;
                const int unified_primary_species=unified_device.species_index(primary_atomic_number,primary_mass_number);

                std::uint32_t interaction_section = 0;
                float interaction_density = 0.0F;

                if constexpr(kResume) {
                    const auto& saved=continuation_states[continuation_slot];
                    history_deposited_MeV=saved.history_deposited_MeV;
                    grid_in_pending_MeV=saved.grid_in_pending_MeV;
                    grid_out_pending_MeV=saved.grid_out_pending_MeV;
                    local_schneider_rate_queries=saved.local_schneider_rate_queries;
                    steps=saved.steps;
                    global_urban_state=saved.global_urban_state;
                    global_urban_boundary=saved.global_urban_boundary;
                    pending_primary_depth_MeV=saved.pending_primary_depth_MeV;
                    pending_primary_bin=saved.pending_primary_bin;
                    pending_primary_voxel_MeV=saved.pending_primary_voxel_MeV;
                    pending_primary_voxel=saved.pending_primary_voxel;
                    nuclear_tau_remaining=saved.nuclear_tau_remaining;
                    primary_hadronic_cache=saved.primary_hadronic_cache;
                    nuclear_tau_active=saved.nuclear_tau_active;
                    nuclear_tau_rng_step=saved.nuclear_tau_rng_step;
                    unified_primary_state=saved.unified_primary_state;
                    unified_primary_counter=saved.unified_primary_counter;
                    interaction_section=saved.interaction_section;
                    interaction_density=saved.interaction_density;
                    // select()/select_ct() bind tables to this kernel's view.
                    // A saved kernel-capture address must never be dereferenced
                    // after its launch ends; rebind before any resumed query.
                    if(unified_primary_state.tables)unified_primary_state.tables=&unified_device;
                }
                // A water broadbeam has a single material and density for the entire slice.
                UnifiedEmPoint water_point;
                if constexpr (kWaterBB) {
                    unified_primary_state = unified_device.select(-1, water_density_g_per_cm3, unified_primary_species);
                    water_point = unified_primary_state.point();
                }
                std::uint64_t em_audit_steps_pending=0, em_audit_loss_pending=0;
                float em_audit_loss_mev_pending=0.0F;
                auto flush_em_audit=[&]() {
                    using AuditRef=sycl::atomic_ref<DeviceCounterT,sycl::memory_order::relaxed,sycl::memory_scope::device,sycl::access::address_space::global_space>;
                    if(em_audit_steps_pending)AuditRef(unified_audit[1*kUnifiedEmAuditShards+lane%kUnifiedEmAuditShards]).fetch_add(static_cast<DeviceCounterT>(em_audit_steps_pending));
                    if(unified_audit_loss_mev!=nullptr){
                        if(em_audit_loss_mev_pending>0.0F)
                            atomic_add_relaxed<float>(unified_audit_loss_mev[lane%kUnifiedEmAuditShards], em_audit_loss_mev_pending);
                    } else if(em_audit_loss_pending){
                        AuditRef(unified_audit[3*kUnifiedEmAuditShards+lane%kUnifiedEmAuditShards]).fetch_add(static_cast<DeviceCounterT>(em_audit_loss_pending));
                    }
                    em_audit_steps_pending=0;em_audit_loss_pending=0;em_audit_loss_mev_pending=0.0F;
                };
                unsigned segment_iterations=0;
                const std::uint32_t max_primary_steps = maximum_primary_steps;
                while (energy_MeV > energy_cutoff_MeV && steps < max_primary_steps) {
                    if constexpr(kContinuation) {
                        if(segment_iterations++>=continuation_segment_steps) {
                            auto& saved=continuation_states[continuation_slot];
                            saved.entry=entry;
                            saved.entry.energy_MeV=energy_MeV;
                            saved.entry.position_x_mm=position_x_mm;saved.entry.position_y_mm=position_y_mm;saved.entry.position_z_mm=position_z_mm;
                            saved.entry.direction_x=direction_x;saved.entry.direction_y=direction_y;saved.entry.direction_z=direction_z;
                            saved.history_deposited_MeV=history_deposited_MeV;
                            saved.grid_in_pending_MeV=grid_in_pending_MeV;
                            saved.grid_out_pending_MeV=grid_out_pending_MeV;
                            saved.local_schneider_rate_queries=local_schneider_rate_queries;
                            saved.steps=steps;
                            saved.global_urban_state=global_urban_state;
                            saved.global_urban_boundary=global_urban_boundary;
                            saved.pending_primary_depth_MeV=pending_primary_depth_MeV;
                            saved.pending_primary_bin=pending_primary_bin;
                            saved.pending_primary_voxel_MeV=pending_primary_voxel_MeV;
                            saved.pending_primary_voxel=pending_primary_voxel;
                            saved.nuclear_tau_remaining=nuclear_tau_remaining;
                            saved.primary_hadronic_cache=primary_hadronic_cache;
                            saved.nuclear_tau_active=nuclear_tau_active;
                            saved.nuclear_tau_rng_step=nuclear_tau_rng_step;
                            saved.unified_primary_state=unified_primary_state;
                            saved.unified_primary_counter=unified_primary_counter;
                            saved.interaction_section=interaction_section;
                            saved.interaction_density=interaction_density;
                            flush_primary_in_fov();flush_em_audit();
                            const auto rank=atomic_add_relaxed<std::uint32_t>(*continuation_count, 1);
                            // The host rejects an oversized count before the
                            // next launch; do not write beyond the queue first.
                            if(rank<chunk_count)continuation_output[rank]=continuation_slot;
                            return;
                        }
                    }

                    const auto escaped_z =
                        position_z_mm < 0.0F || position_z_mm >= phantom_length_mm;
                    if (escaped_z) break;
                    if constexpr (kAllowUrban) {
                    if((kUniformWaterPrimaryPath || global_urban) && !((!kUniformWaterPrimaryPath && enable_ct_grid)) &&
                       urban_global_outside_water({position_x_mm,position_y_mm,position_z_mm},
                           {direction_x,direction_y,direction_z},urban_water_half_width_mm,phantom_length_mm)) {
                        water_urban_escaped_geometry=true;break;
                    }
                    }

                    const auto absolute_direction_z = sycl::fabs(direction_z);

                    auto bin = direction_z < 0.0F
                                   ? static_cast<int>(
                                         sycl::ceil(position_z_mm / depth_bin_width_mm)) - 1
                                   : static_cast<int>(
                                         sycl::floor(position_z_mm / depth_bin_width_mm));
                    bool ct_score_cell_valid = false;
                    if constexpr (kSharedCtCell)
                        ct_score_cell_valid = bin >= 0 && bin < static_cast<int>(number_of_bins);
                    bin = sycl::max(0, sycl::min(bin, static_cast<int>(number_of_bins) - 1));

                    auto voxel_x = static_cast<int>(voxel_bins_x / 2);
                    auto voxel_y = static_cast<int>(voxel_bins_y / 2);
                    bool primary_score_cell_valid = false;
                    if ((enable_voxel_scoring)) {
                        const auto x_coordinate =
                            (position_x_mm - voxel_min_x_mm) / voxel_size_x_mm;
                        const auto y_coordinate =
                            (position_y_mm - voxel_min_y_mm) / voxel_size_y_mm;
                        voxel_x = direction_x < 0.0F
                                      ? static_cast<int>(sycl::ceil(x_coordinate)) - 1
                                      : static_cast<int>(sycl::floor(x_coordinate));
                        voxel_y = direction_y < 0.0F
                                      ? static_cast<int>(sycl::ceil(y_coordinate)) - 1
                                      : static_cast<int>(sycl::floor(y_coordinate));
                        primary_score_cell_valid =
                            voxel_x >= 0 && voxel_x < static_cast<int>(voxel_bins_x) &&
                            voxel_y >= 0 && voxel_y < static_cast<int>(voxel_bins_y);
                        if constexpr (kSharedCtCell)
                            ct_score_cell_valid = ct_score_cell_valid &&
                                voxel_x >= 0 && voxel_x < static_cast<int>(voxel_bins_x) &&
                                voxel_y >= 0 && voxel_y < static_cast<int>(voxel_bins_y);
                        voxel_x = sycl::max(
                            0, sycl::min(voxel_x, static_cast<int>(voxel_bins_x) - 1));
                        voxel_y = sycl::max(
                            0, sycl::min(voxel_y, static_cast<int>(voxel_bins_y) - 1));
                    }

                    UrbanVoxelCell scored{};
                    if constexpr (kAllowUrban) {
                    if((kUniformWaterPrimaryPath || global_urban)) {
                        scored=urban_voxel_cell({position_x_mm,position_y_mm,position_z_mm},
                            {direction_x,direction_y,direction_z},{voxel_min_x_mm,voxel_min_y_mm,0},
                            {voxel_max_x_mm,voxel_max_y_mm,phantom_length_mm},
                            {voxel_size_x_mm,voxel_size_y_mm,depth_bin_width_mm},voxel_bins_x,voxel_bins_y,number_of_bins);
                        primary_score_cell_valid = scored.valid;
                        if(scored.valid){voxel_x=scored.ix;voxel_y=scored.iy;bin=scored.iz;}
                    }
                    }
                    const auto voxel_index = static_cast<std::size_t>(bin) * voxel_plane_size +
                                             static_cast<std::size_t>(voxel_y) * voxel_bins_x +
                                             static_cast<std::size_t>(voxel_x);
                    // Clamped indices are safe for material lookup, not for
                    // scoring. Water outside a narrow scorer still transports;
                    // its energy belongs to the outside-grid ledger, not an edge voxel.
                    const auto primary_scoring_voxel = primary_score_cell_valid
                        ? voxel_index : static_cast<std::size_t>(number_of_voxels);

                    auto local_density_g_per_cm3 = water_density_g_per_cm3;
                    std::uint8_t ct_material = 2;
                    auto in_ct = false;
                    std::size_t ct_material_index=0;
                    if constexpr (kAllowCt) {
                    if (((!kUniformWaterPrimaryPath && enable_ct_grid))) {
                        float ct_rho = water_density_g_per_cm3;
                        if constexpr (kSharedCtCell) {
                            // Use the directed, unclamped scoring-cell validity.
                            // The clamped scorer index is read only when inside.
                            in_ct = ct_score_cell_valid;
                            if (in_ct) {
                                ct_rho = ct_density_device[voxel_index];
                                ct_material = ct_material_device[voxel_index];
                            }
                        } else {
                        in_ct = ct_sample(position_x_mm, position_y_mm, position_z_mm,
                                          ct_origin_x, ct_origin_y, ct_origin_z, ct_spacing_x,
                                          ct_spacing_y, ct_spacing_z, ct_nx, ct_ny, ct_nz,
                                          ct_density_device, ct_material_device, ct_rho,
                                          ct_material, direction_x, direction_y, direction_z, kMinibeamCtCache ? &ct_material_index : nullptr);
                        }
                        if (in_ct) {
                            local_density_g_per_cm3 = ct_rho;
                        }
                    }

                    // Mirror secondary CT escape: the EM package has no exterior material.
                    if(((!kUniformWaterPrimaryPath && enable_ct_grid)) && !in_ct) {
                        unified_primary_escaped_ct=true;
                        break;
                    }
                    }

                    float step_mm = 0.0F;
                    UnifiedEmPointStep unified_primary_pre;
                    UnifiedEmPoint unified_primary_point;
                    auto unified_count=[&](int index,std::uint64_t count=1){
                        if(count==0)return; // zero-increment diagnostics must not touch globals
                        {
                                sycl::atomic_ref<DeviceCounterT,sycl::memory_order::relaxed,sycl::memory_scope::device,sycl::access::address_space::global_space> a(unified_audit[static_cast<std::size_t>(index)*kUnifiedEmAuditShards+lane%kUnifiedEmAuditShards]);a.fetch_add(static_cast<DeviceCounterT>(count));
                            }
                    };
                    {
                        const int section=((!kUniformWaterPrimaryPath && enable_ct_grid))?(in_ct?int(ct_material):-2):-1;
                        if constexpr (kWaterBB) {
                            unified_primary_point = water_point;
                        } else {
                            if(!unified_primary_state.valid || unified_primary_state.section!=section ||
                               unified_primary_state.density!=local_density_g_per_cm3)
                            {
                                primary_hadronic_cache.valid=false;
                                if constexpr(kSharedCtCell && (kLocalProtonCtPath || kLocalCarbonCtPath))
                                    unified_primary_state=unified_device.select_ct(section,local_density_g_per_cm3,unified_primary_species,voxel_index);
                                else if constexpr(kMinibeamCtCache)
                                    unified_primary_state=unified_device.select_ct(section,local_density_g_per_cm3,unified_primary_species,ct_material_index);
                                else unified_primary_state=unified_device.select(section,local_density_g_per_cm3,unified_primary_species);
                            }
                        }
                        const bool covered = kWaterBB
                            ? unified_primary_state.valid && unified_primary_point.covers(energy_MeV)
                            : unified_primary_state.covers(energy_MeV);
                        if (!covered) {
                            record_unified_em_failure(unified_failure_count,unified_failure_records,1,section,primary_atomic_number,primary_mass_number,energy_MeV,local_density_g_per_cm3,0);
                            unified_count(0);break;}
                        if constexpr (!kWaterBB)
                            unified_primary_point = unified_primary_state.point();
                        unified_primary_pre=unified_primary_point.prepare(energy_MeV);
                        // Geometry and shared nuclear optical depth compete with
                        // the unrestricted residual-range/mean-loss proposal.
                        step_mm=unified_primary_point.loss_step(energy_MeV,
                            unified_primary_pre,maximum_mean_loss_fraction);
                    }

                    // Non-Urban CT steps must honor the configured physical
                    // cap before face/collision competition. Urban already
                    // receives the same cap in its proposal below.
                    if constexpr(BroadBeam) if (enable_ct_grid && !(kUniformWaterPrimaryPath || global_urban))
                        step_mm=sycl::fmin(step_mm,maximum_step_mm);

                    if (!(kUniformWaterPrimaryPath || global_urban) && absolute_direction_z >= 1.0e-6F) {
                        const auto boundary_z_mm =
                            direction_z < 0.0F
                                ? static_cast<float>(bin) * depth_bin_width_mm
                                : static_cast<float>(bin + 1) * depth_bin_width_mm;
                        const auto dz_step = (boundary_z_mm - position_z_mm) / direction_z;
                        if (dz_step > 0.0F) {
                            step_mm = sycl::fmin(step_mm, dz_step);
                        }
                    }
                    CtFaceClampResult ct_clamp_res{step_mm, false, 0};
                    if constexpr (kAllowCt) {
                    if (!(kUniformWaterPrimaryPath || global_urban) && ((!kUniformWaterPrimaryPath && enable_ct_grid)) && in_ct) {
                        ct_clamp_res = clamp_step_to_ct_faces_exact(
                            step_mm, position_x_mm, position_y_mm, position_z_mm,
                            direction_x, direction_y, direction_z, ct_origin_x,
                            ct_origin_y, ct_origin_z, ct_spacing_x, ct_spacing_y,
                            ct_spacing_z, ct_nx, ct_ny, ct_nz);
                        step_mm = ct_clamp_res.step_mm;
                    }
                    }

                    UrbanGlobalProposal global_urban_proposal{};
                    UrbanPlaneProposal condensed_plane{};
                    bool condensed_prepared=false;
                    CorrelatedScatteringStep global_urban_scattering{};
                    int global_urban_material=-1;
                    if constexpr (kAllowUrban) {
                    if((kUniformWaterPrimaryPath || global_urban)) {
                        const auto cell=in_ct?urban_voxel_cell(
                            {position_x_mm,position_y_mm,position_z_mm},{direction_x,direction_y,direction_z},
                            {ct_origin_x,ct_origin_y,ct_origin_z},
                            {ct_origin_x+ct_nx*ct_spacing_x,ct_origin_y+ct_ny*ct_spacing_y,ct_origin_z+ct_nz*ct_spacing_z},
                            {ct_spacing_x,ct_spacing_y,ct_spacing_z},ct_nx,ct_ny,ct_nz):
                            // Inside the water ROI the scoring cell already has the same faces.
                            // CT continuations keep their separate material lookup.
                            ((!kContinuation || primary_stage::is_water_mb(kKernelStage)) && scored.valid) ? scored :
                            urban_global_water_cell({position_x_mm,position_y_mm,position_z_mm},
                                {direction_x,direction_y,direction_z},{voxel_min_x_mm,voxel_min_y_mm,0},
                                {voxel_max_x_mm,voxel_max_y_mm,phantom_length_mm},
                                {voxel_size_x_mm,voxel_size_y_mm,depth_bin_width_mm},voxel_bins_x,voxel_bins_y,number_of_bins,
                                urban_water_half_width_mm);
                        const int urban_sec = in_ct ? int(ct_material) : -1;
                        if (urban_sec != cached_urban_section || local_density_g_per_cm3 != cached_urban_density) {
                            cached_urban_material = urban_device.material(urban_sec, local_density_g_per_cm3);
                            cached_urban_section = urban_sec;
                            cached_urban_density = local_density_g_per_cm3;
                        }
                        global_urban_material = cached_urban_material;
                        // Lifetime includes proposal, nuclear shortening and
                        // final Urban sampling below; never stored in a queue.
                        urban_global_prepare(global_urban_proposal, urban_device,global_urban_material,global_urban_ion,
                            energy_MeV,sycl::fmin(step_mm,maximum_step_mm),
                            {position_x_mm,position_y_mm,position_z_mm},{direction_x,direction_y,direction_z},
                            cell,global_urban_boundary,global_urban_state,spot_seed,rng_history,steps,
                            local_density_g_per_cm3,
                            &unified_primary_point,nullptr,&unified_primary_pre);
                        if(!global_urban_proposal.valid) {
                            record_unified_em_failure(unified_failure_count,unified_failure_records,70,
                                in_ct?int(ct_material):-1,primary_atomic_number,primary_mass_number,energy_MeV,local_density_g_per_cm3,step_mm);
                            unified_count(0);break;
                        }
                        step_mm=global_urban_proposal.true_path;
                    }
                    }
                    float accepted_loss_path_mm = step_mm;
                    bool urban_range_limited = false;
                    bool inelastic_this_step = false;
                    // Elastic candidates are resolved only by the configured CT/water bank.
                    bool ct_elastic_this_step = false;
                    if ((enable_inelastic) &&
                        energy_MeV > energy_cutoff_MeV) {
                        const auto cur_e_u = energy_MeV * inverse_mass_number;
                        if ((use_schneider_primary_xs)) {
                            if (in_ct || ((kUniformWaterPrimaryPath || use_unified_water))) {
                                const std::uint32_t section_id = ((kUniformWaterPrimaryPath || use_unified_water)) ? 255U : static_cast<std::uint32_t>(
                                    sycl::min(static_cast<std::uint32_t>(ct_material), 24U));
                                // SCHNRATE v3 masked partials also drive target
                                // selection. Convert the mass-specific total to
                                // a macroscopic hazard (mm^-1) using density once.
                                const float mass_rate = [&]() {
                                    if constexpr (kLocalProtonWaterPath) {
                                        return static_cast<float>(schneider_ct_device_ctx.water_primary_rates.total_rate(0, cur_e_u));
                                    } else {
                                        return schneider_ct_device_ctx.primary_total_rate(section_id, cur_e_u);
                                    }
                                }();
                                // Density enters exactly once, in the total
                                // hazard; target fractions from the sampler CDF
                                // are density-independent.
                                // All-ion elastic hazard: same optical-depth
                                // competition as inelastic; the branch below
                                // splits them exclusively, so no double counting.
                                float macro_el_ct = 0.0F;
                                const bool elastic_armed = use_all_elastic;
                                if (elastic_armed) {
                                    const float rate=all_elastic.template transport_total_rate<kPrimaryElasticTotals,kSpeciesElasticTotals>(primary_elastic_projectile,((kUniformWaterPrimaryPath || use_unified_water))?25:section_id,cur_e_u);
                                    if(rate<0) {
                                        atomic_add_relaxed<std::uint32_t>(elastic_audit[2], 1);
                                    atomic_add_relaxed<std::uint32_t>(elastic_audit[4], 1);
                                        break;
                                    }
                                    macro_el_ct=local_density_g_per_cm3*rate;
                                }
                                float macro_inelastic = local_density_g_per_cm3 * mass_rate;
                                {
                                // Cache only the process whose post-step acceptance uses
                                // this rate. Elastic retains its own local hazard and must
                                // never enter the inelastic acceptance denominator.
                                macro_inelastic = (enable_inelastic)
                                    ? primary_hadronic_cache.update(cur_e_u, macro_inelastic)
                                    : 0.0F;
                                }
                                const float macro_tot = macro_inelastic + macro_el_ct;
                                ++local_schneider_rate_queries;

                                // One dimensionless optical depth competes with
                                // the combined hazard. Draw only for a new clock;
                                // material crossings retain its residual. Select
                                // exactly one process after locating a candidate.
                                float u_nuc = 1.0F;
                                if (!nuclear_tau_active) {
                                    u_nuc = rng::uniform01(
                                        spot_seed, rng_history, nuclear_tau_rng_step++, 8);
                                }
                                if constexpr(!BroadBeam) if(condensed_device.nodes) {
                                    // Preview exactly the existing clock initialization;
                                    // the shared consumer below owns and updates it.
                                    const float tau=nuclear_tau_active?nuclear_tau_remaining:
                                        -std::log(std::max(u_nuc,1.0e-12F));
                                    condensed_plane=condensed_plane_prepare(condensed_device,
                                        global_urban_proposal,spot_seed,rng_history,steps,
                                        macro_tot,tau);
                                    condensed_prepared=true;
                                    if(!global_urban_proposal.valid) {
                                        record_unified_em_failure(unified_failure_count,unified_failure_records,70,
                                            -1,primary_atomic_number,primary_mass_number,energy_MeV,
                                            local_density_g_per_cm3,accepted_loss_path_mm);
                                        unified_count(0);break;
                                    }
                                    accepted_loss_path_mm=global_urban_proposal.true_path;
                                }
                                const bool collision = consume_schneider_optical_depth_segment(
                                    nuclear_tau_remaining, nuclear_tau_active,
                                    accepted_loss_path_mm, macro_tot, u_nuc);
                                bool elastic_branch = false;
                                if (collision && elastic_armed && macro_tot > 0.0F) {
                                    const float u_br_el = rng::uniform01(
                                        spot_seed, rng_history, steps, 9);
                                    elastic_branch = (u_br_el * macro_tot < macro_el_ct);
                                }
                                if (elastic_branch) {
                                    ct_elastic_this_step = true;
                                    interaction_section = section_id;
                                    interaction_density = local_density_g_per_cm3;
                                } else if (collision && (enable_inelastic)) {
                                    schneider_diag_increment_device(
                                        schneider_diag_device,
                                        SchneiderDiagSlot::PrimaryHazards);
                                    if (schneider_inelastic_device != nullptr) {
                                        atomic_add_relaxed<DeviceCounterT>(*schneider_inelastic_device, 1U);
                                    }

                                    inelastic_this_step = true;
                                    interaction_section = section_id;
                                    interaction_density = local_density_g_per_cm3;
                                }
                            }
                        }
                    }

                    if constexpr(!BroadBeam) if(condensed_device.nodes && !condensed_prepared) {
                        condensed_plane=condensed_plane_prepare(condensed_device,global_urban_proposal,
                            spot_seed,rng_history,steps);
                        if(!global_urban_proposal.valid) {
                            record_unified_em_failure(unified_failure_count,unified_failure_records,70,
                                -1,primary_atomic_number,primary_mass_number,energy_MeV,
                                local_density_g_per_cm3,accepted_loss_path_mm);
                            unified_count(0);break;
                        }
                        accepted_loss_path_mm=global_urban_proposal.true_path;
                    }
                    if constexpr (kAllowUrban) {
                    if((kUniformWaterPrimaryPath || global_urban)) {
                        global_urban_scattering=condensed_plane_finalize(global_urban_proposal,condensed_plane,accepted_loss_path_mm,
                            spot_seed,rng_history,steps);
                        if (condensed_plane.failed) {
                            record_unified_em_failure(unified_failure_count, unified_failure_records, 71,
                                -1, primary_atomic_number, primary_mass_number, energy_MeV,
                                local_density_g_per_cm3, accepted_loss_path_mm);
                            unified_count(0);break;
                        }
                        const int reason=urban_step_field_reason(global_urban_scattering);
                        if(reason) {
                            record_unified_em_failure(unified_failure_count,unified_failure_records,80+reason,
                                in_ct?int(ct_material):-1,primary_atomic_number,primary_mass_number,energy_MeV,local_density_g_per_cm3,accepted_loss_path_mm);
                            unified_count(0);break;
                        }
                        step_mm=global_urban_scattering.final_geom_path_mm;
                        urban_range_limited=global_urban_scattering.range_terminal;
                    }
                    }
                    // Diagnostic only: CT face clamping above guarantees the
                    // segment stays in its starting CT voxel. Do not score a
                    // laterally escaped segment into a clamped edge voxel.

                    float deposited_MeV = 0.0F;
                    if (urban_range_limited) deposited_MeV = energy_MeV;
                    if(!urban_range_limited){
                        // Step-keyed fluctuation stream: draw j of this step is SplitMix64
                        // output j+1 from a Philox key of (history, step-start counter).
                        // The counter still advances once per draw, so keys never repeat.
                        auto loss_state = rng::fluctuation_step_key(
                            spot_seed, rng_history, unified_primary_counter);
                        auto unified_uniform = [&]() {
                            ++unified_primary_counter;
                            return rng::next_splitmix_unit24(loss_state);
                        };
                        auto draw=[&](){
                            // Reuse this step's point without changing the fluctuation sampler.
                            if constexpr (kSpecializedBB)
                                return unified_em_loss<kLocalProtonCtPath || kWaterProton, true, kSpecializedCtPath>(
                                    unified_primary_state, energy_MeV, accepted_loss_path_mm,
                                    enable_energy_straggling, unified_primary_pre, unified_uniform,
                                    &unified_primary_point);
                            else return unified_em_loss<kPrimaryStage == primary_stage::full_transport_nonion>(
                                unified_primary_state, energy_MeV, accepted_loss_path_mm,
                                enable_energy_straggling, unified_primary_pre,
                                unified_uniform);
                        }();
                        if(!draw.valid){
                            record_unified_em_failure(
                                unified_failure_count, unified_failure_records,
                                20 + static_cast<int>(draw.failure_stage),
                                unified_primary_state.section,
                                primary_atomic_number, primary_mass_number,
                                energy_MeV, local_density_g_per_cm3,
                                accepted_loss_path_mm, draw.mean,
                                draw.variance, draw.tmax);
                            unified_count(0);break;}
                        deposited_MeV=draw.loss;++em_audit_steps_pending;
                        if(unified_audit_loss_mev!=nullptr) em_audit_loss_mev_pending+=draw.loss;
                        else em_audit_loss_pending+=static_cast<std::uint64_t>(draw.loss*1e6f);
                    }
                    if (enable_minibeam) {
                        deposited_MeV = sycl::fmin(
                            energy_MeV,
                            deposited_MeV);
                    }
                    auto local_voxel_deposit_MeV = deposited_MeV;
                    if constexpr (kAllowLet) {
                    if (let_numerator_device && letd_estimator == LetdEstimator::EnergyDeposition) {
                        // Reuse the dose scorer's step voxel, including its face
                        // ownership, rather than locating the same step again.
                        if (primary_scoring_voxel < number_of_voxels)
                            score_deposition_let(let_numerator_device, let_denominator_device,
                                primary_scoring_voxel, deposited_MeV, accepted_loss_path_mm);
                    } else if (let_numerator_device) {
                        const auto cell = urban_voxel_cell(
                            {position_x_mm, position_y_mm, position_z_mm},
                            {direction_x, direction_y, direction_z},
                            {voxel_min_x_mm, voxel_min_y_mm, 0},
                            {voxel_max_x_mm, voxel_max_y_mm, phantom_length_mm},
                            {voxel_size_x_mm, voxel_size_y_mm, depth_bin_width_mm},
                            voxel_bins_x, voxel_bins_y, number_of_bins);
                        if (cell.valid) {
                            const auto v = (cell.iz * voxel_bins_y + cell.iy) * voxel_bins_x + cell.ix;
                            score_electronic_let(let_numerator_device, let_denominator_device,
                                v, unified_primary_state.point().unrestricted_electronic_stopping(energy_MeV),
                                accepted_loss_path_mm);
                        }
                    }
                    }
                    if (bin != pending_primary_bin) {
                        if (pending_primary_depth_MeV > 0.0F) {
                            atomic_add_relaxed<DepthAtomicT>(dose_device[pending_primary_bin], static_cast<DepthAtomicT>(pending_primary_depth_MeV));
                            pending_primary_depth_MeV = 0.0F;
                        }

                        flush_primary_in_fov();
                        pending_primary_bin = bin;
                    }
                    if ((enable_voxel_scoring) && primary_scoring_voxel != pending_primary_voxel) {
                        if (pending_primary_voxel_MeV > 0.0F && pending_primary_voxel < static_cast<std::size_t>(number_of_voxels)) {
                            atomic_add_relaxed<DoseAtomicT>(voxel_dose_device[pending_primary_voxel], static_cast<DoseAtomicT>(pending_primary_voxel_MeV));

                        }
                        pending_primary_voxel_MeV = 0.0F;

                        pending_primary_voxel = primary_scoring_voxel;
                    }

                    // Score the ionization loss locally in depth and voxel scorers.
                    pending_primary_depth_MeV += deposited_MeV;
                    if (enable_voxel_scoring && primary_score_cell_valid) {
                        pending_primary_voxel_MeV += local_voxel_deposit_MeV;

                        if (in_fov_dose_device != nullptr && pending_primary_bin >= 0 &&
                            pending_primary_bin < static_cast<int>(number_of_bins)) {
                            pending_primary_in_fov_MeV += deposited_MeV;
                        }
                    }
                    history_deposited_MeV += deposited_MeV;
                    grid_split(
                        enable_voxel_scoring && primary_score_cell_valid,
                        deposited_MeV);

                    const float seg_dir_x = direction_x;
                    const float seg_dir_y = direction_y;
                    const float seg_dir_z = direction_z;
                    Direction3F water_scattering_displacement{
                        0.0F, 0.0F, 0.0F};

                    if ((enable_multiple_scattering)) {
                        auto radiation_length_g_per_cm2 =
                            static_cast<float>(active_water_radiation_length);
                        if (((!kUniformWaterPrimaryPath && enable_ct_grid)) && in_ct && (enable_ct_material_mcs)) {
                            radiation_length_g_per_cm2 = static_cast<float>(
                                select_transport_radiation_length_g_per_cm2(
                                    true, in_ct, ct_material,
                                    (enable_ct_material_mcs),
                                    water_radiation_length_g_per_cm2));
                        }
                        // Urban has already sampled the accepted step; reuse
                        // that endpoint. The FE branch samples its own endpoint
                        // only when the primary is not on the Urban route.
                        if constexpr (kAllowUrban) {
                        if((kUniformWaterPrimaryPath || global_urban)) {
                            direction_x=global_urban_scattering.direction.x;
                            direction_y=global_urban_scattering.direction.y;
                            direction_z=global_urban_scattering.direction.z;
                            water_scattering_displacement=global_urban_scattering.displacement_mm;
                            global_urban_state=global_urban_proposal.state;
                            urban_global_count(urban_step_counts,global_urban_ion,false);
                        } else if (primary_fermi_eyges
                        ) {
                            const auto correlated =
                                ion_fermi_eyges_transport_step(
                                    Direction3F{direction_x, direction_y,
                                                direction_z},
                                    energy_MeV, primary_atomic_number,
                                    primary_mass_number, deposited_MeV, step_mm,
                                    c12_fermi_eyges_max_segment_mm,
                                    local_density_g_per_cm3,
                                    radiation_length_g_per_cm2, spot_seed,
                                    rng_history,
                                    static_cast<std::uint64_t>(steps), 40U,
                                    primary_fe_mass_per_u);

                            direction_x = correlated.direction.x;
                            direction_y = correlated.direction.y;
                            direction_z = correlated.direction.z;
                            water_scattering_displacement =
                                correlated.displacement_mm;
                        }
                        } else if (primary_fermi_eyges) {
                            const auto correlated =
                                ion_fermi_eyges_transport_step(
                                    Direction3F{direction_x, direction_y,
                                                direction_z},
                                    energy_MeV, primary_atomic_number,
                                    primary_mass_number, deposited_MeV, step_mm,
                                    c12_fermi_eyges_max_segment_mm,
                                    local_density_g_per_cm3,
                                    radiation_length_g_per_cm2, spot_seed,
                                    rng_history,
                                    static_cast<std::uint64_t>(steps), 40U,
                                    primary_fe_mass_per_u);

                            direction_x = correlated.direction.x;
                            direction_y = correlated.direction.y;
                            direction_z = correlated.direction.z;
                            water_scattering_displacement =
                                correlated.displacement_mm;
                        }
                    }

                    position_x_mm += seg_dir_x * step_mm +
                        water_scattering_displacement.x;
                    position_y_mm += seg_dir_y * step_mm +
                        water_scattering_displacement.y;
                    position_z_mm += seg_dir_z * step_mm +
                        water_scattering_displacement.z;
                    if constexpr (kAllowUrban) {
                    if((kUniformWaterPrimaryPath || global_urban)) {
                        global_urban_boundary=global_urban_scattering.boundary_crossed;
                        const auto p=urban_voxel_snap_endpoint(global_urban_proposal.cell,step_mm,
                            {position_x_mm,position_y_mm,position_z_mm});
                        position_x_mm=p.x;position_y_mm=p.y;position_z_mm=p.z;
                        if(condensed_plane.used){position_x_mm=condensed_plane.endpoint.x;
                            position_y_mm=condensed_plane.endpoint.y;position_z_mm=condensed_plane.endpoint.z;}

                    }
                    }

                    if constexpr (kAllowCt) {
                    if (!(kUniformWaterPrimaryPath || global_urban) && ((!kUniformWaterPrimaryPath && enable_ct_grid)) && in_ct && ct_clamp_res.hit_face && !inelastic_this_step && !ct_elastic_this_step) {
                        if ((ct_clamp_res.axis_mask & 1) != 0 && sycl::fabs(seg_dir_x) > 1.0e-6F) {
                            const float fx = (position_x_mm - ct_origin_x) / ct_spacing_x;
                            const int face_x = static_cast<int>(sycl::round(fx));
                            const float b_x = ct_origin_x + static_cast<float>(face_x) * ct_spacing_x;
                            position_x_mm = sycl::nextafter(b_x, seg_dir_x > 0.0F ? 1.0e30F : -1.0e30F);
                        }
                        if ((ct_clamp_res.axis_mask & 2) != 0 && sycl::fabs(seg_dir_y) > 1.0e-6F) {
                            const float fy = (position_y_mm - ct_origin_y) / ct_spacing_y;
                            const int face_y = static_cast<int>(sycl::round(fy));
                            const float b_y = ct_origin_y + static_cast<float>(face_y) * ct_spacing_y;
                            position_y_mm = sycl::nextafter(b_y, seg_dir_y > 0.0F ? 1.0e30F : -1.0e30F);
                        }
                        if ((ct_clamp_res.axis_mask & 4) != 0 && sycl::fabs(seg_dir_z) > 1.0e-6F) {
                            const float fz = (position_z_mm - ct_origin_z) / ct_spacing_z;
                            const int face_z = static_cast<int>(sycl::round(fz));
                            const float b_z = ct_origin_z + static_cast<float>(face_z) * ct_spacing_z;
                            position_z_mm = sycl::nextafter(b_z, seg_dir_z > 0.0F ? 1.0e30F : -1.0e30F);
                        }
                    }
                    }

                    if (!(kUniformWaterPrimaryPath || global_urban) && absolute_direction_z >= 1.0e-6F) {
                        const auto boundary_z_mm =
                            direction_z < 0.0F
                                ? static_cast<float>(bin) * depth_bin_width_mm
                                : static_cast<float>(bin + 1) * depth_bin_width_mm;
                        if (sycl::fabs(boundary_z_mm - position_z_mm) <= 1.0e-5F) {
                            position_z_mm = sycl::nextafter(
                                boundary_z_mm,
                                direction_z > 0.0F ? 1.0e30F : -1.0e30F);
                        }
                    }

                    energy_MeV -= deposited_MeV;


                    // Elastic endpoint: the all-ion bank supplies target-specific TOPAS
                    // samples. Supported recoils are queued; below-cutoff energy is scored locally.
                    if((use_all_elastic) && ct_elastic_this_step && energy_MeV>energy_cutoff_MeV &&
                       all_elastic.template transport_total_rate<kPrimaryElasticTotals,kSpeciesElasticTotals>(primary_elastic_projectile,((kUniformWaterPrimaryPath || use_unified_water))?25:interaction_section,energy_MeV*inverse_mass_number)==0) {
                        ct_elastic_this_step=false;
                        atomic_add_relaxed<std::uint32_t>(elastic_audit[10], 1);
                    }
                    if (use_all_elastic && ct_elastic_this_step &&
                        energy_MeV > energy_cutoff_MeV) {
                        const float u_tgt = rng::uniform01(
                            spot_seed, rng_history, steps, 12);
                        const auto draw = all_elastic.draw(primary_elastic_projectile,
                            ((kUniformWaterPrimaryPath || use_unified_water))?25:interaction_section,energy_MeV,direction_x,direction_y,direction_z,
                            u_tgt,rng::uniform01(spot_seed,rng_history,steps,70),
                            rng::uniform01(spot_seed,rng_history,steps,71),rng::uniform01(spot_seed,rng_history,steps,11));
                        if(!draw.valid) {
                            atomic_add_relaxed<std::uint32_t>(elastic_audit[2], 1);
                                    atomic_add_relaxed<std::uint32_t>(elastic_audit[5], 1);
                            break;
                        }
                        const int target_z=draw.target_z;
                        const int target_idx=carbon::elastic_target_index_from_z(target_z);
                        const int target_a=draw.target_a;
                        if (target_idx >= 0) {
                            const auto scat=draw.outcome;
                            atomic_add_relaxed<std::uint32_t>(elastic_audit[0], 1);
                            energy_MeV = scat.projectile_ke_MeV;
                            direction_x = scat.proj_dir_x;
                            direction_y = scat.proj_dir_y;
                            direction_z = scat.proj_dir_z;
                            if ((carbon::get_charged_species_idx(target_z,target_a)>=0 ||
                                 recoil_stopping.projectile(target_z,target_a)>=0) && enable_secondary_transport &&
                                scat.recoil_ke_MeV > energy_cutoff_MeV &&
                                secondary_queue_device != nullptr) {
                                // Elastic recoil born accounting: mirrors the
                                // inelastic born/queued pair so the born
                                // conservation gate stays exact.
                                schneider_diag_increment_device(
                                    schneider_diag_device,
                                    SchneiderDiagSlot::PrimaryChargedBorn);
                                auto count_ref = sycl::atomic_ref<
                                    uint32_t, sycl::memory_order::relaxed,
                                    sycl::memory_scope::device,
                                    sycl::access::address_space::global_space>(
                                    *secondary_count_device);
                                const auto base_idx = count_ref.fetch_add(1U);
                                if (base_idx < max_secondaries) {
                                    SecondaryParticle proton{};
                                    proton.z = target_z;
                                    proton.a = target_a;
                                    if(carbon::get_charged_species_idx(target_z,target_a)<0)proton.generation=max_secondary_inelastic_generations;
                                    proton.energy_MeV = scat.recoil_ke_MeV;
                                    proton.pos_x_mm = position_x_mm;
                                    proton.pos_y_mm = position_y_mm;
                                    proton.pos_z_mm = position_z_mm;
                                    proton.dir_x = scat.recoil_dir_x;
                                    proton.dir_y = scat.recoil_dir_y;
                                    proton.dir_z = scat.recoil_dir_z;
                                    proton.weight = 1.0F;
                                    proton.parent_history = global_history;
                                    proton.rng_stream = rng::child_stream(
                                        rng::primary_descendant_stream(spot_seed, rng_history), rng::branch_tag(
                                            rng::branch_role_primary_charged, steps));
                                    secondary_queue_device[base_idx] = proton;
                                    atomic_add_relaxed<float>(elastic_energy[1], scat.recoil_ke_MeV);
                                    schneider_diag_increment_device(
                                        schneider_diag_device,
                                        SchneiderDiagSlot::PrimaryChargedQueued);
                                    if (ion_species_energy_device != nullptr) {
                                        ion_record_queued_secondary_birth_device(
                                            ion_species_energy_device, proton.z, proton.a,
                                            proton.energy_MeV);
                                    }
                                } else if (secondary_overflow_count_device != nullptr) {
                                    atomic_add_relaxed<uint32_t>(*secondary_overflow_count_device, 1U);
                                    atomic_add_relaxed<float>(elastic_energy[2], scat.recoil_ke_MeV);atomic_add_relaxed<std::uint32_t>(elastic_audit[11], 1);
                                    atomic_add_relaxed<float>(*secondary_overflow_energy_device, scat.recoil_ke_MeV);
                                }
                            } else if(scat.recoil_ke_MeV>energy_cutoff_MeV) {
                                atomic_add_relaxed<std::uint32_t>(elastic_audit[3], 1);
                                hist_energy_add_device(hist_energy_ledger_device, kHistUntrackedNuclear, global_history, static_cast<DeviceReal>(scat.recoil_ke_MeV));
                            } else if (scat.recoil_ke_MeV > 0.0F) {
                                if (enable_voxel_scoring && primary_score_cell_valid) {
                                    pending_primary_voxel_MeV += scat.recoil_ke_MeV;
                                }
                                history_deposited_MeV += scat.recoil_ke_MeV;
                                atomic_add_relaxed<float>(elastic_energy[0], scat.recoil_ke_MeV);
                                pending_primary_depth_MeV += scat.recoil_ke_MeV;
                                grid_split(enable_voxel_scoring && primary_score_cell_valid,scat.recoil_ke_MeV);
                            }
                        }
                    }

                    if ((use_schneider_primary_xs) && (in_ct || ((kUniformWaterPrimaryPath || use_unified_water))) && inelastic_this_step) {

                        // Production Schneider CT primary inelastic collision.
                        // Exact (C12, target_Z) channel, bounded energy domain,
                        // stochastic bracketing. Tag 15 drives the bracket
                        // choice, tag 16 the intra-node event pick.
                        const float cur_primary_e_u = energy_MeV * inverse_mass_number;
                        const float u_target = rng::uniform01(spot_seed, rng_history, steps, 14);
                        // v3: masked draw from the same partials as the hazard.
                        // A non-positive result (masked hazard fired but
                        // slowing emptied every channel before the collision
                        // point) is a primary post-EM null collision: no
                        // package query, track continues, never
                        // UnsupportedTargets.
                        int target_z = 0;
                        {
                            const auto masked = [&]() {
                                if constexpr (kLocalProtonWaterPath) {
                                    const auto wr = schneider_ct_device_ctx.water_primary_rates.evaluate(0, cur_primary_e_u);
                                    SchneiderMaskedRates out{};
                                    for (std::size_t t = 0; t < 13; ++t) {
                                        out.partials[t] = static_cast<float>(wr.partials[t]);
                                        out.total += out.partials[t];
                                    }
                                    return out;
                                } else {
                                    return schneider_ct_device_ctx.primary_rates(
                                        interaction_section, cur_primary_e_u);
                                }
                            }();
                            target_z = sample_masked_schneider_target_device(
                                masked.partials, u_target);
                            {
                            // Dedicated dimension 44; do not reuse source, loss,
                            // target or event variates.
                            const bool accepted = primary_hadronic_cache.accept(
                                interaction_density * masked.total,
                                rng::uniform01(spot_seed, rng_history, steps, 44));
                            // Candidate-only: rejected proposal reuses the
                            // existing energy-preserving post-EM null route.
                            if (!accepted) target_z = 0;
                            }
                        }
                        if (target_z <= 0) {
                            // Null collision: retain the surviving track and complete this EM step.
                            inelastic_this_step = false;
                            schneider_diag_increment_device(
                                schneider_diag_device,
                                SchneiderDiagSlot::PrimaryPostEmNullCollisions);
                            schneider_float_add_device(
                                schneider_float_device,
                                SchneiderFloatSlot::PostEmNullEnergy,
                                sycl::fmax(0.0F, energy_MeV));
                        } else {

                        const float u_bracket = rng::uniform01(spot_seed, rng_history, steps, 15);
                        const float u_event = rng::uniform01(spot_seed, rng_history, steps, 16);
                        const auto primary_lookup = cinel03_lookup_event_device(
                            schneider_ct_device_ctx.primary_energy_nodes,
                            schneider_ct_device_ctx.primary_node_count,
                            schneider_ct_device_ctx.primary_event_offsets,
                            schneider_ct_device_ctx.primary_event_indices,
                            schneider_ct_device_ctx.primary_total_events,
                            primary_atomic_number, primary_mass_number, target_z,
                            cur_primary_e_u,
                            u_bracket, u_event);
                        schneider_record_lookup_device(schneider_diag_device,
                                                       schneider_float_device,
                                                       true, primary_lookup,
                                                       energy_MeV);

                        if (primary_lookup.status != Cinel03LookupStatus::Hit) {
                            // Log the current SCHNRATE v3 masked total at this
                            // vertex energy, converting to mm^-1 with density
                            // once. This query does not alter the live clock.
                            const float primary_miss_macro = interaction_density * [&]() {
                                if constexpr (kLocalProtonWaterPath) {
                                    return static_cast<float>(schneider_ct_device_ctx.water_primary_rates.total_rate(0, cur_primary_e_u));
                                } else {
                                    return schneider_ct_device_ctx.primary_total_rate(interaction_section, cur_primary_e_u);
                                }
                            }();
                            schneider_log_miss_device(
                                schneider_miss_device, schneider_miss_count_device,
                                kSchneiderMissLogCap, true,
                                primary_atomic_number, primary_mass_number, target_z,
                                interaction_section > 255 ? 255
                                                          : static_cast<std::uint8_t>(interaction_section),
                                0, primary_lookup, cur_primary_e_u, deposited_MeV,
                                primary_miss_macro, 0.0F, energy_MeV,
                                spot_initial_energy_MeV);
                            hist_energy_add_device(hist_energy_ledger_device, kHistUntrackedNuclear, global_history, static_cast<DeviceReal>(energy_MeV));
                            energy_MeV = 0.0F;
                            break;
                        }

                        // A hazard proposal (including a post-EM null collision)
                        // is not an inelastic reaction. Mark only an event hit.
                        primary_inelastic_occurred = true;
                        const auto& event = schneider_ct_device_ctx.primary_interactions[primary_lookup.event_index];
                        const float local_deposit = sycl::fmax(0.0F, event.process_local_deposit_MeV);

                        pending_primary_depth_MeV += local_deposit;
                        if (enable_voxel_scoring && primary_score_cell_valid) {
                            pending_primary_voxel_MeV += local_deposit;
                        }
                        history_deposited_MeV += local_deposit;
                        grid_split(enable_voxel_scoring && primary_score_cell_valid, local_deposit);

                        float charged_accounted_MeV = 0.0F;
                        float neutral_accounted_MeV = 0.0F;
                        float unsupported_accounted_MeV = 0.0F;

                        const std::uint32_t prod_offset = event.product_offset;
                        const std::uint32_t prod_count = event.direct_product_count;

                        // Finite event-library azimuths are not a preferred
                        // laboratory direction. Rotate the whole event once.
                        const float event_phi = 6.2831853071795864769F * rng::uniform01(
                            spot_seed, rng_history, steps, cinel03_event_azimuth_dimension);
                        const float event_cos = sycl::cos(event_phi);
                        const float event_sin = sycl::sin(event_phi);

                        for (std::uint32_t ip = 0; ip < prod_count; ++ip) {
                            if (prod_offset + ip >= schneider_ct_device_ctx.primary_total_products) break;
                            const auto& product = schneider_ct_device_ctx.primary_products[prod_offset + ip];

                            if (product.role == 2) {
                                const float ke = sycl::fmax(0.0F, product.kinetic_energy_MeV);
                                unsupported_accounted_MeV += ke;
                                schneider_float_add_device(
                                    schneider_float_device,
                                    SchneiderFloatSlot::UnsupportedProductEnergy, ke);
                                continue;
                            }
                            if (product.z <= 0 || product.a <= 0) {
                                const float ke = sycl::fmax(0.0F, product.kinetic_energy_MeV);
                                neutral_accounted_MeV += ke;
                                schneider_float_add_device(
                                    schneider_float_device,
                                    SchneiderFloatSlot::NeutralProductKinetic, ke);
                                continue;
                            }
                            if (product.role != 0) {
                                continue;
                            }
                            // Be6 keeps the frozen TopasCompatKill policy:
                            // explicit counter + energy, never queued.
                            if (product.z == 4 && product.a == 6) {
                                const float ke = sycl::fmax(0.0F, product.kinetic_energy_MeV);
                                schneider_diag_increment_device(
                                    schneider_diag_device,
                                    SchneiderDiagSlot::PrimaryBe6Kills);
                                schneider_diag_increment_device(
                                    schneider_diag_device,
                                    SchneiderDiagSlot::Be6TopasCompatKills);
                                schneider_float_add_device(
                                    schneider_float_device,
                                    SchneiderFloatSlot::Be6KillEnergy, ke);
                                continue;
                            }
                            schneider_diag_increment_device(
                                schneider_diag_device,
                                SchneiderDiagSlot::PrimaryChargedBorn);

                            if (enable_secondary_transport && product.kinetic_energy_MeV > energy_cutoff_MeV) {
                                const auto local_direction = rotate_cinel03_event_azimuth(
                                    product.local_direction_x, product.local_direction_y,
                                    product.local_direction_z, event_cos, event_sin);
                                const auto child_direction = rotate_local_direction(
                                    local_direction.x,
                                    local_direction.y,
                                    local_direction.z,
                                    Direction3F{direction_x, direction_y, direction_z});

                                if (secondary_queue_device != nullptr) {
                                    auto count_ref = sycl::atomic_ref<
                                        uint32_t, sycl::memory_order::relaxed,
                                        sycl::memory_scope::device,
                                        sycl::access::address_space::global_space>(
                                        *secondary_count_device);
                                    const auto output = count_ref.fetch_add(1U);
                                    if (output < max_secondaries) {
                                        SecondaryParticle child{};
                                        child.z = product.z;
                                        child.a = product.a;
                                        child.energy_MeV = product.kinetic_energy_MeV;
                                        child.pos_x_mm = position_x_mm;
                                        child.pos_y_mm = position_y_mm;
                                        child.pos_z_mm = position_z_mm;
                                        child.dir_x = child_direction.x;
                                        child.dir_y = child_direction.y;
                                        child.dir_z = child_direction.z;
                                        child.weight = 1.0F;
                                        child.parent_history = global_history;
                                        child.rng_stream = rng::event_product_stream(
                                            rng::primary_descendant_stream(spot_seed, rng_history),
                                            steps, rng::branch_role_primary_charged, ip);
                                        secondary_queue_device[output] = child;
                                        charged_accounted_MeV += product.kinetic_energy_MeV;
                                        schneider_diag_increment_device(
                                            schneider_diag_device,
                                            SchneiderDiagSlot::PrimaryChargedQueued);
                                        if (ion_species_energy_device != nullptr) {
                                            ion_record_queued_secondary_birth_device(
                                                ion_species_energy_device, child.z, child.a,
                                                child.energy_MeV);
                                        }
                                    } else {
                                        schneider_diag_increment_device(
                                            schneider_diag_device,
                                            SchneiderDiagSlot::PrimaryQueueOverflows);
                                        schneider_diag_increment_device(
                                            schneider_diag_device,
                                            SchneiderDiagSlot::QueueOverflows);
                                        if (secondary_overflow_count_device != nullptr) {
                                            atomic_add_relaxed<uint32_t>(*secondary_overflow_count_device, 1U);
                                        }
                                        if (secondary_overflow_energy_device != nullptr) {
                                            atomic_add_relaxed<float>(*secondary_overflow_energy_device, product.kinetic_energy_MeV);
                                        }
                                    }
                                }
                            } else {
                                pending_primary_depth_MeV += product.kinetic_energy_MeV;
                                if (enable_voxel_scoring && primary_score_cell_valid) {
                                    pending_primary_voxel_MeV += product.kinetic_energy_MeV;
                                }

                                history_deposited_MeV += product.kinetic_energy_MeV;
                                grid_split(enable_voxel_scoring && primary_score_cell_valid,
                                    product.kinetic_energy_MeV);
                                charged_accounted_MeV += product.kinetic_energy_MeV;
                                schneider_diag_increment_device(
                                    schneider_diag_device,
                                    SchneiderDiagSlot::PrimaryChargedCutoffKills);
                            }
                        }

                        schneider_float_add_device(
                            schneider_float_device, SchneiderFloatSlot::ReactionQResidual,
                            sycl::fmax(0.0F, energy_MeV - local_deposit -
                                                  charged_accounted_MeV -
                                                  neutral_accounted_MeV -
                                                  unsupported_accounted_MeV));
                        // NO-DOUBLE-COUNT RULE: the legacy untracked sink below
                        // already contains neutral + unsupported + Q-residual
                        // energy (E - local - charged). The split float slots
                        // above are INFORMATIONAL ONLY and must never be added
                        // into the global closure alongside untracked; the
                        // closure in run_quality uses the legacy sink alone.
                        // A unit test pins this (split fields leave the
                        // residual bitwise unchanged).
                        const float untracked_MeV = sycl::fmax(0.0F, energy_MeV - local_deposit - charged_accounted_MeV);
                        if (untracked_MeV > 0.0F) hist_energy_add_device(hist_energy_ledger_device, kHistUntrackedNuclear, global_history, static_cast<DeviceReal>(untracked_MeV));

                        if (primary_terminal_counts_device != nullptr) {
                            atomic_add_relaxed<DeviceCounterT>(primary_terminal_counts_device[ primary_terminal::inelastic], 1U);
                        }
                        energy_MeV = 0.0F;
                        break;
                        }  // else of the v3 masked-sampler empty-draw guard
                    }

                    ++steps;
                }

                const bool inside_phantom = !unified_primary_escaped_ct &&
                    !water_urban_escaped_geometry &&
                    (position_z_mm >= 0.0F && position_z_mm < phantom_length_mm);

                if (energy_MeV > 0.0F && energy_MeV <= energy_cutoff_MeV && inside_phantom) {
                    const auto cutoff_energy_MeV = energy_MeV;
                    if (enable_voxel_scoring && !enable_ct_grid) {
                        // The residual energy is a point deposit at the final
                        // position, which can lie across the scorer face from
                        // the last continuous-loss segment.
                        const auto cell = urban_voxel_cell(
                            {position_x_mm, position_y_mm, position_z_mm},
                            {direction_x, direction_y, direction_z},
                            {voxel_min_x_mm, voxel_min_y_mm, 0},
                            {voxel_max_x_mm, voxel_max_y_mm, phantom_length_mm},
                            {voxel_size_x_mm, voxel_size_y_mm, depth_bin_width_mm},
                            voxel_bins_x, voxel_bins_y, number_of_bins);
                        const auto cutoff_voxel = cell.valid
                            ? (static_cast<std::size_t>(cell.iz) * voxel_bins_y + cell.iy) * voxel_bins_x + cell.ix
                            : static_cast<std::size_t>(number_of_voxels);
                        if (cutoff_voxel != pending_primary_voxel) {
                            if (pending_primary_voxel_MeV > 0.0F && pending_primary_voxel < static_cast<std::size_t>(number_of_voxels)) {
                                atomic_add_relaxed<DoseAtomicT>(voxel_dose_device[pending_primary_voxel], static_cast<DoseAtomicT>(pending_primary_voxel_MeV));
                            }
                            pending_primary_voxel_MeV = 0.0F;
                            pending_primary_voxel = cutoff_voxel;
                        }
                    }
                    pending_primary_depth_MeV += cutoff_energy_MeV;
                    if ((enable_voxel_scoring) && pending_primary_voxel < static_cast<std::size_t>(number_of_voxels)) {
                        pending_primary_voxel_MeV += cutoff_energy_MeV;
                        if (in_fov_dose_device != nullptr && pending_primary_bin >= 0 &&
                            pending_primary_bin < static_cast<int>(number_of_bins)) {
                            pending_primary_in_fov_MeV += cutoff_energy_MeV;
                        }
                    }
                    history_deposited_MeV += cutoff_energy_MeV;
                    grid_split((enable_voxel_scoring) && pending_primary_voxel <
                                static_cast<std::size_t>(number_of_voxels),
                        cutoff_energy_MeV);
                    hist_energy_add_device(hist_energy_ledger_device, kHistCutoffStopped, global_history, static_cast<DeviceReal>(cutoff_energy_MeV));

                    if (primary_terminal_counts_device != nullptr) {
                        atomic_add_relaxed<DeviceCounterT>(primary_terminal_counts_device[ primary_terminal::stopped], 1U);
                    }
                    energy_MeV = 0.0F;
                } else if (energy_MeV > 0.0F && !inside_phantom) {
                    if (primary_terminal_counts_device != nullptr) {
                        atomic_add_relaxed<DeviceCounterT>(primary_terminal_counts_device[ primary_terminal::escaped_ct], 1U);
                    }
                } else if (!primary_inelastic_occurred) {
                    if (primary_terminal_counts_device != nullptr) {
                        atomic_add_relaxed<DeviceCounterT>(primary_terminal_counts_device[ primary_terminal::other], 1U);
                    }
                    if (energy_MeV > 0.0F) {
                        hist_energy_add_device(hist_energy_ledger_device, kHistOtherTerminal, global_history, static_cast<DeviceReal>(energy_MeV));
                        energy_MeV = 0.0F;
                    }
                }

                flush_primary_in_fov();flush_em_audit();
                if (pending_primary_depth_MeV > 0.0F) {
                    atomic_add_relaxed<DepthAtomicT>(dose_device[pending_primary_bin], static_cast<DepthAtomicT>(pending_primary_depth_MeV));
                }

                if ((enable_voxel_scoring) && pending_primary_voxel < static_cast<std::size_t>(number_of_voxels)) {
                    if (pending_primary_voxel_MeV > 0.0F) {
                        atomic_add_relaxed<DoseAtomicT>(voxel_dose_device[pending_primary_voxel], static_cast<DoseAtomicT>(pending_primary_voxel_MeV));

                    }

                }

                schneider_diag_add_device(schneider_diag_device,
                                              SchneiderDiagSlot::PrimaryRateQueries,
                                              local_schneider_rate_queries);
                {
                    if (grid_in_pending_MeV != 0.0F)
                        hist_energy_add_device(hist_energy_ledger_device, kHistGridDepositedIn, global_history, grid_in_pending_MeV);
                    if (grid_out_pending_MeV != 0.0F)
                        hist_energy_add_device(hist_energy_ledger_device, kHistGridDepositedOut, global_history, grid_out_pending_MeV);
                }
                hist_energy_add_device(hist_energy_ledger_device, kHistDeposited, global_history, static_cast<DeviceReal>(history_deposited_MeV));
                hist_energy_add_device(hist_energy_ledger_device, kHistEscaped, global_history, static_cast<DeviceReal>(energy_MeV));
                hist_count_add_device(hist_count_ledger_device, kHistTotalSteps, global_history, steps);
                } // medium stage (or broadbeam transport)
            });
            // Allocate and touch the readback pages while the first kernel runs.
            if (enable_voxel_scoring && voxel_dose_device_host.empty())
                voxel_dose_device_host.resize(number_of_voxels);
            return submitted;
        };
        const auto launch_continuation = [&]<class UniformWater = std::false_type>(
            auto first_stage, auto resume_stage, UniformWater = {}) {
            queue.fill(continuation_count, 0U, 1);
            constexpr bool water = UniformWater::value ||
                                   primary_stage::is_water_bb(decltype(first_stage)::value);
            auto last_event = launch_primary_chunk(std::bool_constant<water>{}, first_stage);
            unsigned rounds = 0;
            for (;;) {
                std::uint32_t active = 0;
                queue.copy(continuation_count, &active, 1).wait_and_throw();
                if (active > chunk_count)
                    throw std::runtime_error("Primary continuation queue overflow");
                if (!active)
                    break;
                continuation_extra_events.push_back(last_event);
                continuation_lanes = active;
                continuation_segment_steps =
                    (active < 8192 || ++rounds >= 64) ? maximum_primary_steps : primary_segment_steps;
                if (continuation_segment_steps == maximum_primary_steps) {
                    water_order_events.push_back(
                        queue.copy(continuation_output, continuation_input, active));
                } else {
                    const auto key = [=](std::uint32_t slot) {
                        const auto& state = continuation_states[slot];
                        const auto material = static_cast<unsigned>(
                            sycl::clamp(state.unified_primary_state.section, 0, 26));
                        const auto energy = sycl::min(15U, static_cast<unsigned>(
                            sycl::fmax(0.F, state.entry.energy_MeV) /
                            continuation_max_energy * 16));
                        return material * 16 + energy;
                    };
                    pipelines::enqueue_bucket_order(
                        queue,
                        {continuation_output, continuation_input, continuation_histogram,
                         continuation_offsets, continuation_buckets},
                        active, key, water_order_events);
                }
                queue.fill(continuation_count, 0U, 1);
                last_event = launch_primary_chunk(std::bool_constant<water>{}, resume_stage);
            }
            return last_event;
        };
        const auto dispatch_primary_chunk = [&]() {
            if constexpr (BroadBeam) {
                if constexpr (std::is_same_v<Pipeline, pipelines::ProtonBroadbeam>) {
                    if constexpr (kMetalTransport) {
                        if (broadbeam_water_primary_specialize)
                            return launch_primary_chunk(
                                std::false_type{},
                                std::integral_constant<int, primary_stage::proton_water>{});
                    }
                    if (shared_ct)
                        return launch_continuation(
                            std::integral_constant<int,
                                                   primary_stage::proton_ct_shared_cell_begin>{},
                            std::integral_constant<int,
                                                   primary_stage::proton_ct_shared_cell_resume>{});
                }
                if constexpr (std::is_same_v<Pipeline, pipelines::CarbonBroadbeam>) {
                    if (shared_ct) {
                        if constexpr (!kMetalTransport) {
                            if (chunk_count >= segment_min)
                                return launch_continuation(
                                    std::integral_constant<int, primary_stage::carbon_ct_shared_cell_begin>{},
                                    std::integral_constant<int, primary_stage::carbon_ct_shared_cell_resume>{});
                        }
                        return launch_primary_chunk(
                            std::false_type{},
                            std::integral_constant<int, primary_stage::carbon_ct_shared_cell>{});
                    }
                }
                if constexpr (!kMetalTransport && std::is_same_v<Pipeline, pipelines::ProtonBroadbeam>) {
                    if (water_broadbeam) {
                        if (chunk_count >= segment_min)
                            return launch_continuation(
                                std::integral_constant<int, primary_stage::proton_water_begin>{},
                                std::integral_constant<int, primary_stage::proton_water_resume>{});
                        return launch_primary_chunk(std::true_type{},
                            std::integral_constant<int, primary_stage::full_transport_nonion>{});
                    }
                }
                if constexpr (!kMetalTransport && std::is_same_v<Pipeline, pipelines::CarbonBroadbeam>) {
                    if (water_broadbeam) {
                        if (chunk_count >= segment_min)
                            return launch_continuation(
                                std::integral_constant<int, primary_stage::carbon_water_begin>{},
                                std::integral_constant<int, primary_stage::carbon_water_resume>{});
                        return launch_primary_chunk(std::true_type{},
                            std::integral_constant<int, primary_stage::full_transport>{});
                    }
                }
                return Pipeline::launch_primary(broadbeam_ct_primary_specialize, nonion_primary,
                                                primary_atomic_number, primary_mass_number,
                                                launch_primary_chunk);
            } else {
                // Compact minibeam: beamline (optionally with queued Cu children)
                // finishes before the medium launch consumes surviving entries.
                {
                    const auto launch_minibeam_stage = [&](auto stage) {
                        // The Cu/air stages share one compiled kernel for water
                        // and CT. Only downstream transport selects a material
                        // policy; never apply uniform-water substitutions to CT.
                        if constexpr (decltype(stage)::value == primary_stage::medium) {
                            if (!use_minibeam_primary_path) {
                                return launch_primary_chunk(std::false_type{}, stage);
                            }
                        }
                        return launch_primary_chunk(std::true_type{}, stage);
                    };
                    if (beamline_order != nullptr) {
                        queue.fill(beamline_order_counts, 0U, 2);
                        queue.parallel_for(sycl::range<1>(chunk_count), [=](sycl::id<1> id) {
                            const auto lane = static_cast<std::uint32_t>(id[0]);
                            const std::uint64_t history = hist_offset + lane;
                            const auto local_x =
                                flat_source_half_width_x_mm *
                                (2.0F * rng::uniform01(random_seed, history, 0, 34) - 1.0F);
                            const auto local_y =
                                flat_source_half_width_y_mm *
                                (2.0F * rng::uniform01(random_seed, history, 0, 35) - 1.0F);
                            const auto direction = compose_tps_direction(
                                0.0F, 0.0F, 1.0F, beam_ux_x, beam_ux_y, beam_ux_z, beam_uy_x,
                                beam_uy_y, beam_uy_z, beam_uz_x, beam_uz_y, beam_uz_z);
                            const bool copper = minibeam_ray_hits_copper(
                                source_origin_x_mm + beam_ux_x * local_x + beam_uy_x * local_y,
                                source_origin_y_mm + beam_ux_y * local_x + beam_uy_y * local_y,
                                source_origin_z_mm + beam_ux_z * local_x + beam_uy_z * local_y,
                                direction.x, direction.y, direction.z, minibeam_cos, minibeam_sin,
                                minibeam_body, minibeam_block_center_z,
                                minibeam_block_thickness, minibeam_slit_count, minibeam_slit_width,
                                minibeam_slit_pitch, 0.5F * minibeam_slit_length,
                                minibeam_slit_thickness, minibeam_slit_offset);
                            const auto rank =
                                atomic_add_relaxed<std::uint32_t>(beamline_order_counts[copper ? 0 : 1], 1U);
                            beamline_order[copper ? rank : chunk_count - 1 - rank] = lane;
                        });
                    }
                    {
                        queue.fill(primary_entry_counts, std::uint64_t{0}, 2);
                        if (use_beamline_continuation)
                            queue.fill(beamline_resume_count, 0U, 1);
                        auto upstream_event =
                            queue_copper_primary_children
                                ? launch_minibeam_stage(
                                      std::integral_constant<
                                          int, primary_stage::beamline_queued_children>{})
                                : launch_minibeam_stage(
                                      std::integral_constant<int, primary_stage::beamline>{});
                        if (use_beamline_continuation) {
                            unsigned rounds = 0;
                            for (;;) {
                                std::uint32_t active = 0;
                                queue.copy(beamline_resume_count, &active, 1).wait_and_throw();
                                if (active > chunk_count)
                                    throw std::runtime_error("Upstream continuation overflow");
                                if (!active)
                                    break;
                                beamline_extra_events.push_back(upstream_event);
                                beamline_lanes = active;
                                beamline_resuming = true;
                                beamline_segment_steps =
                                    (active < 8192 || ++rounds >= 64) ? 100001 : 64;
                                if (beamline_segment_steps == 100001) {
                                    beamline_order_events.push_back(queue.copy(
                                        beamline_resume_output, beamline_resume_input, active));
                                } else {
                                    const auto key = [=](std::uint32_t slot) {
                                        return beamline_states[slot].order_bucket;
                                    };
                                    pipelines::enqueue_bucket_order(
                                        queue,
                                        {beamline_resume_output, beamline_resume_input,
                                         beamline_histogram, beamline_offsets, beamline_buckets},
                                        active, key, beamline_order_events);
                                }
                                queue.fill(beamline_resume_count, 0U, 1);
                                upstream_event = launch_minibeam_stage(
                                    std::integral_constant<
                                        int, primary_stage::beamline_queued_children>{});
                            }
                        }
                        primary_events.push_back(upstream_event);
                        if (water_energy_order) {
                            queue.fill(water_energy_counts, 0U, water_energy_buckets + 1);
                            auto bucket = [=](float energy) {
                                if (energy <= energy_cutoff_MeV)
                                    return water_energy_buckets;
                                return sycl::min(water_energy_buckets - 1,
                                                 static_cast<unsigned>(sycl::fmax(0.F, energy) /
                                                                       initial_energy_MeV *
                                                                       water_energy_buckets));
                            };
                            water_order_events.push_back(queue.parallel_for(
                                sycl::range<1>(chunk_count), [=](sycl::id<1> index) {
                                    const auto b =
                                        bucket(primary_medium_entry[index[0]].energy_MeV);
                                    atomic_add_relaxed<std::uint32_t>(water_energy_counts[b], 1U);
                                }));
                            water_order_events.push_back(queue.single_task([=] {
                                unsigned offset = 0;
                                for (unsigned b = 0; b <= water_energy_buckets; ++b) {
                                    water_energy_offsets[b] = offset;
                                    offset += water_energy_counts[b];
                                    water_energy_counts[b] = 0;
                                }
                            }));
                            water_order_events.push_back(queue.parallel_for(
                                sycl::range<1>(chunk_count), [=](sycl::id<1> index) {
                                    const auto b =
                                        bucket(primary_medium_entry[index[0]].energy_MeV);
                                    const auto rank =
                                        atomic_add_relaxed<std::uint32_t>(water_energy_counts[b], 1U);
                                    water_energy_order[water_energy_offsets[b] + rank] = index[0];
                                }));
                        }
                        if constexpr (dedicated_minibeam) {
                            if constexpr (!kMetalTransport) {
                                if (water_mb && chunk_count >= segment_min) {
                                    // Keep the configured Urban water policy across checkpoints.
                                    const auto begin = std::integral_constant<int, primary_stage::water_mb_begin>{};
                                    const auto resume = std::integral_constant<int, primary_stage::water_mb_resume>{};
                                    if (use_minibeam_primary_path)
                                        return launch_continuation(begin, resume, std::true_type{});
                                    return launch_continuation(begin, resume);
                                }
                            }
                            if (enable_ct_grid) {
                                return launch_continuation(
                                    std::integral_constant<int, primary_stage::minibeam_ct_begin>{},
                                    std::integral_constant<int,
                                                           primary_stage::minibeam_ct_resume>{});
                            }
                        }
                        return launch_minibeam_stage(
                            std::integral_constant<int, primary_stage::medium>{});
                    }
                }
            }
        };

        auto kernel_event = dispatch_primary_chunk();
        primary_events.push_back(kernel_event);


    }

    // The queue retains chunk order. Primary continuations read
    // their live counts between segments; other paths wait only on the final
    // event. Account for every continuation kernel in patient/primary timing.
    if (!primary_events.empty()) {
        primary_events.back().wait_and_throw();
        double split_beamline_seconds = 0.0, split_water_seconds = 0.0;
        for (std::size_t i=0; i<primary_events.size(); ++i) {
            const auto seconds = event_duration_seconds(primary_events[i]);
            primary_kernel_seconds += seconds;
            if (compact_minibeam_primary) {
                if (i%2 == 0) split_beamline_seconds += seconds;
                else split_water_seconds += seconds;
            }
        }
        for(const auto& event:continuation_extra_events) {
            const auto seconds=event_duration_seconds(event);
            split_water_seconds+=seconds;primary_kernel_seconds+=seconds;
        }
        for(const auto& e:beamline_extra_events) {
            const auto seconds=event_duration_seconds(e);
            primary_kernel_seconds+=seconds;split_beamline_seconds+=seconds;
        }
        if (compact_minibeam_primary)
            std::cout << "[primary-split-time] beamline_s=" << split_beamline_seconds
                      << " water_s=" << split_water_seconds << "\n";
        std::cout << "[progress] primary batches completed: "
                  << number_of_histories << "/" << number_of_histories
                  << " histories (" << primary_events.size()+continuation_extra_events.size()+beamline_extra_events.size() << " launches)\n";
    }

    if(beamline_states)mem_tracker.free(beamline_states);
    if(beamline_resume_input)mem_tracker.free(beamline_resume_input);
    if(beamline_resume_output)mem_tracker.free(beamline_resume_output);
    if(beamline_resume_count)mem_tracker.free(beamline_resume_count);
    if(beamline_histogram)mem_tracker.free(beamline_histogram);
    if(beamline_offsets)mem_tracker.free(beamline_offsets);
    double beamline_order_seconds=0;
    for(const auto& e:beamline_order_events)beamline_order_seconds+=event_duration_seconds(e);
    std::cout<<"[beamline-continuation-order] seconds="<<beamline_order_seconds<<" extra_launches="<<beamline_extra_events.size()<<"\n";
    if(continuation_states)mem_tracker.free(continuation_states);
    if(continuation_input)mem_tracker.free(continuation_input);
    if(continuation_output)mem_tracker.free(continuation_output);
    if(continuation_count)mem_tracker.free(continuation_count);
    if(continuation_histogram)mem_tracker.free(continuation_histogram);
    if(continuation_offsets)mem_tracker.free(continuation_offsets);
    if (primary_medium_entry) mem_tracker.free(primary_medium_entry);
    if (primary_entry_counts) mem_tracker.free(primary_entry_counts);
    double water_order_seconds=0;
    for(const auto& event:water_order_events)water_order_seconds+=event_duration_seconds(event);
    if(water_energy_order)std::cout << "[water-energy-order] seconds=" << water_order_seconds << '\n';
    if(water_energy_order)mem_tracker.free(water_energy_order);
    if(water_energy_counts)mem_tracker.free(water_energy_counts);
    if(water_energy_offsets)mem_tracker.free(water_energy_offsets);
    if (beamline_order) mem_tracker.free(beamline_order);
    if (beamline_order_counts) mem_tracker.free(beamline_order_counts);

    double copper_primary_child_seconds=0;
    if(copper_primary_child_tasks) {
        std::uint32_t count=0;
        queue.copy(copper_primary_child_counts,&count,1).wait_and_throw();
        if(count>copper_primary_child_capacity)
            throw std::runtime_error("Cu primary-child queue overflow; batch rejected without truncation");
        constexpr unsigned child_buckets=9*16*2;
        constexpr bool continue_children=std::is_same_v<Pipeline,pipelines::CarbonMinibeam>;
        auto* child_states=continue_children && count?mem_tracker.allocate<CopperChildContinuation>(count):nullptr;
        auto* child_input=continue_children && count?mem_tracker.allocate<std::uint32_t>(count):nullptr;
        auto* child_output=continue_children && count?mem_tracker.allocate<std::uint32_t>(count):nullptr;
        auto* child_count=continue_children && count?mem_tracker.allocate<std::uint32_t>(1):nullptr;
        auto* child_histogram=continue_children && count?mem_tracker.allocate<std::uint32_t>(child_buckets):nullptr;
        auto* child_offsets=continue_children && count?mem_tracker.allocate<std::uint32_t>(child_buckets):nullptr;
        if(continue_children && count && (!child_states||!child_input||!child_output||!child_count||!child_histogram||!child_offsets))throw std::bad_alloc();
        std::vector<sycl::event> child_order_events;
        if(count) {
            auto launch_children=[&](auto native_tag, bool child_resuming,
                                     unsigned child_segment_steps, std::uint32_t child_lanes) {
                constexpr bool kChildContinuation = continue_children;
                constexpr bool kNative = decltype(native_tag)::value;
                const bool copper_native_fragment_transport =
                    kNative || config.minibeam_copper_fragment_native_transport;
                const bool minibeam_copper_fragment_enable_energy_straggling =
                    !kNative && config.minibeam_copper_fragment_enable_energy_straggling;
                const bool minibeam_copper_exact_material_boundaries =
                    kNative || config.minibeam_copper_exact_material_boundaries;
                const auto lanes=std::min<std::size_t>(child_lanes,17408);
                auto event=resident_launch(std::type_identity<void>{},sycl::nd_range<1>{sycl::range<1>{((lanes+127)/128)*128},sycl::range<1>{128}},
                    [=](sycl::nd_item<1>) {
                        for(;;) {
                            const auto index=atomic_add_relaxed<std::uint32_t>(copper_primary_child_counts[1], 1U);
                            if(index>=child_lanes)break;
                            const auto slot=kChildContinuation && child_resuming?child_input[index]:index;
                            const auto task=copper_primary_child_tasks[slot];
                            const auto& product=minibeam_copper_products_device[task.flat_product_index];
                            const auto product_index=task.product_index;
                            const auto global_history=task.global_history;
                            const auto rng_history=task.rng_history;
                            const auto spot_seed=task.spot_seed;
                            const auto beamline_step=task.beamline_step;
                            const auto position_x_mm=task.x,position_y_mm=task.y,position_z_mm=task.z;
                            const auto direction_x=task.dx,direction_y=task.dy,direction_z=task.dz;
                            const auto event_cos=task.event_cos,event_sin=task.event_sin;
                            const auto block_exit_z=minibeam_block_center_z+.5F*minibeam_block_thickness;
                            auto* child_state=kChildContinuation?child_states+slot:nullptr;
                            if(!child_resuming)
                                atomic_add_relaxed<std::uint32_t>(copper_primary_child_counts[2], 1U);
                            float queued_energy=0;
#include "detail/sycl_copper_primary_child.inc"
                            if(queued_energy>0) hist_energy_add_device(hist_energy_ledger_device, kHistBeamlineRemoved, global_history, -static_cast<DeviceReal>(queued_energy));
                        }
                    });
                event.wait_and_throw();copper_primary_child_seconds+=event_duration_seconds(event);
            };
            if constexpr (continue_children) {
                // Fold the native Cu fragment policy for the segmented carbon queue.
                const bool native_mean = !kMetalTransport && copper_native_fragment_transport &&
                    !minibeam_copper_fragment_enable_energy_straggling &&
                    minibeam_copper_exact_material_boundaries;
                std::uint32_t remaining=count;
                for(unsigned round=0;remaining;++round) {
                    queue.fill(copper_primary_child_counts+1,0U,1);
                    queue.fill(child_count,0U,1);
                    queue.fill(child_histogram,0U,child_buckets);
                    // Group the initially mixed Cu products early, before long tracks
                    // spend a full segment sharing lanes with short-lived fragments.
                    const unsigned segment_steps = (remaining < 8192 || round >= 64)
                        ? 100000U : (!kMetalTransport && round == 0 ? 4U : 64U);
                    if (native_mean)
                        launch_children(std::true_type{}, round != 0, segment_steps, remaining);
                    else
                        launch_children(std::false_type{}, round != 0, segment_steps, remaining);
                    queue.copy(child_count,&remaining,1).wait_and_throw();
                    std::cout<<"[copper-child-continuation-round] round="<<round<<" remaining="<<remaining<<" initial="<<count<<"\n";
                    if(remaining) {
                        std::vector<std::uint32_t> histogram(child_buckets),offsets(child_buckets);
                        queue.copy(child_histogram,histogram.data(),child_buckets).wait_and_throw();
                        std::uint32_t total=0;
                        for(unsigned b=0;b<child_buckets;++b){offsets[b]=total;total+=histogram[b];}
                        if(total!=remaining)throw std::runtime_error("Cu child continuation partition mismatch");
                        queue.copy(offsets.data(),child_offsets,child_buckets).wait_and_throw();
                        child_order_events.push_back(queue.parallel_for(sycl::range<1>{remaining},[=](sycl::id<1> id){
                            const auto slot=child_output[id[0]];
                            const auto dest=atomic_add_relaxed<std::uint32_t>(child_offsets[child_states[slot].bucket], 1U);
                            child_input[dest]=slot;
                        }));
                    }
                }
            } else launch_children(std::false_type{},false,100000U,count);
        }
        std::uint32_t completed=0;
        queue.copy(copper_primary_child_counts+2,&completed,1).wait_and_throw();
        if(completed!=count)throw std::runtime_error("Cu primary-child queue drain mismatch");
        double child_order_seconds=0;
        for(const auto& e:child_order_events)child_order_seconds+=event_duration_seconds(e);
        std::cout << "[copper-child-continuation] enabled="<<continue_children<<" bytes="<<sizeof(CopperChildContinuation)<<" order_s="<<child_order_seconds<<"\n";
        std::cout << "[copper-primary-child-queue] seconds=" << copper_primary_child_seconds
                  << " tasks=" << count << " completed=" << completed << " overflow=0\n";
        if(child_states)mem_tracker.free(child_states);
        if(child_input)mem_tracker.free(child_input);
        if(child_output)mem_tracker.free(child_output);
        if(child_count)mem_tracker.free(child_count);
        if(child_histogram)mem_tracker.free(child_histogram);
        if(child_offsets)mem_tracker.free(child_offsets);
        free_device(copper_primary_child_tasks);free_device(copper_primary_child_counts);
    }
    // Process-faithful fragment+Cu products are transported through the
    // remaining collimator in generation batches. Copper generation lives in
    // this dedicated queue and never consumes the downstream water budget.
    if (minibeam_copper_cascade_count_device != nullptr) {
        std::uint32_t copper_cascade_count = 0;
        queue.copy(minibeam_copper_cascade_count_device,
                   &copper_cascade_count, 1).wait_and_throw();
        copper_cascade_count = std::min<std::uint32_t>(
            copper_cascade_count, static_cast<std::uint32_t>(max_secondaries));
        std::uint32_t copper_generation_begin = 0;
        std::uint32_t copper_generation_end = copper_cascade_count;
        struct CopperCascadeContinuation {
            float energy, x, y, z;
            Direction3F direction;
            float copper_segment_path, ignored_nuclear_tau, nuclear_tau_remaining;
            std::uint32_t step;
            UrbanV2TrackState urban_state;
            bool nuclear_tau_active, at_boundary;
            std::uint16_t bucket;
        };
        static_assert(std::is_trivially_copyable_v<CopperCascadeContinuation>);
        constexpr unsigned kCascadeBuckets = 9 * 16 * 2;
        while (copper_generation_begin < copper_generation_end) {
            const auto generation_begin = copper_generation_begin;
            const auto generation_size = copper_generation_end - generation_begin;
            const bool continue_cascade = generation_size > 2048;
            auto* cascade_states = continue_cascade
                ? alloc_scratch.template operator()<CopperCascadeContinuation>("cu_casc_states", generation_size) : nullptr;
            auto* cascade_input = continue_cascade
                ? alloc_scratch.template operator()<std::uint32_t>("cu_casc_in", generation_size) : nullptr;
            auto* cascade_output = continue_cascade
                ? alloc_scratch.template operator()<std::uint32_t>("cu_casc_out", generation_size) : nullptr;
            auto* cascade_ctrl = mem_tracker.allocate_zeroed<std::uint32_t>(2, true); // [0]=work_cursor, [1]=next_count
            auto* cascade_hist = continue_cascade ? mem_tracker.allocate_or_throw<std::uint32_t>(kCascadeBuckets) : nullptr;
            auto* cascade_offs = continue_cascade ? mem_tracker.allocate_or_throw<std::uint32_t>(kCascadeBuckets) : nullptr;
            auto launch_cascade = [&](auto cont_tag, bool cascade_resuming,
                                      std::uint32_t cascade_segment_steps,
                                      std::uint32_t active_lanes) {
                constexpr bool kCascadeCont = decltype(cont_tag)::value;
                const auto lanes = std::min<std::size_t>(active_lanes, 17408);
                resident_launch(std::type_identity<void>{},
                    sycl::nd_range<1>{sycl::range<1>{((lanes + 127) / 128) * 128}, sycl::range<1>{128}},
                    [=](sycl::nd_item<1>) {
                        for (;;) {
                            const auto work_idx = atomic_add_relaxed<std::uint32_t>(cascade_ctrl[0], 1U);
                            if (work_idx >= active_lanes) break;
                            const auto slot = (kCascadeCont && cascade_resuming) ? cascade_input[work_idx] : work_idx;
                            const auto cascade = minibeam_copper_cascade_queue_device[generation_begin + slot];
                    const auto species_category =
                        cascade.z == 6 ? 0U : cascade.z == 5 ? 1U :
                        cascade.z == 4 ? 2U : cascade.z == 3 ? 3U :
                        cascade.z == 2 ? 4U :
                        (cascade.z == 1 && cascade.a == 1) ? 5U :
                        (cascade.z == 1 && cascade.a == 2) ? 6U :
                        (cascade.z == 1 && cascade.a == 3) ? 7U : 8U;
                    auto energy = cascade.energy_MeV;
                    auto x = cascade.pos_x_mm;
                    auto y = cascade.pos_y_mm;
                    auto z = cascade.pos_z_mm;
                    Direction3F direction{
                        cascade.dir_x, cascade.dir_y, cascade.dir_z};
                    auto copper_segment_path = 0.0F;
                    auto ignored_nuclear_tau = 0.0F;
                    auto nuclear_tau_remaining = 0.0F;
                    auto nuclear_tau_active = false;
                    UrbanV2TrackState fragment_urban_state{};
                    bool fragment_at_boundary = true;
                    auto collided = false;
                    std::uint32_t step = 0;
                    if constexpr (kCascadeCont) {
                        if (cascade_resuming) {
                            const auto& st = cascade_states[slot];
                            energy = st.energy; x = st.x; y = st.y; z = st.z;
                            direction = st.direction;
                            copper_segment_path = st.copper_segment_path;
                            ignored_nuclear_tau = st.ignored_nuclear_tau;
                            nuclear_tau_remaining = st.nuclear_tau_remaining;
                            nuclear_tau_active = st.nuclear_tau_active;
                            fragment_urban_state = st.urban_state;
                            fragment_at_boundary = st.at_boundary;
                            step = st.step;
                        }
                    }
                    const auto block_exit_z = minibeam_block_center_z +
                        0.5F * minibeam_block_thickness;
                    const auto terminal_copper_generation =
                        cascade.generation >=
                            minibeam_copper_fragment_cascade_generations;
                    const auto reaction_generation_index = sycl::min(
                        2U, static_cast<std::uint32_t>(cascade.generation));
                    const int cascade_beamline_ion = beamline_em.projectile(cascade.z, cascade.a);
                    const int cascade_urban_cu_mat = copper_native_fragment_transport ? copper_fragment_urban_device.material(-2, minibeam_copper_density) : -1;
                    const int cascade_urban_species = copper_native_fragment_transport ? copper_fragment_urban_device.projectile(cascade.z, cascade.a) : -1;
                    bool cascade_suspended = false;
                    std::uint32_t seg_steps = 0;
                    while (energy > energy_cutoff_MeV &&
                           direction.z > 1.0e-8F &&
                           z < block_exit_z - 1.0e-6F &&
                           step < 100000U) {
                        if constexpr (kCascadeCont) {
                            if (seg_steps >= cascade_segment_steps) {
                                const bool cur_cu = minibeam_point_in_copper(
                                    x, y, minibeam_cos, minibeam_sin,
                                    minibeam_body, minibeam_slit_count,
                                    minibeam_slit_width, minibeam_slit_pitch,
                                    0.5F * minibeam_slit_length, minibeam_slit_offset);
                                const auto ebin = sycl::min(15U, static_cast<std::uint32_t>(
                                    sycl::fmax(0.0F, energy / static_cast<float>(cascade.a)) / 25.0F));
                                const std::uint16_t bkt = static_cast<std::uint16_t>(
                                    (species_category * 16U + ebin) * 2U + (cur_cu ? 1U : 0U));
                                cascade_states[slot] = {
                                    energy, x, y, z, direction,
                                    copper_segment_path, ignored_nuclear_tau, nuclear_tau_remaining,
                                    step, fragment_urban_state,
                                    nuclear_tau_active, fragment_at_boundary, bkt};
                                const auto out_pos = atomic_add_relaxed<std::uint32_t>(cascade_ctrl[1], 1U);
                                cascade_output[out_pos] = slot;
                                atomic_add_relaxed<std::uint32_t>(cascade_hist[bkt], 1U);
                                cascade_suspended = true;
                                break;
                            }
                            ++seg_steps;
                        }
                        const auto nominal_path = sycl::fmin(
                            minibeam_copper_max_step,
                            (block_exit_z - z) / direction.z);
                        const auto boundary_path =
                            minibeam_copper_exact_material_boundaries
                                ? minibeam_path_to_material_boundary(
                                      x, y, direction.x, direction.y,
                                      minibeam_cos, minibeam_sin,
                                      minibeam_body,
                                      minibeam_slit_count,
                                      minibeam_slit_width,
                                      minibeam_slit_pitch,
                                      0.5F * minibeam_slit_length,
                                      minibeam_slit_offset,
                                      nominal_path)
                                : nominal_path;
                        const auto mid_x = x + 0.5F * boundary_path * direction.x;
                        const auto mid_y = y + 0.5F * boundary_path * direction.y;
                        const auto in_copper = minibeam_point_in_copper(
                            mid_x, mid_y, minibeam_cos, minibeam_sin,
                            minibeam_body, minibeam_slit_count,
                            minibeam_slit_width, minibeam_slit_pitch,
                            0.5F * minibeam_slit_length,
                            minibeam_slit_offset);
                        auto inelastic_rate = 0.0F;
                        auto collision_in_step = false;
                        auto path = boundary_path;
                        if(!copper_native_fragment_transport) {
                            const auto response=beamline_em.at(in_copper?0:1,beamline_em.projectile(cascade.z,cascade.a));
                            if(!response.valid()) {
                                atomic_add_relaxed<std::uint64_t>(minibeam_event_counts_device[copper_proton_loss_failure_slot], 1U);
                                break;
                            }
                            path=sycl::fmin(path,response.range(energy));
                        }
                        if (in_copper && !copper_native_fragment_transport) {
                            inelastic_rate = minibeam_copper_ion_inelastic_rate(
                                minibeam_copper_ion_xs_device,
                                minibeam_copper_ion_xs_present_device,
                                minibeam_copper_ion_min_energy_device,
                                minibeam_copper_ion_xs_grid_size,
                                minibeam_copper_ion_xs_minimum_energy,
                                minibeam_copper_ion_xs_inverse_step,
                                energy, cascade.z, cascade.a);
                            if (terminal_copper_generation) {
                                ignored_nuclear_tau +=
                                    inelastic_rate * path;
                            } else if (inelastic_rate > 0.0F) {
                                if (!nuclear_tau_active) {
                                    const auto optical_uniform = sycl::fmax(
                                        1.0e-7F,
                                        rng::uniform01(random_seed,
                                                       cascade.rng_stream,
                                                       step, 2));
                                    nuclear_tau_remaining =
                                        -sycl::log(optical_uniform);
                                    nuclear_tau_active = true;
                                }
                                collision_in_step =
                                    nuclear_tau_remaining <=
                                        inelastic_rate * path;
                                if (collision_in_step) {
                                    path = nuclear_tau_remaining / inelastic_rate;
                                }
                            }
                        }
                        if (copper_native_fragment_transport) {
                            auto& f_energy = energy; auto& f_x = x; auto& f_y = y; auto& f_z = z;
                            auto& f_direction = direction; auto& f_path = path;
                            auto& f_rate = inelastic_rate; auto& f_collision = collision_in_step;
                            auto& f_tau = nuclear_tau_remaining; auto& f_tau_active = nuclear_tau_active;
                            auto& f_urban_state = fragment_urban_state; auto& f_at_boundary = fragment_at_boundary;
                            const auto f_charge = cascade.z; const auto f_a = cascade.a;
                            const auto f_seed = random_seed; const auto f_stream = cascade.rng_stream; const auto f_step = step;
                            const auto f_in_copper = in_copper;
                            const int f_hoisted_beamline_ion = cascade_beamline_ion;
                            const int f_hoisted_urban_cu_mat = cascade_urban_cu_mat;
                            const int f_hoisted_urban_species = cascade_urban_species;
                            auto* const f_terminal_tau = terminal_copper_generation ? &ignored_nuclear_tau : nullptr;
#include "detail/sycl_copper_ion_fragment_step.inc"
                        } else {
                        if(!in_copper) {
                            const auto ion=beamline_em.projectile(cascade.z,cascade.a);
                            const auto response=beamline_em.at(1,ion);
                            const auto mean=response.mean_loss(energy,path);
                            std::uint64_t draw_index=0;
                            auto uniform=[&](){return (rng::random_u32(random_seed ^ 0xA17B09D5C628E341ULL,cascade.rng_stream,
                                (std::uint64_t(step)<<32)|draw_index++,124)>>8)*0x1p-24f;};
                            const auto draw=sample_beamline_fluctuation(energy,beamline_em.species[ion].mass_MeV,
                                cascade.z,cascade.a,mean,path,response,minibeam_copper_fragment_enable_energy_straggling,uniform);
                            if(!draw.valid){atomic_add_relaxed<std::uint64_t>(minibeam_event_counts_device[copper_proton_loss_failure_slot], 1U);break;}
                            energy=sycl::fmax(0.f,energy-draw.loss);
                        }
                        x += path * direction.x;
                        y += path * direction.y;
                        z += path * direction.z;
                        }
                        if (in_copper) {
                          if (!copper_native_fragment_transport) {
                            const auto ion=beamline_em.projectile(cascade.z,cascade.a);
                            const auto response=beamline_em.at(0,ion);
                            const auto mean_loss=response.mean_loss(energy,path);
                            std::uint64_t draw_index=0;
                            auto uniform=[&](){return (rng::copper_loss_u32(random_seed,cascade.rng_stream,
                                step,draw_index++)>>8)*0x1p-24f;};
                            const auto draw=sample_beamline_fluctuation(energy,
                                ion>=0?beamline_em.species[ion].mass_MeV:0.f,cascade.z,cascade.a,
                                mean_loss,path,response,minibeam_copper_fragment_enable_energy_straggling,uniform);
                            atomic_add_relaxed<std::uint64_t>(minibeam_event_counts_device[ draw.valid?copper_proton_fragment_loss_slot:copper_proton_loss_failure_slot], 1U);
                            if(!draw.valid)break;
                            const auto loss=draw.loss;
                            if (loss >= energy - energy_cutoff_MeV) {
                                energy = 0.0F;
                                break;
                            }
                            const auto scatter_energy = energy - 0.5F * loss;
                            energy -= loss;
                            if (minibeam_copper_enable_mcs) {
                                const auto previous_path = copper_segment_path;
                                copper_segment_path += path;
                                const auto total_rms =
                                    highland_projected_rms_angle_device(
                                        scatter_energy, cascade.z, cascade.a,
                                        copper_segment_path,
                                        minibeam_copper_density,
                                        minibeam_copper_radiation_length);
                                const auto previous_rms =
                                    highland_projected_rms_angle_device(
                                        scatter_energy, cascade.z, cascade.a,
                                        previous_path,
                                        minibeam_copper_density,
                                        minibeam_copper_radiation_length);
                                direction = scatter_direction(
                                    direction,
                                    minibeam_copper_fragment_mcs_scale *
                                        sycl::sqrt(sycl::fmax(
                                            0.0F, total_rms * total_rms -
                                                      previous_rms * previous_rms)),
                                    random_seed, cascade.rng_stream, step, 0);
                            }
                            if (!terminal_copper_generation &&
                                !collision_in_step && inelastic_rate > 0.0F &&
                                nuclear_tau_active) {
                                nuclear_tau_remaining -= inelastic_rate * path;
                            }
                          }
                            if (collision_in_step) {
                                collided = true;
                                handle_copper_fragment_inelastic_device(
                                    minibeam_copper_nodes_device, minibeam_copper_node_count,
                                    minibeam_copper_offsets_device, minibeam_copper_indices_device,
                                    minibeam_copper_event_count,
                                    minibeam_copper_interactions_device,
                                    minibeam_copper_products_device, minibeam_copper_product_count,
                                    minibeam_copper_cascade_queue_device,
                                    minibeam_copper_cascade_count_device, max_secondaries,
                                    minibeam_event_counts_device,
                                    minibeam_fragment_miss_joint_counts_device,
                                    minibeam_fragment_miss_joint_energy_device,
                                    minibeam_fragment_miss_joint_depth_device,
                                    minibeam_fragment_miss_joint_remaining_device,
                                    cascade.z, cascade.a, energy,
                                    x, y, z, direction,
                                    energy_cutoff_MeV, random_seed, cascade.rng_stream,
                                    step, cascade.parent_history, reaction_generation_index,
                                    static_cast<std::uint16_t>(cascade.generation + 1U),
                                    species_category,
                                    minibeam_cos, minibeam_sin, minibeam_body,
                                    minibeam_slit_count, minibeam_slit_width,
                                    minibeam_slit_pitch, minibeam_slit_length,
                                    minibeam_slit_offset, minibeam_block_center_z,
                                    minibeam_block_thickness, block_exit_z);
                                energy = 0.0F;
                                break;
                            }
                        } else {
                            copper_segment_path = 0.0F;
                        }
                        ++step;
                    }
                    if (cascade_suspended) continue;
                    if (terminal_copper_generation) {
                        atomic_add_relaxed<std::uint64_t>(
                            minibeam_event_counts_device[
                                minibeam_fragment_terminal_track_slot + species_category], 1U);
                        atomic_add_relaxed<std::uint64_t>(
                            minibeam_event_counts_device[
                                minibeam_fragment_ignored_tau_micro_slot + species_category],
                            static_cast<std::uint64_t>(
                                sycl::fmax(0.0F, ignored_nuclear_tau) * 1.0e6F + 0.5F));
                        atomic_add_relaxed<std::uint64_t>(
                            minibeam_event_counts_device[
                                minibeam_fragment_ignored_probability_micro_slot + species_category],
                            static_cast<std::uint64_t>(
                                (1.0F - sycl::exp(-sycl::fmax(0.0F, ignored_nuclear_tau))) *
                                    1.0e6F + 0.5F));
                    }
                    if (collided) continue;
                    if (energy <= energy_cutoff_MeV ||
                        direction.z <= 1.0e-8F || step == 100000U) continue;
                    const auto to_water = -z / direction.z;
                    if (to_water < 0.0F) continue;
                    x += to_water * direction.x;
                    y += to_water * direction.y;

                    const auto output = atomic_add_relaxed<std::uint32_t>(*secondary_count_device, 1U);
                    if (output >= max_secondaries) {
                        atomic_add_relaxed<std::uint32_t>(*secondary_overflow_count_device, 1U);
                        atomic_add_relaxed<float>(*secondary_overflow_energy_device, energy);
                        continue;
                    }
                    SecondaryParticle water_child = cascade;
                    water_child.energy_MeV = energy;
                    water_child.pos_x_mm = x;
                    water_child.pos_y_mm = y;
                    water_child.pos_z_mm = 0.0F;
                    water_child.dir_x = direction.x;
                    water_child.dir_y = direction.y;
                    water_child.dir_z = direction.z;
                    // Copper and water use independent generation budgets.
                    // The dedicated Copper queue already enforced its cap;
                    // every survivor starts water at generation zero.
                    water_child.generation = 0U;
                    beamline_frame.to_patient(water_child.pos_x_mm,water_child.pos_y_mm,water_child.pos_z_mm,
                                              water_child.dir_x,water_child.dir_y,water_child.dir_z);
                    if(beamline_frame.enabled)advance_to_ct_box(water_child.pos_x_mm,water_child.pos_y_mm,water_child.pos_z_mm,
                        water_child.dir_x,water_child.dir_y,water_child.dir_z,voxel_min_x_mm,voxel_max_x_mm,
                        voxel_min_y_mm,voxel_max_y_mm,0.F,phantom_length_mm);
                    secondary_queue_device[output] = water_child;

                    // The primary kernel initially booked the complete
                    // terminal fragment energy as beamline-removed.  Restore
                    // exactly the kinetic energy that now reaches water.
                    hist_energy_add_device(hist_energy_ledger_device, kHistBeamlineRemoved, cascade.parent_history, -static_cast<DeviceReal>(energy));

                    record_copper_survivor_stats_device(
                        minibeam_event_counts_device, species_category, energy);
                        }
                    }).wait_and_throw();
            };
            if (continue_cascade) {
                std::uint32_t remaining = generation_size;
                for (unsigned round = 0; remaining; ++round) {
                    queue.fill(cascade_ctrl, 0U, 2);
                    queue.fill(cascade_hist, 0U, kCascadeBuckets);
                    launch_cascade(std::true_type{}, round != 0,
                                   (remaining < 4096 || round >= 64) ? 100000U : 64U, remaining);
                    queue.copy(cascade_ctrl + 1, &remaining, 1).wait_and_throw();
                    if (remaining) {
                        std::vector<std::uint32_t> hist(kCascadeBuckets), offs(kCascadeBuckets);
                        queue.copy(cascade_hist, hist.data(), kCascadeBuckets).wait_and_throw();
                        std::uint32_t total = 0;
                        for (unsigned b = 0; b < kCascadeBuckets; ++b) { offs[b] = total; total += hist[b]; }
                        if (total != remaining) throw std::runtime_error("Cu cascade continuation partition mismatch");
                        queue.copy(offs.data(), cascade_offs, kCascadeBuckets);
                        const std::size_t rem_global = ((static_cast<std::size_t>(remaining) + 255) / 256) * 256;
                        queue.parallel_for(
                            sycl::nd_range<1>{sycl::range<1>{rem_global}, sycl::range<1>{256}},
                            [=](sycl::nd_item<1> it) {
                                const auto idx = static_cast<std::uint32_t>(it.get_global_linear_id());
                                if (idx >= remaining) return;
                                const auto s = cascade_output[idx];
                                const auto dst = atomic_add_relaxed<std::uint32_t>(
                                    cascade_offs[cascade_states[s].bucket], 1U);
                                cascade_input[dst] = s;
                            }).wait_and_throw();
                    }
                }
            } else {
                queue.fill(cascade_ctrl, 0U, 2);
                launch_cascade(std::false_type{}, false, 100000U, generation_size);
            }
            mem_tracker.free(cascade_ctrl);
            if (cascade_hist) mem_tracker.free(cascade_hist);
            if (cascade_offs) mem_tracker.free(cascade_offs);
            copper_generation_begin = copper_generation_end;
            std::uint32_t next_end = 0;
            queue.copy(minibeam_copper_cascade_count_device, &next_end, 1)
                .wait_and_throw();
            copper_generation_end = std::min<std::uint32_t>(
                next_end, static_cast<std::uint32_t>(max_secondaries));
        }
        std::cout << "[minibeam-copper-cascade] generation_limit="
                  << minibeam_copper_fragment_cascade_generations
                  << " initial/final-queued=" << copper_cascade_count << '/'
                  << copper_generation_end << '\n';
    }

// Include contract: first phase inside transport_pipeline<Pipeline>.
// Establish the queue, package views, scoring/audit buffers and charged-particle
// queues used by all later phases. mem_tracker owns temporary device storage;
// an optional SyclTransportContext retains immutable packages between batches.
// Upload completion and the existing queue ordering are part of this contract.
    using SecondaryResumeState = SecondaryResumeStateT<BroadBeam>;
    ImmutableInputCache local_inputs;
    auto& inputs = context ? context->impl_->immutable_inputs : local_inputs;
    const auto input_hits_before = inputs.hits;
    const auto input_misses_before = inputs.misses;
    RuntimeScope runtime_transport("transport_total");
    RuntimeScope runtime_setup("transport_setup_including_upload");
    config.validate();
    std::cout<<"[transport-profile] requested="<<config.transport_profile
             <<" compiled_kernel="<<(BroadBeam?("broadbeam_fe"):"reference_detailed")<<"\n";
    if (!(context != nullptr && context->impl_->schneider_device.valid))
        validate_schneider_ct_startup(config);
    // Parse the large read-only packages on background threads while the
    // setup below proceeds; each consumer takes the same loader's result.
    // Nothing is prefetched when a process-level cache will serve it.
    {
        SchneiderCtDeviceContext uses{};
        uses.mode = config.material_physics_mode;
        uses.unified_water = config.unified_water_nuclear_transport;
        if (uses.uses_cinel03() &&
            !(context != nullptr && context->impl_->schneider_host_cache.valid)) {
            prefetch_cinel03(config.ct_schneider_primary_cinel03_file);
            prefetch_cinel03(config.ct_schneider_secondary_cinel03_file);
        }
        if (!BroadBeam && config.enable_minibeam) {
            if (!config.minibeam_copper_inclxx_file.empty() &&
                !inputs.contains<std::shared_ptr<Cinel03DeviceTables>>(input_cache_key(config.minibeam_copper_inclxx_file)))
                prefetch_cinel03(config.minibeam_copper_inclxx_file);
            if (!config.minibeam_copper_elastic_file.empty() &&
                !inputs.contains<std::vector<CopperElasticRecord>>(input_cache_key(config.minibeam_copper_elastic_file))) {
                const auto p = config.minibeam_copper_elastic_file;
                copper_elastic_prefetch().start(input_cache_key(p), [p] { return load_copper_elastic_events(p); });
            }
            if (config.minibeam_copper_fragment_native_transport && config.minibeam_copper_enable_elastic &&
                !config.minibeam_copper_fragment_elastic_file.empty() &&
                !inputs.contains<CopperFragmentElasticBank>(input_cache_key(config.minibeam_copper_fragment_elastic_file))) {
                const auto p = config.minibeam_copper_fragment_elastic_file;
                copper_fragment_elastic_prefetch().start(input_cache_key(p), [p] { return load_copper_fragment_elastic_raw(p); });
            }
            if (config.minibeam_copper_fragment_native_transport &&
                !config.minibeam_copper_fragment_urban_package_file.empty() &&
                !inputs.contains<UrbanMcsPackage>(input_cache_key(config.minibeam_copper_fragment_urban_package_file))) {
                const auto p = config.minibeam_copper_fragment_urban_package_file;
                urban_mcs_prefetch().start(input_cache_key(p), [p] { return UrbanMcsPackage::load(p); });
            }
        }
        if (!config.urban_mcs_package_file.empty() &&
            !inputs.contains<UrbanMcsPackage>(input_cache_key(config.urban_mcs_package_file))) {
            const auto p = config.urban_mcs_package_file;
            urban_mcs_prefetch().start(input_cache_key(p), [p] { return UrbanMcsPackage::load(p); });
        }
        if (!config.all_ion_elastic_file.empty() &&
            !inputs.contains<AllIonElasticTable>(input_cache_key(config.all_ion_elastic_file))) {
            const auto p = config.all_ion_elastic_file;
            all_ion_elastic_prefetch().start(input_cache_key(p), [p] { return AllIonElasticTable::load(p); });
        }
        if (!(context != nullptr && context->impl_->unified_em_cache.valid))
            prefetch_unified_em(unified_em_request(config));
    }

    const auto start = std::chrono::steady_clock::now();
    const auto& table_energies = stopping_power.energies();
    if (table_energies.size() < 2 || !is_uniform_grid(table_energies)) {
        throw std::invalid_argument("Stopping power table must have a uniform energy grid");
    }

    const auto resolved_device_name =
        device_name;

    sycl::queue local_queue = (context != nullptr)
                                  ? context->impl_->queue
                                  : make_sycl_queue(resolved_device_name);
    auto& queue = local_queue;
    const auto device = queue.get_device();
    if (!matches_gpu_backend(device, device_name))
        throw std::invalid_argument("Transport queue does not match requested GPU backend");

    const auto device_memory_budget_bytes =
        config.device_memory_budget_gib > 0.0
            ? static_cast<std::size_t>(config.device_memory_budget_gib *
                                       1024.0 * 1024.0 * 1024.0)
            : std::size_t{0};
    DeviceMemoryTracker mem_tracker{queue, device_memory_budget_bytes};

    const auto free_device = [&](auto* pointer) {
        mem_tracker.free(const_cast<void*>(static_cast<const void*>(pointer)));
    };
    const auto alloc_scratch = [&]<class T>(const char* name, std::size_t count) -> T* {
        if (count == 0) return nullptr;
        if (context != nullptr)
            return context->impl_->scratch_buffers.template acquire<T>(name, count, mem_tracker);
        return mem_tracker.allocate_or_throw<T>(count);
    };
    const auto alloc_scratch_zeroed = [&]<class T>(const char* name, std::size_t count,
                                                   bool wait = false) -> T* {
        if (count == 0) return nullptr;
        if (context != nullptr)
            return context->impl_->scratch_buffers.template acquire_zeroed<T>(name, count, mem_tracker, wait);
        return mem_tracker.allocate_zeroed<T>(count, wait);
    };
    const auto upload_table = [&]<class T>(const std::shared_ptr<ResidentPhysicsTables>& resident,
                                          const char* name,
                                          const std::vector<T>& values) -> T* {
        if (values.empty()) return nullptr;
        if (resident) return resident->upload(name, values, mem_tracker);
        return mem_tracker.upload(values, true);
    };
    const auto upload_urban_view = [&](const std::shared_ptr<ResidentPhysicsTables>& resident,
                                       const UrbanMcsPackage& package) -> UrbanMcsView {
        return {upload_table(resident, "materials", package.materials),
                upload_table(resident, "species", package.species),
                upload_table(resident, "records", package.records),
                upload_table(resident, "mfps", package.mfps),
                upload_table(resident, "factor_guards", package.factor_guards),
                static_cast<unsigned>(package.materials.size()),
                static_cast<unsigned>(package.species.size())};
    };

    const auto number_of_histories = config.number_of_histories;
    const auto number_of_bins = config.number_of_bins();
    const auto number_of_voxels = config.number_of_voxels();

    const bool use_unified_water = config.unified_water_nuclear_transport;

    bool use_schneider_primary_xs = use_unified_water;
    constexpr std::size_t kSchneiderDiagSlots =
        static_cast<std::size_t>(SchneiderDiagSlot::Count);
    constexpr std::size_t kSchneiderFloatSlots =
        static_cast<std::size_t>(SchneiderFloatSlot::Count);
    DeviceCounterT* schneider_diag_device = nullptr;
    float* schneider_float_device = nullptr;
    float* schneider_sub_energy_device = nullptr;
    // Bounded per-record logs (Schneider CT only). Capacities are generous
    // for full-shard runs (50k needs ~10^2 entries); overflow is counted,
    // never silently wrapped.
    constexpr std::uint32_t kSchneiderMissLogCap = 1U << 19;   // 524288
    constexpr std::uint32_t kSchneiderTrackLogCap = 1U << 19;  // 524288
    SchneiderMissRecord* schneider_miss_device = nullptr;
    SchneiderUnsupportedTrack* schneider_track_log_device = nullptr;
    std::uint32_t* schneider_miss_count_device = nullptr;
    std::uint32_t* schneider_track_count_device = nullptr;
    constexpr std::size_t kIonSpeciesEnergySlots =
        TransportResult::species_ledger_species_count *
        TransportResult::species_ledger_metric_count;
    float* ion_species_energy_device = nullptr;
    // grid_deposited_in/out are stored in the sharded history-energy ledger.
    constexpr std::size_t kIonSpeciesTerminalSlots =
        IonSpeciesLedgerSchema::species_count *
        IonSpeciesLedgerSchema::terminal_reason_count;
    DeviceCounterT* ion_species_terminal_device = nullptr;

    // Read-only species ledger is mode-independent: secondary EM transport
    // records per-species deposited/escaped energy unconditionally on device
    // (null-checked increments), so these two buffers remain in the shared
    // CINEL03 framework. No physics effect:
    // ledger writes are isolated atomics into dedicated buffers.
    ion_species_energy_device = alloc_scratch_zeroed.template operator()<float>("ion_sp_en", kIonSpeciesEnergySlots);
    ion_species_terminal_device = alloc_scratch_zeroed.template operator()<DeviceCounterT>("ion_sp_term", kIonSpeciesTerminalSlots);

    // Explicit in-grid/outside-grid deposited-energy sinks (global MeV).
    // Every site crediting deposited ledgers splits the same amount here
    // using that site's paired voxel-scorer guard, so total ≈ in + outside
    // and voxel_sum ≈ in_grid hold by construction. Double precision:
    // global accumulators reach 1e10 MeV where float32 atomics would absorb
    // MeV-scale adds.
    // grid_deposited_in/out zeroed with hist_energy_ledger_device below.

    // CT grid
    const auto enable_ct_grid = config.enable_ct_grid;
    float ct_origin_x = 0.0F, ct_origin_y = 0.0F, ct_origin_z = 0.0F;
    float ct_spacing_x = 0.0F, ct_spacing_y = 0.0F, ct_spacing_z = 0.0F;
    std::uint32_t ct_nx = 0, ct_ny = 0, ct_nz = 0;
    float* ct_density_device = nullptr;
    std::uint8_t* ct_material_device = nullptr;
    bool ct_material_ids_are_schneider_sections = false;
    const auto ct_skip_homogeneous_face_clamp = config.ct_skip_homogeneous_face_clamp;

    // Water/Schneider charged-particle energy loss has one implementation.
    const float maximum_mean_loss_fraction = BroadBeam ? static_cast<float>(config.broadbeam_maximum_mean_loss_fraction) : .01f;
    UnifiedEmDevice unified_device;
    UnifiedEmMaterial* unified_materials=nullptr;
    UnifiedEmSpecies* unified_species=nullptr;
    unsigned* unified_energy_index=nullptr;
    unsigned* unified_failure_count=nullptr;
    UnifiedEmFailureRecord* unified_failure_records=nullptr;
    UnifiedEmRecord* unified_records=nullptr;
    UnifiedEmNode* unified_nodes=nullptr;
    DeviceCounterT* unified_audit=nullptr;
    float* unified_audit_loss_mev=nullptr;

    const bool global_urban=!BroadBeam && config.multiple_scattering_model=="urban_v2";
    std::cout << "[medium-mcs] primary=" << config.primary_medium_scattering_model()
              << " secondary=" << config.secondary_medium_scattering_model() << '\n';
    const bool uses_urban_package=global_urban;
    const bool retain_physics_device = context != nullptr;
    const auto nuclear_input_key = [](const std::filesystem::path& path) {
        return !path.empty() && std::filesystem::exists(path)
            ? input_cache_key(path) : path.string()+"|missing";
    };
    const std::string schneider_signature =
        std::to_string(config.primary_atomic_number)+":"+std::to_string(config.primary_mass_number)+"|"+
        std::to_string(config.primary_ion().rest_mass_MeV)+"|"+
        std::to_string(resolve_primary_mass_MeV(config.primary_atomic_number,
            config.primary_mass_number, PrimaryMassConvention::Nuclear,
            config.primary_nuclear_mass_MeV))+"|"+
        nuclear_input_key(config.ct_schneider_primary_rate_file)+"|"+
        nuclear_input_key(config.ct_schneider_primary_cinel03_file)+"|"+
        nuclear_input_key(config.ct_schneider_secondary_rate_file)+"|"+
        nuclear_input_key(config.ct_schneider_secondary_cinel03_file)+"|"+
        std::to_string(static_cast<int>(config.material_physics_mode))+"|"+
        std::to_string(config.unified_water_nuclear_transport)+"|"+
        std::to_string(config.enable_secondary_transport)+"|"+
        std::to_string(static_cast<int>(config.run_mode))+"|"+device_name+
        (config.unified_water_nuclear_transport ? "|"+nuclear_input_key(config.unified_water_material_file)+
            "|"+nuclear_input_key(config.ct_schneider_file.empty()
                ? std::filesystem::path("data/materials/schneider_hu.txt") : config.ct_schneider_file) : "");
    if (context) {
        auto& cached=context->impl_->schneider_device;
        if (cached.signature!=schneider_signature)
            cached=SyclTransportContext::Impl::CachedSchneiderDevice{};
    }

    if (context && retain_physics_device) {
        if (!uses_urban_package) context->impl_->resident_urban.reset();
        if (config.urban_water_condensed_response_file.empty()) context->impl_->resident_condensed.reset();
        if (BroadBeam || !config.enable_minibeam) {
            context->impl_->resident_air.reset();
            context->impl_->resident_beamline_em.reset();
            context->impl_->resident_minibeam_copper.reset();
        }
        if (BroadBeam || !config.enable_minibeam || !config.minibeam_copper_fragment_native_transport)
            context->impl_->resident_copper_ions.reset();
        if (config.all_ion_elastic_file.empty())
            context->impl_->resident_all_elastic.reset();
    }
    const auto resident_tables = [&](auto& slot,const std::string& key,const char* name) {
        const bool hit=slot && slot->signature==key;
        if (!hit) slot=std::make_shared<ResidentPhysicsTables>(queue,key);
        mem_tracker.account_retained(slot->bytes);
        std::cout<<"[device-physics-cache] "<<name<<" "<<(hit?"hit":"miss")
                 <<" resident_bytes="<<slot->bytes<<"\n";
        return slot;
    };

    const float urban_water_half_width_mm=static_cast<float>(config.urban_water_half_width_mm);
    UrbanMcsView urban_device{};
    std::vector<UrbanMcsSpecies> urban_species_host;
    std::uint64_t* urban_step_counts=nullptr;
    if(uses_urban_package) {
        const auto urban_key = input_cache_key(config.urban_mcs_package_file);
        const auto& package = inputs.get<UrbanMcsPackage>(urban_key,
            [&] { return urban_mcs_prefetch().take(urban_key, [&] { return UrbanMcsPackage::load(config.urban_mcs_package_file); }); });
        if (global_urban) {
            const auto index = package.view().projectile(config.primary_atomic_number, config.primary_mass_number);
            if (index < 0) throw std::invalid_argument("Urban package lacks the YAML primary projectile");
            config.require_primary_reference_mass(package.species[index].mass_mev, "Urban package");
            if ((!BroadBeam && config.enable_minibeam) &&
                package.view().material(-2, static_cast<float>(config.minibeam_copper_density_g_per_cm3)) < 0)
                throw std::invalid_argument("Global minibeam Urban requires a G4_Cu (-2) material record");
        }

        auto resident = retain_physics_device
            ? resident_tables(context->impl_->resident_urban,
                              input_cache_key(config.urban_mcs_package_file), "urban")
            : nullptr;
        urban_device = upload_urban_view(resident, package);
        urban_species_host = package.species;
        urban_device.ct_density_scaling = config.urban_ct_density_scaling;
        if (config.urban_ct_density_scaling)
            std::cout << "[urban-v2] CT continuous26 unrestricted loss/range; native MSC density scaling; additional elastic recoils retain their separate native context\n";
        urban_step_counts = alloc_scratch_zeroed.template operator()<std::uint64_t>("urban_steps", 2 * package.species.size());
        std::cout<<"[urban-v2] "
                 <<"global all transported charged ions"
                 <<"; materials="<<package.materials.size()
                 <<" species="<<package.species.size()<<"\n";
    }
    CondensedView condensed_device{};
    if (!config.urban_water_condensed_response_file.empty()) {
        const auto& response = inputs.get<UrbanCondensedResponsePackage>(
            input_cache_key(config.urban_water_condensed_response_file), [&] {
                return UrbanCondensedResponsePackage::load(config.urban_water_condensed_response_file);
            });
        bool same_mass = false;
        for (const auto& ion : urban_species_host)
            if (ion.z == response.header.z && ion.a == response.header.a)
                same_mass = ion.mass_mev == response.header.mass;
        if (!same_mass || float(config.water_density_g_per_cm3) != response.header.density)
            throw std::runtime_error("Condensed response/Urban water identity or mass mismatch");
        auto resident = retain_physics_device
            ? resident_tables(context->impl_->resident_condensed,
                              input_cache_key(config.urban_water_condensed_response_file),
                              "urban-water-condensed")
            : nullptr;
        condensed_device = {
            response.header,
            upload_table(resident, "energies", response.energies),
            upload_table(resident, "lengths", response.lengths),
            upload_table(resident, "data", response.data),
            upload_table(resident, "probability_energies", response.probability_energies),
            upload_table(resident, "no_subdivision", response.no_subdivision),
            upload_table(resident, "nodes", response.nodes),
            upload_table(resident, "branches", response.branches)};
    }
    UrbanMcsView copper_fragment_urban_device{};
    std::vector<UrbanMcsSpecies> copper_fragment_species_host;
    std::shared_ptr<ResidentPhysicsTables> copper_ion_resident;
    if (!BroadBeam && config.enable_minibeam && config.minibeam_copper_fragment_native_transport) {
        const auto cu_frag_urban_key = input_cache_key(config.minibeam_copper_fragment_urban_package_file);
        const auto& package = inputs.get<UrbanMcsPackage>(cu_frag_urban_key,
            [&] { return urban_mcs_prefetch().take(cu_frag_urban_key, [&] { return UrbanMcsPackage::load(config.minibeam_copper_fragment_urban_package_file); }); });
        if (package.materials.size() != 1 || package.view().material(-2,8.96F) < 0)
            throw std::runtime_error("Cu fragment Urban package requires exact G4_Cu only");
        if (retain_physics_device)
            copper_ion_resident = resident_tables(
                context->impl_->resident_copper_ions,
                input_cache_key(config.minibeam_copper_fragment_urban_package_file) + ":" +
                    (config.minibeam_copper_enable_elastic
                         ? input_cache_key(config.minibeam_copper_fragment_elastic_file)
                         : "elastic-disabled"),
                "copper-ions");
        copper_fragment_urban_device = upload_urban_view(copper_ion_resident, package);
        copper_fragment_species_host=package.species;
        std::cout<<"[copper-ion-packages] native_fragment_species="<<package.species.size()<<'\n';
    }
    // Minibeam beamline air always uses global Urban v2 with exact Cu/air boundaries.
    const bool minibeam_air_urban = !BroadBeam && config.enable_minibeam;
    const float air_slit_max_step = static_cast<float>(config.minibeam_air_slit_max_step_mm);
    UrbanMcsView air_urban_device{};
    int air_urban_projectile = -1;
    if (minibeam_air_urban) {
        if (!config.minibeam_copper_exact_material_boundaries)
            throw std::invalid_argument("Minibeam air Urban requires exact material boundaries");
        const auto& package = inputs.get<UrbanMcsPackage>(input_cache_key(config.minibeam_air_urban_package_file),
            [&] { return UrbanMcsPackage::load(config.minibeam_air_urban_package_file); });
        air_urban_projectile = package.view().projectile(config.primary_atomic_number, config.primary_mass_number);
        if (package.materials.size() != 1 || package.materials[0].section != -3 || air_urban_projectile < 0)
            throw std::invalid_argument("Air Urban requires a G4_AIR (-3) bank containing source ZA");
        config.require_primary_reference_mass(package.species[air_urban_projectile].mass_mev, "Air Urban package");
        auto resident = retain_physics_device
            ? resident_tables(context->impl_->resident_air,
                              input_cache_key(config.minibeam_air_urban_package_file), "air")
            : nullptr;
        air_urban_device = upload_urban_view(resident, package);
        std::cout << "[air-urban] primary beamline G4_AIR\n";
    }
    bool nonion_primary_package_safe=true;
    {
        const std::string unified_em_signature =
            input_cache_key(config.em_package_file);
        std::shared_ptr<const UnifiedEmPackage> unified_package;
        bool unified_em_cache_hit=false;
        if(context!=nullptr){
            auto& cached=context->impl_->unified_em_cache;
            if(cached.valid && cached.signature==unified_em_signature){
                unified_package=cached.package;
                unified_em_cache_hit=true;
            }
        }
        if(!unified_package){
            // The prefetch result includes strict native package validation.
            unified_package=runtime_call("unified_em_package_load_verify",[&]{return take_unified_em(unified_em_request(config));});
            if(context!=nullptr){
                auto& cached=context->impl_->unified_em_cache;
                cached.valid=true;cached.signature=unified_em_signature;
                cached.package=unified_package;
            }
        }
        const auto& package=*unified_package;
        if(package.materials.size()!=26 || package.continuous_descriptors.size()!=468)
            throw std::invalid_argument("GPU transport requires the continuous26-composition EMCNT001 package; archived density-state packages are host diagnostics only");
        bool primary_record_found = false;
        for (const auto& record : package.records) {
            if (record.z == static_cast<unsigned>(config.primary_atomic_number) &&
                record.a == static_cast<unsigned>(config.primary_mass_number)) {
                primary_record_found = true;
                if(record.is_ion!=0)nonion_primary_package_safe=false;
                for(unsigned j=0;j<record.node_count;++j)
                    if(package.nodes[record.node_offset+j].fluctuation==1)nonion_primary_package_safe=false;
                config.require_primary_reference_mass(record.mass, "Unified EM package");
            }
        }
        if (!primary_record_found)
            throw std::invalid_argument("Unified EM package lacks the YAML primary projectile");
        auto resident = retain_physics_device
            ? resident_tables(context->impl_->resident_em, unified_em_signature, "em")
            : nullptr;
        std::cout << "[physics-cache] unified_em=" << (unified_em_cache_hit ? "hit" : "miss")
                  << " nodes=" << package.nodes.size() << "\n";
        RuntimeScope t_em_device("setup_em_device_upload");
        std::cout << "[medium-em] full Universal/Ion loss; unrestricted variance; range-based step; no delta-moment sidecar\n";
        unified_failure_count = alloc_scratch_zeroed.template operator()<unsigned>("uem_fail_cnt", 1);
        unified_failure_records = alloc_scratch.template operator()<UnifiedEmFailureRecord>("uem_fail_rec", 16);
        unified_audit = alloc_scratch_zeroed.template operator()<DeviceCounterT>(
            "uem_audit", kUnifiedEmAuditCounters * kUnifiedEmAuditShards);
#if defined(MYGO_ADAPTIVECPP_METAL)
        unified_audit_loss_mev = alloc_scratch_zeroed.template operator()<float>(
            "uem_audit_loss_mev", kUnifiedEmAuditShards);
#endif
        unified_energy_index = (resident && resident->contains("energy_index"))
            ? resident->template get<unsigned>("energy_index")
            : upload_table(resident, "energy_index", build_unified_em_index(package));
        unified_materials = upload_table(resident, "materials", package.materials);
        unified_species = upload_table(resident, "species", package.species);
        unified_records = upload_table(resident, "records", package.records);
        unified_nodes = upload_table(resident, "nodes", package.nodes);

        unified_device = {unified_materials, unified_species, unified_records, unified_nodes, unified_energy_index};
        if (!package.continuous_descriptors.empty()) {
            unified_device.continuous_descriptors = upload_table(resident, "continuous_descriptors", package.continuous_descriptors);
            unified_device.continuous_scalars = upload_table(resident, "continuous_scalars", package.continuous_scalars);
            unified_device.unrestricted_ranges = upload_table(resident, "unrestricted_ranges", package.unrestricted_ranges);
            unified_device.continuous_scalar_count = package.continuous_scalar_count;
            std::cout << "[em-continuous-density] compositions=" << package.materials.size()
                      << " density_response_states=0 range=unrestricted-prefix\n";
        }

        t_em_device.finish();
        std::cout<<"[unified-em] unrestricted electronic stopping/range for all 18 charged ions; water + Schneider continuous density; single unrestricted fluctuation draw; residual-range stepping\n";
    }
    // One host-table cache per process for the Schneider nuclear packages.
    // Reset only when
    // the validated inputs or device change.
    SchneiderHostCache* schneider_host_cache = nullptr;
    if (context != nullptr) {
        auto& cache = context->impl_->schneider_host_cache;
        if (!cache.valid || cache.signature != schneider_signature) {
            cache = SchneiderHostCache{};
            cache.signature = schneider_signature;
            cache.valid = true;
        }
        schneider_host_cache = &cache;
    }
    const auto ct_secondary_exact_faces = config.ct_secondary_exact_faces;



    if (enable_ct_grid) {
        std::shared_ptr<const CtGrid> grid_storage;
        const auto make_geometry = [&]() { return CtGrid::load(config.ct_grid_file); };
        const auto geometry_key=ct_input_key(config.ct_grid_file);
        if(context) {
            auto& cached=context->impl_->ct_geometry;
            const bool hit=cached.grid && cached.geometry_key==geometry_key;
            if(!hit) {
                queue.wait_and_throw();
                if(cached.density)sycl::free(cached.density,queue);
                if(cached.material)sycl::free(cached.material,queue);
                cached={};cached.grid=make_geometry();cached.geometry_key=geometry_key;
            }
            grid_storage=cached.grid;
            std::cout<<"[ct-geometry-cache] "<<(hit?"hit":"miss")
                     <<" medium="<<(enable_ct_grid?"Schneider_CT":"Water_75eV")<<'\n';
        } else grid_storage=make_geometry();
        const auto& grid=*grid_storage;
        if(enable_ct_grid) {
            if (grid.file_version < CtGrid::version_value)
                throw std::invalid_argument("Unified EM CT requires a Schneider grid with section IDs");
            for (const auto section : grid.material_id)
                if (section >= 25)
                    throw std::invalid_argument("Unified EM CT material section must be in [0,24]");
        }
        ct_origin_x = grid.origin_x_mm;
        ct_origin_y = grid.origin_y_mm;
        // TPS poses and the scorer rebase the CT z low edge to zero. Material
        // lookup and secondary transport must use that same internal frame.
        ct_origin_z = 0.0F;
        ct_spacing_x = grid.spacing_x_mm;
        ct_spacing_y = grid.spacing_y_mm;
        ct_spacing_z = grid.spacing_z_mm;
        ct_nx = grid.nx;
        ct_ny = grid.ny;
        ct_nz = grid.nz;
        ct_material_ids_are_schneider_sections =
            enable_ct_grid && grid.file_version >= CtGrid::version_value;

        const auto voxel_count = static_cast<std::size_t>(ct_nx) * ct_ny * ct_nz;
        if(context) {
            auto& cached=context->impl_->ct_geometry;
            if(!cached.density || !cached.material) {
                if(cached.density) {sycl::free(cached.density,queue);cached.density=nullptr;}
                if(cached.material) {sycl::free(cached.material,queue);cached.material=nullptr;}
                cached.density=sycl::malloc_device<float>(voxel_count,queue);
                cached.material=sycl::malloc_device<std::uint8_t>(voxel_count,queue);
                if(!cached.density || !cached.material)throw std::bad_alloc();
                queue.copy(grid.density_g_per_cm3.data(),cached.density,voxel_count);
                queue.copy(grid.material_id.data(),cached.material,voxel_count).wait_and_throw();
            }
            ct_density_device = cached.density;
            ct_material_device = cached.material;
        } else {
            ct_density_device = mem_tracker.upload(grid.density_g_per_cm3, false);
            ct_material_device = mem_tracker.upload(grid.material_id, true);
        }

        if constexpr((std::is_same_v<Pipeline,pipelines::ProtonBroadbeam> || std::is_same_v<Pipeline,pipelines::CarbonBroadbeam> || std::is_same_v<Pipeline,pipelines::ProtonMinibeam> || std::is_same_v<Pipeline,pipelines::CarbonMinibeam>)) {
            if(enable_ct_grid && !use_unified_water) {
                RuntimeScope fields_setup("setup_ct_exact_material_fields");
                const auto key=geometry_key+"|"+input_cache_key(config.em_package_file)+"|"+
                    device_name+"|ct_exact_fields_unrestricted_v1";
                auto resident=context ? resident_tables(context->impl_->resident_ct_fields,key,"ct_exact_fields") : nullptr;
                std::uint16_t* voxel_tuples=nullptr;
                UnifiedEmCtFields* fields=nullptr;
                unsigned tuple_count=0;
                if(resident && resident->contains("ready")) {
                    voxel_tuples=resident->template get<std::uint16_t>("voxels");
                    fields=resident->template get<UnifiedEmCtFields>("fields");
                    tuple_count=static_cast<unsigned>(resident->blocks.at("fields").count/18);

                } else {
                    std::unordered_map<std::uint64_t,std::uint16_t> directory;
                    std::vector<std::uint16_t> indices(voxel_count);
                    std::vector<float> densities;
                    std::vector<std::uint8_t> sections;
                    bool too_many=false;
                    for(std::size_t i=0;i<voxel_count;++i) {
                        std::uint32_t bits;std::memcpy(&bits,&grid.density_g_per_cm3[i],sizeof bits);
                        const auto id=std::uint64_t(bits)|(std::uint64_t(grid.material_id[i])<<32);
                        auto it=directory.find(id);
                        if(it==directory.end()) {
                            if(directory.size()>=65536){too_many=true;break;}
                            const auto index=static_cast<std::uint16_t>(directory.size());
                            it=directory.emplace(id,index).first;
                            densities.push_back(grid.density_g_per_cm3[i]);sections.push_back(grid.material_id[i]);
                        }
                        indices[i]=it->second;
                    }
                    // Optional memoization can be ineligible without changing the
                    // underlying continuous-density evaluation or physics coverage.
                    if(!too_many) {
                        tuple_count=densities.size();
                        voxel_tuples = upload_table(resident, "voxels", indices);
                        auto* rho = upload_table(resident, "densities", densities);
                        auto* section = upload_table(resident, "sections", sections);
                        fields = upload_table(resident, "fields", std::vector<UnifiedEmCtFields>(tuple_count * 18));
                        const auto source=unified_device;
                        queue.parallel_for(sycl::range<1>(tuple_count*18),[=](sycl::id<1> id) {
                            const unsigned i=id[0],t=i/18,ion=i%18;
                            const auto state=source.select(section[t],rho[t],ion);
                            UnifiedEmCtFields value;value.valid=state.valid;
                            if(state.valid){const auto p=state.point();value.material=p.material;value.coordinate=p.continuous_coordinate;}
                            fields[i]=value;
                        }).wait_and_throw();
                        if(resident)resident->upload("ready",std::vector<unsigned>{1},mem_tracker);
                    }
                }
                unified_device.ct_fields=fields;unified_device.ct_fields_voxels=voxel_tuples;
                unified_device.ct_fields_count=tuple_count;
                std::cout<<"[ct-exact-material-fields] tuples="<<tuple_count<<" voxels="<<voxel_count
                         <<" enabled="<<(fields!=nullptr)<<"\n";
            }
        }

        if (enable_ct_grid) {
            use_schneider_primary_xs = config.nuclear_model != "none";
            if (use_schneider_primary_xs) {
                const auto rate_ver_key = input_cache_key(config.ct_schneider_primary_rate_file) + "|schneider_rate_ver";
                const auto ver = inputs.get<std::uint32_t>(rate_ver_key, [&] {
                    return schneider_rate_binary_version(config.ct_schneider_primary_rate_file);
                });
                if (ver != 3)
                    throw std::runtime_error("Schneider CT requires masked primary rate v3");
                std::cout << "[schneider-primary-xs] mode=primary-masked-binary-v3\n";
            }
        }
    }

    // Spot batching / TPS source
    const auto primary_spot_count = config.primary_spot_batch.size();
    auto* primary_spots_device = mem_tracker.upload(config.primary_spot_batch, true);

    const bool use_all_elastic = !config.all_ion_elastic_file.empty();
    AllIonElasticView all_elastic{};
    const int primary_elastic_projectile = all_elastic.projectile(
        config.primary_atomic_number, config.primary_mass_number);
    if (use_all_elastic && primary_elastic_projectile < 0)
        throw std::invalid_argument("All-ion elastic has no record for the YAML primary projectile");
    ElasticRecoilStoppingView recoil_stopping{};
    ElasticRecoilStoppingView let_recoil_stopping{};
    float* elastic_energy = nullptr; // local, queued charged, overflow
    std::uint32_t* elastic_audit = nullptr; // primary, secondary, bad query, unsupported recoil
    std::shared_ptr<ResidentPhysicsTables> all_elastic_resident;
    if(use_all_elastic) {
        const bool need_let_recoil = !config.letd_output_prefix.empty() &&
            config.letd_estimator == LetdEstimator::ElectronicStoppingPower &&
            !(config.primary_atomic_number == 1 && config.primary_mass_number == 1);
        const std::string elastic_key =
            input_cache_key(config.elastic_recoil_stopping_file) + "|" +
            input_cache_key(config.all_ion_elastic_file) + "|" +
            (need_let_recoil ? input_cache_key(config.letd_recoil_electronic_stopping_file) : std::string("nolet")) + "|" +
            std::to_string(primary_elastic_projectile) + "|" +
            std::to_string(enable_ct_grid) + "|" + std::string(Pipeline::name);
        if (retain_physics_device)
            all_elastic_resident = resident_tables(context->impl_->resident_all_elastic, elastic_key, "all-elastic");
        const auto upload_el = [&]<class T>(const char* name, const std::vector<T>& v) {
            return upload_table(all_elastic_resident, name, v);
        };
        const auto& stop = inputs.get<ElasticRecoilStoppingTable>(input_cache_key(config.elastic_recoil_stopping_file),
            [&] { return ElasticRecoilStoppingTable::load(config.elastic_recoil_stopping_file); });
        auto* keys = upload_el("recoil_keys", stop.keys);
        auto* se = upload_el("recoil_energies", stop.energies);
        auto* sv = upload_el("recoil_values", stop.values);
        recoil_stopping={keys,se,sv,static_cast<std::uint32_t>(stop.keys.size()/2),static_cast<std::uint32_t>(stop.energies.size())};
        if (all_elastic_resident && all_elastic_resident->contains("recoil_full_nodes") && all_elastic_resident->contains("recoil_full_ranges")) {
            recoil_stopping.full_nodes = all_elastic_resident->get<BeamlineEmNode>("recoil_full_nodes");
            recoil_stopping.full_ranges = all_elastic_resident->get<DeviceReal>("recoil_full_ranges");
        } else {
            // Integrate the actual full total-stopping recoil response, so Urban
            // never queries its separate restricted-loss vectors for these ions.
            std::vector<BeamlineEmNode> full_nodes(stop.values.size());
            std::vector<DeviceReal> full_ranges(stop.values.size());
            const auto ne=stop.energies.size();
            for(unsigned p=0;p<stop.keys.size()/2;++p)for(unsigned m=0;m<26;++m) {
                const auto base=(p*26+m)*ne;double range=0;
                for(unsigned j=0;j<ne;++j) {
                    const float energy=stop.energies[j]*stop.keys[2*p+1];
                    const float sp=stop.values[base+j];full_nodes[base+j]={energy,sp,0,0};
                    if(!j)range=2.*energy/sp;
                    else range+=linear_stopping_path(double(energy)-full_nodes[base+j-1].energy,
                        double(full_nodes[base+j-1].stopping),double(sp));
                    full_ranges[base+j]=range;
                    if(!std::isfinite(full_ranges[base+j]) || !(full_ranges[base+j]>0) ||
                       (j&&full_ranges[base+j]<=full_ranges[base+j-1]))
                        throw std::runtime_error("Invalid unrestricted recoil CSDA range");
                }
            }
            recoil_stopping.full_nodes = upload_el("recoil_full_nodes", full_nodes);
            recoil_stopping.full_ranges = upload_el("recoil_full_ranges", full_ranges);
        }
        if (need_let_recoil) {
            if (config.letd_recoil_electronic_stopping_file.empty())
                throw std::invalid_argument("LET with all-ion elastic requires letd_recoil_electronic_stopping_file");
            const auto& electronic = inputs.get<ElasticRecoilStoppingTable>(
                input_cache_key(config.letd_recoil_electronic_stopping_file), [&] {
                    return ElasticRecoilStoppingTable::load_electronic(config.letd_recoil_electronic_stopping_file);
                });
            if (electronic.keys != stop.keys || electronic.energies != stop.energies)
                throw std::invalid_argument("LET electronic recoil bank must match transport isotope/energy coverage");
            auto* values = upload_el("let_recoil_values", electronic.values);
            let_recoil_stopping = {keys,se,values,recoil_stopping.np,recoil_stopping.ne};
        }
        const auto elastic_bank_key = input_cache_key(config.all_ion_elastic_file);
        const auto& bank = inputs.get<AllIonElasticTable>(elastic_bank_key,
            [&] { return all_ion_elastic_prefetch().take(elastic_bank_key, [&] { return AllIonElasticTable::load(config.all_ion_elastic_file); }); });
        config.require_primary_reference_mass(bank.masses[primary_elastic_projectile], "Elastic package");
        auto* e = upload_el("elastic_energies", bank.energies);
        auto* r = upload_el("elastic_rates", bank.rates);
        auto* a = upload_el("elastic_samples", bank.samples);
        std::vector<DeviceReal> masses_vec(bank.masses.begin(), bank.masses.begin() + 18);
        auto* m = upload_el("elastic_masses", masses_vec);
        elastic_audit = alloc_scratch_zeroed.template operator()<std::uint32_t>("el_audit", 12);
        elastic_energy = alloc_scratch_zeroed.template operator()<float>("el_energy", 3);
        all_elastic={e,r,a,m,static_cast<std::uint32_t>(bank.energies.size()),bank.nq};
        if constexpr(std::is_same_v<Pipeline,pipelines::CarbonBroadbeam> || std::is_same_v<Pipeline,pipelines::CarbonMinibeam> || std::is_same_v<Pipeline,pipelines::ProtonBroadbeam>) {
          if(enable_ct_grid || (std::is_same_v<Pipeline,pipelines::ProtonBroadbeam> && use_unified_water)) {
            if (all_elastic_resident && all_elastic_resident->contains("species_totals")) {
                all_elastic.species_totals = all_elastic_resident->get<float>("species_totals");
            } else {
                const auto ne=bank.energies.size();std::vector<float> totals(18*26*ne,0.0F);
                for(std::size_t projectile=0;projectile<18;++projectile)
                  for(std::size_t section=0;section<26;++section)
                    for(std::size_t node=0;node<ne;++node)
                      for(std::size_t target=0;target<13;++target)
                        totals[(projectile*26+section)*ne+node]+=bank.rates[((projectile*26+section)*13+target)*ne+node];
                all_elastic.species_totals = upload_el("species_totals", totals);
            }
          }
        }
        if constexpr(std::is_same_v<Pipeline,pipelines::ProtonBroadbeam> || std::is_same_v<Pipeline,pipelines::ProtonMinibeam>) {
          if (enable_ct_grid || use_unified_water) {
            if (all_elastic_resident && all_elastic_resident->contains("primary_totals")) {
                all_elastic.primary_totals = all_elastic_resident->get<float>("primary_totals");
            } else {
                const auto ne=bank.energies.size();std::vector<float> totals(26*ne,0.0F);
                for(std::size_t section=0;section<26;++section)
                    for(std::size_t node=0;node<ne;++node)
                        for(std::size_t target=0;target<13;++target)
                            totals[section*ne+node]+=bank.rates[((primary_elastic_projectile*26+section)*13+target)*ne+node];
                all_elastic.primary_totals = upload_el("primary_totals", totals);
            }
            all_elastic.totals_projectile=primary_elastic_projectile;
          }
        }
    }
    const bool minibeam_copper_transport = !BroadBeam && config.enable_minibeam;
    BeamlineEmView beamline_em{};
    int beamline_primary=-1;
    std::shared_ptr<ResidentPhysicsTables> beamline_em_resident;
    if (minibeam_copper_transport) {
        const auto& p=inputs.get<BeamlineEmPackage>(input_cache_key(config.minibeam_em_package_file),
            [&]{return BeamlineEmPackage::load(config.minibeam_em_package_file);});
        const int source=p.view().projectile(config.primary_atomic_number,config.primary_mass_number);
        beamline_primary=source;
        if(source<0)throw std::runtime_error("Full beamline EM package lacks source ZA");
        config.require_primary_reference_mass(p.species[source].mass_MeV,"Full beamline EM package");
        for(const auto& ion:copper_fragment_species_host)
            if(p.view().projectile(ion.z,ion.a)<0)
                throw std::runtime_error("Full beamline EM lacks a native Cu fragment");
        if(retain_physics_device)beamline_em_resident=resident_tables(context->impl_->resident_beamline_em,
            input_cache_key(config.minibeam_em_package_file),"beamline-em");
        const std::vector<DeviceReal> beamline_ranges(p.ranges.begin(), p.ranges.end());
        beamline_em = {
            upload_table(beamline_em_resident, "materials", p.materials),
            upload_table(beamline_em_resident, "species", p.species),
            upload_table(beamline_em_resident, "records", p.records),
            upload_table(beamline_em_resident, "nodes", p.nodes),
            upload_table(beamline_em_resident, "ranges", beamline_ranges),
            unsigned(p.species.size())};
        std::cout<<"[beamline-em] unrestricted electronic mean/range/dispersion; species="<<p.species.size()<<'\n';
    }
    float* minibeam_copper_xs_energies_device = nullptr;
    float* minibeam_copper_xs_values_device = nullptr;
    std::uint32_t minibeam_copper_xs_count = 0;
    float minibeam_copper_primary_min_energy_u = 0.0F;
    CopperElasticRecord* minibeam_copper_elastic_device = nullptr;
    CopperElasticRecord* copper_fragment_elastic_device = nullptr;
    std::uint32_t* copper_fragment_elastic_offsets = nullptr;
    std::uint32_t minibeam_copper_elastic_count = 0;
    std::uint32_t* minibeam_copper_elastic_brackets_device = nullptr;
    std::uint32_t minibeam_copper_elastic_bracket_bins = 0;
    float minibeam_copper_elastic_bracket_first_energy = 0.0F;
    float minibeam_copper_elastic_bracket_inverse_width = 0.0F;
    float* minibeam_copper_ion_xs_device = nullptr;
    std::uint8_t* minibeam_copper_ion_xs_present_device = nullptr;
    float* minibeam_copper_ion_min_energy_device = nullptr;
    std::uint32_t minibeam_copper_ion_xs_grid_size = 0;
    float minibeam_copper_ion_xs_minimum_energy = 0.0F;
    float minibeam_copper_ion_xs_inverse_step = 0.0F;
    Cinel03EnergyNode* minibeam_copper_nodes_device = nullptr;
    std::uint32_t* minibeam_copper_offsets_device = nullptr;
    std::uint32_t* minibeam_copper_indices_device = nullptr;
    Cinel03DeviceInteraction* minibeam_copper_interactions_device = nullptr;
    Cinel03DeviceProduct* minibeam_copper_products_device = nullptr;
    std::uint32_t minibeam_copper_node_count = 0;
    std::uint32_t minibeam_copper_event_count = 0;
    std::uint32_t minibeam_copper_product_count = 0;
    // Host-side float-pair uploader shared by the Copper tables and the
    // mode-independent water-Urban loss-range table below.
    std::shared_ptr<ResidentPhysicsTables> minibeam_copper_resident;
    if (minibeam_copper_transport) {
        const std::string cu_key =
            input_cache_key(config.minibeam_copper_cross_section_file) + "|" +
            input_cache_key(config.minibeam_copper_elastic_file) + "|" +
            (config.minibeam_copper_ion_cross_section_file.empty() ? std::string("noionxs")
                : input_cache_key(config.minibeam_copper_ion_cross_section_file)) + "|" +
            input_cache_key(config.minibeam_copper_inclxx_file);
        if (retain_physics_device)
            minibeam_copper_resident = resident_tables(context->impl_->resident_minibeam_copper, cu_key, "minibeam-copper");
        const auto upload_cu = [&]<class T>(const char* name, const std::vector<T>& v) -> T* {
            return upload_table(minibeam_copper_resident, name, v);
        };
        const auto& copper_xs = inputs.get<CrossSectionTable>(input_cache_key(config.minibeam_copper_cross_section_file),
            [&] { return CrossSectionTable::from_csv(config.minibeam_copper_cross_section_file); });
        const auto cu_el_key = input_cache_key(config.minibeam_copper_elastic_file);
        const auto& elastic = inputs.get<std::vector<CopperElasticRecord>>(cu_el_key,
            [&] { return copper_elastic_prefetch().take(cu_el_key, [&] { return load_copper_elastic_events(config.minibeam_copper_elastic_file); }); });
        if(config.minibeam_copper_fragment_native_transport && config.minibeam_copper_enable_elastic) {
            const auto cu_frag_el_key = input_cache_key(config.minibeam_copper_fragment_elastic_file);
            const auto& bank=inputs.get<CopperFragmentElasticBank>(cu_frag_el_key, [&] {
                auto raw = copper_fragment_elastic_prefetch().take(cu_frag_el_key, [&] {
                    return load_copper_fragment_elastic_raw(config.minibeam_copper_fragment_elastic_file);
                });
                return assemble_copper_fragment_elastic(raw, copper_fragment_species_host);
            });
            copper_fragment_elastic_device = upload_table(copper_ion_resident, "elastic_records", bank.records);
            copper_fragment_elastic_offsets = upload_table(copper_ion_resident, "elastic_offsets", bank.offsets);
        }
        std::vector<float> copper_ion_xs;
        std::vector<std::uint8_t> copper_ion_xs_present;
        if (!config.minibeam_copper_ion_cross_section_file.empty()) {
            const auto& ion_xs = inputs.get<IonCrossSectionTables>(input_cache_key(config.minibeam_copper_ion_cross_section_file),
            [&] { return IonCrossSectionTables::from_csv(config.minibeam_copper_ion_cross_section_file); });
            copper_ion_xs = ion_xs.values();
            copper_ion_xs_present = ion_xs.species_present();
            minibeam_copper_ion_xs_grid_size =
                static_cast<std::uint32_t>(ion_xs.energy_grid_size());
            minibeam_copper_ion_xs_minimum_energy = ion_xs.minimum_energy_MeVu();
            minibeam_copper_ion_xs_inverse_step = 1.0F / ion_xs.energy_step_MeVu();
        }
        const auto& cascade_tables_ptr = inputs.get<std::shared_ptr<Cinel03DeviceTables>>(
            input_cache_key(config.minibeam_copper_inclxx_file),
            [&] { return take_cinel03(config.minibeam_copper_inclxx_file).tables; });
        const auto& tables = *cascade_tables_ptr;
        {
            float primary_channel_min = std::numeric_limits<float>::infinity();
            for (const auto& node : tables.energy_nodes)
                if (node.projectile_z == config.primary_atomic_number &&
                    node.projectile_a == config.primary_mass_number && node.target_element_z == 29)
                    primary_channel_min = std::min(primary_channel_min, node.collision_energy_MeV_per_u);
            if (std::isfinite(primary_channel_min))
                minibeam_copper_primary_min_energy_u = primary_channel_min;
        }
        if (config.minibeam_copper_enable_nuclear_attenuation) {
            // A rate table alone is insufficient: every source energy needs
            // a conditional final state. Never absorb an out-of-bank primary
            // as a beamline energy sink and silently lose its charged products.
            float channel_max = -1.0F;
            for (const auto& node : tables.energy_nodes)
                if (node.projectile_z == config.primary_atomic_number &&
                    node.projectile_a == config.primary_mass_number && node.target_element_z == 29)
                    channel_max = std::max(channel_max, node.collision_energy_MeV_per_u);
            double source_max = config.initial_energy_MeVu;
            if (!config.primary_spot_batch.empty()) {
                source_max = 0.0;
                for (const auto& spot : config.primary_spot_batch)
                    source_max = std::max(source_max, double(spot.initial_energy_MeV()) /
                                                    config.primary_mass_number);
            }
            // Stored collision endpoints can sit a few FP32 ulps below
            // their nominal source energy. Actual queries remain strict
            // and any out-of-domain collision still rejects the dose.
            const double endpoint_roundoff = 8.0 * std::numeric_limits<float>::epsilon() *
                                             std::max(1.0, double(channel_max));
            if (source_max > double(channel_max) + endpoint_roundoff)
                throw std::runtime_error("Cu primary final-state package does not cover source energy: requested " +
                    std::to_string(source_max) + " MeV/u, channel maximum " + std::to_string(channel_max) +
                    " MeV/u; extend the native final-state data before transport");
        }
        {
            if (minibeam_copper_resident && minibeam_copper_resident->contains("xs_energies") && minibeam_copper_resident->contains("xs_values")) {
                minibeam_copper_xs_energies_device = minibeam_copper_resident->get<float>("xs_energies");
                minibeam_copper_xs_values_device = minibeam_copper_resident->get<float>("xs_values");
            } else {
                std::vector<float> e(copper_xs.energies().begin(), copper_xs.energies().end());
                std::vector<float> v(copper_xs.values().begin(), copper_xs.values().end());
                minibeam_copper_xs_energies_device = upload_cu("xs_energies", e);
                minibeam_copper_xs_values_device = upload_cu("xs_values", v);
            }
        }
        minibeam_copper_xs_count = static_cast<std::uint32_t>(copper_xs.energies().size());
        minibeam_copper_elastic_device = upload_cu("elastic", elastic);
        if (!copper_ion_xs.empty()) {
            minibeam_copper_ion_xs_device = upload_cu("ion_xs", copper_ion_xs);
            minibeam_copper_ion_xs_present_device = upload_cu("ion_xs_present", copper_ion_xs_present);
            std::vector<float> copper_ion_min_energy(copper_ion_xs_present.size(), 0.0F);
            for (const auto& node : tables.energy_nodes) {
                if (node.target_element_z != 29 || node.projectile_z <= 0 || node.projectile_a <= 0 ||
                    node.projectile_z >= static_cast<int>(IonCrossSectionTables::atomic_number_slots) ||
                    node.projectile_a >= static_cast<int>(IonCrossSectionTables::mass_stride)) {
                    continue;
                }
                const auto slot = static_cast<std::size_t>(node.projectile_z) *
                                      IonCrossSectionTables::mass_stride +
                                  static_cast<std::size_t>(node.projectile_a);
                if (copper_ion_min_energy[slot] == 0.0F ||
                    node.collision_energy_MeV_per_u < copper_ion_min_energy[slot]) {
                    copper_ion_min_energy[slot] = node.collision_energy_MeV_per_u;
                }
            }
            minibeam_copper_ion_min_energy_device = upload_cu("ion_min_energy", copper_ion_min_energy);
        }
        minibeam_copper_nodes_device = upload_cu("nodes", tables.energy_nodes);
        minibeam_copper_offsets_device = upload_cu("offsets", tables.event_offsets);
        minibeam_copper_indices_device = upload_cu("indices", tables.event_indices);
        minibeam_copper_interactions_device = upload_cu("interactions", tables.interactions);
        minibeam_copper_products_device = upload_cu("products", tables.products);
        minibeam_copper_elastic_count = static_cast<std::uint32_t>(elastic.size());
        {
            // Search brackets for the per-step nearest-record rate lookup;
            // each is widened by one record and verified again on device.
            constexpr std::uint32_t bins = 8192;
            const double first = elastic.front().energy_MeV_per_u;
            const double width = (static_cast<double>(elastic.back().energy_MeV_per_u) - first) / bins;
            if (elastic.size() > 2 && width > 0.0) {
                if (minibeam_copper_resident && minibeam_copper_resident->contains("elastic_brackets")) {
                    minibeam_copper_elastic_brackets_device = minibeam_copper_resident->get<std::uint32_t>("elastic_brackets");
                } else {
                    std::vector<float> energies(elastic.size());
                    for (std::size_t i = 0; i < elastic.size(); ++i) energies[i] = elastic[i].energy_MeV_per_u;
                    std::vector<std::uint32_t> brackets(2 * bins);
                    for (std::uint32_t bin = 0; bin < bins; ++bin) {
                        const auto low_energy = static_cast<float>(first + width * bin);
                        const auto high_energy = static_cast<float>(first + width * (bin + 1));
                        auto lower = static_cast<std::size_t>(
                            std::upper_bound(energies.begin(), energies.end(), low_energy) - energies.begin());
                        lower = lower >= 2 ? lower - 2 : 0;
                        auto upper = static_cast<std::size_t>(
                            std::upper_bound(energies.begin(), energies.end(), high_energy) - energies.begin());
                        upper = std::min(upper + 1, energies.size() - 1);
                        brackets[2 * bin] = static_cast<std::uint32_t>(lower);
                        brackets[2 * bin + 1] = static_cast<std::uint32_t>(upper);
                    }
                    minibeam_copper_elastic_brackets_device = upload_cu("elastic_brackets", brackets);
                }
                minibeam_copper_elastic_bracket_bins = bins;
                minibeam_copper_elastic_bracket_first_energy = static_cast<float>(first);
                minibeam_copper_elastic_bracket_inverse_width = static_cast<float>(1.0 / width);
            }
        }
        minibeam_copper_node_count = static_cast<std::uint32_t>(tables.energy_nodes.size());
        minibeam_copper_event_count = static_cast<std::uint32_t>(tables.interactions.size());
        minibeam_copper_product_count = static_cast<std::uint32_t>(tables.products.size());
        std::cout << "[minibeam-copper] unrestricted_species=" << beamline_em.species_count
                  << " inelastic-rate=" << minibeam_copper_xs_count
                  << " elastic-events=" << minibeam_copper_elastic_count
                  << " INCLXX-events/products=" << minibeam_copper_event_count
                  << '/' << minibeam_copper_product_count << '\n';
    }
    // Water-Urban loss-range table: independent of the Copper transport mode.
    RuntimeScope t_sch_ctx("setup_schneider_ctx_host_and_device");
    const SchneiderCtDeviceContext schneider_ct_device_ctx = [&] {
        if (context && retain_physics_device) {
            auto& cached=context->impl_->schneider_device;
            const bool hit=cached.valid && cached.signature==schneider_signature;
            auto tables=resident_tables(cached.tables,schneider_signature,"schneider");
            if (!hit) {
                cached.valid=false;
                cached.view=upload_schneider_ct_device_context(
                    queue,mem_tracker,config,schneider_host_cache,tables.get());
                cached.signature=schneider_signature;
                cached.valid=true;
            }
            return cached.view;
        }
        return upload_schneider_ct_device_context(queue,mem_tracker,config,schneider_host_cache);
    }();
    t_sch_ctx.finish();
    if (context != nullptr && schneider_host_cache != nullptr) {
        std::cout << "[physics-cache] schneider hits=" << schneider_host_cache->hits
                  << " misses=" << schneider_host_cache->misses << "\n";
    }
    if (schneider_ct_device_ctx.uses_cinel03()) {
        schneider_diag_device = alloc_scratch_zeroed.template operator()<DeviceCounterT>("sch_diag", kSchneiderDiagSlots);
        schneider_float_device = alloc_scratch_zeroed.template operator()<float>("sch_float", kSchneiderFloatSlots);
#if defined(MYGO_ADAPTIVECPP_METAL)
        schneider_sub_energy_device = alloc_scratch_zeroed.template operator()<float>("sch_sub_en", 3);
#endif
        schneider_miss_device = alloc_scratch.template operator()<SchneiderMissRecord>("schneider_miss", kSchneiderMissLogCap);
        schneider_track_log_device = alloc_scratch.template operator()<SchneiderUnsupportedTrack>("schneider_track", kSchneiderTrackLogCap);
        // [0] = written count, [1] = dropped (over-capacity) count.
        schneider_miss_count_device = alloc_scratch_zeroed.template operator()<std::uint32_t>("sch_miss_cnt", 2);
        schneider_track_count_device = alloc_scratch_zeroed.template operator()<std::uint32_t>("sch_trk_cnt", 2);
    }

    // Scorers & Result buffers
    const auto max_secondary_inelastic_generations =
        config.max_secondary_inelastic_generations;
    const auto enable_voxel_scoring = config.enable_voxel_scoring;
    const auto voxel_bins_x = config.voxel_bins_x;
    const auto voxel_bins_y = config.voxel_bins_y;
    // Resolve the uniform-water grid exactly as its allocation/header do.
    // Water Z geometry is explicit; CT dimensions come from the CCTG header.
    const auto voxel_size_x_mm = static_cast<float>(config.voxel_size_x_mm);
    const auto voxel_size_y_mm = static_cast<float>(config.voxel_size_y_mm);
    const auto voxel_plane_size = voxel_bins_x * voxel_bins_y;
    float voxel_min_x_mm =
        -0.5F * static_cast<float>(voxel_bins_x) * voxel_size_x_mm;
    float voxel_max_x_mm =
        voxel_min_x_mm + static_cast<float>(voxel_bins_x) * voxel_size_x_mm;
    float voxel_min_y_mm =
        -0.5F * static_cast<float>(voxel_bins_y) * voxel_size_y_mm;
    float voxel_max_y_mm =
        voxel_min_y_mm + static_cast<float>(voxel_bins_y) * voxel_size_y_mm;
    if (enable_ct_grid &&
        std::abs(ct_spacing_x - voxel_size_x_mm) < 1.0e-5F &&
        std::abs(ct_spacing_y - voxel_size_y_mm) < 1.0e-5F) {
        voxel_min_x_mm = ct_origin_x;
        voxel_min_y_mm = ct_origin_y;
        voxel_max_x_mm =
            ct_origin_x + static_cast<float>(voxel_bins_x) * voxel_size_x_mm;
        voxel_max_y_mm =
            ct_origin_y + static_cast<float>(voxel_bins_y) * voxel_size_y_mm;
    }

    auto* dose_device = alloc_scratch_zeroed.template operator()<DepthAtomicT>("depth_dose", number_of_bins);
    auto* voxel_dose_device = enable_voxel_scoring
        ? alloc_scratch_zeroed.template operator()<DoseAtomicT>("voxel_dose", number_of_voxels) : nullptr;
    auto* in_fov_dose_device = enable_voxel_scoring
        ? alloc_scratch_zeroed.template operator()<DepthAtomicT>("infov_dose", number_of_bins) : nullptr;
    const auto letd_estimator = config.letd_estimator;
    const bool let_protons_only = config.primary_atomic_number == 1 &&
                                  config.primary_mass_number == 1;
    float* let_numerator_device = nullptr;
    float* let_denominator_device = nullptr;
    if (!config.letd_output_prefix.empty()) {
        if (!enable_voxel_scoring)
            throw std::runtime_error("Cannot allocate voxel LET moments");
        let_numerator_device = alloc_scratch_zeroed.template operator()<float>("let_num", number_of_voxels);
        let_denominator_device = alloc_scratch_zeroed.template operator()<float>("let_den", number_of_voxels);
    }

    const auto enable_inelastic = config.enable_inelastic;
    if (enable_inelastic && !use_schneider_primary_xs) {
        throw std::runtime_error("Nuclear transport requires the validated Schneider/unified-water CINEL03 path");
    }
    const auto enable_secondary_transport = config.enable_secondary_transport;
    auto* hist_energy_ledger_device =
        alloc_scratch_zeroed.template operator()<DeviceReal>("hist_en_ledger", kHistEnergySlotCount * kHistoryEnergyShards);
    auto* hist_count_ledger_device =
        alloc_scratch_zeroed.template operator()<DeviceCounterT>("hist_cnt_ledger", kHistCountSlotCount * kHistoryLedgerShards);
    auto* minibeam_event_counts_device = (!BroadBeam && config.enable_minibeam)
        ? alloc_scratch_zeroed.template operator()<std::uint64_t>("mb_event_cnt", minibeam_event_counter_count) : nullptr;
    const bool enable_minibeam_fragment_miss_joint =
        (!BroadBeam && config.enable_minibeam) &&
        config.minibeam_copper_fragment_cascade_generations > 0;
    constexpr auto minibeam_fragment_miss_joint_cell_count =
        MinibeamDiagnostics::fragment_miss_joint_cell_count;
    const auto alloc_miss_joint = [&](const char* name) -> std::uint64_t* {
        return enable_minibeam_fragment_miss_joint
            ? alloc_scratch_zeroed.template operator()<std::uint64_t>(name, minibeam_fragment_miss_joint_cell_count)
            : nullptr;
    };
    auto* minibeam_fragment_miss_joint_counts_device = alloc_miss_joint("cu_miss_cnt");
    auto* minibeam_fragment_miss_joint_energy_device = alloc_miss_joint("cu_miss_en");
    auto* minibeam_fragment_miss_joint_depth_device = alloc_miss_joint("cu_miss_dep");
    auto* minibeam_fragment_miss_joint_remaining_device = alloc_miss_joint("cu_miss_rem");
    auto* schneider_inelastic_device =
        use_schneider_primary_xs ? alloc_scratch_zeroed.template operator()<DeviceCounterT>("sch_inel", 1) : nullptr;
    auto* primary_terminal_counts_device =
        alloc_scratch_zeroed.template operator()<DeviceCounterT>("prim_term_cnt", primary_terminal::count);

    const std::size_t max_secondaries = config.secondary_queue_capacity;
    const bool need_secondary_buffers = enable_inelastic;
    auto* secondary_queue_device = need_secondary_buffers
        ? alloc_scratch.template operator()<SecondaryParticle>("secondary_queue", max_secondaries) : nullptr;
    auto* secondary_count_device = need_secondary_buffers
        ? alloc_scratch_zeroed.template operator()<uint32_t>("sec_cnt", 1) : nullptr;
    auto* secondary_overflow_count_device = need_secondary_buffers
        ? alloc_scratch_zeroed.template operator()<uint32_t>("sec_ovf_cnt", 1) : nullptr;
    auto* secondary_overflow_energy_device = need_secondary_buffers
        ? alloc_scratch_zeroed.template operator()<float>("sec_ovf_en", 1) : nullptr;
    // CT uses the identical upstream Cu/air transport and entry record, but
    // must retain the generic material-aware downstream kernel. Never apply
    // the uniform-water substitutions to patient transport.
    const bool ct_minibeam_split = !BroadBeam && config.enable_minibeam &&
        config.enable_ct_grid;
    // The shared beamline and generic material-aware stage 4 retain the
    // projectile ZA and total kinetic energy in their runtime state. Source
    // compatibility is checked against the packages, not a species whitelist.
    const bool supported_beamline_coordinates = !config.enable_ct_grid ||
        !config.uses_fixed_patient_coordinates() ||
        config.minibeam_frame.enabled;
    if (ct_minibeam_split && (config.run_mode != RunMode::research ||
        !supported_beamline_coordinates ||
        config.multiple_scattering_model != "urban_v2" ||
        !config.enable_secondary_transport))
        throw std::invalid_argument("CT split minibeam requires research Urban copper transport; TPS requires a patient beamline frame");
    // CT Cu/air charged children are queued after the
    // compact beamline launch instead of inline in the primary kernel.
    const bool is_c12_primary =
        config.primary_atomic_number == 6 && config.primary_mass_number == 12;
    const bool queue_copper_primary_children = !BroadBeam && config.run_mode == RunMode::research &&
        config.enable_minibeam && (!config.enable_ct_grid || ct_minibeam_split) &&
        supported_beamline_coordinates &&
        ((config.primary_atomic_number == 1 && config.primary_mass_number == 1) ||
         is_c12_primary || ct_minibeam_split) &&
        config.multiple_scattering_model == "urban_v2" &&
        config.enable_secondary_transport &&
        (config.minibeam_primary_specialization || ct_minibeam_split || is_c12_primary);
    // Carbon nuclear events can create more charged children than proton events.
    // Retain the configured secondary cap and reject any overflow without truncation.
    const auto copper_primary_child_capacity = std::min<std::size_t>(max_secondaries,
        std::max<std::size_t>(4096,
            (config.primary_atomic_number == 1 && config.primary_mass_number == 1 ? 2 : 16) * number_of_histories));
    auto* copper_primary_child_tasks = queue_copper_primary_children
        ? alloc_scratch.template operator()<CopperPrimaryChildTask>("cu_child_tasks", copper_primary_child_capacity) : nullptr;
    auto* copper_primary_child_counts = queue_copper_primary_children
        ? alloc_scratch_zeroed.template operator()<std::uint32_t>("cu_child_cnt", 3) : nullptr;
    auto* minibeam_copper_cascade_queue_device =
        (need_secondary_buffers && enable_minibeam_fragment_miss_joint)
            ? alloc_scratch.template operator()<SecondaryParticle>("cu_cascade_queue", max_secondaries) : nullptr;
    auto* minibeam_copper_cascade_count_device = minibeam_copper_cascade_queue_device
        ? alloc_scratch_zeroed.template operator()<std::uint32_t>("cu_casc_cnt", 1) : nullptr;
    queue.wait_and_throw();

    std::size_t local_size = Pipeline::primary_workgroup(config.enable_ct_grid);
    std::size_t history_chunk = config.history_chunk_size;
    if (history_chunk == 0) {
        // Preserve the CUDA launch sizes used by the eight presets.
        // Explicit history_chunk_size remains authoritative.
        history_chunk = Pipeline::history_chunk(number_of_histories);
        std::cout << "[history-chunk-size] backend default=" << history_chunk
                  << "\n";
    }
    history_chunk = std::max<std::size_t>(1, history_chunk);

    const auto initial_energy_MeV = static_cast<float>(config.initial_total_energy_MeV());
    const auto beam_energy_spread = static_cast<float>(config.beam_energy_spread);
    const auto phantom_length_mm = static_cast<float>(config.phantom_length_mm);
    const auto depth_bin_width_mm = static_cast<float>(config.depth_bin_width_mm);
    const auto inverse_depth_bin_width_mm = 1.0F / depth_bin_width_mm;
    const auto inverse_voxel_size_x_mm = 1.0F / voxel_size_x_mm;
    const auto inverse_voxel_size_y_mm = 1.0F / voxel_size_y_mm;
    const auto maximum_step_mm = static_cast<float>(config.maximum_step_mm);
    const auto maximum_primary_steps = config.maximum_primary_steps;
    const auto energy_cutoff_MeV = static_cast<float>(config.energy_cutoff_MeV);

    if (device_name == "cuda" && !(!BroadBeam && config.enable_minibeam) &&
        (!context || !context->impl_->cuda_clock_warmed)) {
        cuda_clock_warmup(queue, mem_tracker);
        if (context) context->impl_->cuda_clock_warmed = true;
    }

    const auto enable_energy_straggling = config.enable_energy_straggling;
    const auto enable_secondary_energy_straggling = config.enable_secondary_energy_straggling;

    const auto water_density_g_per_cm3 = static_cast<float>(config.water_density_g_per_cm3);
    const DeviceReal active_water_radiation_length = use_unified_water
        ? schneider_ct_device_ctx.water_radiation_length_g_cm2 : water_radiation_length_g_per_cm2;
    const auto enable_multiple_scattering = BroadBeam || config.enable_multiple_scattering;
    const auto enable_ct_material_mcs = config.enable_ct_material_mcs;
    // Primary MCS selection. Dedicated CT minibeam medium secondaries
    // select shared FE independently in the secondary phase.
    const bool primary_fermi_eyges =
        BroadBeam || config.multiple_scattering_model == "fermi_eyges";

    const auto c12_fermi_eyges_max_segment_mm =
        static_cast<float>(config.fermi_eyges_max_segment_mm);
    if (primary_fermi_eyges) {
        std::cout << "[ion-mcs] model=fermi_eyges sampling=gaussian_core_poisson_tails"
                  << " species=all_charged parameters=species_water max_segment_mm="
                  << c12_fermi_eyges_max_segment_mm << '\n';
    }
    const auto enable_tps_source = config.uses_fixed_patient_coordinates();
    const auto random_seed = config.random_seed;
    const auto enable_flat_source = config.enable_flat_source;
    const auto flat_source_half_width_x_mm =
        static_cast<float>(config.flat_source_half_width_x_mm);
    const auto flat_source_half_width_y_mm =
        static_cast<float>(config.flat_source_half_width_y_mm);
    const auto enable_emittance_source = config.enable_emittance_source;
    const auto emittance_sigma_x_mm = static_cast<float>(config.emittance_sigma_x_mm);
    const auto emittance_sigma_y_mm = static_cast<float>(config.emittance_sigma_y_mm);
    const auto emittance_sigma_x_prime = static_cast<float>(config.emittance_sigma_x_prime);
    const auto emittance_sigma_y_prime = static_cast<float>(config.emittance_sigma_y_prime);
    const auto source_origin_x_mm = static_cast<float>(config.source_origin_x_mm);
    const auto source_origin_y_mm = static_cast<float>(config.source_origin_y_mm);
    const auto source_origin_z_mm = static_cast<float>(config.source_origin_z_mm);
    const auto beam_ux_x = static_cast<float>(config.beam_ux_x);
    const auto beam_ux_y = static_cast<float>(config.beam_ux_y);
    const auto beam_ux_z = static_cast<float>(config.beam_ux_z);
    const auto beam_uy_x = static_cast<float>(config.beam_uy_x);
    const auto beam_uy_y = static_cast<float>(config.beam_uy_y);
    const auto beam_uy_z = static_cast<float>(config.beam_uy_z);
    const auto beam_uz_x = static_cast<float>(config.beam_uz_x);
    const auto beam_uz_y = static_cast<float>(config.beam_uz_y);
    const auto beam_uz_z = static_cast<float>(config.beam_uz_z);
    const auto enable_minibeam = (!BroadBeam && config.enable_minibeam);
    auto beamline_frame = config.minibeam_frame;
    if(beamline_frame.enabled)
        beamline_frame.origin[2] -= CtGrid::load(config.ct_grid_file)->origin_z_mm;
    const auto minibeam_angle_rad = static_cast<float>(
        config.minibeam_collimator_angle_deg * 0.01745329251994329577);
    const auto minibeam_cos = std::cos(minibeam_angle_rad);
    const auto minibeam_sin = std::sin(minibeam_angle_rad);
    // Patient-frame phase shifts translate the complete body and its slits.
    if(beamline_frame.enabled)
        for(int k=0;k<3;++k)
            beamline_frame.origin[k] += static_cast<float>(config.minibeam_slit_offset_mm)*
                (minibeam_cos*beamline_frame.axis[0][k]+minibeam_sin*beamline_frame.axis[1][k]);
    const MinibeamBodyCrossSection minibeam_body{
        static_cast<float>(config.minibeam_radius_mm),
        0.5F*static_cast<float>(config.minibeam_collimator_side_mm),
        config.minibeam_collimator_shape=="square"};
    if(enable_minibeam)
        std::cout << "[minibeam-geometry] shape=" << config.minibeam_collimator_shape
                  << " side_mm=" << config.minibeam_collimator_side_mm
                  << " radius_mm=" << config.minibeam_radius_mm << "\n";
    const auto minibeam_block_thickness =
        static_cast<float>(config.minibeam_collimator_thickness_mm);
    const auto minibeam_slit_length =
        static_cast<float>(config.minibeam_slit_length_mm);
    const auto minibeam_slit_thickness =
        static_cast<float>(config.minibeam_slit_thickness_mm);
    const auto minibeam_slit_width = static_cast<float>(config.minibeam_slit_width_mm);
    const auto minibeam_slit_pitch = static_cast<float>(config.minibeam_slit_pitch_mm);
    const auto minibeam_slit_offset = beamline_frame.enabled ? 0.F : static_cast<float>(config.minibeam_slit_offset_mm);
    const auto minibeam_slit_count = config.minibeam_slit_count;
    const auto minibeam_block_center_z = beamline_frame.enabled ? beamline_frame.centre_z : -static_cast<float>(
        config.minibeam_water_entrance_world_y_mm +
        config.minibeam_collimator_center_to_isocenter_mm);
    const auto minibeam_copper_max_step =
        static_cast<float>(config.minibeam_copper_max_step_mm);
    const auto minibeam_copper_exact_material_boundaries =
        config.minibeam_copper_exact_material_boundaries;
    const auto minibeam_copper_density =
        static_cast<float>(config.minibeam_copper_density_g_per_cm3);
    const auto minibeam_copper_radiation_length =
        static_cast<float>(config.minibeam_copper_radiation_length_g_per_cm2);
    const auto minibeam_copper_mcs_scale =
        static_cast<float>(config.minibeam_copper_mcs_scale);
    const auto minibeam_copper_fragment_mcs_scale =
        static_cast<float>(config.minibeam_copper_fragment_mcs_scale);
    const auto minibeam_copper_fragment_cascade_generations =
        config.minibeam_copper_fragment_cascade_generations;
    const auto minibeam_copper_enable_mcs = config.minibeam_copper_enable_mcs;
    const bool copper_native_fragment_transport =
        config.minibeam_copper_fragment_native_transport;
    const auto minibeam_copper_enable_energy_straggling =
        config.minibeam_copper_enable_energy_straggling;
    const auto minibeam_copper_fragment_enable_energy_straggling =
        config.minibeam_copper_fragment_enable_energy_straggling;
    const auto minibeam_copper_enable_elastic =
        config.minibeam_copper_enable_elastic;
    const auto minibeam_copper_enable_inelastic =
        config.minibeam_copper_enable_nuclear_attenuation;
    const auto emittance_correlation_x = static_cast<float>(config.emittance_correlation_x);

    const auto emittance_correlation_y = static_cast<float>(config.emittance_correlation_y);
    const auto inverse_mass_number = 1.0f / static_cast<float>(config.primary_mass_number);
    const auto primary_mass_number = config.primary_mass_number;
    const auto primary_atomic_number = config.primary_atomic_number;
    const auto primary_rest_mass_MeV =
        static_cast<float>(config.primary_ion().rest_mass_MeV);
    // FE is calibrated per nucleon; copper uses the same FP32 A*amu product
    // as the production beamline model. Package mass checks use nuclear mass.
    const float primary_fe_mass_per_u = config.primary_atomic_number == 1 && primary_mass_number == 1
        ? static_cast<float>(config.primary_ion().rest_mass_MeV)
        : config.primary_atomic_number == 6 && primary_mass_number == 12
            ? static_cast<float>(ion_nucleon_rest_mass_MeV)
            : static_cast<float>(config.primary_ion().rest_mass_MeV / primary_mass_number);
    const float primary_copper_scattering_mass_MeV = primary_mass_number * primary_fe_mass_per_u;

    std::cout << "[input-cache] hits=" << inputs.hits-input_hits_before
              << " misses=" << inputs.misses-input_misses_before << "\n";
    runtime_setup.finish();
    // Fold eligible CT and water configurations into dedicated ion kernels.
    // Other configurations keep generic stage 6/7.
    bool broadbeam_ct_primary_specialize=false,broadbeam_ct_secondary_specialize=false;
    bool broadbeam_water_primary_specialize=false,broadbeam_water_secondary_specialize=false;
    // Prove the fixed CT or water proton configuration before specializing.
    if constexpr (std::is_same_v<Pipeline, pipelines::ProtonBroadbeam>) {
        broadbeam_ct_primary_specialize = enable_ct_grid && !use_unified_water &&
            enable_voxel_scoring && enable_multiple_scattering && enable_inelastic &&
            use_schneider_primary_xs &&
            primary_atomic_number==1 && primary_mass_number==1 && inverse_mass_number==1.0F &&
            nonion_primary_package_safe;
        broadbeam_water_primary_specialize = !enable_ct_grid && use_unified_water &&
            enable_voxel_scoring && enable_multiple_scattering && enable_inelastic &&
            use_schneider_primary_xs && primary_fermi_eyges && !let_numerator_device &&
            primary_spot_count==0 && !enable_tps_source && !enable_emittance_source &&
            primary_atomic_number==1 && primary_mass_number==1 && inverse_mass_number==1.0F &&
            nonion_primary_package_safe;
        broadbeam_water_secondary_specialize = !enable_ct_grid && use_unified_water &&
            enable_voxel_scoring && enable_inelastic && !let_numerator_device;
        std::cout << "[proton-ct-local-electron-specialize] enabled="
                  << broadbeam_ct_primary_specialize << "\n";
        std::cout << "[proton-water-specialize] primary="
                  << broadbeam_water_primary_specialize << " secondary="
                  << broadbeam_water_secondary_specialize << "\n";
    }

    if constexpr (std::is_same_v<Pipeline, pipelines::CarbonBroadbeam>) {
        broadbeam_ct_primary_specialize = enable_ct_grid && !use_unified_water &&
            enable_voxel_scoring && enable_multiple_scattering && enable_inelastic &&
            use_schneider_primary_xs &&
            primary_atomic_number==6 && primary_mass_number==12 && inverse_mass_number==1.0F/12.0F;
        broadbeam_ct_secondary_specialize = enable_ct_grid && enable_voxel_scoring &&
            ct_secondary_exact_faces && ct_skip_homogeneous_face_clamp && !use_unified_water;
        std::cout << "[carbon-ct-local-electron-specialize] primary="
                  << broadbeam_ct_primary_specialize << " secondary="
                  << broadbeam_ct_secondary_specialize << "\n";
    }

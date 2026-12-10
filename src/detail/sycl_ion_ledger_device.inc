
inline void ion_counter_increment_device(
    DeviceCounterT* diagnostics, const std::uint32_t slot) noexcept {
    if (diagnostics == nullptr) return;
    sycl::atomic_ref<DeviceCounterT, sycl::memory_order::relaxed,
                     sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        counter(diagnostics[slot]);
    counter.fetch_add(1U);
}

constexpr std::size_t kHistoryLedgerShards = 64;
#if defined(MYGO_ADAPTIVECPP_METAL)
// Reduce the loss of small FP32 deposits as each accumulator grows.
constexpr std::size_t kHistoryEnergyShards = 1024;
#else
constexpr std::size_t kHistoryEnergyShards = kHistoryLedgerShards;
#endif

// Explicit in-grid/outside-grid deposited-energy split (global MeV sinks).
// Call at every site that credits deposited_device/history ledgers, with
// in_grid_flag mirroring that site's paired voxel-scorer guard exactly.
// Use the same sharding as the rest of the history energy ledger.
inline void grid_deposit_split_sharded_device(DeviceReal* hist_energy_ledger,
                                              const std::uint64_t shard_key,
                                              const bool in_grid_flag,
                                              const DeviceReal value_MeV) noexcept {
    if (hist_energy_ledger == nullptr || !sycl::isfinite(value_MeV) || value_MeV <= 0.0F) return;
    const std::uint32_t slot = in_grid_flag ? 12U : 13U;
    const std::size_t idx = static_cast<std::size_t>(slot) * kHistoryEnergyShards +
                            static_cast<std::size_t>(shard_key & (kHistoryEnergyShards - 1));
    sycl::atomic_ref<DeviceReal, sycl::memory_order::relaxed,
                     sycl::memory_scope::device,
                     sycl::access::address_space::global_space>(hist_energy_ledger[idx]).fetch_add(value_MeV);
}

inline void ion_energy_add_device(
    float* ledger, const std::uint32_t slot, const float value) noexcept {
    if (ledger == nullptr || !sycl::isfinite(value)) return;
    sycl::atomic_ref<float, sycl::memory_order::relaxed,
                     sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        counter(ledger[slot]);
    counter.fetch_add(value);
}

inline void ion_species_energy_add_device(
    float* ledger, const int species, const std::uint32_t metric,
    const float value) noexcept {
    constexpr auto species_count =
        static_cast<std::uint32_t>(IonSpeciesLedgerSchema::species_count);
    constexpr auto metric_count =
        static_cast<std::uint32_t>(IonSpeciesLedgerSchema::metric_count);
    if (ledger == nullptr || species < 0 || species >= static_cast<int>(species_count) ||
        metric >= metric_count || !sycl::isfinite(value) || value <= 0.0F) return;
    ion_energy_add_device(
        ledger, static_cast<std::uint32_t>(species) * metric_count + metric, value);
}

inline void ion_record_queued_secondary_birth_device(
    float* ledger, const int z, const int a, const float kinetic_energy_MeV) noexcept {
    ion_species_energy_add_device(
        ledger, carbon::get_charged_species_idx(z, a),
        static_cast<std::uint32_t>(IonSpeciesLedgerSchema::queued_birth_kinetic),
        kinetic_energy_MeV);
}

enum HistoryEnergySlot : std::uint32_t {
    kHistSampledIncident = 0,
    kHistDeposited = 1,
    kHistEscaped = 2,
    kHistUntrackedNuclear = 3,
    kHistOtherTerminal = 4,
    kHistCutoffStopped = 5,
    kHistBeamlineRemoved = 6,
    kHistBeamlineAirLoss = 7,
    kHistMinibeamEnergySum = 8,
    kHistMinibeamEnergySqSum = 9,
    kHistMinibeamDirectEnergy = 10,
    kHistMinibeamTouchedEnergy = 11,
    kHistGridDepositedIn = 12,
    kHistGridDepositedOut = 13,
    kHistEnergySlotCount = 14
};
enum HistoryCountSlot : std::uint32_t {
    kHistTotalSteps = 0,
    kHistMinibeamCopperTouched = 1,
    kHistMinibeamPrimarySurvivors = 2,
    kHistMinibeamDirectSurvivors = 3,
    kHistMinibeamTouchedHistBase = 4,
    kHistCountSlotCount = 4 + MinibeamDiagnostics::touched_energy_bin_count
};

inline void hist_energy_add_device(
    DeviceReal* ledger, const std::uint32_t slot, const std::uint64_t shard_key,
    const DeviceReal value) noexcept {
    if (ledger == nullptr || value == 0.0F || !sycl::isfinite(value)) return;
    const std::size_t idx = static_cast<std::size_t>(slot) * kHistoryEnergyShards +
                            static_cast<std::size_t>(shard_key & (kHistoryEnergyShards - 1));
    sycl::atomic_ref<DeviceReal, sycl::memory_order::relaxed,
                     sycl::memory_scope::device,
                     sycl::access::address_space::global_space>(ledger[idx]).fetch_add(value);
}

inline void hist_count_add_device(
    DeviceCounterT* ledger, const std::uint32_t slot, const std::uint64_t shard_key,
    const std::uint64_t value) noexcept {
    if (ledger == nullptr || value == 0U) return;
    const std::size_t idx = static_cast<std::size_t>(slot) * kHistoryLedgerShards +
                            static_cast<std::size_t>(shard_key & (kHistoryLedgerShards - 1));
    sycl::atomic_ref<DeviceCounterT, sycl::memory_order::relaxed,
                     sycl::memory_scope::device,
                     sycl::access::address_space::global_space>(ledger[idx])
        .fetch_add(static_cast<DeviceCounterT>(value));
}

inline void ion_species_terminal_increment_device(
    DeviceCounterT* counters, const int species, const std::uint32_t reason) noexcept {
    constexpr auto species_count =
        static_cast<std::uint32_t>(IonSpeciesLedgerSchema::species_count);
    constexpr auto reason_count =
        static_cast<std::uint32_t>(IonSpeciesLedgerSchema::terminal_reason_count);
    if (counters == nullptr || species < 0 || species >= static_cast<int>(species_count) ||
        reason >= reason_count) return;
    ion_counter_increment_device(
        counters, static_cast<std::uint32_t>(species) * reason_count + reason);
}

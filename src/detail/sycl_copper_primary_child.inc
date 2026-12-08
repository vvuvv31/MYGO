// Original primary-born Cu charged transport body; shared by inline and queued routes.
const auto local_direction =
    rotate_cinel03_event_azimuth(
        product.local_direction_x,
        product.local_direction_y,
        product.local_direction_z,
        event_cos, event_sin);
auto child_direction = rotate_local_direction(
    local_direction.x, local_direction.y,
    local_direction.z,
    Direction3F{direction_x, direction_y,
                direction_z});
auto child_energy = product.kinetic_energy_MeV;
auto child_x = position_x_mm;
auto child_y = position_y_mm;
auto child_z = position_z_mm;
std::uint32_t child_step = 0;
float child_copper_segment_path = 0.0F;
float child_nuclear_tau_remaining = 0.0F;
bool child_nuclear_tau_active = false;
UrbanV2TrackState child_urban_state{};
bool child_at_boundary = true;
const auto child_species_category =
    product.z == 6 ? 0U :
    product.z == 5 ? 1U :
    product.z == 4 ? 2U :
    product.z == 3 ? 3U :
    product.z == 2 ? 4U :
    (product.z == 1 && product.a == 1) ? 5U :
    (product.z == 1 && product.a == 2) ? 6U :
    (product.z == 1 && product.a == 3) ? 7U : 8U;
const auto child_rng_stream =
    rng::event_product_stream(
        rng::primary_descendant_stream(spot_seed, rng_history), beamline_step,
        rng::branch_role_beamline_charged,
        product_index);
if constexpr(kChildContinuation) {
    if(child_resuming) {
        const auto saved=*child_state;
        child_energy=saved.energy;child_x=saved.x;child_y=saved.y;child_z=saved.z;
        child_direction=saved.direction;child_step=saved.step;
        child_copper_segment_path=saved.copper_path;child_nuclear_tau_remaining=saved.nuclear_tau;
        child_nuclear_tau_active=saved.tau_active;child_urban_state=saved.urban_state;child_at_boundary=saved.at_boundary;
    }
}
const int child_beamline_ion = beamline_em.projectile(product.z, product.a);
const int child_urban_cu_mat = copper_native_fragment_transport ? copper_fragment_urban_device.material(-2, minibeam_copper_density) : -1;
const int child_urban_species = copper_native_fragment_transport ? copper_fragment_urban_device.projectile(product.z, product.a) : -1;
const auto child_segment_begin=child_step;
bool child_suspended=false;
while (child_energy > energy_cutoff_MeV &&
       child_direction.z > 1.0e-8F &&
       child_z < block_exit_z - 1.0e-6F &&
       child_step < 100000U) {
    if constexpr(kChildContinuation) {
        if(child_step-child_segment_begin>=child_segment_steps) {
            const auto eb=sycl::min(15U,static_cast<unsigned>(sycl::fmax(0.f,child_energy/static_cast<float>(product.a))/25.f));
            const auto cu=minibeam_point_in_copper(child_x,child_y,minibeam_cos,minibeam_sin,minibeam_body,
                minibeam_slit_count,minibeam_slit_width,minibeam_slit_pitch,.5F*minibeam_slit_length,minibeam_slit_offset);
            const unsigned bucket=(child_species_category*16+eb)*2+static_cast<unsigned>(cu);
            *child_state={child_energy,child_x,child_y,child_z,child_direction,child_step,child_copper_segment_path,
                child_nuclear_tau_remaining,child_urban_state,child_nuclear_tau_active,child_at_boundary,bucket};
            const auto output=atomic_add_relaxed<std::uint32_t>(*child_count, 1U);
            child_output[output]=slot;
            atomic_add_relaxed<std::uint32_t>(child_histogram[bucket], 1U);
            child_suspended=true;
            break;
        }
    }
    const auto nominal_child_path = sycl::fmin(
        minibeam_copper_max_step,
        (block_exit_z - child_z) /
            child_direction.z);
    const auto child_path =
        minibeam_copper_exact_material_boundaries
        ? minibeam_path_to_material_boundary(
              child_x, child_y,
              child_direction.x,
              child_direction.y,
              minibeam_cos, minibeam_sin,
              minibeam_body,
              minibeam_slit_count,
              minibeam_slit_width,
              minibeam_slit_pitch,
              0.5F * minibeam_slit_length,
              minibeam_slit_offset,
              nominal_child_path)
        : nominal_child_path;
    const auto child_mid_x = child_x +
        0.5F * child_path * child_direction.x;
    const auto child_mid_y = child_y +
        0.5F * child_path * child_direction.y;
    const auto child_in_copper =
        minibeam_point_in_copper(
            child_mid_x, child_mid_y,
            minibeam_cos, minibeam_sin,
            minibeam_body,
            minibeam_slit_count,
            minibeam_slit_width,
            minibeam_slit_pitch,
            0.5F * minibeam_slit_length,
            minibeam_slit_offset);
    auto child_inelastic_rate = 0.0F;
    auto child_collision_in_step = false;
    auto child_transport_path = child_path;
    if(!copper_native_fragment_transport) {
        const auto response=beamline_em.at(child_in_copper?0:1,beamline_em.projectile(product.z,product.a));
        if(!response.valid()) {
            atomic_add_relaxed<std::uint64_t>(minibeam_event_counts_device[copper_proton_loss_failure_slot], 1U);
            break;
        }
        child_transport_path=sycl::fmin(child_transport_path,response.range(child_energy));
    }
    if (child_in_copper && !copper_native_fragment_transport) {
        child_inelastic_rate =
            minibeam_copper_ion_inelastic_rate(
                minibeam_copper_ion_xs_device,
                minibeam_copper_ion_xs_present_device,
                minibeam_copper_ion_min_energy_device,
                minibeam_copper_ion_xs_grid_size,
                minibeam_copper_ion_xs_minimum_energy,
                minibeam_copper_ion_xs_inverse_step,
                child_energy,
                product.z, product.a);
        if (child_inelastic_rate > 0.0F &&
            !child_nuclear_tau_active) {
            const auto optical_uniform =
                sycl::fmax(
                    1.0e-7F,
                    rng::uniform01(
                        spot_seed,
                        child_rng_stream,
                        child_step, 2));
            child_nuclear_tau_remaining =
                -sycl::log(optical_uniform);
            child_nuclear_tau_active = true;
        }
        child_collision_in_step =
            child_inelastic_rate > 0.0F &&
            child_nuclear_tau_active &&
            child_nuclear_tau_remaining <=
                child_inelastic_rate * child_transport_path;
        if (child_collision_in_step) {
            child_transport_path =
                child_nuclear_tau_remaining /
                child_inelastic_rate;
        }
    }
    if (copper_native_fragment_transport) {
        auto& f_energy = child_energy; auto& f_x = child_x; auto& f_y = child_y; auto& f_z = child_z;
        auto& f_direction = child_direction; auto& f_path = child_transport_path;
        auto& f_rate = child_inelastic_rate; auto& f_collision = child_collision_in_step;
        auto& f_tau = child_nuclear_tau_remaining; auto& f_tau_active = child_nuclear_tau_active;
        auto& f_urban_state = child_urban_state; auto& f_at_boundary = child_at_boundary;
        const auto f_charge = product.z; const auto f_a = product.a;
        const auto f_seed = spot_seed; const auto f_stream = child_rng_stream; const auto f_step = child_step;
        const auto f_in_copper = child_in_copper;
        const int f_hoisted_beamline_ion = child_beamline_ion;
        const int f_hoisted_urban_cu_mat = child_urban_cu_mat;
        const int f_hoisted_urban_species = child_urban_species;
        float* const f_terminal_tau = nullptr;
#include "sycl_copper_ion_fragment_step.inc"
    } else {
    if(!child_in_copper) {
        const auto response=beamline_em.at(1,beamline_em.projectile(product.z,product.a));
        const auto mean=response.mean_loss(child_energy,child_transport_path);
        std::uint64_t draw_index=0;
        auto uniform=[&](){return (rng::random_u32(spot_seed ^ 0xA17B09D5C628E341ULL,child_rng_stream,
            (std::uint64_t(child_step)<<32)|draw_index++,124)>>8)*0x1p-24f;};
        const auto draw=sample_beamline_fluctuation(child_energy,product.rest_mass,product.z,product.a,
            mean,child_transport_path,response,minibeam_copper_fragment_enable_energy_straggling,uniform);
        if(!draw.valid){atomic_add_relaxed<std::uint64_t>(minibeam_event_counts_device[copper_proton_loss_failure_slot], 1U);break;}
        child_energy=sycl::fmax(0.f,child_energy-draw.loss);
    }
    child_x += child_transport_path *
        child_direction.x;
    child_y += child_transport_path *
        child_direction.y;
    child_z += child_transport_path *
        child_direction.z;
    }
    if (child_in_copper) {
      if (!copper_native_fragment_transport) {
        const auto response=beamline_em.at(0,beamline_em.projectile(product.z,product.a));
        const auto mean_child_loss=response.mean_loss(child_energy,child_transport_path);
        std::uint64_t draw_index=0;
        auto uniform=[&](){return (rng::copper_loss_u32(spot_seed,child_rng_stream,child_step,draw_index++)>>8)*0x1p-24f;};
        const auto draw=sample_beamline_fluctuation(child_energy,product.rest_mass,product.z,product.a,
            mean_child_loss,child_transport_path,response,minibeam_copper_fragment_enable_energy_straggling,uniform);
        atomic_add_relaxed<std::uint64_t>(minibeam_event_counts_device[ draw.valid?copper_proton_fragment_loss_slot:copper_proton_loss_failure_slot], 1U);
        if(!draw.valid)break;
        const auto proposed_child_loss=draw.loss;
        if (proposed_child_loss >=
            child_energy -
                energy_cutoff_MeV) {
            child_energy = 0.0F;
            break;
        }
        const auto child_loss =
            proposed_child_loss;
        const auto scatter_energy =
            child_energy - 0.5F * child_loss;
        child_energy -= child_loss;
        if (!child_collision_in_step &&
            child_inelastic_rate > 0.0F &&
            child_nuclear_tau_active) {
            child_nuclear_tau_remaining -=
                child_inelastic_rate *
                child_transport_path;
        }
        if (minibeam_copper_enable_mcs) {
            const auto previous_path =
                child_copper_segment_path;
            child_copper_segment_path +=
                child_transport_path;
            const auto total_rms =
                highland_projected_rms_angle_device(
                    scatter_energy, product.z,
                    product.a,
                    child_copper_segment_path,
                    minibeam_copper_density,
                    minibeam_copper_radiation_length);
            const auto previous_rms =
                highland_projected_rms_angle_device(
                    scatter_energy, product.z,
                    product.a, previous_path,
                    minibeam_copper_density,
                    minibeam_copper_radiation_length);
            child_direction = scatter_direction(
                child_direction,
                minibeam_copper_fragment_mcs_scale *
                    sycl::sqrt(sycl::fmax(
                        0.0F,
                        total_rms * total_rms -
                            previous_rms *
                                previous_rms)),
                spot_seed, child_rng_stream,
                child_step, 0);
        }
      }
        if (child_collision_in_step) {
            child_nuclear_tau_active = false;
            if (minibeam_copper_cascade_queue_device != nullptr &&
                product.a > 0) {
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
                    product.z, product.a, child_energy,
                    child_x, child_y, child_z, child_direction,
                    energy_cutoff_MeV, spot_seed, child_rng_stream,
                    child_step, global_history, 0U, 1U, child_species_category,
                    minibeam_cos, minibeam_sin, minibeam_body,
                    minibeam_slit_count, minibeam_slit_width,
                    minibeam_slit_pitch, minibeam_slit_length,
                    minibeam_slit_offset, minibeam_block_center_z,
                    minibeam_block_thickness, block_exit_z);
            }
            child_energy = 0.0F;
            break;
        }
    } else {
        child_copper_segment_path = 0.0F;
    }
    ++child_step;
}
if(child_suspended) continue;
if (child_energy <= energy_cutoff_MeV ||
    child_direction.z <= 1.0e-8F ||
    child_step == 100000U) continue;
const auto to_water = -child_z / child_direction.z;
if (to_water < 0.0F) continue;
child_x += to_water * child_direction.x;
child_y += to_water * child_direction.y;
if (secondary_queue_device != nullptr) {
    const auto output = atomic_add_relaxed<std::uint32_t>(*secondary_count_device, 1U);
    if (output < max_secondaries) {
        SecondaryParticle child{};
        child.z = product.z;
        child.a = product.a;
        child.energy_MeV = child_energy;
        child.pos_x_mm = child_x;
        child.pos_y_mm = child_y;
        child.pos_z_mm = 0.0F;
        child.dir_x = child_direction.x;
        child.dir_y = child_direction.y;
        child.dir_z = child_direction.z;
        child.weight = 1.0F;
        child.parent_history = global_history;
        child.rng_stream = child_rng_stream;
        child.birth_region =
            minibeam_birth_region_copper;
        beamline_frame.to_patient(child.pos_x_mm,child.pos_y_mm,child.pos_z_mm,
                                  child.dir_x,child.dir_y,child.dir_z);
        if(beamline_frame.enabled)advance_to_ct_box(child.pos_x_mm,child.pos_y_mm,child.pos_z_mm,
            child.dir_x,child.dir_y,child.dir_z,voxel_min_x_mm,voxel_max_x_mm,
            voxel_min_y_mm,voxel_max_y_mm,0.F,phantom_length_mm);
        secondary_queue_device[output] = child;

        queued_energy += child_energy;
        record_copper_survivor_stats_device(
            minibeam_event_counts_device, child_species_category, child_energy);
    } else {
        atomic_add_relaxed<std::uint32_t>(*secondary_overflow_count_device, 1U);
    }
}

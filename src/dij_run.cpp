#include "dij_run.hpp"
#include "ct_grid.hpp"
#include "io.hpp"
#include "plan_run.hpp"
#include "run_quality.hpp"
#include "tps_source.hpp"
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <iostream>

namespace carbon {
namespace {
std::uint64_t tree_bytes(const std::filesystem::path& root) {
    std::uint64_t n=0;
    for(const auto& e:std::filesystem::recursive_directory_iterator(root))
        if(e.is_regular_file())n+=e.file_size();
    return n;
}
}
void run_dij(const CliState& cli,TransportConfig base) {
    if(!base.enable_tps_source || !base.enable_voxel_scoring || base.dose_output_scale!=1)
        throw std::invalid_argument("Dij requires tpsSource, voxel scoring and dose_output_scale=1");
#ifdef CARBON_ENABLE_LETD
    if(!base.letd_output_prefix.empty())
        throw std::invalid_argument("Dij requires LET disabled");
#endif
    if(base.spots_enable_upstream_air_energy_loss && base.minibeam_frame.enabled)
        throw std::invalid_argument("Framed Cu/air transport already includes upstream air loss");
    auto plan=TpsSourcePlan::from_config(base,true);
    if(plan.spots.empty())throw std::invalid_argument("Dij has no spots");
    if(plan.spots.size()>(UINT64_MAX-base.random_seed)/1000003ULL)
        throw std::invalid_argument("Dij spot seed range overflows");
    // Every input row is a matrix column, including initially zero-weight spots.
    for(auto& spot:plan.spots)spot.mu_weight=1;
    auto prototype=base;prototype.tps_spot_weight_mode="histories";prototype.tps_histories_scale=1;
    const auto air=base.spots_enable_upstream_air_energy_loss
        ? std::make_unique<StoppingPowerTable>(StoppingPowerTable::from_csv(base.spots_upstream_air_stopping_power_file)) : nullptr;
    auto entries=plan.make_primary_batch(prototype,air.get());
    if(entries.size()!=plan.spots.size())throw std::runtime_error("Dij spot allocation mismatch");
    auto frame=base.minibeam_frame;
    if(frame.enabled) {
        frame.origin[2]-=CtGrid::load(base.ct_grid_file)->origin_z_mm;
        for(const auto& p:entries) {
            auto x=p.source_origin_x_mm(),y=p.source_origin_y_mm(),z=p.source_origin_z_mm();
            auto dx=p.beam_uz_x(),dy=p.beam_uz_y(),dz=p.beam_uz_z();
            frame.to_local(x,y,z,dx,dy,dz);
            if(z>=frame.centre_z-0.5*base.minibeam_collimator_thickness_mm || dz<=0)
                throw std::invalid_argument("Dij source must be upstream of and directed toward the framed collimator");
        }
    }
    const auto root=std::filesystem::absolute(cli.dij_output);
    if(std::filesystem::exists(root))throw std::invalid_argument("Dij output must be new: "+root.string());
    const auto parent=root.parent_path();std::filesystem::create_directories(parent);
    constexpr std::uint64_t GiB=1ULL<<30;
    const auto limit=static_cast<std::uint64_t>(cli.dij_max_gib*GiB);
    const auto reserve=static_cast<std::uint64_t>(cli.dij_min_free_gib*GiB);
    const std::uint64_t worst=32+dij_record_bytes(base)*base.number_of_voxels()+(16ULL<<20);
    if(std::filesystem::space(parent).available<reserve+worst)
        throw std::runtime_error("Insufficient free space for a Dij column and reserve");
    std::filesystem::create_directory(root);
    {std::ofstream out(root/"config.yaml");out<<base.canonical_config_text;}
    double origin[]{-0.5*base.voxel_bins_x*base.voxel_size_x_mm,
                    -0.5*base.voxel_bins_y*base.voxel_size_y_mm,0};
    if(base.enable_ct_grid){const auto g=CtGrid::load(base.ct_grid_file);origin[0]=g->origin_x_mm;origin[1]=g->origin_y_mm;origin[2]=g->origin_z_mm;}
    {
        std::ofstream out(root/"grid.json");
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out<<std::setprecision(17)
          <<"{\"format\":\"MDIJCOL1\",\"units\":\"Gy/incident_primary\",\"row_order\":\"x+nx*(y+ny*z)\","
#ifdef CARBON_ENABLE_SMK
          <<(base.smk.points.empty() ? "" :
             R"("smk":{"file":"smk.bin","fields":["Ad","AdStar","An"],"units":"Gy^2/incident_primary","layout":"float32_triplets_in_dose_row_order"},)")
#endif
          <<"\"shape_xyz\":["<<base.voxel_bins_x<<','<<base.voxel_bins_y<<','<<base.number_of_bins()<<"],"
          <<"\"spacing_mm\":["<<base.voxel_size_x_mm<<','<<base.voxel_size_y_mm<<','<<base.scorer_spacing_z_mm()<<"],"
          <<"\"origin_low_edge_mm\":["<<origin[0]<<','<<origin[1]<<','<<origin[2]<<"],"
          <<"\"columns\":"<<entries.size()<<",\"histories_per_column\":"<<cli.histories_per_spot
          <<",\"relative_cutoff\":"<<cli.dij_relative_cutoff<<",\"max_discarded_energy_fraction\":"<<cli.dij_discarded_fraction<<"}\n";
    }
    std::ofstream columns(root/"columns.csv");columns.exceptions(std::ios::badbit|std::ios::failbit);
    columns<<std::setprecision(17)<<"column,spot_id,energy_MeV,x_mm,y_mm,seed,histories,nnz,peak_Gy_per_primary,discarded_energy_fraction\n";
    columns.flush();auto used=tree_bytes(root);
    const auto stopping=StoppingPowerTable::from_csv(base.primary_stopping_power_file);
    SyclTransportContext context(base.device);
    for(std::size_t j=0;j<entries.size();++j) {
        if(used>=limit || limit-used<(16ULL<<20) || std::filesystem::space(root).available<reserve+worst)
            throw std::runtime_error("Dij storage limit/reserve reached before next spot");
        auto c=base;auto entry=entries[j];entry.history_begin=0;entry.history_end=cli.histories_per_spot;
        c.number_of_histories=cli.histories_per_spot;c.random_seed=entry.random_seed;
        c.primary_spot_batch={entry};c.initial_energy_MeVu=entry.initial_energy_MeV()/c.primary_mass_number;
        c.enable_flat_source=false;
        c.enable_emittance_source=entry.emittance_sigma_x_mm()>0 || entry.emittance_sigma_y_mm()>0 ||
            entry.emittance_sigma_x_prime()>0 || entry.emittance_sigma_y_prime()>0;
        c.secondary_queue_capacity=std::min<std::size_t>(c.secondary_queue_capacity,std::max<std::size_t>(524288,cli.histories_per_spot*16));
        c.voxel_dose_mhd_output_file.clear();c.validate();
        const auto result=run_transport(c,stopping,&context);
        const auto quality=evaluate_run_quality(c,result);
        std::ostringstream name;name<<"column_"<<std::setfill('0')<<std::setw(6)<<j;
        const auto dir=root/name.str();std::filesystem::create_directory(dir);
        write_run_quality_report_json(dir/"quality.json",quality);
        write_energy_ledger_json(dir/"energy_ledger.json",c,result);
        const auto audits=tree_bytes(dir);
        if(!quality.accepted)throw std::runtime_error(quality.summary());
        if(used+audits+4096>=limit)throw std::runtime_error("Dij storage budget reached by audit output");
        const auto stats=write_sparse_dij_column(dir/"dose.bin",c,result,cli.dij_relative_cutoff,
            cli.dij_discarded_fraction,limit-used-audits-4096);
        used+=audits+stats.bytes;
        const auto& spot=plan.spots[j];
        const auto before=columns.tellp();
        columns<<j<<','<<spot.spot_id<<','<<spot.energy_total_MeV<<','<<spot.x_mm<<','<<spot.y_mm<<','
          <<entry.random_seed<<','<<cli.histories_per_spot<<','<<stats.nnz<<','<<stats.peak<<','<<stats.discarded_energy_fraction<<'\n';
        columns.flush();used+=static_cast<std::uint64_t>(columns.tellp()-before);
        std::cout<<"[dij] column="<<j+1<<'/'<<entries.size()<<" nnz="<<stats.nnz<<" bytes="<<used<<'\n';
    }
    columns.close();std::ofstream(root/"COMPLETE")<<"All columns passed transport audits.\n";
}
}

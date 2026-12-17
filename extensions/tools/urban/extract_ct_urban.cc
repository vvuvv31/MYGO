// Geant4 11.3.2 Urban tables observed inside real first steps.
// One process per projectile; every energy/material has an independent track.
// This is an EM reference extraction, not a TOPAS dose rerun.
// Read-only process provenance, matching the unified EM exporter. Access
// labels change neither layout nor physics; never write process internals.
#include <bits/stdc++.h>
#define private public
#define protected public
#include "G4VEnergyLossProcess.hh"
#undef protected
#undef private
#include "G4Box.hh"
#include "G4EmParameters.hh"
#include "G4EmProcessSubType.hh"
#include "G4VProcess.hh"
#include "G4EmStandardPhysics_option4.hh"
#include "G4Event.hh"
#include "G4EventManager.hh"
#include "G4IonTable.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4MaterialCutsCouple.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4PhysicsListHelper.hh"
#include "G4PhysicsTable.hh"
#include "G4PhysicsVector.hh"
#include "G4ProcessManager.hh"
#include "G4ProductionCuts.hh"
#include "G4Region.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4StepLimiterPhysics.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4UrbanMscModel.hh"
#include "G4UserLimits.hh"
#include "G4UserStackingAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VEnergyLossProcess.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4Version.hh"
#include "G4hMultipleScattering.hh"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
#if defined(MAIGO_URBAN_COPPER_ONLY) || defined(MAIGO_URBAN_AIR_ONLY) || defined(MAIGO_URBAN_WATER_ONLY)
constexpr int material_count = 1;
#else
constexpr int material_count = 26;
#endif
constexpr double cut_mm = 0.05;
constexpr double emin_mev = 0.05;
constexpr double emax_mev = 6500.0;
int projectile_z = 6, projectile_a = 12, node_count = 32769;
double grid_offset = 0.;
double density_scale = 1.;
std::filesystem::path output;
struct MaterialSpec {
  const char* name;
  int section;
  double density, excitation;
  std::vector<int> z;
  std::vector<double> fractions;
};
// M0/M1/M8/M20 are the unchanged benchmark20260912/materials.txt inputs
// referenced by the reused B3/B4 TOPAS runs. Water uses the NIST material.
const std::array<MaterialSpec, material_count> specs{{
#ifdef MAIGO_URBAN_AIR_ONLY
  {"G4_AIR", -3, 0.00120479, 85.7, {}, {} }
#elif defined(MAIGO_URBAN_COPPER_ONLY)
  {"G4_Cu", -2, 8.96, 322., {29}, {1.}}
#else
  {"G4_WATER", -1, 1., 78., {}, {}},
#ifndef MAIGO_URBAN_WATER_ONLY
  {"M0", 0, 0.039323499999999997, 85.682900000000004, {7,8,18}, {0.755,0.232,0.013}},
  {"M1", 1, 0.47004099999999999, 69.692999999999998, {1,6,7,8,15,16,17,11,19}, {0.103,0.105,0.031,0.749,0.002,0.003,0.003,0.002,0.002}},
  {"M2", 2, 0.87491099999999999, 62.000799999999998, {1,6,7,8,16,17,11}, {0.116,0.681,0.002,0.198,0.001,0.001,0.001}},
  {"M3", 3, 0.912686, 63.436900000000001, {1,6,7,8,16,17,11}, {0.113,0.567,0.009,0.308,0.001,0.001,0.001}},
  {"M4", 4, 0.947183, 64.979500000000002, {1,6,7,8,15,16,17,11}, {0.11,0.458,0.015,0.411,0.001,0.002,0.002,0.001}},
  {"M5", 5, 0.98038899999999995, 66.191400000000002, {1,6,7,8,15,16,17}, {0.108,0.356,0.022,0.509,0.001,0.002,0.002}},
  {"M6", 6, 1.00386, 67.230900000000005, {1,6,7,8,15,16,17,19}, {0.106,0.284,0.026,0.578,0.001,0.002,0.002,0.001}},
  {"M7", 7, 1.04308, 69.334100000000007, {1,6,7,8,15,16,17,11,19}, {0.103,0.134,0.03,0.723,0.002,0.002,0.002,0.002,0.002}},
  {"M8", 8, 1.0788, 70.082099999999997, {1,6,7,8,16,17,11}, {0.094,0.207,0.062,0.622,0.006,0.003,0.006}},
  {"M9", 9, 1.1085700000000001, 70.119799999999998, {1,6,7,8,15,16,17,20,11,19}, {0.095,0.455,0.025,0.355,0.021,0.001,0.001,0.045,0.001,0.001}},
  {"M10", 10, 1.1660600000000001, 72.7791, {1,6,7,8,15,16,17,20,11,19}, {0.089,0.423,0.027,0.363,0.03,0.001,0.001,0.064,0.001,0.001}},
  {"M11", 11, 1.23146, 75.778300000000002, {1,6,7,8,15,16,17,20,11,19}, {0.082,0.391,0.029,0.372,0.039,0.001,0.001,0.083,0.001,0.001}},
  {"M12", 12, 1.2965800000000001, 78.651600000000002, {1,6,7,8,12,15,16,17,20,11}, {0.076,0.361,0.03,0.38,0.001,0.047,0.002,0.001,0.101,0.001}},
  {"M13", 13, 1.36063, 81.149799999999999, {1,6,7,8,12,15,16,20,11}, {0.071,0.335,0.032,0.387,0.001,0.054,0.002,0.117,0.001}},
  {"M14", 14, 1.4258500000000001, 83.742000000000004, {1,6,7,8,12,15,16,20,11}, {0.066,0.31,0.033,0.394,0.001,0.061,0.002,0.132,0.001}},
  {"M15", 15, 1.4919, 86.301199999999994, {1,6,7,8,12,15,16,20,11}, {0.061,0.287,0.035,0.4,0.001,0.067,0.002,0.146,0.001}},
  {"M16", 16, 1.5592200000000001, 89.000100000000003, {1,6,7,8,12,15,16,20,11}, {0.056,0.265,0.036,0.405,0.002,0.073,0.003,0.159,0.001}},
  {"M17", 17, 1.6247799999999999, 91.224400000000003, {1,6,7,8,12,15,16,20,11}, {0.052,0.246,0.037,0.411,0.002,0.078,0.003,0.17,0.001}},
  {"M18", 18, 1.6890400000000001, 93.240399999999994, {1,6,7,8,12,15,16,20,11}, {0.049,0.227,0.038,0.416,0.002,0.083,0.003,0.181,0.001}},
  {"M19", 19, 1.7563599999999999, 95.575400000000002, {1,6,7,8,12,15,16,20,11}, {0.045,0.21,0.039,0.42,0.002,0.088,0.003,0.192,0.001}},
  {"M20", 20, 1.8216000000000001, 97.485200000000006, {1,6,7,8,12,15,16,20,11}, {0.042,0.194,0.04,0.425,0.002,0.092,0.003,0.201,0.001}},
  {"M21", 21, 1.8875599999999999, 99.429699999999997, {1,6,7,8,12,15,16,20,11}, {0.039,0.179,0.041,0.429,0.002,0.096,0.003,0.21,0.001}},
  {"M22", 22, 1.95424, 101.4093, {1,6,7,8,12,15,16,20,11}, {0.036,0.165,0.042,0.432,0.002,0.1,0.003,0.219,0.001}},
  {"M23", 23, 2.4196, 102.7974, {1,6,7,8,12,15,16,20,11}, {0.034,0.155,0.042,0.435,0.002,0.103,0.003,0.225,0.001}},
  {"M24", 24, 4.5524800000000001, 233, {22}, {1.0}}
#endif
#endif
}};
std::array<G4LogicalVolume*, material_count> logicals{};
struct Row {
  double energy{},range{},dedx{},lambda{},inverse{},mass{},factor{},ratio{},minimum{};
  double query_range{},query_dedx{},query_energy{},query_lambda{};
  double mfp_energy{},mfp_value{};
  bool seen{};
};
std::vector<Row> rows;
double energy_at(int i) {
  return emin_mev*std::pow(emax_mev/emin_mev,
      (i+grid_offset)/(node_count-1));
}
double centre(int i) { return (i-2)*120.; }

class Detector final : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist=G4NistManager::Instance();
    auto* world_lv=new G4LogicalVolume(new G4Box("world",4000*mm,100*mm,100*mm),
        nist->FindOrBuildMaterial("G4_Galactic"),"world");
    auto* world=new G4PVPlacement(nullptr,{},world_lv,"world",nullptr,false,0);
    for(int i=0;i<material_count;++i) {
      const auto& s=specs[i];
#if defined(MAIGO_URBAN_COPPER_ONLY) || defined(MAIGO_URBAN_AIR_ONLY)
      auto* material=nist->FindOrBuildMaterial(s.name);
#else
      G4Material* material;
      if (s.section == -1) {
        material = nist->FindOrBuildMaterial(s.name);
        if (material->GetDensity() != s.density*g/cm3 ||
            material->GetIonisation()->GetMeanExcitationEnergy() != s.excitation*eV) {
          throw std::runtime_error("G4_WATER density or excitation energy mismatch");
        }
        if (density_scale != 1.) {
          material = nist->BuildMaterialWithNewDensity("G4_WATER_scaled",s.name,s.density*density_scale*g/cm3);
        }
      } else {
        material = new G4Material(s.name,s.density*density_scale*g/cm3,static_cast<int>(s.z.size()));
        for(std::size_t j=0;j<s.z.size();++j)
          material->AddElement(nist->FindOrBuildElement(s.z[j]),s.fractions[j]);
        material->GetIonisation()->SetMeanExcitationEnergy(s.excitation*eV);
      }

#endif
      auto* lv=new G4LogicalVolume(new G4Box(s.name,40*mm,40*mm,40*mm),material,s.name);
      lv->SetUserLimits(new G4UserLimits(.05*mm));
      new G4PVPlacement(nullptr,{centre(i)*mm,0,0},lv,s.name,world_lv,false,i);
      auto* region=new G4Region(std::string(s.name)+"_region");
      region->AddRootLogicalVolume(lv);
      auto* cuts=new G4ProductionCuts(); cuts->SetProductionCut(cut_mm*mm);
      region->SetProductionCuts(cuts); logicals[i]=lv;
    }
    return world;
  }
};

class Physics final : public G4VModularPhysicsList {
 public:
  Physics() {
    RegisterPhysics(new G4EmStandardPhysics_option4(0));
    RegisterPhysics(new G4StepLimiterPhysics());
    G4EmParameters::Instance()->SetMaxEnergy(10*GeV);
    SetDefaultCutValue(cut_mm*mm);
  }
  void ConstructProcess() override {
    G4VModularPhysicsList::ConstructProcess();
    // SetEmModel appends, so it cannot replace opt4's proton/light-ion model.
    // Replace each distinct hadron MSC process before table initialization.
    auto* iterator=GetParticleIterator(); iterator->reset();
    std::set<G4ProcessManager*> visited;
    while((*iterator)()) {
      auto* particle=iterator->value();
      auto* pm=particle->GetProcessManager();
      if(!pm || !visited.insert(pm).second) continue;
      auto* processes=pm->GetProcessList();
      G4hMultipleScattering* old=nullptr;
      for(int j=0;j<pm->GetProcessListLength();++j)
        if(auto* m=dynamic_cast<G4hMultipleScattering*>((*processes)[j])) { old=m; break; }
      if(!old) continue;
      // Match the pure-Urban TOPAS module: opt4's Wentzel companion
      // single-scattering process must not survive an Urban replacement.
      std::vector<G4VProcess*> companions;
      for(int j=0;j<pm->GetProcessListLength();++j) {
        auto* candidate=(*processes)[j];
        if(candidate->GetProcessType()==fElectromagnetic &&
           candidate->GetProcessSubType()==fCoulombScattering)
          companions.push_back(candidate);
      }
      for(auto* companion:companions) pm->RemoveProcess(companion);
      auto name=old->GetProcessName(); pm->RemoveProcess(old);
      auto* replacement=new G4hMultipleScattering(name);
      auto* model=new G4UrbanMscModel(); model->SetHighEnergyLimit(10*GeV);
      replacement->SetEmModel(model);
      if(!G4PhysicsListHelper::GetPhysicsListHelper()->RegisterProcess(replacement,particle))
        throw std::runtime_error("failed to register all-ion Urban process");
    }
  }
};

class Generator final : public G4VUserPrimaryGeneratorAction {
  G4ParticleGun gun{1};
 public:
  void GeneratePrimaries(G4Event* event) override {
    const int id=event->GetEventID(), m=id%material_count, i=id/material_count;
    auto* particle=G4IonTable::GetIonTable()->GetIon(projectile_z,projectile_a,0.);
    if(!particle || particle->GetAtomicNumber()!=projectile_z ||
       particle->GetAtomicMass()!=projectile_a) throw std::runtime_error("invalid projectile identity");
    gun.SetParticleDefinition(particle); gun.SetParticleEnergy(energy_at(i)*MeV);
    gun.SetParticlePosition({centre(m)*mm,0,0});
    gun.SetParticleMomentumDirection({0,0,1}); gun.GeneratePrimaryVertex(event);
  }
};

class Capture final : public G4UserSteppingAction {
 public:
  void UserSteppingAction(const G4Step* step) override {
    auto* track=step->GetTrack();
    if(track->GetParentID()!=0 || track->GetCurrentStepNumber()!=1) return;
    const int id=G4EventManager::GetEventManager()->GetConstCurrentEvent()->GetEventID();
    auto* couple=step->GetPreStepPoint()->GetMaterialCutsCouple();
    if(id<0 || static_cast<std::size_t>(id)>=rows.size() || rows[id].seen ||
       couple!=logicals[id%material_count]->GetMaterialCutsCouple())
      throw std::runtime_error("wrong or duplicate active material/track context");
    auto* particle=track->GetDefinition(); auto* pm=particle->GetProcessManager();
    G4hMultipleScattering* process=nullptr;
    for(int j=0;j<pm->GetProcessListLength();++j)
      if(auto* m=dynamic_cast<G4hMultipleScattering*>((*pm->GetProcessList())[j])) { process=m; break; }
    auto* model=process && process->NumberOfModels()==1
        ? dynamic_cast<G4UrbanMscModel*>(process->GetModelByIndex(0)):nullptr;
    if(!model || !model->GetIonisation()) throw std::runtime_error("active model is not bound Urban");
    auto* loss=model->GetIonisation();
    bool registered=false;
    for(int j=0;j<pm->GetProcessListLength();++j) registered|=(*pm->GetProcessList())[j]==loss;
    if(!registered) throw std::runtime_error("bound loss process is not registered on projectile");
    const double e=step->GetPreStepPoint()->GetKineticEnergy();
    const double range=model->GetRange(particle,e,couple);
    const double dedx=model->GetDEDX(particle,e,couple);
    const double inverse=model->GetEnergy(particle,range,couple);
    const double factor=loss->fFactor, ratio=loss->massRatio;
    if(!(factor>0 && ratio>0)) throw std::runtime_error("invalid active mass/charge factor");
    model->SetCurrentCouple(couple);
    const double lambda=model->GetTransportMeanFreePath(particle,e);
    if(range!=loss->GetRange(e,couple) || dedx!=loss->GetDEDX(e,couple) ||
       !(range>0 && dedx>0 && lambda>0) || !std::isfinite(range+dedx+lambda+inverse) ||
       std::abs(inverse/e-1)>5e-5 || std::abs(e/MeV/energy_at(id/material_count)-1)>1e-10)
      throw std::runtime_error("active Urban/loss range, inverse, or lambda validation failed");
    // Queries inside ONE step keep the current dynamic factor. In general,
    // the range from separate tracks is not monotone in energy for heavy ions.
    // Export native spline vectors instead of attempting to invert that curve.
    const double query_range=model->GetRange(particle,.37*e,couple);
    const double query_dedx=model->GetDEDX(particle,.37*e,couple);
    const double query_energy=model->GetEnergy(particle,.37*range,couple);
    const double query_lambda=model->GetTransportMeanFreePath(particle,.37*e);
    // Internal Urban energy prediction can be far below the transport cutoff.
    // Query its MFP down to the native 1 eV scattering gate in the same model.
    const double mfp_energy=1e-6*std::pow(emax_mev/1e-6,
        (id/material_count+grid_offset)/(node_count-1));
    const double mfp_value=model->GetTransportMeanFreePath(particle,mfp_energy*MeV)/mm;
    if(!(mfp_value>0) || !std::isfinite(mfp_value))
      throw std::runtime_error("invalid low-energy MFP query");
    auto* rv=(*loss->RangeTableForLoss())[loss->basedCoupleIndex];
    auto* dv=(*loss->DEDXTable())[loss->basedCoupleIndex];
    double raw_r=rv->Value(e*ratio)/(factor*ratio);
    double raw_d=dv->Value(e*ratio)*factor;
    if(e*ratio<loss->minKinEnergy) {
      const double low=std::sqrt(e*ratio/loss->minKinEnergy);
      raw_r*=low;raw_d*=low;
    }
    if(std::abs(raw_r/range-1)>1e-9 || std::abs(raw_d/dedx-1)>1e-9 ||
       loss->fFactor!=factor || loss->massRatio!=ratio)
      throw std::runtime_error("raw spline reconstruction or fixed-step factor failed");
    if(id<material_count) {
      // The equivalent electron energy 10 MeV branch is discontinuous for
      // ions. Preserve both sides at adjacent FP32 energies, without smoothing.
      const double me=CLHEP::electron_mass_c2/MeV, mass=particle->GetPDGMass()/MeV;
      const double tau=10./me,c=me*tau*(tau+2)/(tau+1),b=2*mass-c;
      const double edge=2*c*mass/(std::sqrt(b*b+4*c*mass)+b);
      float lo=static_cast<float>(edge);
      if(static_cast<double>(lo)>=edge)lo=std::nextafter(lo,0.f);
      const float hi=std::nextafter(lo,std::numeric_limits<float>::infinity());
      std::ofstream edges(output/(std::string(specs[id].name)+"_mfp_edges.csv"));
      edges<<std::setprecision(17)<<"energy_mev,lambda_mm\n";
      for(float point:{lo,hi})
        edges<<point<<','<<model->GetTransportMeanFreePath(particle,point*MeV)/mm<<'\n';
      edges.close();if(!edges)throw std::runtime_error("MFP branch-edge write failed");
      std::ofstream raw(output/(std::string(specs[id].name)+"_vectors.csv"));
      raw<<std::setprecision(17)<<"kind,index,x0,x1,y0,y_third,y_twothirds,y1,spline\n";
      int kind=0;
      for(auto* table:{loss->DEDXTable(),loss->RangeTableForLoss(),loss->InverseRangeTable()}) {
        auto* vector=(*table)[loss->basedCoupleIndex];
        for(std::size_t j=0;j+1<vector->GetVectorLength();++j) {
          const double x=vector->Energy(j),h=vector->Energy(j+1)-x;
          raw<<kind<<','<<j<<','<<x<<','<<x+h<<','<<vector->Value(x)<<','
             <<vector->Value(x+h/3)<<','<<vector->Value(x+2*h/3)<<','
             <<vector->Value(x+h)<<','<<vector->GetSpline()<<'\n';
        }
        ++kind;
      }
      raw.close();if(!raw)throw std::runtime_error("native spline write failed");
    }
    rows[id]={e/MeV,range/mm,dedx/(MeV/mm),lambda/mm,inverse/MeV,
        particle->GetPDGMass()/MeV,factor,ratio,loss->minKinEnergy/MeV,
        query_range/mm,query_dedx/(MeV/mm),query_energy/MeV,query_lambda/mm,
        mfp_energy,mfp_value,true};
    // Query only after a real first step; never sample MSC again for extraction.
    const_cast<G4Track*>(track)->SetTrackStatus(fStopAndKill);
  }
};
class KillSecondaries final : public G4UserStackingAction {
 public:
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* t) override {
    return t->GetParentID()==0?fUrgent:fKill;
  }
};

void write_tables() {
  for(int m=0;m<material_count;++m) {
    const auto& s=specs[m]; auto* material=logicals[m]->GetMaterial();
    std::ofstream out(output/(std::string(s.name)+".csv"));
    if(!out) throw std::runtime_error("cannot create output table");
    out<<std::setprecision(17)
       <<"# ORACLE_STATUS VALID_ACTIVE_ION_STEP_CONTEXT\n"
       <<"# g4_version "<<G4Version<<"\n"
       <<"# physics G4EmStandardPhysics_option4_all_ion_Urban\n"
       <<"# extraction_stage actual_first_step_before_EndTracking\n"
       <<"# loss_context native_splines_fixed_step_factor_v2\n"
       <<"# particle_z "<<projectile_z<<"\n# particle_a "<<projectile_a
       <<"\n# particle_mass_mev "<<rows[m].mass
       <<"\n# material "<<s.name<<"\n# section "<<s.section
       <<"\n# density_g_cm3 "<<material->GetDensity()/(g/cm3)
       <<"\n# zeff "<<material->GetIonisation()->GetZeffective()
       <<"\n# radlen_mm "<<material->GetRadlen()/mm
       <<"\n# excitation_ev "<<material->GetIonisation()->GetMeanExcitationEnergy()/eV
       <<"\n# production_cut_mm "<<cut_mm
       <<"\n# grid_offset "<<grid_offset
       <<"\n# mass_ratio "<<rows[m].ratio
       <<"\n# minimum_scaled_energy_mev "<<rows[m].minimum
       <<"\nenergy_mev,range_mm,dedx_mev_mm,lambda_mm,inverse_mev,factor,query_range_mm,query_dedx_mev_mm,query_energy_mev,query_lambda_mm\n";
    double previous=0.;
    std::ofstream mfp(output/(std::string(s.name)+"_mfp.csv"));
    mfp<<std::setprecision(17)<<"energy_mev,lambda_mm\n";
    for(int i=0;i<node_count;++i) {
      const auto& v=rows[i*material_count+m];
      if(!v.seen || !(v.range*v.factor>previous) || v.ratio!=rows[m].ratio ||
         v.minimum!=rows[m].minimum)
        throw std::runtime_error("missing row or nonmonotonic unscaled native range");
      previous=v.range*v.factor;
      out<<v.energy<<','<<v.range<<','<<v.dedx<<','<<v.lambda<<','<<v.inverse<<','
         <<v.factor<<','<<v.query_range<<','<<v.query_dedx<<','<<v.query_energy<<','
         <<v.query_lambda<<'\n';
      mfp<<v.mfp_energy<<','<<v.mfp_value<<'\n';
    }
    out.close();mfp.close();
    if(!out || !mfp)throw std::runtime_error("reference table write failed");
  }
}
} // namespace

int main(int argc,char** argv) {
  if(argc<5 || argc>7) { std::cerr<<"usage: extract_active_urban output_dir Z A nodes [grid_offset [density_scale]]\n";return 2; }
  try {
    output=argv[1];projectile_z=std::stoi(argv[2]);projectile_a=std::stoi(argv[3]);
    node_count=std::stoi(argv[4]);if(argc>=6)grid_offset=std::stod(argv[5]);
    if(argc==7)density_scale=std::stod(argv[6]);
    if(!(density_scale>0) || !std::isfinite(density_scale))
      throw std::runtime_error("density_scale must be finite and positive");
#if defined(MAIGO_URBAN_COPPER_ONLY) || defined(MAIGO_URBAN_AIR_ONLY)
    if(density_scale!=1.)throw std::runtime_error("NIST material extraction does not support density_scale");
#endif
    if(node_count<3 || projectile_z<1 || projectile_a<projectile_z || grid_offset<0 || grid_offset>=1)
      throw std::runtime_error("invalid extraction arguments");
    if(std::filesystem::exists(output)) throw std::runtime_error("output already exists; refusing overwrite");
    std::filesystem::create_directories(output);rows.resize(node_count*material_count);
    G4RunManager run;run.SetUserInitialization(new Detector());
    run.SetUserInitialization(new Physics());run.SetUserAction(new Generator());
    run.SetUserAction(new Capture());run.SetUserAction(new KillSecondaries());
    run.Initialize();run.BeamOn(node_count*material_count);write_tables();
    std::cout<<"ACTIVE_URBAN_ION_CONTEXT=PASS Z="<<projectile_z<<" A="<<projectile_a
             <<" rows="<<rows.size()<<'\n';
  } catch(const std::exception& e) { std::cerr<<"ACTIVE_URBAN_ION_CONTEXT=FAIL "<<e.what()<<'\n';return 1; }
}

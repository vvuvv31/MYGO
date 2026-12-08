// Scorer for PrimaryMaterialDump
#include "PrimaryMaterialDump.hh"
#include "TsParameterManager.hh"
#include "G4Step.hh"
#include "G4Track.hh"
#include "G4Material.hh"
#include "G4Element.hh"
#include "G4Isotope.hh"
#include "G4ParticleDefinition.hh"
#include "G4ProcessManager.hh"
#include "G4HadronicProcess.hh"
#include "G4HadronicProcessStore.hh"
#include "G4CrossSectionDataStore.hh"
#include "G4EnergyRangeManager.hh"
#include "G4DynamicParticle.hh"
#include "G4HadProjectile.hh"
#include "G4HadFinalState.hh"
#include "G4Nucleus.hh"
#include "G4NucleiProperties.hh"
#include "G4EmCalculator.hh"
#include "G4SystemOfUnits.hh"
#include <fstream>
#include <iomanip>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
PrimaryMaterialDump::PrimaryMaterialDump(TsParameterManager* p,TsMaterialManager* m,
 TsGeometryManager* g,TsScoringManager* s,TsExtensionManager* x,G4String n,
 G4String q,G4String o,G4bool sub):TsVScorer(p,m,g,s,x,n,q,o,sub),stem_(o) {
 const auto key=GetFullParmName("MaximumEnergyPerNucleon");
 if(p->ParameterExists(key)) {
  const double maximum=p->GetDoubleParameter(key,"Energy")/MeV;
  if(!std::isfinite(maximum)||maximum<.51||maximum>6500.)
   throw std::runtime_error("Invalid material-table maximum energy per nucleon");
  // Round to an elastic sampling node so fractional requested ceilings
  // are covered by both the 0.1 MeV/u loss grid and 0.5 MeV/u elastic grid.
  maximum_node_=5*int(std::ceil((maximum-.01)/.5-1e-8));
 }
 const auto samples=GetFullParmName("SamplesPerNode");
 if(p->ParameterExists(samples))samples_per_node_=p->GetIntegerParameter(samples);
 if(samples_per_node_<1 || samples_per_node_>1000000)
  throw std::runtime_error("Invalid material-table samples per node");
}
G4bool PrimaryMaterialDump::ProcessHits(G4Step* step,G4TouchableHistory*) {
 if(done_ || step->GetTrack()->GetParentID()!=0)return false;
 done_=true;
 auto* particle=step->GetTrack()->GetDefinition();auto* material=step->GetPreStepPoint()->GetMaterial();
 const int z=particle->GetAtomicNumber(),a=particle->GetAtomicMass();
 if(z<=0||a<z)throw std::runtime_error("Invalid source ZA");
 G4HadronicProcess* process=nullptr;int count=0;
 auto* pv=particle->GetProcessManager()->GetProcessList();
 for(std::size_t i=0;i<pv->size();++i) {
  auto* p=dynamic_cast<G4HadronicProcess*>((*pv)[i]);
  if(p&&p->GetProcessSubType()==fHadronElastic){process=p;++count;}
 }
 if(count!=1)throw std::runtime_error("Exactly one hadronic elastic process required");
 G4EnergyRangeManager manager;for(auto* model:process->GetHadronicInteractionList())manager.RegisterMe(model);
 auto* store=G4HadronicProcessStore::Instance();G4EmCalculator calc;
 std::ofstream sp(stem_+"_stopping.csv"),xs(stem_+"_inelastic_rate.csv"),el(stem_+"_elastic.csv");
 sp<<std::setprecision(17)<<"energy_MeVu,stopping_power_MeV_per_mm\n";
 xs<<std::setprecision(17)<<"energy_MeVu,macroscopic_cross_section_per_mm\n";
 el<<std::setprecision(17)<<"energy_MeV_per_u,macroscopic_cross_section_per_mm,transfer_fraction,target_a,target_mass_MeV\n";
 std::set<std::string> models;
 double prev_eu=0.,prev_xs=0.;
 for(int i=0;i<=maximum_node_;++i) {
  const double eu=.01+.1*i,T=a*eu,m1=particle->GetPDGMass()/MeV;
  sp<<eu<<','<<calc.ComputeElectronicDEDX(T*MeV,particle,material)/(MeV/mm)<<'\n';
  const double rate_mm=store->GetInelasticCrossSectionPerVolume(particle,T*MeV,material)*mm;
  // Insert exact FP32 zero/first-nonzero threshold anchors so linear rate
  // interpolation never leaks positive cross section below the physical threshold.
  if(i>0 && prev_xs==0. && rate_mm>0.) {
   double lo=prev_eu,hi=eu;
   for(int iter=0;iter<60;++iter) {
    const double mid=.5*(lo+hi);
    if(store->GetInelasticCrossSectionPerVolume(particle,a*mid*MeV,material)>0.) hi=mid;
    else lo=mid;
   }
   float thr=static_cast<float>(hi);
   while(!(store->GetInelasticCrossSectionPerVolume(particle,a*double(thr)*MeV,material)>0.) && double(thr)<eu)
    thr=std::nextafter(thr,std::numeric_limits<float>::infinity());
   const float zero_anchor=std::nextafter(thr,0.f);
   if(double(zero_anchor)>prev_eu) xs<<double(zero_anchor)<<",0\n";
   if(double(thr)<eu) xs<<double(thr)<<','<<store->GetInelasticCrossSectionPerVolume(particle,a*double(thr)*MeV,material)*mm<<'\n';
  }
  xs<<eu<<','<<rate_mm<<'\n';
  prev_eu=eu;prev_xs=rate_mm;
  if(i%5!=0)continue;
  G4DynamicParticle dp(particle,{0,0,1},T*MeV);G4HadProjectile hp(dp);
  auto* data=process->GetCrossSectionDataStore();const double macro=data->ComputeCrossSection(&dp,material);
  if(!std::isfinite(macro)||macro<0)throw std::runtime_error("Invalid elastic rate");
  if(macro==0) {
   auto* element=(*material->GetElementVector())[0];
   const int ta=element->GetIsotope(0)->GetN(),tz=int(element->GetZ());
   el<<eu<<",0,0,"<<ta<<','<<G4NucleiProperties::GetNuclearMass(ta,tz)/MeV<<'\n';
   continue;
  }
  for(int j=0;j<samples_per_node_;++j) {
   G4Nucleus nucleus;auto* element=data->SampleZandA(&dp,material,nucleus);
   const int ta=nucleus.GetA_asInt(),tz=nucleus.GetZ_asInt();
   const double m2=G4NucleiProperties::GetNuclearMass(ta,tz)/MeV;
   auto* model=manager.GetHadronicInteraction(hp,nucleus,material,element);
   if(!model)throw std::runtime_error("No elastic model");models.insert(model->GetModelName());
   auto* fs=model->ApplyYourself(hp,nucleus);
   const double tmax=2*m2*T*(T+2*m1)/((m1+m2)*(m1+m2)+2*m2*T);
   double fraction=(T-fs->GetEnergyChange()/MeV)/tmax;
   if(!std::isfinite(fraction)||fraction< -1e-7||fraction>1+1e-5)throw std::runtime_error("Invalid elastic fraction");
   el<<eu<<','<<macro*mm<<','<<std::max(0.,std::min(1.,fraction))<<','<<ta<<','<<m2<<'\n';fs->Clear();
  }
 }
 if(!sp||!xs||!el)throw std::runtime_error("Material table write failed");
 std::ofstream meta(stem_+"_metadata.json");meta<<std::setprecision(17)<<"{\"z\":"<<z<<",\"a\":"<<a<<",\"mass_MeV\":"<<particle->GetPDGMass()/MeV<<",\"material\":\""<<material->GetName()<<"\",\"elastic_models\":[";
 bool first=true;for(auto& name:models){if(!first)meta<<',';first=false;meta<<'"'<<name<<'"';}meta<<"],\"samples_per_node\":"<<samples_per_node_<<",\"maximum_energy_MeVu\":"<<(.01+.1*maximum_node_)<<",\"response_process\":\"native_elastic_ApplyYourself\"}\n";
 G4cout<<"PRIMARY_MATERIAL_DUMP=PASS Z="<<z<<" A="<<a<<" material="<<material->GetName()<<G4endl;
 return true;
}

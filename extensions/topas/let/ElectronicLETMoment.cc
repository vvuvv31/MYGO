// Scorer for ElectronicLETMoment
#include "ElectronicLETMoment.hh"
#include "TsParameterManager.hh"
#include "G4ParticleDefinition.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include <cmath>
#include <stdexcept>

ElectronicLETMoment::ElectronicLETMoment(TsParameterManager* pM, TsMaterialManager* mM,
    TsGeometryManager* gM, TsScoringManager* scM, TsExtensionManager* eM,
    G4String name, G4String quantity, G4String output, G4bool sub)
    : TsVBinnedScorer(pM, mM, gM, scM, eM, name, quantity, output, sub),
      moment_(pM->GetIntegerParameter(GetFullParmName("Moment"))),
      minimumEnergy_(pM->GetDoubleParameter(GetFullParmName("MinimumKineticEnergy"), "Energy")) {
    if ((moment_ != 1 && moment_ != 2) || minimumEnergy_ < 0)
        throw std::invalid_argument("ElectronicLETMoment requires Moment=1/2 and a nonnegative energy cutoff");
    protonsOnly_ = pM->ParameterExists(GetFullParmName("ProtonsOnly")) &&
        pM->GetBooleanParameter(GetFullParmName("ProtonsOnly"));
    // Explicit numeric MeV and mm conversion below; the two moment fields
    // have different dimensions, documented in the campaign/LET metadata.
    SetUnit("");
}
G4bool ElectronicLETMoment::ProcessHits(G4Step* step, G4TouchableHistory*) {
    if (!fIsActive) { ++fSkippedWhileInactive; return false; }
    const auto* particle = step->GetTrack()->GetDefinition();
    if (protonsOnly_ && (particle->GetAtomicNumber() != 1 || particle->GetAtomicMass() != 1))
        return false;
    const auto* pre = step->GetPreStepPoint();
    const auto length = step->GetStepLength();
    if (particle->GetAtomicNumber() < 1 || particle->GetAtomicMass() < 1 ||
        pre->GetKineticEnergy() < minimumEnergy_ || !(length > 0)) return false;
    // DBL_MAX is the native default cut: unrestricted electronic stopping
    // at the pre-step energy in the actual material, with no water conversion.
    const auto stopping = calculator_.ComputeElectronicDEDX(
        pre->GetKineticEnergy(), particle, pre->GetMaterial()) / (MeV/mm);
    if (!std::isfinite(stopping) || stopping < 0)
        throw std::runtime_error("Invalid electronic stopping power in LET scorer");
    const auto value = stopping * (length/mm) * pre->GetWeight();
    AccumulateHit(step, moment_ == 1 ? value : value * stopping);
    return true;
}

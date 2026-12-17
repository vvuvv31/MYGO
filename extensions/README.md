# MYGO Offline Physics Extraction Kit (`extensions/`)

This directory contains the standalone **OpenTOPAS / Geant4 11.3.2** exporters, native Geant4 tools, build scripts, and offline compilers used to generate the physics asset packages loaded by the MYGO GPU transport engine.

- **Offline only**: Building or running tools in `extensions/` never modifies `src/`, `examples/`, or installed `data/`.
- **Runtime independence**: At runtime, MYGO loads only the compiled binary/CSV physics assets under `data/{materials,medium,beamline}/` (see [`examples/preset_dependencies.json`](../examples/preset_dependencies.json)). Intermediate logs, metadata JSON files, and build artifacts belong in `extensions/work/` (git-ignored).
- **Reproducibility note**: Rebuilding byte-for-byte identical production assets requires matching the exact OpenTOPAS/Geant4 version, physics lists, production cuts, RNG seeds, sampling statistics, and calibration inputs used for the release bundle.

---

## Quick Start (One-Click Extraction)

Run the end-to-end build, extraction, and validation pipeline with a single command (resumes completed stages via `extensions/work/stamps/*.done` and never overwrites `data/`):

```bash
bash extensions/extract_all.sh \
  --geant4-env /path/to/geant4-11.3.2/bin/geant4.sh \
  --topas-env /path/to/env_topas.sh \
  --geant4-dir /path/to/geant4-11.3.2/lib/cmake/Geant4 \
  --topas-source /path/to/OpenTOPAS-4.2.3 \
  --topas-prefix /path/to/topas-dependencies \
  --jobs 8 --workers 4
```

- **Preview without executing**: add `--dry-run` (or list all 15 stages with `--list-stages`).
- **Selective execution**: use `--only unified_em,urban,beamline_em` or `--skip build_topas`; pass `--force` to ignore cached `.done` stamps.
- **Optional external datasets**: pass `--schneider-dicom-dir DIR` to also run `schneider_rates`, `elastic`, and `nuclear_proton`; pass `--primary-raw-dir DIR --v2-campaign-dir DIR` for `nuclear_carbon_secondary`; pass `--proton-elastic-work DIR` for `proton_assemble`. Stages whose optional inputs are omitted are cleanly skipped.

---

## 1. Directory Layout

| Path | Description |
|---|---|
| `topas/common/` | TOPAS scorers and physics modules for nuclear inelastic capture (`CINPKG04`), Schneider cross-section dumps, material/stopping queries, and `CarbonIonElasticPhysics` |
| `topas/unified_em/` | Native all-ion EM stopping/fluctuation exporter (swapped in for the `unified-em` TOPAS profile) |
| `topas/all_ion_elastic/` | Unified all-ion nuclear elastic and recoil stopping exporter (`G4_WATER`) |
| `topas/let/` | Matched TOPAS reference $\text{LET}_d$ scorer (`ElectronicLETMoment`) and step-limit module (`IonLETStepPhysics`) |
| `beamline_em/` | Standalone Geant4 extractor for unrestricted Cu/air electronic response (`BLEM0001`); see [`beamline_em/README.md`](beamline_em/README.md) |
| `copper_ion_transport/` | Standalone Geant4 extractor/validator for copper charged-fragment Urban MCS and nuclear elastic scattering; see [`copper_ion_transport/README.md`](copper_ion_transport/README.md) |
| `native/` | CMake project for native Geant4 tools (`material_metadata`, `extract_{ct,copper,air}_urban`, `extract_air_ionization`, `validate_urban`) |
| `tools/` | Python campaign drivers, compilers, and verifiers organized by package family (`unified_em`, `primary_source`, `schneider`, `general_ion_elastic`, `tables`, `minibeam_copper`, `urban`) |
| `package_tools/` | Recorder binary protocol (`cinel02.py`) and `CINPKG04` writer (`cinel03.py`) |
| `reference/` | Static reference inputs: Schneider HU-to-material mapping (`hu_to_material.txt`), section/species metadata JSONs, and bundle template |
| `build_native.sh` | Builds the six native Geant4 11.3.2 tools |
| `build_topas_extensions.sh` | Stages and builds isolated OpenTOPAS 4.2.3 extension profiles without modifying the TOPAS source tree |
| `prepare_staging.py` | Creates a clean candidate staging directory (`extensions/work/packages-candidate`) |
| `extract_all.sh` | One-click resumable driver that builds all native/TOPAS tools and runs the full extraction pipeline |

---

## 2. Prerequisites

Verified environment:
- **OS**: Linux
- **Geant4**: `11.3.2` (required exact version in `native/CMakeLists.txt`, with Geant4 data environment sourced)
- **OpenTOPAS**: `4.2.3` (source tree + TOPAS dependencies such as Qt/GDCM as configured in your TOPAS installation)
- **Build tools**: CMake and a C++17/C++20 compiler
- **Python 3**: Install offline tool dependencies from `extensions/requirements.txt`:

```bash
python3 -m venv extensions/work/venv
source extensions/work/venv/bin/activate
python3 -m pip install -r extensions/requirements.txt
```

---

## 3. Building Native Tools & TOPAS Profiles

Run from the repository root, replacing `/path/to/...` with your local paths:

```bash
source /path/to/env_topas.sh
export MYGO_TOPAS_SOURCE=/path/to/OpenTOPAS-4.2.3
export MYGO_G4_CMAKE=/path/to/geant4-11.3.2/lib/cmake/Geant4
export MYGO_TOPAS_PREFIX=/path/to/topas-dependencies

# 1. Native Geant4 11.3.2 tools
bash extensions/build_native.sh \
  --build-dir extensions/work/build/native \
  --geant4-dir "$MYGO_G4_CMAKE" \
  --jobs 6

# 2. TOPAS extension profiles (one isolated build directory per profile)
for profile in nuclear-copper unified-em elastic-carbon recoil-carbon elastic-proton; do
  bash extensions/build_topas_extensions.sh \
    --topas-source "$MYGO_TOPAS_SOURCE" \
    --build-dir "extensions/work/build/$profile" \
    --profile "$profile" \
    --geant4-dir "$MYGO_G4_CMAKE" \
    --cmake-prefix "$MYGO_TOPAS_PREFIX" \
    --jobs 6
done
```

| TOPAS Profile | Purpose |
|---|---|
| `nuclear-copper` | Nuclear inelastic capture, Schneider rates, material CSV queries, and copper cascades |
| `unified-em` | Native all-ion EM extraction (replaces common `CarbonStoppingPowerNtuple`) |
| `elastic-carbon` | Unified all-ion nuclear elastic extraction (`G4_WATER`) |
| `recoil-carbon` | Unified nuclear recoil stopping extraction (`G4_WATER`) |
| `elastic-proton` | Proton nuclear elastic / recoil replacement (`G4_WATER`) |

Pass `--topas-use-qt OFF` if your TOPAS environment does not include Qt, or `--stage-only` to inspect staged sources without compiling. The native build produces six binaries: `material_metadata`, `extract_ct_urban`, `extract_copper_urban`, `extract_air_urban`, `extract_air_ionization`, and `validate_urban`.

Initialize a fresh staging root and environment variables for the extraction steps below:

```bash
export MYGO_KIT_WORK="$PWD/extensions/work"
export MYGO_NUCLEAR_TOPAS="$MYGO_KIT_WORK/build/nuclear-copper/topas"
export MYGO_EM_TOPAS="$MYGO_KIT_WORK/build/unified-em/topas"
export MYGO_NATIVE="$MYGO_KIT_WORK/build/native"
export MYGO_STAGE="$MYGO_KIT_WORK/packages-candidate"

python3 extensions/prepare_staging.py --out "$MYGO_STAGE"
```

---

## 4. Asset Extraction Workflows

### 4.1 Continuous-Density Ion EM (`data/medium/em_continuous.bin`)

Extracts native Geant4 electronic stopping and straggling across the 26 base compositions (G4_WATER at 78 eV + 25 Schneider CT sections) and compiles the continuous-density `EMCNT001` package (no separate delta-moment sidecar):

```bash
python3 extensions/tools/unified_em/prepare.py --output "$MYGO_KIT_WORK/ion-em-raw"
python3 extensions/tools/unified_em/run_extract.py \
  --campaign "$MYGO_KIT_WORK/ion-em-raw" --topas "$MYGO_EM_TOPAS"
python3 extensions/tools/unified_em/compile_unified_em_package.py \
  "$MYGO_KIT_WORK/ion-em-raw" "$MYGO_KIT_WORK/ion-em-native.bin"
python3 extensions/tools/unified_em/synthesize_analytic_density.py extract \
  --source "$MYGO_KIT_WORK/ion-em-native.bin" \
  --output "$MYGO_STAGE/data/em/ions/composition_bases.npz" --lossless
python3 extensions/tools/unified_em/build_continuous_density.py \
  --bases "$MYGO_STAGE/data/em/ions/composition_bases.npz" \
  --sections extensions/reference/schneider_sections.metadata.json \
  --helper "$MYGO_NATIVE/material_metadata" \
  --output "$MYGO_KIT_WORK/continuous26-packed"

python3 extensions/tools/unified_em/verify_unified_em_data.py \
  "$MYGO_KIT_WORK/continuous26-packed/continuous26.bin"
cp "$MYGO_KIT_WORK/continuous26-packed/continuous26.bin" \
  "$MYGO_STAGE/data/medium/em_continuous.bin"
```

### 4.2 Beamline Unrestricted Cu/Air EM (`data/beamline/em_unrestricted.bin`)

Standalone Geant4 11.3.2 extractor (`BLEM0001`) covering `G4_Cu` and `G4_AIR` for primaries and all charged copper fragments. See [`beamline_em/README.md`](beamline_em/README.md) for build, species-list extraction, and held-out verification steps.

### 4.3 Schneider Nuclear Reactions & Inelastic Rates

**Proton primary campaign:**

```bash
python3 extensions/tools/primary_source/campaign.py prepare \
  --root "$MYGO_KIT_WORK/proton-primary" --histories 20000
python3 extensions/tools/primary_source/campaign.py run \
  --root "$MYGO_KIT_WORK/proton-primary" --topas "$MYGO_NUCLEAR_TOPAS" --workers 4
```

*(Supplement energies/targets using `--energies`, `--targets`, and `--coverage` as needed for full production coverage; keep `--final-state-xs-factor 1`.)*

**Deterministic Schneider inelastic rate dumps (0.1–460.1 MeV/u, 0.5 MeV/u step, 921 nodes):**
Requires a calibration DICOM phantom instantiating all 25 Schneider CT material sections:

```bash
export TOPAS_BINARY="$MYGO_NUCLEAR_TOPAS"
export MAIGO_SCHNEIDER_DICOM_DIR=/path/to/all-25-sections-DICOM
export MAIGO_RATE_CAMPAIGN_ROOT="$MYGO_KIT_WORK/rates"
python3 extensions/tools/schneider/xs_dump_v2_1.py
```

Run the generated `*_param.txt` inputs directly (or pass `--submit` on a Slurm cluster), then compile the proton primary package:

```bash
python3 extensions/tools/primary_source/compile.py \
  --campaign "$MYGO_KIT_WORK/proton-primary" \
  --rate-json "$MYGO_KIT_WORK/rates/raw/proton_dump.json" \
  --output "$MYGO_STAGE/data/nuclear/schneider/proton"
```

**Carbon primary and secondary nuclear packages (pinned v2.1 compilers):**
Requires the base carbon production raw recordings and audited secondary/low-energy fill campaign (validate manifests with `extensions/tools/schneider/validate_v2_raw.py`):

```bash
export MAIGO_PRIMARY_CAMPAIGN_ROOT=/path/to/pinned-carbon-production-raw
export MAIGO_V2_CAMPAIGN_ROOT=/path/to/audited-secondary-and-carbon-fills
export MAIGO_RATE_DUMP_ROOT="$MYGO_KIT_WORK/rates/raw"
export MAIGO_ASSET_OUTPUT_ROOT="$MYGO_STAGE"

python3 extensions/tools/schneider/compile_primary_package_v2_1.py
python3 extensions/tools/schneider/compile_v2_package.py
python3 extensions/tools/schneider/compile_primary_rates_v2_1.py
python3 extensions/tools/schneider/compile_rates_v2_1.py
```

Install the compiled `CINPKG04`, `SCHNRATE`, and `SCHN2RAT` binaries from `$MYGO_STAGE/data/nuclear/schneider/{proton,carbon,secondary}/` into `$MYGO_STAGE/data/medium/nuclear_{final_states,inelastic_rates}_{proton,carbon,secondary}.bin`.

### 4.4 All-Ion Nuclear Elastic & Recoil Stopping

All elastic and recoil extractions use `G4_WATER` (matching `em_continuous.bin`):

```bash
python3 extensions/tools/general_ion_elastic/prepare_campaign.py \
  --hu-file "$PWD/extensions/reference/hu_to_material.txt" \
  --dicom-dir "$MAIGO_SCHNEIDER_DICOM_DIR" \
  --output "$MYGO_KIT_WORK/elastic-carbon" --samples 512
python3 extensions/tools/general_ion_elastic/run_campaign.py \
  --campaign "$MYGO_KIT_WORK/elastic-carbon" \
  --topas "$MYGO_KIT_WORK/build/elastic-carbon/topas"
python3 extensions/tools/general_ion_elastic/compile_all_ion_elastic.py \
  "$MYGO_KIT_WORK/elastic-carbon" "$MYGO_STAGE/data/medium/nuclear_elastic_all_ion.bin"
```

For recoil stopping (`ELRSP001`), run a second campaign with `--recoil-only` and `recoil-carbon/topas`, then verify all 18 projectiles × 26 materials × 13 targets with `extensions/tools/general_ion_elastic/verify_all_ion_elastic.py --data DIR`.

To assemble the proton elastic row (keeping the remaining 17 ion rows from the reference bank) and proton recoil/water tables:

```bash
python3 extensions/tools/primary_source/assemble.py \
  --reference-bank "$MYGO_STAGE/data/medium/nuclear_elastic_all_ion.bin" \
  --work /path/to/proton-elastic-recoil-water-campaign \
  --output "$MYGO_STAGE"
```

### 4.5 Water, Air, and Copper Tables & Copper Cascades

```bash
python3 extensions/tools/tables/prepare.py \
  --out "$MYGO_KIT_WORK/material-tables" \
  --topas "$MYGO_NUCLEAR_TOPAS" \
  --samples-per-node 512
python3 extensions/tools/tables/compile.py \
  --campaign "$MYGO_KIT_WORK/material-tables" \
  --output-root "$MYGO_STAGE" \
  --delta-reference "$PWD/data/medium/stopping_water_carbon.csv"
```

For copper nuclear final-state cascades, run `extensions/tools/minibeam_copper/extract_copper_physics.txt` (carbon) or `extract_copper_fragment_cascade.txt` (per projectile Z/A and energy) with `$MYGO_NUCLEAR_TOPAS`, then compile:

```bash
python3 extensions/tools/minibeam_copper/compile_copper_fragment_cascades.py \
  --input 1,1,/path/to/proton-cu-raw \
  --output "$MYGO_STAGE/data/beamline/cu_final_states_proton.bin" \
  --metadata "$MYGO_KIT_WORK/cu_proton_cascade.metadata.json"
```

Repeat `--input Z,A,ROOT` to compile the carbon + charged-fragment copper cascade into `data/beamline/cu_final_states_carbon.bin`.

For upstream air proton ionization rates:

```bash
source /path/to/geant4-11.3.2/bin/geant4.sh
"$MYGO_NATIVE/extract_air_ionization" "$MYGO_KIT_WORK/air-ionization" 1 1 32769
```

### 4.6 Urban Multiple Scattering Packages

Extracts dense (32,769 nodes) and held-out (`offset=0.37`, 4,097 nodes) Urban MCS tables for Water + 25 Schneider CT sections, copper, and air, and enforces `FP32_REFERENCE=PASS` (`<= 5e-4` relative error):

```bash
for medium in ct copper air; do
  python3 extensions/tools/urban/run_campaign.py \
    --binary "$MYGO_NATIVE/extract_${medium}_urban" \
    --out "$MYGO_KIT_WORK/urban-$medium" --medium "$medium" --workers 2
done

python3 extensions/tools/urban/pack_reference.py "$MYGO_KIT_WORK/urban-ct" \
  "$MYGO_KIT_WORK/urban-ct-packed" --edges "$MYGO_KIT_WORK/urban-ct"
python3 extensions/tools/urban/pack_reference.py "$MYGO_KIT_WORK/urban-copper" \
  "$MYGO_KIT_WORK/urban-copper-packed" --edges "$MYGO_KIT_WORK/urban-copper" --materials G4_Cu
python3 extensions/tools/urban/pack_reference.py "$MYGO_KIT_WORK/urban-air" \
  "$MYGO_KIT_WORK/urban-air-packed" --edges "$MYGO_KIT_WORK/urban-air" \
  --materials G4_AIR --species-count 2

for medium in ct copper air; do
  dir="$MYGO_KIT_WORK/urban-$medium-packed"
  "$MYGO_NATIVE/validate_urban" "$dir/urban_mcs_candidate.bin" "$dir/probes.bin" "$dir/mfp_probes.bin"
done

python3 extensions/tools/urban/merge_packages.py \
  --ct "$MYGO_KIT_WORK/urban-ct-packed/urban_mcs_candidate.bin" \
  --copper "$MYGO_KIT_WORK/urban-copper-packed/urban_mcs_candidate.bin" \
  --output "$MYGO_STAGE/data/medium/mcs_urban.bin"
cp "$MYGO_KIT_WORK/urban-air-packed/urban_mcs_candidate.bin" \
  "$MYGO_STAGE/data/beamline/mcs_urban_air.bin"
```

For the full 324-species copper charged-fragment Urban MCS and nuclear elastic packages (`data/beamline/mcs_urban_cu_fragments.bin` and `data/beamline/cu_elastic_fragments.csv`), see [`copper_ion_transport/README.md`](copper_ion_transport/README.md).

---

## 5. TOPAS Reference Simulation Extensions

### 5.1 Carbon-Ion Nuclear Elastic Physics (`CarbonIonElasticPhysics`)

Standard `g4h-elastic_HP` does not register nuclear elastic scattering for `GenericIon`. When running TOPAS carbon-ion reference simulations for comparison against MYGO, add `"CarbonIonElasticPhysics"` (staged automatically from `topas/common/`) to your TOPAS physics module list:

```text
sv:Ph/Default/Modules = 8 "g4em-standard_opt4" "g4h-phy_QGSP_BIC_HP" "g4decay" "g4ion-inclxx" "g4h-elastic_HP" "g4stopping" "g4radioactivedecay" "CarbonIonElasticPhysics"
```

Verify that the startup log prints:
`CARBON_REFERENCE_ION_ELASTIC GenericIon process=... registered=true`.

### 5.2 Matched Dose-Averaged Electronic LET Scorer (`topas/let/`)

To add `ElectronicLETMoment` and `IonLETStepPhysics` to an existing OpenTOPAS build without modifying that build directory:

```bash
python3 extensions/topas/let/build.py \
  --topas-build /path/to/existing-topas-build \
  --output "$MYGO_KIT_WORK/build/topas-let"
```

---

## 6. Installation & Licensing

- Verify every candidate package against its held-out probes and runtime energy/coverage/overflow audits before copying into `data/{materials,medium,beamline}/` and updating [`examples/preset_dependencies.json`](../examples/preset_dependencies.json).
- See [`topas/LICENSE_NOTICE.md`](topas/LICENSE_NOTICE.md) regarding OpenTOPAS, Geant4, and GDCM extension header and ABI terms.

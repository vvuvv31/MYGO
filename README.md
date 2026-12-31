# MYGO

**Monte Carlo for particle therapY on GPU for radiotherapy dOse calculation**

[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](#quick-start)
[![SYCL](https://img.shields.io/badge/SYCL-NVIDIA%20CUDA%20%7C%20Intel%20Arc-76B900.svg)](docs/BUILDING.md)
[![Particles](https://img.shields.io/badge/Particles-Proton%20%7C%20Carbon--12-orange.svg)](#presets-and-physics-models)
[![Modalities](https://img.shields.io/badge/Beams-Broadbeam%20%7C%20Minibeam-purple.svg)](#presets-and-physics-models)

MYGO is a standalone, single-source SYCL GPU Monte Carlo transport engine for proton ($^1$H) and carbon-ion ($^{12}$C) radiotherapy dose and $\text{LET}_d$ calculation—spanning conventional **broadbeam** delivery and spatially fractionated **minibeam** delivery across water phantoms and clinical CT geometries.

> **Manuscript focus:** *GPU Monte Carlo: From Broadbeam to Minibeam*.

[Quick Start](#quick-start) · [Build Guide](docs/BUILDING.md) · [Presets & Physics](#presets-and-physics-models) · [LETd Scoring](#dose-averaged-electronic-let-letd) · [Dij Workflow](tools/README.md) · [Offline Data Kit](extensions/README.md)

---

## Key Capabilities

- **Optional SMK scoring**: [Ad, AdStar and An voxel maps and sparse influence matrices](docs/SMK.md).
- **Cross-vendor GPU execution**: Single C++20/SYCL codebase compiled ahead-of-time (AOT) for both **NVIDIA CUDA** and **Intel Arc (Level Zero)** GPUs.
- **Broadbeam to Minibeam coverage**: Supports proton and carbon-12 transport in both water phantoms and Schneider-calibrated clinical CT grids.
- **Explicit minibeam beamline geometry**: Transports primaries and charged fragments through upstream air and cylindrical or square multi-slit copper collimators (with arbitrary beam-axis rotation).
- **Rich clinical scoring**: 3D dose-to-medium (`.mhd`/`.raw`), optional dual-estimator dose-averaged electronic $\text{LET}_d$, and column-wise sparse dose-influence matrices (`Dij`).
- **Built-in physics and numerical audits**: Every run verifies energy conservation, lookup coverage, and zero queue overflow in `quality_report.json` and `energy_ledger.json`.

---

## Pipeline Overview

```mermaid
flowchart LR
    A["YAML Config<br/>CT / Water + Spot Plan"] --> B{"Minibeam?"}
    B -- Yes --> C["Upstream Air &amp;<br/>Copper Multi-Slit Collimator"]
    B -- No --> D["GPU Primary &amp; Secondary<br/>Ion Transport (SYCL)"]
    C --> D
    D --> E["3D Dose &amp; LETd (.mhd/.raw)<br/>Sparse Dij Matrix"]
    D --> F["quality_report.json<br/>energy_ledger.json"]
```

Ionization energy is deposited locally (no explicit secondary electron or photon transport). Charged nuclear fragments and elastic recoils are explicitly transported; neutral nuclear products are tallied as untracked energy.

---

## Quick Start

> For full toolchain installation (CUDA Toolkit, Intel oneAPI, `ur_adapter_cuda`, Intel Arc setup, and CMake flags), see **[docs/BUILDING.md](docs/BUILDING.md)**.

### 1. Clone and Build

```bash
git clone https://github.com/vvuvv31/MYGO.git
cd MYGO
export MYGO_ROOT="$PWD"

# Example: NVIDIA CUDA AOT build (set CARBON_CUDA_ARCH for your GPU, e.g. sm_75 / sm_86 / sm_89)
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=icpx \
  -DCMAKE_CXX_FLAGS="--cuda-path=$CUDA_ROOT" \
  -DCARBON_CUDA_ARCH=sm_75
cmake --build build --target mygo -j 4
```

#### Optional scoring at build time

Both switches default to `OFF`. The default build omits the corresponding GPU scoring code, buffers and output routines. Enable either option independently, or reconfigure the build above with both:

```bash
cmake -S . -B build -DCARBON_ENABLE_SMK=ON -DCARBON_ENABLE_LETD=ON
cmake --build build --target mygo -j 4
```

| CMake option | YAML setting with `enable_voxel_scoring: true` | Dense output | Sparse Dij |
|---|---|---|---|
| `CARBON_ENABLE_SMK` | `smk_table_file: examples/SMK_table.txt` | Ad, AdStar, An (Gy²) | Three sparse moment matrices alongside dose |
| `CARBON_ENABLE_LETD` | `letd_output_prefix: letd` | LETd, numerator and denominator | Unsupported, omit the prefix |

Compiling a scorer makes it available. The YAML setting activates it for a run. A request for a disabled scorer raises a configuration error. CMake caches explicit settings, so pass `OFF` to disable a previously enabled option.

For [SMK scoring](docs/SMK.md), add the table setting to a dense preset or a TPS spot plan. The [sparse Dij workflow](tools/README.md) stores three float32 moments per retained dose row in `smk.bin`. MATLAB can load these as `smk.Ad`, `smk.AdStar` and `smk.An`. Apply spot weights to the additive moments before calculating biological quantities.

### 2. Download Physics Assets

Download and extract the matching [1.1 physics asset bundle](https://github.com/vvuvv31/MYGO/releases/tag/1.1). Its reference water is Geant4 11.3.2 `G4_WATER` ($I = 78$ eV).

```bash
export ASSET_DIR="$(dirname "$MYGO_ROOT")/mygo_assets"
export RELEASE_URL=https://github.com/vvuvv31/MYGO/releases/download/1.1
mkdir -p "$ASSET_DIR"
curl --fail --location --retry 3 "$RELEASE_URL/mygo_physics_assets.tar.gz" \
  --output "$ASSET_DIR/mygo_physics_assets.tar.gz"
tar -xzf "$ASSET_DIR/mygo_physics_assets.tar.gz" -C "$MYGO_ROOT"
```

The bundle provides `data/` for all eight presets and LET scoring. The C12 water minibeam preset uses ordinary Urban. Set `urban_water_condensed_response_file` to enable a condensed response calibrated for `G4_WATER`. Patient/case inputs (CT volumes, beam plans, spot weights) are supplied separately at the paths referenced in [examples/](examples/); keep each case's CT, source plan, spot weights, placement, collimator, and normalization together.

### 3. Run

Run from the repository root after restoring your SYCL environment (see [docs/BUILDING.md](docs/BUILDING.md#6-runtime-environment-checklist)).

**Single run (NVIDIA CUDA):**

```bash
export CUDA_DISABLE_PTX_JIT=1
export ONEAPI_DEVICE_SELECTOR=cuda:gpu
build/mygo --config examples/proton_ct_broadbeam.yaml --histories 10000
```

**Single run (Intel Arc):**

```bash
export SYCL_UR_USE_LEVEL_ZERO_V2=0
export CUDA_DISABLE_PTX_JIT=1
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
mkdir -p tmp/arc_run
sed 's/^device: cuda$/device: intel/' examples/proton_ct_broadbeam.yaml \
  > tmp/arc_run/proton_ct_broadbeam.yaml
build-intel/mygo --config tmp/arc_run/proton_ct_broadbeam.yaml --histories 10000
```

**Continuous multi-batch run:**

```bash
build/mygo --config examples/proton_ct_broadbeam.yaml \
  --batch-count 3 --histories-per-batch 100000 \
  --batch-output out/proton_ct_broadbeam_batches
```

**Sparse dose-influence matrix (`Dij`) run:**

```bash
build/mygo --config field.yaml \
  --dij-output out/field_dij --histories-per-spot 1000000
```

> Always write to a **new output directory** for each run. Batch dose is already normalized—do **not** multiply it by the batch count. Inspect `quality_report.json` and `energy_ledger.json` to confirm passed audits and zero queue overflow.

---

## Presets and Physics Models

### Official Presets

Eight release configurations are provided in [examples/](examples/):

| Medium | Beam | Proton ($^1$H) | Carbon-12 ($^{12}$C) |
|---|---|---|---|
| Water | Broadbeam | [proton_water_broadbeam.yaml](examples/proton_water_broadbeam.yaml) | [carbon_water_broadbeam.yaml](examples/carbon_water_broadbeam.yaml) |
| CT | Broadbeam | [proton_ct_broadbeam.yaml](examples/proton_ct_broadbeam.yaml) | [carbon_ct_broadbeam.yaml](examples/carbon_ct_broadbeam.yaml) |
| Water | Minibeam | [proton_water_minibeam.yaml](examples/proton_water_minibeam.yaml) | [carbon_water_minibeam.yaml](examples/carbon_water_minibeam.yaml) |
| CT | Minibeam | [proton_ct_minibeam.yaml](examples/proton_ct_minibeam.yaml) | [carbon_ct_minibeam.yaml](examples/carbon_ct_minibeam.yaml) |

CT broadbeam presets use the RT07575 head plan; CT minibeam presets use a separate lung benchmark.

### Transport Physics Summary

| Component | Broadbeam (Water / CT) | Minibeam (Water) | Minibeam (CT) |
|---|---|---|---|
| **Upstream beamline** | None | Upstream air + copper collimator | Upstream air + copper collimator |
| **Electronic stopping** | Unrestricted $dE/dx$, local ionization; midpoint stopping (short steps) & CSDA range inversion (larger losses); Water reference `G4_WATER` ($I = 78$ eV) | Same | Same |
| **Energy-loss fluctuations** | Enabled for primaries; disabled for secondaries by default | Same | Same |
| **Nuclear interactions** | Nuclear elastic + inelastic; charged fragments transported, neutrals logged as untracked energy | Same + species-resolved elastic/inelastic in copper | Same + species-resolved elastic/inelastic in copper |
| **Primary scattering** | Fermi–Eyges (Gaussian core + rare tails) | Urban (C12 water accepts a matching optional condensed response) | Urban |
| **Secondary scattering** | Fermi–Eyges (Gaussian core + rare tails) | Urban (and species-resolved Urban in copper) | Segmented Fermi–Eyges in CT; species-resolved Urban in copper |
| **Hard step-length cap** | **1.0 mm** | **0.5 mm** (**0.05 mm** in copper) | **0.5 mm** (**0.05 mm** in copper) |

Hard maximum step caps (`1.0 mm` / `0.5 mm` / `0.05 mm`) override YAML step-cap values.

---

## Dose-Averaged Electronic LET (LETd)

Build with `-DCARBON_ENABLE_LETD=ON`. Keep the preset’s legacy `LET: false` setting and enable scoring with the output prefix in YAML:

```yaml
letd_output_prefix: letd
letd_estimator: electronic_stopping_power  # or energy_deposition
```

| Estimator | Definition | Extra Package Needed |
|---|---|---|
| `electronic_stopping_power` (default) | Σ(Sₑ²ℓ) / Σ(Sₑℓ) | Non-H1 sources with nuclear elastic transport require `letd_recoil_electronic_stopping_file: data/medium/recoil_stopping_electronic_let.bin` |
| `energy_deposition` | Σ(ΔE²/ℓ) / ΣΔE (actual continuous charged-step deposition & true path length, including sampled fluctuations and continuous recoil nuclear stopping) | None |

**Conventions and notes:**
- **Exclusions**: Both estimators exclude upstream copper/air steps, local nuclear-vertex deposits, and zero-path cutoff deposits.
- **Species filter**: For **proton sources ($Z=1, A=1$)**, both estimators include primary and secondary protons only (heavier fragments still contribute to dose) and require no recoil LET table. Carbon and heavier ion sources include all charged ions.
- **Medium convention**: Both use the current material and actual density without water conversion or unit-density normalization (**dose-to-medium LET**, distinct from the EPTN unit-density-water convention). Matched TOPAS references use `ElectronicLETMoment` (`ProtonsOnly = "True"` for protons, `"False"` for carbon).
- **Batch merging**: The estimator definition is recorded in the output `.mhd` headers. When combining batches, sum the numerator and denominator fields before taking their ratio.

---

## Minibeam Collimator Geometry

The default copper collimator body is **cylindrical**. To use a **square** copper body, set its full side length alongside the slit and rotation parameters in YAML:

```yaml
minibeam_collimator_shape: square
minibeam_collimator_side_mm: 60.0
minibeam_collimator_thickness_mm: 60.0
minibeam_slit_count: 9
minibeam_slit_width_mm: 0.5
minibeam_slit_pitch_mm: 2.0
minibeam_slit_length_mm: 30.0
minibeam_slit_thickness_mm: 60.0
minibeam_collimator_angle_deg: 0.0
```

- `minibeam_slit_pitch_mm` is the centre-to-centre slit spacing.
- Both the square body and the slits rotate together by `minibeam_collimator_angle_deg` around the beam axis.
- Primaries and charged fragments share the same body boundaries, Urban safety geometry, and copper physics packages. The eight release presets retain their original cylindrical geometry.

---

## Outputs and Verification

A standard run writes MetaImage 3D volumes (`.mhd` / `.raw`) for dose (and optional LET numerator/denominator) alongside audit JSON files:
- `quality_report.json`: acceptance status (`accepted`), failure list, queue overflow count, and relative energy balance residual.
- `energy_ledger.json`: detailed energy accounting across deposited, escaped, cutoff, beamline, and untracked-neutral channels.


---

## Repository Structure

| Path | Description |
|---|---|
| [src/](src/) / [include/](include/) | Core C++20/SYCL transport kernels, physics tables, geometry, scoring, and CLI |
| [examples/](examples/) | Eight official YAML presets and [preset_dependencies.json](examples/preset_dependencies.json) |
| [tools/](tools/) | Sparse `Dij` workflow, rotating minibeam preparation, and MATLAB `Dij` reader ([tools/README.md](tools/README.md)) |
| [extensions/](extensions/) | Offline TOPAS/Geant4 physics package extraction and verification kit ([extensions/README.md](extensions/README.md)) |
| [docs/BUILDING.md](docs/BUILDING.md) | Detailed NVIDIA CUDA and Intel Arc installation and AOT build guide |

Physics assets unpacked into `data/` are organized into three directories: `materials/`, `medium/` (water + 25 Schneider CT sections), and `beamline/` (upstream air + copper minibeam collimator).

---

## Documentation

- **Build & Installation**: [docs/BUILDING.md](docs/BUILDING.md)
- **Sparse Dij & Rotating Minibeam Workflow**: [tools/README.md](tools/README.md)
- **TOPAS/Geant4 Data Extraction**: [extensions/README.md](extensions/README.md)
- **Preset Asset Manifest**: [examples/preset_dependencies.json](examples/preset_dependencies.json)

## License

MYGO's own code is licensed under the [MIT + NO CLAUDE License](LICENSE) (`LicenseRef-MITNC-1.0`).

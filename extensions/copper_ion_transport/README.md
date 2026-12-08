# Copper Charged-Fragment Urban MCS & Elastic Extraction

Standalone **Geant4 11.3.2** offline extraction and verification tool for charged nuclear fragments traversing copper minibeam collimators. Uses `QGSP_BIC_HP + EM option4 + IonINCLXX` and directly queries each charged species' attached Geant4 elastic process, cross section, and model (neutral particles are not transported). Not linked into the MYGO GPU runtime.

## Build & Extract

Source your TOPAS/Geant4 environment so Geant4 datasets and shared libraries are available, then run from the repository root:

```bash
source /path/to/env_topas.sh
bash extensions/copper_ion_transport/build_extract.sh \
  --geant4-dir /path/to/geant4-11.3.2/lib/cmake/Geant4 \
  --build-dir extensions/work/build/copper_ion_transport \
  --urban-package data/medium/mcs_urban.bin \
  --nuclear-package data/beamline/cu_final_states_carbon.bin \
  --output-dir extensions/work/copper_ion_candidate \
  --jobs 4
```

### What It Produces

- Merges all species from `data/medium/mcs_urban.bin` with every positive-energy charged product appearing in `data/beamline/cu_final_states_carbon.bin` (324 species total) so no copper nuclear fragment lacks transport tables.
- **Copper nuclear elastic library** (`fragments.csv` → install to `data/beamline/cu_elastic_fragments.csv`): 101 logarithmic energy nodes ($0.001$–$4641.59\text{ MeV/u}$), 128 natural-copper elastic events per node, fixed RNG seed `10070917`. Light nuclei use native proton/deuteron/triton/He3/alpha definitions; heavier ions use ground-state ions.
- **Copper fragment Urban MCS package** (`copper_fragments.bin` → install to `data/beamline/mcs_urban_cu_fragments.bin`): 8,193 dense nodes and 1,025 held-out (`offset = 0.37`) nodes plus exact MFP boundary probes.

## Numerical Verification

`build_extract.sh` automatically runs `validate_urban` against the held-out native Geant4 probes and rejects any package whose FP32 relative error exceeds $5 \times 10^{-4}$ (also rejecting missing processes/models or non-two-body elastic final states). The base water/CT Urban package (`data/medium/mcs_urban.bin`) is never overwritten.

## Runtime Scope

- Electronic stopping, CSDA range, and energy-loss fluctuations in copper and air are provided by [`beamline_em`](../beamline_em/README.md) (`data/beamline/em_unrestricted.bin`); the packages generated here handle Urban multiple scattering and species-specific nuclear elastic scattering only.
- Carbon minibeam presets enable native copper fragment transport via `minibeam_copper_fragment_native_transport: true` and reference `data/beamline/cu_elastic_fragments.csv` and `data/beamline/mcs_urban_cu_fragments.bin`.

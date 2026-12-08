# Beamline Unrestricted Electronic Response (`BLEM0001`)

Standalone **Geant4 11.3.2** offline extractor for unrestricted electronic stopping power (`G4EmCalculator::ComputeElectronicDEDX`) and native Universal/Ion energy-loss straggling variance (`Dispersion(tcut = Tmax)`) in copper (`G4_Cu`) and air (`G4_AIR`) using `g4em-standard_opt4`.

- Does not sample separate hard delta electrons or include nuclear stopping (nuclear interactions and Urban MCS remain in their dedicated packages).
- Not linked into the MYGO GPU runtime; run offline once per Geant4 physics baseline.

## Build & Extract

Extract the complete charged-species `(Z, A)` list directly from the installed copper-fragment Urban package (covering primaries and all charged nuclear fragments) rather than hand-writing a proton/carbon-only list:

```bash
source /path/to/geant4-11.3.2/bin/geant4.sh

cmake -S extensions/beamline_em -B extensions/work/build/beamline_em \
  -DGeant4_DIR=/path/to/geant4-11.3.2/lib/cmake/Geant4
cmake --build extensions/work/build/beamline_em -j4

python3 - <<'PY'
from pathlib import Path
import struct

blob = Path('data/beamline/mcs_urban_cu_fragments.bin').read_bytes()
magic, version, nm, ns, nn, nf, ng, validated = struct.unpack_from('<8s7I', blob)
assert magic == b'URBANV22' and version == 2 and validated == 1
ions = [struct.unpack_from('<II', blob, 36 + nm * 20 + i * 12) for i in range(ns)]
Path('extensions/work/beamline_species.txt').write_text(
    ''.join(f'{z} {a}\n' for z, a in ions), encoding='utf-8'
)
PY

extensions/work/build/beamline_em/extract \
  extensions/work/beamline_species.txt \
  extensions/work/em_unrestricted.bin \
  extensions/work/em_unrestricted_heldout.csv \
  8193
```

After verification, install the binary to `data/beamline/em_unrestricted.bin`, reference it via `minibeam_em_package_file: data/beamline/em_unrestricted.bin`, and update [`examples/preset_dependencies.json`](../../examples/preset_dependencies.json).

## Package Specification

- **Format**: `BLEM0001`, fixed materials `G4_Cu` and `G4_AIR`, explicit `(Z, A)` and nuclear masses, material $I$/$e_0$, full electronic stopping power, and both native fluctuation variance models.
- **Energy grid**: 8,193 initial logarithmic nodes per species covering $10^{-6}$ to $6500\text{ MeV/u}$, augmented with Geant4 native model boundaries and adaptive refinement.
- **Validation**: Independent `offset = 0.37` held-out probes must satisfy max relative error $\le 5 \times 10^{-4}$.
- **Runtime behavior**: MYGO analytically integrates and inverts the piecewise-linear stopping table for CSDA range (using `double` range prefixes near model transitions to prevent FP32 prefix collapse, with explicit $\sqrt{E}$ extrapolation below the lowest node). Missing species, invalid headers, or out-of-domain queries fail loudly with no fallback.

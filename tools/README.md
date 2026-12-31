# Sparse Dij & Rotating Minibeam Workflow

This directory provides the end-to-end toolchain for generating column-wise sparse dose-influence matrices (`Dij`) with MYGO across fixed-CT rotating minibeam fields and loading the results into MATLAB / `matRad`.

| File | Purpose |
|---|---|
| `prepare_minibeam.py` | Generates rigid patient-frame collimator poses, per-field YAML configs, and a shift-major `campaign.json` from a fixed CT, `BODY` mask, and per-angle spot CSVs. |
| `run_dij_campaign.py` | Executes a prepared `campaign.json` in shift-major order with shared disk-quota enforcement, workspace locking, and safe resume on completed matrices. |
| `read_maigo_dij.m` | MATLAB function that reads a completed `Dij` directory (`dose.bin`, `grid.json`, `columns.csv`) into a sparse matrix in native `xyz` or `matRad` voxel ordering. |

---

## Key Concepts

- **Column streaming**: `mygo --dij-output` simulates one independent spot-energy column at a time while reusing the GPU context and loaded physics packages.
- **Units & ordering**: Each column stores **Gy per incident primary** (including histories stopped in the copper collimator). Input spot CSV row order defines column order; optimization weights do not scale `Dij`, and zero-weight rows are preserved as columns.
- **Built-in audits**: Energy conservation, physics lookup coverage, and queue overflow audits run before each column is published. `Dij` mode computes dose and optional [SMK moments](../docs/SMK.md) (no $\text{LET}_d$).

---

## Prerequisites

- Built MYGO binary (`build/mygo`) with the SYCL runtime environment sourced (see [`docs/BUILDING.md`](../docs/BUILDING.md)).
- Unpacked physics assets under `$MYGO_ROOT/data/`.
- Python 3 with `numpy` and `PyYAML` (`pip install numpy pyyaml`).
- MATLAB (optional, only for loading sparse matrices with `read_maigo_dij.m`).

---

## Input Data Requirements

1. **CT grid (`ct.bin`)**: `CCTG v3` binary CT volume whose physical coordinates are already shifted so the target isocentre is at `(0, 0, 0)` (DICOM-LPS, mm). Keep the complete patient CT.
2. **Body mask (`body.u8`)**: Binary `uint8` `BODY` mask on the exact same x-fastest voxel lattice as the CT (keep full `BODY` even if a planning structure set contains only the target).
3. **Spot lists (`spots_<angle>.csv`)**: One MYGO spot CSV per gantry angle. Energies are total MeV (numerically equal to MeV/u for protons). Non-explicit `x_mm,y_mm` use DICOM-LPS beam coordinates (scan $x$, patient-superior $y$ at zero gantry). When converting from `matRad` STF, verify coordinate and gantry-angle conventions rather than simply renaming columns.

---

## Step 1: Prepare Fields & Campaign (`prepare_minibeam.py`)

`prepare_minibeam.py` places the copper minibeam collimator in the fixed CT frame without rotating or resampling the CT grid, validates upstream clearance from `BODY` and geometric beam-footprint coverage, and writes a shift-major `campaign.json`.

```bash
python3 tools/prepare_minibeam.py \
  --repo "$MYGO_ROOT" \
  --template "$MYGO_ROOT/examples/proton_ct_minibeam.yaml" \
  --ct /path/to/case/inputs/ct.bin \
  --body /path/to/case/inputs/body.u8 \
  --spots-pattern '/path/to/case/inputs/spots_{angle:g}.csv' \
  --out /path/to/case/run_01 \
  --skin-reference nearest \
  --shift-direction periodic
```

### Main Options & Defaults

| Flag | Default / Choices | Description |
|---|---|---|
| `--repo` | *(required)* | Path to MYGO repository root (`data/` resolved from here). |
| `--template` | *(required)* | Base YAML preset (e.g., `examples/proton_ct_minibeam.yaml`). Preserves `tps_beam_model_file` if configured. |
| `--ct`, `--body` | *(required)* | Paths to `CCTG v3` CT binary and matching `uint8` `BODY` mask. |
| `--spots-pattern` | *(required)* | Python format pattern for per-angle spot CSVs (e.g., `spots_{angle:g}.csv`). |
| `--out` | *(required)* | Output directory for generated field configs, frame files, and `campaign.json`. |
| `--skin-reference` | `central` \| `nearest` | `central`: central-ray entry into `BODY`; `nearest`: conservative upstream support plane over the swept collimator footprint. Both require copper to stay upstream of `BODY`. |
| `--shift-direction` | `periodic` | Translates the collimator perpendicular to slit length by `shift * pitch` (mm). |
| `--angles` | `0 45 90 135 180 225 270 315` | Gantry angles in degrees. |
| `--shifts` | `0 0.25 0.5 0.75` | Collimator shift fractions of slit pitch. |
| `--width` / `--pitch` | `0.4` / `3.0` mm | Copper slit width and center-to-center pitch (odd slit count sized automatically to cover all shifts). |
| `--thickness` / `--radius` | `60.0` / `75.0` mm | Copper collimator thickness and outer cylinder radius. |
| `--gap` | `60.0` mm | Minimum clearance from copper exit face to skin reference. |
| `--margin` | Geometric margin | Extra lateral clearance required beyond projected spot rays inside the cylinder radius. |

---

## Step 2: Run the Dij Campaign (`run_dij_campaign.py`)

Run from a shell where the SYCL / CUDA runtime environment is already sourced:

```bash
python3 tools/run_dij_campaign.py \
  --campaign /path/to/case/run_01/campaign.json \
  --binary "$MYGO_ROOT/build/mygo" \
  --histories-per-spot 1000000 \
  --storage-root /path/to/workspace \
  --max-gib 100 \
  --min-free-gib 20
```

### Campaign Behavior

- **Shift-major order**: Runs all gantry angles for shift `0`, then `0.25`, `0.5`, `0.75`. Output matrix directories are named `dij_angle<angle>_shift<shift>` (e.g., `dij_angle45_shift0.25`). Every field receives independent per-spot RNG seeds.
- **Disk quota & locking**: `--storage-root` enforces `--max-gib` and `--min-free-gib` across the shared workspace via a lock file (defaults to the campaign directory if omitted). Per-field console logs are capped at 16 MiB and per-column audit JSONs are kept.
- **Safe resume**: Existing matrices with a `COMPLETE` marker and identical recorded settings are skipped; incomplete matrices are kept untouched and halt execution rather than silently overwriting.

### Running a Single Matrix Directly

You can also invoke `mygo` directly for a single field YAML:

```bash
./build/mygo \
  --config field.yaml \
  --dij-output /path/to/output_matrix \
  --histories-per-spot 1000000 \
  --dij-relative-cutoff 1e-6 \
  --dij-discarded-fraction 1e-5 \
  --dij-max-gib 100 \
  --dij-min-free-gib 20
```

- `--dij-relative-cutoff` filters entries below that fraction of each column's peak Gy/primary **only if** the total discarded voxel-deposited energy stays within `--dij-discarded-fraction`; otherwise the full untruncated column is written. Always verify against `--dij-relative-cutoff 0` for your clinical case before setting production cutoffs (especially for minibeam valley dose).
- Only columns passing all transport and energy audits are published as `dose.bin`. A missing `COMPLETE` file indicates an incomplete matrix.

---

## Step 3: Load Sparse Dij in MATLAB (`read_maigo_dij.m`)

```matlab
addpath('/path/to/MYGO/tools');

% rowOrder: 'xyz' (default, x-fastest) or 'matrad' (permuted to [ny, nx, nz])
[Dij, meta, columns] = read_maigo_dij('/path/to/case/run_01/dij_angle0_shift0.25', 'matrad');

% Optional: export to MATLAB v7.3 MAT-file
save('dij_angle_000_shift_025.mat', 'Dij', 'meta', 'columns', '-v7.3');
```

- **`xyz` vs `matrad`**: `xyz` linear index is `ix + nx * (iy + ny * iz)` (0-based on disk); `matrad` permutes rows to `iy + ny * (ix + nx * iz)` for `[ny, nx, nz]` grids. This is an index permutation only—verify that physical CT axes already match.
- **Memory & storage note**: MATLAB `sparse` matrices store `double` values, whereas native `dose.bin` files store `float32`. Convert one field at a time and account for `.mat` copies in your storage budget; native files are already self-contained.

### Optional sparse SMK matrices

Compile with `-DCARBON_ENABLE_SMK=ON` and set `smk_table_file` in the input template. Use a new campaign directory when changing the table. The fourth MATLAB output loads three sparse matrices with the same dimensions and row ordering as dose. It is empty for dose-only runs. Requesting only the first three outputs skips the extra I/O.

```matlab
[Dij, meta, columns, smk] = read_maigo_dij(folder, 'xyz');
% smk.Ad, smk.AdStar, smk.An in Gy^2 per incident primary
```

### Native Output Directory Layout

- `grid.json`: CT grid dimensions, spacing, physical origin, and units.
- `columns.csv`: Spot identity, energy, beam coordinates, RNG seed, history count, nonzero count, and truncation statistics.
- `column_XXXXXX/dose.bin`: Little-endian binary stream:
  - 8-byte magic `MDIJCOL1`
  - `uint64` voxel count, `uint64` incident history count, `uint64` nonzero count
  - Repeated `(uint32 row, float32 dose)` sparse records.
- Optional `column_XXXXXX/smk.bin` has one little-endian float32 triplet (Ad, AdStar, An) per retained `dose.bin` record, in identical order, without a separate header or indices. Empty columns have a zero-byte sidecar. The `smk` object in `grid.json` describes the layout. Combined binary size is `32 + 20 * nnz` bytes per column, compared with `32 + 8 * nnz` for dose alone.
- `COMPLETE`: Marker written only after all columns succeed.

---

## Patient-Frame Collimator Interface (`MAIGO_BEAM_FRAME_V1`)

Setting `minibeam_frame_file` in a field YAML enables a rigid rotated copper/air beamline frame in fixed CT coordinates (mm):

```text
MAIGO_BEAM_FRAME_V1
origin_x origin_y origin_z
ux uy uz
vx vy vz
wx wy wz
copper_centre_local_z
```

- `(ux, vx, wx)` must form a right-handed orthonormal basis in physical CT coordinates.
- Local `z = 0` is the handoff plane upstream of patient tissue and downstream of the copper exit.
- `minibeam_slit_offset_mm` translates the framed collimator cylinder along the rotated local slit-period axis.
- Primaries and copper-generated secondaries are transported inside the beamline frame and transformed back to the fixed CT lattice before patient transport (the CT grid is never rotated).

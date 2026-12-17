#!/usr/bin/env bash
set -euo pipefail

# MYGO Offline Physics Asset Extraction Driver
# Builds native Geant4 tools and OpenTOPAS extension profiles, then runs the
# full offline extraction and validation pipeline into an isolated staging root.

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)

usage() {
  cat <<'USAGE'
Usage:
  bash extensions/extract_all.sh [options]

Required (via flags or environment variables):
  --geant4-dir DIR          Geant4 11.3.2 CMake dir containing Geant4Config.cmake
                            (or env MYGO_G4_CMAKE)
  --topas-source DIR        OpenTOPAS 4.2.3 source tree (or env MYGO_TOPAS_SOURCE)
                            Required unless TOPAS build stages are skipped.

Optional paths & environment:
  --topas-prefix DIR        CMAKE_PREFIX_PATH for TOPAS deps (or env MYGO_TOPAS_PREFIX)
  --topas-use-qt ON|OFF     Enable Qt in TOPAS builds (default: ON)
  --geant4-env FILE         Shell script to source for Geant4 runtime (e.g. geant4.sh)
  --topas-env FILE          Shell script to source for TOPAS runtime (e.g. env_topas.sh)
  --work-dir DIR            Working/build/staging root (default: extensions/work)
  --stage-dir DIR           Candidate output root (default: <work-dir>/packages-candidate)
  --jobs N                  Parallel compile jobs (default: 4)
  --workers N               Parallel extraction workers (default: 4)
  --use-system-python       Use current python3 instead of creating <work-dir>/venv

Optional external inputs (enable additional stages):
  --schneider-dicom-dir DIR 25-section Schneider calibration DICOM dir
                            (enables: schneider_rates, elastic, nuclear_proton)
  --cu-nuclear-package FILE Carbon Cu nuclear CINPKG04 for copper_ion_transport
                            (default: data/beamline/cu_final_states_carbon.bin if present)
  --delta-reference FILE    Reference water stopping CSV for tables stage
                            (default: data/medium/stopping_water_carbon.csv if present)
  --primary-raw-dir DIR     Pinned carbon production raw recordings (enables nuclear_carbon_secondary)
  --v2-campaign-dir DIR     Audited secondary + low-E fill campaign (enables nuclear_carbon_secondary)
  --proton-elastic-work DIR Proton elastic/recoil/water campaign dir (enables proton_assemble)
  --proton-histories N      Histories per job for nuclear_proton stage (default: 20000)
  --elastic-samples N       Samples per node for elastic/tables stages (default: 512)

Execution control:
  --only LIST               Comma-separated list of stages to run
  --skip LIST               Comma-separated list of stages to skip
  --force                   Re-run stages even if <work-dir>/stamps/<stage>.done exists
  --dry-run                 Print commands and stage plan without executing
  --list-stages             List all available stages and exit
  -h, --help                Show this help message
USAGE
}

ALL_STAGES=(
  venv
  build_native
  build_topas
  stage
  unified_em
  urban
  air_ionization
  tables
  copper_ion_transport
  beamline_em
  schneider_rates
  elastic
  nuclear_proton
  nuclear_carbon_secondary
  proton_assemble
)

list_stages() {
  cat <<'STAGES'
Available extraction stages (in execution order):
  1. venv                      Create Python venv & install extensions/requirements.txt
  2. build_native              Build native Geant4 11.3.2 exporters and Urban validator
  3. build_topas               Build 5 isolated OpenTOPAS 4.2.3 extension profiles
  4. stage                     Initialize candidate staging root via prepare_staging.py
  5. unified_em                Extract & pack continuous26 ion EM -> data/medium/em_continuous.bin
  6. urban                     Extract, validate & pack Urban MCS -> data/medium/mcs_urban.bin + data/beamline/mcs_urban_air.bin
  7. air_ionization            Extract upstream air proton ionization rates
  8. tables                    Extract water/air/copper stopping, rates & elastic tables (needs --delta-reference)
  9. copper_ion_transport      Extract & validate 324-species Cu fragment Urban & elastic (needs --cu-nuclear-package)
 10. beamline_em               Build & extract BLEM0001 unrestricted Cu/air EM -> data/beamline/em_unrestricted.bin
 11. schneider_rates           Dump 15 Schneider nuclear inelastic cross-section tables (needs --schneider-dicom-dir)
 12. elastic                   Extract & verify all-ion elastic + recoil stopping (needs --schneider-dicom-dir)
 13. nuclear_proton            Extract & compile proton Schneider nuclear package (needs --schneider-dicom-dir)
 14. nuclear_carbon_secondary  Compile pinned v2.1 carbon/secondary nuclear packages (needs --primary-raw-dir & --v2-campaign-dir)
 15. proton_assemble           Assemble proton elastic/recoil/water bank (needs --proton-elastic-work)
STAGES
}

# Defaults
GEANT4_DIR="${MYGO_G4_CMAKE:-}"
TOPAS_SOURCE="${MYGO_TOPAS_SOURCE:-}"
TOPAS_PREFIX="${MYGO_TOPAS_PREFIX:-}"
TOPAS_USE_QT="ON"
GEANT4_ENV=""
TOPAS_ENV=""
WORK_DIR="$REPO_ROOT/extensions/work"
STAGE_DIR=""
JOBS=4
WORKERS=4
USE_SYSTEM_PYTHON=0
SCHNEIDER_DICOM_DIR="${MAIGO_SCHNEIDER_DICOM_DIR:-}"
CU_NUCLEAR_PACKAGE=""
DELTA_REFERENCE=""
PRIMARY_RAW_DIR="${MAIGO_PRIMARY_CAMPAIGN_ROOT:-}"
V2_CAMPAIGN_DIR="${MAIGO_V2_CAMPAIGN_ROOT:-}"
PROTON_ELASTIC_WORK=""
PROTON_HISTORIES=20000
ELASTIC_SAMPLES=512
ONLY_LIST=""
SKIP_LIST=""
FORCE=0
DRY_RUN=0

while (($#)); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --list-stages) list_stages; exit 0 ;;
    --use-system-python) USE_SYSTEM_PYTHON=1; shift ;;
    --force) FORCE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --geant4-dir|--topas-source|--topas-prefix|--topas-use-qt|--geant4-env|--topas-env|\
    --work-dir|--stage-dir|--jobs|--workers|--schneider-dicom-dir|--cu-nuclear-package|\
    --delta-reference|--primary-raw-dir|--v2-campaign-dir|--proton-elastic-work|\
    --proton-histories|--elastic-samples|--only|--skip)
      (($# >= 2)) || { echo "ERROR: $1 requires a value" >&2; exit 2; }
      case "$1" in
        --geant4-dir) GEANT4_DIR="$2" ;;
        --topas-source) TOPAS_SOURCE="$2" ;;
        --topas-prefix) TOPAS_PREFIX="$2" ;;
        --topas-use-qt) TOPAS_USE_QT="$2" ;;
        --geant4-env) GEANT4_ENV="$2" ;;
        --topas-env) TOPAS_ENV="$2" ;;
        --work-dir) WORK_DIR="$2" ;;
        --stage-dir) STAGE_DIR="$2" ;;
        --jobs) JOBS="$2" ;;
        --workers) WORKERS="$2" ;;
        --schneider-dicom-dir) SCHNEIDER_DICOM_DIR="$2" ;;
        --cu-nuclear-package) CU_NUCLEAR_PACKAGE="$2" ;;
        --delta-reference) DELTA_REFERENCE="$2" ;;
        --primary-raw-dir) PRIMARY_RAW_DIR="$2" ;;
        --v2-campaign-dir) V2_CAMPAIGN_DIR="$2" ;;
        --proton-elastic-work) PROTON_ELASTIC_WORK="$2" ;;
        --proton-histories) PROTON_HISTORIES="$2" ;;
        --elastic-samples) ELASTIC_SAMPLES="$2" ;;
        --only) ONLY_LIST="$2" ;;
        --skip) SKIP_LIST="$2" ;;
      esac
      shift 2 ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: --jobs must be a positive integer" >&2; exit 2; }
[[ "$WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: --workers must be a positive integer" >&2; exit 2; }

if [[ -z "$STAGE_DIR" ]]; then
  STAGE_DIR="$WORK_DIR/packages-candidate"
fi
if [[ -z "$CU_NUCLEAR_PACKAGE" && -f "$REPO_ROOT/data/beamline/cu_final_states_carbon.bin" ]]; then
  CU_NUCLEAR_PACKAGE="$REPO_ROOT/data/beamline/cu_final_states_carbon.bin"
fi
if [[ -z "$DELTA_REFERENCE" && -f "$REPO_ROOT/data/medium/stopping_water_carbon.csv" ]]; then
  DELTA_REFERENCE="$REPO_ROOT/data/medium/stopping_water_carbon.csv"
fi

# Validate stage names in --only / --skip
is_valid_stage() {
  local name="$1" s
  for s in "${ALL_STAGES[@]}"; do
    [[ "$s" == "$name" ]] && return 0
  done
  return 1
}

in_csv() {
  local needle="$1" list="$2" item
  IFS=',' read -ra items <<< "$list"
  for item in "${items[@]}"; do
    [[ "$item" == "$needle" ]] && return 0
  done
  return 1
}

if [[ -n "$ONLY_LIST" ]]; then
  IFS=',' read -ra _check <<< "$ONLY_LIST"
  for _s in "${_check[@]}"; do
    is_valid_stage "$_s" || { echo "ERROR: Unknown stage in --only: $_s" >&2; exit 2; }
  done
fi
if [[ -n "$SKIP_LIST" ]]; then
  IFS=',' read -ra _check <<< "$SKIP_LIST"
  for _s in "${_check[@]}"; do
    is_valid_stage "$_s" || { echo "ERROR: Unknown stage in --skip: $_s" >&2; exit 2; }
  done
fi

should_run() {
  local st="$1"
  if [[ -n "$ONLY_LIST" ]] && ! in_csv "$st" "$ONLY_LIST"; then
    return 1
  fi
  if [[ -n "$SKIP_LIST" ]] && in_csv "$st" "$SKIP_LIST"; then
    return 1
  fi
  return 0
}

explicitly_requested() {
  local st="$1"
  [[ -n "$ONLY_LIST" ]] && in_csv "$st" "$ONLY_LIST"
}

run_cmd() {
  printf '  $'
  printf ' %q' "$@"
  printf '\n'
  if (( !DRY_RUN )); then
    "$@"
  fi
}

# Source optional runtime env scripts
if [[ -n "$TOPAS_ENV" ]]; then
  echo "[ENV] Sourcing TOPAS env: $TOPAS_ENV"
  if (( !DRY_RUN )); then
    set +u
    # shellcheck disable=SC1090
    source "$TOPAS_ENV"
    set -u
  fi
fi
if [[ -n "$GEANT4_ENV" ]]; then
  echo "[ENV] Sourcing Geant4 env: $GEANT4_ENV"
  if (( !DRY_RUN )); then
    set +u
    # shellcheck disable=SC1090
    source "$GEANT4_ENV"
    set -u
  fi
fi

STAMP_DIR="$WORK_DIR/stamps"
NATIVE_BUILD="$WORK_DIR/build/native"
NUCLEAR_TOPAS="$WORK_DIR/build/nuclear-copper/topas"
EM_TOPAS="$WORK_DIR/build/unified-em/topas"
ELASTIC_CARBON_TOPAS="$WORK_DIR/build/elastic-carbon/topas"
RECOIL_CARBON_TOPAS="$WORK_DIR/build/recoil-carbon/topas"
PYTHON_BIN="python3"
if (( !USE_SYSTEM_PYTHON )); then
  PYTHON_BIN="$WORK_DIR/venv/bin/python"
fi

if (( !DRY_RUN )); then
  mkdir -p "$WORK_DIR" "$STAMP_DIR"
fi

begin_stage() {
  local st="$1"
  if ! should_run "$st"; then
    return 1
  fi
  if (( !FORCE && !DRY_RUN )) && [[ -f "$STAMP_DIR/$st.done" ]]; then
    echo "[DONE] $st (cached: $STAMP_DIR/$st.done; use --force to re-run)"
    return 1
  fi
  echo ""
  echo "================================================================"
  echo "[STAGE] $st ($(date -Iseconds))"
  echo "================================================================"
  return 0
}

mark_done() {
  local st="$1"
  if (( !DRY_RUN )); then
    date -Iseconds > "$STAMP_DIR/$st.done"
  fi
  echo "[OK] $st completed"
}

skip_optional() {
  local st="$1" reason="$2"
  if explicitly_requested "$st"; then
    echo "ERROR: Stage '$st' was explicitly requested via --only, but cannot run: $reason" >&2
    exit 2
  fi
  echo "[SKIP] $st ($reason)"
}

require_var() {
  local name="$1" val="$2" hint="$3"
  if [[ -z "$val" ]]; then
    echo "ERROR: Missing required input $name ($hint)" >&2
    exit 2
  fi
}

echo "MYGO Offline Physics Extraction Pipeline"
echo "  Repo root : $REPO_ROOT"
echo "  Work dir  : $WORK_DIR"
echo "  Stage dir : $STAGE_DIR"
echo "  Dry run   : $DRY_RUN"

# 1. venv
if begin_stage venv; then
  if (( USE_SYSTEM_PYTHON )); then
    echo "  Using system python3 (--use-system-python)"
  else
    run_cmd python3 -m venv "$WORK_DIR/venv"
    run_cmd "$PYTHON_BIN" -m pip install --upgrade pip
    run_cmd "$PYTHON_BIN" -m pip install -r "$REPO_ROOT/extensions/requirements.txt"
  fi
  mark_done venv
fi

# 2. build_native
if begin_stage build_native; then
  require_var "--geant4-dir" "$GEANT4_DIR" "set --geant4-dir or MYGO_G4_CMAKE"
  run_cmd bash "$REPO_ROOT/extensions/build_native.sh" \
    --build-dir "$NATIVE_BUILD" \
    --geant4-dir "$GEANT4_DIR" \
    --jobs "$JOBS"
  mark_done build_native
fi

# 3. build_topas
if begin_stage build_topas; then
  require_var "--topas-source" "$TOPAS_SOURCE" "set --topas-source or MYGO_TOPAS_SOURCE"
  for profile in nuclear-copper unified-em elastic-carbon recoil-carbon elastic-proton; do
    cmd=(
      bash "$REPO_ROOT/extensions/build_topas_extensions.sh"
      --topas-source "$TOPAS_SOURCE"
      --build-dir "$WORK_DIR/build/$profile"
      --profile "$profile"
      --topas-use-qt "$TOPAS_USE_QT"
      --jobs "$JOBS"
    )
    [[ -n "$GEANT4_DIR" ]] && cmd+=(--geant4-dir "$GEANT4_DIR")
    [[ -n "$TOPAS_PREFIX" ]] && cmd+=(--cmake-prefix "$TOPAS_PREFIX")
    run_cmd "${cmd[@]}"
  done
  mark_done build_topas
fi

# 4. stage
if begin_stage stage; then
  if (( !DRY_RUN )) && [[ -d "$STAGE_DIR" ]]; then
    echo "  Staging dir already exists: $STAGE_DIR (ensuring subdirectories)"
    mkdir -p "$STAGE_DIR/data/materials" "$STAGE_DIR/data/medium" "$STAGE_DIR/data/beamline"
  else
    run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/prepare_staging.py" --out "$STAGE_DIR"
  fi
  mark_done stage
fi

# 5. unified_em
if begin_stage unified_em; then
  EM_RAW="$WORK_DIR/ion-em-raw"
  EM_PACKED="$WORK_DIR/continuous26-packed"
  run_cmd rm -rf "$EM_RAW" "$EM_PACKED"
  run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/unified_em/prepare.py" --output "$EM_RAW"
  run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/unified_em/run_extract.py" \
    --campaign "$EM_RAW" --topas "$EM_TOPAS"
  run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/unified_em/compile_unified_em_package.py" \
    "$EM_RAW" "$WORK_DIR/ion-em-native.bin"
  run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/unified_em/synthesize_analytic_density.py" extract \
    --source "$WORK_DIR/ion-em-native.bin" \
    --output "$STAGE_DIR/data/em/ions/composition_bases.npz" --lossless
  run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/unified_em/build_continuous_density.py" \
    --bases "$STAGE_DIR/data/em/ions/composition_bases.npz" \
    --sections "$REPO_ROOT/extensions/reference/schneider_sections.metadata.json" \
    --helper "$NATIVE_BUILD/material_metadata" \
    --output "$EM_PACKED"
  run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/unified_em/verify_unified_em_data.py" \
    "$EM_PACKED/continuous26.bin"
  run_cmd cp "$EM_PACKED/continuous26.bin" "$STAGE_DIR/data/medium/em_continuous.bin"
  mark_done unified_em
fi

# 6. urban
if begin_stage urban; then
  for medium in ct copper air; do
    run_cmd rm -rf "$WORK_DIR/urban-$medium" "$WORK_DIR/urban-$medium-packed"
    run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/urban/run_campaign.py" \
      --binary "$NATIVE_BUILD/extract_${medium}_urban" \
      --out "$WORK_DIR/urban-$medium" \
      --medium "$medium" \
      --workers "$WORKERS"
  done
  run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/urban/pack_reference.py" \
    "$WORK_DIR/urban-ct" "$WORK_DIR/urban-ct-packed" --edges "$WORK_DIR/urban-ct"
  run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/urban/pack_reference.py" \
    "$WORK_DIR/urban-copper" "$WORK_DIR/urban-copper-packed" \
    --edges "$WORK_DIR/urban-copper" --materials G4_Cu
  run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/urban/pack_reference.py" \
    "$WORK_DIR/urban-air" "$WORK_DIR/urban-air-packed" \
    --edges "$WORK_DIR/urban-air" --materials G4_AIR --species-count 2
  for medium in ct copper air; do
    pdir="$WORK_DIR/urban-$medium-packed"
    run_cmd "$NATIVE_BUILD/validate_urban" \
      "$pdir/urban_mcs_candidate.bin" "$pdir/probes.bin" "$pdir/mfp_probes.bin"
  done
  run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/urban/merge_packages.py" \
    --ct "$WORK_DIR/urban-ct-packed/urban_mcs_candidate.bin" \
    --copper "$WORK_DIR/urban-copper-packed/urban_mcs_candidate.bin" \
    --output "$STAGE_DIR/data/medium/mcs_urban.bin"
  run_cmd cp "$WORK_DIR/urban-air-packed/urban_mcs_candidate.bin" \
    "$STAGE_DIR/data/beamline/mcs_urban_air.bin"
  mark_done urban
fi

# 7. air_ionization
if begin_stage air_ionization; then
  run_cmd rm -rf "$WORK_DIR/air-ionization"
  run_cmd "$NATIVE_BUILD/extract_air_ionization" "$WORK_DIR/air-ionization" 1 1 32769
  run_cmd cp "$WORK_DIR/air-ionization/air_ionization_rate.csv" \
    "$STAGE_DIR/data/ionization/air/proton_rate.csv"
  mark_done air_ionization
fi

# 8. tables
if begin_stage tables; then
  if [[ -z "$DELTA_REFERENCE" ]]; then
    skip_optional tables "no --delta-reference CSV found"
  else
    run_cmd rm -rf "$WORK_DIR/material-tables"
    run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/tables/prepare.py" \
      --out "$WORK_DIR/material-tables" \
      --topas "$NUCLEAR_TOPAS" \
      --samples-per-node "$ELASTIC_SAMPLES"
    run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/tables/compile.py" \
      --campaign "$WORK_DIR/material-tables" \
      --output-root "$STAGE_DIR" \
      --delta-reference "$DELTA_REFERENCE"
    mark_done tables
  fi
fi

# 9. copper_ion_transport
if begin_stage copper_ion_transport; then
  if [[ -z "$CU_NUCLEAR_PACKAGE" ]]; then
    skip_optional copper_ion_transport "no --cu-nuclear-package provided and data/beamline/cu_final_states_carbon.bin not found"
  else
    require_var "--geant4-dir" "$GEANT4_DIR" "set --geant4-dir or MYGO_G4_CMAKE"
    URBAN_SRC="$STAGE_DIR/data/medium/mcs_urban.bin"
    if (( !DRY_RUN )) && [[ ! -f "$URBAN_SRC" && -f "$REPO_ROOT/data/medium/mcs_urban.bin" ]]; then
      URBAN_SRC="$REPO_ROOT/data/medium/mcs_urban.bin"
    fi
    CU_OUT="$WORK_DIR/copper-ion-candidate"
    run_cmd rm -rf "$CU_OUT"
    run_cmd bash "$REPO_ROOT/extensions/copper_ion_transport/build_extract.sh" \
      --geant4-dir "$GEANT4_DIR" \
      --build-dir "$WORK_DIR/build/copper_ion_transport" \
      --urban-package "$URBAN_SRC" \
      --nuclear-package "$CU_NUCLEAR_PACKAGE" \
      --output-dir "$CU_OUT" \
      --jobs "$JOBS"
    run_cmd cp "$CU_OUT/copper_fragments.bin" "$STAGE_DIR/data/beamline/mcs_urban_cu_fragments.bin"
    run_cmd cp "$CU_OUT/fragments.csv" "$STAGE_DIR/data/beamline/cu_elastic_fragments.csv"
    mark_done copper_ion_transport
  fi
fi

# 10. beamline_em
if begin_stage beamline_em; then
  CU_URBAN="$STAGE_DIR/data/beamline/mcs_urban_cu_fragments.bin"
  if (( !DRY_RUN )) && [[ ! -f "$CU_URBAN" && -f "$REPO_ROOT/data/beamline/mcs_urban_cu_fragments.bin" ]]; then
    CU_URBAN="$REPO_ROOT/data/beamline/mcs_urban_cu_fragments.bin"
  fi
  if (( !DRY_RUN )) && [[ ! -f "$CU_URBAN" ]]; then
    skip_optional beamline_em "missing mcs_urban_cu_fragments.bin (run copper_ion_transport first)"
  else
    require_var "--geant4-dir" "$GEANT4_DIR" "set --geant4-dir or MYGO_G4_CMAKE"
    BLEM_BUILD="$WORK_DIR/build/beamline_em"
    SPECIES_TXT="$WORK_DIR/beamline_species.txt"
    run_cmd cmake -S "$REPO_ROOT/extensions/beamline_em" -B "$BLEM_BUILD" \
      -DGeant4_DIR="$GEANT4_DIR"
    run_cmd cmake --build "$BLEM_BUILD" --parallel "$JOBS"
    if (( DRY_RUN )); then
      echo "  $ $PYTHON_BIN -c '<extract (Z, A) species from $CU_URBAN -> $SPECIES_TXT>'"
    else
      "$PYTHON_BIN" - "$CU_URBAN" "$SPECIES_TXT" <<'PY'
from pathlib import Path
import struct, sys

blob = Path(sys.argv[1]).read_bytes()
magic, version, nm, ns, nn, nf, ng, validated = struct.unpack_from('<8s7I', blob)
assert magic == b'URBANV22' and version == 2 and validated == 1, 'Invalid URBANV22 package'
ions = [struct.unpack_from('<II', blob, 36 + nm * 20 + i * 12) for i in range(ns)]
Path(sys.argv[2]).write_text(''.join(f'{z} {a}\n' for z, a in ions), encoding='utf-8')
print(f'Wrote {len(ions)} species to {sys.argv[2]}')
PY
    fi
    run_cmd "$BLEM_BUILD/extract" "$SPECIES_TXT" \
      "$STAGE_DIR/data/beamline/em_unrestricted.bin" \
      "$WORK_DIR/em_unrestricted_heldout.csv" 8193
    mark_done beamline_em
  fi
fi

# 11. schneider_rates
if begin_stage schneider_rates; then
  if [[ -z "$SCHNEIDER_DICOM_DIR" ]]; then
    skip_optional schneider_rates "requires --schneider-dicom-dir"
  else
    RATES_ROOT="$WORK_DIR/rates"
    run_cmd mkdir -p "$RATES_ROOT"
    if (( DRY_RUN )); then
      echo "  $ TOPAS_BINARY=$NUCLEAR_TOPAS MAIGO_SCHNEIDER_DICOM_DIR=$SCHNEIDER_DICOM_DIR MAIGO_RATE_CAMPAIGN_ROOT=$RATES_ROOT $PYTHON_BIN $REPO_ROOT/extensions/tools/schneider/xs_dump_v2_1.py"
      echo "  $ for param in $RATES_ROOT/*_param.txt; do $NUCLEAR_TOPAS \"\$param\"; done"
    else
      TOPAS_BINARY="$NUCLEAR_TOPAS" \
      MAIGO_SCHNEIDER_DICOM_DIR="$SCHNEIDER_DICOM_DIR" \
      MAIGO_RATE_CAMPAIGN_ROOT="$RATES_ROOT" \
        "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/schneider/xs_dump_v2_1.py"
      shopt -s nullglob
      params=("$RATES_ROOT"/*_param.txt "$RATES_ROOT"/*/*_param.txt)
      shopt -u nullglob
      (( ${#params[@]} > 0 )) || { echo "ERROR: No *_param.txt generated under $RATES_ROOT" >&2; exit 1; }
      for param in "${params[@]}"; do
        echo "  Running rate dump: $(basename "$param")"
        "$NUCLEAR_TOPAS" "$param"
      done
    fi
    mark_done schneider_rates
  fi
fi

# 12. elastic
if begin_stage elastic; then
  if [[ -z "$SCHNEIDER_DICOM_DIR" ]]; then
    skip_optional elastic "requires --schneider-dicom-dir"
  else
    EL_DIR="$WORK_DIR/elastic-carbon"
    RC_DIR="$WORK_DIR/recoil-carbon"
    run_cmd rm -rf "$EL_DIR" "$RC_DIR"
    run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/general_ion_elastic/prepare_campaign.py" \
      --hu-file "$REPO_ROOT/extensions/reference/hu_to_material.txt" \
      --dicom-dir "$SCHNEIDER_DICOM_DIR" \
      --output "$EL_DIR" \
      --samples "$ELASTIC_SAMPLES"
    run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/general_ion_elastic/run_campaign.py" \
      --campaign "$EL_DIR" --topas "$ELASTIC_CARBON_TOPAS"
    run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/general_ion_elastic/compile_all_ion_elastic.py" \
      "$EL_DIR" "$STAGE_DIR/data/medium/nuclear_elastic_all_ion.bin"

    run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/general_ion_elastic/prepare_campaign.py" \
      --hu-file "$REPO_ROOT/extensions/reference/hu_to_material.txt" \
      --dicom-dir "$SCHNEIDER_DICOM_DIR" \
      --output "$RC_DIR" \
      --samples "$ELASTIC_SAMPLES" \
      --recoil-only
    run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/general_ion_elastic/run_campaign.py" \
      --campaign "$RC_DIR" --topas "$RECOIL_CARBON_TOPAS"
    run_cmd cp "$RC_DIR/raw/recoil_stopping.bin" \
      "$STAGE_DIR/data/medium/recoil_stopping_total_carbon.bin"
    run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/general_ion_elastic/verify_all_ion_elastic.py" \
      --data "$STAGE_DIR/data"
    mark_done elastic
  fi
fi

# 13. nuclear_proton
if begin_stage nuclear_proton; then
  RATE_JSON="$WORK_DIR/rates/raw/proton_dump.json"
  if [[ -z "$SCHNEIDER_DICOM_DIR" ]] && (( !DRY_RUN )) && [[ ! -f "$RATE_JSON" ]]; then
    skip_optional nuclear_proton "requires schneider_rates (--schneider-dicom-dir)"
  else
    P_RAW="$WORK_DIR/proton-primary"
    run_cmd rm -rf "$P_RAW"
    run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/primary_source/campaign.py" prepare \
      --root "$P_RAW" --histories "$PROTON_HISTORIES"
    run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/primary_source/campaign.py" run \
      --root "$P_RAW" --topas "$NUCLEAR_TOPAS" --workers "$WORKERS"
    run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/primary_source/compile.py" \
      --campaign "$P_RAW" \
      --rate-json "$RATE_JSON" \
      --output "$STAGE_DIR/data/nuclear/schneider/proton"
    run_cmd cp "$STAGE_DIR/data/nuclear/schneider/proton/final_states.bin" \
      "$STAGE_DIR/data/medium/nuclear_final_states_proton.bin"
    run_cmd cp "$STAGE_DIR/data/nuclear/schneider/proton/inelastic_rates.bin" \
      "$STAGE_DIR/data/medium/nuclear_inelastic_rates_proton.bin"
    mark_done nuclear_proton
  fi
fi

# 14. nuclear_carbon_secondary
if begin_stage nuclear_carbon_secondary; then
  if [[ -z "$PRIMARY_RAW_DIR" || -z "$V2_CAMPAIGN_DIR" ]]; then
    skip_optional nuclear_carbon_secondary "requires --primary-raw-dir and --v2-campaign-dir"
  else
    if (( DRY_RUN )); then
      echo "  $ MAIGO_PRIMARY_CAMPAIGN_ROOT=$PRIMARY_RAW_DIR MAIGO_V2_CAMPAIGN_ROOT=$V2_CAMPAIGN_DIR MAIGO_RATE_DUMP_ROOT=$WORK_DIR/rates/raw MAIGO_ASSET_OUTPUT_ROOT=$STAGE_DIR $PYTHON_BIN extensions/tools/schneider/compile_{primary_package,v2_package,primary_rates,rates}_v2_1.py"
    else
      export MAIGO_PRIMARY_CAMPAIGN_ROOT="$PRIMARY_RAW_DIR"
      export MAIGO_V2_CAMPAIGN_ROOT="$V2_CAMPAIGN_DIR"
      export MAIGO_RATE_DUMP_ROOT="$WORK_DIR/rates/raw"
      export MAIGO_ASSET_OUTPUT_ROOT="$STAGE_DIR"
      "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/schneider/compile_primary_package_v2_1.py"
      "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/schneider/compile_v2_package.py"
      "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/schneider/compile_primary_rates_v2_1.py"
      "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/schneider/compile_rates_v2_1.py"
    fi
    # compile_primary_package_v2_1.py, compile_primary_rates_v2_1.py, and
    # compile_rates_v2_1.py write directly into $STAGE_DIR/data/medium/;
    # copy the secondary final-state package from its staging subdir.
    run_cmd cp "$STAGE_DIR/data/nuclear/schneider/secondary/final_states.bin" \
      "$STAGE_DIR/data/medium/nuclear_final_states_secondary.bin"
    mark_done nuclear_carbon_secondary
  fi
fi

# 15. proton_assemble
if begin_stage proton_assemble; then
  if [[ -z "$PROTON_ELASTIC_WORK" ]]; then
    skip_optional proton_assemble "requires --proton-elastic-work"
  else
    run_cmd "$PYTHON_BIN" "$REPO_ROOT/extensions/tools/primary_source/assemble.py" \
      --reference-bank "$STAGE_DIR/data/medium/nuclear_elastic_all_ion.bin" \
      --work "$PROTON_ELASTIC_WORK" \
      --output "$STAGE_DIR"
    mark_done proton_assemble
  fi
fi

echo ""
echo "================================================================"
echo "Pipeline finished. Staged runtime assets under: $STAGE_DIR/data/"
echo "================================================================"
if (( !DRY_RUN )) && [[ -d "$STAGE_DIR/data" ]]; then
  find "$STAGE_DIR/data/materials" "$STAGE_DIR/data/medium" "$STAGE_DIR/data/beamline" \
    -maxdepth 2 -type f 2>/dev/null | sort || true
fi

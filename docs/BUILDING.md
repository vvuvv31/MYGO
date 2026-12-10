# Building and Installing MYGO

MYGO is a C++20 / SYCL GPU Monte Carlo engine compiled ahead-of-time (AOT) with Intel oneAPI `icpx`. It supports both **NVIDIA CUDA GPUs** and **Intel Arc GPUs** from a single codebase.

> **Note:** PTX-only (CUDA) and SPIR-V/JIT-only (Intel GPU) builds are not supported. You must specify your target GPU architecture at CMake configure time for these oneAPI builds. The [experimental Apple GPU build](#7-experimental-apple-gpu-adaptivecppmetal) uses a separate toolchain.

---

## Table of Contents

- [1. Clone the Repository](#1-clone-the-repository)
- [2. NVIDIA GPU Setup (CUDA Backend)](#2-nvidia-gpu-setup-cuda-backend)
- [3. Intel Arc GPU Setup (Level Zero Backend)](#3-intel-arc-gpu-setup-level-zero-backend)
- [4. CMake Build Options](#4-cmake-build-options)
- [5. Download Physics Assets](#5-download-physics-assets)
- [6. Runtime Environment Checklist](#6-runtime-environment-checklist)
- [7. Experimental Apple GPU](#7-experimental-apple-gpu-adaptivecppmetal)

---

## 1. Clone the Repository

```bash
git clone https://github.com/vvuvv31/MYGO.git
cd MYGO
export MYGO_ROOT="$PWD"
```

---

## 2. NVIDIA GPU Setup (CUDA Backend)

### 2.1 System Dependencies and CUDA Toolkit

```bash
sudo apt update
sudo apt install -y build-essential git cmake ninja-build python3 python3-venv \
  libhwloc-dev libzstd-dev libz-dev curl ca-certificates
```

Install an NVIDIA driver compatible with your GPU and the [NVIDIA CUDA Toolkit](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html).

Alternatively, you can install CUDA via Conda:

```bash
conda create -n mygo python=3.11 -y
conda activate mygo
conda install -c nvidia/label/cuda-12.6.0 cuda
```

### 2.2 Install Intel oneAPI and Build the CUDA Adapter

Install the [Intel oneAPI Base Toolkit](https://www.intel.com/content/www/us/en/developer/tools/oneapi/oneapi-toolkit-download.html).

Then build the Unified Runtime CUDA adapter (`ur_adapter_cuda`) so `icpx` can execute SYCL kernels on NVIDIA GPUs:

```bash
export CUDA_ROOT=/usr/local/cuda-12.6  # Use "$CONDA_PREFIX" if installed via Conda
export SYCL_WORKSPACE="$HOME/sycl_workspace"
mkdir -p "$SYCL_WORKSPACE"
cd "$SYCL_WORKSPACE"

git clone --depth 1 --branch v7.1.1 \
  https://github.com/intel/llvm.git \
  "$SYCL_WORKSPACE/llvm-7.1.1"

CC=/usr/bin/gcc CXX=/usr/bin/g++ \
cmake \
  -S "$SYCL_WORKSPACE/llvm-7.1.1/unified-runtime" \
  -B "$SYCL_WORKSPACE/ur-build-7.1.1" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DUR_BUILD_ADAPTER_CUDA=ON \
  -DCUDAToolkit_ROOT="$CUDA_ROOT" \
  -DUR_USE_EXTERNAL_UMF=ON \
  -Dumf_DIR="$HOME/intel/oneapi/umf/1.1/lib/cmake/umf" \
  -DUR_BUILD_TESTS=OFF \
  -DUR_BUILD_EXAMPLES=OFF \
  -DUR_BUILD_TOOLS=OFF \
  -DUR_ENABLE_SANITIZER=OFF

cmake --build "$SYCL_WORKSPACE/ur-build-7.1.1" \
  --target ur_adapter_cuda -j 16
```

Activate the environment and verify that your NVIDIA GPU is visible to SYCL:

```bash
source "$HOME/intel/oneapi/setvars.sh"
export CXX="$(command -v icpx)"
export UR_ADAPTERS_SEARCH_PATH="$SYCL_WORKSPACE/ur-build-7.1.1/lib"
export CUDA_DISABLE_PTX_JIT=1
unset SYCL_DEVICE_FILTER UR_ADAPTERS_FORCE_LOAD

ONEAPI_DEVICE_SELECTOR=cuda:gpu sycl-ls
```

`sycl-ls` must list an NVIDIA CUDA GPU before proceeding. A preinstalled `icpx` may also be used if its CUDA backend is already available; having `icpx` on `PATH` alone does not guarantee CUDA support.

### 2.3 Compile for NVIDIA GPU

Set `-DCARBON_CUDA_ARCH` to match your target GPU (for example, `sm_75` for RTX 2080 Ti, `sm_86` for RTX A6000, `sm_89` for RTX 4090 / L4):

```bash
cd "$MYGO_ROOT"
export CUDA_DISABLE_PTX_JIT=1

cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_CXX_FLAGS="--cuda-path=$CUDA_ROOT" \
  -DCARBON_CUDA_ARCH=sm_75

cmake --build build --target mygo -j 4
build/mygo --help
```

---

## 3. Intel Arc GPU Setup (Level Zero Backend)

### 3.1 Install Dependencies

Install the [Intel oneAPI Base Toolkit](https://www.intel.com/content/www/us/en/developer/tools/oneapi/oneapi-toolkit-download.html) along with the Intel GPU compute runtime and `ocloc` AOT compiler.

### 3.2 Compile for Intel Arc GPU

Set `-DCARBON_INTEL_GPU_ARCH` to the `ocloc` device identifier for your GPU (for example, `bmg-g21` for Arc B580):

```bash
cd "$MYGO_ROOT"
source /opt/intel/oneapi/setvars.sh
export SYCL_UR_USE_LEVEL_ZERO_V2=0
export CUDA_DISABLE_PTX_JIT=1

ONEAPI_DEVICE_SELECTOR=level_zero:gpu sycl-ls

cmake -S . -B build-intel -G Ninja \
  -DCMAKE_CXX_COMPILER=icpx \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-fsycl-max-parallel-link-jobs=4" \
  -DCARBON_SYCL_TARGETS=spir64_gen \
  -DCARBON_INTEL_GPU_ARCH=bmg-g21

cmake --build build-intel --target mygo -j 4
build-intel/mygo --help
```

### 3.3 Xe Preemption Timeout (Arc B580 Minibeam Runs)

For long-running minibeam kernels on Arc B580, increase the Xe preemption timeout after each reboot (adjust `card0` to match your GPU):

```bash
ARC_ENGINE=/sys/class/drm/card0/device/tile0/gt0/engines/ccs
echo 10000000 | sudo tee "$ARC_ENGINE/preempt_timeout_us"
```

---

## 4. CMake Build Options

| Option | Default | Description |
|---|---|---|
| `CARBON_SYCL_TARGETS` | `nvptx64-nvidia-cuda` | Target SYCL backend: `nvptx64-nvidia-cuda` or `spir64_gen` |
| `CARBON_CUDA_ARCH` | `sm_75` | Required CUDA AOT architecture (e.g., `sm_75`, `sm_86`, `sm_89`) |
| `CARBON_INTEL_GPU_ARCH` | `""` | Required Intel GPU AOT device when using `spir64_gen` (e.g., `bmg-g21`) |
| `CARBON_ENABLE_PROTON_BROADBEAM` | `ON` | Compile proton broadbeam transport pipeline |
| `CARBON_ENABLE_PROTON_MINIBEAM` | `ON` | Compile proton minibeam transport pipeline |
| `CARBON_ENABLE_CARBON_BROADBEAM` | `ON` | Compile carbon-12 broadbeam transport pipeline |
| `CARBON_ENABLE_CARBON_MINIBEAM` | `ON` | Compile carbon-12 minibeam transport pipeline |
| `CARBON_ENABLE_GENERIC` | `ON` | Compile generic ion transport pipeline |

To speed up compilation during focused development, you can disable unneeded pipelines (at least one pipeline must remain `ON`).

---

## 5. Download Physics Assets

Download and extract the physics asset bundle from the [latest Release](https://github.com/vvuvv31/MYGO/releases/latest):

```bash
export ASSET_DIR="$(dirname "$MYGO_ROOT")/mygo_assets"
export RELEASE_URL=https://github.com/vvuvv31/MYGO/releases/latest/download

mkdir -p "$ASSET_DIR"
curl --fail --location --retry 3 "$RELEASE_URL/mygo_physics_assets.tar.gz" \
  --output "$ASSET_DIR/mygo_physics_assets.tar.gz"
tar -xzf "$ASSET_DIR/mygo_physics_assets.tar.gz" -C "$MYGO_ROOT"
```

The bundle populates `data/` with the physics tables required by all eight release presets and LET scoring. Case inputs (CT volumes, source plans, spot weights) are supplied separately under `inputs/`. See [examples/preset_dependencies.json](../examples/preset_dependencies.json) for the exact per-preset file manifest.

---

## 6. Runtime Environment Checklist

Restore the toolchain environment in each new shell before launching `mygo`.

**NVIDIA CUDA:**

```bash
source "$HOME/intel/oneapi/setvars.sh"
export UR_ADAPTERS_SEARCH_PATH="$HOME/sycl_workspace/ur-build-7.1.1/lib"
export CUDA_DISABLE_PTX_JIT=1
export ONEAPI_DEVICE_SELECTOR=cuda:gpu
```

**Intel Arc:**

```bash
source /opt/intel/oneapi/setvars.sh
export SYCL_UR_USE_LEVEL_ZERO_V2=0
export CUDA_DISABLE_PTX_JIT=1
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
```

## 7. Experimental Apple GPU (AdaptiveCpp/Metal)

This opt-in build requires Apple Silicon, an Xcode SDK with Metal 4, and a
[Metal-enabled AdaptiveCpp installation](https://adaptivecpp.github.io/AdaptiveCpp/install-metal/)
built with `WITH_METAL_BACKEND=ON` and generic SSCP support. Check that
`acpp-info` lists a Metal GPU before building MYGO. The oneAPI builds above
remain the default.

For AdaptiveCpp commit `05bad0537d22c6f4dfc72af60b47ac20ff88df7e` with LLVM
20, apply [the Metal compatibility patch](../tools/adaptivecpp-metal-llvm20.patch)
to the AdaptiveCpp checkout before building it:

```bash
git -C /path/to/AdaptiveCpp apply "$PWD/tools/adaptivecpp-metal-llvm20.patch"
```

The patch lowers unsupported LLVM intrinsics without removing floating-point
checks or fused multiply-adds. It also compiles for the requested work-group
size and avoids the Apple shader optimizer's allocation failure on large
transport kernels. It does not disable AdaptiveCpp's LLVM optimizations.

Start with the proton broadbeam pipeline:

```bash
cmake -S . -B build-metal \
  -DCMAKE_BUILD_TYPE=Release \
  -DAdaptiveCpp_DIR=/path/to/adaptivecpp/lib/cmake/AdaptiveCpp \
  -DMYGO_ADAPTIVECPP_METAL=ON \
  -DCARBON_ENABLE_PROTON_MINIBEAM=OFF \
  -DCARBON_ENABLE_CARBON_BROADBEAM=OFF \
  -DCARBON_ENABLE_CARBON_MINIBEAM=OFF \
  -DCARBON_ENABLE_GENERIC=OFF
cmake --build build-metal --target mygo -j 4

mkdir -p tmp
sed 's/^device: cuda$/device: metal/' examples/proton_water_broadbeam.yaml \
  > tmp/proton_water_broadbeam_metal.yaml
build-metal/mygo --config tmp/proton_water_broadbeam_metal.yaml --histories 128
```

Run from the repository root with the physics assets from section 5. MYGO
requires `device: metal` for this build and does not fall back to the CPU.
The first run can spend several minutes compiling Metal shaders before it
writes any dose files.

Metal uses FP32 for device-side transport mathematics, table views, and
energy accumulation. The host still reads the original table formats, reduces
the energy shards in FP64, and applies the existing quality gates. Expect
numerical differences from oneAPI; before comparing results, check the energy
ledger and queue/lookup audits, then compare dose profiles using the same input
data and histories. This backend is experimental, not a validated replacement
for the oneAPI results.

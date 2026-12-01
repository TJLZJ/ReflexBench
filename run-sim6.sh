#!/usr/bin/env bash
# Experimental compatibility runtime; see SIM6.md for validation boundaries.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source /etc/profile.d/kit-cache.sh
export TMPDIR="$PWD/.tmp"
mkdir -p "$TMPDIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export PXR_WORK_THREAD_LIMIT="$OMP_NUM_THREADS"
export REFLEXBENCH_ASSET_ROOT="/shared/public/$(id -un)/ReflexBench/assets/5.1"
export REFLEXBENCH_SIM6_CAMERA_SYNC=1
export REFLEXBENCH_RENDER_GPU="$(.sim6-venv/bin/python scripts/sim6_gpu.py)"
exec .sim6-venv/bin/python -u "$@"

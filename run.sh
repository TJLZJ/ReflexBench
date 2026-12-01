#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
# Load the administrator's cache settings; never override their paths.
source /etc/profile.d/kit-cache.sh
export TMPDIR="$PWD/.tmp"
mkdir -p "$TMPDIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
asset_root="/shared/public/$(id -un)/ReflexBench/assets/5.1"
if [[ -f "$asset_root/manifest.json" ]]; then
    export OMNI_KIT_persistent_isaac_asset_root_cloud="$asset_root"
fi
if [[ $(hostname -s) != dev ]] && [[ " $* " == *" --enable_cameras "* ]]; then
    echo 'Isaac Sim 5.1 cameras are unsupported on driver-615 compute nodes. Use dev only for a short camera smoke test.' >&2
    exit 2
fi
exec .venv/bin/python -u "$@"

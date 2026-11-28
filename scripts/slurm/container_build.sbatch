#!/usr/bin/env bash
#SBATCH -J gespmm-container
#SBATCH -p rtx5060ti16g
#SBATCH -N 1
#SBATCH -c 8
#SBATCH -t 02:00:00
#SBATCH -o logs/container_build_%j.out
# Builds container/gespmm.sif from container/gespmm.def in a Slurm job (nothing heavy on the login node).
#   mkdir -p logs && sbatch scripts/slurm/container_build.sbatch
# Assumptions (unverified on ARC; see container/README.md): module singularity/3.7.1 exists, user namespaces /
# fakeroot are enabled for your account (`singularity build --fakeroot`), and compute nodes can reach Docker Hub,
# Intel's apt repository, GitHub. If fakeroot is refused, build the .sif elsewhere (or with sudo) and copy it over.
# Environment overrides: SIF (output path), DEF (definition file).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if ! type module >/dev/null 2>&1 && [ -f /etc/profile.d/lmod.sh ]; then source /etc/profile.d/lmod.sh; fi
module load singularity/3.7.1
SIF="${SIF:-container/gespmm.sif}"
DEF="${DEF:-container/gespmm.def}"
# the image layers are large: keep cache and temp files in the home / scratch area, not node-local /tmp
export SINGULARITY_CACHEDIR="${SINGULARITY_CACHEDIR:-$HOME/.singularity/cache}"
export SINGULARITY_TMPDIR="${SINGULARITY_TMPDIR:-${TMPDIR:-$HOME/.singularity/tmp}}"
mkdir -p "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR" "$(dirname "$SIF")"
echo "building $SIF from $DEF on $(hostname)"
singularity build --fakeroot --force "$SIF" "$DEF"
ls -lh "$SIF"
singularity exec "$SIF" nvcc --version

#!/usr/bin/env bash
# Create an environment from envs/<name>.yml. Serialised against other RBA projects via the shared lock.
set -euo pipefail
YML="$1"; NAME=$(awk '/^name:/{print $2;exit}' "$YML")
export CONDA_PKGS_DIRS=/data/conda/pkgs TMPDIR=/data/rba4/tmp
exec 9>/data/rba/locks/conda.lock; flock 9
/data/conda/miniforge3/bin/mamba env create -y -f "$YML" >/data/rba4/logs/conda_$NAME.log 2>&1
/data/conda/miniforge3/bin/conda env export -n "$NAME" --no-builds > "${YML%.yml}.lock.yml"
echo "created $NAME"

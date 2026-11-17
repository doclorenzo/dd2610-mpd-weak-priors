# Source this file (do not execute it):  source setup/env.sh
# Activates the MPD conda env and sets the variables Isaac Gym and OMPL need
# (replaces mpd-splines-public/set_env_variables.sh, which assumes ~/miniconda3).
ENV_NAME="${ENV_NAME:-mpd-splines-public}"
eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export CPATH="${CONDA_PREFIX}/include"
export MPD_REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MPD_DIR="${MPD_REPO_DIR}/mpd-splines-public"

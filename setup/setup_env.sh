#!/usr/bin/env bash
# Install the full MPD environment (conda env + Isaac Gym + theseus/torchkin + OMPL python bindings).
#
# This is a portable version of mpd-splines-public/setup.sh. Differences from upstream:
#   * works with any conda install (anaconda3, miniconda3, miniforge...), not only ~/miniconda3
#   * never deletes an existing env (set FORCE_RECREATE=1 to do that) and never runs `conda update` on base
#   * downloads Isaac Gym Preview 4 from NVIDIA if deps/isaacgym is missing
#   * clones OMPL over https and builds with a RAM-aware number of jobs (upstream uses -j 32, which
#     runs out of memory on laptops, see upstream issue #4)
#   * every step is idempotent: re-running the script resumes where it stopped
#
# Usage:  bash setup/setup_env.sh            # everything
#         SKIP_OMPL=1 bash setup/setup_env.sh  # skip the (slow, ~1h) OMPL bindings build
#         JOBS=8 bash setup/setup_env.sh       # override the number of make jobs
set -eo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MPD_DIR="${REPO_DIR}/mpd-splines-public"
DEPS_DIR="${MPD_DIR}/deps"
ENV_NAME="${ENV_NAME:-mpd-splines-public}"
OMPL_COMMIT="fca10b4bd4840856c7a9f50d1ee2688ba77e25aa"   # pinned by upstream setup.sh

if [ -z "${JOBS}" ]; then
  MEM_GB=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)
  JOBS=$(( MEM_GB / 4 )); [ "${JOBS}" -lt 1 ] && JOBS=1
  [ "${JOBS}" -gt "$(nproc)" ] && JOBS=$(nproc)
fi
echo "-------> repo: ${REPO_DIR}  env: ${ENV_NAME}  make jobs: ${JOBS}"

eval "$(conda shell.bash hook)"

echo "-------> Submodules"
cd "${REPO_DIR}" && git submodule update --init --recursive

echo "-------> Isaac Gym Preview 4"
if [ ! -d "${DEPS_DIR}/isaacgym" ]; then
  # Isaac Gym is released by NVIDIA under the NVIDIA Software License (see deps/isaacgym/LICENSE.txt).
  curl -L --fail -o "${DEPS_DIR}/IsaacGym_Preview_4_Package.tar.gz" https://developer.nvidia.com/isaac-gym-preview-4
  tar -xzf "${DEPS_DIR}/IsaacGym_Preview_4_Package.tar.gz" -C "${DEPS_DIR}"
  rm "${DEPS_DIR}/IsaacGym_Preview_4_Package.tar.gz"
fi

echo "-------> Conda environment"
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  if [ "${FORCE_RECREATE}" = "1" ]; then conda env remove -n "${ENV_NAME}" --yes; fi
fi
if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  # the pip section of environment.yml uses paths relative to mpd-splines-public/
  cd "${MPD_DIR}" && PIP_NO_CACHE_DIR=1 conda env create -n "${ENV_NAME}" -f environment.yml
  conda env config vars set -n "${ENV_NAME}" CUDA_HOME=""
fi
conda activate "${ENV_NAME}"
ENV_PREFIX="${CONDA_PREFIX}"

echo "-------> Editable installs"
export PIP_NO_CACHE_DIR=1
cd "${DEPS_DIR}/experiment_launcher" && pip install -e .
cd "${DEPS_DIR}/isaacgym/python" && pip install -e .
cd "${DEPS_DIR}/theseus/torchkin" && pip install -e .
cd "${MPD_DIR}/mpd/torch_robotics" && pip install -e .
cd "${MPD_DIR}/mpd/motion_planning_baselines" && pip install -e .
cd "${MPD_DIR}" && pip install -e .

if [ "${SKIP_OMPL}" != "1" ]; then
  echo "-------> OMPL python bindings (slow: the bindings generation alone takes ~1h)"
  cd "${DEPS_DIR}/pybullet_ompl"
  [ -d ompl ] || git clone https://github.com/ompl/ompl.git
  cd ompl && git checkout -q "${OMPL_COMMIT}"
  mkdir -p build/Release && cd build/Release
  if [ ! -f .ompl_built ]; then
    cmake -DCMAKE_DISABLE_FIND_PACKAGE_pypy=ON ../.. -DPYTHON_EXEC="${ENV_PREFIX}/bin/python"
    make -j "${JOBS}" update_bindings
    for _ in 1 2 3 4 5; do make -j "${JOBS}" && break; done   # upstream retries the build several times
    touch .ompl_built
  fi
  cd "${DEPS_DIR}/pybullet_ompl" && pip install -e .
fi

echo "-------> Extra pins from upstream setup.sh"
pip install --upgrade numpy networkx
# ncurses from conda breaks `watch`, `htop`, ... when LD_LIBRARY_PATH points to the env (upstream does the same)
conda remove --force ncurses --yes || true
conda clean --all --yes >/dev/null || true

echo "-------> Done. Activate with:  source setup/env.sh   then check with:  python setup/check_install.py"

#!/usr/bin/env bash
# Download the MPD datasets + pretrained models (data_public.tar.gz, ~21 GB compressed)
# released with Carvalho et al., T-RO 2025, and link them where the MPD code expects them.
#
# Usage:
#   bash setup/download_data.sh all   # full archive (cluster). Needs ~21 GB + extracted size.
#   bash setup/download_data.sh 2d    # stream the archive and keep only the pretrained models and
#                                     # the 2D-task datasets (laptop). Nothing large is stored.
#
# Data ends up in <repo>/data/data_public and is symlinked into mpd-splines-public/.
set -euo pipefail

MODE="${1:-2d}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${REPO_DIR}/data"
MPD_DIR="${REPO_DIR}/mpd-splines-public"
FILE_ID="1KG5ejn0g0KkDuUK6tPUqfmRYCNoKzK4K"
mkdir -p "${DATA_DIR}"
cd "${DATA_DIR}"

# Google Drive asks for a confirmation for files too large to virus-scan.
UUID="$(curl -sL "https://drive.usercontent.google.com/download?id=${FILE_ID}&export=download" \
        | grep -o 'name="uuid" value="[^"]*"' | sed 's/.*value="\([^"]*\)"/\1/' || true)"
URL="https://drive.usercontent.google.com/download?id=${FILE_ID}&export=download&confirm=t&uuid=${UUID}"

case "${MODE}" in
  all)
    curl -L --fail -C - -o data_public.tar.gz "${URL}"
    tar -xzf data_public.tar.gz
    ;;
  2d)
    # Keep: everything outside data_trajectories (pretrained models, configs, ...) and the
    # trajectory datasets of the 2D tasks. A full listing of the archive goes to archive_listing.txt.
    curl -L --fail "${URL}" \
      | tee >(tar -tzf - > archive_listing.txt) \
      | tar -xzf - --wildcards --no-anchored \
          --exclude='data_trajectories/EnvSpheres3D*' \
          --exclude='data_trajectories/EnvWarehouse*' \
          --exclude='data_trajectories/EnvPlanar4Link*' \
          --exclude='data_trajectories/EnvEmpty*' \
          --exclude='data_trajectories/*Panda*'
    ;;
  *) echo "unknown mode ${MODE} (use: all | 2d)"; exit 1;;
esac

ln -sfn "${DATA_DIR}/data_public/data_trajectories" "${MPD_DIR}/data_trajectories"
ln -sfn "${DATA_DIR}/data_public/data_trained_models" "${MPD_DIR}/data_trained_models"
echo "Done. Contents:"; du -sh "${DATA_DIR}"/data_public/* || true

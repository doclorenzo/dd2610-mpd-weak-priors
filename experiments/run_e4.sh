#!/usr/bin/env bash
# E4 (weak diffusion priors) on the cluster, from the repo root after `source setup/env.sh`:
#   bash experiments/run_e4.sh
# Optional environment variables:
#   NUM_TRAIN_STEPS   training steps of the 24-control-point EnvSimple2D model (default: as the released model, 2M)
#   SIMPLE2D_24       folder of an already trained 24-control-point model (skips step 1)
#   N_CONTEXTS        start/goal contexts per run (default 100)
#   PARALLEL          experiments of one part that run at the same time (default 1); they share the GPU
#   BATCH_SIZE        batch size of step 1 (default: as the released model, 128); bigger and with fewer steps
#                     trains faster, but it is not the released recipe
#   E4_ARGS           extra options for every launch_e4.py call, e.g. a tiny test:
#                     NUM_TRAIN_STEPS=20 N_CONTEXTS=2 E4_ARGS="--n-samples 10 --noise-opt-iters 5" bash experiments/run_e4.sh
# Run it where the GPU is (inside a SLURM job): the launchers run everything here, one run after the other.
set -euo pipefail
cd "$(dirname "$0")/.."
N_CONTEXTS=${N_CONTEXTS:-100}
PARALLEL=${PARALLEL:-1}
read -r -a E4_EXTRA <<< "${E4_ARGS:-}"

# 1. EnvSimple2D B-spline diffusion model with 24 learnable control points, like the EnvNarrowPassageDense2D model, so
#    that in the cross-map runs both models differ only in the map they were trained on
if [ -z "${SIMPLE2D_24:-}" ]; then
    python experiments/launch_train.py --tasks simple2d --models ddpm_bspline --control-points 24 \
        --exp-name train_e4_simple2d_24 ${NUM_TRAIN_STEPS:+--num-train-steps "$NUM_TRAIN_STEPS"} \
        ${BATCH_SIZE:+--batch-size "$BATCH_SIZE"}
    SIMPLE2D_24=$(ls -d results/train_e4_simple2d_24_*/dataset_subdir___EnvSimple2D-*/generative_model_class___GaussianDiffusionModel/parametric_trajectory_class___ParametricTrajectoryBspline/0 | tail -n 1)
fi
echo "24-control-point EnvSimple2D model: $SIMPLE2D_24"

# In all parts, "the EnvSimple2D model" is the 24-control-point one; EnvNarrowPassageDense2D uses the released model.
# Runs that E1 already contains (released NarrowPassage model on its own map at 15 steps) are skipped.

# 2. weak = other map: each map with its own and with the other map's model, with and without extra obstacles,
#    15 steps (diffusion prior, prior then guide, MPD, CVAE, CVAE + cost, GP prior + cost). 36 runs.
python experiments/launch_e4.py --part cross_map --model-dir "simple2d=$SIMPLE2D_24" --n-contexts "$N_CONTEXTS" \
    --n-parallel "$PARALLEL" ${E4_EXTRA[@]+"${E4_EXTRA[@]}"}

# 3. weak = 4 steps: each map's own model with extra obstacles (diffusion prior, MPD guiding the last 2 steps,
#    noise optimization). 6 runs. The 15-step references are in step 2 (EnvSimple2D) and E1 (NarrowPassage).
python experiments/launch_e4.py --part few_steps --model-dir "simple2d=$SIMPLE2D_24" --n-contexts "$N_CONTEXTS" \
    --n-parallel "$PARALLEL" ${E4_EXTRA[@]+"${E4_EXTRA[@]}"}

# 4. weak = both: the other map's model with extra obstacles and 4 steps (same planners). 6 runs. Own-model baselines:
#    step 3.
python experiments/launch_e4.py --part cross_map_few_steps --model-dir "simple2d=$SIMPLE2D_24" --n-contexts "$N_CONTEXTS" \
    --n-parallel "$PARALLEL" ${E4_EXTRA[@]+"${E4_EXTRA[@]}"}

echo "tables: python experiments/aggregate_results.py results/<e4_..._TIMESTAMP>"

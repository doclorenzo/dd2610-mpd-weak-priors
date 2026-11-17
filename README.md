# Motion Planning Diffusion with Weak Diffusion Priors (DD2610, group 75)

Lorenzo Manno, Laura Mª Quirós. Project proposal: [docs/proposal_group75.pdf](docs/proposal_group75.pdf).

1. **Replicate** the simulation experiments of *Motion Planning Diffusion* (Carvalho et al., IEEE T-RO 2025,
   [paper](https://ieeexplore.ieee.org/abstract/document/11097366), [arXiv](https://arxiv.org/abs/2412.19948)).
2. **Extend** MPD with the weak diffusion priors of Jia et al., *Weak Diffusion Priors Can Still Achieve Strong
   Inverse-Problem Performance*, ICML 2026 ([OpenReview](https://openreview.net/forum?id=fdkSA4F0lN)).

## Repository layout

| Path | What it is |
| --- | --- |
| `mpd-splines-public/` | The authors' MPD code, imported with `git subtree` from [joaoamcarvalho/mpd-splines-public](https://github.com/joaoamcarvalho/mpd-splines-public) at `3676cbf` (MIT). We edit it in place, so diffs against upstream are our changes. |
| `mpd-splines-public/deps/` | Submodules pinned by upstream: `theseus` (torchkin kinematics), `pybullet_ompl` (OMPL + PyBullet data generation), `experiment_launcher`. Isaac Gym and the OMPL build are fetched here by the setup script and are git-ignored. |
| `third_party/weak-diffusion-priors/` | Submodule: official code of Jia et al. ([jjia131/weak-diffusion-priors-inverse-problem](https://github.com/jjia131/weak-diffusion-priors-inverse-problem)), reference for E4. It has no license file, so we do not copy code from it into this repo. |
| `setup/` | Our setup scripts (environment, data, install check). |
| `experiments/` | Our experiment configs, launchers and result aggregation for E1–E4. |
| `data/` | Datasets and pretrained models (git-ignored, created by `setup/download_data.sh`). |
| `docs/` | Proposal and notes. |

## Setup

Tested on Ubuntu 22.04. Needs conda (any distribution) and ~15 GB for the environment.

```bash
git clone --recurse-submodules https://github.com/doclorenzo/dd2610-mpd-weak-priors.git
cd dd2610-mpd-weak-priors

bash setup/setup_env.sh          # conda env "mpd-splines-public" (Python 3.8, torch 2.0 + CUDA 11.8),
                                 # Isaac Gym Preview 4, torchkin, OMPL python bindings (~1-2 h, mostly OMPL)
source setup/env.sh              # in every new shell: activates the env + sets LD_LIBRARY_PATH for Isaac Gym
python setup/check_install.py    # every line should say [ok]
```

`setup/setup_env.sh` is a fixed version of upstream `setup.sh`: it works with any conda install, never deletes an
existing env, downloads Isaac Gym from NVIDIA automatically (NVIDIA Software License), clones OMPL over https and builds
it with a RAM-aware number of jobs (upstream's `make -j 32` runs out of memory on laptops). Re-running it resumes.

The editable pip installs record absolute paths: if you move the repo folder, re-run `bash setup/setup_env.sh`.

## Data and pretrained models

The authors release one archive (`data_public.tar.gz`, 21 GB compressed) with the trajectory datasets of all tasks and
the pretrained models.

```bash
bash setup/download_data.sh all   # cluster: full archive (2D + Panda datasets, all models)
bash setup/download_data.sh 2d    # laptop: streams the archive, keeps only the models and the 2D datasets
```

Both modes symlink `mpd-splines-public/data_trajectories` and `mpd-splines-public/data_trained_models` into `data/`.
Inference also loads the training dataset of the model (normalization, train/val split), so the Panda evaluation
needs the Panda dataset: run it on the cluster with the full archive.

## Experiments

| | What | Paper | How (in `mpd-splines-public/scripts/inference`) |
| --- | --- | --- | --- |
| E1 | MPD vs. baselines (CVAE, diffusion prior, GP prior + cost, CVAE prior + cost), training env and extra obstacles | Sec. IV-D, Fig. 6 | `planner_alg` in `cvae`, `diffusion_prior`, `gp_prior_then_guide`, `cvae_prior_then_guide`, `mpd`; `env_id_replace` = `Env*ExtraObjectsV00` for the extra obstacles |
| E2 | MPD vs. sampling the prior and then optimizing the cost | Sec. IV-E, Fig. 11 | `mpd` vs. `diffusion_prior_then_guide` |
| E3 | B-spline vs. waypoint representation | Sec. IV-F, Figs. 12–14 | `mpd` with `model_selection` = `bspline` vs. `waypoints` |
| E4 | MPD with weak diffusion priors (extension) | Jia et al. 2026 | to be implemented in `mpd/inference/` |

All E1–E3 runs go through our launcher, which reuses upstream's `scripts/inference/inference.py` and the grid of
`launch_inference-experiments.py` (100 validation start/goal contexts per task, 100 trajectories per context, with and
without extra obstacles). Metrics (success rate, fraction of valid trajectories, path length, smoothness, diversity,
inference time) come from `mpd/metrics/metrics.py`. The authors' plotting scripts are not released, so
`experiments/aggregate_results.py` builds the tables.

```bash
source setup/env.sh
# quick check (CPU is fine): EnvSimple2D, MPD only, 2 contexts x 10 samples
python experiments/launch_inference.py --tasks simple2d --planners mpd --representations bspline \
    --extra-objects false --n-contexts 2 --n-samples 10 --device cpu
# E1-E3 with the released 2D models, as in the paper (GPU)
python experiments/launch_inference.py --tasks simple2d narrow2d planar2link
python experiments/aggregate_results.py results/<inference_e1_e3_TIMESTAMP> --csv results/e1_e3.csv

# train the 2D models from scratch with the released models' hyperparameters (GPU)
python experiments/launch_train.py --tasks simple2d --models ddpm_bspline --num-train-steps 2000   # speed test
python experiments/launch_train.py --tasks simple2d narrow2d planar2link
```

`launch_inference.py --cfg-dir` takes a folder of inference configs, so the same grid runs on our own models.
Upstream trains the 2D models for 2M steps each, which is likely more than the 15 GPU-hours of the proposal: measure the
speed first and reduce `--num-train-steps` if needed.

Tasks (proposal Sec. 2.2): `EnvSimple2D-RobotPointMass2D`, `EnvNarrowPassageDense2D-RobotPointMass2D`,
`EnvPlanar2Link-RobotPlanar2Link` (trained from scratch), plus `EnvSpheres3D-RobotPanda` or
`EnvWarehouse-RobotPanda` (released model only).

### Order of work

1. Run inference with the released 2D models and check that the metrics match the paper (E1–E3 with pretrained models).
2. Train the 2D models from scratch with `experiments/launch_train.py` (same hyperparameters as the released models),
   then rerun E1–E3 with our models.
3. Regenerate at least one 2D dataset with `scripts/generate_data/` (OMPL RRT-Connect) and compare.
4. E4: weak priors.

## Citation

```bibtex
@article{carvalho2025motion,
  title={Motion planning diffusion: Learning and adapting robot motion planning with diffusion models},
  author={Carvalho, Jo{\~a}o and Le, An T and Kicki, Piotr and Koert, Dorothea and Peters, Jan},
  journal={IEEE Transactions on Robotics}, volume={41}, pages={4881--4901}, year={2025}
}
@inproceedings{jia2026weak,
  title={Weak Diffusion Priors Can Still Achieve Strong Inverse-Problem Performance},
  author={Jia, Jing and others},
  booktitle={International Conference on Machine Learning (ICML)}, year={2026}
}
```

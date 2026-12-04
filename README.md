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
| `E4.md` | E4 (weak priors) in short: what it is about and how to run it. |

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

If the network drops during the last step, upstream's `pip install --upgrade numpy networkx` fails without stopping the
script and networkx stays at 2.2, which does not import with numpy 1.24 (`check_install.py` reports it). Fix:
`pip install --upgrade networkx` (pip then warns that urdfpy wants networkx 2.2; upstream has the same conflict).

**No NVIDIA GPU is needed for inference.** The launchers use `cuda:0` when an NVIDIA driver is installed and the CPU
otherwise (override with `--device`). Isaac Gym only imports on CPU (it prints a `libcuda.so.1` error, which is
harmless). Its physics evaluation is off in our launchers.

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
| E4 | MPD with weak diffusion priors (extension) | Jia et al. 2026 | new `planner_alg` = `noise_opt` (`mpd/inference/noise_optimization.py`), cross-map priors and few DDIM steps; see [E4](#e4-weak-diffusion-priors) |

All E1–E3 runs go through our launcher, which reuses upstream's `scripts/inference/inference.py` and the grid of
`launch_inference-experiments.py` (100 validation start/goal contexts per task, 100 trajectories per context, with and
without extra obstacles). Metrics (success rate, fraction of valid trajectories, path length, smoothness, diversity,
inference time) come from `mpd/metrics/metrics.py`. The authors' plotting scripts are not released, so
`experiments/aggregate_results.py` builds the tables.

```bash
source setup/env.sh
# quick check (~10 s): EnvSimple2D, MPD only, 2 contexts x 10 samples
python experiments/launch_inference.py --tasks simple2d --planners mpd --representations bspline \
    --extra-objects false --n-contexts 2 --n-samples 10
# E1-E3 with the released 2D models, as in the paper: 42 runs x 100 contexts x 100 samples
python experiments/launch_inference.py --tasks simple2d narrow2d planar2link
python experiments/aggregate_results.py results/<inference_e1_e3_TIMESTAMP> --csv results/e1_e3.csv

# train the 2D models from scratch with the released models' hyperparameters (GPU)
python experiments/launch_train.py --tasks simple2d --models ddpm_bspline --num-train-steps 2000   # speed test
python experiments/launch_train.py --tasks simple2d narrow2d planar2link
# E1-E3 with our models: --models-dir takes the results folder of launch_train.py
python experiments/launch_inference.py --tasks simple2d narrow2d planar2link \
    --models-dir results/<train_2d_TIMESTAMP> --exp-name inference_e1_e3_ours
```

`experiment_launcher` catches the exception of a failed run and moves on. At the end, both launchers check that every
run finished (inference: one `results_single_plan-*.pt` per context; training: the final checkpoint). They list the
runs that did not finish and exit with code 1. Search the log for `Experiment failed` to find the traceback.

The launchers run everything on the machine they are started on, one run after the other (`--n-parallel` for more at a
time): on a cluster, start them inside a GPU job. `--slurm` instead submits every run as its own SLURM job through
`experiment_launcher` (it assumes a partition `gpu` and conda in `~/miniconda3` or `~/anaconda3`, and skips the final
check). Without our default, `experiment_launcher` would submit SLURM jobs wherever `sbatch` exists.

Measured on a 12-thread laptop CPU (no GPU):

| Run | Time |
| --- | --- |
| inference, 1 context x 100 samples (MPD, 2D) | ~1 s (+ ~4 s startup per run) |
| E1–E3 with the released 2D models (42 runs) | ~1–2 h |
| training, diffusion model (2D) | ~9 steps/s, i.e. ~60 h for the 2M steps of the released models |

Training from scratch therefore needs a GPU (the paper reports ~12 h per 2D model on an RTX 3090 for 2M steps). That is
likely more than the 15 GPU-hours of the proposal: measure the speed first and reduce `--num-train-steps` if needed.
The `time` column of the tables is CPU time when run on a CPU, so it is not comparable with the paper.

Tasks (proposal Sec. 2.2): `EnvSimple2D-RobotPointMass2D`, `EnvNarrowPassageDense2D-RobotPointMass2D`,
`EnvPlanar2Link-RobotPlanar2Link` (trained from scratch), plus `EnvSpheres3D-RobotPanda` or
`EnvWarehouse-RobotPanda` (released model only).

### E4: weak diffusion priors

Short version: [E4.md](E4.md).

Jia et al. call a diffusion prior weak when its generator uses very few denoising steps (1–4) or when it was trained on
a different distribution, and show that optimizing the generator's initial noise still solves inverse problems well.
E4 tests both kinds of weakness on the 2D point-mass maps:

- **`planner_alg: noise_opt`**: our implementation of their method for MPD's costs
  ([noise_optimization.py](mpd-splines-public/mpd/inference/noise_optimization.py)). The prior is the deterministic
  K-step DDIM generator G (η = 0, MPD's time steps). Starting from 100 noises x_T, Adam minimizes the MPD cost
  (collision, joint limits, velocity, acceleration) of G(x_T). The gradient is MPD's cost gradient backpropagated
  through G, and x_T is kept on the sphere of radius √d. Their repository has no license, so no code is copied.
- Maps: EnvSimple2D and EnvNarrowPassageDense2D (same robot, so their models can be swapped). The NarrowPassage model
  has 24 learnable control points, so E4 uses an extra EnvSimple2D model trained with 24 (`launch_train.py
  --control-points 24`): the two models then differ only in the map they were trained on.
- **`--part cross_map`** (weak = other map, 18 runs): each map with its own model and with the other map's model, with
  and without extra obstacles, at MPD's 15 steps: `diffusion_prior`, `diffusion_prior_then_guide`, `mpd`.
- **`--part few_steps`** (weak = 4 steps, 6 runs): each map's own model with extra obstacles and 4 DDIM steps:
  `diffusion_prior`, `mpd` with cost guidance in the last 2 of the 4 steps, and `noise_opt` through the 4-step
  generator.
- **`--part cross_map_few_steps`** (weak = both, 6 runs): the other map's model, extra obstacles, 4 steps, same planners
  as `few_steps`.
- `noise_opt` runs only with 4 steps, as in Jia et al.: each iteration backpropagates through all the steps, so 15
  steps would cost ~4x more.

All runs on a map use the same start/goal contexts, from the validation set of the model E4 uses for that map
([e4_contexts.py](experiments/e4_contexts.py) writes them to `<results>/contexts/`, and the inference script reads them
from there). For EnvNarrowPassageDense2D (released model) they are exactly the contexts of the E1 runs (same seed), so
the runs E1 already contains (that model on its own map at 15 steps) are skipped and taken from the E1 tables
(`--keep-e1-duplicates` runs them anyway). For EnvSimple2D they come from the 24-control-point model's own validation
set (the train/validation split is random), so they differ from E1's, and all EnvSimple2D references are run in E4.

```bash
bash experiments/run_e4.sh   # cluster: trains the 24-control-point EnvSimple2D model, then the three parts
# or step by step (pass the 24-control-point model to every part)
python experiments/launch_train.py --tasks simple2d --models ddpm_bspline --control-points 24 \
    --exp-name train_e4_simple2d_24
M=results/<train_e4_simple2d_24_TIMESTAMP>/<...>/0
python experiments/launch_e4.py --part cross_map --model-dir simple2d=$M
python experiments/launch_e4.py --part few_steps --model-dir simple2d=$M
python experiments/launch_e4.py --part cross_map_few_steps --model-dir simple2d=$M
# tables: task = map planned on, prior = map the model was trained on (and its learnable control points)
python experiments/aggregate_results.py results/<e4_..._TIMESTAMP>
```

`launch_e4.py --help` lists all options: maps, priors, planners, number of steps and of guided steps, noise
optimization iterations (100), learning rate (0.2) and selection (`best`: the lowest-cost iterate of each sample,
because planning has no hold-out measurements for early stopping). A first test on 4 EnvSimple2D contexts with extra
obstacles and 4 steps gave 0% valid trajectories for the prior alone, 38% for MPD, 58% for `noise_opt` (50 iterations)
and 80% for MPD with 15 steps. Noise optimization costs one forward and backward pass of G per iteration
(~50 s per context on the laptop CPU), so run E4 on a GPU.

### Order of work

1. Run inference with the released 2D models and check that the metrics match the paper (E1–E3 with pretrained models).
2. Train the 2D models from scratch with `experiments/launch_train.py` (same hyperparameters as the released models),
   then rerun E1–E3 with our models.
3. Regenerate at least one 2D dataset with `scripts/generate_data/` (OMPL RRT-Connect) and compare.
4. E4: weak priors.

### Our changes to the upstream code

Upstream only ran on GPUs and only ever evaluated the CVAE at inference time. The fixes below (all rows but the last)
make inference and training work on a CPU-only machine. On a GPU they change nothing. The last row is our E4 planner.

| File | Change |
| --- | --- |
| `mpd/models/diffusion_models/diffusion_model_base.py` | `MyDataParallel.forward` calls the wrapped network directly when it is not on the device `DataParallel` expects. The released checkpoints are pickled with `device_ids=[0]` and crashed on CPU. |
| `mpd/inference/inference.py` | After loading a checkpoint, set the device of the pickled `tensor_args` (CVAE latent sampling) to the inference device. |
| `mpd/models/cvae/cvae.py` | `CVAEModel.run_inference` returns the extra chain dimension only with `return_chain=True`, like the diffusion model. This fixes the crash of CVAE training in the training summary. |
| `mpd/metrics/metrics.py` | Do not crash when no trajectory is valid. |
| `scripts/inference/cfgs/*.yaml` | Model paths use `${MPD_DIR}` instead of the authors' home folder. |
| `mpd/inference/noise_optimization.py` (new), `mpd/inference/inference.py` | E4: `planner_alg: noise_opt`, options in the `noise_opt` section of the inference config. |

Our launchers run inference with one CPU thread when there is no GPU (set `OMP_NUM_THREADS` to override): with these
small networks threading overhead dominates, and one thread was ~1.3–1.5x faster on a 12-thread laptop.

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

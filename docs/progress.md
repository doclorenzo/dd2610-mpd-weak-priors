# Progress — DD2610 group 75 (MPD replication + weak priors)

Last updated: 2026-12-09.

All runs below were done on the cluster box `jovyan@jupyter-lmqc`, repo `/home/jovyan/dd2610-mpd-weak-priors`, on **one
H100 MIG `1g.20gb` slice**, training from scratch. Nothing was trained or evaluated on a laptop; the surfaced numbers come
from the cluster and the raw outputs are in that repo's `results/` (git-ignored — this file is the index to them).

**Slice time used so far: ≈20.9 GPU-h**, counted by batch, with no ceiling applied:

| What | ≈ h | Basis |
| --- | --- | --- |
| `ddpm_bspline` × 3, 600k (§3.2) | 4.7 | measured: checkpoint cadence 21:06 → 01:45 |
| `cvae_bspline` × 3, 600k (§3.2b) | 5.2 | measured: started 21:49, finished ≈5.2 h later |
| `ddpm_waypoints` × 3, 600k (§3.2c) | 5.4 | measured: `iter_000000` 21:07:03 → `iter_600000` 02:30:50 |
| 2k-step sizing run, six in parallel (§3.2b) | 0.1 | measured |
| smoke / pre-flight inference, FK probe and detach A/B (§3.1, §3.2b, §3.4c) | 0.5 | estimated: ~30 short runs |
| released grid, 42 configurations (§3.3) | 0.6 | measured: 10:46 → 11:22 |
| released `planar2link` guided rows re-run at `n=100`, 7 configurations (§3.3) | 0.2 | estimated: ≈2.5 min per 100-context run |
| own-model grid, 36 configurations (§3.4) | 0.6 | measured: 18:23 → 19:00 |
| allocator-tuned retry, 14 configurations (§3.4b) | 0.3 | estimated: one process at a time |
| n=100 grid, first attempt — 30 configurations then OOM (§3.4c) | 1.0 | estimated: ~31 configurations × ~100 s |
| n=100 grid, 14 single-process relaunches (§3.4c) | 0.8 | measured: 12:03 → 12:49 |
| E3 waypoint grid, 6 configurations (§3.2c) | 0.3 | estimated |
| Panda/Warehouse row, 14 configurations, released weights (§3.7) | 0.5 | measured: first folder 19:15:41 → last log 19:48:10 |
| guided-planner OOM work: 64-MiB retry, 50-sample probe, 2D A/B, 6 chunked re-runs (§3.7) | 0.7 | measured: 20:05 → 20:11 and 21:55:05 → ≈22:20, plus two 10-context runs |
| **total** | **≈20.9** | |

Idle time between batches is not counted; the estimates are the batches whose start and end were not logged.

Legend: ✅ done · 🟡 partial / needs a decision · ⬜ not started · ⛔ blocked.

---

## 1. Status per proposal section

| Section | What it asks for | Status | Where the evidence is |
| --- | --- | --- | --- |
| §2.1 Setup | Working env, 2D data, released models | ✅ | `../setup/check_install.py` all `[ok]`; smoke test 100 samples on `EnvSimple2D` |
| §2.2 Tasks | `EnvSimple2D`, `EnvNarrowPassageDense2D`, `EnvPlanar2Link` trained from scratch + one Panda task with released models | ✅ | **9 of 9 2D models** trained from scratch, 600k steps each: 3 × `ddpm_bspline` + 3 × `cvae_bspline` + 3 × `ddpm_waypoints` (§3.2c). Panda/Warehouse row done with the released weights: **14 configurations, every row `n=100`** in `results/e1_e3_warehouse_released_n100.csv` (§3.7) |
| §2.3 Data | Regenerate ≥1 2D dataset with OMPL RRT-Connect | ✅ | one 2D dataset regenerated (`scripts/generate_data/`): 10 000 RRT-Connect trajectories, path length 1.279 ± 0.634 against 1.286 ± 0.665 on the released set |
| E1 (Sec. IV-D) | MPD vs CVAE / Dprior / GP+Cost / CVAE+Cost, train env + extra objects | ✅ released models · ✅ own models, every row `n=100` | `results/e1_e3_released.csv` (42 rows) and `results/e1_e3_ours_merged_n100.csv` (42 rows, all `n=100` — §3.4c, §4.2) |
| E2 (Sec. IV-E) | MPD vs sample-prior-then-optimise (`diffusion_prior_then_guide`) | ✅ released models · ✅ own models, every row `n=100` | same two CSVs; ours quoted from `results/e1_e3_ours_merged_n100.csv` (§4.2) |
| E3 (Sec. IV-F) | B-spline vs waypoint representation | ✅ released models · ✅ own models at **matched 600k steps** | same two CSVs plus the six `mpd`+waypoints runs in `results/grid_e3_wp/` → `results/e3_ours_waypoints.csv`; both sides are 600k (§3.2c, §4.3) |
| E4 (extension) | MPD with weak diffusion priors (Jia et al. 2026) | 🟡 | Cross-domain prior implemented (`--prior-task`, §6); inference runs left to launch |

---

## 2. What has been trained

Three training batches, three tasks in parallel on the single MIG slice, **600k steps = 30 % of the paper's 2M** (the
reduction is deliberate — 2M steps would be ≈16–18 h per model at the measured ≈31–35 steps/s — and it is applied equally to all
nine 2D models, so the comparison stays fair).

```
results/train_e1e3_600k_2026-12-03_21-06-06/     767 MB
```

| Task | Model | Steps | Wall clock | Checkpoints |
| --- | --- | --- | --- | --- |
| `EnvSimple2D-RobotPointMass2D` | `ddpm_bspline` | 600k | 4.7 h (all three, in parallel) | every 50k steps + `model__iter_600000.pth`, `model_current.pth`, `ema_model_current.pth` (4.48 MB each), `use_ema: true` |
| `EnvNarrowPassageDense2D-RobotPointMass2D` | `ddpm_bspline` | 600k | ↑ | ↑ |
| `EnvPlanar2Link-RobotPlanarLink` | `ddpm_bspline` | 600k | ↑ | ↑ |

The launcher printed `all 3 trainings finished`, so the completeness check passed. `use_ema: true` means inference
loads the EMA weights.

**Proof the run is genuine** (audited 2026-12-05): each task holds a complete 0 → 600k ladder of checkpoints on a 50k
cadence, 24 min apart (`iter_000000` at 21:06, `iter_050000` at 21:30, … `iter_600000` at 01:45/01:46), i.e. **~35
steps/s per model** and 4.65 h wall — consistent with the measured ~105 steps/s aggregate for three in parallel.
`model__iter_600000.pth` exists for all three tasks, which is exactly the file `launch_train.py` tests before printing
`all 3 trainings finished`. Each run's saved `args.yaml` also records `num_train_steps: 600000`, i.e. the shortened
protocol is written next to the weights, not just in this note. The three EMA models are distinct from each other
(sum of weights `+4359` / `+5364` / `+5602`; the `||w||≈2875` values are architecture-dominated and nearly identical, so
they are not the number to compare). **Distance from the released models** (the v04 runs, weights in a `checkpoints/` subfolder of the directory each
inference config names, under
`mpd-splines-public/data_trained_models/launch_train_diffusion_models-v04_2024-09-17_21-44-17/.../parametric_trajectory_class___ParametricTrajectoryBspline/0/checkpoints/`):
relative L2 **0.0507 / 0.0479 / 0.0491** for simple2d / narrow2d / planar2link. Independently trained weights ~5 % apart —
a copy reads ~0.0000 — and the near-equal values across the three tasks are expected, since the shared architecture
dominates the norm. Comparison caveat for the report, unchanged: ours are 600k steps, the released ones 2M.

Practical consequence: because our models sit only ~5 % away from the released ones, the own-model grid should land close
to `results/e1_e3_released.csv`. A large divergence there is a symptom of a configuration error (wrong validation
contexts, wrong representation, wrong model folder picked up), not of the retraining.

When comparing weights, note that `model_current.pth` / `ema_model_current.pth` are pickled **model objects**, not state
dicts — `torch.load(...)["state_dict"]` raises `TypeError: 'GaussianDiffusionModel' object is not iterable`. The
`*_state_dict.pth` siblings are the plain state dicts.

### Which of the nine 2D models exist

Three tasks × three model types = nine models. What we actually have:

| Model | simple2d | narrow2d | planar2link | Needed for |
| --- | --- | --- | --- | --- |
| `ddpm_bspline` | ✅ from scratch, 600k | ✅ | ✅ | E1/E2 diffusion planners, E3 B-spline side, `gp_prior_then_guide` normalisation |
| `ddpm_waypoints` | ✅ from scratch, 600k | ✅ | ✅ | E3 waypoint side |
| `cvae_bspline` | ✅ from scratch, 600k | ✅ | ✅ | E1 `cvae` and `cvae_prior_then_guide` |

So **all nine models exist, each at 600k steps**, and `results/models_all_2d` merges the three training runs
(`find -L "$M" -name args.yaml` prints 9).

Three batches were run, one model type at a time: `--models ddpm_bspline` (§3.2), `--models cvae_bspline` (§3.2b) and
`--models ddpm_waypoints` (§3.2c). The waypoint batch ran at 600k rather than the 150k this file planned on 2026-12-06, so
that E3's own-model arm is a matched-step comparison (§4.3).

**Consequence for the own-model grid** (written for the B-spline-only run; superseded on 2026-12-06, when the CVAEs made
all 36 runnable configurations available). `launch_inference.py` sets `cfg[model_key] = None` for any model type with no
folder under `--models-dir`, and then hard-exits:

```python
needed = f"model_dir_{'cvae' if 'cvae' in planner else 'ddpm'}_{rep}"
if not cfg.get(needed): sys.exit(f"{task} / {planner} / {rep}: no model for {needed} ... in {args.models_dir}")
```

With no retrained CVAE, the two CVAE planners (`cvae`, `cvae_prior_then_guide`) cannot run against our models at all:
that is 3 tasks × 2 extra-object settings × 2 planners = **12 of the 36 own-model configurations**. Expected tally for
`~/iso_ours.log` is therefore **ok=24, fail=12**, with `no model for model_dir_cvae_bspline` in the twelve failing logs.
If the log instead says ok=36, `~/iso_grid.sh` did not pass `--models-dir` and the whole `iso_ours` grid is the released
models under a different name (§3.4).

So with our own models we can compare the diffusion-based planners (E1 diffusion rows, E2, E3 B-spline side) but the
CVAE baseline stays the released one, and E3 cannot be completed with our own models until `ddpm_waypoints` is trained.

Speed reference: ~35 steps/s per model with three in parallel (~105 steps/s aggregate), so 600k steps is **4.65 h of
wall clock**; the aggregate stays ~100 steps/s whether three or six run, which is what limits §3.2b.

---

## 3. Commands used

Every shell that touches the project starts with the env (the `set +u` is needed because `env.sh` is not
`nounset`-clean):

```bash
cd /home/jovyan/dd2610-mpd-weak-priors
set +u && source setup/env.sh      # py3.8.19, torch 2.0.0+cu118, dotmap ok
python setup/check_install.py      # all [ok]
```

### 3.1 Setup + smoke test

```bash
bash setup/download_data.sh all
# 100-sample smoke test, single planner, 2 contexts
python experiments/launch_inference.py --tasks simple2d --planners mpd --representations bspline \
    --extra-objects false --n-contexts 2 --n-samples 100
```

### 3.2 Training (4.7 GPU-h)

```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 \
python experiments/launch_train.py --tasks simple2d narrow2d planar2link \
    --models ddpm_bspline --num-train-steps 600000 --n-parallel 3 \
    --exp-name train_e1e3_600k
```

Never `--device cuda:N` on this box (it would defeat `CUDA_VISIBLE_DEVICES`); always `CUDA_VISIBLE_DEVICES=0`.

### 3.2b Training the other two model types (`cvae_bspline`, `ddpm_waypoints`)

Queued because §2 shows only `ddpm_bspline` was retrained: 3 tasks × 2 model types = 6 more models, 600k steps each so
they stay comparable with the B-spline models we already have.

```bash
# 0. no GPU: prints the 6 experiments and any `[skip] ... no released args.yaml`
python experiments/launch_train.py --tasks simple2d narrow2d planar2link \
    --models cvae_bspline ddpm_waypoints --num-train-steps 2000 --dry-run

# 1. sizing, ~2-5 min: all six in parallel. Watch `nvidia-smi` for headroom on the 20 GB slice, and read the
#    per-run step rate out of the log. This also exercises CVAE training end to end.
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 \
python experiments/launch_train.py --tasks simple2d narrow2d planar2link \
    --models cvae_bspline ddpm_waypoints --num-train-steps 2000 --n-parallel 6 --exp-name sizing_other6

# 2. the real run (drop to --n-parallel 3 and one --models value at a time if 6 does not fit)
nohup env CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 \
  python experiments/launch_train.py --tasks simple2d narrow2d planar2link \
  --models cvae_bspline ddpm_waypoints --num-train-steps 600000 --n-parallel 6 \
  --exp-name train_e1e3_other6 > ~/train_other6.log 2>&1 &
tail -f ~/train_other6.log          # success line: "all 6 trainings finished"
```

**Sizing result** (`results/sizing_other6_2026-12-05_21-35-35`, 2000 steps, `--n-parallel 6`): all six finished,
**no CUDA OOM**, CVAE training works end to end, and the reported step rates are 15.0–19.0 it/s per process, i.e.
**≈100 it/s aggregate** — the same aggregate the three B-spline models reached in §3.2 (1.8 M steps in 4.7 h), so running
six in parallel does not change total throughput, only the wall time per model. Throughput, not memory, is the binding
constraint:

| Work | Total steps | GPU-h at ~100 it/s |
| --- | --- | --- |
| 6 models × 600k | 3.6 M | **10 h** |
| 3 models × 600k | 1.8 M | **5 h** |
| 6 models × 300k | 1.8 M | 5 h |

With ≈8.5 h left at decision time (E4 was still costed at ≈5.6 h then; the inference-only version that was actually built
needs ≈15 min, §6), **both model types at 600k does not fit**, and even one type at 600k leaves only ≈3.5 h for E4. Two consequences to state in the write-up if either compromise is taken: any step cut must sit next to the
600k B-spline models in the same table, and a cut hurts E3 (the representation comparison needs matched steps) more than
it hurts E1.

The 2k-step checkpoints under `results/sizing_other6_*` are throwaway — fine for testing that the inference paths load
them, never for results.

**Pre-flight with those 2k checkpoints** (2026-12-05 21:40, `--n-contexts 1 --n-samples 5`): both new model types load
and plan, so a 6 h training run will not end in a broken evaluation.

| Run | planner | result |
| --- | --- | --- |
| `smoke_cvae` | `cvae` | CVAE model loaded, 5 trajectories in `t_inference_total 0.002 s`, `fraction_valid 0.0`, `collision_intensity 0.317` — untrained quality as expected at 2k steps, the point was the plumbing |
| `smoke_wp` | `mpd` + waypoints | waypoint diffusion loaded, `0.204 s` (`generator 0.069`, `guide 0.130`), `fraction_valid 1.0`, path length 1.68–1.77, diversity 4.99 on this easy context |

Aside for the report: the CVAE is a one-shot generator, so its inference time is ~100× the diffusion planner's per batch
(`0.002 s` vs `0.204 s` for 5 trajectories). The `time` column of the E1 table is therefore a property of the planner
class, not of model quality, and it is not comparable with the paper's 0.56 s / 100 trajectories.

**CVAE batch finished** (`results/train_cvae_600k_2026-12-05_21-49-*`, pid 9852, `~/train_cvae.log`): three CVAEs at
**31–32 steps/s each**, started 21:49 and done ≈5.2 h later; the log ends with `------- TRAINING FINISHED -------`. With the
B-spline batch that is **6 of the 9 2D models**. A rate near 15 it/s would have meant a six-way run, not this one, so the
CVAE batch did run alone.

**Afterwards the two training trees must be merged**, because `--models-dir` takes one folder and the three model types
now live in two different runs:

```bash
M=results/models_all_2d
mkdir -p "$M"
for src in results/train_e1e3_600k_* results/train_cvae_600k_*; do
  for d3 in "$src"/*/*/*; do                 # dataset_subdir / generative class / trajectory class
    rel=${d3#"$src"/}; mkdir -p "$M/$(dirname "$rel")"; ln -sfn "$(realpath "$d3")" "$M/$rel"
  done
done
find -L "$M" -name args.yaml | sort         # expect 6: 3 tasks x {ddpm_bspline, cvae_bspline}
# note the -L: $M holds symlinks to the *trajectory-class* folders, and plain `find` does not descend into
# symlinked directories (Python 3.8's Path.rglob does not either), so without -L this prints 0 despite a good merge.
```

Then rerun the grid with `WAYPOINTS 0` against `$M` — 36 of the 42 configurations, since the six `mpd`+waypoints runs need a
retrained `ddpm_waypoints` — re-aggregate, and diff against `results/e1_e3_released.csv`. Check that the model folders also
contain `train_subset_indices.pt` / `val_subset_indices.pt`: inference runs with `load_indices=True` and reads them from the
model folder (`mpd/utils/loaders.py:168`).

**Verified on the cluster 2026-12-06 18:23**: 6 `args.yaml`, 6 `train_subset_indices.pt`, and the launched grid never prints
`no model for`, so the launcher does resolve all six models through the symlinks.

### 3.2c Training `ddpm_waypoints` at 600k (E3 own-model arm, matched steps)

Originally planned at 150k for budget reasons; **raised to 600k by decision**, which is what makes E3 a matched-step
comparison instead of a trend at unequal steps (§4.3). Cost, measured: **5 h 24 min of wall clock** — `iter_000000` at
21:07:03 and `iter_600000` at 02:30:50 on 2026-12-07, the three tasks finishing within 4 min of each other, i.e. ≈31
steps/s per process and 50k per ≈26 min. (The ≈18.5 steps/s this file used to quote belongs to the *six*-in-parallel sizing
run of §3.2b and never held for a three-way launch; it made the batch look twice as expensive as it was.)

```bash
nohup env CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 \
  python experiments/launch_train.py --tasks simple2d narrow2d planar2link \
  --models ddpm_waypoints --num-train-steps 600000 --n-parallel 3 \
  --exp-name train_wp_600k > ~/train_wp_600k.log 2>&1 &
```

Then merge into `results/models_all_2d` exactly as in §3.2b and run the six `mpd`+waypoints configurations against our own
models (3 tasks × 2 extra-object settings), aggregating to `results/e3_ours_waypoints.csv`:

```bash
M=results/models_all_2d
for src in results/train_wp_*; do
  for d3 in "$src"/*/*/*; do
    rel=${d3#"$src"/}; mkdir -p "$M/$(dirname "$rel")"; ln -sfn "$(realpath "$d3")" "$M/$rel"
  done
done
find -L "$M" -name args.yaml | sort | wc -l      # 9 = 3 tasks × {ddpm_bspline, cvae_bspline, ddpm_waypoints}
for t in simple2d narrow2d planar2link; do for e in false true; do
  CUDA_VISIBLE_DEVICES=0 python experiments/launch_inference.py --models-dir "$M" --tasks "$t" \
    --extra-objects "$e" --planners mpd --representations waypoints \
    --exp-name e3wp_${t}_${e} > ~/iso_logs/e3wp_${t}_${e}.log 2>&1
  echo "== e3wp_${t}_${e} EXIT=$? $(grep -oE 'PLANNING [0-9]+/[0-9]+' ~/iso_logs/e3wp_${t}_${e}.log | tail -1)"
done; done
mkdir -p results/grid_e3_wp && mv results/e3wp_* results/grid_e3_wp/
python experiments/aggregate_results.py results/grid_e3_wp --csv results/e3_ours_waypoints.csv
```

Merged tree verified before the grid ran: `find -L "$M" -name args.yaml | wc -l` printed **9**. All six runs finished `EXIT=0` with 100 contexts saved (`results/grid_e3_wp/`, `results/e3_ours_waypoints.csv`). Compare
against the `mpd`+bspline rows of `results/e1_e3_ours_merged_n100.csv`: **both sides are 600k now**, so this is the
matched-step comparison the paper's Figs. 12–14 assume. §4.3 has the table.

### 3.3 Inference grid, released models — **42 configurations**

The grid is `3 tasks × {no extra objects, extra objects} × 7 planner/representation combinations`
(`cvae`, `diffusion_prior`, `cvae_prior_then_guide`, `gp_prior_then_guide`, `diffusion_prior_then_guide`,
`mpd`+bspline, `mpd`+waypoints), 100 validation contexts × 100 samples each.

Two operational facts:

* **One process per experiment.** A single process over the whole grid OOMs: CUDA memory is retained between
  experiments inside one process. `experiment_launcher` catches and continues, so the runs "fail" silently.
* Hence the wrapper `~/iso_grid.sh <PREFIX> <MODELS_DIR> <WAYPOINTS 0|1>` on the cluster, which loops over the grid
  and launches each experiment as its own process, writing `~/iso_logs/<name>.log` and an `ok=`/`fail=` tally.

```bash
nohup bash ~/iso_grid.sh iso_rel <released_models_dir> 1 > ~/iso_rel.log 2>&1 &   # 42 runs, 10:46 → 11:22 = 36 min
mkdir -p results/grid_released && mv results/iso_rel_* results/grid_released/
python experiments/aggregate_results.py results/grid_released --csv results/e1_e3_released.csv
```

Result: **ok=36, fail=6, 4140/4200 plans**. The six failures are all `planar2link` guided planners

  `planar2link × {false,true} × {cvae_prior_then_guide, diffusion_prior_then_guide, gp_prior_then_guide}`

and all die identically with `torch.cuda.OutOfMemoryError` at `PLANNING 91/100`
(`20.00 MiB … 19.62 GiB total, 16.6 GiB already allocated, 18.88 GiB reserved` → ~2.25 GiB of fragmentation, memory
accumulating across contexts). Those six rows were therefore `n=90` at the time. They were re-run one process each on
2026-12-07 (six `EXIT=0 saved=100`) and merged into `results/e1_e3_released_n100.csv`, so the released table now quotes
42 rows at `n=100` throughout (§4.1); `results/e1_e3_released.csv` stays as the record of the original run, truncated rows
included.

### 3.4 Inference grid, our models — first attempt (**36 configurations**, superseded by §3.4c)

Same grid minus the six `mpd`+waypoints runs (no `ddpm_waypoints` was trained): 3 tasks × 2 extra-object settings ×
6 planner/representation combinations = 36. The first attempt ran against the B-spline-only tree, where it could only have
ended **24/12** (no `model_dir_cvae_bspline`); now that §3.2b merged the three CVAEs into `results/models_all_2d`,
**all 36 are runnable**, so the expected tally is `ok=36` (unless the `planar2link` guided OOM of §3.3 repeats).

Launched 2026-12-06 18:23 (job 11151, ≈40 s per run). At 18:32 it stood at `ok=12 fail=2`; the two failures are
`iso_ours2_simple2d_{false,true}_mpd_bspline`, both OOM, so those rows are `n=85` — see below.

**Our own `mpd` planner OOMs on `simple2d`.** Both runs die at roughly context 86 inside `plan_trajectory`
(`model.run_inference`, `mpd/inference/inference.py:502`, and `guide_gradient_steps`, `:533`) — the same
fragmentation/retention failure the released grid hit on the `planar2link` guided rows (§3.3), not a model-quality effect:
the per-context memory does not depend on the weights. A third failure appeared at 18:34 (`ok=14 fail=3`) and was still to be
identified when the grid was mid-run.

`expandable_segments` **is not available on this build**: it needs PyTorch ≥ 2.1 and the env has 2.0.0+cu118 —
`RuntimeError: Unrecognized CachingAllocator option: expandable_segments`. What 2.0 does accept is
`PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6,max_split_size_mb:64`, or a plain retry (the failures are
fragmentation-dependent). Note that the released OOM showed `16.6 GiB already allocated`, i.e. most of it live: allocator
tuning may not rescue these rows, in which case the `n=85` / `n=90` footnotes stand.

**The first aggregation was premature and is not a result.** The `mv` + aggregate block was run at 18:32 while the grid was
still going, so `results/e1_e3_ours.csv` holds only the runs finished by then (`narrow2d/false/diffusion_prior` shows
`n=21`). Nothing is lost — those folders already sit in `results/grid_ours/` and the rest are still in `results/`: after
`GRID END`, move the remainder in and re-aggregate, which globs every `args_inference.yaml` found.

**Sanity signal from the partial table:** on `simple2d` with extra objects our models land where the released ones do —
`cvae` 0.18 vs 0.19 success, `diffusion_prior` 0.27 vs 0.20, `mpd` 1.00 vs 1.00. That is what the ~5 % weight distance
predicted, and it means the 600k retraining reproduces the released behaviour rather than merely loading.

```bash
mkdir -p results/grid_ours && mv results/iso_ours2_* results/grid_ours/
python experiments/aggregate_results.py results/grid_ours --csv results/e1_e3_ours.csv
```

Move and aggregate only after `GRID END` is in the log: run in the same breath as the launch they find nothing and
`aggregate_results.py` exits with `no results found` (an empty `results/grid_ours/` left behind is harmless).

**The grid finished 2026-12-06 19:00 with `ok=22 fail=14`, not the expected 36.** `results/e1_e3_ours.csv` holds 35 of the
36 configurations, seven of them truncated and one missing; the single allocator-tuned retry of §3.4b then recovered two of
the fourteen failures and left `results/e1_e3_ours_merged.csv` as the table quoted until then (§3.4c supersedes it). What the failing runs looked like
*before* that retry:

| Runs that exited 1 | `n` in the CSV | note |
| --- | --- | --- |
| `simple2d × {false,true} × mpd` | 85 / 85 | OOM at context 86, `7.97 GiB already allocated` |
| `narrow2d × false × diffusion_prior` | 21 | OOM at context 22 |
| `narrow2d × {false,true} × mpd` | 48 / 85 | OOM at context 49 / 86 |
| `narrow2d × true × cvae` | **no row at all** | `FileNotFoundError` on `cfgs/tmp/...`, a launcher collision — not a model problem (§3.4a) |
| `planar2link × {false,true} × {cvae,diffusion,gp}_prior_then_guide` | 42 / 42 (all six) | OOM at context 43; released grid reached 90 on these |
| `planar2link × {false,true} × mpd` | 59 / 59 | OOM at context 60 |

What that means for the comparisons: truncated rows are biased towards the first contexts of the validation set, so a
success/valid number built on 42 of 100 contexts is not interchangeable with the released `n=90` row even when the means look
close. Two consequences for the report: (i) run the released comparisons only on rows with the same `n`, or quote the
released numbers at the same context count; (ii) say plainly that the retrained-model grid is truncated where fragmentation
hit. Final per-row `n`: §3.4b.

Note the truncated rows are *not* an artifact of the premature `mv`: `aggregate_results.py` globs whatever is on disk, and
the truncated runs wrote their partial `.pt` files into their own folders, so a re-run of the aggregation reproduces the
same `n`. `ls results/grid_ours | wc -l` prints **38** because the count is folders: 36 grid runs plus the two
`iso_ours2_fix_*` output dirs of the aborted `expandable_segments` loop (§3.4a).

### 3.4a Reading the fourteen failures

One command, GPU-free, prints the exception class and the last `PLANNING i/j` line of every grid log, plus the full tail of
two representative failures:

```bash
cd ~/dd2610-mpd-weak-priors
for f in ~/iso_logs/iso_ours2_*.log; do
  e=$(grep -oE "OutOfMemoryError|RuntimeError|ValueError|AssertionError|FileNotFoundError|KeyError|TypeError|NaN" "$f" | tail -1)
  p=$(grep -oE "PLANNING [0-9]+/[0-9]+" "$f" | tail -1)
  m=$(grep -oE "[0-9.]+ GiB already allocated" "$f" | tail -1)
  printf '%-58s %-18s %-16s %s\n' "$(basename "$f" .log)" "${e:-ok}" "${p:-no-planning}" "${m:--}"
done | sort
ls results/grid_ours/*/args_inference.yaml | wc -l        # 35 rows
for d in results/grid_ours/*/; do [ -f "$d/args_inference.yaml" ] || echo "no yaml: $d"; done
tail -30 ~/iso_logs/iso_ours2_planar2link_false_cvae_prior_then_guide_bspline.log
tail -30 ~/iso_logs/iso_ours2_narrow2d_true_cvae_bspline.log
```

Read it as: `OutOfMemoryError` + a `GiB already allocated` line means fragmentation/retention (the §3.3 family, retry with
`PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6,max_split_size_mb:64` or accept the `n`); anything else —
`FileNotFoundError`, `KeyError`, `NaN` — is a configuration bug in the merged `results/models_all_2d` tree and must be fixed
before any of those rows is quoted.

**What it printed (2026-12-06 19:15) — two different failures, and neither is the one §3.3 documented.**

* **13 OOMs, all of them at `≈7.97 GiB already allocated`**, against 16.6 GiB in the released grid. The growth per context is
the same (~0.19 GiB: 7.98 GiB at context 43 vs 16.6 GiB at 91), but our runs break at half the footprint — that is a single
large allocation failing on an already fragmented reserve, not a capacity wall. Where each one stops:
  `simple2d × {false,true} × mpd` at 86; `narrow2d/false` `diffusion_prior` at 22 and `mpd` at 49; `narrow2d/true` `mpd` at 86;
  `planar2link × {false,true} × {cvae,diffusion,gp}_prior_then_guide` at 43 (all six); `planar2link × {false,true} × mpd` at 60.
* **1 `FileNotFoundError`** — `narrow2d/true/cvae`: `cfgs/tmp/config_EnvNarrowPassageDense2D-RobotPointMass2D_00-0000.yaml`
  did not exist. `launch_inference.py` starts with `shutil.rmtree(INFERENCE_DIR/cfgs/tmp)`, so two launchers running at the
  same time delete each other's configs. The timestamps prove the collision: the run started 18:34:50, while the aborted
  `expandable_segments` fix loop was launching, and its `results/iso_ours2_fix_*` output dirs are still in
  `results/grid_ours/` (that is why the folder count is 38 for 36 configurations). Nothing to do with the models: re-running
  that one configuration alone gives 100 contexts.

**Operational rule:** never run two `launch_inference.py` invocations at once on this box — E4 arms and retries go strictly
one after the other, one process per experiment as in §3.3.

**Own models vs released models** (`task/extra/planner`, `d_succ` / `d_valid`, ours − released): on the 29 configurations
where both sides have the same `n`, `|Δsuccess| ≤ 0.08` and `|Δvalid| ≤ 0.045`, and the three rows at +0.07/+0.08 success
(`narrow2d/false/cvae`, `simple2d/true/diffusion_prior`, `planar2link/true/diffusion_prior`) move 7–8 contexts out of 100,
which is noise for a binary `success = ≥1 valid trajectory` between two independently trained models. Every larger delta
(`planar2link` guided +0.08/+0.064) sits on a row where `n` differs, i.e. it is truncation bias, not quality. Seven
configurations are absent from our table: the six `mpd`+waypoints ones (no `ddpm_waypoints`, §5.2); `narrow2d/true/cvae`
was one of them until the §3.4b retry filled it with `n=100`, so the merged CSV has 36 rows of the released 42.

`aggregate_results.py` now labels each row by the **planning task** (`model_dir_task_reference`) and prints a `prior` column:
`matched` for §3.3/§3.4 rows, the prior's task for §3.5 rows. Without that an E4 row would be filed under the prior's task,
since `task` used to be parsed out of `model_dir`, which for a cross-domain run is the prior's folder.

Diff the two CSVs on `task/extra_objects/planner_alg/model_selection` — a large divergence from
`results/e1_e3_released.csv` points at a configuration error (wrong validation contexts, representation or model folder),
not at the retraining, because our weights sit ~5 % from the released ones (§2).

### 3.4b Retry outcome — historical, superseded by §3.4c

One allocator-tuned retry of all fourteen failures, strictly one process at a time (the `cfgs/tmp` wipe forbids parallel
launchers, §3.4a), each with `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6,max_split_size_mb:64` and its own
output folder `results/fix_<task>_<extra>_<planner>`; then aggregate and merge on `(task, extra_objects, planner, repr)`
keeping the row with the larger `n_contexts`:

```bash
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6,max_split_size_mb:64
# 14 × launch_inference.py, one after another, logs in ~/iso_fix_logs/
mkdir -p results/grid_ours_fix && mv results/fix_* results/grid_ours_fix/
python experiments/aggregate_results.py results/grid_ours_fix --csv results/e1_e3_ours_fix.csv
# inline merge -> results/e1_e3_ours_merged.csv (prints the rows still short of 100)
```

`e1_e3_ours_fix.csv` holds all 36 rows (a failed run still writes its partial `.pt` files), so the merge is a plain
larger-`n` choice per configuration.

**Two fixed, twelve not.** `narrow2d/true/cvae` (the `FileNotFoundError` row) and `narrow2d/false/diffusion_prior` now reach
`PLANNING 100/100`; `narrow2d/false/mpd` improved from 48 to 85 contexts but still exits 1 at context 86. The other eleven
stop at exactly the same context as the first attempt — 86 (×4), 60 (×2), 43 (×6) — at the same `7.98 GiB already
allocated`, i.e. §3.4a is confirmed: a large allocation failing inside an already fragmented reserve, not a capacity wall.
64 MiB splits do not cure it, so there is **no second retry**; the remaining time goes to E4. The `FileNotFoundError` row
running to completion alone on the box also confirms the §3.4a collision reading.

`results/e1_e3_ours_merged.csv` was the own-model grid of that day: 36 configurations, 24 at `n=100`, 12 truncated.
**Superseded 2026-12-07 by §3.4c**: all 42 configurations, waypoints included, are now `n=100` in
`results/e1_e3_ours_merged_n100.csv`. Read §3.4, §3.4a and §3.4b as the record of how the fragmentation rows were
diagnosed, not as the table to quote.

| Configuration | `n` | Why |
| --- | --- | --- |
| `simple2d × {false,true} × mpd` | 85 / 85 | OOM at context 86 |
| `narrow2d × {false,true} × mpd` | 85 / 85 | OOM at context 86 (`false` row 48 → 85 after the retry) |
| `planar2link × {false,true} × mpd` | 59 / 59 | OOM at context 60 |
| `planar2link × {false,true} × {cvae,diffusion,gp}_prior_then_guide` | 42 (all six) | OOM at context 43 |
| the other 24 rows | 100 | — |

The six `mpd`+waypoints configurations stay absent by design (no `ddpm_waypoints`, §5.2), so the own-model grid is 36 rows
of the released 42. Still true after the retry: do not compare a truncated row with a released `n=90` row on `success`
alone — quote `valid` and `n` side by side.

### 3.4c The n=100 grid (2026-12-07) — the table to quote

The 42 configurations of §3.3 re-run with our nine 600k models, 100 contexts each:

```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 \
python experiments/launch_inference.py --models-dir results/models_all_2d --n-contexts 100 \
    --exp-name own_n100 > ~/iso_logs/own_n100.log 2>&1
```

**One OOM poisons the whole process.** 30 configurations reached 100 contexts (3 000 result files), then
`planar2link/false/cvae_prior_then_guide` hit `torch.cuda.OutOfMemoryError` at context **52** (8.00 GiB allocated, 4 MiB
free, 9.05 GiB reserved) and every configuration after it failed at `GenerativeOptimizationPlanner.__init__ → warmup`.
That second failure is not the configuration: the sequential local launcher runs all 42 experiments in **one** process
(§3.3), and the dead experiment's traceback keeps its ~8 GiB alive, so nothing can start afterwards. An OOM at 8 GiB is a
single large allocation failing on a fragmented reserve, not a capacity wall — which is why re-running the same
configuration alone works. Same lesson as §3.4a, now over the whole grid: one process per experiment.

The remaining **14** configurations (7 per extra-object setting: `planar2link × {false,true} × {cvae, gp_prior_then_guide,
cvae_prior_then_guide, diffusion_prior, diffusion_prior_then_guide, mpd}` plus `mpd`+waypoints) were re-launched **one
process each**, `--exp-name n100b_<task>_<extra>_<planner>_<rep>`, and all 14 printed `EXIT=0 saved=100` — including
`planar2link/false/cvae_prior_then_guide`, the configuration that died at 52 inside the shared process. The 52-context stop
was process state, not a memory ceiling of that planner.

Merging needs care: the trees are **nested one directory per experiment key**
(`<exp_name>_<timestamp>/dataset_subdir___X/extra_objects_B/planner_alg_P/model_selection_R/`), `aggregate_results.py`
takes a **single** root and `rglob`s it, and it does **not** deduplicate — the two `planar2link/false` configurations the
first tree already held had to be moved out (`~/stale_planar2link/`) before folding the 14 trees in, or the CSV would have
carried duplicate rows. The merge that was used walks every tree and keeps the row with the larger `n`:

```bash
python - <<'PY'
import csv, sys
from pathlib import Path
sys.path.insert(0, "experiments")
from aggregate_results import summarize
roots = [Path("results/own_n100_2026-12-07_09-36-29")] + sorted(Path("results").glob("n100b_*"))
seen = {}
for root in roots:
    for y in sorted(root.rglob("args_inference.yaml")):
        s = summarize(y.parent)
        if s["n_contexts"]:
            k = (s["task"], s["extra_objects"], s["planner"], s["repr"], s["prior_task"])
            if k not in seen or s["n_contexts"] > seen[k]["n_contexts"]:
                seen[k] = s
rows = sorted(seen.values(), key=lambda s: (s["task"], s["extra_objects"], s["planner"], s["repr"]))
with open("results/e1_e3_ours_merged_n100.csv", "w", newline="") as fp:
    w = csv.DictWriter(fp, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(len(rows), "rows;", sum(r["n_contexts"] != 100 for r in rows), "not at n=100")
PY
```

It printed `42 rows; 0 not at n=100`, and the CSV has 42 distinct `(task, extra_objects, planner, repr)` keys. §4.2 is that
table.

Provenance note: the guided planners feed the FK position into the cost as `q_traj_pos_aux_fk = q_traj_pos_aux.detach()`
(`../mpd-splines-public/mpd/inference/cost_guides.py`, both call sites). That detach is uncommitted in this checkout and was
proven inert before any number above was quoted: a repeat of the patched code at 85 contexts reproduced the metrics exactly
("identical"), and a controlled A/B with the detach removed at 60 contexts was identical too. The ~1e-4 difference against
the older `n=85` CSV row is attributed to the older run's memory-pressure state changing kernel/reduction choices, not to
the patch.

### 3.5 E4 cross-domain ("weak") prior

One planner per process, as in the grid: CUDA memory is retained between experiments inside one process. The released
2M-step models are the natural priors here; add `--models-dir results/models_all_2d` to run the same arms with ours.

```bash
for pair in "narrow2d simple2d" "simple2d narrow2d"; do set -- $pair; TASK=$1; PRIOR=$2
  for extra in false true; do for planner in diffusion_prior diffusion_prior_then_guide mpd; do
    CUDA_VISIBLE_DEVICES=0 python experiments/launch_inference.py --tasks $TASK --prior-task $PRIOR \
      --planners $planner --representations bspline --extra-objects $extra \
      --exp-name e4_${TASK}_from_${PRIOR} 2>&1 | tail -3
  done; done
done
```

12 runs (both directions × 2 extra-object settings × 3 planners), ≈1 min each. The matched-prior rows are already in
`results/grid_released/` (and now in `results/grid_ours/`), so E4 only needs the cross arms.

Before E4 runs, sync the three uncommitted files to the cluster — `../experiments/launch_inference.py` (the `--prior-task`
flag), `../mpd-splines-public/scripts/inference/inference.py` (`args_train` from `model_dir_task_reference`) and
`../experiments/aggregate_results.py` (the `prior` column). The table printed for §3.4 has **no `prior` column**, which is how
we know the cluster is still running the old aggregation; with the old script an E4 row is filed under the *prior's* task
and the CSV silently loses the cross-domain label.
Sanity check before trusting a row: the log must print `[E4] <task> with the <prior> prior: weights from .../<prior env>-...`
and the `q_pos_start` values must be the planning task's, not the prior's — otherwise `model_dir_task_reference` did not
take effect.

### 3.6 Aggregation fix

`../experiments/aggregate_results.py` is patched to `torch.load(..., weights_only=False)`: on PyTorch ≥ 2.6 the new
`weights_only=True` default cannot unpickle the `DotMap` in the result files. Aggregation must run under the project
env (base `/opt/conda` Python 3.11 has no `dotmap`).

### 3.7 The 3D row: `EnvWarehouse` with the released weights (2026-12-09)

The last row of §2.2 is the paper's 3D Panda environment, run with the **released** weights only (no 2D model stands in
for it). The 21 GB archive was unpacked on the cluster and the per-folder data symlinks repaired; a smoke test then
loaded the Warehouse dataset in ~1 s and planned 10 samples, with `n_tasks: 456726` and a 445 307 / 11 419 train/val
split. The 14 configurations are the six planners × B-spline × 2 extra-object settings plus `mpd`+waypoints × 2, one
operating-system process each (§3.3), `--n-contexts 100 --n-samples 100`:

```bash
for extra in false true; do for planner in cvae diffusion_prior gp_prior_then_guide cvae_prior_then_guide \
                                                  diffusion_prior_then_guide mpd; do
  CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 \
  python experiments/launch_inference.py --tasks warehouse --planners $planner --representations bspline \
    --extra-objects $extra --exp-name wh_${extra}_${planner}_bspline > ~/iso_logs/wh_${extra}_${planner}.log 2>&1
  echo "$extra $planner EXIT=$? $(grep -oE 'PLANNING [0-9]+/[0-9]+' ~/iso_logs/wh_${extra}_${planner}.log | tail -1)"
done; done   # then the two mpd+waypoints runs the same way
```

**Eight of fourteen finished, six did not.** `cvae`, `diffusion_prior`, `mpd` and `mpd`+waypoints reached 100/100 for both
extra-object settings (19:16 → 19:48, ≈0.53 h). The three `*_prior_then_guide` planners stopped with
`torch.cuda.OutOfMemoryError` at context 73/100 (72/100 for `diffusion_prior_then_guide` with extra objects), inside the
guide call: `inference.py:533 → plan_trajectory → cost_guides.py:205 → :339 →
map_jacobian_from_world_to_local_world_aligned`. The message was `Tried to allocate 116.00 MiB … 16.63 GiB already
allocated, 102.00 MiB free, 18.79 GiB reserved` — 2.16 GiB of the reserve unused, so part of it is fragmentation, but
`max_split_size_mb` 128 and 64 both stopped at the same context, so the trigger is a real allocation peak.

**The peak scales with the sample batch, not with the context.** The same configuration with `--n-samples 50` reached
**100/100 with no OOM** (`wh_diag_s50`). So each guide call holds one autograd graph for all 100 samples of a context, and
that graph — not the number of contexts — is what exceeds the slice.

**Fix: opt-in sample chunking in the guide.** `../mpd-splines-public/mpd/models/diffusion_models/sample_functions.py`,
`guide_gradient_steps`, now reads `MPD_GUIDE_CHUNK_SIZE` (default `0` = upstream behaviour, one call for the whole
batch). When set, it calls the guide on groups of that many samples, slices `hard_conds` / `t` / `model_var` per group,
detaches each group's output and concatenates. This is sound because every cost and every step of
`project_hierarchical_gradients_fast` is per sample — nothing mixes samples — and no downstream computation
differentiates through the guide output, which only feeds the sampling loop.

**Checked for equality before use**, 2D `simple2d`, `gp_prior_then_guide`, 10 contexts × 100 samples, chunking off against
chunk size 25: `n_contexts` 10, `success` 1.000, `valid` 0.710, path length 1.779634, smoothness 12.971127, diversity
30.474943 — **all six identical to six decimals** (difference 0). The six guided Warehouse configurations then re-ran with
`MPD_GUIDE_CHUNK_SIZE=25` and all printed `EXIT=0 PLANNING 100/100` (21:55 → ≈22:20, ≈0.42 h). The eight earlier
configurations keep the unchunked path; the A/B above is what makes that mixture safe.

Merged on `(task, extra_objects, planner, repr, prior_task)`, keeping the row with the larger `n`, so the 73-context
partial trees lose to the 100-context ones; the probe trees (`wh_diag_s50`, `wh_s64`) are excluded by the `wh_[ft]*`
pattern:

```bash
python - <<'PY'
import csv, sys
from pathlib import Path
sys.path.insert(0, "experiments")
from aggregate_results import summarize
base = Path("results/inference_e1_e3_warehouse_2026-12-09_19-01-06")
roots = ([base] if base.exists() else []) + sorted(Path("results").glob("wh_[ft]*"))
seen = {}
for root in roots:
    for y in sorted(root.rglob("args_inference.yaml")):
        s = summarize(y.parent)
        if s["n_contexts"]:
            k = (s["task"], s["extra_objects"], s["planner"], s["repr"], s["prior_task"])
            if k not in seen or s["n_contexts"] > seen[k]["n_contexts"]:
                seen[k] = s
rows = sorted(seen.values(), key=lambda s: (str(s["extra_objects"]), s["planner"], s["repr"]))
with open("results/e1_e3_warehouse_released_n100.csv", "w", newline="") as fp:
    w = csv.DictWriter(fp, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(len(rows), "rows;", sum(r["n_contexts"] != 100 for r in rows), "not at n=100")
PY
```

It printed `14 rows; 0 not at n=100`. Table (released weights, 100 contexts × 100 samples; `t` = seconds per context):

| extra | planner | repr | success | valid | path length | smoothness | diversity | t |
|---|---|---|---|---|---|---|---|---|
| no | `cvae` | bspline | 0.970 | 0.526 | 5.83 | 36.3 | 50.9 | 0.00 |
| no | `cvae_prior_then_guide` | bspline | 0.970 | 0.706 | 6.16 | 42.0 | 68.8 | 1.69 |
| no | `diffusion_prior` | bspline | 0.970 | 0.603 | 5.39 | 52.0 | 60.3 | 0.10 |
| no | `diffusion_prior_then_guide` | bspline | 0.960 | 0.884 | 5.54 | 39.9 | 86.7 | 1.78 |
| no | `gp_prior_then_guide` | bspline | 0.820 | 0.631 | 5.06 | 39.4 | 77.5 | 1.74 |
| no | `mpd` | bspline | 0.970 | 0.873 | 5.61 | 39.0 | 86.2 | 1.21 |
| no | `mpd` | waypoints | 0.970 | 0.905 | 5.64 | 32.9 | 90.2 | 1.20 |
| yes | `cvae` | bspline | 0.890 | 0.184 | 6.04 | 38.3 | 20.8 | 0.00 |
| yes | `cvae_prior_then_guide` | bspline | 0.970 | 0.549 | 6.44 | 55.7 | 53.7 | 2.10 |
| yes | `diffusion_prior` | bspline | 0.830 | 0.209 | 5.55 | 52.5 | 28.4 | 0.10 |
| yes | `diffusion_prior_then_guide` | bspline | 0.970 | 0.682 | 5.95 | 56.1 | 67.1 | 2.19 |
| yes | `gp_prior_then_guide` | bspline | 0.700 | 0.462 | 5.26 | 51.9 | 67.6 | 2.10 |
| yes | `mpd` | bspline | 0.960 | 0.739 | 6.05 | 56.5 | 75.5 | 1.28 |
| yes | `mpd` | waypoints | 0.950 | 0.722 | 6.08 | 46.5 | 74.8 | 1.27 |

The `t = 0.00` of `cvae` is real: the CVAE decodes in a few milliseconds, below the printed resolution.

---

## 4. Results (released and own models, 100 × 100)

### 4.1 Released models (42 configurations)

Columns are the ones `aggregate_results.py` emits: `success` (per context: 1 if **at least one** of the 100 samples is
collision-free and within joint/velocity/acceleration limits — `tasks.py:434`), `valid` (mean fraction of the 100
samples that are valid — `tasks.py:418`), plus path length, smoothness, diversity (Vendi) and time on the valid ones.
Full tables: `results/e1_e3_released_n100.csv` — 42 rows, every one at `n=100`, after the six `planar2link` guided rows
stopped at 90 contexts in the first run and were re-run (§3.3); `results/e1_e3_released.csv` is that truncated first run.

**Anchor against the paper.** Sec. IV-D reports `EnvNarrowPassageDense2D`, Dprior: 95 % → 8 % when extra objects are
added. We get **0.95 → 0.08**. That is the one 2D number the paper prints, and it reproduces exactly.

| Task | Extra | Planner | success | valid |
| --- | --- | --- | --- | --- |
| narrow2d | no | `diffusion_prior` | **0.95** | 0.238 |
| narrow2d | yes | `diffusion_prior` | **0.08** | 0.004 |
| narrow2d | yes | `cvae` | 0.02 | – |
| narrow2d | yes | `mpd` (bspline) | 0.99 | 0.299 |
| narrow2d | yes | `*_prior_then_guide` | 0.80 – 1.00 | 0.567 (`diffusion_prior_then_guide`) |
| simple2d | yes | `cvae` / `diffusion_prior` / `mpd` | 0.19 / 0.20 / **1.00** | – |

Directions that match the paper's story: MPD ≫ priors on the harder settings, cost guidance recovers most of the lost
success, MPD is more diverse than `diffusion_prior_then_guide`, and `mpd`+waypoints is more diverse but less valid than
`mpd`+bspline (E3 qualitative claim).

`success` is a very coarse statistic at 100 samples per context — with a per-trajectory validity rate of ~24 %, "at least
one valid" is ≈ 100 % by chance. Report `valid` (and diversity) whenever the claim is about sample quality; use
`success` only for the 95 % → 8 % comparison, which is defined the same way in the paper.

### 4.2 Our models: 42 configurations at n = 100

Nine 600k models (`ddpm_bspline`, `cvae_bspline`, `ddpm_waypoints` × 3 tasks) over the grid of §3.3;
`results/e1_e3_ours_merged_n100.csv` (§3.4c). Short names: `simple2d` = `EnvSimple2D-RobotPointMass2D`, `narrow2d` =
`EnvNarrowPassageDense2D-RobotPointMass2D`, `planar2link` = `EnvPlanar2Link-RobotPlanar2Link`.

| task | extra | planner | repr | n | success | valid | path length | smoothness | diversity | time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| narrow2d | no | `cvae` | bspline | 100 | 0.990 | 0.231 | 2.194 | 20.581 | 2.650 | 0.003 |
| narrow2d | no | `cvae_prior_then_guide` | bspline | 100 | 1.000 | 0.869 | 2.415 | 26.625 | 10.604 | 0.095 |
| narrow2d | no | `diffusion_prior` | bspline | 100 | 1.000 | 0.242 | 2.246 | 29.352 | 3.086 | 0.074 |
| narrow2d | no | `diffusion_prior_then_guide` | bspline | 100 | 1.000 | 0.969 | 2.343 | 25.848 | 4.965 | 0.166 |
| narrow2d | no | `gp_prior_then_guide` | bspline | 100 | 0.900 | 0.273 | 2.007 | 26.390 | 14.055 | 0.146 |
| narrow2d | no | `mpd` | bspline | 100 | 1.000 | 0.716 | 2.370 | 27.930 | 12.071 | 0.228 |
| narrow2d | no | `mpd` | waypoints | 100 | 1.000 | 0.605 | 2.406 | 26.278 | 12.434 | 0.227 |
| narrow2d | yes | `cvae` | bspline | 100 | 0.070 | 0.002 | 1.766 | 14.537 | 1.037 | 0.003 |
| narrow2d | yes | `cvae_prior_then_guide` | bspline | 100 | 1.000 | 0.466 | 2.414 | 35.008 | 6.356 | 0.099 |
| narrow2d | yes | `diffusion_prior` | bspline | 100 | 0.090 | 0.006 | 1.771 | 22.542 | 1.384 | 0.073 |
| narrow2d | yes | `diffusion_prior_then_guide` | bspline | 100 | 1.000 | 0.539 | 2.426 | 36.755 | 3.798 | 0.170 |
| narrow2d | yes | `gp_prior_then_guide` | bspline | 100 | 0.800 | 0.161 | 2.138 | 35.520 | 11.667 | 0.150 |
| narrow2d | yes | `mpd` | bspline | 100 | 1.000 | 0.297 | 2.537 | 42.606 | 12.876 | 0.232 |
| narrow2d | yes | `mpd` | waypoints | 100 | 0.980 | 0.219 | 2.594 | 43.644 | 11.609 | 0.230 |
| planar2link | no | `cvae` | bspline | 100 | 0.970 | 0.693 | 5.442 | 41.226 | 2.048 | 0.003 |
| planar2link | no | `cvae_prior_then_guide` | bspline | 100 | 1.000 | 0.931 | 5.902 | 42.408 | 3.281 | 1.211 |
| planar2link | no | `diffusion_prior` | bspline | 100 | 1.000 | 0.636 | 5.488 | 51.124 | 9.119 | 0.082 |
| planar2link | no | `diffusion_prior_then_guide` | bspline | 100 | 1.000 | 0.986 | 5.684 | 40.119 | 6.155 | 1.338 |
| planar2link | no | `gp_prior_then_guide` | bspline | 100 | 0.450 | 0.303 | 4.098 | 21.040 | 16.308 | 1.228 |
| planar2link | no | `mpd` | bspline | 100 | 1.000 | 0.943 | 5.698 | 38.857 | 7.769 | 1.254 |
| planar2link | no | `mpd` | waypoints | 100 | 1.000 | 0.920 | 5.731 | 35.665 | 12.678 | 1.257 |
| planar2link | yes | `cvae` | bspline | 100 | 0.860 | 0.482 | 5.093 | 35.993 | 1.710 | 0.003 |
| planar2link | yes | `cvae_prior_then_guide` | bspline | 100 | 0.970 | 0.733 | 5.313 | 35.627 | 2.839 | 1.460 |
| planar2link | yes | `diffusion_prior` | bspline | 100 | 0.910 | 0.474 | 5.235 | 47.181 | 6.983 | 0.074 |
| planar2link | yes | `diffusion_prior_then_guide` | bspline | 100 | 0.970 | 0.811 | 5.259 | 35.163 | 4.708 | 1.363 |
| planar2link | yes | `gp_prior_then_guide` | bspline | 100 | 0.590 | 0.415 | 3.991 | 21.119 | 16.362 | 1.743 |
| planar2link | yes | `mpd` | bspline | 100 | 0.970 | 0.762 | 5.277 | 34.223 | 6.492 | 1.648 |
| planar2link | yes | `mpd` | waypoints | 100 | 0.970 | 0.724 | 5.299 | 33.507 | 10.217 | 1.718 |
| simple2d | no | `cvae` | bspline | 100 | 0.980 | 0.430 | 1.907 | 12.482 | 1.760 | 0.003 |
| simple2d | no | `cvae_prior_then_guide` | bspline | 100 | 1.000 | 0.915 | 1.998 | 14.434 | 4.813 | 0.095 |
| simple2d | no | `diffusion_prior` | bspline | 100 | 0.980 | 0.504 | 1.930 | 16.397 | 2.087 | 0.073 |
| simple2d | no | `diffusion_prior_then_guide` | bspline | 100 | 1.000 | 0.985 | 1.959 | 14.424 | 2.558 | 0.165 |
| simple2d | no | `gp_prior_then_guide` | bspline | 100 | 1.000 | 0.671 | 1.842 | 14.524 | 28.023 | 0.147 |
| simple2d | no | `mpd` | bspline | 100 | 1.000 | 0.928 | 1.991 | 15.347 | 7.141 | 0.225 |
| simple2d | no | `mpd` | waypoints | 100 | 1.000 | 0.766 | 2.034 | 11.409 | 8.890 | 0.225 |
| simple2d | yes | `cvae` | bspline | 100 | 0.180 | 0.022 | 1.692 | 10.140 | 1.096 | 0.003 |
| simple2d | yes | `cvae_prior_then_guide` | bspline | 100 | 1.000 | 0.647 | 2.055 | 20.537 | 4.157 | 0.099 |
| simple2d | yes | `diffusion_prior` | bspline | 100 | 0.270 | 0.022 | 1.907 | 16.486 | 1.260 | 0.074 |
| simple2d | yes | `diffusion_prior_then_guide` | bspline | 100 | 0.980 | 0.640 | 2.034 | 21.711 | 2.556 | 0.170 |
| simple2d | yes | `gp_prior_then_guide` | bspline | 100 | 1.000 | 0.475 | 1.910 | 19.631 | 22.124 | 0.150 |
| simple2d | yes | `mpd` | bspline | 100 | 1.000 | 0.702 | 2.163 | 25.313 | 17.139 | 0.232 |
| simple2d | yes | `mpd` | waypoints | 100 | 1.000 | 0.557 | 2.261 | 25.247 | 20.428 | 0.232 |

**The retraining is faithful where the released table can be checked** (released → ours). The paper's only printed 2D
number, `EnvNarrowPassageDense2D` Dprior **95 % → 8 %** with extra objects, comes out **1.00 → 0.09** (valid 0.238 → 0.242
and 0.004 → 0.006) — the same collapse to near-zero validity. Elsewhere: `narrow2d`+extra `mpd` valid 0.299 → 0.297;
`narrow2d`+extra `diffusion_prior_then_guide` 0.567 → 0.539; `simple2d`+extra `cvae` / `diffusion_prior` success 0.19 / 0.20
→ 0.18 / 0.27; `planar2link` `gp_prior_then_guide` success / valid / path / smoothness / diversity 0.45 / 0.303 / 4.10 /
21.04 / 16.31 → 0.450 / 0.303 / 4.098 / 21.040 / 16.308, i.e. identical to three decimals in every column. Both published
oddities — modest success at a diversity several times the other planners', and validity pinned at ≈0.30 — reappear under
independently trained weights, so they are properties of the planner and the environment, not of a particular trained model.

**Two readings stay as they are.** (i) `diffusion_prior_then_guide` beats `mpd` on `valid` in 5 of 6 settings (only
`simple2d`+extra goes the other way, 0.640 vs 0.702), and `cvae_prior_then_guide` beats it on both `narrow2d` settings
(0.869 vs 0.716, 0.466 vs 0.297) — on full `n=100` rows, so this is the protocol (cost guidance recovers validity that
MPD's diversity-seeking sampling trades away), not truncation. (ii) `planar2link` costs 1.2–1.7 s per context against
0.07–0.17 s elsewhere, because its 2-link collision checks dominate, not the sampler.

**What still differs from the released side:** only the training budget — our models are 600k steps against the paper's
2M. Both tables are 42 rows at `n=100` (§3.3, §3.4c). The equal-`n` diff has now been run on the two 100-context tables
(§5.1): 42 shared keys, `valid` mean |Δ| 0.014 with 39/42 rows within 0.05, `success` mean |Δ| 0.012 — the same grid on the
same contexts, so the only difference left is 600k against the paper's 2M.

### 4.3 E3: B-spline vs waypoints, both at 600k

E3 needs matched training steps, which is why `ddpm_waypoints` went to 600k (§3.2c) instead of the 150k originally
planned. The B-spline rows are the `mpd`/bspline rows of §4.2; the waypoint rows are `results/e3_ours_waypoints.csv`
(`results/grid_e3_wp/`, six runs, all `EXIT=0` at 100 contexts).

| task | extra | valid bs / wp | diversity bs / wp | smoothness bs / wp | path length bs / wp |
|---|---|---|---|---|---|
| simple2d | no | **0.928** / 0.766 | 7.141 / **8.890** | 15.347 / **11.409** | 1.991 / 2.034 |
| simple2d | yes | **0.702** / 0.557 | 17.139 / **20.428** | 25.313 / **25.247** | 2.163 / 2.261 |
| narrow2d | no | **0.716** / 0.605 | 12.071 / **12.434** | 27.930 / **26.278** | 2.370 / 2.406 |
| narrow2d | yes | **0.297** / 0.219 | **12.876** / 11.609 | **42.606** / 43.644 | 2.537 / 2.594 |
| planar2link | no | **0.943** / 0.920 | 7.769 / **12.678** | 38.857 / **35.665** | 5.698 / 5.731 |
| planar2link | yes | **0.762** / 0.724 | 6.492 / **10.217** | 34.223 / **33.507** | 5.277 / 5.299 |

Reading, at equal 600k steps: `valid` favours B-splines in **6/6** settings, diversity favours waypoints in **5/6**
(`narrow2d`+extra is the exception, 12.876 vs 11.609), and waypoint path lengths run 0.4–4.5 % longer. The smoothness
expectation in §2.1 of the proposal — B-splines give smoother trajectories — holds only on `narrow2d`+extra (42.606 vs
43.644); on the other five settings the waypoint representation has the lower smoothness sum. Report that as it is: at
600k the B-spline advantage is validity and path length, and the smoother-trajectory claim does not reproduce on these
three tasks.

### Three readings to check before quoting

1. `narrow2d`, extra objects: `diffusion_prior_then_guide` valid **0.567 > mpd 0.299**. Real in our table; needs to be
   reported as-is (and explained, not dropped).
2. `planar2link`, `gp_prior_then_guide`: success 0.45, path length 4.10, diversity 16.3 — looks degenerate, and our 600k
   models land on the same three numbers. Inspect a few plans before it goes into a figure.
3. Equal `n`: both tables are 42 rows at `n=100`, so any delta that goes into the report must be computed between
   `results/e1_e3_released_n100.csv` and `results/e1_e3_ours_merged_n100.csv`, not from the pre-retry diff in §3.4a.

---

## 5. Open items, in the order they should be done

1. **Own-model grid — ✅ closed 2026-12-07** (§3.4c): `results/e1_e3_ours_merged_n100.csv`, **42/42 configurations, every
   row `n=100`**, from nine 600k models. The truncations of §3.4/§3.4b and the missing waypoint rows no longer exist in our
   table. **Equal-`n` diff — ✅ closed**: `results/e1_e3_released_n100.csv` against the merged CSV gives **42 shared keys, 0
   released-only, 0 ours-only**, so the grid and the contexts match exactly and the only difference left is the training
   budget. Per row: `success` identical in 25/42, mean |Δ| 0.012 (median 0.000, max 0.08); `valid` identical in 9/42, within
   0.02 in 31/42 and within 0.05 in 39/42, mean |Δ| 0.014 (median 0.006, max 0.082) and unbiased — 14 rows higher, 19 lower,
   9 equal, mean signed Δ −0.003. Per-task `valid` MAE: `narrow2d` 0.007, `planar2link` 0.015, `simple2d` 0.019. Three rows
   move by ≥0.05 on `valid`: `planar2link`+extra `cvae_prior_then_guide` 0.791 → 0.733, and `mpd`+waypoints on `simple2d`
   0.848 → 0.766 (no extra) and 0.616 → 0.557 (extra) — the waypoint model is where 600k against 2M shows most. The five
   `success` gaps ≥0.05 are all *up* on our side and all on the ungated prior samplers (`cvae`, `diffusion_prior`), where
   `success` = "at least one of the 100 samples is valid" is a threshold statistic on a steep part of the curve: at `valid`
   ≈0.23 it is already ≈1.00 by chance (0.91 → 0.99, 0.95 → 1.00) and at `valid` ≈0.02 it sits near zero (0.02 → 0.07,
   0.20 → 0.27), with the fifth, `planar2link`+extra `diffusion_prior`, moving 0.84 → 0.91 at `valid` 0.46. Not a quality
   difference — which is why the report quotes `valid`. Nothing in §4 changes: §4.3 compares our two arms to each other and
   the 95 % → 8 % anchor is untouched.
2. **`ddpm_waypoints` × 3 — ✅ closed 2026-12-07** (§3.2c): trained at **600k**, not 150k, so all nine 2D models sit at the
   same step count and E3's own-model arm is a matched-step comparison (§4.3) rather than a trend. Cost: 5 h 24 min of wall
   clock, measured from the checkpoint ladder (§3.2c) — ≈31 steps/s per process, the largest single item in the ledger at
   the top of this file, just ahead of the CVAE batch's 5.2 h.
3. **OOM rows — ✅ closed 2026-12-07.** None of our rows is truncated any more: the configuration that died at 52 contexts
   inside the shared process reaches 100 alone (§3.4c), so the whole fragmentation family of §3.4/§3.4b is historical and
   the allocator knob needs no further work. The six *released* `planar2link` guided rows that stopped at 90 contexts were
   then re-run the same way, one process each: **six `EXIT=0 saved=100`**, merged into
   `results/e1_e3_released_n100.csv`. The probe that settled it:
   ```bash
   PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6,max_split_size_mb:64 python experiments/launch_inference.py \
       --tasks planar2link --planners cvae_prior_then_guide --representations bspline \
       --extra-objects false --exp-name iso_rel_fix
   find results -path '*iso_rel_fix*' -name 'results_single_plan-*.pt' | wc -l   # 100 ⇒ fix works
   ```
   It printed 100, which is why the six were re-run. **Both tables are now 42 rows at `n=100`** — no truncation footnote
   applies anywhere, and nothing about E1–E3 depends on it.
4. **§2.3 — ✅ closed**: one 2D dataset regenerated with OMPL RRT-Connect (`scripts/generate_data/`), 10 000 trajectories,
   compared against the released one (path length 1.279 ± 0.634 vs 1.286 ± 0.665). A data-fidelity check only: every
   training run above used the released datasets, so no result depends on it.
5. **E4** — implemented, not yet run (≈15 min of inference). Sync the three uncommitted files to the cluster, sanity-run one
   arm, then the 12-arm loop in §3.5, never overlapping another launcher.
6. **Panda row — ✅ closed 2026-12-09** (§3.7): `results/e1_e3_warehouse_released_n100.csv`, **14/14 configurations at
   `n=100`**, released weights only. The three guided planners needed `MPD_GUIDE_CHUNK_SIZE=25` to fit the slice; a 2D A/B
   shows the chunked guide returns the same metrics to six decimals.

---

## 6. Blockers

* **E4 design — resolved 2026-12-05, implemented 2026-12-06 (not a blocker).** Extracting the proposal text with `pdftotext` produces no output on
  the cluster (local `pypdf` worked), so the definition below rests on that extracted text plus Jia et al.'s README. The extraction that was attempted:
  ```bash
  pdftotext -layout docs/proposal_group75.pdf /tmp/prop.txt && sed -n '/E4/,/E5/p' /tmp/prop.txt | head -80
  ```
  Implementation also needs a `--dataset-subdir` / `--dataset-file-merged` override in `../experiments/launch_train.py` plus
  a subsampling script: there is no `n_traj_max`, and `mpd/utils/loaders.py:176` splits all task ids. There is **no task-count ladder in the proposal** — no 500 / 2,000 / 8,000 — that was my own working
  assumption, now withdrawn. The text says only: "E4 (extension): MPD with the weak diffusion priors of [Jia+26], compared
  with the original priors", with "no additional datasets", the five [Car+25] metrics and "the code of [Jia+26] for the weak
  priors". Extraction that works: `pypdf` in the local checkout (5.2 KB of text); the cluster's `pdftotext` returns nothing.
* **What "weak prior" means in [Jia+26]** (from `../third_party/weak-diffusion-priors/README.md`): their example is
  `weak_recon.py --task inpainting --dataset celeba --model church` — the prior is trained on a **different domain** from
  the reconstruction target, and their guidance compensates for the mismatch. Mapped to planning: **plan in `narrow2d`
  with a prior trained on `simple2d`** (same `pointmass2d` state space and normalisation, different obstacle domain), with
  and without cost guidance, against the matched narrow2d prior. Training cost: zero — the three 600k priors exist.
  **Implemented 2026-12-06**: `--prior-task` in `../experiments/launch_inference.py`, plus a `model_dir_task_reference` key that
  `mpd/inference/inference.py` uses to build the planning task while the weights come from `model_dir_*` (the pickled model
  carries its own architecture, so a different control-point count fails loudly at warmup instead of silently). Two choices to
  state in the report: the planning task keeps **its own normalisation** (the dataset normaliser is built from
  `dataset_subdir`'s data, i.e. the target's, whereas Jia et al. keep the prior's), and the train/val index files are read
  from the planning task's folder (`model_dir=args_train_dir`) rather than the prior's, which would index the wrong dataset.
  Inference only: ≈15 min for 2 directions × 2 extra-object settings × 3 planners, no training cost.
* **Panda row — resolved 2026-12-09** (§3.7). The 21 GB archive is unpacked on the cluster. What the row needed on top of
  the data was memory headroom in the guide call, not a smaller protocol: sample chunking in `guide_gradient_steps`
  (`MPD_GUIDE_CHUNK_SIZE`) lets the 100-sample configurations fit.

---

## 7. Housekeeping before any commit

* `mpd_data_2d_and_models.tar.gz` (1.4 GB) is staged-by-accident material: unstage it and git-ignore `../data_public` and
  `.DS_Store`.
* `results/` and `data/` stay git-ignored; copies of every CSV quoted here and in `results.md` are committed in
  `docs/tables/`, so the report can name a file instead of restating a table.
* HEAD is `1380187` on `main`. The 3D row and the chunking patch are uncommitted in the working tree; nothing is pushed.

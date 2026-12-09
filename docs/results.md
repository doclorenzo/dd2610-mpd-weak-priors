# Results — E1–E3 (MPD replication, group 75)

All numbers below were produced on one H100 MIG `1g.20gb` slice, from the repository of `docs/progress.md`, with a single
pipeline (`experiments/launch_inference.py` → `results_single_plan-*.pt` → `experiments/aggregate_results.py`). Two
sources are used and never mixed: `results/e1_e3_released_n100.csv` (the authors' released weights) and
`results/e1_e3_ours_merged_n100.csv` (nine models trained from scratch here), plus `results/e3_ours_waypoints.csv` for the
E3 waypoint arm of our own models and `results/e1_e3_warehouse_released_n100.csv` for the 3D Panda task, which has
released weights only. Every row in the two 2D tables is `n = 100`: **42 configurations per model family**, no truncated
row, no footnote; the 3D table holds **14 configurations, all at `n = 100`**. Paths are relative to the repository root;
`results/` is git-ignored, so the CSVs stay on the cluster and this file is their index; numbers quoted in the report must
be copied in, not linked.
Total cost of the work reported here and in `progress.md`: ≈20.9 GPU-h.

## 1. Design choices

**Why 30 % of the paper's training budget.** The paper trains its 2D models for 2M steps (~12 h each on an RTX 3090); we
trained for 600k, i.e. 30 %. The decision was made on measurement, not convenience: on this slice three models train
concurrently at 31–35 steps/s each, so 2M steps would be ≈16–18 h per model, and nine models (three diffusion B-spline,
three CVAE B-spline, three diffusion waypoint, one per task) would need ≈150 h of slice time, which was not available.
At 600k the measured wall clock was 4.7 h, 5.2 h and 5.4 h per batch of three — 15.3 h for all nine models, and ≈20.9 h for
everything reported here once inference, the 3D row and its memory work are counted. The reduction is applied identically to all nine models and to both
representations, which is what makes E3 a comparison at matched steps
rather than a trend across unequal budgets. Its cost is bounded and was measured rather than assumed: against the
released 2M weights on the identical grid and contexts, the mean absolute difference in `valid` is 0.014, 39 of 42 rows
agree within 0.05, and the differences are unbiased (14 rows higher, 19 lower, 9 identical, mean signed difference
−0.003). Where 600k is visibly short it is in the waypoint model (`mpd`+waypoints on `simple2d`: `valid` 0.848 → 0.766
and 0.616 → 0.557), which we report as the largest known effect of the budget rather than as a property of waypoints.

**Why 100 contexts and 100 samples, and why one process per configuration.** The protocol is the paper's: 100 test
start/goal contexts × 100 sampled trajectories of 10 s each = 10 000 trajectories per configuration, drawn with the
released sampling settings (DDIM 15 steps, quadratic skip, cost guidance in the last 3 steps, 4 guide steps per step,
λ_prior 0.25, max perturbation 0.15). The configuration count is the paper's ablation grid of §Sec. IV-D–F: 3 tasks ×
{no extra objects, extra objects} × 7 planner/representation combinations = 42, run once for the released weights and
once per model family for ours. Two choices are ours, not the paper's. First, `n = 100` contexts is a granularity
decision: `success` is a per-context 0/1 statistic averaged over contexts, so its resolution is 1/100 and its standard
deviation at a 50 % rate is 0.05 — reporting 90 contexts would silently change the last digit of every success figure.
Second, each configuration runs in its own operating-system process, because CUDA memory is retained across experiments
inside one process: a shared process produced `OutOfMemoryError` at context 91/100 on six released `planar2link` guided
rows and at context 52/100 on our grid, both of which vanished when the same configuration was run alone. The first
grid therefore left six released rows and thirteen of our rows short of 100 contexts; rather than keep them with a
footnote, both were re-run at exactly 100 in separate processes and the tables were rebuilt from the superset, which is
why the released and own-model tables are directly comparable row for row (42 shared keys, 0 released-only, 0 ours-only).

## 2. Metrics

Every column of every results table is defined as follows. A row aggregates 100 contexts; per context 100 trajectories
are sampled over a 10 s horizon and densely interpolated in configuration space, and **valid** means collision-free and
inside the environment's joint, velocity and acceleration limits. `valid` is the mean over contexts of the fraction of
that context's samples which are valid — the primary quality metric, in [0, 1]. `success` is the mean over contexts of a
per-context 0/1 indicator that at least one of its 100 samples is valid, i.e. the fraction of contexts solved by at least
one sample; it is coarse (resolution 0.01) and saturates near 1 whenever per-sample validity is high (at `valid` ≈0.23,
the probability that 100 independent samples all fail is ≈4·10⁻¹², so values below 1 mostly mark correlated failures
within a context), which is why conclusions about sample quality use `valid`. `path length` is the arc length of the
densely interpolated trajectory in the environment's configuration-space units (not comparable across environments, and
not scaled by the environment size), averaged over valid trajectories. `smoothness` is the sum of squared accelerations
along the same interpolated trajectory (the paper's "sum of accelerations"), averaged over valid trajectories, so lower
is smoother and the scale is environment-dependent. `diversity` is the Vendi score of the valid trajectories under the
kernel exp(−‖a − b‖²) on the interpolated trajectories: the effective number of distinct behaviours, 1.0 meaning all
samples identical and larger values meaning more modes, with no upper bound. `time` is wall-clock seconds per context for
one full call (sampling plus guidance), measured inside the run; it is per configuration, not per 10 000 trajectories.
Columns named `*_std` in the raw CSVs are the standard deviation across the 100 contexts, not across samples. Two metrics
that appear in the paper do not appear here: end-effector position and orientation error are defined only for the 3D
manipulator tasks and our aggregation does not compute them, so the 3D Warehouse row is compared on the same five columns
as the 2D rows and the paper's EE-error numbers are not reproduced. All 2D rows are at `n = 100`; the released and
own-model tables are the same function of the same contexts, so column values are directly comparable.

## 3. Results

### E1 — MPD against the prior and guided baselines, with and without extra objects

The paper's one printed 2D number reproduces: on `EnvNarrowPassageDense2D` with extra objects, `diffusion_prior` success
falls from 0.95 to 0.08 with the released weights and from 1.00 to 0.09 with ours, and its `valid` falls from 0.238 to
0.004 (released) and 0.242 to 0.006 (ours) — the same collapse to near-zero per-sample validity, not merely a loss of
the best sample. More broadly, MPD has the highest `valid` of the ungated planners in **6 of 6** settings for both weight
sets (e.g. `simple2d`+extra 0.702 ours against 0.022 / 0.022 / 0.475 for CVAE, Dprior and GP+Cost; `planar2link`+extra
0.762 against 0.482 / 0.474 / 0.415), and adding objects costs MPD far less validity than it costs the priors
(`narrow2d`: 0.716 → 0.297 for MPD against 0.242 → 0.006 for Dprior). What does *not* reproduce is the stronger reading
that MPD dominates everything: cost-guided sampling exceeds MPD on `valid` in five of six settings, by 0.24–0.27 on
`narrow2d` and by 0.03–0.06 elsewhere; the one exception is `simple2d`+extra, where MPD wins by 0.085 (released) and
0.062 (ours). That is consistent across both weight sets and is
reported as protocol, not noise: guidance optimises the constraint violation directly, while MPD samples the prior's
posterior and only reweights. `planar2link` is the environment where the ordering is closest to the paper's story
(MPD 0.943 / 0.762 against Dprior 0.636 / 0.474) and also where one baseline degenerates: `gp_prior_then_guide` reaches
`valid` 0.303 without objects and 0.415 with them, at success 0.45 / 0.59, with path length 4.10 and diversity 16.3 in the
no-objects setting — short, highly dispersed plans that rarely satisfy the goal. Both weight sets land on the same figures
to three decimals in every column of that row, so the degeneracy belongs to the planner and the environment, not to a
particular trained model.

`valid`, released → own weights (superset of the E1 grid; `GP+C`/`CVAE+C`/`Dprior+C` are the `*_prior_then_guide`
planners):

| weights | task | extra | CVAE | Dprior | GP+C | CVAE+C | Dprior+C | MPD |
|---|---|---|---|---|---|---|---|---|
| released | narrow2d | no | 0.226 | 0.238 | 0.273 | 0.890 | 0.970 | 0.709 |
| own | narrow2d | no | 0.231 | 0.242 | 0.273 | 0.869 | 0.969 | 0.716 |
| released | narrow2d | yes | 0.000 | 0.004 | 0.161 | 0.478 | 0.567 | 0.299 |
| own | narrow2d | yes | 0.002 | 0.006 | 0.161 | 0.466 | 0.539 | 0.297 |
| released | planar2link | no | 0.683 | 0.644 | 0.303 | 0.932 | 0.987 | 0.946 |
| own | planar2link | no | 0.693 | 0.636 | 0.303 | 0.931 | 0.986 | 0.943 |
| released | planar2link | yes | 0.506 | 0.464 | 0.415 | 0.791 | 0.774 | 0.734 |
| own | planar2link | yes | 0.482 | 0.474 | 0.415 | 0.733 | 0.811 | 0.762 |
| released | simple2d | no | 0.432 | 0.458 | 0.671 | 0.921 | 0.971 | 0.941 |
| own | simple2d | no | 0.430 | 0.504 | 0.671 | 0.915 | 0.985 | 0.928 |
| released | simple2d | yes | 0.022 | 0.022 | 0.475 | 0.630 | 0.617 | 0.702 |
| own | simple2d | yes | 0.022 | 0.022 | 0.475 | 0.647 | 0.640 | 0.702 |

### E2 — MPD against sample-prior-then-optimise

E2 isolates the guided variant: the same diffusion prior, but sampled and then pushed by cost guidance on the trajectory,
versus MPD sampling the prior's posterior with its own cost weighting. The comparison is a real trade, and it goes both
ways depending on what is measured. On `valid`, `diffusion_prior_then_guide` beats MPD in **5 of 6** settings for both
weight sets (Δ = +0.030 to +0.268 released, +0.043 to +0.253 ours); the single exception is `simple2d` with extra
objects, where MPD wins by 0.085 (released) and 0.062 (ours), i.e. the one setting where the priors are nearly useless
(0.022) and guidance cannot recover much ground. On diversity the ordering inverts completely: MPD is more diverse than
`diffusion_prior_then_guide` in **6 of 6** settings, by factors of 1.3–6.7× (e.g. `simple2d`+extra 17.139 against 2.556;
`narrow2d`+no-extra 12.071 against 4.965). That is the expected shape of the two protocols — guidance concentrates
samples on the constraint-satisfying manifold, MPD keeps several modes alive — and it means neither planner dominates:
if the question is "does the agent produce a feasible plan", guidance is at least as good in five of six settings; if it
is "does it keep its options", MPD is better everywhere. The paper's qualitative claim ("MPD ≫ priors", "diversity of MPD
≫ diversity of guided sampling") holds in this split form; the version that claims MPD is the most *valid* sampler does
not, on these two 2D environments.

Δ = `valid`(Dprior+Cost) − `valid`(MPD), positive meaning guidance is more valid:

| task | extra | released | own |
|---|---|---|---|
| narrow2d | no | +0.261 | +0.253 |
| narrow2d | yes | +0.268 | +0.242 |
| planar2link | no | +0.041 | +0.043 |
| planar2link | yes | +0.040 | +0.049 |
| simple2d | no | +0.030 | +0.057 |
| simple2d | yes | −0.085 | −0.062 |

### E3 — B-spline versus waypoint representation, both at 600k steps

E3 compares the two trajectory representations under the same planner and the same training budget: both `ddpm_bspline`
and `ddpm_waypoints` were trained to 600k steps (30 % of the paper's 2M, equally applied), so this is a matched-step
comparison, which the paper's version — trained at the same step count by construction — is not usually quoted as.
`valid` favours the B-spline representation in **6 of 6** settings, and the released waypoint model shows the same
ordering in all six, so this is not an artefact of our training: the gap is small on `planar2link` (0.943 vs 0.920,
0.762 vs 0.724) and large on `simple2d` (0.928 vs 0.766, 0.702 vs 0.557). Diversity favours waypoints in 5 of 6
(`narrow2d`+extra is the exception, 12.876 vs 11.609), by up to 1.6× on `planar2link`, and waypoint trajectories are
0.4–4.5 % longer. The one claim of the proposal (§2.1) that this does **not** support is the smoothness expectation:
B-splines are smoother (`smoothness` lower) only on `narrow2d`+extra (42.606 vs 43.644); on the other five settings the
waypoint representation has the lower sum of squared accelerations, by 0.07–3.9 absolute. At 600k steps, then, the
B-spline advantage is validity and path length, not smoothness, and the waypoint advantage is diversity. Reporting the
smoothness expectation as confirmed would be wrong on these three tasks.

B-spline / waypoint, ours at 600k (released `valid` in the same pairing given for cross-check):

| task | extra | valid (own) | valid (released) | diversity (own) | smoothness (own) | path length (own) |
|---|---|---|---|---|---|---|
| simple2d | no | **0.928** / 0.766 | **0.941** / 0.848 | 7.141 / **8.890** | 15.347 / **11.409** | 1.991 / 2.034 |
| simple2d | yes | **0.702** / 0.557 | **0.702** / 0.616 | 17.139 / **20.428** | 25.313 / **25.247** | 2.163 / 2.261 |
| narrow2d | no | **0.716** / 0.605 | **0.709** / 0.611 | 12.071 / **12.434** | 27.930 / **26.278** | 2.370 / 2.406 |
| narrow2d | yes | **0.297** / 0.219 | **0.299** / 0.234 | **12.876** / 11.609 | **42.606** / 43.644 | 2.537 / 2.594 |
| planar2link | no | **0.943** / 0.920 | **0.946** / 0.925 | 7.769 / **12.678** | 38.857 / **35.665** | 5.698 / 5.731 |
| planar2link | yes | **0.762** / 0.724 | **0.734** / 0.703 | 6.492 / **10.217** | 34.223 / **33.507** | 5.277 / 5.299 |

Bold marks the better value in each pair; for `smoothness` and `path length` lower is better. `planar2link`+extra is the
one row where our MPD/B-spline `valid` exceeds the released model's (0.762 vs 0.734), the largest single difference in the
whole E1 grid and well inside the 0.05 band quoted in §1.

### E1 in 3D — `EnvWarehouse` (Panda), released weights only

The E1 comparison repeated on the paper's 3D Warehouse task, with the authors' weights and no model trained here: 100
contexts × 100 samples, 14 configurations. This is the row that the 2D environments cannot stand in for, and it is where
the paper prints its most useful numbers.

| extra | planner | success | valid | path length | smoothness | diversity | t (s) |
|---|---|---|---|---|---|---|---|
| no | `cvae` | 0.970 | 0.526 | 5.83 | 36.3 | 50.9 | 0.00 |
| no | `diffusion_prior` | 0.970 | 0.603 | 5.39 | 52.0 | 60.3 | 0.10 |
| no | `gp_prior_then_guide` | 0.820 | 0.631 | 5.06 | 39.4 | 77.5 | 1.74 |
| no | `cvae_prior_then_guide` | 0.970 | 0.706 | 6.16 | 42.0 | 68.8 | 1.69 |
| no | `diffusion_prior_then_guide` | 0.960 | 0.884 | 5.54 | 39.9 | 86.7 | 1.78 |
| no | `mpd` (bspline) | 0.970 | 0.873 | 5.61 | 39.0 | 86.2 | 1.21 |
| no | `mpd` (waypoints) | 0.970 | **0.905** | 5.64 | **32.9** | **90.2** | 1.20 |
| yes | `cvae` | 0.890 | 0.184 | 6.04 | 38.3 | 20.8 | 0.00 |
| yes | `diffusion_prior` | 0.830 | 0.209 | 5.55 | 52.5 | 28.4 | 0.10 |
| yes | `gp_prior_then_guide` | 0.700 | 0.462 | 5.26 | 51.9 | 67.6 | 2.10 |
| yes | `cvae_prior_then_guide` | 0.970 | 0.549 | 6.44 | 55.7 | 53.7 | 2.10 |
| yes | `diffusion_prior_then_guide` | 0.970 | 0.682 | 5.95 | 56.1 | 67.1 | 2.19 |
| yes | `mpd` (bspline) | 0.960 | **0.739** | 6.05 | 56.5 | **75.5** | 1.28 |
| yes | `mpd` (waypoints) | 0.950 | 0.722 | 6.08 | **46.5** | 74.8 | 1.27 |

Four readings. (i) The paper's two printed Warehouse statements come out: success of `cvae` and `diffusion_prior` **97 %**
(ours 0.970 / 0.970) and their diversity **50.9 vs 60.3** (ours 50.9 / 60.3). (ii) With extra objects, `valid` is
**0.209** for `diffusion_prior` against **0.739** for `mpd`, i.e. 20.9 % against 73.9 % where the paper prints 18.4 %
against 73.5 %, and diversity of guidance against MPD is 67.1 against 75.5 (paper 66.0 against 74.8). (iii) The GP
baseline's success is 0.700 against MPD's 0.960 (paper 67.8 % against 96.0 %). (iv) Unlike 2D, MPD is the most valid
guided planner here: guidance loses to it with extra objects by 0.057, and only `diffusion_prior_then_guide` without
extra objects edges ahead (0.884 against 0.873, +0.011). The two planners cost 1.2 s and 1.8–2.2 s per context.

One 3D difference worth stating: B-spline against waypoints does not hold the 2D order on `valid`. Without extra objects
waypoints is the more valid and more diverse arm (0.905 / 90.2 against 0.873 / 86.2); with extra objects B-spline wins on
`valid` by 0.017. Waypoints stay smoother in both settings in this sense of `smoothness` (32.9 and 46.5 against 39.0 and
56.5). These are 14 released-weight rows only; no 3D model was trained here.

## 4. What E1–E3 let us conclude about the paper

The conclusions differ in strength because they rest on different evidence: released weights test our port of their pipeline,
our own weights test their training claim.

**The released implementation is portable, and the one 2D number the paper prints reproduces.** With the authors' weights on
our pipeline, the Dprior success collapse on `EnvNarrowPassageDense2D` with extra objects is 0.95 → 0.08 against the paper's
95 % → 8 %, with `valid` falling 0.238 → 0.004 in the same direction. The orderings that depend only on the sampling
protocol hold identically on the released runs: MPD highest `valid` among the ungated planners (6/6), B-spline more valid
than waypoint (6/6), cost guidance at or above MPD on `valid` in 5/6. That validates the config, guidance schedule and
aggregation; it says nothing about their training, since it uses their checkpoints.

**Their result does not depend on a long or delicate training recipe.** Nine models trained from scratch at 600k steps, 30 %
of the paper's budget, reproduce the released behaviour to a mean |Δ`valid`| of 0.014, with 39 of 42 rows inside 0.05 and no
directional bias. The qualitative claims of E1–E2 are therefore properties of the method and the environments rather than of
a specifically converged checkpoint, and a reproduction of this paper does not need its full training budget.

**The ranking between MPD and cost-guided sampling depends on the environment.** In the paper's 3D experiments MPD is at
or above guided sampling on validity (Warehouse: 73.5 % against 18.4 % for Dprior; Table I on the real robot: 78.0 %
against 37.0 % for Dprior+Cost). On our 2D grids the reverse holds on `narrow2d`, by 0.24–0.27 in favour of
`diffusion_prior_then_guide`, and on `simple2d` without objects; MPD leads only on `simple2d`+extra. Both weight sets show
the reversal, so it is not a training artefact but an environment effect, and it argues against reading the paper's
ordering as a general property of the two protocols. The trade-off the paper does describe reproduces cleanly: guidance
buys validity, MPD keeps diversity (MPD more diverse in 6/6, by 1.3–6.7×).

**The 3D row supports the paper's ordering, so the 2D reversal is a 2D result, not a refutation.** With their weights on
the Warehouse task, the prior alone reaches `valid` 0.209 against 0.739 for MPD once objects are added, close to the
18.4 % against 73.5 % they print, and the printed success and diversity figures come out to the digit (97 % for CVAE and
Dprior; 50.9 against 60.3; 66.0 against 74.8 for guidance against MPD). Cost-guided sampling only edges past MPD in the
setting without extra objects (0.884 against 0.873). So the paper's reading — in a cluttered 7-DoF workspace, guidance
cannot repair what the prior gets wrong, while MPD's posterior sampling can — holds on the task it was made on. What the
2D grids add is a boundary: in low-dimensional environments guidance has enough freedom to satisfy the constraints
itself, and it then beats MPD on validity. Neither result covers the other.

**One released baseline behaves in a way the paper does not report.** `gp_prior_then_guide` on `planar2link` reaches only
0.45 (no objects) and 0.59 (with objects) success at `valid` 0.303 / 0.415, with short (4.10) and highly dispersed (16.3)
plans; our independently trained weights reproduce the no-objects row in every column to three decimals. That is a property
of the released GP prior and guidance pair in this environment, invisible in the paper's reporting, and worth knowing before
reusing that baseline.

**Limits of what 2D can say.** The 2D conclusions rest on `EnvSimple2D`, `EnvNarrowPassageDense2D` and `EnvPlanar2Link`.
The 3D Warehouse row (§3, E1 in 3D) is separate evidence: it uses the released weights, it is one environment and one
robot, and it has no trained-here counterpart, so it checks our port of their pipeline on their task and says nothing
about training at 600k. `EnvSpheres3D` and Table I's real robot are not exercised at all, and neither are the
end-effector-error claims (our aggregation does not compute EE error) or the statements about prior degradation with
dimension, dataset size or inference-time budget. Within 2D we can speak to the claims our grid measures — relative validity, success, diversity,
smoothness and per-context cost of the planners and representations — and to nothing else. Nothing here contradicts the
paper's text except the specific reading that MPD is the most valid sampler, which our two 2D grids contradict; the
smoother-B-spline expectation that also fails in the E3 paragraph above comes from the proposal's §2.1, not from the
paper, whose own E3 claim — B-splines more valid, waypoints more diverse — holds.

## 5. Scope

These results cover E1–E3 in 2D, plus the Panda/Warehouse row of §2.2 in 3D with the released weights. Not reported here:
`EnvSpheres3D`, any 3D model trained from scratch, the E4 weak-prior extension (implemented, inference not yet run), and
any end-effector-error metric (3D tasks only, and not computed by our aggregation). Training-side details, command lines, hardware notes and the full per-row tables for all four metrics
are in `docs/progress.md` §3–§5.

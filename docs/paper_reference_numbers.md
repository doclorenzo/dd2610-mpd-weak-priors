# Reference numbers from Carvalho et al., T-RO 2025 (arXiv 2412.19948v3)

The paper prints very few numbers: Fig. 6 (E1) is a swarm plot, and Figs. 11-14 (E2, E3) are qualitative or plot-only.
So the main reference for our replication is **the released models evaluated with our pipeline**
(`experiments/launch_inference.py`), compared against our models trained from scratch.

## Protocol (Sec. IV-C/D, App. B)
- 100 test contexts (start/goal) x 100 trajectories per context, trajectory duration 10 s.
- Success: 1 if at least one trajectory in the batch is collision-free and within joint limits.
- Fraction valid: % of trajectories collision-free and within limits.
- Diversity: Vendi score, kernel exp(-||a-b||^2) on densely interpolated trajectories. Path length, smoothness
  (sum of accelerations), EE errors: valid trajectories only.
- Sampling: DDIM 15 steps, quadratic skip, cost guidance in the last 3 steps, 4 guide steps per step,
  lambda_prior = 0.25, max perturbation 0.15 (same as `scripts/inference/cfgs/*.yaml`).
- Training: 100 diffusion steps, Adam lr 3e-4, batch 128 (2D) / 512 (higher-dim), 2M steps (2D), 3M (Planar4Link,
  Panda). Datasets: 10k (2D), 100k (Planar4Link), 1M (Spheres3D), 500k (Warehouse) trajectories.
- **Training time: ~12 h per 2D model and ~24 h for the others on an RTX 3090.**

## Numbers stated in the text
| Where | What | Value |
| --- | --- | --- |
| Sec. IV-D, EnvWarehouse, training env | success CVAE and Dprior | 97% |
| Sec. IV-D, EnvWarehouse | diversity CVAE vs Dprior | 50.9 vs 60.3 |
| Sec. IV-D, EnvNarrowPassageDense2D, extra objects | Dprior success | 95% to 8% |
| Sec. IV-D, EnvWarehouse, extra objects | valid fraction Dprior vs MPD | 18.4% vs 73.5% |
| Sec. IV-D, EnvWarehouse, extra objects | diversity Dprior+Cost vs MPD | 66.0 vs 74.8 |
| Sec. IV-D, GP baseline | success GPprior+Cost vs MPD | 67.8% vs 96.0% |
| Sec. IV-D, EnvWarehouse | orientation error Dprior vs MPD | 7.1 vs 1.2 deg |
| Sec. IV-D | position/orientation error Dprior+Cost and MPD | ~2.00 cm, 1.1 deg |
| Figs. 7-8, EnvSpheres3D | time for 100 trajectories (15 DDIM + 4 guide steps) | ~0.56 s (diffusion alone 0.057 s) |
| Table I, real robot, EnvWarehouse + extra objects, 6 s | success / valid / diversity | Dprior 0 / - / -, Dprior+Cost 100 / 37.0 / 27.95, MPD 100 / 78.0 / 59.50 |

The text has two internal inconsistencies (diversity order and EE errors of CVAE vs Dprior in EnvWarehouse);
check against the figure before citing them.

"""Aggregate the inference results written by experiments/launch_inference.py (E1-E3) and launch_e4.py into tables.

Each experiment folder holds args_inference.yaml and one results_single_plan-XXX.pt per start/goal context.
Columns: task = map planned on, prior = map the model was trained on (with its learnable control points; differs from
task in the E4 cross-map runs), steps = DDIM steps of the diffusion planners (MPD: and how many are guided).
Per configuration we report, as in Carvalho et al. (T-RO 2025):
  success      fraction of contexts with at least one valid (collision-free, within limits) trajectory
  valid        mean fraction of valid trajectories per context
  path_length  mean path length of the valid trajectories
  smoothness   mean smoothness (sum of squared accelerations) of the valid trajectories
  diversity    mean diversity of the valid trajectories
  time         mean inference time per context [s]

Usage:  python experiments/aggregate_results.py results/<exp folder> [--csv out.csv]
"""
import argparse
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml


def _f(x):
    """DotMap leaf -> float (NaN if missing)."""
    if x is None or (hasattr(x, "toDict") and not x.toDict()):
        return math.nan
    try:
        return float(np.asarray(x.cpu() if torch.is_tensor(x) else x).mean())
    except (TypeError, ValueError):
        return math.nan


def n_learnable_control_points(model_args):
    """Learnable control points of a model (mpd.datasets.trajectories_dataset_bspline.adjust_bspline_number_control_points
    for the B-spline models; the waypoint models use the same number of learnable points)."""
    n = model_args.get("bspline_num_control_points_desired")
    if n is None:
        return None
    if model_args.get("context_qs") and model_args.get("context_ee_goal_pose"):
        n -= 1
    elif model_args.get("context_qs"):
        n -= 2
    n -= 2 * bool(model_args.get("bspline_zero_vel_at_start_and_goal", True))
    n -= 2 * bool(model_args.get("bspline_zero_acc_at_start_and_goal", True))
    return int(math.ceil(n / 8) * 8)


def denoising_steps(args):
    """Number of DDIM steps (and of guided steps for MPD) of a diffusion planner, '' for the others."""
    planner = args.get("planner_alg", "")
    if planner == "noise_opt":
        return str((args.get("noise_opt") or {}).get("ddim_sampling_timesteps", 4))
    if "diffusion" not in planner and planner != "mpd":
        return ""
    ddim = args.get("ddim") or {}
    k = ddim.get("ddim_sampling_timesteps", 15)
    if planner == "mpd":
        return f"{k} ({math.ceil(ddim.get('t_start_guide_steps_fraction', 0.3) * k)} guided)"
    return str(k)


def summarize(exp_dir: Path):
    args = yaml.safe_load(open(exp_dir / "args_inference.yaml"))
    model_dir = args.get("model_dir", "")
    try:
        model_args = yaml.safe_load(open(Path(model_dir) / "args.yaml"))
    except OSError:
        model_args = {}
    m = re.search(r"dataset_subdir___([^/]+)", model_dir)
    dataset_subdir = model_args.get("dataset_subdir") or (m.group(1) if m else "?")
    prior = dataset_subdir.split("-joint_joint")[0]  # map (and robot) the model was trained on
    # map planned on: env_id_replace if set (extra obstacles, E4 cross-map), else the model's map
    env = args.get("env_id_replace")
    robot = prior.split("-", 1)[1] if "-" in prior else "?"
    task = f"{env.replace('ExtraObjectsV00', '')}-{robot}" if env else prior
    n_cp = n_learnable_control_points(model_args)
    rows = defaultdict(list)
    for f in sorted(exp_dir.glob("results_single_plan-*.pt")):
        r = torch.load(f, map_location="cpu")
        mt = r.metrics
        rows["success"].append(_f(mt.trajs_all.success))
        rows["valid"].append(_f(mt.trajs_all.fraction_valid))
        rows["path_length"].append(_f(mt.trajs_valid.path_length_mean))
        rows["smoothness"].append(_f(mt.trajs_valid.smoothness_mean))
        rows["diversity"].append(_f(mt.trajs_valid.diversity))
        rows["time"].append(_f(r.t_inference_total))
    out = dict(
        task=task,
        prior=prior + (f" ({n_cp} cp)" if n_cp else ""),
        extra_objects="ExtraObjects" in (env or ""),
        planner=args.get("planner_alg"),
        repr=args.get("model_selection"),
        steps=denoising_steps(args),
        n_contexts=len(rows["success"]),
    )
    for k, v in rows.items():
        v = np.array(v, dtype=float)
        out[k] = np.nanmean(v) if np.isfinite(v).any() else math.nan
        out[k + "_std"] = np.nanstd(v) if np.isfinite(v).any() else math.nan
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results_dir", type=Path)
    p.add_argument("--csv", type=Path, default=None)
    a = p.parse_args()

    summaries = [summarize(d.parent) for d in sorted(a.results_dir.rglob("args_inference.yaml"))]
    summaries = [s for s in summaries if s["n_contexts"] > 0]
    if not summaries:
        print("no results found")
        return
    summaries.sort(key=lambda s: (s["task"], s["extra_objects"], s["prior"], s["planner"], s["repr"], s["steps"]))

    cols = ["success", "valid", "path_length", "smoothness", "diversity", "time"]
    header = "| task | prior | extra obst. | planner | repr | steps | n | " + " | ".join(cols) + " |"
    print(header)
    print("|" + "---|" * (7 + len(cols)))
    for s in summaries:
        vals = [f"{s[c]:.3f} ± {s[c + '_std']:.3f}" if c != "success" else f"{s[c]:.2f}" for c in cols]
        print(f"| {s['task']} | {s['prior']} | {s['extra_objects']} | {s['planner']} | {s['repr']} | {s['steps']} "
              f"| {s['n_contexts']} | " + " | ".join(vals) + " |")

    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(summaries[0].keys()))
            w.writeheader()
            w.writerows(summaries)
        print(f"saved {a.csv}")


if __name__ == "__main__":
    main()

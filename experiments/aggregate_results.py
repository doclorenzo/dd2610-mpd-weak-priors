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
import os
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


def _env_short(x):
    """"EnvNarrowPassageDense2DExtraObjectsV00" / "EnvSimple2D-RobotPointMass2D" -> "EnvNarrowPassageDense2D" /
    "EnvSimple2D": the map name alone, which both the environment ids and the dataset subdirs start with."""
    m = re.search(r"(Env[A-Za-z0-9]+?)(?:ExtraObjects|-[A-Za-z]|$)", x or "")
    return m.group(1) if m else ""


def _model_dir(args):
    """Folder of the weights the run used: the model key of the representation (model_selection). E4 puts the prior's
    model there, because it loads the prior's config. Not model_dir: inference.py uses that one (or
    model_dir_task_reference) as the planning task reference, i.e. the task's own model."""
    key = "model_dir_" + {"bspline": "ddpm_bspline", "waypoints": "ddpm_waypoints", "cvae": "cvae_bspline"}.get(
        str(args.get("model_selection", "")), "ddpm_bspline")
    for k in (key, "model_dir_ddpm_bspline", "model_dir_ddpm_waypoints", "model_dir_cvae_bspline", "model_dir"):
        if args.get(k):
            return os.path.expandvars(str(args[k]))
    return ""


def summarize(exp_dir: Path):
    args = yaml.safe_load(open(exp_dir / "args_inference.yaml"))

    def _subdir_env(path):
        m = re.search(r"dataset_subdir___([^/]+)", path or "")
        return _env_short(m.group(1)) if m else ""

    # weights: model_dir (older runs) or the model key of the representation used (E4, whose configs are the prior's)
    model_dir = _model_dir(args)
    # map planned on: env_id_replace holds the planning environment (E4 always sets it); older cross-domain runs keep
    # it in model_dir_task_reference, the planning task's own model folder
    task = (_env_short(args.get("env_id_replace")) or _subdir_env(args.get("model_dir_task_reference"))
            or _subdir_env(model_dir) or "?")
    # map of the weights: for E4 the model of the prior's map
    model_task = _subdir_env(model_dir) or task

    # learnable control points of the model that is used: they are in the training args saved next to the weights
    # control points of the model: the model folders name them (.../bspline_num_control_points_desired___18/...)
    m_cp = re.search(r"bspline_num_control_points_desired___(\d+)", model_dir)
    n_cp = int(m_cp.group(1)) if m_cp else None
    if n_cp is None:
        model_args_path = Path(model_dir) / "args.yaml"
        if model_dir and model_args_path.exists():
            with open(model_args_path) as fp:
                n_cp = n_learnable_control_points(yaml.safe_load(fp) or {})

    rows = defaultdict(list)
    for f in sorted(exp_dir.glob("results_single_plan-*.pt")):
        # Result files hold objects (DotMap, tensors), not just weights, so weights_only must be off.
        r = torch.load(f, map_location="cpu", weights_only=False)
        mt = r.metrics
        rows["success"].append(_f(mt.trajs_all.success))
        rows["valid"].append(_f(mt.trajs_all.fraction_valid))
        rows["path_length"].append(_f(mt.trajs_valid.path_length_mean))
        rows["smoothness"].append(_f(mt.trajs_valid.smoothness_mean))
        rows["diversity"].append(_f(mt.trajs_valid.diversity))
        rows["time"].append(_f(r.t_inference_total))
    out = dict(
        task=task,
        prior=model_task + (f" (N={n_cp})" if n_cp else ""),
        # the map of the extra-obstacle variants is in the environment id ("...ExtraObjectsV00")
        extra_objects="ExtraObjects" in (str(args.get("env_id_replace")) if args.get("env_id_replace") else ""),
        planner=args.get("planner_alg"),
        steps=denoising_steps(args),
        repr=args.get("model_selection"),
        # None for a matched prior; the prior's task name for an E4 cross-domain run
        prior_task=None if model_task == task else model_task,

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
    summaries.sort(key=lambda s: (s["task"], str(s["prior_task"]), s["extra_objects"], s["planner"], s["steps"],
                                  s["repr"]))

    cols = ["success", "valid", "path_length", "smoothness", "diversity", "time"]
    header = "| task | prior | extra obst. | planner | steps | repr | n | " + " | ".join(cols) + " |"
    print(header)
    print("|" + "---|" * (7 + len(cols)))
    for s in summaries:
        vals = [f"{s[c]:.3f} ± {s[c + '_std']:.3f}" if c != "success" else f"{s[c]:.2f}" for c in cols]
        print(f"| {s['task']} | {s['prior_task'] or 'matched'} | {s['extra_objects']} | {s['planner']} | {s['steps']} | "
              f"{s['repr']} | {s['n_contexts']} | " + " | ".join(vals) + " |")

    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(summaries[0].keys()))
            w.writeheader()
            w.writerows(summaries)
        print(f"saved {a.csv}")


if __name__ == "__main__":
    main()

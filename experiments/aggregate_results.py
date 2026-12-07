"""Aggregate the inference results written by experiments/launch_inference.py into E1-E3 tables.

Each experiment folder holds args_inference.yaml and one results_single_plan-XXX.pt per start/goal context.
Per configuration (task, extra obstacles, planner, representation) we report, as in Carvalho et al. (T-RO 2025):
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


def summarize(exp_dir: Path):
    args = yaml.safe_load(open(exp_dir / "args_inference.yaml"))

    def _task(model_dir):
        m = re.search(r"dataset_subdir___([^/]+)", model_dir or "")
        return m.group(1).split("-joint_joint")[0] if m else "?"

    # E4 cross-domain runs: model_dir holds the prior task's weights, model_dir_task_reference the planning task
    task = _task(args.get("model_dir_task_reference") or args.get("model_dir"))
    model_task = _task(args.get("model_dir"))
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
        extra_objects=args.get("env_id_replace") is not None,
        planner=args.get("planner_alg"),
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
    summaries.sort(key=lambda s: (s["task"], str(s["prior_task"]), s["extra_objects"], s["planner"], s["repr"]))

    cols = ["success", "valid", "path_length", "smoothness", "diversity", "time"]
    header = "| task | prior | extra obst. | planner | repr | n | " + " | ".join(cols) + " |"
    print(header)
    print("|" + "---|" * (6 + len(cols)))
    for s in summaries:
        vals = [f"{s[c]:.3f} ± {s[c + '_std']:.3f}" if c != "success" else f"{s[c]:.2f}" for c in cols]
        print(f"| {s['task']} | {s['prior_task'] or 'matched'} | {s['extra_objects']} | {s['planner']} | "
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

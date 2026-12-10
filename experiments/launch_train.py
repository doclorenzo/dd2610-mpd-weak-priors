"""Train the E1-E3 generative models from scratch with the hyperparameters of the released models.

For each task and model (diffusion B-spline, diffusion waypoints, CVAE B-spline) we read the `args.yaml` saved next
to the released checkpoint (path taken from the inference config) and train a new model with the same arguments.
This is more faithful than upstream's launch_train_*.py files, which differ from the released models in a few values
(e.g. bspline_num_control_points_desired for EnvSimple2D).

Examples (after `source setup/env.sh`):
  # measure training speed: 2k steps of the EnvSimple2D B-spline diffusion model
  python experiments/launch_train.py --tasks simple2d --models ddpm_bspline --num-train-steps 2000
  # all 2D models
  python experiments/launch_train.py --tasks simple2d narrow2d planar2link
  # E4: EnvSimple2D B-spline diffusion model with 24 learnable control points, like EnvNarrowPassageDense2D
  python experiments/launch_train.py --tasks simple2d --models ddpm_bspline --control-points 24 --exp-name train_e4_simple2d_24

When done, run E1-E3 on the new models with
  python experiments/launch_inference.py --models-dir results/<train_2d_TIMESTAMP>
"""
import argparse
import os
import sys
from pathlib import Path

import yaml

from launch_utils import add_slurm_arg, default_device, experiment_dir, report_failures

REPO_DIR = Path(__file__).resolve().parents[1]
MPD_DIR = REPO_DIR / "mpd-splines-public"
TRAIN_DIR = MPD_DIR / "scripts" / "train"
CFG_DIR = MPD_DIR / "scripts" / "inference" / "cfgs"
os.environ.setdefault("MPD_DIR", str(MPD_DIR))
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

TASKS = {
    "simple2d": "config_EnvSimple2D-RobotPointMass2D_00.yaml",
    "narrow2d": "config_EnvNarrowPassageDense2D-RobotPointMass2D_00.yaml",
    "planar2link": "config_EnvPlanar2Link-RobotPlanar2Link_00.yaml",
    "planar4link": "config_EnvPlanar4Link-RobotPlanar4Link_00.yaml",
    "spheres3d": "config_EnvSpheres3D-RobotPanda_00.yaml",
    "warehouse": "config_EnvWarehouse-RobotPanda-config_file_v01_00.yaml",
}
MODELS = {"ddpm_bspline": "model_dir_ddpm_bspline", "ddpm_waypoints": "model_dir_ddpm_waypoints",
          "cvae_bspline": "model_dir_cvae_bspline"}
# arguments that describe where/how the released run was executed, not the model
DROP = {"results_dir", "seed", "device", "tensor_args", "wandb_mode", "wandb_entity", "wandb_project",
        "wandb_run_name", "wandb_group", "debug", "reload_data", "git_hash", "git_url"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", nargs="+", default=["simple2d", "narrow2d", "planar2link"], choices=list(TASKS))
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--num-train-steps", type=int, default=None, help="default: same as the released model")
    p.add_argument("--control-points", type=int, default=None,
                   help="override bspline_num_control_points_desired (default: same as the released model). It also "
                        "sets the number of waypoints. For the 2D tasks the learnable points are ceil((N - 6) / 8) * 8: "
                        "the released EnvSimple2D model uses 18 (16 learnable), EnvNarrowPassageDense2D 24 (24 learnable). "
                        "Use a separate --exp-name: the results folder does not include this value")
    p.add_argument("--n-seeds", type=int, default=1)
    p.add_argument("--n-parallel", type=int, default=1, help="trainings run in parallel (e.g. on one GPU)")
    p.add_argument("--device", default=default_device(), help="default: cuda:0 if there is an NVIDIA GPU, else cpu")
    p.add_argument("--torch-compile", action="store_true",
                   help="experimental: torch.compile the training loss (fewer kernel launches per step). The first "
                        "step is slow (compilation) and it can fail on some machines; off by default")
    p.add_argument("--torch-compile-mode", default="default", choices=["default", "reduce-overhead", "max-autotune"])
    p.add_argument("--wandb-mode", default="disabled", choices=["online", "offline", "disabled"])
    p.add_argument("--exp-name", default="train_2d")
    p.add_argument("--dry-run", action="store_true")
    add_slurm_arg(p)
    args = p.parse_args()

    os.chdir(TRAIN_DIR)
    sys.path.insert(0, str(TRAIN_DIR))
    from experiment_launcher import Launcher

    # only sent when requested: the launcher turns every value into a command-line string
    compile_kwargs = {}
    if args.torch_compile:
        compile_kwargs = {"use_torch_compile": True, "torch_compile_mode": args.torch_compile_mode}

    local = not args.slurm
    launcher = Launcher(
        exp_name=args.exp_name, exp_file="train", n_seeds=args.n_seeds,
        n_exps_in_parallel=args.n_parallel, n_cores=4 * args.n_parallel, memory_per_core=4000,
        days=2, hours=23, minutes=59, seconds=0, partition="gpu",
        gres="gpu:1" if args.device.startswith("cuda") else None,
        conda_env=os.environ.get("CONDA_DEFAULT_ENV", "mpd-splines-public"),
        base_dir=str(REPO_DIR / "results"), use_timestamp=True,
    )

    expected = []  # (results folder, number of training steps) of each training run
    for task in args.tasks:
        cfg = yaml.safe_load(open(CFG_DIR / TASKS[task]))
        for model in args.models:
            model_dir = os.path.expandvars(cfg.get(MODELS[model]) or "")
            if not model_dir or not (Path(model_dir) / "args.yaml").exists():
                print(f"[skip] {task} {model}: no released args.yaml at {model_dir!r}")
                continue
            released = yaml.safe_load(open(Path(model_dir) / "args.yaml"))
            params = {k: v for k, v in released.items() if k not in DROP}
            if args.num_train_steps is not None:
                params["num_train_steps"] = args.num_train_steps
            if args.control_points is not None:
                params["bspline_num_control_points_desired"] = args.control_points
            exp_keys = dict(dataset_subdir__=params.pop("dataset_subdir"),
                            generative_model_class__=params.pop("generative_model_class"),
                            parametric_trajectory_class__=params.pop("parametric_trajectory_class"))
            for seed in range(args.n_seeds):
                expected.append((experiment_dir(launcher.log_dir(local), seed, **exp_keys), params["num_train_steps"]))
            launcher.add_experiment(
                **exp_keys,
                **params,
                **compile_kwargs,
                device=args.device,
                debug=False,
                reload_data=False,
                wandb_mode=args.wandb_mode,
                wandb_entity="dd2610-mpd",
                wandb_project=args.exp_name,
            )

    print(f"results -> {launcher.log_dir(local)}")
    launcher.run(local, test=args.dry_run, sequential=args.n_parallel == 1)

    if local and not args.dry_run:
        # the trainer saves checkpoints/model__iter_<num_train_steps>.pth when it finishes
        failed = [str(d) for d, n in expected if not (d / "checkpoints" / f"model__iter_{n:06d}.pth").exists()]
        code = report_failures(failed, len(expected), "trainings")
        print("model folders (point model_dir_* of a copy of the inference configs here):")
        for d, _ in expected:
            print(f"  {d}")
        sys.exit(code)


if __name__ == "__main__":
    main()

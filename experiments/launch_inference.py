"""Run the E1-E3 inference grid of Carvalho et al. (T-RO 2025) on one machine (or SLURM if `sbatch` exists).

Adapted from mpd-splines-public/scripts/inference/launch_inference-experiments.py:
  * choose tasks, planners, number of contexts/samples and device from the command line
  * model directories in the configs may contain environment variables (e.g. ${MPD_DIR})
  * results go to <repo>/results/<exp name>_<timestamp>/...

Examples (after `source setup/env.sh`):
  # quick check on CPU: 2 contexts, 10 samples, MPD only, EnvSimple2D
  python experiments/launch_inference.py --tasks simple2d --planners mpd --n-contexts 2 --n-samples 10 --device cpu
  # E1 + E2 + E3 on the three 2D tasks, as in the paper (100 contexts x 100 samples)
  python experiments/launch_inference.py --tasks simple2d narrow2d planar2link
"""
import argparse
import os
import shutil
import sys
from itertools import product
from pathlib import Path

import yaml

REPO_DIR = Path(__file__).resolve().parents[1]
MPD_DIR = REPO_DIR / "mpd-splines-public"
INFERENCE_DIR = MPD_DIR / "scripts" / "inference"
os.environ.setdefault("MPD_DIR", str(MPD_DIR))
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

# task key -> (inference config, environment with extra obstacles)
TASKS = {
    "simple2d": ("config_EnvSimple2D-RobotPointMass2D_00.yaml", "EnvSimple2DExtraObjectsV00"),
    "narrow2d": ("config_EnvNarrowPassageDense2D-RobotPointMass2D_00.yaml", "EnvNarrowPassageDense2DExtraObjectsV00"),
    "planar2link": ("config_EnvPlanar2Link-RobotPlanar2Link_00.yaml", "EnvPlanar2LinkExtraObjectsV00"),
    "planar4link": ("config_EnvPlanar4Link-RobotPlanar4Link_00.yaml", "EnvPlanar4LinkExtraObjectsV00"),
    "spheres3d": ("config_EnvSpheres3D-RobotPanda_00.yaml", "EnvSpheres3DExtraObjectsV00"),
    "warehouse": ("config_EnvWarehouse-RobotPanda-config_file_v01_00.yaml", "EnvWarehouseExtraObjectsV00"),
}
# E1: all of them. E2: mpd vs diffusion_prior_then_guide. E3: mpd with bspline vs waypoints.
NON_DIFFUSION_PLANNERS = ["cvae", "gp_prior_then_guide", "cvae_prior_then_guide"]
DIFFUSION_PLANNERS = ["diffusion_prior", "diffusion_prior_then_guide", "mpd"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", nargs="+", default=["simple2d", "narrow2d", "planar2link"], choices=list(TASKS))
    p.add_argument("--planners", nargs="+", default=NON_DIFFUSION_PLANNERS + DIFFUSION_PLANNERS,
                   choices=NON_DIFFUSION_PLANNERS + DIFFUSION_PLANNERS)
    p.add_argument("--representations", nargs="+", default=["bspline", "waypoints"], choices=["bspline", "waypoints"],
                   help="waypoints is only run for the mpd planner (E3), as upstream")
    p.add_argument("--extra-objects", nargs="+", default=["false", "true"], choices=["false", "true"])
    p.add_argument("--cfg-dir", default=str(INFERENCE_DIR / "cfgs"), help="folder with the base inference configs")
    p.add_argument("--n-contexts", type=int, default=100, help="start/goal pairs from the validation set")
    p.add_argument("--n-samples", type=int, default=100, help="trajectories sampled per context")
    p.add_argument("--n-parallel", type=int, default=1, help="experiments run in parallel")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exp-name", default="inference_e1_e3")
    p.add_argument("--dry-run", action="store_true", help="only print the experiments")
    args = p.parse_args()

    # inference.py is imported as a module by the launcher and uses relative paths -> run from its folder
    os.chdir(INFERENCE_DIR)
    sys.path.insert(0, str(INFERENCE_DIR))
    from experiment_launcher import Launcher
    from experiment_launcher.utils import is_local

    local = is_local()
    launcher = Launcher(
        exp_name=args.exp_name, exp_file="inference", n_seeds=1, start_seed=args.seed,
        n_exps_in_parallel=args.n_parallel, n_cores=6 * args.n_parallel, memory_per_core=22000 // 6,
        days=0, hours=23, minutes=59, seconds=0,
        partition="gpu", gres="gpu:1" if args.device.startswith("cuda") else None,
        conda_env=os.environ.get("CONDA_DEFAULT_ENV", "mpd-splines-public"),
        base_dir=str(REPO_DIR / "results"), use_timestamp=True,
    )

    tmp_cfg_dir = Path(INFERENCE_DIR) / "cfgs" / "tmp"
    shutil.rmtree(tmp_cfg_dir, ignore_errors=True)
    tmp_cfg_dir.mkdir(parents=True)

    exp_id = 0
    for task, extra, planner, rep in product(args.tasks, args.extra_objects, args.planners, args.representations):
        if rep == "waypoints" and planner != "mpd":
            continue
        cfg_file, extra_env = TASKS[task]
        with open(Path(args.cfg_dir) / cfg_file) as fp:
            cfg = yaml.safe_load(fp)
        for k in ["model_dir_ddpm_bspline", "model_dir_cvae_bspline", "model_dir_ddpm_waypoints"]:
            if cfg.get(k):
                cfg[k] = os.path.expandvars(cfg[k])
        with open(Path(cfg["model_dir_ddpm_bspline"]) / "args.yaml") as fp:
            dataset_subdir = yaml.safe_load(fp)["dataset_subdir"]

        cfg["env_id_replace"] = extra_env if extra == "true" else None
        cfg["model_selection"] = rep
        cfg["planner_alg"] = planner
        cfg["diffusion_sampling_method"] = "ddim"
        cfg["n_diffusion_steps_without_noise"] = 0
        cfg["phase_time_class"] = "PhaseTimeLinear"
        cfg["project_gradient_hierarchy"] = False
        cfg["trajectory_duration"] = 10.0
        cfg["n_trajectory_samples"] = args.n_samples

        cfg_path = tmp_cfg_dir / f"{Path(cfg_file).stem}-{exp_id:04d}.yaml"
        with open(cfg_path, "w") as fp:
            yaml.dump(cfg, fp)

        launcher.add_experiment(
            dataset_subdir__=dataset_subdir,
            extra_objects__=extra == "true",
            planner_alg__=planner,
            model_selection__=rep,
            cfg_inference_path=str(cfg_path),
            selection_start_goal="validation",
            n_start_goal_states=args.n_contexts,
            device=args.device,
            debug=False,
            save_results_single_plan_low_mem=True,
            render_joint_space_time_iters=False,
            render_joint_space_env_iters=False,
            render_env_robot_opt_iters=False,
            render_env_robot_trajectories=False,
            render_pybullet=False,
            draw_collision_spheres=False,
            run_evaluation_issac_gym=False,
            render_isaacgym_viewer=False,
            render_isaacgym_movie=False,
        )
        exp_id += 1

    print(f"{exp_id} experiments -> {launcher.log_dir(local)}")
    launcher.run(local, test=args.dry_run, sequential=args.n_parallel == 1)


if __name__ == "__main__":
    main()

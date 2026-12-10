"""Run the E1-E3 inference grid of Carvalho et al. (T-RO 2025) on this machine (or as SLURM jobs with --slurm).

Adapted from mpd-splines-public/scripts/inference/launch_inference-experiments.py:
  * choose tasks, planners, number of contexts/samples and device from the command line
  * model directories in the configs may contain environment variables (e.g. ${MPD_DIR})
  * results go to <repo>/results/<exp name>_<timestamp>/...

Examples (after `source setup/env.sh`):
  # quick check: 2 contexts, 10 samples, MPD only, EnvSimple2D (device: cuda:0 if available, else cpu)
  python experiments/launch_inference.py --tasks simple2d --planners mpd --n-contexts 2 --n-samples 10
  # E1 + E2 + E3 on the three 2D tasks, as in the paper (100 contexts x 100 samples)
  python experiments/launch_inference.py --tasks simple2d narrow2d planar2link
  # the same with the models trained by experiments/launch_train.py
  python experiments/launch_inference.py --models-dir results/<train_2d_TIMESTAMP>
"""
import argparse
import os
import sys
from itertools import product
from pathlib import Path

import yaml

from launch_utils import add_slurm_arg, default_device, experiment_dir, report_failures, single_thread_on_cpu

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
# model keys of the inference configs -> (generative_model_class, parametric_trajectory_class) in launch_train.py
MODEL_KEYS = {
    "model_dir_ddpm_bspline": ("GaussianDiffusionModel", "ParametricTrajectoryBspline"),
    "model_dir_ddpm_waypoints": ("GaussianDiffusionModel", "ParametricTrajectoryWaypoints"),
    "model_dir_cvae_bspline": ("CVAEModel", "ParametricTrajectoryBspline"),
}
# arguments of scripts/inference/inference.py that are the same for all runs: no rendering, no Isaac Gym
FIXED_RUN_ARGS = dict(
    debug=False,
    save_results_single_plan_low_mem=True,
    render_joint_space_time_iters=False,
    render_joint_space_env_iters=False,
    render_env_robot_opt_iters=False,
    render_env_robot_trajectories=False,
    render_env_robot_best_trajectory=args.render_best,
    render_pybullet=False,
    draw_collision_spheres=False,
    run_evaluation_issac_gym=False,
    render_isaacgym_viewer=False,
    render_isaacgym_movie=False,
)
# settings of upstream's launch_inference-experiments.py for the paper's runs
FIXED_CFG = dict(
    diffusion_sampling_method="ddim",
    n_diffusion_steps_without_noise=0,
    phase_time_class="PhaseTimeLinear",
    project_gradient_hierarchy=False,
    trajectory_duration=10.0,
)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", nargs="+", default=["simple2d", "narrow2d", "planar2link"], choices=list(TASKS))
    p.add_argument("--planners", nargs="+", default=NON_DIFFUSION_PLANNERS + DIFFUSION_PLANNERS,
                   choices=NON_DIFFUSION_PLANNERS + DIFFUSION_PLANNERS)
    p.add_argument("--representations", nargs="+", default=["bspline", "waypoints"], choices=["bspline", "waypoints"],
                   help="waypoints is only run for the mpd planner (E3), as upstream")
    p.add_argument("--extra-objects", nargs="+", default=["false", "true"], choices=["false", "true"])
    p.add_argument("--cfg-dir", default=str(INFERENCE_DIR / "cfgs"), help="folder with the base inference configs")
    p.add_argument("--models-dir", default=None,
                   help="results folder of experiments/launch_train.py: use the models trained there instead of the "
                        "released ones (default: released models)")
    p.add_argument("--models-seed", type=int, default=0, help="training seed of the models in --models-dir")
    p.add_argument("--prior-task", default=None, choices=list(TASKS),
                   help="E4 (Jia et al. 2026): take the generative models from another task's config, i.e. plan in "
                        "--tasks with a cross-domain 'weak' prior, e.g. `--tasks narrow2d --prior-task simple2d`. The "
                        "environment, validation contexts, representation and its normalisation stay the ones of "
                        "--tasks.")
    p.add_argument("--n-contexts", type=int, default=100, help="start/goal pairs from the validation set")
    p.add_argument("--n-samples", type=int, default=100, help="trajectories sampled per context")
    p.add_argument("--n-parallel", type=int, default=1, help="experiments run in parallel")
    p.add_argument("--device", default=default_device(), help="default: cuda:0 if there is an NVIDIA GPU, else cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--render-best", action="store_true",
                   help="also write an mp4 per context of one robot moving along the best valid trajectory "
                        "(<results>/*-robot-best-XXX.mp4); renders the run, so use --n-contexts 1 to make one film")
    p.add_argument("--exp-name", default="inference_e1_e3")
    p.add_argument("--dry-run", action="store_true", help="only print the experiments")
    add_slurm_arg(p)
    args = p.parse_args()
    # relative paths are given from the current folder, but we chdir to INFERENCE_DIR below
    args.cfg_dir = str(Path(args.cfg_dir).resolve())
    args.models_dir = str(Path(args.models_dir).resolve()) if args.models_dir else None
    single_thread_on_cpu(args.device)

    # inference.py is imported as a module by the launcher and uses relative paths -> run from its folder
    os.chdir(INFERENCE_DIR)
    sys.path.insert(0, str(INFERENCE_DIR))
    from experiment_launcher import Launcher

    local = not args.slurm
    launcher = Launcher(
        exp_name=args.exp_name, exp_file="inference", n_seeds=1, start_seed=args.seed,
        n_exps_in_parallel=args.n_parallel, n_cores=6 * args.n_parallel, memory_per_core=22000 // 6,
        days=0, hours=23, minutes=59, seconds=0,
        partition="gpu", gres="gpu:1" if args.device.startswith("cuda") else None,
        conda_env=os.environ.get("CONDA_DEFAULT_ENV", "mpd-splines-public"),
        base_dir=str(REPO_DIR / "results"), use_timestamp=True,
    )

    # the config of every run, in this launch's results folder (unique, so parallel launches do not clash)
    run_cfg_dir = Path(launcher.log_dir(local)) / "cfgs"
    run_cfg_dir.mkdir(parents=True, exist_ok=True)

    exp_id = 0
    expected = []  # result folders of the experiments
    for task, extra, planner, rep in product(args.tasks, args.extra_objects, args.planners, args.representations):
        if rep == "waypoints" and planner != "mpd":
            continue
        cfg_file, extra_env = TASKS[task]
        with open(Path(args.cfg_dir) / cfg_file) as fp:
            cfg = yaml.safe_load(fp)
        for k in MODEL_KEYS:
            if cfg.get(k):
                cfg[k] = os.path.expandvars(cfg[k])
        # planning task: environment, validation contexts, trajectory representation and its normalisation
        with open(Path(cfg["model_dir_ddpm_bspline"]) / "args.yaml") as fp:
            dataset_subdir = yaml.safe_load(fp)["dataset_subdir"]
        # E4: the weights come from another task, the planning task stays the one above
        model_dirs = {k: cfg[k] for k in MODEL_KEYS}
        if args.prior_task:
            with open(Path(args.cfg_dir) / TASKS[args.prior_task][0]) as fp:
                prior_cfg = yaml.safe_load(fp)
            for k in MODEL_KEYS:
                model_dirs[k] = os.path.expandvars(prior_cfg[k]) if prior_cfg.get(k) else None
        with open(Path(model_dirs["model_dir_ddpm_bspline"]) / "args.yaml") as fp:
            model_dataset_subdir = yaml.safe_load(fp)["dataset_subdir"]
        if args.models_dir:
            for k, (gen_cls, traj_cls) in MODEL_KEYS.items():
                d_task = experiment_dir(args.models_dir, args.models_seed, dataset_subdir__=dataset_subdir,
                                        generative_model_class__=gen_cls, parametric_trajectory_class__=traj_cls)
                cfg[k] = str(d_task) if (d_task / "args.yaml").exists() else None
                d_model = experiment_dir(args.models_dir, args.models_seed,
                                         dataset_subdir__=model_dataset_subdir,
                                         generative_model_class__=gen_cls, parametric_trajectory_class__=traj_cls)
                model_dirs[k] = str(d_model) if (d_model / "args.yaml").exists() else None
        if args.prior_task:
            if args.prior_task == task:
                sys.exit(f"--prior-task {args.prior_task} is the planning task {task}: use the plain grid for a matched prior")
            # inference.py reads args_train from model_dir_task_reference (planning task) and the weights from model_dir_*
            cfg["model_dir_task_reference"] = cfg["model_dir_ddpm_bspline"]
            for k in MODEL_KEYS:
                cfg[k] = model_dirs[k]
            if not cfg["model_dir_task_reference"]:
                sys.exit(f"{task}: no own model to define the planning task (needed as model_dir_task_reference)")
            print(f"[E4] {task} with the {args.prior_task} prior: weights from {cfg['model_dir_ddpm_bspline']}")
        # the cvae planners load the CVAE, all the others the diffusion model (GP prior: for the data normalization)
        needed = f"model_dir_{'cvae' if 'cvae' in planner else 'ddpm'}_{rep}"
        if not cfg.get(needed):
            sys.exit(f"{task} / {planner} / {rep}: no model for {needed}"
                     + (f" in {args.models_dir}" if args.models_dir else f" in {cfg_file}"))

        cfg["env_id_replace"] = extra_env if extra == "true" else None
        cfg["model_selection"] = rep
        cfg["planner_alg"] = planner
        cfg.update(FIXED_CFG)
        cfg["n_trajectory_samples"] = args.n_samples

        cfg_path = run_cfg_dir / f"{Path(cfg_file).stem}-{exp_id:04d}.yaml"
        with open(cfg_path, "w") as fp:
            yaml.dump(cfg, fp)

        exp_keys = dict(dataset_subdir__=dataset_subdir, extra_objects__=extra == "true", planner_alg__=planner,
                        model_selection__=rep)
        expected.append(experiment_dir(launcher.log_dir(local), args.seed, **exp_keys))
        launcher.add_experiment(
            **exp_keys,
            cfg_inference_path=str(cfg_path),
            selection_start_goal="validation",
            n_start_goal_states=args.n_contexts,
            # args is only available here, inside main(): it must not go into the module-level FIXED_RUN_ARGS
            render_env_robot_best_trajectory=args.render_best,
            device=args.device,
            **FIXED_RUN_ARGS,
        )
        exp_id += 1

    print(f"{exp_id} experiments -> {launcher.log_dir(local)}")
    launcher.run(local, test=args.dry_run, sequential=args.n_parallel == 1)

    if local and not args.dry_run:
        # one results_single_plan-XXX.pt per start/goal context
        failed = [str(d) for d in expected if len(list(d.glob("results_single_plan-*.pt"))) < args.n_contexts]
        sys.exit(report_failures(failed, len(expected), "experiments"))


if __name__ == "__main__":
    main()

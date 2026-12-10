"""E4: MPD with weak diffusion priors (our extension, after Jia et al., ICML 2026).

Two kinds of weak prior (Jia et al.): a model trained on another distribution (here: another map), and a generator with
very few denoising steps. Three parts, each a preset of the options below (all can be overridden). Maps: EnvSimple2D
and EnvNarrowPassageDense2D (both a 2D point mass, so their models can be swapped).

  cross_map            Weak = other map. Each map with its own model and with the other map's model, with and without
                       extra obstacles, at MPD's 15 DDIM steps: diffusion prior, prior then guide, MPD, CVAE,
                       CVAE + cost, GP prior + cost. 36 runs.
  few_steps            Weak = 4 steps. Each map's own model with extra obstacles and 4 DDIM steps: diffusion prior, MPD
                       with cost guidance in the last 2 steps, noise optimization (noise_opt). 6 runs.
  cross_map_few_steps  Weak = both. The other map's model with extra obstacles and 4 DDIM steps, same planners as
                       few_steps (which holds the own-model baselines). 6 runs.

noise_opt (mpd-splines-public/mpd/inference/noise_optimization.py) optimizes the initial noise x_T of the deterministic
K-step DDIM generator against MPD's costs. It runs only with few steps, as in Jia et al.: every iteration
backpropagates through all K steps, so 15 steps would cost ~4x more.

All runs of one target map use the same start/goal contexts: they are taken from the validation set of the model
used for that map (experiments/e4_contexts.py) and written to <results>/contexts/ before the runs. For a released
model they are the contexts of the E1 runs on that map with the same seed, so runs that E1 already contains (a released
model on its own map with E1's settings: 15 steps, default guidance) are skipped and taken from the E1 tables
(--keep-e1-duplicates runs them). For a --model-dir model they come from its own validation set.

Pass the 24-control-point EnvSimple2D model (launch_train.py --control-points 24) to every part with
--model-dir simple2d=..., so that in all of E4 both maps' models have 24 learnable control points and differ only in the
map they were trained on. experiments/run_e4.sh does all of this.

Examples (after `source setup/env.sh`):
  # quick check: 2 contexts x 10 samples, few iterations
  python experiments/launch_e4.py --part few_steps --tasks simple2d --n-contexts 2 --n-samples 10 --noise-opt-iters 10
  python experiments/launch_e4.py --part cross_map --model-dir simple2d=results/<train_e4_simple2d_24_TIMESTAMP>/<...>/0
  python experiments/launch_e4.py --part few_steps --model-dir simple2d=<...>
  python experiments/launch_e4.py --part cross_map_few_steps --model-dir simple2d=<...>
  # tables (columns task = map planned on, prior = map the model was trained on)
  python experiments/aggregate_results.py results/<e4_..._TIMESTAMP>
"""
import argparse
import os
import subprocess
import sys
from itertools import product
from pathlib import Path

import yaml

from launch_inference import FIXED_CFG, FIXED_RUN_ARGS, INFERENCE_DIR, MODEL_KEYS, REPO_DIR, TASKS
from launch_utils import add_slurm_arg, default_device, experiment_dir, report_failures, single_thread_on_cpu

# cross-map pairs: same robot (2D point mass), same workspace
OTHER_MAP = {"simple2d": "narrow2d", "narrow2d": "simple2d"}
PLANNERS = ["diffusion_prior", "diffusion_prior_then_guide", "mpd", "noise_opt", "gp_prior_then_guide",
            "cvae", "cvae_prior_then_guide"]
E1_PLANNERS = ["diffusion_prior", "diffusion_prior_then_guide", "mpd", "gp_prior_then_guide", "cvae",
               "cvae_prior_then_guide"]
PARTS = {
    "cross_map": dict(tasks=["simple2d", "narrow2d"], priors=["own", "other"], extra_objects=["false", "true"],
                      planners=["diffusion_prior", "diffusion_prior_then_guide", "mpd", "cvae",
                                "cvae_prior_then_guide", "gp_prior_then_guide"],
                      ddim_steps=15, guided_steps=None),
    "few_steps": dict(tasks=["simple2d", "narrow2d"], priors=["own"], extra_objects=["true"],
                      planners=["diffusion_prior", "mpd", "noise_opt"],
                      ddim_steps=4, guided_steps=2),
    "cross_map_few_steps": dict(tasks=["simple2d", "narrow2d"], priors=["other"], extra_objects=["true"],
                                planners=["diffusion_prior", "mpd", "noise_opt"],
                                ddim_steps=4, guided_steps=2),
}


def short_env(dataset_subdir):
    return dataset_subdir.split("-")[0]  # EnvSimple2D-RobotPointMass2D-joint_joint-one-RRTConnect -> EnvSimple2D


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", required=True, choices=list(PARTS), help="preset of the options below")
    p.add_argument("--tasks", nargs="+", choices=["simple2d", "narrow2d", "planar2link"],
                   help="maps to plan on (planar2link only with --priors own)")
    p.add_argument("--priors", nargs="+", choices=["own", "other"],
                   help="own: the map's own model; other: the model of the other 2D map")
    p.add_argument("--extra-objects", nargs="+", choices=["false", "true"])
    p.add_argument("--planners", nargs="+", choices=PLANNERS)
    p.add_argument("--ddim-steps", type=int, help="DDIM steps of all diffusion planners (MPD: 15)")
    p.add_argument("--guided-steps", type=int,
                   help="MPD: number of final DDIM steps with cost guidance (default: config, 30%% of the steps)")
    p.add_argument("--n-guide-steps", type=int, default=None, help="MPD: gradient steps per guided DDIM step "
                                                                   "(default: config, 4)")
    p.add_argument("--noise-opt-iters", type=int, default=100, help="noise_opt: Adam steps on x_T")
    p.add_argument("--noise-opt-lr", type=float, default=0.2,
                   help="noise_opt: Adam learning rate (0.02 / 0.05 / 0.1 / 0.2 gave 4 / 27 / 51 / 58%% valid after 50 "
                        "iterations on 4 EnvSimple2D contexts with extra obstacles, 4 steps)")
    p.add_argument("--noise-opt-selection", default="best", choices=["best", "last"],
                   help="noise_opt: keep the lowest-cost iterate of each sample, or the last one")
    p.add_argument("--keep-e1-duplicates", action="store_true",
                   help="also run the configurations that E1 already contains (released model on its own map, 15 "
                        "steps, default guidance); by default they are skipped")
    p.add_argument("--model-dir", action="append", default=[], metavar="TASK=PATH",
                   help="use this diffusion B-spline model for TASK (folder with args.yaml and checkpoints/), e.g. "
                        "the 24-control-point EnvSimple2D model. Default: released models")
    p.add_argument("--cvae-dir", action="append", default=[], metavar="TASK=PATH",
                   help="use this CVAE model for TASK (folder with args.yaml and checkpoints/) with the cvae planners, "
                        "e.g. the model trained in E1 for that map. Default: released models")
    p.add_argument("--cfg-dir", default=str(INFERENCE_DIR / "cfgs"), help="folder with the base inference configs")
    p.add_argument("--n-contexts", type=int, default=100)
    p.add_argument("--n-samples", type=int, default=100)
    p.add_argument("--n-parallel", type=int, default=1)
    p.add_argument("--device", default=default_device())
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exp-name", default=None, help="default: e4_<part>")
    p.add_argument("--dry-run", action="store_true")
    add_slurm_arg(p)
    args = p.parse_args()
    for k, v in PARTS[args.part].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    args.exp_name = args.exp_name or f"e4_{args.part}"
    args.cfg_dir = Path(args.cfg_dir).resolve()
    single_thread_on_cpu(args.device)
    if args.guided_steps is not None and not 0 <= args.guided_steps <= args.ddim_steps:
        sys.exit("--guided-steps must be between 0 and --ddim-steps")
    if "other" in args.priors and "planar2link" in args.tasks:
        sys.exit("planar2link has no other map with the same robot: use --priors own")

    model_override = {}
    for item in args.model_dir:
        task, _, path = item.partition("=")
        if task not in TASKS or not (Path(path) / "args.yaml").exists():
            sys.exit(f"--model-dir {item}: expected TASK=PATH with PATH/args.yaml")
        model_override[task] = str(Path(path).resolve())

    cvae_override = {}
    for item in args.cvae_dir:
        task, _, path = item.partition("=")
        if task not in TASKS or not (Path(path) / "args.yaml").exists():
            sys.exit(f"--cvae-dir {item}: expected TASK=PATH with PATH/args.yaml")
        cvae_override[task] = str(Path(path).resolve())

    def load_cfg(task):
        """Base inference config of a task, with its diffusion B-spline model (released or --model-dir)."""
        with open(args.cfg_dir / TASKS[task][0]) as fp:
            cfg = yaml.safe_load(fp)
        for k in MODEL_KEYS:
            if cfg.get(k):
                cfg[k] = os.path.expandvars(cfg[k])
        if task in model_override:
            cfg["model_dir_ddpm_bspline"] = model_override[task]
        if task in cvae_override:
            cfg["model_dir_cvae_bspline"] = cvae_override[task]
        with open(Path(cfg["model_dir_ddpm_bspline"]) / "args.yaml") as fp:
            dataset_subdir = yaml.safe_load(fp)["dataset_subdir"]
        return cfg, dataset_subdir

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
    log_dir = Path(launcher.log_dir(local))

    # the config of every run, in this launch's results folder (unique, so parallel launches do not clash)
    run_cfg_dir = log_dir / "cfgs"
    run_cfg_dir.mkdir(parents=True, exist_ok=True)

    # start/goal contexts of each (target map, extra obstacles), shared by all its runs
    contexts = {}
    for task, extra in product(args.tasks, args.extra_objects):
        cfg, dataset_subdir = load_cfg(task)
        env = TASKS[task][1] if extra == "true" else short_env(dataset_subdir)
        out = log_dir / "contexts" / f"{task}_extra-objects-{extra}_seed-{args.seed}.yaml"
        contexts[task, extra] = (out, env)
        if args.dry_run:
            continue
        cfg_path = run_cfg_dir / f"contexts_{task}.yaml"
        with open(cfg_path, "w") as fp:
            yaml.dump(cfg, fp)
        subprocess.run([sys.executable, str(REPO_DIR / "experiments" / "e4_contexts.py"), "--cfg", str(cfg_path),
                        "--env", env, "--n", str(args.n_contexts), "--seed", str(args.seed), "--device", args.device,
                        "--out", str(out)],
                       check=True)

    # E1 already has: the released model on its own map, at E1's settings (15 steps, default guidance)
    e1_settings = args.ddim_steps == 15 and args.guided_steps is None and args.n_guide_steps is None
    exp_id = 0
    expected = []
    skipped = []
    for task, prior, extra, planner in product(args.tasks, args.priors, args.extra_objects, args.planners):
        if (not args.keep_e1_duplicates and e1_settings and prior == "own" and task not in model_override
                and planner in E1_PLANNERS):
            skipped.append(f"{task} / own model / extra objects {extra} / {planner}")
            continue
        source = task if prior == "own" else OTHER_MAP[task]
        cfg, source_subdir = load_cfg(source)  # inference settings are the same for the 2D maps; models: source
        context_file, env = contexts[task, extra]

        cfg["env_id_replace"] = env  # always set, so that the map planned on is explicit in args_inference.yaml
        cfg["model_selection"] = "bspline"
        cfg["planner_alg"] = planner
        cfg.update(FIXED_CFG)
        cfg["n_trajectory_samples"] = args.n_samples
        cfg["ddim"]["ddim_sampling_timesteps"] = args.ddim_steps
        if args.guided_steps is not None:
            # inference.py guides the last ceil(fraction * steps) steps; the -0.5 avoids rounding up a float error
            cfg["ddim"]["t_start_guide_steps_fraction"] = max(0.0, (args.guided_steps - 0.5) / args.ddim_steps)
        if args.n_guide_steps is not None:
            cfg["ddim"]["n_guide_steps"] = args.n_guide_steps
        cfg["noise_opt"] = dict(ddim_sampling_timesteps=args.ddim_steps, n_iters=args.noise_opt_iters,
                                lr=args.noise_opt_lr, selection=args.noise_opt_selection)

        cfg_path = run_cfg_dir / f"e4-{exp_id:04d}.yaml"
        with open(cfg_path, "w") as fp:
            yaml.dump(cfg, fp)

        exp_keys = dict(env__=short_env(env), prior__=short_env(source_subdir), extra_objects__=extra == "true",
                        planner_alg__=planner, ddim_steps__=args.ddim_steps)
        expected.append(experiment_dir(log_dir, args.seed, **exp_keys))
        launcher.add_experiment(
            **exp_keys,
            cfg_inference_path=str(cfg_path),
            selection_start_goal=str(context_file),
            n_start_goal_states=args.n_contexts,
            device=args.device,
            **FIXED_RUN_ARGS,
        )
        exp_id += 1

    if skipped:
        print(f"skipped {len(skipped)} runs that E1 already contains (same model, contexts and settings; "
              f"take them from the E1 tables, or pass --keep-e1-duplicates):")
        for s in skipped:
            print(f"  {s}")
    print(f"{exp_id} experiments -> {log_dir}")
    launcher.run(local, test=args.dry_run, sequential=args.n_parallel == 1)

    if local and not args.dry_run:
        failed = [str(d) for d in expected if len(list(d.glob("results_single_plan-*.pt"))) < args.n_contexts]
        sys.exit(report_failures(failed, len(expected), "experiments"))


if __name__ == "__main__":
    main()

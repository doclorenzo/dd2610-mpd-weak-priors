"""Write the start/goal contexts of one map to a YAML file (E4).

The inference script takes the start/goal pairs from the validation set of the *model's* dataset. When a model plans
on another map (E4 cross-map runs), the pairs must come from the target map instead, and they must be the same for all
runs we compare. This script repeats the steps of mpd-splines-public/scripts/inference/inference.py up to the choice of
the contexts (same seed, the target map's own model and dataset, same rejection of pairs in collision or too close),
and saves the pairs. The inference script reads them with `selection_start_goal=<file>`.

Usage (after `source setup/env.sh`; launch_e4.py calls it automatically):
  python experiments/e4_contexts.py --cfg <inference config of the target map> --env EnvSimple2DExtraObjectsV00 \
      --n 100 --seed 0 --out results/<e4 run>/contexts/simple2d_extra-objects-true_seed-0.yaml
"""
from mpd.utils.patches import numpy_monkey_patch

numpy_monkey_patch()

import isaacgym  # noqa: F401,E402  (must be imported before torch)

import argparse  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import yaml  # noqa: E402
from dotmap import DotMap  # noqa: E402

MPD_DIR = Path(__file__).resolve().parents[1] / "mpd-splines-public"
os.environ.setdefault("MPD_DIR", str(MPD_DIR))
sys.path.insert(0, str(MPD_DIR))

from mpd.inference.inference import EvaluationSamplesGenerator  # noqa: E402
from mpd.utils.loaders import get_planning_task_and_dataset, load_params_from_yaml  # noqa: E402
from torch_robotics.torch_utils.seed import fix_random_seed  # noqa: E402
from torch_robotics.torch_utils.torch_utils import get_torch_device, to_numpy  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cfg", required=True, help="inference config of the target map (its own model and dataset)")
    p.add_argument("--env", default=None, help="environment to check collisions in (e.g. with extra obstacles)")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu", help="as in the inference runs, so that the code path is the same")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    # the same steps as scripts/inference/inference.py, so that the contexts match the E1 runs of the same model
    fix_random_seed(args.seed)
    tensor_args = {"device": get_torch_device(args.device), "dtype": torch.float32}
    args_inference = DotMap(load_params_from_yaml(args.cfg))
    args_inference.env_id_replace = args.env
    args_inference.model_dir = os.path.expandvars(args_inference.model_dir_ddpm_bspline)
    args_train = DotMap(load_params_from_yaml(os.path.join(args_inference.model_dir, "args.yaml")))
    with tempfile.TemporaryDirectory() as tmp:
        args_train.update(**args_inference, gripper=True, reload_data=False, results_dir=tmp, load_indices=True,
                          tensor_args=tensor_args)
        planning_task, train_subset, _, val_subset, _ = get_planning_task_and_dataset(**args_train)
        generator = EvaluationSamplesGenerator(planning_task, train_subset, val_subset,
                                               selection_start_goal="validation", planner="RRTConnect",
                                               tensor_args=tensor_args, **args_inference)
        contexts = []
        for i in range(args.n):
            q_pos_start, q_pos_goal, ee_pose_goal = generator.get_data_sample(i)
            contexts.append(dict(
                q_pos_start=to_numpy(q_pos_start).tolist(),
                q_pos_goal=to_numpy(q_pos_goal).tolist(),
                # EvaluationSamplesGenerator reads it back with .view(3, 4)
                ee_pose_goal=to_numpy(ee_pose_goal)[..., :3, :].reshape(-1).tolist(),
            ))
        generator.generate_data_ompl_worker.terminate()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fp:
        fp.write(f"# start/goal contexts: {args.n} from the validation set of {args_train.dataset_subdir}, "
                 f"checked in {args.env or planning_task.env.__class__.__name__}, seed {args.seed}\n")
        yaml.safe_dump(contexts, fp, default_flow_style=None)
    print(f"saved {len(contexts)} contexts -> {out}")


if __name__ == "__main__":
    main()

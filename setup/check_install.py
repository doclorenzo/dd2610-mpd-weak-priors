"""Sanity check of the MPD environment. Run after `source setup/env.sh`:  python setup/check_install.py"""
import importlib
import sys

import isaacgym  # noqa: F401  (must be imported before torch)
import torch

print(f"python {sys.version.split()[0]}  torch {torch.__version__}  cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  device: {torch.cuda.get_device_name(0)}")

ok = True
for mod in ["isaacgym.gymapi", "torchkin", "experiment_launcher", "torch_robotics", "mp_baselines",
            "mpd", "ompl.base", "ompl.geometric", "pb_ompl.pb_ompl", "pybullet", "pinocchio", "scipy"]:
    try:
        importlib.import_module(mod)
        print(f"  [ok]   {mod}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"  [FAIL] {mod}: {type(e).__name__}: {e}")

sys.exit(0 if ok else 1)

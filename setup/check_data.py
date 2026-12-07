"""Check that the datasets and released models required by E1-E3 are present.

Run after `source setup/env.sh`:  python setup/check_data.py
Read-only: parses mpd-splines-public/scripts/inference/cfgs/config_*.yaml, expands ${MPD_DIR}
and verifies, for every task, the paths the runtime actually opens:
  <MPD_DIR>/data_trajectories/<dataset_subdir>/args.yaml                      (utils/loaders.py)
  <MPD_DIR>/data_trajectories/<dataset_subdir>/<dataset_file_merged>
  <model_dir_*>/args.yaml  and  <model_dir_*>/*.pth
Exit code 0 only if the three 2D tasks are complete and at least one Panda task is complete.
"""
import glob
import os
import re
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
MPD_DIR = REPO_DIR / "mpd-splines-public"
CFG_DIR = MPD_DIR / "scripts" / "inference" / "cfgs"
DATASET_BASE = MPD_DIR / "data_trajectories"

CFG_FILES = {
    "simple2d": "config_EnvSimple2D-RobotPointMass2D_00.yaml",
    "narrow2d": "config_EnvNarrowPassageDense2D-RobotPointMass2D_00.yaml",
    "planar2link": "config_EnvPlanar2Link-RobotPlanar2Link_00.yaml",
    "spheres3d": "config_EnvSpheres3D-RobotPanda_00.yaml",
    "warehouse": "config_EnvWarehouse-RobotPanda-config_file_v01_00.yaml",
}
MODEL_KEYS = ["model_dir_ddpm_bspline", "model_dir_cvae_bspline", "model_dir_ddpm_waypoints"]
REQUIRED_2D = ["simple2d", "narrow2d", "planar2link"]
PANDA = ["spheres3d", "warehouse"]


def read_cfg(path):
    """Minimal reader for the `model_dir_*: '<path>'` lines, so this runs without PyYAML."""
    vals = {}
    for line in path.read_text().splitlines():
        m = re.match(r"^(model_dir_[a-z_0-9]+):\s*'?([^'#]+)'?", line)
        if m:
            vals[m.group(1)] = m.group(2).strip()
    return vals


def expand(p):
    return Path(os.path.expandvars(str(p).replace("${MPD_DIR}", str(MPD_DIR))))


def short(p):
    try:
        return str(Path(p).relative_to(MPD_DIR))
    except ValueError:
        return str(p)


def field(path, key):
    m = re.search(rf"{key}___(.+?)(?:/|$)", str(path))
    return m.group(1) if m else None


def human(n):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.0f}{unit}"
        n /= 1024.0
    return f"{n:.1f}PB"


def hdf5_rows(p):
    try:
        import h5py
    except ImportError:
        return "h5py missing"
    try:
        with h5py.File(p, "r") as f:
            for key in ["q_pos", "q_pos_free", "trajectories"]:
                if key in f:
                    return f"{key}: {f[key].shape[0]} trajectories"
            return f"attrs: {dict(f.attrs)}"
    except Exception as e:  # noqa: BLE001
        return f"unreadable: {type(e).__name__}: {e}"


def check_task(task):
    """Return (ok, lines)."""
    cfg_path = CFG_DIR / CFG_FILES[task]
    if not cfg_path.exists():
        return False, [f"  [FAIL] config not found: {cfg_path}"]
    cfg = read_cfg(cfg_path)
    lines, ok = [], True

    datasets = {}
    for key in MODEL_KEYS:
        raw = cfg.get(key)
        if raw is None:
            lines.append(f"  [FAIL] {key}: not in config")
            ok = False
            continue
        mdir = expand(raw)
        pths = glob.glob(str(mdir / "*.pth"))
        has_args = (mdir / "args.yaml").exists()
        if pths and has_args:
            lines.append(f"  [ok]   {key}: {len(pths)} checkpoint(s), {human(sum(os.path.getsize(p) for p in pths))}")
        else:
            ok = False
            why = []
            if not mdir.is_dir():
                why.append("directory missing")
            if not has_args:
                why.append("args.yaml missing")
            if not pths:
                why.append("no *.pth")
            lines.append(f"  [FAIL] {key}: {', '.join(why)} -> {short(mdir)}")
        subdir = field(mdir, "dataset_subdir")
        merged = field(mdir, "dataset_file_merged")
        if subdir and merged:
            datasets[subdir] = merged
        else:
            lines.append(f"  [FAIL] {key}: cannot parse dataset_subdir/dataset_file_merged from the model path")
            ok = False

    for subdir, merged in sorted(datasets.items()):
        d = DATASET_BASE / subdir
        args_ok = (d / "args.yaml").exists()
        h5 = d / merged
        h5_ok = h5.exists()
        status = "ok" if (args_ok and h5_ok) else "FAIL"
        ok = ok and args_ok and h5_ok
        detail = [f"args.yaml {'found' if args_ok else 'MISSING'}"]
        if h5_ok:
            detail.append(f"{merged} {human(h5.stat().st_size)}")
            detail.append(hdf5_rows(h5))
        else:
            detail.append(f"{merged} MISSING")
        lines.append(f"  [{status}]   dataset {subdir}: " + "; ".join(detail))
    return ok, lines


def main():
    print(f"REPO_DIR  {REPO_DIR}")
    print(f"MPD_DIR   {MPD_DIR}")
    target = DATASET_BASE.resolve() if DATASET_BASE.exists() else DATASET_BASE
    print(f"data_trajectories -> {target}")
    if not DATASET_BASE.exists():
        print("  [FAIL] mpd-splines-public/data_trajectories does not exist")
        extracted = REPO_DIR / "data" / "data_public" / "data_trajectories"
        if extracted.exists():
            print(f"  found extracted data in {short(extracted)}, only the symlinks are missing. fix:")
            print("    ln -sfn \"$PWD/data/data_public/data_trajectories\" mpd-splines-public/data_trajectories")
            print("    ln -sfn \"$PWD/data/data_public/data_trained_models\" mpd-splines-public/data_trained_models")
        else:
            print("         fix: bash setup/download_data.sh all   (or `2d` for the 2D tasks only)")
    print()

    results = {}
    for task in REQUIRED_2D + PANDA:
        print(f"[{task}]")
        ok, lines = check_task(task)
        results[task] = ok
        for line in lines:
            print(line)
        print()

    two_d_ok = all(results[t] for t in REQUIRED_2D)
    panda_ok = any(results[t] for t in PANDA)
    print("summary")
    print(f"  E1-E3 2D tasks (from scratch + released baselines): {'complete' if two_d_ok else 'INCOMPLETE'}")
    print(f"  Panda task (released models only, Sec. 2.2)       : "
          f"{'complete: ' + ', '.join(t for t in PANDA if results[t]) if panda_ok else 'INCOMPLETE (need spheres3d or warehouse)'}")
    missing = [t for t in REQUIRED_2D + PANDA if not results[t]]
    if missing:
        print(f"  missing/incomplete: {', '.join(missing)}")
    print()
    print("section 2.3 (regenerate one 2D dataset) is independent of this check:")
    print("  data/regen/*/0/dataset.hdf5 is our generated dataset, if the generation was run")
    sys.exit(0 if (two_d_ok and panda_ok) else 1)


if __name__ == "__main__":
    main()

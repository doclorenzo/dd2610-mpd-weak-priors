"""Helpers shared by the launchers in experiments/."""
import ctypes
from pathlib import Path


def default_device():
    """cuda:0 if an NVIDIA driver is installed, else cpu.

    torch is not imported here on purpose: Isaac Gym must be imported before torch, and the launchers import the
    MPD code (which imports Isaac Gym) only later.
    """
    try:
        ctypes.CDLL("libcuda.so.1")
        return "cuda:0"
    except OSError:
        return "cpu"


def experiment_dir(log_dir, seed, **exp):
    """Results folder that experiment_launcher creates for one experiment: one `<key>_<value>` subfolder per
    argument whose name ends with `__` (as passed to Launcher.add_experiment), then the seed."""
    d = Path(log_dir)
    for k, v in exp.items():
        if k.endswith("__"):
            d = d / (k + "_" + str(v).replace(" ", "")).replace("/", "-")
    return d / str(seed)


def report_failures(failed, n_total, what):
    """experiment_launcher catches exceptions and goes on, so failed runs would go unnoticed: list them and exit
    with an error code."""
    if not failed:
        print(f"\nall {n_total} {what} finished")
        return 0
    print(f"\n{len(failed)} of {n_total} {what} did not finish (see 'Experiment failed' tracebacks above):")
    for f in failed:
        print(f"  {f}")
    return 1

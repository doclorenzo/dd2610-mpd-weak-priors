"""Helpers shared by the launchers in experiments/."""
import ctypes
import os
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


def add_slurm_arg(parser):
    """--slurm: submit the runs as SLURM jobs. experiment_launcher would do that automatically wherever `sbatch` exists,
    i.e. on every node of a SLURM cluster, also inside a GPU job, with settings that do not fit every cluster
    (partition 'gpu', conda in ~/miniconda3 or ~/anaconda3). So by default we run here, one run after the other."""
    parser.add_argument("--slurm", action="store_true",
                        help="submit every run as a SLURM job through experiment_launcher (partition 'gpu', needs conda "
                             "in ~/miniconda3 or ~/anaconda3; no failure check at the end). Default: run here (one "
                             "after the other, or --n-parallel at a time), e.g. inside your own GPU job")


def single_thread_on_cpu(device):
    """Use one CPU thread for inference on the CPU, unless OMP_NUM_THREADS is set. The networks and batches are small,
    so threading overhead dominates: on a 12-thread laptop one thread was ~1.3x faster for MPD and ~1.5x for noise_opt.
    Must be called before torch is imported."""
    if device == "cpu":
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", os.environ["OMP_NUM_THREADS"])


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

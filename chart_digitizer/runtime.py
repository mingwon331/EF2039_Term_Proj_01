"""CPU resource limits for heavy model inference.

Model inference runs on the team's laptops, so it uses only half of the physical CPU
cores and a below-normal process priority; the machine stays usable meanwhile.
"""

import os

import psutil
import torch

# Hugging Face warns on every download that Windows lacks symlink support; caching
# still works, so the warning is only noise.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def default_thread_count():
    """Half of the physical CPU cores (at least one)."""
    physical_cores = psutil.cpu_count(logical=False) or 2
    return max(1, physical_cores // 2)


def limit_cpu_usage(thread_count=None):
    """Limit torch to thread_count threads and lower this process's priority.

    Returns the number of threads in use.
    """
    thread_count = thread_count or default_thread_count()
    torch.set_num_threads(thread_count)

    # Below-normal priority on Windows, nice level 10 on Linux/macOS.
    process = psutil.Process()
    if psutil.WINDOWS:
        if process.nice() != psutil.IDLE_PRIORITY_CLASS:
            process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    elif process.nice() < 10:
        process.nice(10)
    return thread_count

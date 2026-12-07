"""Tests for the CPU resource limits used during heavy model inference."""

import psutil
import torch

from chart_digitizer.runtime import default_thread_count, limit_cpu_usage


def test_default_thread_count_is_half_the_physical_cores():
    physical_cores = psutil.cpu_count(logical=False) or 2
    assert default_thread_count() == max(1, physical_cores // 2)


def test_limit_cpu_usage_sets_torch_threads_and_lowers_priority():
    original_threads = torch.get_num_threads()
    try:
        used_threads = limit_cpu_usage(thread_count=2)
        assert used_threads == 2
        assert torch.get_num_threads() == 2
        priority = psutil.Process().nice()
        if psutil.WINDOWS:
            assert priority in (psutil.BELOW_NORMAL_PRIORITY_CLASS, psutil.IDLE_PRIORITY_CLASS)
        else:
            assert priority >= 10
    finally:
        torch.set_num_threads(original_threads)

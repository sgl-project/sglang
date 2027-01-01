import os
import re
import sys
from contextlib import nullcontext

import torch


# NOTE copied and modified from DeepGEMM
class suppress_stdout_stderr:
    def __enter__(self):
        self.outnull_file = open(os.devnull, "w")
        self.errnull_file = open(os.devnull, "w")

        self.old_stdout_fileno_undup = sys.stdout.fileno()
        self.old_stderr_fileno_undup = sys.stderr.fileno()

        self.old_stdout_fileno = os.dup(sys.stdout.fileno())
        self.old_stderr_fileno = os.dup(sys.stderr.fileno())

        self.old_stdout = sys.stdout
        self.old_stderr = sys.stderr

        os.dup2(self.outnull_file.fileno(), self.old_stdout_fileno_undup)
        os.dup2(self.errnull_file.fileno(), self.old_stderr_fileno_undup)

        sys.stdout = self.outnull_file
        sys.stderr = self.errnull_file
        return self

    def __exit__(self, *_):
        sys.stdout = self.old_stdout
        sys.stderr = self.old_stderr

        os.dup2(self.old_stdout_fileno, self.old_stdout_fileno_undup)
        os.dup2(self.old_stderr_fileno, self.old_stderr_fileno_undup)

        os.close(self.old_stdout_fileno)
        os.close(self.old_stderr_fileno)

        self.outnull_file.close()
        self.errnull_file.close()


# NOTE copied and modified from DeepGEMM
def bench_kineto(
    fn,
    kernel_names,
    num_tests: int = 30,
    suppress_kineto_output: bool = False,
    trace_path: str = None,
    flush_l2: bool = True,
    with_multiple_kernels: bool = False,
):
    # Conflict with Nsight Systems
    using_nsys = int(os.environ.get("SGLANG_NSYS_PROFILING", 0))

    # By default, flush L2 with an excessive 8GB memset to give the GPU some (literal) chill time without full idle
    flush_l2_size = int(8e9 // 4)

    # For some auto-tuning kernels with prints
    fn()

    # Profile
    suppress = (
        suppress_stdout_stderr
        if suppress_kineto_output and not using_nsys
        else nullcontext
    )
    with suppress():
        schedule = (
            torch.profiler.schedule(wait=0, warmup=1, active=1, repeat=1)
            if not using_nsys
            else None
        )
        profiler = (
            torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA],
                schedule=schedule,
                acc_events=True,
            )
            if not using_nsys
            else nullcontext()
        )
        with profiler:
            for i in range(2):
                for _ in range(num_tests):
                    if flush_l2:
                        torch.empty(
                            flush_l2_size, dtype=torch.int, device="cuda"
                        ).zero_()
                    fn()
                if not using_nsys:
                    torch.cuda.synchronize()
                    profiler.step()

    # Return 1 if using Nsight Systems
    if using_nsys:
        return 1

    # Read unformatted profiler events; device times are in microseconds.
    assert isinstance(kernel_names, str) or isinstance(kernel_names, tuple)
    is_tuple = isinstance(kernel_names, tuple)
    events = profiler.key_averages()
    kernel_names = (kernel_names,) if isinstance(kernel_names, str) else kernel_names
    assert all([isinstance(name, str) for name in kernel_names])
    # Check if profiler captured any events (can be empty with some CUDA versions)
    if not events:
        print(
            "WARNING: Profiler returned no events — falling back to wall-clock timing"
        )
        import time

        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(num_tests):
            fn()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / num_tests
        return tuple([elapsed] * len(kernel_names)) if is_tuple else elapsed

    matched_events = [
        [event for event in events if re.search(name, event.key) is not None]
        for name in kernel_names
    ]
    if not with_multiple_kernels:
        for name, matches in zip(kernel_names, matched_events):
            assert len(matches) == 1, (
                f"Expected one profiler event for {name!r}, "
                f"got {[event.key for event in matches]}"
            )

    # Save chrome traces
    if trace_path is not None:
        profiler.export_chrome_trace(trace_path)

    # Weight matched event averages by their invocation counts, then return seconds.
    kernel_times = [
        sum(event.device_time_total for event in matches)
        / sum(event.count for event in matches)
        / 1e6
        for matches in matched_events
    ]

    return tuple(kernel_times) if is_tuple else kernel_times[0]

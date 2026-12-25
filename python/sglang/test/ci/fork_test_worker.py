"""Execute test files in isolated fork children of a preloaded interpreter."""

import argparse
import ctypes
import importlib
import json
import os
import runpy
import signal
import sys
import time
import traceback


def _has_cuda_driver() -> bool:
    try:
        ctypes.CDLL("libcuda.so.1")
    except OSError:
        return False
    return True


def _preload_common_modules(extra_modules: list[str]) -> None:
    """Load the expensive common stack without creating a CUDA context."""
    if _has_cuda_driver():
        # A child forked after the parent called cuInit or loaded a CUDA kernel
        # library (flashinfer, sgl_kernel) crashes on its first driver call, so
        # the parent checks CUDA through NVML and leaves extra modules to children.
        os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
        if extra_modules:
            print(
                f"fork test worker: CUDA driver found, not preloading {extra_modules}",
                file=sys.stderr,
                flush=True,
            )
            extra_modules = []

    import numpy  # noqa: F401
    import pytest  # noqa: F401
    import scipy  # noqa: F401
    import torch
    import triton  # noqa: F401

    for name in extra_modules:
        importlib.import_module(name)

    if torch.cuda.is_initialized():
        raise RuntimeError("fork test worker initialized CUDA before forking")


def _normalize_exit_code(code) -> int:
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    print(code, file=sys.stderr, flush=True)
    return 1


def _run_file(filename: str) -> int:
    sys.argv = [filename, "-f"]
    # Match ``python /path/to/test.py``: tests may import helper modules that
    # live next to the executed file. runpy.run_path() does not update
    # sys.path[0] for us, and this child exits after the file finishes.
    sys.path[0] = os.path.dirname(os.path.abspath(filename))
    try:
        runpy.run_path(filename, run_name="__main__")
        return 0
    except SystemExit as exc:
        return _normalize_exit_code(exc.code)
    except BaseException:
        traceback.print_exc()
        return 1


def _wait_status_to_returncode(status: int) -> int:
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    if os.WIFSIGNALED(status):
        return 128 + os.WTERMSIG(status)
    return 1


def run_file_in_fork(
    filename: str, output_path: str | None = None
) -> tuple[int, float]:
    sys.stdout.flush()
    sys.stderr.flush()
    tic = time.perf_counter()
    child_pid = os.fork()
    if child_pid == 0:
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        if output_path is not None:
            out_fd = os.open(output_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            os.dup2(out_fd, 1)
            os.dup2(out_fd, 2)
            os.close(out_fd)
        returncode = _run_file(filename)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(max(0, min(returncode, 255)))

    _, status = os.waitpid(child_pid, 0)
    return _wait_status_to_returncode(status), time.perf_counter() - tic


def main() -> int:
    if not hasattr(os, "fork"):
        raise RuntimeError("fork test worker requires a POSIX platform")

    parser = argparse.ArgumentParser()
    parser.add_argument("--result-fd", type=int, required=True)
    parser.add_argument("--preload", nargs="*", default=[])
    args = parser.parse_args()
    _preload_common_modules(args.preload)

    with os.fdopen(args.result_fd, "w", buffering=1) as result_stream:
        for line in sys.stdin:
            command = json.loads(line)
            if command.get("command") == "stop":
                break

            filename = command["filename"]
            returncode, elapsed = run_file_in_fork(
                filename, output_path=command.get("output_path")
            )
            result_stream.write(
                json.dumps(
                    {
                        "filename": filename,
                        "returncode": returncode,
                        "elapsed": elapsed,
                    }
                )
                + "\n"
            )

    return 0


if __name__ == "__main__":
    # Ignore Ctrl-C in the preloader. The active child keeps the default
    # handler, while suite timeouts terminate the complete process tree.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    raise SystemExit(main())

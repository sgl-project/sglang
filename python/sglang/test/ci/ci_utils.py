import json
import logging
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Union

from sglang.srt.debug_utils import cuda_coredump
from sglang.srt.utils.process import kill_process_tree
from sglang.test.ci.ci_register import CIRegistry

# Configure logger to output to stdout
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


@dataclass
class TestFile:
    name: str
    estimated_time: float = 60


class _ForkTestWorker:
    """Preloaded interpreter that forks an isolated child for each test file."""

    def __init__(
        self,
        preload_modules: List[str],
        batch_size: int = 1,
        env: Optional[Dict[str, str]] = None,
    ):
        self._preload_modules = preload_modules
        self._batch_size = batch_size
        self._env = env
        self.process: Optional[subprocess.Popen] = None
        self.result_stream = None
        self.files_run = 0

    def _ensure_started(self) -> None:
        if self.process is not None and self.files_run < self._batch_size:
            return
        self.close()
        result_read_fd, result_write_fd = os.pipe()
        worker_path = os.path.join(os.path.dirname(__file__), "fork_test_worker.py")
        cmd = [sys.executable, worker_path, "--result-fd", str(result_write_fd)]
        if self._preload_modules:
            cmd += ["--preload", *self._preload_modules]
        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=None,
            stderr=None,
            text=True,
            env=self._env,
            pass_fds=(result_write_fd,),
        )
        os.close(result_write_fd)
        self.result_stream = os.fdopen(result_read_fd)
        self.files_run = 0

    def run(
        self, filename: str, output_path: Optional[str] = None
    ) -> tuple[int, float]:
        self._ensure_started()
        proc, stream = self.process, self.result_stream
        tic = time.perf_counter()
        if proc is None or proc.poll() is not None or proc.stdin is None:
            self.close()
            return 1, 0.0
        payload = {"filename": filename}
        if output_path is not None:
            payload["output_path"] = output_path
        try:
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
            result_line = stream.readline()
        except (BrokenPipeError, OSError):
            self.close()
            return 1, time.perf_counter() - tic
        if not result_line:
            self.close()
            return 1, time.perf_counter() - tic
        try:
            result = json.loads(result_line)
        except json.JSONDecodeError:
            self.close()
            return 1, time.perf_counter() - tic
        self.files_run += 1
        ret_code = int(result["returncode"])
        if ret_code != 0 or self.files_run >= self._batch_size:
            self.close()
        return ret_code, time.perf_counter() - tic

    def close(self, terminate: bool = False):
        proc, stream = self.process, self.result_stream
        self.process = None
        self.result_stream = None
        self.files_run = 0
        if proc is None:
            return
        if proc.poll() is None:
            if terminate:
                kill_process_tree(proc.pid)
            elif proc.stdin is not None:
                try:
                    proc.stdin.write(json.dumps({"command": "stop"}) + "\n")
                    proc.stdin.flush()
                    proc.wait(timeout=10)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    kill_process_tree(proc.pid)
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
        if stream is not None:
            stream.close()


# Patterns that indicate retriable accuracy/performance failures
RETRIABLE_PATTERNS = [
    r"AssertionError:.*not greater than",
    r"AssertionError:.*not less than",
    r"AssertionError:.*not equal to",
    r"AssertionError:.*!=.*expected",
    r"accuracy",
    r"score",
    r"latency",
    r"throughput",
    r"timeout",
]

# XPU/B580 device-resource flakes. Matched BEFORE the non-retriable list so
# transient GPU OOMs / slow cold-cache server starts get one clean re-run.
INFRA_RETRIABLE_PATTERNS = [
    r"UR_RESULT_ERROR_OUT_OF_RESOURCES",
    r"XPU out of memory",
    r"Server failed to start within the timeout",
]

# Patterns that indicate non-retriable failures (real code errors)
NON_RETRIABLE_PATTERNS = [
    r"SyntaxError",
    r"ImportError",
    r"ModuleNotFoundError",
    r"NameError",
    r"TypeError",
    r"AttributeError",
    r"RuntimeError",
    r"CUDA out of memory",
    r"OOM",
    r"Segmentation fault",
    r"core dumped",
    r"ConnectionRefusedError",
    r"FileNotFoundError",
]


def is_retriable_failure(output: str) -> tuple[bool, str]:
    """
    Determine if a test failure is retriable based on output patterns.

    Returns:
        tuple: (is_retriable, reason)
    """
    # XPU infra flakes take precedence over the non-retriable list.
    for pattern in INFRA_RETRIABLE_PATTERNS:
        if re.search(pattern, output, re.IGNORECASE):
            return True, f"retriable XPU infra flake: {pattern}"

    # Check for non-retriable patterns first
    for pattern in NON_RETRIABLE_PATTERNS:
        if re.search(pattern, output, re.IGNORECASE):
            return False, f"non-retriable error: {pattern}"

    # Check for retriable patterns
    for pattern in RETRIABLE_PATTERNS:
        if re.search(pattern, output, re.IGNORECASE):
            return True, f"retriable pattern: {pattern}"

    # If we have an AssertionError but didn't match non-retriable, assume retriable
    if re.search(r"AssertionError", output):
        return True, "AssertionError (assuming retriable)"

    # Default: not retriable
    return False, "unknown failure type"


def _relay_output(src, dst) -> None:
    """Copy a child's raw output to `dst` as it arrives."""
    with src:
        for chunk in iter(lambda: src.read1(1 << 16), b""):
            dst.flush()
            dst.buffer.write(chunk)
            dst.buffer.flush()


def run_with_timeout(
    func: Callable,
    args: tuple = (),
    kwargs: Optional[dict] = None,
    timeout: float = None,
):
    """Run a function with timeout."""
    ret_value = []

    def _target_func():
        ret_value.append(func(*args, **(kwargs or {})))

    # Daemon: on timeout the thread may stay blocked waiting on a process that
    # cannot be killed, and must not keep the interpreter from exiting.
    t = threading.Thread(target=_target_func, daemon=True)
    t.start()
    t.join(timeout=timeout)
    if t.is_alive():
        raise TimeoutError()

    if not ret_value:
        raise RuntimeError()

    return ret_value[0]


def write_github_step_summary(content: str):
    """Write content to GitHub Step Summary if available."""
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a") as f:
            f.write(content)


def _repo_relative_path(p: str) -> str:
    """Return path stripped to repo-relative form (e.g. 'test/srt/foo.py').

    Used in the machine-readable TIMINGS block so downstream scrapers
    get a stable key regardless of CI runner checkout layout.
    """
    if not os.path.isabs(p):
        p = os.path.join(os.getcwd(), p)
    marker = "/sglang/"
    idx = p.rfind(marker)
    return p[idx + len(marker) :] if idx >= 0 else p


# Slow-run variance is largely additive (cold HF cache, slow server launch), so
# the multiplier alone under-provisions at both ends: test_encoder_dp runs
# 200-426s but once took over 1185s against a 1.5x budget of 765s, and
# test_lora_deepseek_v3_base_logprob_diff (est 1800) landed on exactly 1.5 * est.
# Every file gets the same absolute slack on top of the proportional one.
DERIVED_TIMEOUT_SLACK = 1800.0
DERIVED_TIMEOUT_FACTOR = 1.5


def derive_timeout_per_file(est_time: float) -> float:
    est = float(est_time)
    return max(est * DERIVED_TIMEOUT_FACTOR, est + DERIVED_TIMEOUT_SLACK)


def _write_metrics_record(
    filename: str,
    file_passed: bool,
    elapsed: float,
    error_reason: Optional[str] = None,
) -> None:
    metrics_path = os.environ.get("SGLANG_TEST_METRICS_FILE")
    if not metrics_path:
        return
    try:
        incremental_record = {
            "kind": "file",
            "test_file": os.path.basename(filename),
            "status": "pass" if file_passed else "fail",
            "duration": round(elapsed, 2),
        }
        if not file_passed and error_reason:
            incremental_record["error"] = error_reason
        with open(metrics_path, "a") as f:
            f.write(json.dumps(incremental_record) + "\n")
    except OSError:
        pass


def _resolve_file_budget(
    file: Union[TestFile, CIRegistry],
    timeout_per_file: Optional[float],
    timeout_overrides: Optional[Dict[str, float]],
) -> tuple[str, float, float, float]:
    if isinstance(file, CIRegistry):
        filename, estimated_time = file.filename, file.est_time
    else:
        # FIXME: remove this branch after migrating all tests to use CIRegistry
        filename, estimated_time = file.name, file.estimated_time

    base_timeout = (
        timeout_per_file
        if timeout_per_file is not None
        else derive_timeout_per_file(estimated_time)
    )
    first_timeout = base_timeout
    for suffix, override in (timeout_overrides or {}).items():
        if filename == suffix or filename.endswith("/" + suffix):
            first_timeout = min(base_timeout, override)
    return filename, estimated_time, base_timeout, first_timeout


def _run_files_parallel_fork(
    files: Union[List[TestFile], List[CIRegistry]],
    timeout_per_file: Optional[float],
    continue_on_error: bool,
    fork_worker_batch_size: int,
    fork_worker_preload: Optional[List[str]],
    fork_worker_concurrency: int,
    timeout_overrides: Optional[Dict[str, float]],
    passed_tests: List[str],
    failed_tests: List[tuple[str, str]],
    file_elapsed: Dict[str, float],
) -> bool:
    items = [
        (i, *_resolve_file_budget(f, timeout_per_file, timeout_overrides))
        for i, f in enumerate(files)
    ]
    # LPT order across worker threads so slow files start first.
    items.sort(key=lambda item: item[2], reverse=True)
    work_queue: queue.Queue = queue.Queue()
    for item in items:
        work_queue.put(item)

    worker_env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    state_lock = threading.Lock()
    stop_event = threading.Event()
    total_files = len(files)

    with tempfile.TemporaryDirectory(prefix="sglang-fork-logs-") as log_dir:

        def worker_loop(worker_id: int) -> None:
            worker = _ForkTestWorker(
                fork_worker_preload or [],
                batch_size=fork_worker_batch_size,
                env=worker_env,
            )
            try:
                while not stop_event.is_set():
                    try:
                        idx, filename, estimated_time, _, file_timeout = (
                            work_queue.get_nowait()
                        )
                    except queue.Empty:
                        break
                    full_path = os.path.join(os.getcwd(), filename)
                    out_path = os.path.join(log_dir, f"w{worker_id}-{idx}.log")
                    with state_lock:
                        logger.info(
                            f"[Worker {worker_id}] Start ({idx}/{total_files - 1}): {filename}"
                        )
                    try:
                        ret_code, elapsed = run_with_timeout(
                            worker.run,
                            args=(full_path, out_path),
                            timeout=file_timeout,
                        )
                        error_reason = (
                            None if ret_code == 0 else f"exit code {ret_code}"
                        )
                    except TimeoutError:
                        worker.close(terminate=True)
                        elapsed = float(file_timeout)
                        error_reason = f"timeout after {file_timeout}s"

                    captured = ""
                    if os.path.exists(out_path):
                        with open(out_path, errors="ignore") as f:
                            captured = f.read()
                    file_passed = error_reason is None
                    with state_lock:
                        file_elapsed[filename] = elapsed
                        logger.info(
                            f".\n.\nBegin ({idx}/{total_files - 1}):\npython3 {full_path}\n.\n.\n"
                        )
                        if captured:
                            sys.stdout.write(captured)
                            if not captured.endswith("\n"):
                                sys.stdout.write("\n")
                            sys.stdout.flush()
                        logger.info(
                            f".\n.\nEnd ({idx}/{total_files - 1}):\n{filename=}, {elapsed=:.0f}, {estimated_time=}\n.\n.\n"
                        )
                        if file_passed:
                            passed_tests.append(filename)
                        else:
                            tag = (
                                "TIMEOUT"
                                if error_reason.startswith("timeout")
                                else "FAILED"
                            )
                            logger.info(f"\n{tag}: {filename} ({error_reason})\n")
                            failed_tests.append((filename, error_reason))
                            if not continue_on_error:
                                stop_event.set()
                        _write_metrics_record(
                            filename, file_passed, elapsed, error_reason
                        )
            finally:
                worker.close()

        threads = [
            threading.Thread(target=worker_loop, args=(wid,))
            for wid in range(min(fork_worker_concurrency, total_files))
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    return not failed_tests


def run_unittest_files(
    files: Union[List[TestFile], List[CIRegistry]],
    timeout_per_file: Optional[float] = None,
    continue_on_error: bool = False,
    enable_retry: bool = False,
    max_attempts: int = 2,
    retry_wait_seconds: int = 60,
    fork_worker_batch_size: int = 1,
    fork_worker_preload: Optional[List[str]] = None,
    fork_worker_concurrency: int = 1,
    timeout_overrides: Optional[Dict[str, float]] = None,
):
    """
    Run a list of test files.

    Args:
        files: List of TestFile objects to run
        timeout_per_file: Fixed timeout in seconds for every test file, or None
                          to derive each file's budget from its own est_time.
        continue_on_error: If True, continue running remaining tests even if one fails.
                          If False, stop at first failure (default behavior for PR tests).
        enable_retry: If True, retry failed tests that appear to be accuracy/performance
                     assertion failures (not code errors).
        max_attempts: Maximum number of attempts per file including initial run (default: 2).
        retry_wait_seconds: Seconds to wait between retries (default: 60).
        fork_worker_batch_size: Number of files served by one preloaded fork
                                worker. Each file still runs in a fresh child
                                process. One keeps the existing exec behavior.
        fork_worker_preload: Extra modules the fork worker imports before
                             forking, so each child inherits them.
        timeout_overrides: First-attempt timeouts keyed by path suffix; retries use the above.
    """
    coredump_enabled = cuda_coredump.is_enabled()
    if coredump_enabled:
        cuda_coredump.cleanup_dump_dir()

    tic = time.perf_counter()
    success = True
    passed_tests = []
    failed_tests = []
    retried_tests = []  # Track which tests were retried
    # Per-file elapsed seconds, latest attempt wins. Consumed by the
    # TIMINGS block emitted at the end of this function.
    file_elapsed: Dict[str, float] = {}
    use_fork_worker = fork_worker_batch_size > 1 and not enable_retry
    fork_worker = (
        _ForkTestWorker(fork_worker_preload or [], batch_size=fork_worker_batch_size)
        if use_fork_worker and fork_worker_concurrency == 1
        else None
    )

    if use_fork_worker and fork_worker_concurrency > 1:
        success = _run_files_parallel_fork(
            files=files,
            timeout_per_file=timeout_per_file,
            continue_on_error=continue_on_error,
            fork_worker_batch_size=fork_worker_batch_size,
            fork_worker_preload=fork_worker_preload,
            fork_worker_concurrency=fork_worker_concurrency,
            timeout_overrides=timeout_overrides,
            passed_tests=passed_tests,
            failed_tests=failed_tests,
            file_elapsed=file_elapsed,
        )
        files_to_run = []
    else:
        files_to_run = files

    for i, file in enumerate(files_to_run):
        filename, estimated_time, base_timeout, first_timeout = _resolve_file_budget(
            file, timeout_per_file, timeout_overrides
        )

        process = None
        output_lines = []

        def run_one_file(filename, capture_output=False):
            nonlocal process, output_lines, fork_worker

            full_path = os.path.join(os.getcwd(), filename)
            logger.info(
                f".\n.\nBegin ({i}/{len(files) - 1}):\npython3 {full_path}\n.\n.\n"
            )
            file_tic = time.perf_counter()

            if use_fork_worker:
                ret_code, elapsed = fork_worker.run(full_path)
            elif capture_output:
                # Capture output for retry decision
                cmd = ["python3", full_path, "-f"]
                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="ignore",  # Ignore non-UTF-8 bytes to prevent UnicodeDecodeError
                )
                output_lines = []

                def read_output():
                    for line in process.stdout:
                        logger.info(line.rstrip())
                        output_lines.append(line)

                # Read stdout on a background thread so the main thread won't block on EOF.
                reader_thread = threading.Thread(target=read_output, daemon=True)
                reader_thread.start()
                process.wait()
                # Bounded wait for the reader to finish.
                reader_thread.join(timeout=60)
            else:
                cmd = ["python3", full_path, "-f"]
                # Relay output through pipes instead of handing the child our
                # stdout/stderr: a child stuck in the kernel would otherwise keep
                # them open, and `docker exec` would not return after we exit.
                process = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                )
                relays = [
                    threading.Thread(target=_relay_output, args=(src, dst), daemon=True)
                    for src, dst in (
                        (process.stdout, sys.stdout),
                        (process.stderr, sys.stderr),
                    )
                ]
                for relay in relays:
                    relay.start()
                process.wait()
                # Short bound: a leaked grandchild may still hold the pipes.
                for relay in relays:
                    relay.join(timeout=5)

            if not use_fork_worker:
                elapsed = time.perf_counter() - file_tic
                ret_code = process.returncode
            file_elapsed[filename] = elapsed

            logger.info(
                f".\n.\nEnd ({i}/{len(files) - 1}):\n{filename=}, {elapsed=:.0f}, {estimated_time=}\n.\n.\n"
            )
            return ret_code

        # Retry loop for each file
        attempt = 1
        file_passed = False
        was_retried = False
        unkillable = False

        while attempt <= (max_attempts if enable_retry else 1):
            file_timeout = first_timeout if attempt == 1 else base_timeout
            if attempt > 1:
                logger.info(
                    f"\n[CI Retry] Attempt {attempt}/{max_attempts} for {filename}\n"
                )
                was_retried = True

            try:
                ret_code = run_with_timeout(
                    run_one_file,
                    args=(filename,),
                    kwargs={"capture_output": enable_retry},
                    timeout=file_timeout,
                )

                if ret_code == 0:
                    file_passed = True
                    if was_retried:
                        logger.info(
                            f"\n✓ PASSED on retry (attempt {attempt}): {filename}\n"
                        )
                        retried_tests.append((filename, attempt, "passed"))
                    passed_tests.append(filename)
                    break
                else:
                    # Check if we should retry
                    if enable_retry and attempt < max_attempts:
                        output = "".join(output_lines)
                        is_retriable, reason = is_retriable_failure(output)

                        if is_retriable:
                            logger.info(f"\n[CI Retry] {filename} failed with {reason}")
                            logger.info(
                                f"[CI Retry] Waiting {retry_wait_seconds}s before retry...\n"
                            )
                            time.sleep(retry_wait_seconds)
                            attempt += 1
                            continue
                        else:
                            logger.info(
                                f"\n[CI Retry] {filename} failed with {reason} - not retrying\n"
                            )

                    # No retry or not retriable
                    logger.info(
                        f"\n✗ FAILED: {filename} returned exit code {ret_code}\n"
                    )
                    if was_retried:
                        retried_tests.append((filename, attempt, "failed"))
                    failed_tests.append((filename, f"exit code {ret_code}"))
                    break

            except TimeoutError:
                if fork_worker is not None:
                    fork_worker.close(terminate=True)
                elif process is not None:
                    try:
                        kill_process_tree(process.pid)
                    except RuntimeError as e:
                        # A process that survives SIGKILL is stuck in the kernel,
                        # usually in the GPU driver; the device is unusable now.
                        logger.info(f"\n{e}\n")
                        unkillable = True
                time.sleep(5)
                # TimeoutError aborts run_one_file before its elapsed write;
                # record the timeout cap as an upper bound so the file still
                # appears in the TIMINGS block below.
                file_elapsed[filename] = float(file_timeout)
                # Retry once on timeout: usually a stuck server / hung device.
                # A real hang times out again and is reported.
                if enable_retry and attempt < max_attempts and not unkillable:
                    logger.info(
                        f"\n[CI Retry] {filename} timed out after "
                        f"{file_timeout}s; waiting {retry_wait_seconds}s "
                        f"before retry (attempt {attempt + 1}/{max_attempts})\n"
                    )
                    time.sleep(retry_wait_seconds)
                    attempt += 1
                    continue
                logger.info(f"\n✗ TIMEOUT: {filename} after {file_timeout} seconds\n")
                if was_retried:
                    retried_tests.append((filename, attempt, "timeout"))
                reason = f"timeout after {file_timeout}s"
                if unkillable:
                    reason += "; process could not be killed"
                failed_tests.append((filename, reason))
                break

        if not file_passed:
            success = False

        # Flush per-file so a SIGKILL mid-suite still surfaces completed files.
        if filename in file_elapsed:
            reason = (
                None
                if file_passed
                else next((r for f, r in failed_tests if f == filename), None)
            )
            _write_metrics_record(filename, file_passed, file_elapsed[filename], reason)

        if unkillable:
            logger.info(
                "\nStopping the suite: a test process survived SIGKILL, so the "
                "remaining files would run on a stuck device.\n"
            )
            break
        if not file_passed and not continue_on_error:
            break

    if fork_worker is not None:
        fork_worker.close()

    elapsed_total = time.perf_counter() - tic

    if coredump_enabled and not success:
        cuda_coredump.report()

    if success:
        logger.info(f"Success. Time elapsed: {elapsed_total:.2f}s")
    else:
        logger.info(f"Fail. Time elapsed: {elapsed_total:.2f}s")

    # Print summary
    logger.info(f"\n{'=' * 60}")
    logger.info(f"Test Summary: {len(passed_tests)}/{len(files)} passed")
    if enable_retry and retried_tests:
        logger.info(f"Retries: {len(retried_tests)} test(s) were retried")
    logger.info(f"{'=' * 60}")
    if passed_tests:
        logger.info("✓ PASSED:")
        for test in passed_tests:
            logger.info(f"  {test}")
    if failed_tests:
        logger.info("\n✗ FAILED:")
        for test, reason in failed_tests:
            logger.info(f"  {test} ({reason})")
    if retried_tests:
        logger.info("\n↻ RETRIED:")
        for test, attempts, result in retried_tests:
            logger.info(f"  {test} ({attempts} attempts, {result})")
    logger.info(f"{'=' * 60}\n")

    # Machine-readable timings block for downstream scrapers/dashboards.
    # One JSON object per executed file (post-retry: only the latest
    # attempt's elapsed is recorded). Files skipped via fail-fast
    # (continue_on_error=False) are omitted. Job wall-clock is read
    # separately from the GitHub Actions API by consumers, so we don't
    # emit any aggregate fields here.
    passed_set = set(passed_tests)
    logger.info("========== TIMINGS BEGIN ==========")
    for fname, elapsed in file_elapsed.items():
        logger.info(
            json.dumps(
                {
                    "file": _repo_relative_path(fname),
                    "passed": fname in passed_set,
                    "elapsed": round(elapsed),
                }
            )
        )
    logger.info("========== TIMINGS END ==========")

    # Write GitHub Step Summary only if retries occurred
    if retried_tests:
        passed_on_retry = [t for t, _, r in retried_tests if r == "passed"]
        failed_after_retry = [t for t, _, r in retried_tests if r != "passed"]
        summary = f"**↻ Retried {len(retried_tests)} test(s):**\n"
        if passed_on_retry:
            summary += f"- ✓ Passed on retry: {', '.join(passed_on_retry)}\n"
        if failed_after_retry:
            summary += f"- ✗ Still failed: {', '.join(failed_after_retry)}\n"
        write_github_step_summary(summary)

    return 0 if success else -1

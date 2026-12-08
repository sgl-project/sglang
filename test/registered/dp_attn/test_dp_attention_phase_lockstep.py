"""DP-attention phase lockstep under mixed prefill and decode traffic.

--enable-dp-phase-lockstep makes every DP rank run the same phase in a pass:
while any rank prefills, ranks without prefill idle instead of decoding. Each
rank must then enter the same scheduler gathers, or the group hangs, and the
prefill CUDA graph must not replay less often than without the option.

The test serves the same streaming workload on a tp2/dp2 server twice, with
the prefill delayer alone and with lockstep on top, and compares the two runs:
every request completes, lockstep is active, the prefill graph replay rate
does not drop, and output throughput stays within a tolerance. The measured
numbers of both runs go to the job summary.
"""

import os
import re
import shutil
import tempfile
import unittest

from sglang.benchmark.serving import run_benchmark
from sglang.srt.utils import get_device_capability, is_blackwell, kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TARGET_MODEL_EAGLE_DP_ATTN,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    get_benchmark_args,
    popen_launch_server,
    write_github_step_summary,
)

register_cuda_ci(est_time=900, stage="weekly", runner_config="2-gpu-large")

_PREFILL_GRAPH_PATTERN = re.compile(r"Prefill batch.*cuda graph: (True|False)")
_LOCKSTEP_INERT_MESSAGE = "--enable-dp-phase-lockstep is inert"

_NUM_PROMPTS = 256
_MAX_CONCURRENCY = 32
# Two chunks of prefill per request, then a decode long enough that new
# prefills keep arriving while peers decode.
_INPUT_LEN = 4096
_OUTPUT_LEN = 512
_CHUNKED_PREFILL_SIZE = 2048
# Lockstep trades decode passes for graph replay; it may not cost more than
# this share of the delayer-only output throughput on this workload.
_MIN_THROUGHPUT_RATIO = 0.8


def _select_attention_backend() -> str:
    major, minor = get_device_capability()
    if major == 9:
        return "fa3"
    if is_blackwell():
        return "fa4"
    raise NotImplementedError(
        "DP attention phase lockstep test only supports Hopper (fa3) and "
        f"Blackwell (fa4); got compute capability {major}.{minor}"
    )


def _serve_and_measure(model: str, extra_args: list[str]) -> dict:
    """Serve the workload once; return the benchmark result plus log facts."""
    base_url = DEFAULT_URL_FOR_TEST
    log_dir = tempfile.mkdtemp(prefix="dp_attn_phase_lockstep_")
    stdout_path = os.path.join(log_dir, "server.out")
    stderr_path = os.path.join(log_dir, "server.err")
    process = None
    try:
        with open(stdout_path, "w") as stdout, open(stderr_path, "w") as stderr:
            process = popen_launch_server(
                model,
                base_url,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=[
                    "--trust-remote-code",
                    "--tp",
                    "2",
                    "--attn-dp-size",
                    "2",
                    "--attention-backend",
                    _select_attention_backend(),
                    "--moe-runner-backend",
                    "triton",
                    "--cuda-graph-backend-prefill=breakable",
                    "--chunked-prefill-size",
                    str(_CHUNKED_PREFILL_SIZE),
                    "--mem-fraction-static",
                    "0.70",
                    "--enable-prefill-delayer",
                    *extra_args,
                ],
                return_stdout_stderr=(stdout, stderr),
            )
            args = get_benchmark_args(
                base_url=base_url,
                dataset_name="random",
                tokenizer=model,
                num_prompts=_NUM_PROMPTS,
                random_input_len=_INPUT_LEN,
                random_output_len=_OUTPUT_LEN,
                max_concurrency=_MAX_CONCURRENCY,
            )
            warmup_args = get_benchmark_args(
                base_url=base_url,
                dataset_name="random",
                tokenizer=model,
                num_prompts=16,
                random_input_len=_INPUT_LEN,
                random_output_len=_OUTPUT_LEN,
                max_concurrency=_MAX_CONCURRENCY,
            )
            run_benchmark(warmup_args)
            # Count only the measured run's prefill batches.
            offsets = [os.path.getsize(path) for path in (stdout_path, stderr_path)]
            result = run_benchmark(args)
        logs = []
        for path, offset in zip((stdout_path, stderr_path), offsets, strict=True):
            with open(path, "rb") as log:
                startup = log.read(offset).decode(errors="replace")
                logs.append((startup, log.read().decode(errors="replace")))
        replays = [
            match == "True"
            for _, measured in logs
            for match in _PREFILL_GRAPH_PATTERN.findall(measured)
        ]
        return {
            "bench": result,
            "prefill_batches": len(replays),
            "prefill_graph_rate": sum(replays) / len(replays) if replays else 0.0,
            "lockstep_inert": any(
                _LOCKSTEP_INERT_MESSAGE in startup for startup, _ in logs
            ),
        }
    finally:
        if process is not None:
            kill_process_tree(process.pid)
        shutil.rmtree(log_dir, ignore_errors=True)


def _summary_row(name: str, run: dict) -> str:
    bench = run["bench"]
    return (
        f"| {name} | {run['prefill_graph_rate']:.1%} ({run['prefill_batches']}) "
        f"| {bench['output_throughput']:.0f} "
        f"| {bench['median_ttft_ms']:.0f} / {bench['p90_ttft_ms']:.0f} "
        f"| {bench['median_tpot_ms']:.1f} / {bench['p90_tpot_ms']:.1f} |\n"
    )


class TestDPAttentionPhaseLockstep(CustomTestCase):
    def test_lockstep_completes_and_keeps_prefill_graph_replay(self):
        model = DEFAULT_TARGET_MODEL_EAGLE_DP_ATTN
        delayer_only = _serve_and_measure(model, [])
        lockstep = _serve_and_measure(model, ["--enable-dp-phase-lockstep"])

        write_github_step_summary(
            "### DP attention phase lockstep (tp2/dp2, "
            f"{_NUM_PROMPTS} prompts, {_INPUT_LEN} in / {_OUTPUT_LEN} out, "
            f"concurrency {_MAX_CONCURRENCY})\n"
            "| arm | prefill graph replay (batches) | output tok/s "
            "| TTFT p50 / p90 (ms) | TPOT p50 / p90 (ms) |\n"
            "|---|---|---|---|---|\n"
            + _summary_row("delayer only", delayer_only)
            + _summary_row("+ lockstep", lockstep)
        )

        # A rank left alone in a gather hangs the group; requests then never finish.
        for run in (delayer_only, lockstep):
            self.assertEqual(run["bench"]["completed"], _NUM_PROMPTS)
            self.assertGreater(run["prefill_batches"], 0)
        self.assertFalse(
            lockstep["lockstep_inert"],
            "the server reported --enable-dp-phase-lockstep as inert",
        )
        self.assertGreaterEqual(
            lockstep["prefill_graph_rate"],
            delayer_only["prefill_graph_rate"],
            "lockstep replayed the prefill CUDA graph less often than the "
            "prefill delayer alone",
        )
        self.assertGreaterEqual(
            lockstep["bench"]["output_throughput"],
            _MIN_THROUGHPUT_RATIO * delayer_only["bench"]["output_throughput"],
            "lockstep cost more output throughput than the tolerance allows",
        )


if __name__ == "__main__":
    unittest.main()

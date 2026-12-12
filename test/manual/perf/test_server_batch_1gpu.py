import io
import re
import unittest

import numpy as np

from sglang.benchmark.server_batch import BenchArgs as ServerBatchBenchArgs
from sglang.benchmark.server_batch import run_benchmark as run_server_batch_benchmark
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import kill_process_tree
from sglang.test.test_utils import (
    DEFAULT_MODEL_NAME_FOR_TEST,
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    is_in_ci,
    popen_launch_server,
    run_bench_model_batch,
    write_github_step_summary,
)


class TestServerBatch1GPU(CustomTestCase):
    def test_bs1_small(self):
        _, output_throughput, _ = run_bench_model_batch(
            DEFAULT_SMALL_MODEL_NAME_FOR_TEST, ["--cuda-graph-max-bs-decode", "2"]
        )
        self.assertGreater(output_throughput, 50)

    def test_bs1_default(self):
        model = DEFAULT_MODEL_NAME_FOR_TEST
        server_stderr = io.StringIO()
        process = popen_launch_server(
            model,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=["--cuda-graph-max-bs-decode", "2"],
            env={"SGLANG_ENABLE_METRICS_DEVICE_TIMER": "1"},
            return_stdout_stderr=(io.StringIO(), server_stderr),
        )
        try:
            results, _ = run_server_batch_benchmark(
                ServerArgs(model_path=model),
                ServerBatchBenchArgs(
                    batch_size=(1,),
                    input_len=(256,),
                    output_len=(1024,),
                    base_url=DEFAULT_URL_FOR_TEST,
                ),
            )
        finally:
            kill_process_tree(process.pid)
        output_throughput = results[0].last_gen_throughput
        error = server_stderr.getvalue()

        if is_in_ci():
            write_github_step_summary(
                f"### test_bs1_default (llama-3.1-8b)\n"
                f"output_throughput: {output_throughput:.2f} token/s\n"
            )
            self.assertGreater(output_throughput, 135)

        fwd_occupancy_values = []
        for line in error.split("\n"):
            match = re.search(r"fwd occupancy:\s*([\d.]+|nan)%", line)
            if match:
                val = match.group(1)
                if val != "nan":
                    fwd_occupancy_values.append(float(val))

        print(f"{fwd_occupancy_values=}", flush=True)
        self.assertGreater(
            len(fwd_occupancy_values), 0, "No fwd occupancy values found in logs"
        )

        fwd_occupancy_p90 = float(np.percentile(fwd_occupancy_values, 90))
        print(f"{fwd_occupancy_p90=}", flush=True)
        self.assertGreater(fwd_occupancy_p90, 97.5)


if __name__ == "__main__":
    unittest.main()

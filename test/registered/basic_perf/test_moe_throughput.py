"""Throughput of the MoE model on two GPUs, batched and at batch size one."""

import unittest

from sglang.benchmark.server_batch import BenchArgs as ServerBatchBenchArgs
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.perf_bench_kit import at_least, check_perf
from sglang.test.test_utils import (
    DEFAULT_MOE_MODEL_NAME_FOR_TEST,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    run_bench_server_batch,
    run_bench_server_traffic,
)

register_cuda_ci(est_time=268, stage="nightly", runner_config="2-gpu-large")
register_amd_ci(est_time=770, suite="nightly-test-2-gpu-amd", nightly=True)


class TestMoEThroughput(CustomTestCase):
    def test_moe_offline_throughput_default(self):
        res = run_bench_server_traffic(
            model=DEFAULT_MOE_MODEL_NAME_FOR_TEST,
            num_prompts=300,
            request_rate=float("inf"),
            other_server_args=["--tp", "2"],
        )

        check_perf(
            self,
            at_least(
                "output_throughput",
                res["output_throughput"],
                2660,
                amd=2100,
                unit="token/s",
            ),
        )

    def test_moe_tp2_bs1(self):
        model = DEFAULT_MOE_MODEL_NAME_FOR_TEST
        results, _ = run_bench_server_batch(
            model,
            DEFAULT_URL_FOR_TEST,
            server_args=ServerArgs(model_path=model),
            bench_args=ServerBatchBenchArgs(
                batch_size=(1,),
                input_len=(256,),
                output_len=(256,),
                base_url=DEFAULT_URL_FOR_TEST,
            ),
            other_server_args=["--tp", "2", "--cuda-graph-max-bs-decode", "2"],
        )

        check_perf(
            self,
            at_least(
                "output_throughput",
                results[0].last_gen_throughput,
                139,
                amd=85,
                unit="token/s",
            ),
        )


if __name__ == "__main__":
    unittest.main()

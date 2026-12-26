"""Shared accuracy and latency checks for the Xeon nightly models."""

from sglang.test.accuracy_test_runner import AccuracyTestParams
from sglang.test.cpu_test_utils import CPU_LAUNCH_TIMEOUT
from sglang.test.performance_test_runner import PerformanceTestParams
from sglang.test.run_combined_tests import run_combined_tests
from sglang.test.test_utils import ModelLaunchSettings
from sglang.test.xeon_nightly_baselines import XeonNightlyBaseline


def run_xeon_nightly(
    model_path: str,
    *,
    test_name: str,
    baseline: XeonNightlyBaseline,
    extra_args: list[str],
    tp_size: int,
    api: str,
):
    models = [
        ModelLaunchSettings(
            model_path,
            extra_args=extra_args,
            tp_size=tp_size,
            launch_timeout=CPU_LAUNCH_TIMEOUT,
        ),
    ]
    return run_combined_tests(
        models=models,
        test_name=test_name,
        accuracy_params=AccuracyTestParams(
            dataset="gsm8k",
            baseline_accuracy=baseline.min_accuracy,
            api=api,
            num_threads=64,
            num_shots=5,
            max_tokens=2048,
            temperature=0,
            top_p=1,
            return_latency=True,
        ),
        performance_params=PerformanceTestParams(
            batch_sizes=[16],
            input_lens=(1024,),
            output_lens=(1024,),
            baseline_ftl_s=baseline.max_ftl_s,
            baseline_itl_ms=baseline.max_itl_ms,
            include_latency_breakdown=True,
        ),
        share_server=True,
    )

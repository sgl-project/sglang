"""Shared runner lifecycle for AMD nightly server_batch tests."""

import os

from sglang.test.nightly_bench_utils import generate_simple_markdown_report
from sglang.test.nightly_utils import NightlyBenchmarkRunner


def setup_server_batch(cls, result_dir):
    cls.runner = NightlyBenchmarkRunner(result_dir, cls.__name__, cls.base_url)
    cls.runner.setup_result_directory()
    cls.runner.full_report = f"## {cls.__name__}\n"


def _run_variant(case, model_path, config, timeout=None):
    result = case.runner.run_benchmark_for_model(
        model_path=model_path,
        batch_sizes=case.batch_sizes,
        input_lens=case.input_lens,
        output_lens=case.output_lens,
        other_args=config["other_args"],
        variant=config["name"],
        extra_bench_args=["--trust-remote-code"],
        timeout=timeout,
    )
    return result[0], result[1]


def check_server_batch(
    case,
    failure_message,
    *,
    timeout=None,
    default_gpu_config="",
    guard_itl=False,
    log_env=False,
):
    config = case.model_config
    old_env = {}
    for key, value in config.get("env_vars", {}).items():
        old_env[key] = os.environ.get(key)
        os.environ[key] = value
        if log_env:
            print(f"Setting env: {key}={value}")

    try:
        results, success = _run_variant(case, config["model_path"], config, timeout)
        if results:
            case.runner.full_report += (
                generate_simple_markdown_report(
                    results, default_gpu_config, guard_itl=guard_itl
                )
                + "\n"
            )
        case.assertTrue(success, failure_message)
    finally:
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        case.runner.write_final_report()


def check_server_batch_variants(case, *, default_gpu_config=""):
    failed_variants = []
    try:
        for config in case.variants:
            with case.subTest(variant=config["name"]):
                results, success = _run_variant(case, case.model, config)
                if not success:
                    failed_variants.append(config["name"])
                if results:
                    case.runner.full_report += (
                        generate_simple_markdown_report(
                            results, default_gpu_config, guard_itl=False
                        )
                        + "\n"
                    )
    finally:
        case.runner.write_final_report()
    if failed_variants:
        raise AssertionError(
            f"Benchmark failed for {case.model} with the following variants: "
            f"{', '.join(failed_variants)}"
        )

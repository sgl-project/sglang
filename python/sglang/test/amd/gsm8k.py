"""Model matrix and reporting for AMD GSM8K completion suites."""

import os

import msgspec

from sglang.srt.utils import kill_process_tree
from sglang.test.gsm8k_utils import run_gsm8k_benchmark
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    is_in_ci,
    popen_launch_server,
    write_github_step_summary,
)


class ModelConfig(msgspec.Struct):
    model_path: str
    tp_size: int = 8
    accuracy_threshold: float = 0.50
    other_args: list[str] = []
    env_vars: dict[str, str] = {}
    timeout: int | None = None
    variant: str | None = None

    def get_display_name(self) -> str:
        if self.variant:
            return f"{self.model_path} ({self.variant})"
        return self.model_path


def check_gsm8k_models(case, title, *, show_variant=True, plain_status=False):
    passed_label, failed_label, error_label = (
        ("PASS", "FAIL", "ERROR")
        if plain_status
        else ("✅ PASS", "❌ FAIL", "❌ ERROR")
    )
    summary = f"### {title}\n\n"
    if show_variant:
        summary += "| Model | Variant | TP | Accuracy | Threshold | Status |\n"
        summary += "| ----- | ------- | -- | -------- | --------- | ------ |\n"
    else:
        summary += "| Model | TP | Accuracy | Threshold | Status |\n"
        summary += "| ----- | -- | -------- | --------- | ------ |\n"

    failed = []
    for config in case.models:
        name = config.get_display_name() if show_variant else config.model_path
        with case.subTest(model=name):
            print(f"\n{'=' * 60}\nTesting: {name}\n{'=' * 60}")
            env = os.environ.copy()
            env.update(config.env_vars)
            args = [*config.other_args, "--tp", str(config.tp_size)]
            threshold = config.accuracy_threshold
            row = f"| {config.model_path} | "
            if show_variant:
                row += f"{config.variant or 'N/A'} | "
            row += f"{config.tp_size} | "

            try:
                process = popen_launch_server(
                    model=config.model_path,
                    base_url=case.base_url,
                    timeout=config.timeout or DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                    other_args=args,
                    env=env,
                )
                try:
                    acc, _, _ = run_gsm8k_benchmark(
                        case.base_url, num_questions=case.num_questions
                    )
                    passed = acc >= threshold
                    status = passed_label if passed else failed_label
                    print(f"  accuracy={acc:.3f} threshold={threshold} {status}")
                    if not passed:
                        failed.append(name)
                    summary += f"{row}{acc:.3f} | {threshold} | {status} |\n"
                finally:
                    kill_process_tree(process.pid)
            except Exception:
                summary += f"{row}N/A | {threshold} | {error_label} |\n"
                failed.append(name)

    if is_in_ci():
        write_github_step_summary(summary)
    if failed:
        raise AssertionError(f"Failed models: {failed}")

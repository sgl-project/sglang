"""Few-shot GSM8K and single-request decode checks for AMD server tests."""

import os
from types import SimpleNamespace

import requests

from sglang.test.few_shot_gsm8k import run_eval
from sglang.test.test_utils import (
    is_in_amd_ci,
    is_in_ci,
    popen_launch_server,
    write_github_step_summary,
)


def evaluate_few_shot(base_url, *, num_shots=8, num_questions=1319, parallel=None):
    args = SimpleNamespace(
        num_shots=num_shots,
        data_path=None,
        num_questions=num_questions,
        parallel=num_questions if parallel is None else parallel,
        max_new_tokens=512,
        host="127.0.0.1",
        port=int(base_url.split(":")[-1]),
    )
    return run_eval(args)


def check_gsm8k(
    case,
    label,
    *,
    min_accuracy,
    num_shots=8,
    num_questions=1319,
    parallel=None,
    min_accept_length=None,
):
    metrics = evaluate_few_shot(
        case.base_url,
        num_shots=num_shots,
        num_questions=num_questions,
        parallel=parallel,
    )
    print(f"{metrics=}")

    if min_accept_length is not None:
        server_info = requests.get(case.base_url + "/server_info")
        avg_spec_accept_length = server_info.json()["internal_states"][0][
            "avg_spec_accept_length"
        ]
        print(f"{avg_spec_accept_length=}")

    if is_in_ci():
        summary = f'### test_gsm8k ({label})\n{metrics["accuracy"]=:.3f}\n'
        if min_accept_length is not None:
            summary += f"{avg_spec_accept_length=:.2f}\n"
        write_github_step_summary(summary)
        case.assertGreater(metrics["accuracy"], min_accuracy)
        if min_accept_length is not None:
            case.assertGreater(avg_spec_accept_length, min_accept_length)


def check_decode_speed(
    case, label, *, min_speed=None, amd_min_speed=None, min_accept_length=None
):
    from sglang.test.send_one import BenchArgs, send_one_prompt

    args = BenchArgs(port=int(case.base_url.split(":")[-1]), max_new_tokens=2048)
    acc_length, speed = send_one_prompt(args)
    if min_accept_length is None:
        print(f"{speed=:.2f}")
    else:
        print(f"{acc_length=:.2f} {speed=:.2f}")

    if is_in_ci():
        summary = f"### test_bs_1_speed ({label})\n"
        if min_accept_length is not None:
            summary += f"{acc_length=:.2f}\n"
        write_github_step_summary(summary + f"{speed=:.2f} token/s\n")
        if min_accept_length is not None:
            case.assertGreater(acc_length, min_accept_length)
        if amd_min_speed is not None and is_in_amd_ci():
            case.assertGreater(speed, amd_min_speed)
        elif min_speed is not None:
            case.assertGreater(speed, min_speed)


def launch_kimi(model, base_url, tp_size, timeout, *, watchdog_timeout=None):
    args = [
        "--tp",
        str(tp_size),
        "--decode-attention-backend",
        "triton",
        "--prefill-attention-backend",
        "aiter",
        "--trust-remote-code",
        "--model-loader-extra-config",
        '{"enable_multithread_load": true}',
    ]
    if watchdog_timeout is not None:
        args.extend(["--watchdog-timeout", str(watchdog_timeout)])
    env = os.environ.copy()
    env["SGLANG_USE_AITER"] = "1"
    env["SGLANG_ROCM_FUSED_DECODE_MLA"] = "0"
    return popen_launch_server(
        model, base_url, timeout=timeout, other_args=args, env=env
    )


def check_kimi_accuracy(case, name, gpu, model, tp_size, threshold):
    requests.post(case.base_url + "/flush_cache")
    acc = evaluate_few_shot(case.base_url)["accuracy"]
    status = "✅ PASS" if acc >= threshold else "❌ FAIL"
    print(f"  accuracy={acc:.3f} threshold={threshold} {status}")
    if is_in_ci():
        write_github_step_summary(
            f"### {name} Model ({gpu})\n\n"
            "| Model | TP | Accuracy | Threshold | Status |\n"
            "| ----- | -- | -------- | --------- | ------ |\n"
            f"| {model} | {tp_size} | {acc:.3f} | {threshold} | {status} |\n"
        )
    case.assertGreaterEqual(
        acc, threshold, f"{name} accuracy {acc:.3f} below threshold {threshold}"
    )

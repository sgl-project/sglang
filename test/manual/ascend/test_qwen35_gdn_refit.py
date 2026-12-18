"""Compare hot refits to a cold-loaded Qwen3.5-35B-A3B on Ascend.

Run from the repository root with a local, unquantized checkpoint:
    python test/manual/ascend/test_qwen35_gdn_refit.py /models/Qwen3.5-35B-A3B --tp 2

Use --transport tensor/hccl/ipc to run one path, --transport tensor-hccl
to run without checkpoint-engine, or --eager to disable graphs.
HCCL needs one additional visible NPU. IPC was tested with checkpoint-engine
0.4.2 and requires the process IDs reported by npu-smi to match Python's
process IDs (e.g. run an Ascend container with --pid=host).
"""

import argparse
import json
import os
import secrets
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import requests
import torch
import torch_npu
from prometheus_client.parser import text_string_to_metric_families
from safetensors import safe_open
from safetensors.torch import save_file

from sglang.srt.utils import (
    MultiprocessingSerializer,
    init_custom_process_group,
    kill_process_tree,
)
from sglang.srt.utils.auth import admin_auth_headers
from sglang.srt.utils.network import get_free_port_below_ephemeral
from sglang.test.test_utils import popen_launch_server

PROMPTS = [
    "The capital of France is",
    "Complete the sequence: 2, 3, 5, 7, 11,",
]
PROBE_IDS = [10, 20, 100, 1000]
NEW_TOKENS = 4


def post(url, path, **payload):
    response = requests.post(
        f"{url}/{path}", json=payload, headers=admin_auth_headers(), timeout=180
    )
    if not response.ok:
        raise RuntimeError(f"{path}: {response.status_code} {response.text}")
    result = response.json()
    if result.get("success") is False:
        raise RuntimeError(f"{path}: {result}")
    return result


def graph_passes(url):
    response = requests.get(f"{url}/metrics", timeout=30)
    response.raise_for_status()
    return sum(
        sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
        if sample.name == "sglang:cuda_graph_passes_total"
        and sample.labels.get("mode") == "decode_cuda_graph"
    )


def probe(url, eager):
    before = graph_passes(url)
    sequences, scores = [], []
    for text in PROMPTS:
        result = post(
            url,
            "generate",
            text=text,
            sampling_params={
                "temperature": 0,
                "max_new_tokens": NEW_TOKENS,
                "ignore_eos": True,
            },
            return_logprob=True,
            token_ids_logprob=PROBE_IDS,
        )
        sequences.append(result["output_ids"])
        logprob_rows = result["meta_info"]["output_token_ids_logprobs"]
        assert len(logprob_rows) == NEW_TOKENS, result
        for row in logprob_rows:
            assert [token_id for _, token_id, _ in row] == PROBE_IDS, row
        scores.append([[score for score, _, _ in row] for row in logprob_rows])
    replays = graph_passes(url) - before
    assert (replays > 0) != eager, f"Unexpected decode graph pass count: {replays}"
    return sequences, torch.tensor(scores)


def read_conv_weights(checkpoint):
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    by_shard = {}
    for name, shard in index["weight_map"].items():
        if name.endswith(".linear_attn.conv1d.weight"):
            by_shard.setdefault(shard, []).append(name)
    weights = []
    for shard, names in by_shard.items():
        with safe_open(checkpoint / shard, framework="pt") as f:
            weights.extend((name, f.get_tensor(name)) for name in names)
    assert weights, f"No GDN conv1d weights found in {checkpoint}"
    return weights


def refit_tensor(url, weights, tp):
    # Keep the per-rank NPU tensors alive while the server opens their IPC handles.
    on_device = [
        [(name, weight.to(f"npu:{rank}").contiguous()) for name, weight in weights]
        for rank in range(tp)
    ]
    post(
        url,
        "update_weights_from_tensor",
        serialized_named_tensors=[
            MultiprocessingSerializer.serialize(rank_weights, output_str=True)
            for rank_weights in on_device
        ],
    )


def refit_hccl(url, weights, tp):
    group_name = "qwen35_gdn_refit"
    port = get_free_port_below_ephemeral()
    torch_npu.npu.set_device(tp)
    with ThreadPoolExecutor(max_workers=1) as pool:
        init = pool.submit(
            post,
            url,
            "init_weights_update_group",
            master_address="127.0.0.1",
            master_port=port,
            rank_offset=1,
            world_size=tp + 1,
            group_name=group_name,
            backend="hccl",
        )
        group = init_custom_process_group(
            backend="hccl",
            init_method=f"tcp://127.0.0.1:{port}",
            world_size=tp + 1,
            rank=0,
            group_name=group_name,
            timeout=timedelta(seconds=120),
            device_id=torch.device("npu", tp),
        )
        try:
            init.result()
            update = pool.submit(
                post,
                url,
                "update_weights_from_distributed",
                names=[name for name, _ in weights],
                dtypes=[
                    str(weight.dtype).removeprefix("torch.") for _, weight in weights
                ],
                shapes=[list(weight.shape) for _, weight in weights],
                group_name=group_name,
            )
            for _, weight in weights:
                torch.distributed.broadcast(
                    weight.to(f"npu:{tp}").contiguous(), src=0, group=group
                )
            update.result()
        finally:
            # The trainer can block in teardown until the serving ranks leave.
            close = pool.submit(
                post, url, "destroy_weights_update_group", group_name=group_name
            )
            torch.distributed.destroy_process_group(group)
            close.result()


def refit_ipc(url, weights, tp):
    with TemporaryDirectory() as directory:
        shard = "gdn.safetensors"
        save_file(dict(weights), str(Path(directory) / shard))
        (Path(directory) / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {name: shard for name, _ in weights}})
        )
        env = os.environ.copy()
        # Only the small GDN tensors are transferred; leave memory for serving.
        env.setdefault("PS_MAX_BUCKET_SIZE_GB", "0.125")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={tp}",
                "--module",
                "sglang.srt.checkpoint_engine.update",
                "--checkpoint-path",
                directory,
                "--inference-parallel-size",
                str(tp),
                "--endpoint",
                url,
            ],
            env=env,
            check=True,
            timeout=360,
        )


def refit(url, transport, weights, tp):
    post(url, "pause_generation", mode="abort")
    if transport == "ipc":
        refit_ipc(url, weights, tp)
    else:
        post(url, "begin_weight_update")
        {"tensor": refit_tensor, "hccl": refit_hccl}[transport](url, weights, tp)
        post(url, "end_weight_update")
    post(url, "continue_generation")


def eager_zero_reference(checkpoint, url, server_args, poisoned, tp):
    # Use the same devices sequentially so TP2 + HCCL still needs only three NPUs.
    process = popen_launch_server(
        str(checkpoint),
        url,
        timeout=600,
        other_args=[
            *server_args,
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
        ],
        device="npu",
    )
    try:
        refit(url, "tensor", poisoned, tp)
        return probe(url, eager=True)
    finally:
        kill_process_tree(process.pid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--tp", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--transport",
        choices=("tensor", "hccl", "ipc", "tensor-hccl", "all"),
        default="all",
    )
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--atol", type=float, default=0.05)
    args = parser.parse_args()
    transports = {
        "all": ("tensor", "hccl", "ipc"),
        "tensor-hccl": ("tensor", "hccl"),
    }.get(args.transport, (args.transport,))
    required_devices = args.tp + int("hccl" in transports)
    if torch_npu.npu.device_count() < required_devices:
        parser.error(
            f"Need {required_devices} visible NPUs for {args.transport} at TP{args.tp}"
        )
    if "ipc" in transports:
        from importlib.util import find_spec

        if find_spec("checkpoint_engine") is None:
            parser.error("IPC requires an NPU-enabled checkpoint-engine installation")

    os.environ.setdefault("SGLANG_ADMIN_API_KEY", secrets.token_urlsafe(32))
    # HCCL sockets share the host even when the test uses a private HTTP port.
    port_start = 30000 + (os.getpid() * 7) % 20000
    os.environ.setdefault(
        "HCCL_NPU_SOCKET_PORT_RANGE", f"{port_start}-{port_start + 39}"
    )
    weights = read_conv_weights(args.checkpoint)
    poisoned = [(name, torch.zeros_like(weight)) for name, weight in weights]
    url = f"http://127.0.0.1:{get_free_port_below_ephemeral()}"
    server_args = [
        "--device",
        "npu",
        "--tp",
        str(args.tp),
        "--context-length",
        "1024",
        "--disable-radix-cache",
        "--enable-metrics",
        "--mamba-ssm-dtype",
        "bfloat16",
        "--mem-fraction-static",
        "0.75",
    ]
    if args.eager:
        server_args += ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"]
    else:
        eager_ids, eager_zero = eager_zero_reference(
            args.checkpoint, url, server_args, poisoned, args.tp
        )
        url = f"http://127.0.0.1:{get_free_port_below_ephemeral()}"
        server_args += ["--cuda-graph-max-bs-decode", "1"]
    process = popen_launch_server(
        str(args.checkpoint), url, timeout=600, other_args=server_args, device="npu"
    )
    try:
        cold_ids, cold = probe(url, args.eager)
        for transport in transports:
            # Exercise both directions with the transport under test.
            refit(url, transport, poisoned, args.tp)
            changed_ids, changed = probe(url, args.eager)
            prefill_delta = (changed[:, 0] - cold[:, 0]).abs().max().item()
            assert prefill_delta > args.atol, (
                "Zeroing the GDN convolution weights did not change prefill output "
                f"(max logprob delta: {prefill_delta:.6f})"
            )
            if not args.eager:
                # Compare scores on matching prefixes before checking for token
                # divergence, which can itself be caused by stale graph weights.
                same_tokens = torch.tensor(changed_ids) == torch.tensor(eager_ids)
                same_prefix = same_tokens[:, :-1].cummin(dim=1).values
                assert same_prefix[:, 0].all(), (
                    f"{transport}: first token differs from the zero-weight eager reference"
                )
                graph_scores = changed[:, 1:][same_prefix]
                eager_scores = eager_zero[:, 1:][same_prefix]
                torch.testing.assert_close(
                    graph_scores,
                    eager_scores,
                    atol=args.atol,
                    rtol=0,
                    msg=lambda msg: f"{transport}: zero-weight graph decode differs from eager: {msg}",
                )
                assert same_prefix.all(), (
                    f"{transport}: zero-weight decode prefixes differ from eager"
                )
                print(
                    f"{transport}: zero-weight decode max logprob delta vs eager: "
                    f"{(graph_scores - eager_scores).abs().max().item():.6f}",
                    flush=True,
                )
            refit(url, transport, weights, args.tp)
            hot_ids, hot = probe(url, args.eager)
            torch.testing.assert_close(hot[:, :1], cold[:, :1], atol=args.atol, rtol=0)
            assert hot_ids == cold_ids, (hot_ids, cold_ids)
            torch.testing.assert_close(hot[:, 1:], cold[:, 1:], atol=args.atol, rtol=0)
            print(
                f"PASS: {transport} TP{args.tp} ({'eager' if args.eager else 'NPU Graph'}), "
                f"max restored logprob delta: {(hot - cold).abs().max().item():.6f}"
            )
    finally:
        kill_process_tree(process.pid)


if __name__ == "__main__":
    main()

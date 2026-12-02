# SPDX-License-Identifier: Apache-2.0
"""HTTP-controlled RL weight synchronization using SGLang (NCCL or CUDA IPC).

Inspired by vLLM examples/rl/rlhf_http_{nccl,ipc}.py. See README.md.
"""

import argparse
import concurrent.futures
import datetime
import importlib.metadata
import inspect
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time

import requests
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def run_owned(command, *, env, timeout):
    """Keep torchrun descendants within the example's cleanup boundary."""
    child = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        code = child.wait(timeout=timeout)
        if code:
            raise subprocess.CalledProcessError(code, command)
    finally:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def main(
    default_transport="nccl",
    async_rollout=False,
    external_trainer=False,
    sources=1,
    fsdp=False,
):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transport", choices=("nccl", "ipc"), default=default_transport
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--ep", type=int, default=1)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--report", default="rlhf-report.json")
    args = parser.parse_args()
    if args.ep < 1 or args.tp % args.ep:
        parser.error("ep must be positive and divide tp")
    if args.timeout <= 0 or not 1 <= args.max_new_tokens <= 384:
        parser.error("timeout must be positive; max-new-tokens must be 1..384")
    if args.tp < 1 or (args.transport == "ipc" and not fsdp and args.tp != 1):
        parser.error("IPC requires TP=1; NCCL requires TP>=1")
    required = args.tp + (2 if fsdp else sources) if args.transport == "nccl" else 1
    if torch.cuda.device_count() < required:
        parser.error(f"Need {required} visible GPUs")
    os.environ.setdefault("NCCL_CUMEM_ENABLE", "0")
    os.environ.setdefault("NCCL_NVLS_ENABLE", "0")
    if args.deterministic and args.tp > 1:
        from sglang.srt.environ import envs

        # All members of the weight-update group need identical NCCL settings.
        # SGLang pins these in its deterministic TP server startup hook.
        channels = str(envs.SGLANG_DETERMINISTIC_NCCL_NCHANNELS.get())
        os.environ["NCCL_ALGO"] = "allreduce:tree"
        os.environ["NCCL_MIN_NCHANNELS"] = channels
        os.environ["NCCL_MAX_NCHANNELS"] = channels
    trainer_device = args.tp if args.transport == "nccl" else 0
    torch.cuda.set_device(trainer_device)
    port = args.port or free_port()
    base = f"http://127.0.0.1:{port}"
    key = secrets.token_hex(24)
    session = requests.Session()
    session.trust_env = False
    session.headers["Authorization"] = f"Bearer {key}"

    def request(path, payload=None, method="POST"):
        response = session.request(
            method, base + path, json=payload, timeout=args.timeout
        )
        response.raise_for_status()
        result = response.json()
        if isinstance(result, dict) and result.get("success") is False:
            raise RuntimeError(f"{path}: {result}")
        return result

    command = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tp-size",
        str(args.tp),
        "--ep-size",
        str(args.ep),
        "--dtype",
        "bfloat16",
        "--load-format",
        "dummy",
        "--disable-cuda-graph",
        "--mem-fraction-static",
        "0.35",
        "--context-length",
        "512",
        "--attention-backend",
        "triton",
        "--api-key",
        key,
        "--admin-api-key",
        key,
    ]
    # Older community images predate the separate admin key.
    from sglang.srt.server_args import ServerArgs

    if "admin_api_key" not in inspect.signature(ServerArgs).parameters:
        command = command[:-2]
    if args.deterministic:
        command.append("--enable-deterministic-inference")
    proc = subprocess.Popen(command, start_new_session=True)
    group = None
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    try:
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited with {proc.returncode}")
            try:
                if session.get(base + "/health", timeout=2).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        else:
            raise TimeoutError("Server startup timed out")
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16
        )
        model = model.to(f"cuda:{trainer_device}").eval()
        # named_parameters deduplicates tied embeddings/lm_head.
        from checkpoint_source import checkpoint_tensors

        tensors = [
            (name, tensor.contiguous()) for name, tensor in checkpoint_tensors(model)
        ]
        input_ids = tokenizer.encode("The capital of France is")
        parameter_names = {name for name, _ in tensors}
        expected = []
        if external_trainer:
            ids = torch.tensor([input_ids], device=model.device)
            with torch.inference_mode():
                for _ in range(args.max_new_tokens):
                    next_id = model(ids).logits[:, -1].argmax(dim=-1, keepdim=True)
                    expected.append(next_id.item())
                    ids = torch.cat((ids, next_id), dim=1)
            # Colocated FSDP must not compete with an extra full HF model.
            del ids, next_id, tensors, model
            import gc

            gc.collect()
            torch.cuda.empty_cache()

        def generate():
            return request(
                "/generate",
                {
                    "input_ids": input_ids,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": args.max_new_tokens,
                        "ignore_eos": True,
                    },
                },
            )

        before = generate()
        schema = session.get(base + "/openapi.json", timeout=10).json()
        weight_sessions = "/begin_weight_update" in schema.get("paths", {})
        if args.transport == "nccl" and not external_trainer:
            from sglang.srt.utils import init_custom_process_group

            rendezvous = free_port()
            pending = executor.submit(
                request,
                "/init_weights_update_group",
                {
                    "master_address": "127.0.0.1",
                    "master_port": rendezvous,
                    "rank_offset": 1,
                    "world_size": args.tp + 1,
                    "group_name": "rl_example",
                    "backend": "nccl",
                },
            )
            group = init_custom_process_group(
                backend="nccl",
                init_method=f"tcp://127.0.0.1:{rendezvous}",
                world_size=args.tp + 1,
                rank=0,
                group_name="rl_example",
                timeout=datetime.timedelta(seconds=args.timeout),
            )
            pending.result(timeout=args.timeout)
        rollout = None
        if async_rollout:
            ready = threading.Event()

            def consume_rollout():
                events = []
                with requests.Session() as client:
                    client.trust_env = False
                    client.headers.update(session.headers)
                    with client.post(
                        base + "/generate",
                        json={
                            "input_ids": input_ids,
                            "sampling_params": {
                                "temperature": 0,
                                "max_new_tokens": 256,
                                "ignore_eos": True,
                            },
                            "stream": True,
                        },
                        stream=True,
                        timeout=args.timeout,
                    ) as response:
                        response.raise_for_status()
                        for line in response.iter_lines():
                            if (
                                not line.startswith(b"data: ")
                                or line == b"data: [DONE]"
                            ):
                                continue
                            event = json.loads(line[6:])
                            events.append(event)
                            if (
                                event.get("meta_info", {}).get("completion_tokens", 0)
                                >= 5
                            ):
                                ready.set()
                return events

            rollout = executor.submit(consume_rollout)
            if not ready.wait(args.timeout):
                raise TimeoutError(
                    "Streaming rollout did not reach the update threshold"
                )
            if rollout.done():
                raise AssertionError("Rollout finished before the asynchronous update")
        request("/pause_generation", {"mode": "retract"})
        # On failure, shut down the owned server instead of resuming partially updated weights.
        if weight_sessions and not external_trainer:
            request("/begin_weight_update", {})
        started = time.monotonic()
        if external_trainer:
            env = dict(os.environ, SGLANG_API_KEY=key)
            for source in range(sources):
                launcher = [sys.executable]
                if fsdp:
                    launcher += [
                        "-m",
                        "torch.distributed.run",
                        "--standalone",
                        "--nproc-per-node=2",
                    ]
                run_owned(
                    launcher
                    + [
                        os.path.join(
                            os.path.dirname(__file__),
                            f"rlhf_{args.transport}_fsdp_ep.py"
                            if fsdp
                            else f"rlhf_http_{args.transport}_no_sglang.py",
                        ),
                        "--url",
                        base,
                        "--checkpoint",
                        args.model,
                        "--device",
                        str(trainer_device + source),
                        "--tp",
                        str(args.tp),
                        "--report",
                        args.report + f".trainer-{source}.json",
                        "--source-index",
                        str(source),
                        "--source-count",
                        str(sources),
                    ],
                    env=env,
                    timeout=args.timeout,
                )
            if sources > 1:
                owned = []
                for source in range(sources):
                    with open(args.report + f".trainer-{source}.json") as stream:
                        owned.append(set(json.load(stream)["parameter_names"]))
                assert not any(
                    owned[i] & owned[j] for i in range(sources) for j in range(i)
                )
                assert set.union(*owned) == parameter_names
        elif args.transport == "nccl":
            # Bound receiver memory and serialize mixed-dtype collective order.
            for index, (name, tensor) in enumerate(tensors):
                pending = executor.submit(
                    request,
                    "/update_weights_from_distributed",
                    {
                        "names": [name],
                        "dtypes": [str(tensor.dtype).removeprefix("torch.")],
                        "shapes": [list(tensor.shape)],
                        "group_name": "rl_example",
                        "flush_cache": index == len(tensors) - 1,
                    },
                )
                torch.distributed.broadcast(tensor, src=0, group=group)
                pending.result(timeout=args.timeout)
        else:
            from sglang.srt.utils import MultiprocessingSerializer

            request(
                "/update_weights_from_tensor",
                {
                    "serialized_named_tensors": [
                        MultiprocessingSerializer.serialize(tensors, output_str=True)
                    ],
                    "flush_cache": True,
                },
            )
        torch.cuda.synchronize()
        if weight_sessions and not external_trainer:
            request("/end_weight_update", {})
        elapsed = time.monotonic() - started
        request("/continue_generation", {})
        rollout_events = rollout.result(timeout=args.timeout) if rollout else None
        if rollout_events is not None:
            assert rollout_events[-1]["meta_info"]["completion_tokens"] == 256
        after = generate()
        # Verify actual output IDs against an independent HF forward, not just HTTP success.
        if not external_trainer:
            ids = torch.tensor([input_ids], device=model.device)
            expected = []
            with torch.inference_mode():
                for _ in range(args.max_new_tokens):
                    next_id = model(ids).logits[:, -1].argmax(dim=-1, keepdim=True)
                    expected.append(next_id.item())
                    ids = torch.cat((ids, next_id), dim=1)
        actual = after["output_ids"]
        # A same-backend disk reload separates transport errors from HF/BF16
        # kernel differences. Never use readability as the acceptance criterion.
        request(
            "/update_weights_from_disk",
            {"model_path": args.model, "load_format": "safetensors"},
        )
        reference = generate()
        report = {
            "sglang_version": importlib.metadata.version("sglang"),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "transport": args.transport,
            "async_rollout_events": rollout_events,
            "model": args.model,
            "tp": args.tp,
            "ep": args.ep,
            "deterministic": args.deterministic,
            "before": before,
            "after": after,
            "hf_output_ids": expected,
            "disk_reference": reference,
            "matches_disk_reference": actual == reference["output_ids"],
            "sync_seconds": elapsed,
            "matches_hf": actual == expected,
        }
        with open(args.report, "w") as output:
            json.dump(report, output, indent=2)
        print(json.dumps(report, indent=2), flush=True)
        if actual != reference["output_ids"]:
            raise AssertionError(
                "Transferred weights differ from the disk-load reference"
            )
        if group is not None:
            request("/destroy_weights_update_group", {"group_name": "rl_example"})
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        executor.shutdown(wait=True, cancel_futures=True)
        if group is not None:
            torch.distributed.destroy_process_group(group)
        session.close()


if __name__ == "__main__":
    main()

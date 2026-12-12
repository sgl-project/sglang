# SPDX-License-Identifier: Apache-2.0
"""Record RDT2-FM reference tensors in the official environment; compare SGLang.

record      Run from a thu-ml/RDT2 checkout (PYTHONPATH=.) with its requirements.
            Saves the processor inputs, the backbone K/V of the cross-attended
            layers, the per-step velocity and the action chunk for fixed inputs
            and noise, plus the reference's run-to-run spread and latency.
components  SGLang environment: load the policy in-process and compare K/V,
            per-step velocity and the action chunk.
check       Compare a running server's /v1/actions/generations with a fixture.

Fixtures hold only tensors, numbers and strings (torch.load(weights_only=True)).
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

CAMERAS = ("left_stereo", "right_stereo")
FM_REPO = "robotics-diffusion-transformer/RDT2-FM"
VQ_REPO = "robotics-diffusion-transformer/RDT2-VQ"


def make_cases():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:384, 0:384].astype(np.float32)
    gradient = (
        np.stack([xx / 383 * 255, yy / 383 * 255, (xx + yy) / 766 * 255], -1),
        np.stack(
            [
                127.5 + 127.5 * np.sin(xx / 20),
                127.5 + 127.5 * np.cos(yy / 30),
                (xx * yy) % 256,
            ],
            -1,
        ),
    )
    cases = [
        ("random_seed0", rng.integers(0, 255, (2, 384, 384, 3), dtype=np.uint8)),
        ("gradient", np.stack(gradient).round().clip(0, 255).astype(np.uint8)),
    ]
    rng = np.random.default_rng(2)
    cases.append(
        ("random_seed2_state", rng.integers(0, 255, (2, 384, 384, 3), dtype=np.uint8))
    )
    prompts = (
        "Pick up the apple.",
        "Fold the towel and put it in the basket.",
        "Open the top drawer and take out the red cup",
    )
    states = (
        np.zeros(20, np.float32),
        np.zeros(20, np.float32),
        # Nonzero state exercises the state adaptor (UMI deployments send zeros).
        (rng.standard_normal(20) * 0.5).astype(np.float32),
    )
    out = []
    for i, ((name, frames), prompt, state) in enumerate(zip(cases, prompts, states)):
        noise = torch.randn((24, 20), generator=torch.Generator().manual_seed(1000 + i))
        out.append(
            dict(
                name=name,
                instruction=prompt,
                left=torch.from_numpy(frames[0]),
                right=torch.from_numpy(frames[1]),
                state=torch.from_numpy(state),
                noise=noise,
            )
        )
    return out


def _max(a, b):
    return float((a.float() - b.float()).abs().max())


def record(args):
    import yaml
    from transformers import Qwen2_5_VLForConditionalGeneration

    # The release requests flash_attention_2; run without flash-attn as sdpa.
    load = Qwen2_5_VLForConditionalGeneration.from_pretrained.__func__

    def sdpa(cls, *a, **k):
        k["attn_implementation"] = "sdpa"
        return load(cls, *a, **k)

    Qwen2_5_VLForConditionalGeneration.from_pretrained = classmethod(sdpa)
    torch.compile = lambda module, *a, **k: module  # eager reference
    if args.math_attention:
        # In FP32, torch 2.7 picks the memory-efficient kernel for the vision
        # windows' boolean mask; it is not reproducible run to run. The math
        # kernel is deterministic and matches an FP64 run to ~1e-4 in K.
        from torch.nn.attention import SDPBackend, sdpa_kernel

        sdpa_default = torch.nn.functional.scaled_dot_product_attention

        def sdpa_math(*a, **k):
            with sdpa_kernel(SDPBackend.MATH):
                return sdpa_default(*a, **k)

        torch.nn.functional.scaled_dot_product_attention = sdpa_math
    from models.rdt_inferencer import RDTInferencer

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    config = yaml.safe_load(Path("configs/rdt/post_train.yaml").read_text())
    ref = RDTInferencer(
        config=config,
        pretrained_path=FM_REPO,
        normalizer_path=str(args.normalizer),
        pretrained_vision_language_model_name_or_path=VQ_REPO,
        device="cuda:0",
        dtype=dtype,
    )
    # The FP32 path otherwise feeds the embedder's BF16 default into FP32 layers.
    ref.policy.model.t_embedder.dtype = dtype
    resident = torch.cuda.memory_allocated()
    steps = []
    ref.policy.model.register_forward_hook(
        lambda m, a, kw, out: steps.append((kw["t"].float().cpu(), out.float().cpu())),
        with_kwargs=True,
    )

    def run(case):
        steps.clear()
        images = [case["left"].numpy(), case["right"].numpy()]
        with torch.inference_mode():
            inputs = ref.prepreare_data_from_vision_language_model(
                images, case["instruction"]
            )
            kv, mask = ref.encode_image_and_instruction(images, case["instruction"])
            normalized = ref.policy.predict_action(
                lang_kv_cache=kv,
                lang_attn_mask=mask,
                state_tokens=case["state"].reshape(1, 1, -1).to("cuda", dtype),
                noisy_action=case["noise"][None].to("cuda", dtype),
            )[0].float()
        return dict(
            input_ids=inputs["input_ids"].cpu(),
            attention_mask=inputs["attention_mask"].cpu(),
            pixel_values=inputs["pixel_values"].cpu(),
            image_grid_thw=inputs["image_grid_thw"].cpu(),
            keys=torch.stack([k.cpu() for k, _ in kv]),
            values=torch.stack([v.cpu() for _, v in kv]),
            t=torch.stack([t for t, _ in steps]),
            velocity=torch.stack([v[0] for _, v in steps]),
            action_normalized=normalized.cpu(),
            action=ref.normalizer["action"]
            .unnormalize(normalized.cpu())
            .float()
            .detach(),
        )

    cases = make_cases()
    run(cases[0])  # warm up kernels and algorithm selection
    for case in cases:
        case.update(run(case))
        again = run(case)
        case["repeat_max_abs"] = {
            k: _max(case[k], again[k])
            for k in ("keys", "values", "velocity", "action_normalized", "action")
        }
        print(case["name"], "reference run-to-run max abs", case["repeat_max_abs"])
    obs = {
        "images": {
            "left_stereo": cases[0]["left"].numpy(),
            "right_stereo": cases[0]["right"].numpy(),
        },
        "state": cases[0]["state"].numpy(),
    }
    for _ in range(3):
        ref.step(obs, cases[0]["instruction"])
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(args.iters):
        torch.cuda.synchronize()
        start = time.perf_counter()
        ref.step(obs, cases[0]["instruction"])
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    meta = dict(
        dtype=args.dtype,
        math_attention=args.math_attention,
        torch=str(torch.__version__),
        transformers=__import__("transformers").__version__,
        gpu=torch.cuda.get_device_name(0),
        resident_gib=resident / 2**30,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        step_ms_median=float(np.median(times)),
    )
    print(meta)
    torch.save({"meta": meta, "cases": cases}, args.output)


def _err(got, ref):
    d = (got.float() - ref.float()).abs()
    rel = d.max() / ref.float().abs().max().clamp_min(1e-12)
    return f"max_abs={d.max():.3e} rel={rel:.3e} mean_abs={d.mean():.3e}"


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def components(args):
    from sglang.multimodal_gen.configs.pipeline_configs.rdt2 import (
        QWEN2_5_VL_PROCESSOR_ID,
        QWEN2_5_VL_PROCESSOR_REVISION,
        RDT2_VQ_REVISION,
        UMI_NORMALIZER_FILE,
        UMI_NORMALIZER_REPO,
        UMI_NORMALIZER_REVISION,
        RDT2PipelineConfig,
    )
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        maybe_init_distributed_environment_and_model_parallel,
    )
    from sglang.multimodal_gen.runtime.models.vlas import RDT2Policy
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.rdt2_preprocess import (
        RDT2Processor,
        load_action_normalizer,
    )
    from sglang.multimodal_gen.runtime.server_args import (
        ServerArgs,
        set_global_server_args,
    )
    from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
        hf_hub_download,
        maybe_download_model,
    )
    from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
        ensure_distributed_env_defaults,
    )

    fixture = _load(args.fixture)
    precision = fixture["meta"]["dtype"]
    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    set_global_server_args(
        ServerArgs(
            model_path=FM_REPO,
            num_gpus=1,
            pipeline_config=RDT2PipelineConfig(dit_precision=precision),
        )
    )
    ensure_distributed_env_defaults()
    maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)
    expert_dir = Path(
        maybe_download_model(
            FM_REPO, allow_patterns=["*.json", "model.safetensors", "pytorch_model.bin"]
        )
    )
    policy = RDT2Policy.from_pretrained(
        expert_dir=expert_dir,
        expert_config=__import__("json").loads(
            (expert_dir / "config.json").read_text()
        ),
        backbone_dir=Path(
            maybe_download_model(
                VQ_REPO,
                revision=RDT2_VQ_REVISION,
                allow_patterns=["*.json", "*.safetensors"],
            )
        ),
        device=torch.device("cuda"),
        dtype=dtype,
        enable_action_cuda_graph=True,
    )
    processor = RDT2Processor.from_pretrained(
        QWEN2_5_VL_PROCESSOR_ID,
        QWEN2_5_VL_PROCESSOR_REVISION,
        image_keys=CAMERAS,
        state_dim=20,
        action_dim=20,
        normalizer=load_action_normalizer(
            Path(
                hf_hub_download(
                    UMI_NORMALIZER_REPO,
                    UMI_NORMALIZER_FILE,
                    revision=UMI_NORMALIZER_REVISION,
                )
            ),
            20,
        ),
    )
    expert = policy.expert
    for case in fixture["cases"]:
        print(f"== {case['name']}: reference run-to-run {case['repeat_max_abs']}")
        obs = processor.prepare(
            {
                "left_stereo": case["left"].numpy(),
                "right_stereo": case["right"].numpy(),
            },
            case["state"].numpy(),
            case["instruction"],
        )
        for key in ("input_ids", "attention_mask", "image_grid_thw", "pixel_values"):
            print(f"  {key}: equal={torch.equal(obs[key], case[key])}")
        kv, mask = policy.encode_prefix(obs)
        keys = torch.stack([k for k, _ in kv]).cpu()
        values = torch.stack([v for _, v in kv]).cpu()
        print(f"  K (layers 0-{len(kv) - 1}): {_err(keys, case['keys'])}")
        print(f"  V (layers 0-{len(kv) - 1}): {_err(values, case['values'])}")
        # RDT2ActionExpert.sample, recording each step's velocity.
        x = case["noise"][None].to("cuda", dtype)
        t = torch.zeros(1, dtype=dtype, device="cuda")
        num_steps = case["t"].shape[0]
        with torch.inference_mode():
            heads, head_mask = expert.expand_kv(kv, mask, expert.config.num_heads)
            state = expert.state_adaptor(obs["state"][:, None].to("cuda", dtype))
            for step in range(num_steps):
                velocity = expert.model(
                    expert.act_adaptor(x), t, state, heads, head_mask
                )
                print(
                    f"  velocity step {step}: {_err(velocity[0].cpu(), case['velocity'][step])}"
                )
                x = velocity * (1.0 / num_steps) + x
                t += 1.0 / num_steps
        for graph in (False, True):
            normalized = policy.predict(
                obs,
                case["noise"][None].to("cuda", dtype),
                num_steps=num_steps,
                enable_cuda_graph=graph,
            )
            action = processor.decode(normalized)[0]
            print(
                f"  chunk (cuda_graph={graph}): normalized "
                f"{_err(normalized[0].cpu(), case['action_normalized'])}; "
                f"unnormalized {_err(action, case['action'])}"
            )
    case = fixture["cases"][0]
    images = {
        "left_stereo": case["left"].numpy(),
        "right_stereo": case["right"].numpy(),
    }
    noise = case["noise"][None].to("cuda", dtype)
    for graph in (False, True):
        times = []
        for i in range(args.iters + 3):
            torch.cuda.synchronize()
            start = time.perf_counter()
            obs = processor.prepare(images, case["state"].numpy(), case["instruction"])
            processor.decode(
                policy.predict(obs, noise, num_steps=5, enable_cuda_graph=graph)
            )
            torch.cuda.synchronize()
            if i >= 3:
                times.append((time.perf_counter() - start) * 1000)
        print(
            f"policy latency (cuda_graph={graph}): median {np.median(times):.1f} ms; "
            f"resident {torch.cuda.memory_allocated() / 2**30:.2f} GiB, "
            f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
        )
    print("reference:", fixture["meta"])


def check(args):
    import requests

    url = args.url.rstrip("/") + "/v1/actions"
    meta = requests.get(f"{url}/metadata", timeout=10)
    meta.raise_for_status()
    meta = meta.json()
    fixture = _load(args.fixture)
    if meta["runtime"]["materialize_dtype"] != fixture["meta"]["dtype"]:
        raise ValueError("The server precision does not match the fixture")
    worst = 0.0
    for case in fixture["cases"]:
        body = {
            "input": {
                "task": case["instruction"],
                "observation": {
                    "images": {
                        "left_stereo": case["left"].tolist(),
                        "right_stereo": case["right"].tolist(),
                    },
                    "state": case["state"].tolist(),
                    "noise": case["noise"].tolist(),
                },
            },
            "parameters": {"num_inference_steps": int(case["t"].shape[0])},
        }
        response = requests.post(f"{url}/generations", json=body, timeout=180)
        response.raise_for_status()
        payload = response.json()
        got = torch.tensor(payload["data"][0]["action"]["values"])
        if got.shape != case["action"].shape or not got.isfinite().all():
            raise ValueError(f"{case['name']}: invalid action chunk {tuple(got.shape)}")
        worst = max(worst, _max(got, case["action"]))
        print(
            f"{case['name']}: {_err(got, case['action'])}; reference run-to-run "
            f"{case['repeat_max_abs']['action']:.3e}"
        )
    # Fresh pixels per request: identical frames would hit the server's
    # conditioning cache and skip the vision tower.
    rng = np.random.default_rng(0)
    case = fixture["cases"][0]
    policy_ms, http_ms = [], []
    for i in range(args.repeats + 3):
        images = {
            name: (
                case[key].numpy() ^ rng.integers(0, 2, (384, 384, 3), dtype=np.uint8)
            ).tolist()
            for name, key in zip(CAMERAS, ("left", "right"))
        }
        body = {
            "input": {
                "task": case["instruction"],
                "observation": {"images": images, "state": case["state"].tolist()},
            }
        }
        start = time.perf_counter()
        response = requests.post(f"{url}/generations", json=body, timeout=180)
        response.raise_for_status()
        if i >= 3:
            http_ms.append((time.perf_counter() - start) * 1000)
            policy_ms.append(response.json()["timings"]["policy_ms"])
    print(
        f"server latency, fresh frames: policy_ms median {np.median(policy_ms):.1f}, "
        f"HTTP (JSON pixels) median {np.median(http_ms):.1f} ms"
    )
    if worst > args.max_abs:
        raise AssertionError(f"max abs {worst:.3e} exceeds {args.max_abs}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    writer = commands.add_parser("record")
    writer.add_argument("normalizer", type=Path, help="UMI LinearNormalizer .pt")
    writer.add_argument("output", type=Path)
    writer.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    writer.add_argument(
        "--math-attention",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="force the SDPA math kernel (default: on for fp32)",
    )
    writer.add_argument("--iters", type=int, default=20)
    local = commands.add_parser("components")
    local.add_argument("fixture", type=Path)
    local.add_argument("--iters", type=int, default=20)
    reader = commands.add_parser("check")
    reader.add_argument("fixture", type=Path)
    reader.add_argument("--url", default="http://127.0.0.1:30000")
    reader.add_argument("--repeats", type=int, default=20)
    reader.add_argument("--max-abs", type=float, default=float("inf"))
    args = parser.parse_args()
    if args.mode == "record" and args.math_attention is None:
        args.math_attention = args.dtype == "fp32"
    {"record": record, "components": components, "check": check}[args.mode](args)

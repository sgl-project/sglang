# SPDX-License-Identifier: Apache-2.0
"""Generate and compare native SD3 Medium results on separate accelerator hosts.

Run `python -m sglang.multimodal_gen.test.scripts.validate_sd3 generate --help`
on each host, with the same checkpoint and request options. Copy both result
directories to one host and use the `compare` subcommand to report image parity
and warm request latency.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import statistics
import time
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

DEFAULT_PROMPT = (
    "A red ceramic teapot beside two cups on a wooden table, "
    "soft window light, still-life photograph"
)


# Match the SD3 pipeline defaults, with an explicit BF16 DiT on both hosts.
PRECISION = {
    "dit_precision": "bf16",
    "text_encoder_precisions": ["fp16", "fp16", "fp32"],
    "vae_precision": "fp32",
}


def checkpoint_fingerprint(model_dir: Path) -> dict:
    """Hash inference files by relative name, independent of the mount/cache path."""
    index_path = model_dir / "model_index.json"
    index = json.loads(index_path.read_text())
    paths = [index_path]
    for component, spec in index.items():
        if component.startswith("_") or not isinstance(spec, list) or not all(spec):
            continue
        component_dir = model_dir / component
        for path in component_dir.rglob("*"):
            relative = path.relative_to(component_dir)
            # Exact suffixes exclude incomplete *.safetensors_<start>_<end>
            # download chunks. Hidden Hub cache files and documentation are not
            # consumed by the pipeline.
            if (
                path.is_file()
                and not any(part.startswith(".") for part in relative.parts)
                and path.suffix in {".safetensors", ".bin", ".json", ".model", ".txt"}
                and not path.name.lower().startswith("readme")
            ):
                paths.append(path)
    files = {}
    for path in sorted(paths):
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        files[path.relative_to(model_dir).as_posix()] = digest
    manifest = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {"sha256": hashlib.sha256(manifest).hexdigest(), "files": files}


@contextmanager
def _result_directory(output_dir: Path):
    """Reserve a destination and publish image/summary together after success."""
    output_dir = output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_dir = output_dir.with_name(f".{output_dir.name}.sd3-validation-lock")
    lock_dir.mkdir(exist_ok=True)
    # Keep the lock inode stable across runs. The OS releases flock on process
    # exit, including SIGTERM/SIGKILL, so an interrupted run can be retried.
    with (lock_dir / "owner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise FileExistsError(f"Output directory is in use: {output_dir}") from exc
        staged = lock_dir / "result"
        try:
            # Only the lock holder may discard an interrupted run's staging data.
            if staged.exists():
                shutil.rmtree(staged)
            if output_dir.exists() and (
                not output_dir.is_dir() or any(output_dir.iterdir())
            ):
                raise FileExistsError(f"Output directory must be empty: {output_dir}")
            staged.mkdir()
            yield staged
            # POSIX rename atomically replaces an existing empty directory,
            # including pytest's tmp_path, or creates a new destination.
            os.replace(staged, output_dir)
        finally:
            if staged.exists():
                shutil.rmtree(staged)


def generate(
    model_path: str,
    device: str,
    output_dir: Path,
    *,
    size: int = 1024,
    steps: int = 28,
    warmup: int = 1,
    repeats: int = 3,
    prompt: str = DEFAULT_PROMPT,
    seed: int = 42,
) -> dict:
    """Measure offline text-to-image requests with all model weights resident."""
    from sglang.multimodal_gen import DiffGenerator
    from sglang.multimodal_gen.runtime.platforms import current_platform

    if not getattr(current_platform, f"is_{device}")():
        raise RuntimeError(f"SD3 validation requires an available {device} accelerator")
    if size < 16 or size % 16 or steps < 1 or warmup < 0 or repeats < 1:
        raise ValueError(
            "Use an image size divisible by 16, positive steps and repeats, "
            "and a nonnegative warmup count."
        )

    request = {
        "prompt": prompt,
        "negative_prompt": " ",
        "height": size,
        "width": size,
        "num_inference_steps": steps,
        "guidance_scale": 7.0,
        "seed": seed,
        "generator_device": "cpu",
    }
    from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
        maybe_download_model,
    )

    with _result_directory(output_dir) as staged:
        # Resolve a Hub ID once and load the same local snapshot that was hashed.
        resolved_model_path = Path(
            maybe_download_model(model_path, force_diffusers_model=True)
        ).resolve()
        checkpoint = checkpoint_fingerprint(resolved_model_path)
        latencies = []
        peak_memory = []
        with DiffGenerator.from_pretrained(
            model_path=str(resolved_model_path),
            backend="sglang",
            num_gpus=1,
            dit_cpu_offload=False,
            dit_layerwise_offload=False,
            text_encoder_cpu_offload=False,
            vae_cpu_offload=False,
            warmup_mode="off",
            disable_conditioning_cache=True,
            **PRECISION,
        ) as generator:
            for iteration in range(warmup + repeats):
                start = time.perf_counter()
                result = generator.generate({**request, "save_output": False})
                elapsed_ms = (time.perf_counter() - start) * 1000
                if result is None or result.frames is None or len(result.frames) != 1:
                    raise RuntimeError("SD3 did not return a single image")
                image = Image.fromarray(result.frames[0])
                if image.mode != "RGB" or image.size != (size, size):
                    raise RuntimeError(
                        f"Unexpected SD3 image format: {image.mode} {image.size}"
                    )
                if all(low == high for low, high in image.getextrema()):
                    raise RuntimeError("SD3 returned a solid-color image")
                if iteration >= warmup:
                    if not latencies:
                        image.save(staged / "image.png")
                    latencies.append(elapsed_ms)
                    peak_memory.append(result.peak_memory_mb)

        summary = {
            "device": device,
            "model_path": model_path,
            "resolved_model_path": str(resolved_model_path),
            "checkpoint": checkpoint,
            "disable_conditioning_cache": True,
            "precision": PRECISION,
            "request": request,
            "warmup": warmup,
            "latency_ms": latencies,
            "median_latency_ms": statistics.median(latencies),
            "peak_memory_mb": max(peak_memory),
        }
        (staged / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def compare(npu_dir: Path, cuda_dir: Path) -> dict:
    """Compare lossless RGB outputs for the same request and report latency ratio."""
    import numpy as np

    from sglang.multimodal_gen.test.test_utils import compute_psnr, compute_ssim

    npu = json.loads((npu_dir / "summary.json").read_text())
    cuda = json.loads((cuda_dir / "summary.json").read_text())
    if (npu["device"], cuda["device"]) != ("npu", "cuda"):
        raise ValueError("Expected an NPU result and a CUDA reference")
    for result in (npu, cuda):
        checkpoint = result.get("checkpoint")
        if (
            not checkpoint
            or not checkpoint.get("sha256")
            or not checkpoint.get("files")
        ):
            raise ValueError("Missing checkpoint fingerprint; regenerate both results")
    if npu["checkpoint"] != cuda["checkpoint"]:
        raise ValueError("NPU and CUDA results must use identical checkpoint contents")
    for setting in ("disable_conditioning_cache", "precision"):
        if setting not in npu or setting not in cuda or npu[setting] != cuda[setting]:
            raise ValueError(
                f"NPU and CUDA results must use identical {setting} settings"
            )
    if npu["request"] != cuda["request"]:
        raise ValueError("NPU and CUDA results must use identical requests")
    npu_runs = (npu["warmup"], len(npu["latency_ms"]))
    cuda_runs = (cuda["warmup"], len(cuda["latency_ms"]))
    if npu_runs != cuda_runs:
        raise ValueError("NPU and CUDA runs must use the same warmup and repeat counts")
    with Image.open(npu_dir / "image.png") as image:
        npu_image = np.asarray(image.convert("RGB"))
    with Image.open(cuda_dir / "image.png") as image:
        cuda_image = np.asarray(image.convert("RGB"))
    psnr = (
        math.inf
        if np.array_equal(npu_image, cuda_image)
        else compute_psnr(npu_image, cuda_image)
    )
    return {
        "ssim": compute_ssim(npu_image, cuda_image),
        "psnr_db": psnr if math.isfinite(psnr) else "inf",
        "npu_median_latency_ms": npu["median_latency_ms"],
        "cuda_median_latency_ms": cuda["median_latency_ms"],
        "npu_to_cuda_latency_ratio": (
            npu["median_latency_ms"] / cuda["median_latency_ms"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generation = commands.add_parser("generate", help="Run SD3 on one accelerator")
    generation.add_argument("--model-path", required=True)
    generation.add_argument("--device", choices=("npu", "cuda"), required=True)
    generation.add_argument("--output-dir", type=Path, required=True)
    generation.add_argument("--size", type=int, default=1024)
    generation.add_argument("--steps", type=int, default=28)
    generation.add_argument("--warmup", type=int, default=1)
    generation.add_argument("--repeats", type=int, default=3)
    generation.add_argument("--prompt", default=DEFAULT_PROMPT)
    generation.add_argument("--seed", type=int, default=42)
    comparison = commands.add_parser("compare", help="Compare saved NPU and CUDA runs")
    comparison.add_argument("--npu-dir", type=Path, required=True)
    comparison.add_argument("--cuda-dir", type=Path, required=True)
    comparison.add_argument("--min-ssim", type=float)
    args = vars(parser.parse_args())
    if args.pop("command") == "generate":
        print(json.dumps(generate(**args), indent=2))
    else:
        min_ssim = args.pop("min_ssim")
        result = compare(**args)
        print(json.dumps(result, indent=2))
        if min_ssim is not None and result["ssim"] < min_ssim:
            parser.exit(1, f"SSIM is below the requested minimum of {min_ssim}\n")


if __name__ == "__main__":
    main()

"""Diffusion serving benchmark for SGLang-Diffusion nightly CI.

Launches a server for each test case, sends repeated requests, measures median
end-to-end latency, and writes comparison-results.json. The runner still
supports extra frameworks via --frameworks, but the nightly config tracks
SGLang-Diffusion only.

Every framework is measured the way an outside benchmark would measure it:
- the server starts with exactly the case's recipe arguments;
- latency is client-side, from the request leaving the client until the media
  bytes are in hand (async video jobs are polled every POLL_INTERVAL_S and the
  output file is downloaded);
- the same client warmup requests are sent to every framework and discarded;
  the first one is reported separately as first_request_latency_s.
Server perf dumps are stage telemetry only and never feed the comparison.

Usage:
    # Full run (requires GPU)
    python3 scripts/ci/utils/diffusion/run_comparison.py

    # Dry-run (config parsing + command preview only)
    python3 scripts/ci/utils/diffusion/run_comparison.py --dry-run

    # Run only specific case(s)
    python3 scripts/ci/utils/diffusion/run_comparison.py --case-ids flux3_base_t2i_1024

    # Run only specific framework(s)
    python3 scripts/ci/utils/diffusion/run_comparison.py --frameworks sglang
"""

import argparse
import base64
import io
import json
import os
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CONFIGS_PATH = Path(__file__).parent / "comparison_configs.json"
INSTALL_SCRIPT = Path(__file__).parents[1] / "install_comparison_frameworks.sh"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 30000
SGLANG_MASTER_PORT_OFFSET = 5
SGLANG_SCHEDULER_PORT_OFFSET = 55
HEALTH_TIMEOUT = 2400  # seconds (40 min — keep large model download/warmup headroom)
REQUEST_TIMEOUT = 1200  # seconds
POLL_INTERVAL_S = 0.1  # async jobs: polling adds at most this much latency
_ANSI_COLOR = re.compile(r"\x1b\[[0-9;]*m")
_VIDEO_STATUS_OK = re.compile(r' - "GET /v1/videos/[^/?\s"]+ HTTP/[\d.]+" 200 OK$')
METHODOLOGY = "client-e2e-v1"
GPU_CLEAR_WAIT = 15  # seconds between framework runs
SERVER_FATAL_ERROR_PATTERNS = (
    "CUDA out of memory",
    "torch.OutOfMemoryError",
)

# Frameworks that need separate installation (conflict with sglang's deps)
INSTALLABLE_FRAMEWORKS = {"vllm-omni", "lightx2v"}

# Cached reference image (downloaded once)
_cached_ref_image: bytes | None = None
_ref_image_variants: dict[int, bytes] = {}


# ---------------------------------------------------------------------------
# Server lifecycle — command builders
# ---------------------------------------------------------------------------


def _build_sglang_cmd(case: dict, fw_cfg: dict, port: int) -> list[str]:
    cmd = [
        "sglang",
        "serve",
        "--model-path",
        case["model"],
        "--port",
        str(port),
        "--host",
        DEFAULT_HOST,
        "--strict-ports",
        "--master-port",
        str(port + SGLANG_MASTER_PORT_OFFSET),
        "--scheduler-port",
        str(port + SGLANG_SCHEDULER_PORT_OFFSET),
    ]
    if case["num_gpus"] > 1:
        cmd += ["--num-gpus", str(case["num_gpus"])]
    # The recipe as published: an outside benchmark would not know to add
    # shape-specific warmup flags, so the harness does not add them either.
    cmd += shlex.split(fw_cfg.get("serve_args", ""))
    return cmd


def _build_vllm_cmd(case: dict, fw_cfg: dict, port: int) -> list[str]:
    cmd = [
        "vllm",
        "serve",
        case["model"],
        "--omni",
        "--port",
        str(port),
        "--host",
        DEFAULT_HOST,
    ]
    if fw_cfg.get("serve_args", "").strip():
        cmd += fw_cfg["serve_args"].strip().split()
    return cmd


def _resolve_hf_model_path(model_id: str) -> str:
    """Resolve a HuggingFace model ID to a local cache path, or return as-is."""
    if os.path.isdir(model_id):
        return model_id
    try:
        from huggingface_hub import snapshot_download

        path = snapshot_download(model_id)
        print(f"  Resolved {model_id} -> {path}")
        return path
    except Exception:
        return model_id


def _write_lightx2v_config(case: dict) -> str:
    """Write a minimal LightX2V config JSON and return its path."""
    cfg = {
        "infer_steps": case.get("num_inference_steps", 50),
        "guidance_scale": case.get("guidance_scale", 4.0),
        "seed": case.get("seed", 42),
    }
    if "num_frames" in case:
        cfg["target_video_length"] = case["num_frames"]
    if "height" in case:
        cfg["height"] = case["height"]
    if "width" in case:
        cfg["width"] = case["width"]

    config_path = os.path.join(
        tempfile.gettempdir(), f"lightx2v_config_{case['id']}.json"
    )
    with open(config_path, "w") as f:
        json.dump(cfg, f)
    return config_path


def _build_lightx2v_cmd(case: dict, fw_cfg: dict, port: int) -> list[str]:
    """Build LightX2V server launch command.

    Single GPU:  python -m lightx2v.server --model_path ... --model_cls ... --task ... --port ...
    Multi GPU:   torchrun --nproc_per_node=N -m lightx2v.server ...

    LightX2V requires a local model path and a config JSON with infer params.
    """
    model_cls = fw_cfg["model_cls"]
    task = fw_cfg["lightx2v_task"]
    num_gpus = case["num_gpus"]
    model_path = _resolve_hf_model_path(case["model"])
    config_path = _write_lightx2v_config(case)

    server_args = [
        "--model_path",
        model_path,
        "--model_cls",
        model_cls,
        "--task",
        task,
        "--config_json",
        config_path,
        "--host",
        DEFAULT_HOST,
        "--port",
        str(port),
    ]
    if fw_cfg.get("serve_args", "").strip():
        server_args += fw_cfg["serve_args"].strip().split()

    if num_gpus > 1:
        cmd = [
            "torchrun",
            f"--nproc_per_node={num_gpus}",
            "-m",
            "lightx2v.server",
        ] + server_args
    else:
        cmd = ["python3", "-m", "lightx2v.server"] + server_args

    return cmd


def build_server_cmd(framework: str, case: dict, fw_cfg: dict, port: int) -> list[str]:
    builders = {
        "sglang": _build_sglang_cmd,
        "vllm-omni": _build_vllm_cmd,
        "lightx2v": _build_lightx2v_cmd,
    }
    builder = builders.get(framework)
    if builder is None:
        raise ValueError(f"Unknown framework: {framework}")
    return builder(case, fw_cfg, port)


# ---------------------------------------------------------------------------
# Server lifecycle — health check & cleanup
# ---------------------------------------------------------------------------

# Health check endpoints per framework
HEALTH_ENDPOINTS = {
    "sglang": "/health",
    "vllm-omni": "/health",
    "lightx2v": "/v1/service/status",
}


def _raise_if_exited(proc: subprocess.Popen | None) -> None:
    # a server that died during startup would otherwise cost the full timeout
    if proc is not None and proc.poll() is not None:
        raise RuntimeError(
            f"Server exited with code {proc.returncode} before becoming ready"
        )


def wait_for_health(
    base_url: str,
    framework: str = "sglang",
    timeout: int = HEALTH_TIMEOUT,
    proc: subprocess.Popen | None = None,
) -> None:
    """Poll health endpoint until 200, then verify model is loaded."""
    endpoint = HEALTH_ENDPOINTS.get(framework, "/health")
    health_url = f"{base_url}{endpoint}"
    print(f"  Waiting for server at {health_url} ...")
    start = time.time()
    while True:
        _raise_if_exited(proc)
        try:
            resp = requests.get(health_url, timeout=2)
            if resp.status_code == 200:
                break
        except requests.exceptions.RequestException:
            pass
        if time.time() - start > timeout:
            raise TimeoutError(
                f"Server at {health_url} did not start within {timeout}s"
            )
        time.sleep(2)

    # For SGLang, /health can return 200 before model routes are registered.
    # Poll /v1/models to confirm the model is fully loaded.
    if framework == "sglang":
        models_url = f"{base_url}/v1/models"
        while True:
            _raise_if_exited(proc)
            try:
                resp = requests.get(models_url, timeout=5)
                if resp.status_code == 200:
                    break
            except requests.exceptions.RequestException:
                pass
            if time.time() - start > timeout:
                raise TimeoutError(f"Model at {models_url} not ready within {timeout}s")
            time.sleep(2)

    elapsed = time.time() - start
    print(f"  Server ready in {elapsed:.1f}s")


KILLALL_SCRIPT = Path(__file__).parents[3] / "killall_sglang.sh"


def _is_port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((DEFAULT_HOST, port))
        except OSError:
            return False
    return True


def _require_ports_available(ports: list[int]) -> None:
    unavailable = [port for port in ports if not _is_port_available(port)]
    if unavailable:
        raise RuntimeError(f"Required port(s) unavailable before launch: {unavailable}")


def _cleanup_sglang_processes() -> None:
    if KILLALL_SCRIPT.exists():
        subprocess.run(
            ["bash", str(KILLALL_SCRIPT)],
            timeout=30,
            capture_output=True,
        )


def kill_server(proc: subprocess.Popen) -> None:
    """Kill server process tree and clean up GPU processes."""
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait(timeout=10)
    # Use killall_sglang.sh for thorough cleanup (esp. multi-GPU workers)
    _cleanup_sglang_processes()


# ---------------------------------------------------------------------------
# Reference image helpers
# ---------------------------------------------------------------------------


def _get_ref_image_bytes(config: dict) -> bytes:
    """Download and cache the shared test reference image."""
    global _cached_ref_image
    if _cached_ref_image is not None:
        return _cached_ref_image
    url = config.get("test_image_url", "")
    if not url:
        raise RuntimeError("No test_image_url in config for image-conditioned case")
    print(f"  Downloading reference image from {url} ...")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    _cached_ref_image = resp.content
    return _cached_ref_image


def _get_ref_image_variant(config: dict, variant: int | None) -> bytes:
    """The reference image, or a copy with a corner patch unique to `variant`.

    sglang reuses the VAE and vision encodings of an image it has already seen,
    so requests that repeat one image would time that reuse instead of the
    encoders. The patch is large enough to survive the server's resize.
    """
    data = _get_ref_image_bytes(config)
    if variant is None:
        return data
    if variant not in _ref_image_variants:
        from PIL import Image

        image = Image.open(io.BytesIO(data)).convert("RGB")
        level = 8 + 24 * variant
        image.paste((level, level, level), (0, 0, 8, 8))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        _ref_image_variants[variant] = buffer.getvalue()
    return _ref_image_variants[variant]


def _get_ref_image_b64(config: dict, variant: int | None = None) -> str:
    """Get reference image as base64 string."""
    return base64.b64encode(_get_ref_image_variant(config, variant)).decode("utf-8")


# ---------------------------------------------------------------------------
# Request helpers — SGLang (OpenAI-compatible)
# ---------------------------------------------------------------------------


def _build_sglang_payload(case: dict) -> dict:
    """Build common SGLang request payload."""
    payload = {
        "model": case["model"],
        "prompt": case["prompt"],
        "size": f"{case['width']}x{case['height']}",
        "n": 1,
        "response_format": "b64_json",
    }
    for key in (
        "num_inference_steps",
        "guidance_scale",
        "seed",
        "num_frames",
        "fps",
        "negative_prompt",
    ):
        if key in case:
            payload[key] = case[key]

    # Model-specific request fields outside the common schema -- MiniMax-H3
    # derives its shape from `target` and rejects an explicit num_frames, so a
    # case needs to both add keys and drop common ones. A null value removes
    # the key rather than sending null.
    for key, value in (case.get("sglang_request_extra") or {}).items():
        if value is None:
            payload.pop(key, None)
        else:
            payload[key] = value
    return payload


def _perf_dump_workspace(server_cmd: list[str]) -> tempfile.TemporaryDirectory:
    # Request-supplied perf dump paths are scoped to the server's output root.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--output-path", default="outputs/")
    args, _ = parser.parse_known_args(server_cmd)
    root = Path(args.output_path if args.output_path.strip() else tempfile.gettempdir())
    root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix="nightly-perf-", dir=root.resolve())


def _read_perf_dump(perf_dump_path: str, timeout: float = 30.0) -> dict | None:
    """Read a perf dump JSON written by the server, or None with a reason logged.

    The server writes the file after the HTTP response, so poll briefly. When
    the poll gives up, say which of the three things went wrong -- the file
    never appeared, it never parsed, or it parsed without total_duration_ms --
    because "did not write performance data" covered all three and made the
    intermittent nightly failures undiagnosable from the log alone.
    """
    deadline = time.time() + timeout
    last_reason = "file never appeared"
    while time.time() < deadline:
        try:
            with open(perf_dump_path) as f:
                data = json.load(f)
            if data.get("total_duration_ms") is not None:
                return data
            last_reason = f"parsed but has no total_duration_ms (keys: {sorted(data)})"
        except FileNotFoundError:
            last_reason = "file never appeared"
        except json.JSONDecodeError as exc:
            last_reason = f"never parsed as JSON ({exc})"
        time.sleep(0.5)

    directory = os.path.dirname(perf_dump_path) or "."
    try:
        siblings = sorted(f for f in os.listdir(directory) if f.startswith("perf_"))[
            -8:
        ]
    except OSError as exc:
        siblings = [f"<unreadable: {exc}>"]
    print(
        f"  WARNING: no server perf dump after {timeout:.0f}s — {last_reason}."
        f" {directory} holds: {siblings}"
    )
    return None


def _download_media(url: str) -> int:
    """GET the finished output; returns its size, which must be non-zero."""
    resp = requests.get(url, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    if not resp.content:
        raise RuntimeError(f"Empty media download from {url}")
    return len(resp.content)


def _wait_for_sglang_video(base_url: str, job_id: str, start: float) -> None:
    """Poll an SGLang video job until it finishes, then download the video."""
    poll_url = f"{base_url}/v1/videos/{job_id}"
    while True:
        poll_resp = requests.get(poll_url, timeout=30)
        poll_resp.raise_for_status()
        poll_data = poll_resp.json()
        status = poll_data.get("status")
        if status == "completed":
            break
        if status == "failed":
            raise RuntimeError(f"Video generation failed: {poll_data}")
        if time.perf_counter() - start > REQUEST_TIMEOUT:
            raise TimeoutError(f"Video generation timed out after {REQUEST_TIMEOUT}s")
        time.sleep(POLL_INTERVAL_S)
    _download_media(f"{poll_url}/content")


def send_image_request_sglang(
    base_url: str, case: dict, perf_dump_path: str | None = None
) -> float:
    """Send a single T2I request via SGLang's /v1/images/generations."""
    payload = _build_sglang_payload(case)
    if perf_dump_path:
        payload["perf_dump_path"] = perf_dump_path

    start = time.perf_counter()
    resp = requests.post(
        f"{base_url}/v1/images/generations",
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )
    client_latency = time.perf_counter() - start
    resp.raise_for_status()
    data = resp.json()
    if "data" not in data or len(data["data"]) == 0:
        raise RuntimeError(f"Image request returned no data: {data}")

    print(f"  Image generated in {client_latency:.2f}s")
    return client_latency


def send_video_request_sglang(
    base_url: str, case: dict, perf_dump_path: str | None = None
) -> float:
    """Send a single T2V request via SGLang's /v1/videos (async)."""
    payload = _build_sglang_payload(case)
    if perf_dump_path:
        payload["perf_dump_path"] = perf_dump_path

    start = time.perf_counter()
    resp = requests.post(
        f"{base_url}/v1/videos",
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    job = resp.json()
    job_id = job.get("id")
    if not job_id:
        raise RuntimeError(f"Video submit returned no job id: {job}")
    _wait_for_sglang_video(base_url, job_id, start)
    client_latency = time.perf_counter() - start

    print(f"  Video generated in {client_latency:.2f}s")
    return client_latency


def send_image_conditioned_request_sglang(
    base_url: str, case: dict, config: dict, perf_dump_path: str | None = None
) -> float:
    """Send an image-conditioned request (edit/I2V/TI2V) via SGLang multipart API."""
    task = case["task"]
    ref_bytes = _get_ref_image_variant(config, case.get("input_variant"))

    # Build multipart form — field name depends on endpoint:
    # image edits use "image", video (I2V/TI2V) uses "input_reference"
    if task in ("image-to-video", "text-image-to-video"):
        file_field = "input_reference"
    else:
        file_field = "image"
    files = {file_field: ("ref.png", io.BytesIO(ref_bytes), "image/png")}
    data = {
        "model": case["model"],
        "prompt": case["prompt"],
        "size": f"{case['width']}x{case['height']}",
        "n": "1",
        "response_format": "b64_json",
    }
    for key in (
        "num_inference_steps",
        "guidance_scale",
        "seed",
        "num_frames",
        "fps",
        "negative_prompt",
    ):
        if key in case:
            data[key] = str(case[key])
    if perf_dump_path:
        data["perf_dump_path"] = perf_dump_path
    # Choose endpoint based on task
    if task in ("image-edit", "image-to-image"):
        endpoint = "/v1/images/edits"
    elif task in ("image-to-video", "text-image-to-video"):
        endpoint = "/v1/videos"
    else:
        endpoint = "/v1/images/generations"

    start = time.perf_counter()
    resp = requests.post(
        f"{base_url}{endpoint}",
        files=files,
        data=data,
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    if task in ("image-to-video", "text-image-to-video"):
        job = resp.json()
        job_id = job.get("id")
        if not job_id:
            raise RuntimeError(f"Video submit returned no job id: {job}")
        _wait_for_sglang_video(base_url, job_id, start)
    client_latency = time.perf_counter() - start

    print(f"  Generated in {client_latency:.2f}s (sglang, image-conditioned)")
    return client_latency


# ---------------------------------------------------------------------------
# Request helpers — vLLM-Omni
# ---------------------------------------------------------------------------


def send_request_vllm_omni(base_url: str, case: dict, config: dict) -> float:
    """Send request via vLLM-Omni's /v1/chat/completions endpoint."""
    extra_body = {
        "height": case["height"],
        "width": case["width"],
        "num_inference_steps": case.get("num_inference_steps", 50),
        "guidance_scale": case.get("guidance_scale", 4.0),
        "seed": case.get("seed", 42),
    }
    if "num_frames" in case:
        extra_body["num_frames"] = case["num_frames"]
    if "fps" in case:
        extra_body["fps"] = case["fps"]
    if "negative_prompt" in case:
        extra_body["negative_prompt"] = case["negative_prompt"]

    # Build message content (text or text+image)
    content: list[dict] | str = case["prompt"]
    if case.get("reference_image"):
        ref_b64 = _get_ref_image_b64(config, case.get("input_variant"))
        content = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{ref_b64}"},
            },
            {"type": "text", "text": case["prompt"]},
        ]

    payload = {
        "model": case["model"],
        "messages": [{"role": "user", "content": content}],
        "extra_body": extra_body,
    }

    start = time.perf_counter()
    resp = requests.post(
        f"{base_url}/v1/chat/completions",
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )
    latency = time.perf_counter() - start
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices", [])
    if not choices:
        raise RuntimeError(f"vLLM-Omni request returned no choices: {data}")
    print(f"  Generated in {latency:.2f}s (vllm-omni)")
    return latency


# ---------------------------------------------------------------------------
# Request helpers — LightX2V
# ---------------------------------------------------------------------------


def send_request_lightx2v(base_url: str, case: dict, config: dict) -> float:
    """Send request via LightX2V's async task API."""
    task = case["task"]
    if task in ("text-to-image", "image-edit"):
        endpoint = "/v1/tasks/image"
    else:
        endpoint = "/v1/tasks/video"

    payload = {
        "prompt": case["prompt"],
        "seed": case.get("seed", 42),
        "infer_steps": case.get("num_inference_steps", 50),
    }
    # LightX2V uses target_video_length for frames, height/width directly
    if "num_frames" in case:
        payload["target_video_length"] = case["num_frames"]
    if "height" in case:
        payload["height"] = case["height"]
    if "width" in case:
        payload["width"] = case["width"]
    if "guidance_scale" in case:
        payload["guidance_scale"] = case["guidance_scale"]
    if "fps" in case:
        payload["fps"] = case["fps"]
    if "negative_prompt" in case:
        payload["negative_prompt"] = case["negative_prompt"]
    # Image-conditioned: LightX2V accepts image_path (URL or local path)
    if case.get("reference_image"):
        payload["image_path"] = config.get("test_image_url", "")

    start = time.perf_counter()
    resp = requests.post(
        f"{base_url}{endpoint}",
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    task_data = resp.json()
    task_id = task_data.get("task_id")
    if not task_id:
        raise RuntimeError(f"LightX2V submit returned no task_id: {task_data}")

    poll_url = f"{base_url}/v1/tasks/{task_id}/status"
    while True:
        poll_resp = requests.get(poll_url, timeout=30)
        poll_resp.raise_for_status()
        poll_data = poll_resp.json()
        status = poll_data.get("task_status", "").upper()
        if status == "COMPLETED":
            break
        if status in ("FAILED", "CANCELLED"):
            raise RuntimeError(f"LightX2V task {status}: {poll_data}")
        if time.perf_counter() - start > REQUEST_TIMEOUT:
            raise TimeoutError(f"LightX2V task timed out after {REQUEST_TIMEOUT}s")
        time.sleep(POLL_INTERVAL_S)
    # end-to-end means the output is in hand, as for the other frameworks
    _download_media(f"{base_url}/v1/tasks/{task_id}/result")
    latency = time.perf_counter() - start
    print(f"  Generated in {latency:.2f}s (lightx2v)")
    return latency


# ---------------------------------------------------------------------------
# Unified request dispatcher
# ---------------------------------------------------------------------------


def _request_case(case: dict, request_index: int) -> dict:
    """The case with inputs that no earlier request of the run has used.

    A benchmark draws distinct prompts, and sglang reuses the encodings of
    inputs it has seen. A one-digit tag keeps the prompt's token count, and so
    every shape, the same across requests.
    """
    if not 0 <= request_index <= 9:
        raise ValueError(
            f"request {request_index} of a case: one-digit input tags cover 10"
        )
    return {
        **case,
        "prompt": f"{case['prompt']} (take {request_index})",
        "input_variant": request_index,
    }


def send_request(
    base_url: str,
    case: dict,
    framework: str = "sglang",
    config: dict | None = None,
    perf_dump_path: str | None = None,
) -> float:
    config = config or {}
    if framework == "vllm-omni":
        return send_request_vllm_omni(base_url, case, config)
    elif framework == "lightx2v":
        return send_request_lightx2v(base_url, case, config)
    # SGLang — use OpenAI-compatible endpoints with optional perf log
    task = case["task"]
    if case.get("reference_image"):
        return send_image_conditioned_request_sglang(
            base_url, case, config, perf_dump_path
        )
    elif task == "text-to-image":
        return send_image_request_sglang(base_url, case, perf_dump_path)
    elif task == "text-to-video":
        return send_video_request_sglang(base_url, case, perf_dump_path)
    else:
        raise ValueError(f"Unknown task type: {task}")


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def _summarize_perf_dumps(perf_dumps: list[dict]) -> dict:
    server_latency_samples_s = [
        round(dump["total_duration_ms"] / 1000.0, 3) for dump in perf_dumps
    ]
    stage_samples: dict[str, list[float]] = {}
    denoise_step_samples: list[float] = []
    for dump in perf_dumps:
        for stage in dump.get("steps", []):
            name = stage.get("name")
            duration_ms = stage.get("duration_ms")
            if name and duration_ms is not None:
                stage_samples.setdefault(name, []).append(float(duration_ms))
        denoise_step_samples.extend(
            float(step["duration_ms"])
            for step in dump.get("denoise_steps_ms", [])
            if step.get("duration_ms") is not None
        )

    summary = {
        "server_latency_samples_s": server_latency_samples_s,
        "server_latency_s": round(statistics.median(server_latency_samples_s), 3),
        "server_stage_medians_ms": {
            name: round(statistics.median(values), 3)
            for name, values in sorted(stage_samples.items())
        },
    }
    if denoise_step_samples:
        summary["median_denoise_step_ms"] = round(
            statistics.median(denoise_step_samples), 3
        )
    return summary


def run_single(
    case: dict,
    framework: str,
    fw_cfg: dict,
    port: int,
    log_dir: Path,
    config: dict | None = None,
    measurement_repeats: int = 1,
) -> dict:
    """Run a single (case, framework) combination. Returns result dict."""
    result = {
        "case_id": case["id"],
        "framework": framework,
        "model": case["model"],
        "task": case["task"],
        "methodology": METHODOLOGY,
        "latency_s": None,
        "latency_samples_s": [],
        "measurement_count": 0,
        "first_request_latency_s": None,
        "warmup_requests": 0,
        "error": None,
    }

    cmd = build_server_cmd(framework, case, fw_cfg, port)
    print(f"\n  Command: {' '.join(cmd)}")

    env = os.environ.copy()
    env.update(fw_cfg.get("extra_env", {}))

    log_file = log_dir / f"{case['id']}_{framework}.log"
    log_fh = open(log_file, "w", encoding="utf-8", buffering=1)
    log_thread = None
    server_error = {}

    proc = None
    perf_workspace = None
    try:
        if framework == "sglang":
            perf_workspace = _perf_dump_workspace(cmd)
            _cleanup_sglang_processes()
            _require_ports_available(
                [
                    port,
                    port + SGLANG_MASTER_PORT_OFFSET,
                    port + SGLANG_SCHEDULER_PORT_OFFSET,
                ]
            )

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            preexec_fn=os.setsid,
            text=True,
            bufsize=1,
        )

        def _log_pipe(pipe, fh):
            polls = 0
            try:
                for line in iter(pipe.readline, ""):
                    fh.write(line)
                    # Keep every poll in the artifact, without flooding the CI console.
                    if "GET /v1/videos/" in line and _VIDEO_STATUS_OK.search(
                        _ANSI_COLOR.sub("", line)
                    ):
                        polls += 1
                    else:
                        sys.stdout.write(f"  [server] {line}")
                        sys.stdout.flush()
                    if not server_error and any(
                        pattern in line for pattern in SERVER_FATAL_ERROR_PATTERNS
                    ):
                        server_error["message"] = line.strip()
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                        except (ProcessLookupError, PermissionError):
                            pass
            except ValueError:
                pass  # pipe closed
            if polls:
                print(
                    f"  [server] {polls} successful video status polls; see {log_file}"
                )

        log_thread = threading.Thread(target=_log_pipe, args=(proc.stdout, log_fh))
        log_thread.daemon = True
        log_thread.start()

        base_url = f"http://{DEFAULT_HOST}:{port}"
        wait_for_health(base_url, framework, proc=proc)

        def send_sample(request_index: int, sample: str | None):
            request = _request_case(case, request_index)
            if perf_workspace is None or sample is None:
                return send_request(base_url, request, framework, config), None

            name = f"perf_{case['id']}_{sample}.json"
            path = Path(perf_workspace.name) / name
            archive = log_dir / name
            archive.unlink(missing_ok=True)
            try:
                latency = send_request(
                    base_url, request, framework, config, perf_dump_path=str(path)
                )
                return latency, _read_perf_dump(str(path))
            finally:
                if path.is_file():
                    shutil.move(str(path), archive)

        # Identical client warmup for every framework, discarded from the
        # measurement. The first request after the server reports ready is
        # kept on its own: it is what a user (or a benchmark that skips
        # warmup) sees, so cold-path regressions stay visible.
        warmup_requests = int((config or {}).get("warmup_requests", 1))
        for warmup_index in range(warmup_requests):
            print(f"  Sending warmup request {warmup_index + 1}/{warmup_requests}...")
            latency, first_dump = send_sample(
                warmup_index, "first" if warmup_index == 0 else None
            )
            if warmup_index == 0:
                result["first_request_latency_s"] = round(latency, 3)
                if first_dump is not None:
                    result["first_request_stage_ms"] = {
                        stage["name"]: round(float(stage["duration_ms"]), 3)
                        for stage in first_dump.get("steps", [])
                        if stage.get("name") and stage.get("duration_ms") is not None
                    }
        result["warmup_requests"] = warmup_requests

        latency_samples: list[float] = []
        perf_dumps: list[dict] = []
        missing_perf_dumps = 0
        for sample_index in range(measurement_repeats):
            print(
                f"  Sending measured request {sample_index + 1}/"
                f"{measurement_repeats}..."
            )
            sample = "measured" if sample_index == 0 else f"measured_{sample_index + 1}"
            latency, perf_dump = send_sample(warmup_requests + sample_index, sample)
            latency_samples.append(round(latency, 3))

            if perf_workspace is not None:
                # The dump is supplementary. Keep the client latency when stage
                # telemetry is missing and report the number of missing samples.
                if perf_dump is None:
                    missing_perf_dumps += 1
                else:
                    perf_dumps.append(perf_dump)
                    print(
                        "  Server-side latency: "
                        f"{perf_dump['total_duration_ms'] / 1000.0:.2f}s"
                    )

        result["latency_samples_s"] = latency_samples
        result["measurement_count"] = len(latency_samples)
        result["latency_s"] = round(statistics.median(latency_samples), 3)
        if perf_dumps:
            result.update(_summarize_perf_dumps(perf_dumps))
        if missing_perf_dumps:
            # Surfaced in the artifact so an intermittent dump race stays visible
            # instead of silently thinning the server-side medians.
            result["missing_perf_dumps"] = missing_perf_dumps
            print(
                f"  NOTE: {missing_perf_dumps}/{measurement_repeats} server perf "
                "dump(s) unreadable; client-side latency is unaffected"
            )

    except Exception as e:
        result["error"] = server_error.get("message", str(e))
        print(f"  ERROR: {result['error']}")
    finally:
        if proc:
            kill_server(proc)
        if log_thread:
            log_thread.join(timeout=5)
        log_fh.close()
        if perf_workspace is not None:
            perf_workspace.cleanup()

    return result


def _install_framework(fw_name: str, dry_run: bool = False) -> bool:
    """Install a comparison framework via the install script. Returns True on success."""
    if fw_name not in INSTALLABLE_FRAMEWORKS:
        return True
    if not INSTALL_SCRIPT.exists():
        print(f"  WARNING: Install script not found at {INSTALL_SCRIPT}")
        return False
    if dry_run:
        print(f"  [DRY-RUN] Would install: bash {INSTALL_SCRIPT} {fw_name}")
        return True
    print(f"\n{'=' * 60}")
    print(f"Installing framework: {fw_name}")
    print(f"{'=' * 60}")
    ret = subprocess.run(
        ["bash", str(INSTALL_SCRIPT), fw_name],
        timeout=600,
    )
    if ret.returncode != 0:
        print(f"  WARNING: {fw_name} installation failed (exit {ret.returncode})")
        return False
    return True


def _get_checkout_commit_sha() -> str:
    fallback = os.environ.get("GITHUB_SHA", "unknown")
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return fallback
    return result.stdout.strip() or fallback


def run_comparison(
    config: dict,
    case_ids: list[str] | None = None,
    frameworks: list[str] | None = None,
    port: int = DEFAULT_PORT,
    output: str = "comparison-results.json",
    dry_run: bool = False,
    measurement_repeats: int | None = None,
) -> dict:
    """Run all comparison cases, grouped by framework to minimize installs.

    Order: sglang first (already installed), then vllm-omni, then lightx2v.
    Each non-sglang framework is installed right before its cases run.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    commit_sha = _get_checkout_commit_sha()
    run_id = os.environ.get("GITHUB_RUN_ID", "local")
    repeats = (
        measurement_repeats
        if measurement_repeats is not None
        else int(config.get("measurement_repeats", 1))
    )
    if repeats <= 0:
        raise ValueError("measurement_repeats must be a positive integer")

    log_dir = Path("comparison-logs")
    log_dir.mkdir(exist_ok=True)

    # Collect all (case, framework) pairs, grouped by framework
    fw_order = ["sglang", "vllm-omni", "lightx2v"]
    fw_cases: dict[str, list[tuple[dict, dict]]] = {fw: [] for fw in fw_order}

    for case in config["cases"]:
        if case_ids and case["id"] not in case_ids:
            continue
        for fw_name, fw_cfg in case["frameworks"].items():
            if frameworks and fw_name not in frameworks:
                continue
            if fw_name not in fw_cases:
                fw_cases[fw_name] = []
            fw_cases[fw_name].append((case, fw_cfg))

    results = []
    installed_fws: set[str] = set()

    for fw_name in fw_order:
        pairs = fw_cases.get(fw_name, [])
        if not pairs:
            continue

        # Install framework if needed (once per framework)
        if fw_name not in installed_fws and fw_name in INSTALLABLE_FRAMEWORKS:
            if not _install_framework(fw_name, dry_run):
                # Skip all cases for this framework
                for case, _ in pairs:
                    results.append(
                        {
                            "case_id": case["id"],
                            "framework": fw_name,
                            "model": case["model"],
                            "task": case["task"],
                            "latency_s": None,
                            "error": f"{fw_name} installation failed",
                        }
                    )
                continue
            installed_fws.add(fw_name)

        for case, fw_cfg in pairs:
            print(f"\n{'=' * 60}")
            print(f"Case: {case['id']} | Model: {case['model']} | Framework: {fw_name}")
            print(f"{'=' * 60}")

            if dry_run:
                cmd = build_server_cmd(fw_name, case, fw_cfg, port)
                print(f"  [DRY-RUN] Would run: {' '.join(cmd)}")
                results.append(
                    {
                        "case_id": case["id"],
                        "framework": fw_name,
                        "model": case["model"],
                        "task": case["task"],
                        "latency_s": None,
                        "error": "dry-run",
                    }
                )
                continue

            result = run_single(
                case,
                fw_name,
                fw_cfg,
                port,
                log_dir,
                config,
                measurement_repeats=repeats,
            )
            results.append(result)

            # Wait for GPU memory to clear
            print(f"  Waiting {GPU_CLEAR_WAIT}s for GPU memory to clear...")
            time.sleep(GPU_CLEAR_WAIT)

    output_data = {
        "timestamp": timestamp,
        "commit_sha": commit_sha,
        "benchmark_ref": os.environ.get("SGLANG_BENCHMARK_REF"),
        "run_id": run_id,
        "methodology": METHODOLOGY,
        "measurement_repeats": repeats,
        "warmup_requests": int(config.get("warmup_requests", 1)),
        "results": results,
    }

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with open(output, "w") as f:
        json.dump(output_data, f, indent=2)
    print(f"\nResults written to {output}")

    # Print summary table
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    for r in results:
        lat = (
            f"{r['latency_s']:.2f}s median (n={r.get('measurement_count', 1)})"
            if r["latency_s"]
            else r.get("error", "N/A")
        )
        print(f"  {r['case_id']:30s} | {r['framework']:12s} | {lat}")

    return output_data


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="SGLang-Diffusion serving benchmark (nightly CI)"
    )
    parser.add_argument(
        "--config",
        default=str(CONFIGS_PATH),
        help="Path to comparison_configs.json",
    )
    parser.add_argument(
        "--case-ids",
        nargs="+",
        default=None,
        help="Only run specific case IDs",
    )
    parser.add_argument(
        "--frameworks",
        nargs="+",
        default=None,
        help="Only run specific frameworks (sglang, vllm-omni, lightx2v)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="Server port",
    )
    parser.add_argument(
        "--output",
        default="comparison-results.json",
        help="Output JSON path",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse config and print commands without launching servers",
    )
    parser.add_argument(
        "--measurement-repeats",
        type=int,
        default=None,
        help="Measured requests per case (default: value from config)",
    )

    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)

    print(f"Loaded {len(config['cases'])} comparison case(s) from {args.config}")

    output_data = run_comparison(
        config=config,
        case_ids=args.case_ids,
        frameworks=args.frameworks,
        port=args.port,
        output=args.output,
        dry_run=args.dry_run,
        measurement_repeats=args.measurement_repeats,
    )

    # Exit with non-zero if any case had an error
    errors = [r for r in output_data.get("results", []) if r.get("error")]
    if errors and not args.dry_run:
        print(f"\n{len(errors)} case(s) had errors:")
        for e in errors:
            print(f"  {e['case_id']} ({e['framework']}): {e['error']}")
        sys.exit(1)


if __name__ == "__main__":
    main()

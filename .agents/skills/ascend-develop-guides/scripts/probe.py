"""Collect local metadata and optional SGLang configuration without loading a model."""

import argparse
import json
import platform
import shutil
import subprocess
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from importlib import metadata, util
from pathlib import Path
from urllib.parse import urlsplit

PACKAGES = ("sglang", "torch", "torch-npu", "sgl-kernel-npu", "triton-ascend")
MODEL_KEYS = (
    "model_type",
    "architectures",
    "dtype",
    "torch_dtype",
    "max_position_embeddings",
)
SERVER_KEYS = (
    "version",
    "device",
    "dtype",
    "quantization",
    "context_length",
    "kv_cache_dtype",
    "tp_size",
    "pp_size",
    "dp_size",
    "attn_dp_size",
    "ep_size",
    "attention_backend",
    "prefill_attention_backend",
    "decode_attention_backend",
    "moe_runner_backend",
    "chunked_prefill_size",
    "page_size",
    "disable_radix_cache",
    "speculative_algorithm",
    "max_req_len",
    "max_req_input_len",
    "allow_auto_truncate",
    "enable_cache_report",
    "enable_metrics",
)


def package_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def git(*args):
    try:
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def local_info():
    root = git("rev-parse", "--show-toplevel")
    state = git("status", "--porcelain") if root else None
    spec = util.find_spec("sglang")
    return {
        "revision": git("rev-parse", "HEAD") if root else None,
        "dirty": bool(state) if state is not None else None,
        "sglang_from_checkout": (
            Path(spec.origin).resolve().parent == Path(root).resolve() / "python/sglang"
            if root and spec and spec.origin
            else None
        ),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "packages": {name: package_version(name) for name in PACKAGES},
        "npu_smi_on_path": shutil.which("npu-smi") is not None,
    }


def select(data, keys):
    result = {}
    for key in keys:
        if key not in data:
            continue
        value = data[key]
        if value is None or isinstance(value, (str, int)):
            result[key] = value
        elif (
            key == "architectures"
            and isinstance(value, list)
            and all(isinstance(name, str) for name in value)
        ):
            result[key] = value
    return result


def read_object(stream):
    limit = 4 * 1024 * 1024
    content = stream.read(limit + 1)
    if len(content) > limit:
        raise ValueError("metadata exceeds 4 MiB")
    data = json.loads(content)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


def checkpoint(model_dir):
    with (model_dir / "config.json").open("rb") as stream:
        data = read_object(stream)
    result = select(data, MODEL_KEYS)
    if isinstance(data.get("text_config"), dict):
        if text := select(data["text_config"], MODEL_KEYS):
            result["text_config"] = text
    if isinstance(data.get("quantization_config"), dict):
        result.update(select(data["quantization_config"], ("quant_method",)))
    return result or {"error": "no recognized checkpoint fields"}


def server_info(data):
    result = select(data, SERVER_KEYS)
    graph = data.get("cuda_graph_config")
    if isinstance(graph, dict):
        phases = {}
        for phase in ("prefill", "decode"):
            entry = graph.get(phase)
            if isinstance(entry, dict) and isinstance(entry.get("backend"), str):
                phases[phase] = {"backend": entry["backend"]}
        if phases:
            result["cuda_graph_config"] = phases
    return result


def fetch(base, endpoint):
    url = urlsplit(base)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or url.path not in ("", "/")
    ):
        return {"error": "expected an HTTP(S) origin without credentials or path"}
    connect = HTTPSConnection if url.scheme == "https" else HTTPConnection
    conn = connect(url.hostname, port=url.port, timeout=5)
    try:
        conn.request("GET", "/" + endpoint)
        response = conn.getresponse()
        if response.status != 200:
            return {"error": f"HTTP {response.status}"}
        data = read_object(response)
        if endpoint == "server_info":
            result = server_info(data)
        else:
            result = select(
                data,
                MODEL_KEYS + ("load_format", "is_generation", "disaggregation_mode"),
            )
        return result or {"error": "no recognized service fields"}
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", type=Path, help="local directory containing config.json"
    )
    parser.add_argument(
        "--server", help="SGLang HTTP(S) origin, e.g. http://127.0.0.1:30000"
    )
    args = parser.parse_args()
    result = {"local": local_info()}
    if args.model_dir:
        try:
            result["checkpoint"] = checkpoint(args.model_dir)
        except (OSError, ValueError, RecursionError) as exc:
            result["checkpoint"] = {"error": type(exc).__name__}
    if args.server is not None:
        for endpoint in ("server_info", "model_info"):
            try:
                result[endpoint] = fetch(args.server, endpoint)
            except (OSError, HTTPException, ValueError, RecursionError) as exc:
                result[endpoint] = {"error": type(exc).__name__}
    print(json.dumps(result, indent=2))
    return int(any("error" in value for value in result.values()))


if __name__ == "__main__":
    raise SystemExit(main())

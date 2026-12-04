# SPDX-License-Identifier: Apache-2.0
"""Versioned prefill overlap plans and their deployment compatibility keys."""

import hashlib
import json
import os
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

QWEN3 = "Qwen3ForCausalLM"
QWEN35 = "Qwen3_5MoeForConditionalGeneration"
QWEN4 = "Qwen4ExpForConditionalGeneration"
PLAN_VERSION = 1
POLICY_VERSION = 3
BUCKET = 8192
QWEN4_DEFAULT_MODE = "ar1-ar2"
QWEN4_FOUR_CHUNK_MODE = "ar1-ar2-2048"
QWEN4_CHUNK_ROWS = {
    QWEN4_FOUR_CHUNK_MODE: BUCKET // 4,
    QWEN4_DEFAULT_MODE: BUCKET // 2,
}
_MODES = {
    (QWEN3, 2): ("parallel", "parallel2_2_tp2", "parallel4"),
    (QWEN3, 4): ("parallel2_2", "parallel_tp4", "parallel4_tp4"),
    (QWEN35, 2): ("ar1-2048", "ar1-4096", "ar2-2048", "default"),
    (QWEN35, 4): ("ar1-2048", "ar2-2048", "default"),
    (QWEN4, 2): tuple(QWEN4_CHUNK_ROWS),
}
_GROUPS = ("topology", "software", "attention", "collective", "graph", "workload")
_MODEL_FIELDS = ("architecture", "checkpoint", "config", "quantization")
_MEASURED_ARGS = (
    "chunked_prefill_size",
    "max_prefill_tokens",
    "prefill_max_requests",
    "max_running_requests",
    "max_total_tokens",
    "context_length",
    "enable_mixed_chunk",
    "disable_radix_cache",
    "disable_chunked_prefix_cache",
    "mem_fraction_static",
    "page_size",
    "kv_cache_dtype",
    "schedule_policy",
    "disable_overlap_schedule",
    "enable_dynamic_chunking",
    "enable_torch_compile",
    "speculative_algorithm",
    "lora_paths",
    "disable_cuda_graph_padding",
    "enable_deterministic_inference",
    "moe_runner_backend",
    "moe_a2a_backend",
    "fp8_gemm_runner_backend",
    "fp4_gemm_runner_backend",
    "disable_flashinfer_autotune",
)
_COLLECTIVE_ARGS = (
    "disable_custom_all_reduce",
    "enable_nccl_nvls",
    "enable_symm_mem",
    "enable_mscclpp",
    "enable_torch_symm_mem",
    "enable_quant_communications",
    "flashinfer_allreduce_fusion_backend",
    "boundary_reduction",
)
_TOPOLOGY_ARGS = (
    "base_gpu_id",
    "gpu_id_step",
    "nnodes",
    "node_rank",
    "dp_size",
    "pp_size",
)


def candidate_modes(architecture, tp_size):
    if not isinstance(architecture, str) or type(tp_size) is not int:
        return ()
    return _MODES.get((architecture, tp_size), ())


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _valid_topology(topology, tp_size):
    if "ordered_links" not in topology:
        return True
    links = topology["ordered_links"]
    return (
        isinstance(links, list)
        and len(links) == tp_size
        and all(
            isinstance(row, list)
            and len(row) == tp_size
            and all(
                isinstance(link, str) and link and ((link == "X") == (rank == peer))
                for peer, link in enumerate(row)
            )
            for rank, row in enumerate(links)
        )
    )


def normalize_calibration_identity(record):
    if not isinstance(record, dict):
        return None
    model = record.get("model")
    if (
        not isinstance(model, dict)
        or any(
            not isinstance(model.get(key), str) or not model[key]
            for key in _MODEL_FIELDS
        )
        or not candidate_modes(model["architecture"], record.get("tp_size"))
        or record.get("sm") != "sm120"
        or record.get("dtype") != "bfloat16"
        or any(
            not isinstance(record.get(key), dict) or not record[key] for key in _GROUPS
        )
        or record["graph"].get("backend") != "breakable"
        or record["graph"].get("bucket") != BUCKET
        or not _valid_topology(record["topology"], record["tp_size"])
    ):
        return None
    try:
        return json.loads(
            _json(
                {
                    "model": {key: model[key] for key in _MODEL_FIELDS},
                    "tp_size": record["tp_size"],
                    "sm": record["sm"],
                    "dtype": record["dtype"],
                    **{key: record[key] for key in _GROUPS},
                }
            )
        )
    except (TypeError, ValueError, RecursionError):
        return None


def cache_path(identity):
    override = os.getenv("SGLANG_PREFILL_OVERLAP_PLAN_PATH")
    if override:
        return Path(override).expanduser()
    root = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    return root / "sglang" / "prefill_overlap" / f"{_digest(identity)}.json"


def load_plan(identity, path=None):
    """Return the compatible plan and its provenance, or the default reason."""
    if path is None:
        try:
            path = cache_path(identity)
        except RuntimeError:
            # An unresolvable home directory cannot supply a calibration plan.
            return None, "invalid calibration path"

    try:
        with path.open("rb") as stream:
            data = stream.read(256 * 1024 + 1)
        if len(data) > 256 * 1024:
            return None, "invalid calibration file"
        plan = json.loads(data)
    except FileNotFoundError:
        return None, "no calibration file"
    except (OSError, ValueError, RecursionError):
        return None, "invalid calibration file"
    if (
        not isinstance(plan, dict)
        or type(plan.get("version")) is not int
        or plan["version"] != PLAN_VERSION
        or type(plan.get("policy_version")) is not int
        or plan["policy_version"] != POLICY_VERSION
        or normalize_calibration_identity(plan.get("identity")) != identity
    ):
        return None, "incompatible calibration file"
    mode = plan.get("mode")
    if mode not in (
        *candidate_modes(identity["model"]["architecture"], identity["tp_size"]),
        "off",
    ):
        return None, "invalid calibration plan"
    reason = plan.get("reason")
    if not isinstance(reason, str) or not reason or len(reason) > 256:
        return None, "invalid calibration reason"
    return mode, reason


def _file_stamp(path):
    stat = path.stat()
    return path.name, stat.st_size, stat.st_mtime_ns


def _checkpoint_stamp(config):
    checkpoint = Path(config.model_path)
    revision = config.revision or getattr(config.hf_config, "_commit_hash", None)
    if not checkpoint.is_dir():
        return _digest((config.model_path, revision)) if revision else None
    suffixes = {".safetensors", ".bin", ".pt", ".pth", ".gguf", ".json"}
    files = [
        _file_stamp(path)
        for path in checkpoint.iterdir()
        if path.suffix in suffixes and path.is_file()
    ]
    if not files:
        return None
    return _digest((str(checkpoint.resolve()), revision, sorted(files)))


def _package_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def observe_identity(architecture, runner, group, capture_tokens):
    """Observe a single-node deployment after backend and model initialization."""
    import msgspec
    import torch

    from sglang.srt.runtime_context import get_context, get_parallel

    config = runner.model_config
    if (
        runner.dtype != torch.bfloat16
        or torch.device(runner.device).type != "cuda"
        or not torch.cuda.is_available()
        or not candidate_modes(architecture, group.world_size)
        or BUCKET not in capture_tokens
        or get_parallel().nnodes != 1
        or torch.cuda.get_device_capability(runner.gpu_id) != (12, 0)
    ):
        return None
    checkpoint = _checkpoint_stamp(config)
    if checkpoint is None:
        return None
    topo = subprocess.check_output(["nvidia-smi", "topo", "-m"], timeout=5)
    drivers = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], timeout=5
    )
    devices = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        devices.append((str(props.uuid), props.name, props.total_memory))
    nccl_env = {
        key: value for key, value in os.environ.items() if key.startswith("NCCL_")
    }
    for key in ("NCCL_TUNER_PLUGIN", "SGLANG_NCCL_SO_PATH"):
        value = os.getenv(key)
        if value and Path(value).is_file():
            nccl_env[key] = (value, _file_stamp(Path(value)))
    pynccl = group.get_available_pynccl_comm()
    linear = getattr(runner, "linear_attn_backends", None)
    config_leaf = get_context().config_leaf
    return normalize_calibration_identity(
        {
            "model": {
                "architecture": architecture,
                "checkpoint": checkpoint,
                "config": _digest(config.hf_config.to_dict()),
                "quantization": str(config.quantization or "none"),
            },
            "dtype": "bfloat16",
            "tp_size": group.world_size,
            "sm": "sm120",
            "topology": {
                "ordered_devices": _digest(devices),
                "pcie": hashlib.sha256(topo).hexdigest(),
                "placement": {name: config_leaf(name) for name in _TOPOLOGY_ARGS},
            },
            "software": {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "driver": drivers.decode().split(),
                **{
                    name: _package_version(name)
                    for name in (
                        "flashinfer-python",
                        "flashinfer-cubin",
                        "triton",
                        "transformers",
                        "sglang-kernel",
                        "sglang",
                    )
                },
            },
            "attention": {
                "prefill": runner.prefill_attention_backend_str,
                "decode": runner.decode_attention_backend_str,
                "linear": (
                    {
                        "prefill": linear.prefill.value,
                        "decode": linear.decode.value,
                        "verify": linear.verify.value,
                    }
                    if linear is not None
                    else None
                ),
            },
            "collective": {
                "nccl": pynccl.nccl_version if pynccl is not None else None,
                "pcie_ipc": bool(group.pcie_ipc_comm is not None),
                "env": _digest(nccl_env),
                **{name: config_leaf(name) for name in _COLLECTIVE_ARGS},
            },
            "graph": {
                "backend": "breakable",
                "bucket": BUCKET,
                "buckets": list(capture_tokens),
            },
            "workload": msgspec.to_builtins(
                {name: config_leaf(name) for name in _MEASURED_ARGS}
            ),
        }
    )

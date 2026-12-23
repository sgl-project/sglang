"""Check a local DeepSeek-V4-Flash BF16 target using only JSON and safetensors headers.

Verify every per-expert and main attention matrix. Auxiliary tensors are
checked for incompatible storage types, not for completeness or numeric values.
"""

import argparse
import json
import math
from pathlib import Path

FLASH = {
    "model_type": "deepseek_v4",
    "architectures": ["DeepseekV4ForCausalLM"],
    "num_hidden_layers": 43,
    "hidden_size": 4096,
    "n_routed_experts": 256,
    "n_shared_experts": 1,
    "moe_intermediate_size": 2048,
    "num_attention_heads": 64,
    "head_dim": 512,
    "q_lora_rank": 1024,
    "o_groups": 8,
    "o_lora_rank": 1024,
}


def read_config(root):
    config = json.loads((root / "config.json").read_text())
    for key, expected in FLASH.items():
        if config.get(key) != expected:
            raise ValueError(
                f"Expected V4-Flash {key}={expected}, got {config.get(key)!r}"
            )
    for key in (
        "quantization_config",
        "compression_config",
        "quant_method",
        "quantization",
        "routed_experts_quant_method",
        "scale_fmt",
        "weight_block_size",
    ):
        if config.get(key):
            raise ValueError(
                f"Unexpected {key} in config.json. Export unquantized weights."
            )
    for key in ("expert_dtype", "torch_dtype", "dtype"):
        if config.get(key) is not None and str(config[key]).lower() not in (
            "bf16",
            "bfloat16",
        ):
            raise ValueError(f"Expected BF16 {key}, got {config[key]!r}")
    for name in (
        "hf_quant_config.json",
        "quant_model_description.json",
        "quantize_config.json",
        "quant_config.json",
    ):
        if (root / name).is_file():
            raise ValueError(f"Unexpected quantization metadata in {root / name}")
    return config


def required_shapes(config):
    hidden = config["hidden_size"]
    inter = config["moe_intermediate_size"]
    head = config["head_dim"]
    q_rank = config["q_lora_rank"]
    q_dim = config["num_attention_heads"] * head
    o_dim = config["o_groups"] * config["o_lora_rank"]
    attention = {
        "wq_a": [q_rank, hidden],
        "wq_b": [q_dim, q_rank],
        "wkv": [head, hidden],
        "wo_a": [o_dim, q_dim // config["o_groups"]],
        "wo_b": [hidden, o_dim],
    }
    experts = [f"experts.{i}" for i in range(config["n_routed_experts"])]
    experts.append("shared_experts")
    for layer in range(config["num_hidden_layers"]):
        for name, shape in attention.items():
            yield f"layers.{layer}.attn.{name}.weight", shape
        for expert in experts:
            prefix = f"layers.{layer}.ffn.{expert}"
            yield f"{prefix}.w1.weight", [inter, hidden]
            yield f"{prefix}.w2.weight", [hidden, inter]
            yield f"{prefix}.w3.weight", [inter, hidden]


def canonical_name(name):
    # Both layouts accepted by model_loader/deepseek_v4_names.py.
    return (
        name.removeprefix("model.")
        .replace(".self_attn.", ".attn.")
        .replace(".mlp.", ".ffn.")
        .replace(".gate_proj.", ".w1.")
        .replace(".down_proj.", ".w2.")
        .replace(".up_proj.", ".w3.")
    )


def read_header(path):
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= 100_000_000:
            raise ValueError(f"{path} has an invalid safetensors header length {size}")
        header = json.loads(stream.read(size))
    header.pop("__metadata__", None)
    return header, path.stat().st_size - 8 - size


DTYPE_BYTES = {"BF16": 2, "F32": 4, "I32": 4, "I64": 8}


def check_tensor(raw, name, meta, expected, shard, payload_size):
    dtype, shape = meta["dtype"], meta["shape"]
    if name.endswith(
        (
            ".scale",
            ".scales",
            ".weight_scale_inv",
            ".weight_scale",
            ".input_scale",
            ".input_scale_inv",
            ".weight_offset",
            ".weight_packed",
            ".qweight",
            ".qzeros",
            ".zero_point",
        )
    ):
        raise ValueError(f"Unexpected quantized tensor {raw} in {shard}")
    if expected is not None:
        if dtype != "BF16" or shape != expected:
            raise ValueError(f"{raw} expected BF16 {expected}, got {dtype} {shape}")
    elif ".ffn.experts." in name or ".ffn.shared_experts." in name:
        raise ValueError(
            f"Unsupported expert layout {raw}. Expected separate w1/w2/w3 or gate_proj/down_proj/up_proj weights."
        )
    elif name.endswith(".tid2eid"):
        if dtype not in ("I32", "I64"):
            raise ValueError(f"Expected integer hash indices for {raw}, got {dtype}")
    elif dtype not in ("BF16", "F32") or (
        dtype == "F32"
        and len(shape) >= 2
        and name.endswith(".weight")
        and not name.endswith(".gate.weight")
    ):
        raise ValueError(f"Unsupported {dtype} {shape} for {raw}")
    start, end = meta["data_offsets"]
    width = DTYPE_BYTES[dtype]
    if not 0 <= start <= end <= payload_size or end - start != math.prod(shape) * width:
        raise ValueError(f"Invalid offsets or truncated payload for {raw} in {shard}")


def check(root):
    config = read_config(root)
    required = dict(required_shapes(config))
    count = len(required)
    index = root / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text())["weight_map"]
        shards = {file for key, file in mapping.items() if not key.startswith("mtp.")}
    else:
        mapping = None
        shards = {path.name for path in root.glob("*.safetensors")}
    if not shards:
        raise ValueError(f"No target safetensors shards in {root}")

    seen = set()
    for shard in sorted(shards):
        if (
            Path(shard).is_absolute()
            or ".." in Path(shard).parts
            or not shard.endswith(".safetensors")
        ):
            raise ValueError(f"Invalid shard name {shard!r}")
        header, payload_size = read_header(root / shard)
        for raw, meta in header.items():
            if raw.startswith("mtp."):
                continue
            if mapping is not None and mapping.pop(raw, None) != shard:
                raise ValueError(f"Index mismatch for {raw} in {shard}")
            name = canonical_name(raw)
            if name in seen:
                raise ValueError(f"Duplicate tensor {raw} in {shard}")
            seen.add(name)
            check_tensor(raw, name, meta, required.pop(name, None), shard, payload_size)

    if mapping:
        for name, shard in mapping.items():
            if not name.startswith("mtp."):
                raise ValueError(f"Index points to missing tensor {name} in {shard}")
    if required:
        sample = ", ".join(list(required)[:3])
        raise ValueError(
            f"Missing {len(required)} matrices or unsupported layout. Expected keys include {sample}"
        )
    print(
        f"PASS V4-Flash BF16 headers, {count} required matrices, {len(shards)} shard(s)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    try:
        check(parser.parse_args().checkpoint)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise SystemExit(f"FAIL {exc}") from exc

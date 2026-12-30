"""CPU-only decoder-block work proxies and offline calibrated activity costs.

Time is the sum of noncollective module activity estimates, not block wall time.
Profiles are specific to a model structure, workload, topology and runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

FORMULA_VERSION = "main-work-v1"
_COMMON_KEYS = (
    "model_type",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_experts_per_tok",
    "moe_intermediate_size",
)
_MODEL_KEYS = {
    "glm_moe_dsa": (
        "q_lora_rank",
        "kv_lora_rank",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
        "v_head_dim",
        "index_n_heads",
        "index_head_dim",
        "index_topk",
        "indexer_types",
        "mlp_layer_types",
        "intermediate_size",
        "n_shared_experts",
        "n_routed_experts",
    ),
    "deepseek_v41_text": (
        "head_dim",
        "q_lora_rank",
        "o_groups",
        "o_lora_rank",
        "hc_mult",
        "n_shared_experts",
        "n_routed_experts",
        "compress_ratios",
        "kv_source_layer_ids",
        "index_source_layer_ids",
        "index_n_heads",
        "index_head_dim",
        "index_topk",
        "candidate_source_layer_id",
        "candidate_topk_blocks",
        "candidate_block_size",
        "engram_layer_ids",
        "engram_max_ngram_size",
        "engram_n_heads",
        "engram_head_dim",
        "sliding_window",
    ),
    "qwen4_exp_text": (
        "head_dim",
        "num_key_value_heads",
        "layer_types",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
        "num_experts",
        "shared_expert_intermediate_size",
        "hc_count",
        "hc_lowrank",
        "ple_layer_ids",
        "ple_embed_dim",
        "ple_conv_kernel_size",
        "indexer_n_heads",
        "indexer_kv_heads",
        "indexer_head_dim",
        "indexer_compress_ratio",
        "indexer_budget",
        "output_gate_type",
    ),
}
_LOOP_KEYS = (
    "loop_prelude_layers",
    "loop_layers",
    "loop_cycles",
    "loop_coda_layers",
    "loop_swa_window",
)
_MODEL_KEYS["glm_loop_text"] = (
    _MODEL_KEYS["glm_moe_dsa"] + _LOOP_KEYS + ("layer_types",)
)
RUNTIME_KEYS = (
    "gpu",
    "dtype",
    "quantization",
    "quantization_config",
    "kv_cache_dtype",
    "attention_backend",
    "linear_attention_backend",
    "moe_backend",
    "moe_a2a_backend",
)


def model_signature(config: dict[str, Any]) -> str:
    config = _physical_config(config.get("text_config", config))
    model_type = config["model_type"]
    if model_type not in _MODEL_KEYS:
        raise ValueError(f"Unsupported block cost model: {model_type}")
    if config.get("loop_config"):
        raise ValueError("Looped execution needs an explicit execution-slot adapter")
    shape = {key: config[key] for key in _COMMON_KEYS + _MODEL_KEYS[model_type]}
    return hashlib.sha256(
        json.dumps(shape, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _physical_config(config):
    """Normalize raw and runtime-expanded GLM loop configs without mutation."""
    if config["model_type"] != "glm_loop_text":
        return config
    p, length, cycles, coda = (
        _integer(config[key], key, 0 if key in (_LOOP_KEYS[0], _LOOP_KEYS[3]) else 1)
        for key in _LOOP_KEYS[:4]
    )
    physical, effective = p + length + coda, p + cycles * length + coda
    if cycles > 1:
        _integer(config["loop_swa_window"], "loop_swa_window")
        if not coda:
            raise ValueError("Repeated GLM loops require a coda to commit the blend")
    expanded = config.get("loop_physical_num_hidden_layers") is not None
    expected = effective if expanded else physical
    if config["num_hidden_layers"] != expected or (
        expanded and config["loop_physical_num_hidden_layers"] != physical
    ):
        raise ValueError("GLM loop layer count does not match its regions")
    result = {**config, "num_hidden_layers": physical}
    for key in ("indexer_types", "mlp_layer_types", "layer_types"):
        values = config[key]
        if len(values) != expected:
            raise ValueError(f"Invalid per-layer {key}")
        if expanded:
            if key == "indexer_types" and any(
                value != "shared" for value in values[p + length : p + cycles * length]
            ):
                raise ValueError("Later GLM laps must reuse cycle-0 Top-K")
            if key != "indexer_types" and any(
                values[p + lap * length : p + (lap + 1) * length]
                != values[p : p + length]
                for lap in range(1, cycles)
            ):
                raise ValueError(f"Repeated GLM slots must retain their {key}")
            values = values[: p + length] + values[p + cycles * length :]
        result[key] = values
    result.pop("loop_physical_num_hidden_layers", None)
    return result


def _execution_slots(config):
    """Keep checkpoint identity separate from execution and Top-K ownership."""
    if config["model_type"] != "glm_loop_text":
        return [
            {"execution_slot": layer, "checkpoint_layer_id": layer, "lap": 0}
            for layer in range(config["num_hidden_layers"])
        ]
    p, length, cycles, coda = (config[key] for key in _LOOP_KEYS[:4])
    first_coda = p + cycles * length
    slots, source = [], None
    for slot in range(first_coda + coda):
        in_loop = p <= slot < first_coda
        lap = (slot - p) // length if in_loop else 0
        layer = (
            p + (slot - p) % length
            if in_loop
            else slot - (cycles - 1) * length
            if slot >= first_coda
            else slot
        )
        runs_topk = lap == 0 and config["indexer_types"][layer] == "full"
        if lap:
            producer = slots[layer]["index_source_slot"]
        else:
            if runs_topk:
                source = slot
            if source is None:
                raise ValueError(f"Slot {slot} reuses an index before any source")
            producer = source
        region = None
        if cycles > 1:
            if slot == p:
                region = "gate"
            elif in_loop and (slot - p) % length == 0:
                region = "blend_gate"
            elif slot == first_coda:
                region = "blend"
        slots.append(
            {
                "execution_slot": slot,
                "checkpoint_layer_id": layer,
                "lap": lap,
                "runs_topk": runs_topk,
                "index_source_slot": producer,
                "index_source_layer": slots[producer]["checkpoint_layer_id"]
                if producer != slot
                else layer,
                "kv_source_slot": layer if lap else slot,
                "loop_region_path": region,
            }
        )
    return slots


def _integer(value: Any, name: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _divide(value: int, divisor: int, name: str) -> int:
    if value % divisor:
        raise ValueError(f"{name}={value} must be divisible by {divisor}")
    return value // divisor


def _scan_pairs(*, batch: int, prefix: int, new: int, ratio: int = 1) -> int:
    # Sum floor((prefix+i)/ratio), with no loop over query tokens.
    def floor_sum(last: int) -> int:
        quotient, remainder = divmod(last, ratio)
        return ratio * quotient * (quotient - 1) // 2 + quotient * (remainder + 1)

    return batch * (floor_sum(prefix + new) - floor_sum(prefix))


def _moe_parts(c, *, n, tp, ep, moe_tp, experts, shared_width):
    h = c["hidden_size"]
    width = _divide(c["moe_intermediate_size"], moe_tp, "expert intermediate size")
    return {
        "shared_expert": 6 * n * h * shared_width / tp,
        "router": 2 * n * h * experts,
        "routed_experts": 6 * (n * c["num_experts_per_tok"] / ep) * h * width,
    }


def _glm(c, *, layer, n, batch, prefix, new, tp, ep, moe_tp, execution, runs_topk=None):
    h, q, kv = c["hidden_size"], c["q_lora_rank"], c["kv_lora_rank"]
    heads = _divide(c["num_attention_heads"], tp, "attention heads")
    nope, rope, v = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
    shared = (
        c["indexer_types"][layer] == "shared" if runs_topk is None else not runs_topk
    )
    dense = c["mlp_layer_types"][layer] == "dense"
    parts = {
        "attention.qkv": 2 * n * h * (q + kv + rope),
        "attention.q_up": 2 * n * q * heads * (nope + rope),
        "attention.query_absorb": 2 * n * heads * nope * kv,
        "attention.core": 2
        * n
        * execution["attention_heads"]
        * execution["attention_kv_tiles"]
        * (2 * kv + rope),
        "attention.value_expand": 2 * n * heads * kv * v,
        "attention.output": 2 * n * heads * v * h,
    }
    if not shared:
        parts.update(
            {
                "indexer.query": 2 * n * q * c["index_n_heads"] * c["index_head_dim"],
                "indexer.key_weights": 2
                * n
                * h
                * (c["index_head_dim"] + c["index_n_heads"]),
                "indexer.scan": 2
                * _scan_pairs(batch=batch, prefix=prefix, new=new)
                * c["index_n_heads"]
                * c["index_head_dim"],
            }
        )
    if dense:
        parts["dense_ffn.matrices"] = (
            6 * n * h * _divide(c["intermediate_size"], tp, "dense intermediate size")
        )
    else:
        parts.update(
            {
                "moe." + key: value
                for key, value in _moe_parts(
                    c,
                    n=n,
                    tp=tp,
                    ep=ep,
                    moe_tp=moe_tp,
                    experts=c["n_routed_experts"],
                    shared_width=c["moe_intermediate_size"] * c["n_shared_experts"],
                ).items()
            }
        )
    paths = {
        "attention": "all",
        "indexer": "full_scan",
        "moe": "all",
        "dense_ffn": "all",
    }
    metadata = {
        "kind": "dense/full" if dense else "sparse/shared" if shared else "sparse/full",
        "indexer_reuses": shared,
        "topk": c["index_topk"],
        "expected_local_assignments": 0 if dense else n * c["num_experts_per_tok"] / ep,
    }
    return parts, paths, metadata, {}


def _glm_loop(c, *, slot, n, execution, **kwargs):
    parts, paths, metadata, fixed = _glm(
        c,
        layer=slot["checkpoint_layer_id"],
        runs_topk=slot["runs_topk"],
        n=n,
        execution=execution,
        **kwargs,
    )
    if slot["lap"]:
        parts["attention.window_core"] = (
            2
            * n
            * execution["attention_heads"]
            * execution["attention_window_kv_tiles"]
            * (2 * c["kv_lora_rank"] + c["qk_rope_head_dim"])
        )
        paths["attention"] = "prefix_window"
    region = slot["loop_region_path"]
    if region is not None:
        if region != "blend":
            parts["loop_region.gate"] = 2 * n * c["hidden_size"]
        # One ms/token coefficient covers the region entry, including gate/norm/blend.
        paths["loop_region"] = region
        fixed["loop_region"] = n
    metadata["indexer_path"] = "full_scan" if slot["runs_topk"] else "reuse"
    return parts, paths, metadata, fixed


def _dsv(c, *, layer, n, batch, prefix, new, tp, ep, moe_tp, execution):
    h, d, q = c["hidden_size"], c["head_dim"], c["q_lora_rank"]
    heads = _divide(c["num_attention_heads"], tp, "attention heads")
    groups = _divide(c["o_groups"], tp, "output groups")
    group_width = _divide(c["num_attention_heads"], c["o_groups"], "head groups") * d
    ratio = execution["compression_ratios"][layer]
    owns_kv = layer in c["kv_source_layer_ids"]
    runs_index = layer in c["index_source_layer_ids"]
    engram = layer in c["engram_layer_ids"]
    path, pairs = "reuse", 0
    if runs_index:
        if not ratio:
            raise ValueError("A DSV index source must have compressed KV")
        source = c["candidate_source_layer_id"]
        if c["candidate_topk_blocks"] <= 0:
            source = -1
        if 0 <= source < layer:
            path = "candidate_consumer"
            pairs = n * c["candidate_topk_blocks"] * c["candidate_block_size"]
        else:
            path = (
                "candidate_source_full_scan"
                if layer == source
                else "full_compressed_scan"
            )
            pairs = _scan_pairs(batch=batch, prefix=prefix, new=new, ratio=ratio)
    k = execution["attention_kv_tiles"][str(ratio)]
    parts = {
        "attention.qkv": 2 * n * h * (q + d),
        "attention.q_up": 2 * n * q * heads * d,
        "attention.core": 4 * n * execution["attention_heads"] * k * d,
        "attention.output_low_rank": 2 * n * groups * group_width * c["o_lora_rank"],
        "attention.output": 2 * n * groups * c["o_lora_rank"] * h,
        "mhc.mixing": 4 * n * c["hc_mult"] * h * c["hc_mult"] * (c["hc_mult"] + 2),
    }
    parts.update(
        {
            "moe." + key: value
            for key, value in _moe_parts(
                c,
                n=n,
                tp=tp,
                ep=ep,
                moe_tp=moe_tp,
                experts=c["n_routed_experts"],
                shared_width=c["moe_intermediate_size"] * c["n_shared_experts"],
            ).items()
        }
    )
    if runs_index:
        parts.update(
            {
                "indexer.query": 2 * n * q * c["index_n_heads"] * c["index_head_dim"],
                "indexer.head_weights": 2 * n * h * c["index_n_heads"],
                "indexer.scan": 2 * pairs * c["index_n_heads"] * c["index_head_dim"],
            }
        )
    if owns_kv:
        if ratio not in (1, 2):
            raise ValueError("DSV KV sources require compression ratio 1 or 2")
        parts["indexer.key"] = 2 * (n / ratio) * d * c["index_head_dim"]
        parts["kv_compression.projection"] = 2 * n * h * d * (2 if ratio == 2 else 1)
    if engram:
        parts["engram.projection"] = (
            2
            * n
            * (c["engram_max_ngram_size"] - 1)
            * c["engram_n_heads"]
            * c["engram_head_dim"]
            * (c["hc_mult"] + 1)
            * h
        )
    paths = {
        "attention": f"C{ratio}",
        "kv_compression": f"C{ratio}",
        "indexer": path,
        "moe": "all",
        "engram": "all",
        "mhc": "all",
        "norm_residual": "all",
    }
    metadata = {
        "kind": f"C{ratio}/KV-{'source' if owns_kv else 'shared'}/"
        f"index-{'source' if runs_index else 'shared'}/{'Engram' if engram else 'plain'}",
        "compression_ratio": ratio,
        "indexer_path": path,
        "indexer_reuses": not runs_index,
        "owns_kv": owns_kv,
        "topk": c["index_topk"],
        "indexer_query_key_pairs": pairs,
        "expected_local_assignments": n * c["num_experts_per_tok"] / ep,
    }
    return parts, paths, metadata, {"norm_residual": n}


def _qwen(c, *, layer, n, batch, prefix, new, tp, ep, moe_tp, execution):
    h, d = c["hidden_size"], c["head_dim"]
    heads = _divide(c["num_attention_heads"], tp, "attention heads")
    gdn = c["layer_types"][layer] == "linear_attention"
    ple_layers = {x - 1 for x in c["ple_layer_ids"]}
    ple_path = (
        "own"
        if layer in ple_layers
        else "prefetch"
        if layer + 1 in ple_layers
        else "absent"
    )
    parts = {}
    if gdn:
        key = (
            _divide(c["linear_num_key_heads"], tp, "linear key heads")
            * c["linear_key_head_dim"]
        )
        vh = _divide(c["linear_num_value_heads"], tp, "linear value heads")
        value = vh * c["linear_value_head_dim"]
        parts.update(
            {
                "gdn.input": 2 * n * h * (2 * key + 2 * value + 2 * vh),
                "gdn.output": 2 * n * h * value,
                "gdn.conv": 2 * n * (2 * key + value) * c["linear_conv_kernel_dim"],
                "gdn.logical_state_products": 6
                * n
                * vh
                * c["linear_key_head_dim"]
                * c["linear_value_head_dim"],
            }
        )
    else:
        kv_heads = max(1, c["num_key_value_heads"] // tp)
        parts.update(
            {
                "attention.input": 2 * n * h * (2 * heads + 2 * kv_heads) * d,
                "attention.output": 2 * n * h * heads * d,
                "attention.core": 4
                * n
                * execution["attention_heads"]
                * execution["attention_kv_tiles"]
                * d,
                "indexer.projection": 2
                * n
                * h
                * (c["indexer_n_heads"] + c["indexer_kv_heads"])
                * c["indexer_head_dim"],
                "indexer.logical_scan": 2
                * _scan_pairs(
                    batch=batch,
                    prefix=prefix,
                    new=new,
                    ratio=c["indexer_compress_ratio"],
                )
                * c["indexer_n_heads"]
                * c["indexer_head_dim"],
            }
        )
    parts.update(
        {
            "moe." + key: value
            for key, value in _moe_parts(
                c,
                n=n,
                tp=tp,
                ep=ep,
                moe_tp=moe_tp,
                experts=c["num_experts"],
                shared_width=c["shared_expert_intermediate_size"],
            ).items()
        }
    )
    parts["moe.shared_gate"] = 2 * n * h
    hc_hidden = c["hc_count"] * h
    parts["hc.matrices"] = 4 * n * hc_hidden * (2 * c["hc_lowrank"] + c["hc_count"])
    if ple_path == "own":
        parts["ple.projection"] = 2 * n * c["ple_embed_dim"] * (hc_hidden + h)
        parts["ple.conv"] = 2 * n * hc_hidden * c["ple_conv_kernel_size"]
    paths = {m: "all" for m in ("gdn", "attention", "indexer", "moe", "hc")}
    paths["ple"] = ple_path
    metadata = {
        "kind": ("GDN" if gdn else "QSA") + ("+PLE" if ple_path == "own" else ""),
        "ple_path": ple_path,
        "topk": None if gdn else c["indexer_budget"],
        "expected_local_assignments": n * c["num_experts_per_tok"] / ep,
    }
    return parts, paths, metadata, {"ple": n} if ple_path == "prefetch" else {}


def _validate_inputs(*, config, profile, workload, topology, runtime):
    if profile["schema_version"] != 1 or profile["formula_version"] != FORMULA_VERSION:
        raise ValueError("Unsupported block cost profile version")
    if profile["model_signature"] != model_signature(config):
        raise ValueError("Block cost profile model structure mismatch")
    for key, value in (
        ("workload", workload),
        ("topology", topology),
        ("runtime", runtime),
    ):
        if profile[key] != value:
            raise ValueError(
                f"Block cost profile {key} mismatch: expected {profile[key]}, got {value}"
            )
    if set(runtime) != set(RUNTIME_KEYS):
        raise ValueError(f"Runtime must contain exactly {RUNTIME_KEYS}")
    _validate_work_inputs(
        config=config,
        workload=workload,
        topology=topology,
        execution=profile["execution"],
    )


def _validate_work_inputs(*, config, workload, topology, execution):
    if (
        set(workload) != {"batch_size", "cached_tokens", "new_tokens", "mode"}
        or workload["mode"] != "extend"
    ):
        raise ValueError(
            "Workload must specify extend mode, batch_size, cached_tokens, new_tokens"
        )
    _integer(workload["batch_size"], "batch_size")
    _integer(workload["cached_tokens"], "cached_tokens", 0)
    _integer(workload["new_tokens"], "new_tokens")
    if set(topology) != {"attention_tp", "expert_ep", "expert_tp"}:
        raise ValueError("Topology must specify attention_tp, expert_ep, expert_tp")
    for key, value in topology.items():
        _integer(value, key)
    tp, ep = topology["attention_tp"], topology["expert_ep"]
    _divide(config["num_attention_heads"], tp, "attention heads")
    experts = (
        config["num_experts"]
        if config["model_type"] == "qwen4_exp_text"
        else config["n_routed_experts"]
    )
    _divide(experts, ep, "experts")
    _integer(execution["attention_heads"], "execution attention_heads")
    if config["model_type"] == "deepseek_v41_text":
        ratios = execution["compression_ratios"]
        if len(ratios) != config["num_hidden_layers"] or any(
            type(x) is not int or x not in (0, 1, 2) for x in ratios
        ):
            raise ValueError(
                "Expected one DSV decoder compression ratio (0/1/2) per layer"
            )
        for ratio in set(ratios):
            _integer(execution["attention_kv_tiles"][str(ratio)], "attention_kv_tiles")
    else:
        _integer(execution["attention_kv_tiles"], "attention_kv_tiles")
    if config["model_type"] in ("glm_moe_dsa", "glm_loop_text"):
        for key, allowed in (
            ("indexer_types", {"full", "shared"}),
            ("mlp_layer_types", {"dense", "sparse"}),
        ):
            if (
                len(config[key]) != config["num_hidden_layers"]
                or not set(config[key]) <= allowed
            ):
                raise ValueError(f"Invalid per-layer {key}")
    if config["model_type"] == "glm_loop_text" and config["loop_cycles"] > 1:
        _integer(execution["attention_window_kv_tiles"], "attention_window_kv_tiles")
    if config["model_type"] == "glm_loop_text" and set(config["layer_types"]) != {
        "indexed_attention"
    }:
        raise ValueError("GLM loop adapter requires indexed attention at every layer")
    if config["model_type"] == "qwen4_exp_text":
        if len(config["layer_types"]) != config["num_hidden_layers"] or not set(
            config["layer_types"]
        ) <= {"linear_attention", "full_attention"}:
            raise ValueError("Invalid Qwen layer_types")
        if config["output_gate_type"] != "sigmoid":
            raise ValueError("Qwen adapter requires sigmoid output gate")
        kv_heads = config["num_key_value_heads"]
        _divide(max(kv_heads, tp), min(kv_heads, tp), "KV replication topology")


def _module_costs(*, parts, paths, fixed, coefficients):
    flops = {}
    for term, value in parts.items():
        module = term.split(".")[0]
        flops[module] = flops.get(module, 0) + value / 1e9
    modules = {}
    for module in sorted(flops.keys() | fixed.keys()):
        key = (module, paths[module])
        if key not in coefficients:
            raise ValueError(f"Missing block cost coefficient for {key}")
        coefficient = coefficients[key]
        unit = "ms/token" if module in fixed else "ms/GFLOP"
        if coefficient["unit"] != unit:
            raise ValueError(f"Coefficient {key} requires {unit}")
        gflops = flops.get(module, 0)
        modules[module] = {
            "path": paths[module],
            "gflops": gflops,
            "predicted_ms": coefficient["coefficient"] * fixed.get(module, gflops),
        }
    return modules


def _block_work(*, config, workload, topology, execution):
    looped = config["model_type"] == "glm_loop_text"
    adapter = {
        "glm_moe_dsa": _glm,
        "glm_loop_text": _glm_loop,
        "deepseek_v41_text": _dsv,
        "qwen4_exp_text": _qwen,
    }[config["model_type"]]
    batch, prefix, new = (
        workload["batch_size"],
        workload["cached_tokens"],
        workload["new_tokens"],
    )
    n = batch * new
    index_source, kv_source = None, None
    for slot in _execution_slots(config):
        layer = slot["checkpoint_layer_id"]
        parts, paths, metadata, fixed = adapter(
            config,
            **({"slot": slot} if looped else {"layer": layer}),
            n=n,
            batch=batch,
            prefix=prefix,
            new=new,
            tp=topology["attention_tp"],
            ep=topology["expert_ep"],
            moe_tp=topology["expert_tp"],
            execution=execution,
        )
        if not looped and "indexer_reuses" in metadata:
            if not metadata["indexer_reuses"]:
                index_source = layer
            elif index_source is None and metadata.get("compression_ratio", 1):
                raise ValueError(f"Layer {layer} reuses an index before any source")
            metadata["index_source_layer"] = index_source
        if "owns_kv" in metadata:
            if metadata["owns_kv"]:
                kv_source = layer
            elif kv_source is None and metadata["compression_ratio"]:
                raise ValueError(
                    f"Layer {layer} reuses compressed KV before any source"
                )
            metadata["kv_source_layer"] = kv_source
        yield {**metadata, **slot}, parts, paths, fixed


def estimate_block_work(
    *,
    config: dict[str, Any],
    workload: dict[str, Any],
    topology: dict[str, int],
    execution: dict[str, Any],
) -> dict[str, Any]:
    """Export per-slot main work without calibration or predicted timings.

    FLOPs are per rank and per target microbatch. Fixed-shape auxiliary work is
    expressed as token counts, not assigned a fictitious FLOP or time cost.
    """
    config = _physical_config(config.get("text_config", config))
    signature = model_signature(config)
    _validate_work_inputs(
        config=config, workload=workload, topology=topology, execution=execution
    )
    layers = []
    for metadata, parts, paths, fixed in _block_work(
        config=config, workload=workload, topology=topology, execution=execution
    ):
        terms = {term: value / 1e9 for term, value in parts.items()}
        active_modules = {term.split(".")[0] for term in terms} | fixed.keys()
        layers.append(
            {
                **metadata,
                "flops_terms": terms,
                "block_gflops": math.fsum(terms.values()),
                "module_paths": {
                    module: paths[module] for module in sorted(active_modules)
                },
                "fixed_tokens": fixed,
            }
        )
    return {
        "schema_version": 1,
        "formula_version": FORMULA_VERSION,
        "model_signature": signature,
        "model_type": config["model_type"],
        "workload": workload,
        "topology": topology,
        "execution": execution,
        "scope": "per-rank main-work proxy; not calibrated time",
        "layers": layers,
    }


def estimate_block_costs(
    *,
    config: dict[str, Any],
    profile: dict[str, Any],
    workload: dict[str, Any],
    topology: dict[str, int],
    runtime: dict[str, Any],
) -> dict[str, Any]:
    """Return full decoder costs in execution order; never choose a PP split."""
    config = _physical_config(config.get("text_config", config))
    _validate_inputs(
        config=config,
        profile=profile,
        workload=workload,
        topology=topology,
        runtime=runtime,
    )
    coefficients = {}
    for item in profile["coefficients"]:
        key = (item["module"], item["path"])
        value = item["coefficient"]
        if (
            key in coefficients
            or type(value) not in (float, int)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"Invalid or duplicate coefficient: {key}")
        if item["unit"] not in ("ms/GFLOP", "ms/token"):
            raise ValueError(f"Invalid coefficient unit: {item['unit']}")
        coefficients[key] = item
    layers = []
    for metadata, parts, paths, fixed in _block_work(
        config=config,
        workload=workload,
        topology=topology,
        execution=profile["execution"],
    ):
        modules = _module_costs(
            parts=parts, paths=paths, fixed=fixed, coefficients=coefficients
        )
        total_ms = math.fsum(m["predicted_ms"] for m in modules.values())
        if not math.isfinite(total_ms) or total_ms <= 0:
            raise ValueError(
                f"Invalid predicted cost at slot {metadata['execution_slot']}"
            )
        layers.append(
            {
                **metadata,
                "modules": modules,
                "flops_terms": {term: value / 1e9 for term, value in parts.items()},
                "block_gflops": math.fsum(m["gflops"] for m in modules.values()),
                "predicted_ms": total_ms,
            }
        )
    costs = [layer["predicted_ms"] for layer in layers]
    total = math.fsum(costs)
    for layer in layers:
        layer["normalized_cost"] = layer["predicted_ms"] * len(layers) / total
    return {
        "schema_version": 1,
        "formula_version": FORMULA_VERSION,
        "model_signature": profile["model_signature"],
        "model_type": config["model_type"],
        "workload": workload,
        "topology": topology,
        "runtime": runtime,
        "execution": profile["execution"],
        "calibration": profile["calibration"],
        "scope": "per-rank noncollective module activity proxy; not wall time",
        "limitations": [
            "Uniform local MoE assignments; routing imbalance and expert padding excluded",
            "FLOPs are main-work proxies; auxiliary work is absorbed by module coefficients",
            "Communication, stage endpoints, KV/state memory and PP throughput not estimated",
            "Calibration is valid only for the declared workload, topology and runtime",
            "GLM loop timings require loop-specific calibration; RFC FLOP/token is a separate reference"
            if config["model_type"] == "glm_loop_text"
            else "No looped execution; execution_slot equals checkpoint_layer_id",
        ],
        "costs_ms": costs,
        "normalized_costs": [layer["normalized_cost"] for layer in layers],
        "layers": layers,
    }


def write_cost_table(*, table: dict[str, Any], path: str) -> None:
    Path(path).write_text(json.dumps(table, indent=2, allow_nan=False) + "\n")


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument(
        "--runtime", required=True, help="JSON file with actual runtime metadata"
    )
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--cached-tokens", type=int, required=True)
    parser.add_argument("--new-tokens", type=int, required=True)
    parser.add_argument("--attention-tp", type=int, required=True)
    parser.add_argument("--expert-ep", type=int, required=True)
    parser.add_argument("--expert-tp", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    table = estimate_block_costs(
        config=json.loads(Path(args.config).read_text()),
        profile=json.loads(Path(args.profile).read_text()),
        runtime=json.loads(Path(args.runtime).read_text()),
        workload={
            "mode": "extend",
            "batch_size": args.batch_size,
            "cached_tokens": args.cached_tokens,
            "new_tokens": args.new_tokens,
        },
        topology={
            "attention_tp": args.attention_tp,
            "expert_ep": args.expert_ep,
            "expert_tp": args.expert_tp,
        },
    )
    write_cost_table(table=table, path=args.output)


if __name__ == "__main__":
    _main()

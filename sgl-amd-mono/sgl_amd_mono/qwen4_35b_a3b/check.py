# SPDX-License-Identifier: Apache-2.0
"""SGLANG_AMD_MONO_CHECK=1: at build, the weights the launches read of three layers
against the checkpoint's bytes (``weights``); then (eager steps only) every routed
verify step also runs SGLang's own forward of the step first, on the caches as they
were, and the launches' outputs are checked against it: the logits and the hidden
states (the residual streams after the last layer, which the MTP draft reads), each
against its ``spec.NUMERICS`` bound, on the worst row. Every check is logged; a miss
is logged as a violation.

The 11 launches run the whole model, so the check covers the step, not a layer.
Both forwards write the same cache rows (the draft tokens' KV, index keys and
verify scratch) from the same committed state, and the launches write them last,
so the step leaves the caches as an unchecked step would."""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# The SGLang names this module reads, by file under the sglang package (``f(p)``: a
# parameter, ``"x"``: a string literal); test/unit/test_contract.py pins them.
SGLANG_READS = {
    "srt/runtime_context.py": ("get_server_args",),
    "srt/arg_groups/fields/*.py": ("model_path", "revision"),
    "srt/layers/logits_processor.py": ("next_token_logits", "hidden_states"),
    "srt/model_executor/forward_batch_info.py": (
        "positions",
        "batch_size",
        "req_pool_indices",
    ),
    "srt/model_executor/forward_context.py": (
        "get_req_to_token_pool",
        "get_token_to_kv_pool",
    ),
    "srt/mem_cache/memory_pool.py": ("get_mamba_indices", "conv", "temporal"),
}


def _committed_state(kinds: list[str], forward_batch) -> list[tuple]:
    """The committed recurrent state the launches read: SGLang's verify conv update
    rolls the draft tokens into the GDN (and PLE short-conv) state in place."""
    from sglang.srt.model_executor.forward_context import (
        get_req_to_token_pool,
        get_token_to_kv_pool,
    )

    from sgl_amd_mono.qwen4_35b_a3b.gfx950.runner import gdn_cache, ple_states

    rtp, kvp = get_req_to_token_pool(), get_token_to_kv_pool()
    slots = rtp.get_mamba_indices(forward_batch.req_pool_indices).long()
    saved = []
    for layer_id, kind in enumerate(kinds):
        if kind != "gdn":
            continue
        cache = gdn_cache(kvp, layer_id)
        for t in (cache.conv[0], cache.temporal):
            saved.append((t, slots, t[slots].clone()))
    ple = ple_states(kvp, 1)[0]
    saved.append((ple, None, ple.clone()))
    return saved


def reference(lm, input_ids, positions, forward_batch, kinds: list[str]) -> dict:
    """SGLang's forward of the step: its logits and hidden states. The committed
    state it advances is restored, so the launches read the state as it was."""
    saved = _committed_state(kinds, forward_batch)
    out = type(lm).forward(lm, input_ids, positions, forward_batch)
    for t, idx, v in saved:
        if idx is None:
            t.copy_(v)
        else:
            t[idx] = v
    return {
        "logits": out.next_token_logits.clone(),
        "hidden": out.hidden_states.clone(),
    }


def _metrics(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    """The worst row's cosine and relative difference."""
    a, b = a.float().flatten(1), b.float().flatten(1)
    rel = (a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-30)
    return {
        "cosine": F.cosine_similarity(a, b, dim=1).min().item(),
        "rel": rel.max().item(),
        "max_abs": (a - b).abs().max().item(),
    }


def compare(ref: dict, out, forward_batch) -> None:
    from sgl_amd_mono.qwen4_35b_a3b.spec import NUMERICS

    got = {"logits": out.next_token_logits, "hidden": out.hidden_states}
    values = {
        f"verify.{name}.{metric}": v
        for name in ("logits", "hidden")
        for metric, v in _metrics(got[name], ref[name]).items()
    }
    pos = forward_batch.positions
    pos = pos[0] if pos.dim() == 2 else pos
    logger.info(
        "monokernel check step (%d requests, positions %d..%d): %s",
        int(forward_batch.batch_size),
        pos.min().item(),
        pos.max().item(),
        " ".join(f"{k}={v:.6g}" for k, v in values.items()),
    )
    for name, bound in NUMERICS.bounds.items():
        v = values.get(name)
        if v is None:
            continue
        ok = v >= bound if name.endswith(".cosine") else v <= bound
        if not ok:
            logger.error("monokernel check violation: %s = %.6g, bound %g", name, v, bound)  # fmt: skip


# ---------------------------------------------------------------- weights
# the checkpoint's names: the text model's prefix, and the tensors each projection
# the kernel reads merges (kernel name -> checkpoint names in the layer)
PREFIX = "model.language_model."
CHECKED_LAYERS = {0: "gdn", 1: "gdn", 3: "qsa"}  # a GDN, the PLE and a QSA layer
SHARED_EXPERT = 256  # fused after the 256 routed experts
CHECKED_EXPERTS = (0, 127, 255, SHARED_EXPERT)
# keyed by layer kind: both kinds name their output projection "out"
PROJ_SOURCES = {
    "gdn": {
        "ip": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
        "out": ("linear_attn.out_proj",),
        "ba": ("linear_attn.in_proj_b", "linear_attn.in_proj_a"),
    },
    "qsa": {
        "qp": (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.indexer.index_qk_proj",
        ),
        "out": ("self_attn.o_proj",),
    },
}
# the routed experts' fused [E, 2 I, H] / [E, H, I] tensors; the shared expert's own
ROUTED = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")
SHARED = tuple(f"mlp.shared_expert.{w}_proj.weight" for w in ("gate", "up", "down"))


def _checkpoint_dir() -> str:
    """The served checkpoint's directory: only its safetensors are read, so a
    partial HF cache resolves."""
    import os

    from sglang.srt.runtime_context import get_server_args

    args = get_server_args()
    path = args.model_path
    if not os.path.isdir(path):
        from huggingface_hub import snapshot_download

        path = snapshot_download(
            path,
            revision=args.revision,
            local_files_only=True,
            allow_patterns=["*.safetensors", "*.safetensors.index.json"],
        )
    return path


def _load(path: str, names: list, device) -> dict:
    """Checkpoint tensors by name; a (name, i) entry loads row i of the tensor."""
    import json
    import os

    from safetensors import safe_open

    with open(os.path.join(path, "model.safetensors.index.json")) as f:
        index = json.load(f)["weight_map"]
    by_file: dict = {}
    for n in names:
        by_file.setdefault(index[n if isinstance(n, str) else n[0]], []).append(n)
    out = {}
    for fname, ns in by_file.items():
        with safe_open(os.path.join(path, fname), "pt", device="cpu") as f:
            for n in ns:
                t = f.get_tensor(n) if isinstance(n, str) else f.get_slice(n[0])[n[1]]
                out[n] = t.to(device)
    return out


def _proj_reads(kind: str, v: dict) -> dict:
    """The projections the launches read, as row-major [N, K]: the packed copies
    unpacked, in_proj_ba in place."""
    from sgl_amd_mono.qwen4_35b_a3b.gfx950 import layout as LY
    from sgl_amd_mono.qwen4_35b_a3b.gfx950.config import GDN_QKVZ, GDN_VAL_DIM, HIDDEN
    from sgl_amd_mono.qwen4_35b_a3b.gfx950.packing import unpack_bf16

    out = {"out": unpack_bf16(v["out"], HIDDEN, GDN_VAL_DIM)}
    if kind == "gdn":
        out["ip"] = unpack_bf16(v["ip"], GDN_QKVZ, HIDDEN)
        out["ba"] = v["ba"]
    else:
        out["qp"] = unpack_bf16(v["qp"], LY.QP_ROWS, HIDDEN)
    return out


def weights(model, kinds: list[str], layer_views: dict) -> None:
    """Check mode, at build: the tensors the launches read of layers 0, 1 and 3
    (SGLang's params, the packed projections of ``layer_views`` (the runner's) and
    SGLang's AITER-shuffled experts, unpacked) against the checkpoint's bytes. A
    layout SGLang changed would not fault, it would produce plausible garbage."""
    from sgl_amd_mono.qwen4_35b_a3b.gfx950 import packing
    from sgl_amd_mono.qwen4_35b_a3b.gfx950 import weights as views

    path, layers = _checkpoint_dir(), model.model.layers
    for i, kind in CHECKED_LAYERS.items():
        assert kinds[i] == kind, (i, kinds[i])
        layer, p = layers[i], f"{PREFIX}layers.{i}."
        small = views.checkpoint_dict(layer, kind, layer.ple is not None)
        proj = _proj_reads(kind, layer_views[i])
        names = [p + k for k in small]
        names += [f"{p}{x}.weight" for k in proj for x in PROJ_SOURCES[kind][k]]
        names += [p + n for n in SHARED]
        names += [(p + n, e) for n in ROUTED for e in CHECKED_EXPERTS if e != SHARED_EXPERT]  # fmt: skip
        ref = _load(path, names, layer.mlp.experts.w13_weight.device)
        bad = [
            k
            for k, t in small.items()
            if not torch.equal(t.float().reshape(-1), ref[p + k].float().reshape(-1))
        ]
        for k, got in proj.items():
            want = torch.cat([ref[f"{p}{x}.weight"] for x in PROJ_SOURCES[kind][k]])
            if not torch.equal(got, want):
                bad.append(k)
        moe = views.moe_params(layer.mlp.experts)
        for e in CHECKED_EXPERTS:
            got = packing.unshuffle_moe_expert(moe, e)
            if e == SHARED_EXPERT:
                gate, up, down = (ref[p + n] for n in SHARED)
                want = (torch.cat([gate, up]), down)
            else:
                want = tuple(ref[(p + n, e)] for n in ROUTED)
            bad += [f"expert {e} {n}" for n, g, r in zip(("gate_up", "down"), got, want) if not torch.equal(g, r)]  # fmt: skip
        del ref, proj
        if bad:
            logger.error(
                "monokernel check violation: layer %d reads tensors that differ from "
                "the checkpoint: %s",
                i,
                ", ".join(bad),
            )
        else:
            logger.info(
                "monokernel check weights layer %d: %d tensors, %d projections and "
                "%d experts equal the checkpoint",
                i,
                len(small),
                len(PROJ_SOURCES[kind]),
                len(CHECKED_EXPERTS),
            )

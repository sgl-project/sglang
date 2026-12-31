# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KV layout of one SGLang GPU process (a prefill pipeline stage or a decode rank), read from its pools at start.

Latent pools keep one buffer per layer; MHA descriptions supply separate K/V buffers and actual model layer IDs.
Full-attention and window sub-pools have independent page spaces, recorded in ``groups``; the rank's grouped page
ownership must be implemented before a window layout joins the service. For each group, page ``p`` of a buffer is
its ``slot_bytes`` bytes at ``base + p * slot_bytes``, the same page id in every
buffer of the process (atrium's slot). A buffer's ``key`` names the same data in every process that holds it: a
pipeline stage holds its layers' buffers, a decode rank all of them, and the service compares them key by key
(hello ``kv_bufs``)."""
import dataclasses
import hashlib
import json
from typing import Dict, List, Optional

from .settings import LayoutSettings

__all__ = ["PoolGroup", "PoolSpan", "SglKvLayout", "layout_from_pools", "pool_spans"]


@dataclasses.dataclass(frozen=True)
class PoolSpan:
    """One KV buffer of this process: slot (= page id) ``p`` is the ``slot_bytes`` bytes at ``base + p * slot_bytes``.
    ``key`` names the same data in every process that holds it; ``layer`` is the model layer whose forward reads it."""

    key: str
    layer: int
    base: int
    slot_bytes: int
    num_slots: int
    lg: int = 0
    role: str = ""


@dataclasses.dataclass(frozen=True)
class PoolGroup:
    """Content geometry for identity, and physical page tokens, local heads and role rows for the block document."""

    lg: int
    kind: str
    spans: tuple
    geometry: dict
    tpb: int = 0
    head_num: int = 0
    row_bytes: tuple = ()

    @property
    def page_bytes(self) -> int:
        return sum(span.slot_bytes for span in self.spans)

    @property
    def num_pages(self) -> int:
        return min(span.num_slots for span in self.spans)


@dataclasses.dataclass
class SglKvLayout:
    model: str
    tpb: int  # tokens per page (= SGLang page_size = atrium's block)
    kv_format: str
    stage: int
    nstages: int
    start_layer: int
    layer_num: int
    spans: List[PoolSpan]
    draft: bool = False
    groups: list[PoolGroup] = dataclasses.field(default_factory=list)

    @property
    def bufs(self) -> List[PoolSpan]:  # (what SglMover reads)
        return self.spans

    @property
    def page_bytes(self) -> int:
        """This process's bytes of one page (all its buffers): a pipeline stage's part of the block. With a window
        group it spans both groups' pages (a context member's flat arena block); a group's own is ``groups[i]``."""
        return int(sum(s.slot_bytes for s in self.spans))

    @property
    def num_pages(self) -> int:
        return int(min(s.num_slots for s in self.spans))

    def kv_bufs(self) -> Dict[str, int]:
        """The hello's ``kv_bufs``: {buffer key: bytes per page}, in this process's order (the full-attention
        group's keys first)."""
        return {s.key: int(s.slot_bytes) for s in self.spans}

    def fingerprint(self) -> str:
        """What every process of one deployment shares (pipeline stages hold different buffers: ``kv_bufs`` carries
        those, and the service compares them key by key)."""
        d = dict(model=self.model, tpb=int(self.tpb), fmt=self.kv_format)
        if self.groups:
            d["groups"] = [dict(lg=g.lg, kind=g.kind, **g.geometry) for g in self.groups]
        return hashlib.blake2b(json.dumps(d, sort_keys=True).encode(), digest_size=8).hexdigest()


def _mha_group(pool, lg: int, kind: str, prefix: str = "", layer=None, total_heads=None) -> PoolGroup:
    """The engine's MHA description supplies global layers, head geometry and buffer order."""
    info, = pool.get_device_pool_infos()
    desc = info.buffer_info
    layout = desc.buffers.layout.value
    if layout != "nhd":
        raise ValueError(f"external KV pages require NHD, got {layout}")
    if desc.scales is not None:
        raise ValueError("external KV pages do not support separate scale buffers")
    ptrs, lengths, items = pool.get_contiguous_buf_infos()
    order = [(part, int(model_layer)) for part in ("k", "v") for model_layer in info.layer_ids]
    if len(ptrs) != len(order) or len(lengths) != len(order) or len(items) != len(order):
        raise ValueError("MHA registration buffers disagree with their layer description")
    spans = tuple(PoolSpan(f"{prefix}{kind}.{part}.{model_layer}", model_layer if layer is None else layer,
                           int(ptr), int(item), int(length) // int(item), lg, part.upper())
                  for (part, model_layer), ptr, length, item in zip(order, ptrs, lengths, items))
    dtype = str(pool.dtype).removeprefix("torch.")
    dtype = {"float8_e4m3fn": "fp8_e4m3", "float8_e5m2": "fp8_e5m2"}.get(dtype, dtype)
    geometry = {"dtype": dtype, "heads": int(total_heads) if total_heads is not None else None,
                "key_dim": int(desc.head_dim), "value_dim": int(desc.v_head_dim),
                "layers": sorted(map(int, info.layer_ids))}
    rows = (int(desc.head_dim) * int(pool.k_buffer[0].element_size()),
            int(desc.v_head_dim) * int(pool.v_buffer[0].element_size()))
    return PoolGroup(lg, kind, spans, geometry, int(desc.page_size), int(desc.head_num), rows)


def _mha(pool) -> bool:
    return getattr(pool, "k_buffer", None) is not None and getattr(pool, "v_buffer", None) is not None


def pool_spans(kv, prefix: str = "", layer: Optional[int] = None) -> List[PoolSpan]:
    """Spans of one SGLang KV pool: a buffer per layer (``kv.<layer>``) and, for a DSA pool, its indexer keys
    (``ix.<layer>``, same page ids; layers without an indexer have none). ``layer`` overrides the layer tag (draft).
    State buffers count when they are indexed by KV page, i.e. have at least the KV buffers' pages (a per-request
    state, Mamba's, has one slot per request and is not part of a page)."""
    if _mha(kv):
        return list(_mha_group(kv, 0, "kv", prefix, layer).spans)
    sl = int(getattr(kv, "start_layer", 0) or 0)
    out = []
    ptrs, lens, items = kv.get_contiguous_buf_infos()
    for i, (p, n, it) in enumerate(zip(ptrs, lens, items)):
        if it:
            out.append(PoolSpan(f"{prefix}kv.{sl + i}", sl + i if layer is None else layer, int(p), int(it),
                                int(n) // int(it)))
    if out and hasattr(kv, "get_state_buf_infos"):
        pages = min(s.num_slots for s in out)
        ptrs, lens, items = kv.get_state_buf_infos()
        for i, (p, n, it) in enumerate(zip(ptrs, lens, items)):
            if it and int(n) // int(it) >= pages:
                out.append(PoolSpan(f"{prefix}ix.{sl + i}", sl + i if layer is None else layer, int(p), int(it),
                                    int(n) // int(it)))
    return out


def _total_heads(model_config, *, window=False) -> int:
    if model_config is None:
        raise ValueError("MHA layouts require the model's total KV head count")
    return int(model_config.get_swa_num_kv_heads(1) if window else model_config.get_total_num_kv_heads())


def layout_from_pools(kv, draft_kv, *, model: str, tpb: int, stage: int, nstages: int,
                      model_config=None) -> SglKvLayout:
    """The layout of a process from its target pool and (decode rank, last prefill stage) its draft pool. The draft's
    one layer is read after the target's last layer: its buffers carry that layer's tag (they land with it).
    ``ATRIUM_SGL_KV_FORMAT``: a format label (default: MHA encoding, else ``row<bytes per token>``)."""
    sl, n = int(getattr(kv, "start_layer", 0) or 0), int(kv.layer_num)
    groups = []
    if hasattr(kv, "swa_kv_pool") and hasattr(kv, "full_kv_pool"):
        if not (_mha(kv.full_kv_pool) and _mha(kv.swa_kv_pool)):
            raise ValueError("grouped KV descriptions require MHA buffer providers")
        groups = [_mha_group(kv.full_kv_pool, 0, "kv", total_heads=_total_heads(model_config)),
                  _mha_group(kv.swa_kv_pool, 1, "swa", total_heads=_total_heads(model_config, window=True))]
    elif _mha(kv):
        groups = [_mha_group(kv, 0, "kv", total_heads=_total_heads(model_config))]
    spans = [span for group in groups for span in group.spans] if groups else pool_spans(kv)
    if draft_kv is not None:
        spans += pool_spans(draft_kv, "draft.", sl + n - 1)
    if not spans:
        raise ValueError("atrium: the KV pool reports no buffers")
    row = spans[0].slot_bytes // int(tpb)
    fmt = LayoutSettings.read("kv_format") or (groups[0].geometry["dtype"] if groups else f"row{row}")
    return SglKvLayout(model, int(tpb), fmt, int(stage), int(nstages), sl, n, spans, draft_kv is not None, groups)

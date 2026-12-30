# SPDX-License-Identifier: Apache-2.0
"""Radix prefix-state cache (KV + GatedDeltaNet recurrent/conv) for MAGI-2 Qwen3.5."""

from __future__ import annotations

import hashlib
import os
import threading
import time
import types
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any

import msgspec
import torch
import torch.nn.functional as F
from PIL import Image
from transformers.cache_utils import DynamicCache

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.cache.conditioning import conditioning_weights_epoch
from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_text import (
    _get_fla_sentinel_args,
    _gpu_qwen_fast_gdn_enabled,
    _text_fast_gdn_allowed,
    triton_causal_conv1d_k4_silu,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

try:
    from sglang.kernels.ops.attention.fla.chunk import (
        chunk_gated_delta_rule as _sgl_chunk_gated_delta_rule,
    )
except ImportError:  # pragma: no cover
    _sgl_chunk_gated_delta_rule = None

_DIGEST_CHUNK_BYTES = 1024 * 1024
# Single-pass aligned capture shares prefix states from >=25% matched tokens.
_DEFAULT_MIN_REUSE_RATIO = 0.25
# Padded-query causal SDPA avoids giant 4D mask materialization and keeps FlashAttention
# active on medium-to-large suffixes while small suffixes stay on masked SDPA.
_PADDED_CAUSAL_REUSE_THRESHOLD = 0.80
_PADDED_CAUSAL_MIN_SUFFIX = 2048
# Auto host RAM cap: 4 GiB fits 20-image (~3.7 GiB) and 2-video+4-image (~2.0 GiB) paths.
_DEFAULT_AUTO_MAX_BYTES = 4096 * 1024 * 1024
_CHUNK_ALIGN = 64
_MAX_KV_SEGMENTS = 4
_DIRECT_COPY_SLACK_TOKENS = 256

# Segmented KV layout: tuple of (cpu_tensor [B, H, T_seg, D], usable_len).
KVSegments = tuple[tuple[torch.Tensor, int], ...]


def prefix_cache_policy() -> str:
    raw = (envs.SGLANG_MAGI2_QWEN_PREFIX_POLICY or "aligned").strip().lower()
    if raw in ("", "aligned"):
        return "aligned"
    if raw == "canonical":
        return "canonical"
    raise ValueError(
        f"Invalid SGLANG_MAGI2_QWEN_PREFIX_POLICY={raw!r}: "
        "expected 'aligned' or 'canonical'"
    )


def _tensor_nbytes(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


def _auto_host_budget_bytes(server_args: ServerArgs) -> int:
    explicit_mb = envs.SGLANG_MAGI2_QWEN_PREFIX_CACHE_MAX_MB
    if explicit_mb is not None:
        return max(0, int(float(explicit_mb) * 1024 * 1024))
    cond_bytes = max(
        0, int(float(server_args.conditioning_cache_max_size_mb) * 1024 * 1024)
    )
    if cond_bytes == 0:
        return 0
    auto_cap = max(_DEFAULT_AUTO_MAX_BYTES, cond_bytes)
    try:
        total_ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        if total_ram > 0:
            auto_cap = min(auto_cap, max(cond_bytes, total_ram // 16))
    except (AttributeError, OSError, ValueError):
        pass
    return auto_cap


def _copy_kv_prefix_to_cpu(src_dev: torch.Tensor, max_len: int) -> KVSegments:
    """Copy [B, H, :max_len, D] to pageable CPU memory with 1 contiguous D2H when close."""
    bsz, num_heads, seq_len, head_dim = src_dev.shape
    cap = min(int(max_len), int(seq_len))
    with torch.inference_mode(False), torch.no_grad():
        if src_dev.is_contiguous() and (seq_len - cap) <= _DIRECT_COPY_SLACK_TOKENS:
            dst = src_dev.detach().to("cpu", copy=True)
            return ((dst, cap),)
        dst = torch.empty((bsz, num_heads, cap, head_dim), dtype=src_dev.dtype)
        src_det = src_dev.detach()
        for h in range(num_heads):
            dst[:, h].copy_(src_det[:, h, :cap])
    return ((dst, cap),)


def _slice_kv_segments(segs: KVSegments, length: int) -> KVSegments:
    """Logically truncate immutable KV segments to ``length`` tokens with zero copy."""
    out: list[tuple[torch.Tensor, int]] = []
    rem = int(length)
    for seg_t, seg_len in segs:
        if rem <= 0:
            break
        take = min(rem, seg_len)
        out.append((seg_t, take))
        rem -= take
    return tuple(out)


def _flatten_kv_segments_cpu(segs: KVSegments) -> KVSegments:
    total = sum(seg_len for _, seg_len in segs)
    t0 = segs[0][0]
    bsz, num_heads, _, head_dim = t0.shape
    dst = torch.empty((bsz, num_heads, total, head_dim), dtype=t0.dtype)
    pos = 0
    for seg_t, seg_len in segs:
        dst[:, :, pos : pos + seg_len].copy_(seg_t[:, :, :seg_len])
        pos += seg_len
    return ((dst, total),)


def _extend_kv_segments_cpu(
    prefix_segs: KVSegments,
    prefix_len: int,
    suffix_dev: torch.Tensor,
    total_cap_len: int,
) -> KVSegments:
    """Zero-copy extend cached prefix KV segments with only the newly computed suffix."""
    base = _slice_kv_segments(prefix_segs, prefix_len)
    suffix_cap = min(int(total_cap_len) - int(prefix_len), int(suffix_dev.shape[2]))
    if suffix_cap <= 0:
        return base
    new_segs = base + _copy_kv_prefix_to_cpu(suffix_dev, suffix_cap)
    if len(new_segs) > _MAX_KV_SEGMENTS:
        return _flatten_kv_segments_cpu(new_segs)
    return new_segs


def _restore_kv_segments_and_append_gpu(
    prefix_segs: KVSegments, boundary: int, suffix_dev: torch.Tensor
) -> torch.Tensor:
    """Materialize one layer's [B, H, boundary + S, D] directly on GPU (no cat temp)."""
    bsz, num_heads, suf_len, head_dim = suffix_dev.shape
    device = suffix_dev.device
    with torch.inference_mode(False), torch.no_grad():
        full = torch.empty(
            (bsz, num_heads, int(boundary) + int(suf_len), head_dim),
            dtype=suffix_dev.dtype,
            device=device,
        )
        pos = 0
        rem = int(boundary)
        for seg_t, seg_len in prefix_segs:
            if rem <= 0:
                break
            take = min(rem, seg_len)
            if take == int(seg_t.shape[2]) and seg_t.is_contiguous():
                full[:, :, pos : pos + take].copy_(seg_t)
            else:
                for h in range(num_heads):
                    full[:, h, pos : pos + take].copy_(seg_t[:, h, :take])
            pos += take
            rem -= take
        full[:, :, boundary:].copy_(suffix_dev)
    return full


def _kv_segments_unique_tensors(
    kv_by_layer: dict[int, tuple[KVSegments, KVSegments]],
) -> dict[int, int]:
    out: dict[int, int] = {}
    for k_segs, v_segs in kv_by_layer.values():
        for seg_t, _ in k_segs:
            out[id(seg_t)] = _tensor_nbytes(seg_t)
        for seg_t, _ in v_segs:
            out[id(seg_t)] = _tensor_nbytes(seg_t)
    return out


def _gdn_boundary_unique_tensors(
    layers: dict[int, tuple[torch.Tensor, torch.Tensor]],
) -> dict[int, int]:
    out: dict[int, int] = {}
    for rec, conv in layers.values():
        out[id(rec)] = _tensor_nbytes(rec)
        out[id(conv)] = _tensor_nbytes(conv)
    return out


class _PrefixPathEntry(msgspec.Struct):
    namespace_key: tuple
    slot_digests: tuple[tuple[str, str], ...]
    prefix_token_ids: torch.Tensor
    kv_by_layer: dict[int, tuple[KVSegments, KVSegments]]
    kv_bytes: int
    gdn_by_boundary: dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]]
    boundary_bytes: dict[int, int]
    boundary_slots: dict[int, int]
    cold_ms: float = 0.0
    hits: int = 1
    pin_count: int = 0

    @property
    def total_bytes(self) -> int:
        return (
            self.kv_bytes
            + _tensor_nbytes(self.prefix_token_ids)
            + sum(self.boundary_bytes.values())
        )

    def unique_tensors(self) -> dict[int, int]:
        out = _kv_segments_unique_tensors(self.kv_by_layer)
        out[id(self.prefix_token_ids)] = _tensor_nbytes(self.prefix_token_ids)
        for layers in self.gdn_by_boundary.values():
            out.update(_gdn_boundary_unique_tensors(layers))
        return out


class QwenPrefixCache:
    """Bounded pageable-host radix cache for Qwen3.5 KV and GDN boundary states."""

    name = "lm_prefix"
    floor_bytes = 0

    def __init__(self, max_bytes: int = 0, *, budget: Any | None = None) -> None:
        self._lock = threading.RLock()
        self._max_bytes = max(0, int(max_bytes))
        self._bytes = 0
        self._high_water_bytes = 0
        self._entries: OrderedDict[tuple, _PrefixPathEntry] = OrderedDict()
        # Refcount shared immutable CPU tensors across radix-extended paths:
        # tensor_id -> (refcount, nbytes) so physical host RAM is accounted exactly.
        self._tensor_refs: dict[int, tuple[int, int]] = {}
        self._weights_epoch = conditioning_weights_epoch()
        self._warned_oversize: set[tuple[int, int]] = set()
        self._budget: Any | None = None
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.thinned_boundaries = 0
        self.reused_tokens = 0
        self.reused_slots = 0
        self.saved_ms_est = 0.0
        self.last_hit_tokens = 0
        self.last_total_tokens = 0
        self.last_mode = "none"
        if budget is not None:
            self.attach_budget(budget)

    def _ref_add_locked(self, tensors: dict[int, int]) -> int:
        added = 0
        for tid, nbytes in tensors.items():
            prev = self._tensor_refs.get(tid)
            if prev is None:
                self._tensor_refs[tid] = (1, nbytes)
                self._bytes += nbytes
                added += nbytes
            else:
                self._tensor_refs[tid] = (prev[0] + 1, prev[1])
        return added

    def _ref_release_locked(self, tensors: dict[int, int]) -> int:
        freed = 0
        for tid in tensors:
            prev = self._tensor_refs.get(tid)
            if prev is None:
                continue
            count, nbytes = prev
            if count <= 1:
                del self._tensor_refs[tid]
                self._bytes -= nbytes
                freed += nbytes
            else:
                self._tensor_refs[tid] = (count - 1, nbytes)
        return freed

    def _incremental_bytes_locked(self, tensors: dict[int, int]) -> int:
        return sum(
            nbytes for tid, nbytes in tensors.items() if tid not in self._tensor_refs
        )

    def attach_budget(self, budget: Any | None) -> None:
        with self._lock:
            if self._budget is budget:
                return
            if self._budget is not None:
                self._budget.unregister(self.name)
            self._budget = budget
            if budget is not None:
                self._max_bytes = budget.max_bytes
                budget.register(self)
                if budget.max_bytes == 0:
                    self.clear()
                else:
                    budget.make_room(self.name, 0)

    def _effective_max_bytes(self) -> int:
        return self._budget.max_bytes if self._budget is not None else self._max_bytes

    def bytes_used(self) -> int:
        with self._lock:
            return self._bytes

    def evictable_bytes(self) -> int:
        with self._lock:
            pinned_tids: set[int] = set()
            for entry in self._entries.values():
                if entry.pin_count > 0:
                    pinned_tids.update(entry.unique_tensors().keys())
            return sum(
                nbytes
                for tid, (_, nbytes) in self._tensor_refs.items()
                if tid not in pinned_tids
            )

    def lowest_evictable_priority(self) -> float | None:
        with self._lock:
            for entry in self._entries.values():
                if entry.pin_count == 0:
                    clock = self._budget.clock if self._budget is not None else 0.0
                    size_mib = max(entry.total_bytes / 1_048_576.0, 1e-3)
                    return clock + (entry.hits * max(entry.cold_ms, 1.0)) / size_mib
            return None

    def evict_one(self) -> int:
        with self._lock:
            for entry in self._entries.values():
                if entry.pin_count > 0:
                    continue
                freed = self._thin_entry_locked(entry)
                if freed > 0:
                    return freed
            for key, entry in list(self._entries.items()):
                if entry.pin_count == 0:
                    victim = self._entries.pop(key)
                    freed = self._ref_release_locked(victim.unique_tensors())
                    self.evictions += 1
                    return freed
            return 0

    def sync_epoch(self) -> None:
        epoch = conditioning_weights_epoch()
        if epoch != self._weights_epoch:
            self.clear()
            self._weights_epoch = epoch

    def resolve_budget_bytes(
        self,
        server_args: ServerArgs | None,
        *,
        budget: Any | None = None,
    ) -> int:
        self.sync_epoch()
        if server_args is not None and server_args.disable_conditioning_cache:
            return 0
        if budget is not None:
            self.attach_budget(budget)
            return budget.max_bytes
        if self._budget is not None:
            return self._budget.max_bytes
        if server_args is None:
            return self._max_bytes
        usable = _auto_host_budget_bytes(server_args)
        self.configure(usable)
        return usable

    def configure(self, max_bytes: int) -> None:
        with self._lock:
            self._max_bytes = max(0, int(max_bytes))
            if self._budget is not None:
                if self._budget.max_bytes != self._max_bytes:
                    self._budget.configure(self._max_bytes)
                return
            self._evict_locked(0)

    def _thin_entry_locked(self, entry: _PrefixPathEntry) -> int:
        if len(entry.gdn_by_boundary) <= 1:
            return 0
        # Preserve the deepest (highest-token) boundary; drop internal ones first.
        sorted_bounds = sorted(entry.gdn_by_boundary.keys())
        victim = sorted_bounds[len(sorted_bounds) // 2 - 1]
        if victim == sorted_bounds[-1]:
            victim = sorted_bounds[0]
        layers = entry.gdn_by_boundary.pop(victim)
        entry.boundary_bytes.pop(victim, None)
        entry.boundary_slots.pop(victim, None)
        freed = self._ref_release_locked(_gdn_boundary_unique_tensors(layers))
        self.thinned_boundaries += 1
        return freed

    def _evict_locked(
        self, needed_bytes: int, incoming_tensors: dict[int, int] | None = None
    ) -> bool:
        def _extra() -> int:
            if incoming_tensors is not None:
                return self._incremental_bytes_locked(incoming_tensors)
            return needed_bytes

        if _extra() > self._max_bytes:
            return False
        while self._bytes + _extra() > self._max_bytes:
            freed_any = 0
            for entry in self._entries.values():
                if entry.pin_count > 0:
                    continue
                if len(entry.gdn_by_boundary) <= 1:
                    continue
                freed = self._thin_entry_locked(entry)
                freed_any += freed
                if self._bytes + _extra() <= self._max_bytes:
                    break
            if freed_any == 0:
                break

        while self._bytes + _extra() > self._max_bytes:
            victim_key = None
            for key, entry in self._entries.items():
                if entry.pin_count == 0:
                    victim_key = key
                    break
            if victim_key is None:
                return False
            victim = self._entries.pop(victim_key)
            self._ref_release_locked(victim.unique_tensors())
            self.evictions += 1
        return True

    def lookup(
        self,
        namespace_key: tuple,
        slot_digests: tuple[tuple[str, str], ...],
        cur_input_ids: torch.Tensor,
        *,
        max_boundary_tokens: int,
    ) -> tuple[_PrefixPathEntry, int, int] | None:
        """Find longest matching ordered slot prefix with token-verified GDN boundary."""
        cur_i32 = cur_input_ids[0].detach().to(device="cpu", dtype=torch.int32)
        cur_len = int(cur_i32.numel())
        with self._lock:
            best: tuple[_PrefixPathEntry, int, int, tuple] | None = None
            best_score = (-1, -1)
            for key, entry in self._entries.items():
                if entry.namespace_key != namespace_key:
                    continue
                matched_slots = 0
                limit = min(len(entry.slot_digests), len(slot_digests))
                while (
                    matched_slots < limit
                    and entry.slot_digests[matched_slots] == slot_digests[matched_slots]
                ):
                    matched_slots += 1
                if matched_slots == 0:
                    continue
                stored_tok_len = int(entry.prefix_token_ids.numel())
                for tok_boundary, slot_count in entry.boundary_slots.items():
                    if (
                        slot_count <= matched_slots
                        and tok_boundary <= max_boundary_tokens
                        and tok_boundary <= stored_tok_len
                        and tok_boundary <= cur_len
                        and (tok_boundary, slot_count) > best_score
                    ):
                        if torch.equal(
                            entry.prefix_token_ids[:tok_boundary],
                            cur_i32[:tok_boundary],
                        ):
                            best_score = (tok_boundary, slot_count)
                            best = (entry, tok_boundary, slot_count, key)
            if best is None:
                self.misses += 1
                return None
            entry, tok_boundary, slot_count, key = best
            entry.hits += 1
            self._entries.move_to_end(key)
            self.hits += 1
            return entry, tok_boundary, slot_count

    @contextmanager
    def pin_entry(self, entry: _PrefixPathEntry):
        with self._lock:
            entry.pin_count += 1
        try:
            yield
        finally:
            with self._lock:
                entry.pin_count = max(0, entry.pin_count - 1)

    def _warn_oversize_once(
        self, needed_bytes: int, num_slots: int, limit_bytes: int
    ) -> None:
        needed_mib = needed_bytes / (1024 * 1024)
        limit_mib = limit_bytes / (1024 * 1024)
        warn_key = (limit_bytes, int(round(needed_mib)))
        if warn_key in self._warned_oversize:
            return
        self._warned_oversize.add(warn_key)
        logger.warning(
            "MAGI-2 Qwen prefix cache skipped storing a %.1f MiB path (%d refs) "
            "because it exceeds the configured %.1f MiB limit. Raise "
            "SGLANG_MAGI2_QWEN_PREFIX_CACHE_MAX_MB above %.0f to cache it.",
            needed_mib,
            num_slots,
            limit_mib,
            needed_mib + 128.0,
        )

    @staticmethod
    def _normalize_kv_map(
        kv_by_layer_cpu: dict[int, tuple[Any, Any]],
    ) -> dict[int, tuple[KVSegments, KVSegments]]:
        norm: dict[int, tuple[KVSegments, KVSegments]] = {}
        for lidx, (k_val, v_val) in kv_by_layer_cpu.items():
            k_segs = (
                ((k_val, int(k_val.shape[2])),)
                if isinstance(k_val, torch.Tensor)
                else k_val
            )
            v_segs = (
                ((v_val, int(v_val.shape[2])),)
                if isinstance(v_val, torch.Tensor)
                else v_val
            )
            norm[lidx] = (k_segs, v_segs)
        return norm

    def put_path_cpu(
        self,
        *,
        namespace_key: tuple,
        slot_digests: tuple[tuple[str, str], ...],
        prefix_token_ids: torch.Tensor,
        kv_by_layer_cpu: dict[int, tuple[Any, Any]],
        gdn_by_boundary_cpu: dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]],
        boundary_slots: dict[int, int],
        cold_ms: float = 0.0,
    ) -> bool:
        """Insert already-CPU-offloaded KV and GDN boundary snapshots under budget."""
        limit = self._effective_max_bytes()
        if limit <= 0 or not gdn_by_boundary_cpu or not kv_by_layer_cpu:
            return False

        kv_norm = self._normalize_kv_map(kv_by_layer_cpu)
        token_ids_cpu = (
            prefix_token_ids.detach().to(device="cpu", dtype=torch.int32).contiguous()
        )
        tok_bytes = _tensor_nbytes(token_ids_cpu)
        kv_bytes = sum(_kv_segments_unique_tensors(kv_norm).values())
        boundary_bytes_map = {
            b: sum(_gdn_boundary_unique_tensors(layers).values())
            for b, layers in gdn_by_boundary_cpu.items()
        }
        kept_bounds = sorted(gdn_by_boundary_cpu.keys())
        while kept_bounds and (
            kv_bytes + tok_bytes + sum(boundary_bytes_map[b] for b in kept_bounds)
            > limit
        ):
            if len(kept_bounds) == 1:
                min_needed = kv_bytes + tok_bytes + boundary_bytes_map[kept_bounds[0]]
                self._warn_oversize_once(min_needed, len(slot_digests), limit)
                return False
            kept_bounds.pop(len(kept_bounds) // 2 - 1)

        total_needed = (
            kv_bytes + tok_bytes + sum(boundary_bytes_map[b] for b in kept_bounds)
        )
        if total_needed > limit:
            self._warn_oversize_once(total_needed, len(slot_digests), limit)
            return False

        entry = _PrefixPathEntry(
            namespace_key=namespace_key,
            slot_digests=slot_digests,
            prefix_token_ids=token_ids_cpu,
            kv_by_layer=kv_norm,
            kv_bytes=kv_bytes,
            gdn_by_boundary={b: gdn_by_boundary_cpu[b] for b in kept_bounds},
            boundary_bytes={b: boundary_bytes_map[b] for b in kept_bounds},
            boundary_slots={b: boundary_slots[b] for b in kept_bounds},
            cold_ms=max(0.0, float(cold_ms)),
        )
        entry_tensors = entry.unique_tensors()
        key = (namespace_key, slot_digests)
        budget = self._budget
        if budget is not None:
            with self._lock:
                old = self._entries.pop(key, None)
                if old is not None:
                    self._ref_release_locked(old.unique_tensors())
                inc_bytes = self._incremental_bytes_locked(entry_tensors)
            if not budget.make_room(self.name, inc_bytes):
                return False
            with self._lock:
                self._entries[key] = entry
                self._ref_add_locked(entry_tensors)
                if self._bytes > self._high_water_bytes:
                    self._high_water_bytes = self._bytes
            budget.note_usage()
            return True

        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self._ref_release_locked(old.unique_tensors())
            if not self._evict_locked(
                entry.total_bytes, incoming_tensors=entry_tensors
            ):
                return False
            self._entries[key] = entry
            self._ref_add_locked(entry_tensors)
            if self._bytes > self._high_water_bytes:
                self._high_water_bytes = self._bytes
        return True

    def record_request(
        self,
        *,
        mode: str,
        hit_tokens: int,
        total_tokens: int,
        slots: int = 0,
        saved_ms: float = 0.0,
    ) -> None:
        with self._lock:
            self.last_mode = mode
            self.last_hit_tokens = int(hit_tokens)
            self.last_total_tokens = int(total_tokens)
            if hit_tokens > 0:
                self.reused_tokens += int(hit_tokens)
                self.reused_slots += int(slots)
                self.saved_ms_est += max(0.0, float(saved_ms))

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._tensor_refs.clear()
            self._bytes = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            ratio = (
                self.last_hit_tokens / self.last_total_tokens
                if self.last_total_tokens > 0
                else 0.0
            )
            return {
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "thinned_boundaries": self.thinned_boundaries,
                "entries": len(self._entries),
                "bytes": self._bytes,
                "max_bytes": self._effective_max_bytes(),
                "high_water_bytes": self._high_water_bytes,
                "reused_tokens": self.reused_tokens,
                "reused_slots": self.reused_slots,
                "saved_ms_est": round(self.saved_ms_est, 2),
                "last_mode": self.last_mode,
                "last_hit_tokens": self.last_hit_tokens,
                "last_total_tokens": self.last_total_tokens,
                "last_hit_ratio": round(ratio, 4),
            }


def _digest_item(item: Any, media_digests: dict[str, str] | None) -> str:
    if isinstance(item, Image.Image):
        h = hashlib.blake2b(digest_size=16)
        h.update(f"pil:{item.mode}:{item.size[0]}x{item.size[1]}:".encode())
        h.update(item.tobytes())
        return h.hexdigest()
    path = os.fspath(item)
    if media_digests and path in media_digests:
        return media_digests[path]
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as handle:
        while chunk := handle.read(_DIGEST_CHUNK_BYTES):
            h.update(chunk)
    return h.hexdigest()


def digest_reference_slots(
    groups: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    media_digests: dict[str, str] | None = None,
) -> tuple[tuple[str, str], ...]:
    """Return ordered (kind, content_digest) pairs for all reference slots."""
    out: list[tuple[str, str]] = []
    for g in groups:
        if "image_path" in g:
            out.append(("image", _digest_item(g["image_path"], media_digests)))
        elif "video_path" in g:
            out.append(("video", _digest_item(g["video_path"], media_digests)))
        else:
            out.append(("audio", ""))
    return tuple(out)


def compute_aligned_image_boundaries(
    input_ids: torch.Tensor,
    *,
    image_token_id: int,
    start: int,
    align: int = _CHUNK_ALIGN,
) -> tuple[list[int], dict[int, int]]:
    """Compute strictly increasing align-aligned token boundaries per image slot."""
    im = (input_ids[0].cpu() == image_token_id).to(torch.int32)
    diff = torch.diff(im, append=torch.zeros(1, dtype=torch.int32))
    ends = (diff == -1).nonzero(as_tuple=True)[0].tolist()
    if not ends:
        return [], {}
    raw_bounds = [e + 2 for e in ends[:-1]] + [start]
    boundaries: list[int] = []
    boundary_slots: dict[int, int] = {}
    for slot_idx, raw in enumerate(raw_bounds, 1):
        aligned = (int(raw) // align) * align
        if aligned < align:
            continue
        if not boundaries or aligned > boundaries[-1]:
            boundaries.append(aligned)
        boundary_slots[aligned] = slot_idx
    return boundaries, boundary_slots


def compute_aligned_slot_boundaries(
    input_ids: torch.Tensor,
    *,
    slot_kinds: tuple[str, ...],
    image_token_id: int,
    video_token_id: int,
    start: int,
    image_grids: list[torch.Tensor] | None = None,
    video_grids: list[torch.Tensor] | None = None,
    merge_area: int = 4,
    align: int = _CHUNK_ALIGN,
) -> tuple[list[int], dict[int, int]]:
    """Compute strictly increasing align-aligned token boundaries across image/video/audio slots."""
    if not slot_kinds:
        return [], {}
    if image_grids is None and video_grids is None:
        if all(k == "image" for k in slot_kinds):
            return compute_aligned_image_boundaries(
                input_ids, image_token_id=image_token_id, start=start, align=align
            )
        aligned_start = (int(start) // align) * align
        if aligned_start < align:
            return [], {}
        return [aligned_start], {aligned_start: len(slot_kinds)}

    ids_cpu = input_ids[0].cpu()
    img_pos = (ids_cpu == image_token_id).nonzero(as_tuple=True)[0].tolist()
    vid_pos = (ids_cpu == video_token_id).nonzero(as_tuple=True)[0].tolist()
    img_grids = image_grids or []
    vid_grids = video_grids or []

    img_cur = 0
    vid_cur = 0
    img_i = 0
    vid_i = 0
    raw_by_slot: list[tuple[int, int]] = []
    num_slots = len(slot_kinds)
    for slot_num, kind in enumerate(slot_kinds, 1):
        if kind == "image" and img_i < len(img_grids):
            n_tok = int(img_grids[img_i].prod().item()) // merge_area
            img_i += 1
            img_cur += n_tok
            raw = int(img_pos[img_cur - 1]) + 2 if img_cur <= len(img_pos) else start
        elif kind == "video" and vid_i < len(vid_grids):
            n_tok = int(vid_grids[vid_i].prod().item()) // merge_area
            vid_i += 1
            vid_cur += n_tok
            raw = int(vid_pos[vid_cur - 1]) + 2 if vid_cur <= len(vid_pos) else start
        else:
            raw = raw_by_slot[-1][1] if raw_by_slot else 0
        if slot_num == num_slots:
            raw = start
        raw_by_slot.append((slot_num, min(int(raw), int(start))))

    boundaries: list[int] = []
    boundary_slots: dict[int, int] = {}
    for slot_num, raw in raw_by_slot:
        aligned = (raw // align) * align
        if aligned < align:
            continue
        if not boundaries or aligned > boundaries[-1]:
            boundaries.append(aligned)
        boundary_slots[aligned] = slot_num
    return boundaries, boundary_slots


def _use_fla_gdn(query: torch.Tensor, *, is_exact: bool = False) -> bool:
    return (
        not is_exact
        and _sgl_chunk_gated_delta_rule is not None
        and query.is_cuda
        and query.dtype in (torch.bfloat16, torch.float16)
        and envs.SGLANG_MAGI2_QWEN_FLA_GDN
        and _text_fast_gdn_allowed()
    )


def gdn_kernel_identity(
    device: torch.device, dtype: torch.dtype, *, is_exact: bool = False
) -> str:
    if (
        not is_exact
        and _sgl_chunk_gated_delta_rule is not None
        and device.type == "cuda"
        and dtype in (torch.bfloat16, torch.float16)
        and envs.SGLANG_MAGI2_QWEN_FLA_GDN
        and _text_fast_gdn_allowed()
    ):
        return "fla"
    return "torch"


class _StreamingPrefixCache(DynamicCache):
    """Per-layer streamed KV cache keeping peak GPU VRAM delta <= 1 full-attention layer."""

    def __init__(
        self,
        *,
        config,
        prefix_len: int = 0,
        restore_entry: _PrefixPathEntry | None = None,
        capture_max_len: int = 0,
    ) -> None:
        super().__init__(config=config)
        self._prefix_len = int(prefix_len)
        self._restore_entry = restore_entry
        self._capture_max_len = int(capture_max_len)
        self.captured_kv_cpu: dict[int, tuple[KVSegments, KVSegments]] = {}

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._prefix_len

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        return self._prefix_len + int(query_length), 0

    def has_previous_state(
        self, layer_idx: int | None = None, state_idx: int = 0
    ) -> bool:
        return self._prefix_len > 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._restore_entry is not None and self._prefix_len > 0:
            k_segs, v_segs = self._restore_entry.kv_by_layer[layer_idx]
            if self._capture_max_len > self._prefix_len:
                self.captured_kv_cpu[layer_idx] = (
                    _extend_kv_segments_cpu(
                        k_segs, self._prefix_len, key_states, self._capture_max_len
                    ),
                    _extend_kv_segments_cpu(
                        v_segs, self._prefix_len, value_states, self._capture_max_len
                    ),
                )
            k_full = _restore_kv_segments_and_append_gpu(
                k_segs, self._prefix_len, key_states
            )
            v_full = _restore_kv_segments_and_append_gpu(
                v_segs, self._prefix_len, value_states
            )
            return k_full, v_full

        if self._capture_max_len > 0:
            self.captured_kv_cpu[layer_idx] = (
                _copy_kv_prefix_to_cpu(key_states, self._capture_max_len),
                _copy_kv_prefix_to_cpu(value_states, self._capture_max_len),
            )
        return key_states, value_states


def _make_padded_causal_attn_forward():
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    def _attn_forward(
        self_attn,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values=None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self_attn.head_dim)

        query_states, gate = torch.chunk(
            self_attn.q_proj(hidden_states).view(
                *input_shape, -1, self_attn.head_dim * 2
            ),
            2,
            dim=-1,
        )
        gate = gate.reshape(*input_shape, -1)

        query_states = self_attn.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self_attn.k_norm(
            self_attn.k_proj(hidden_states).view(hidden_shape)
        ).transpose(1, 2)
        value_states = (
            self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        )

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin
        )

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(
                key_states, value_states, self_attn.layer_idx
            )

        n_q = query_states.shape[2]
        n_kv = key_states.shape[2]
        enable_gqa = query_states.shape[1] != key_states.shape[1]
        if attention_mask is None and n_kv > n_q:
            q_pad = torch.cat(
                [
                    query_states.new_zeros(
                        *query_states.shape[:2], n_kv - n_q, query_states.shape[3]
                    ),
                    query_states,
                ],
                dim=2,
            )
            attn_output = F.scaled_dot_product_attention(
                q_pad,
                key_states,
                value_states,
                dropout_p=0.0,
                is_causal=True,
                scale=self_attn.scaling,
                enable_gqa=enable_gqa,
            )[..., -n_q:, :]
            del q_pad
        else:
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=(attention_mask is None and n_q > 1),
                scale=self_attn.scaling,
                enable_gqa=enable_gqa,
            )
        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        return self_attn.o_proj(attn_output), None

    return _attn_forward


@contextmanager
def _padded_causal_full_attn_context(language_model, *, enabled: bool):
    if not enabled:
        yield
        return
    fn = _make_padded_causal_attn_forward()
    patched: list[tuple[Any, Any]] = []
    for idx, layer in enumerate(language_model.layers):
        if language_model.config.layer_types[idx] != "full_attention":
            continue
        attn = layer.self_attn
        patched.append((attn, attn.forward))
        attn.forward = types.MethodType(fn, attn)
    try:
        yield
    finally:
        for attn, orig in patched:
            attn.forward = orig


def _extract_conv_snap_cpu(
    raw_qkv: torch.Tensor,
    loc: int,
    k_sz: int,
    prev_conv_cpu: torch.Tensor | None,
) -> torch.Tensor:
    with torch.inference_mode(False), torch.no_grad():
        if loc >= k_sz:
            return (
                raw_qkv[..., loc - k_sz : loc]
                .detach()
                .to("cpu", copy=True)
                .contiguous()
            )
        tail_cpu = raw_qkv[..., :loc].detach().to("cpu", copy=True)
        need = k_sz - loc
        if prev_conv_cpu is not None:
            return torch.cat(
                [prev_conv_cpu[..., -need:], tail_cpu], dim=-1
            ).contiguous()
        return F.pad(tail_cpu, (need, 0)).contiguous()


def _make_state_aware_gdn_forward(capture_state: dict[str, Any]):
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        apply_mask_to_padding_states,
        torch_chunk_gated_delta_rule,
    )

    def _gdn_forward(
        self_gdn,
        hidden_states: torch.Tensor,
        cache_params=None,
        cache=None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ):
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        bsz, seq_len, _ = hidden_states.shape
        raw_qkv = self_gdn.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self_gdn.in_proj_z(hidden_states).reshape(
            bsz, seq_len, -1, self_gdn.head_v_dim
        )
        b = self_gdn.in_proj_b(hidden_states)
        a = self_gdn.in_proj_a(hidden_states)

        restore_map: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = (
            capture_state["restore_gdn_cpu"]
        )
        layer_idx = self_gdn.layer_idx
        has_prev = restore_map is not None and layer_idx in restore_map
        prev_rec_cpu: torch.Tensor | None = None
        prev_conv_cpu: torch.Tensor | None = None
        if has_prev:
            prev_rec_cpu, prev_conv_cpu = restore_map[layer_idx]

        k_sz = self_gdn.conv_kernel_size
        use_triton_conv = (
            _gpu_qwen_fast_gdn_enabled()
            and _text_fast_gdn_allowed()
            and not capture_state["is_exact"]
            and raw_qkv.is_cuda
            and k_sz == 4
            and self_gdn.activation in ("silu", "swish")
        )
        if prev_conv_cpu is not None:
            prev_tail = prev_conv_cpu[..., -(k_sz - 1) :].to(
                device=raw_qkv.device, dtype=raw_qkv.dtype
            )
            conv_in = torch.cat([prev_tail, raw_qkv], dim=-1)
            del prev_tail
        else:
            conv_in = raw_qkv

        if use_triton_conv:
            conv_out = triton_causal_conv1d_k4_silu(
                conv_in, self_gdn.conv1d.weight.squeeze(1), self_gdn.conv1d.bias
            )
        else:
            conv_out = F.silu(
                F.conv1d(
                    conv_in,
                    self_gdn.conv1d.weight,
                    self_gdn.conv1d.bias,
                    padding=k_sz - 1,
                    groups=conv_in.shape[1],
                )[..., : conv_in.shape[-1]]
            )
        if prev_conv_cpu is not None:
            conv_out = conv_out[..., (k_sz - 1) :]
            del conv_in

        q, k, v = torch.split(
            conv_out.transpose(1, 2),
            [self_gdn.key_dim, self_gdn.key_dim, self_gdn.value_dim],
            dim=-1,
        )
        del conv_out
        q = q.reshape(bsz, seq_len, -1, self_gdn.head_k_dim).contiguous()
        k = k.reshape(bsz, seq_len, -1, self_gdn.head_k_dim).contiguous()
        v = v.reshape(bsz, seq_len, -1, self_gdn.head_v_dim).contiguous()
        beta = b.sigmoid().contiguous()
        g = (
            -self_gdn.A_log.float().exp() * F.softplus(a.float() + self_gdn.dt_bias)
        ).contiguous()

        prefix_len: int = capture_state["prefix_len"]
        capture_bounds: list[int] = capture_state["capture_boundaries"]
        capture_final: bool = capture_state["capture_final_at_end"]
        captured_gdn_cpu: dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]] = (
            capture_state["captured_gdn_cpu"]
        )
        rel_bounds = [
            (abs_b, abs_b - prefix_len)
            for abs_b in capture_bounds
            if 0 < (abs_b - prefix_len) < seq_len
        ]
        use_fla = _use_fla_gdn(q, is_exact=capture_state["is_exact"])

        if use_fla and all((loc % _CHUNK_ALIGN == 0) for _, loc in rel_bounds):
            if has_prev:
                assert prev_rec_cpu is not None
                init_state = prev_rec_cpu.to(device=v.device).contiguous()
                init_idx = torch.arange(bsz, device=v.device, dtype=torch.int64)
            elif capture_final:
                init_state = torch.zeros(
                    (bsz, v.shape[2], self_gdn.head_v_dim, self_gdn.head_k_dim),
                    device=v.device,
                    dtype=torch.float32,
                )
                init_idx = torch.arange(bsz, device=v.device, dtype=torch.int64)
            else:
                init_state, init_idx = _get_fla_sentinel_args(v.device, v.dtype, bsz)

            # Capture deepest aligned boundary in exact FP32 via track_state (zero extra passes);
            # batch intermediate BF16 h_chunks + conv snaps into 1 D2H transfer per layer.
            track_buf: torch.Tensor | None = None
            track_cidx: torch.Tensor | None = None
            deep_abs = -1
            if rel_bounds:
                deep_abs, deep_loc = rel_bounds[-1]
                track_buf = torch.empty(
                    (bsz, v.shape[2], self_gdn.head_v_dim, self_gdn.head_k_dim),
                    device=v.device,
                    dtype=torch.float32,
                )
                track_cidx = torch.full(
                    (bsz,), deep_loc // _CHUNK_ALIGN, device=v.device, dtype=torch.int32
                )

            core_attn_out, _, h_chunks = _sgl_chunk_gated_delta_rule(
                q,
                k,
                v,
                g,
                beta,
                initial_state=init_state,
                initial_state_indices=init_idx,
                cu_seqlens=None,
                use_qk_l2norm_in_kernel=True,
                inplace_update=capture_final,
                track_state=track_buf,
                track_chunk_idx=track_cidx,
            )
            with torch.inference_mode(False), torch.no_grad():
                if rel_bounds:
                    inter_bounds = (
                        rel_bounds[:-1] if track_buf is not None else rel_bounds
                    )
                    if inter_bounds:
                        c_idxs = [loc // _CHUNK_ALIGN for _, loc in inter_bounds]
                        h_batch_cpu = h_chunks[:, c_idxs].detach().to("cpu", copy=True)
                    else:
                        h_batch_cpu = None
                    track_cpu = (
                        track_buf.detach().to("cpu", copy=True).contiguous()
                        if track_buf is not None
                        else None
                    )
                    if all(loc >= k_sz for _, loc in rel_bounds):
                        conv_batch_cpu = (
                            torch.stack(
                                [
                                    raw_qkv[..., loc - k_sz : loc]
                                    for _, loc in rel_bounds
                                ],
                                dim=0,
                            )
                            .detach()
                            .to("cpu", copy=True)
                        )
                    else:
                        conv_batch_cpu = None
                    for idx_b, (abs_b, loc) in enumerate(rel_bounds):
                        if track_cpu is not None and abs_b == deep_abs:
                            rec_cpu = track_cpu
                        else:
                            assert h_batch_cpu is not None
                            rec_cpu = h_batch_cpu[:, idx_b].contiguous()
                        conv_cpu = (
                            conv_batch_cpu[idx_b].contiguous()
                            if conv_batch_cpu is not None
                            else _extract_conv_snap_cpu(
                                raw_qkv, loc, k_sz, prev_conv_cpu
                            )
                        )
                        captured_gdn_cpu.setdefault(abs_b, {})[layer_idx] = (
                            rec_cpu,
                            conv_cpu,
                        )
                if capture_final:
                    rec_cpu = init_state.detach().to("cpu", copy=True).contiguous()
                    conv_cpu = _extract_conv_snap_cpu(
                        raw_qkv, seq_len, k_sz, prev_conv_cpu
                    )
                    captured_gdn_cpu.setdefault(prefix_len + seq_len, {})[layer_idx] = (
                        rec_cpu,
                        conv_cpu,
                    )
            del h_chunks, track_buf, track_cidx
            core = core_attn_out.reshape(-1, self_gdn.head_v_dim)
        else:
            if has_prev:
                assert prev_rec_cpu is not None
                state = prev_rec_cpu.to(device=v.device, dtype=torch.float32).clone()
            else:
                state = torch.zeros(
                    (bsz, v.shape[2], self_gdn.head_v_dim, self_gdn.head_k_dim),
                    device=v.device,
                    dtype=torch.float32,
                )
            segment_ends = [loc for _, loc in rel_bounds] + [seq_len]
            abs_by_loc = {loc: abs_b for abs_b, loc in rel_bounds}
            rep = self_gdn.num_v_heads // self_gdn.num_k_heads
            outs: list[torch.Tensor] = []
            pos = 0
            for end in segment_ends:
                q_s = q[:, pos:end]
                k_s = k[:, pos:end]
                if rep > 1:
                    q_s = q_s.repeat_interleave(rep, dim=2)
                    k_s = k_s.repeat_interleave(rep, dim=2)
                o_seg, state = torch_chunk_gated_delta_rule(
                    q_s,
                    k_s,
                    v[:, pos:end],
                    g=g[:, pos:end],
                    beta=beta[:, pos:end],
                    initial_state=state if (pos > 0 or has_prev) else None,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                )
                outs.append(o_seg)
                if end in abs_by_loc:
                    abs_b = abs_by_loc[end]
                    rec_cpu = state.detach().to("cpu", copy=True).contiguous()
                    conv_cpu = _extract_conv_snap_cpu(raw_qkv, end, k_sz, prev_conv_cpu)
                    captured_gdn_cpu.setdefault(abs_b, {})[layer_idx] = (
                        rec_cpu,
                        conv_cpu,
                    )
                pos = end
            if capture_final:
                rec_cpu = state.detach().to("cpu", copy=True).contiguous()
                conv_cpu = _extract_conv_snap_cpu(raw_qkv, seq_len, k_sz, prev_conv_cpu)
                captured_gdn_cpu.setdefault(prefix_len + seq_len, {})[layer_idx] = (
                    rec_cpu,
                    conv_cpu,
                )
            core = torch.cat(outs, dim=1).reshape(-1, self_gdn.head_v_dim)

        z_flat = z.reshape(-1, self_gdn.head_v_dim)
        out = self_gdn.norm(core, z_flat).reshape(bsz, seq_len, -1)
        return self_gdn.out_proj(out)

    return _gdn_forward


@contextmanager
def _gdn_prefix_context(
    language_model,
    *,
    prefix_len: int,
    restore_gdn_cpu: dict[int, tuple[torch.Tensor, torch.Tensor]] | None,
    capture_boundaries: list[int],
    capture_final_at_end: bool,
    is_exact: bool,
):
    capture_state: dict[str, Any] = {
        "prefix_len": int(prefix_len),
        "restore_gdn_cpu": restore_gdn_cpu,
        "capture_boundaries": list(capture_boundaries),
        "capture_final_at_end": bool(capture_final_at_end),
        "captured_gdn_cpu": {},
        "is_exact": bool(is_exact),
    }
    patched: list[tuple[Any, Any]] = []
    for idx, layer in enumerate(language_model.layers):
        if language_model.config.layer_types[idx] != "linear_attention":
            continue
        gdn = layer.linear_attn
        orig = gdn.forward
        patched.append((gdn, orig))
        gdn.forward = types.MethodType(
            _make_state_aware_gdn_forward(capture_state), gdn
        )
    try:
        yield capture_state
    finally:
        for gdn, orig in patched:
            gdn.forward = orig


def _processor_signature(
    processor,
    *,
    img_sig: tuple | None = None,
    vid_sig: tuple | None = None,
) -> tuple:
    if img_sig is not None or vid_sig is not None:
        return (img_sig, vid_sig)
    ip = processor.image_processor
    return (
        int(ip.size["shortest_edge"]),
        int(ip.size["longest_edge"]),
        int(ip.patch_size),
        int(ip.merge_size),
        int(ip.temporal_patch_size),
    )


def run_qwen_lm_with_prefix_cache(
    *,
    encoder,
    processor,
    prefix_cache: QwenPrefixCache,
    embeds: torch.Tensor,
    positions: torch.Tensor | None,
    attention_mask: torch.Tensor,
    input_ids: torch.Tensor,
    groups: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    slot_specs: (
        list[tuple[str, str, str]] | tuple[tuple[str, str, str], ...] | None
    ) = None,
    image_grids: list[torch.Tensor] | None = None,
    video_grids: list[torch.Tensor] | None = None,
    start: int,
    device: torch.device,
    server_args: ServerArgs | None = None,
    media_digests: dict[str, str] | None = None,
    img_sig: tuple | None = None,
    vid_sig: tuple | None = None,
    policy: str | None = None,
    min_reuse_ratio: float = _DEFAULT_MIN_REUSE_RATIO,
    budget: Any | None = None,
    is_exact: bool = False,
) -> torch.Tensor:
    """Execute Qwen3.5 LM with layer-streamed KV + GDN radix prefix caching."""
    language = encoder.model.language_model
    config = language.config
    total_tokens = int(embeds.shape[1])
    budget_bytes = prefix_cache.resolve_budget_bytes(server_args, budget=budget)
    active_policy = policy if policy is not None else prefix_cache_policy()

    if slot_specs is not None:
        slot_digests = tuple((kind, digest) for kind, _, digest in slot_specs)
    else:
        slot_digests = digest_reference_slots(groups, media_digests=media_digests)

    if budget_bytes <= 0 or not slot_digests or start <= 0 or start >= total_tokens:
        outputs = language(
            inputs_embeds=embeds,
            position_ids=positions,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=False,
            return_dict=True,
        )
        prefix_cache.record_request(
            mode="bypass", hit_tokens=0, total_tokens=total_tokens
        )
        return outputs.last_hidden_state[0, start:].to(torch.bfloat16).contiguous()

    proc_sig = _processor_signature(processor, img_sig=img_sig, vid_sig=vid_sig)
    kernel_id = gdn_kernel_identity(device, embeds.dtype, is_exact=is_exact)
    namespace_key = (
        proc_sig,
        conditioning_weights_epoch(),
        kernel_id,
        active_policy,
        str(embeds.dtype),
    )

    slot_kinds = tuple(kind for kind, _ in slot_digests)
    merge_area = int(processor.image_processor.merge_size) ** 2
    image_token_id = int(encoder.model.config.image_token_id)
    video_token_id = int(encoder.model.config.video_token_id)
    aligned_boundaries, aligned_boundary_slots = (
        compute_aligned_slot_boundaries(
            input_ids,
            slot_kinds=slot_kinds,
            image_token_id=image_token_id,
            video_token_id=video_token_id,
            start=start,
            image_grids=image_grids,
            video_grids=video_grids,
            merge_area=merge_area,
            align=_CHUNK_ALIGN,
        )
        if active_policy == "aligned"
        else ([start], {start: len(slot_digests)})
    )

    hit = prefix_cache.lookup(
        namespace_key,
        slot_digests,
        input_ids,
        max_boundary_tokens=start,
    )

    if hit is not None:
        entry, boundary_tokens, matched_slots = hit
        reuse_ratio = boundary_tokens / max(1, total_tokens)
        suffix_len = total_tokens - boundary_tokens
        should_resume = (active_policy == "canonical" and boundary_tokens == start) or (
            active_policy == "aligned" and reuse_ratio >= min_reuse_ratio
        )

        if should_resume:
            t0 = time.perf_counter()
            max_new_bound = aligned_boundaries[-1] if aligned_boundaries else 0
            extend_bounds = (
                [b for b in aligned_boundaries if b > boundary_tokens]
                if active_policy == "aligned" and max_new_bound > boundary_tokens
                else []
            )
            capture_max = max_new_bound if extend_bounds else 0
            use_padded_causal = (
                active_policy == "aligned"
                and reuse_ratio < _PADDED_CAUSAL_REUSE_THRESHOLD
                and suffix_len >= _PADDED_CAUSAL_MIN_SUFFIX
                and bool(attention_mask.all().item())
            )
            lm_attn_mask: Any = (
                {"full_attention": None, "linear_attention": None}
                if use_padded_causal
                else attention_mask
            )
            combined_gdn_cpu: dict[
                int, dict[int, tuple[torch.Tensor, torch.Tensor]]
            ] = {}
            captured_kv_cpu: dict[int, tuple[KVSegments, KVSegments]] = {}

            with prefix_cache.pin_entry(entry):
                stream_cache = _StreamingPrefixCache(
                    config=config,
                    prefix_len=boundary_tokens,
                    restore_entry=entry,
                    capture_max_len=capture_max,
                )
                suffix_embeds = embeds[:, boundary_tokens:].contiguous()
                suffix_pos = (
                    positions[..., boundary_tokens:].contiguous()
                    if positions is not None
                    else None
                )
                with (
                    _gdn_prefix_context(
                        language,
                        prefix_len=boundary_tokens,
                        restore_gdn_cpu=entry.gdn_by_boundary[boundary_tokens],
                        capture_boundaries=extend_bounds,
                        capture_final_at_end=False,
                        is_exact=is_exact,
                    ) as cap,
                    _padded_causal_full_attn_context(
                        language, enabled=use_padded_causal
                    ),
                ):
                    outputs = language(
                        inputs_embeds=suffix_embeds,
                        position_ids=suffix_pos,
                        attention_mask=lm_attn_mask,
                        past_key_values=stream_cache,
                        use_cache=True,
                        output_hidden_states=False,
                        return_dict=True,
                    )
                if (
                    extend_bounds
                    and cap["captured_gdn_cpu"]
                    and stream_cache.captured_kv_cpu
                ):
                    captured_kv_cpu = stream_cache.captured_kv_cpu
                    # Share immutable prefix GDN boundary tuples directly (zero copy).
                    for b, layer_map in entry.gdn_by_boundary.items():
                        if b <= boundary_tokens and b in aligned_boundary_slots:
                            combined_gdn_cpu[b] = dict(layer_map)
                    combined_gdn_cpu.update(cap["captured_gdn_cpu"])

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if combined_gdn_cpu and captured_kv_cpu:
                prefix_cache.put_path_cpu(
                    namespace_key=namespace_key,
                    slot_digests=slot_digests,
                    prefix_token_ids=input_ids[0, :capture_max],
                    kv_by_layer_cpu=captured_kv_cpu,
                    gdn_by_boundary_cpu=combined_gdn_cpu,
                    boundary_slots=aligned_boundary_slots,
                    cold_ms=entry.cold_ms if entry.cold_ms > 0.0 else elapsed_ms,
                )
            est_saved = (
                max(0.0, entry.cold_ms - elapsed_ms) if entry.cold_ms > 0.0 else 0.0
            )
            prefix_cache.record_request(
                mode="hit_extend" if extend_bounds else "hit",
                hit_tokens=boundary_tokens,
                total_tokens=total_tokens,
                slots=matched_slots,
                saved_ms=est_saved,
            )
            return (
                outputs.last_hidden_state[0, start - boundary_tokens :]
                .to(torch.bfloat16)
                .contiguous()
            )

    if active_policy == "canonical":
        # Two-segment deterministic split [0, start) then [start, T): guarantees
        # hit == miss bit-equality for prompt-only edits at the cost of 2 passes.
        t_prefix = time.perf_counter()
        prefix_embeds = embeds[:, :start].contiguous()
        prefix_pos = (
            positions[..., :start].contiguous() if positions is not None else None
        )
        prefix_mask = attention_mask[:, :start].contiguous()
        stream_cap = _StreamingPrefixCache(
            config=config, prefix_len=0, restore_entry=None, capture_max_len=start
        )
        with _gdn_prefix_context(
            language,
            prefix_len=0,
            restore_gdn_cpu=None,
            capture_boundaries=[],
            capture_final_at_end=True,
            is_exact=is_exact,
        ) as cap:
            language(
                inputs_embeds=prefix_embeds,
                position_ids=prefix_pos,
                attention_mask=prefix_mask,
                past_key_values=stream_cap,
                use_cache=True,
                output_hidden_states=False,
                return_dict=True,
            )
        prefix_ms = (time.perf_counter() - t_prefix) * 1000.0
        temp_entry = _PrefixPathEntry(
            namespace_key=namespace_key,
            slot_digests=slot_digests,
            prefix_token_ids=input_ids[0, :start].detach().to("cpu", dtype=torch.int32),
            kv_by_layer=stream_cap.captured_kv_cpu,
            kv_bytes=0,
            gdn_by_boundary=cap["captured_gdn_cpu"],
            boundary_bytes={},
            boundary_slots={start: len(slot_digests)},
        )
        prefix_cache.put_path_cpu(
            namespace_key=namespace_key,
            slot_digests=slot_digests,
            prefix_token_ids=input_ids[0, :start],
            kv_by_layer_cpu=stream_cap.captured_kv_cpu,
            gdn_by_boundary_cpu=cap["captured_gdn_cpu"],
            boundary_slots={start: len(slot_digests)},
            cold_ms=prefix_ms,
        )
        suffix_embeds = embeds[:, start:].contiguous()
        suffix_pos = (
            positions[..., start:].contiguous() if positions is not None else None
        )
        stream_res = _StreamingPrefixCache(
            config=config, prefix_len=start, restore_entry=temp_entry, capture_max_len=0
        )
        with _gdn_prefix_context(
            language,
            prefix_len=start,
            restore_gdn_cpu=cap["captured_gdn_cpu"].get(start, {}),
            capture_boundaries=[],
            capture_final_at_end=False,
            is_exact=is_exact,
        ):
            outputs = language(
                inputs_embeds=suffix_embeds,
                position_ids=suffix_pos,
                attention_mask=attention_mask,
                past_key_values=stream_res,
                use_cache=True,
                output_hidden_states=False,
                return_dict=True,
            )
        prefix_cache.record_request(
            mode="cold_canonical", hit_tokens=0, total_tokens=total_tokens
        )
        return outputs.last_hidden_state[0].to(torch.bfloat16).contiguous()

    # Aligned policy: single-pass 64-token aligned capture with bit-exact cold output.
    t_cold = time.perf_counter()
    capture_max = aligned_boundaries[-1] if aligned_boundaries else 0
    stream_cap = _StreamingPrefixCache(
        config=config,
        prefix_len=0,
        restore_entry=None,
        capture_max_len=capture_max,
    )
    with _gdn_prefix_context(
        language,
        prefix_len=0,
        restore_gdn_cpu=None,
        capture_boundaries=aligned_boundaries,
        capture_final_at_end=False,
        is_exact=is_exact,
    ) as cap:
        outputs = language(
            inputs_embeds=embeds,
            position_ids=positions,
            attention_mask=attention_mask,
            past_key_values=stream_cap,
            use_cache=True,
            output_hidden_states=False,
            return_dict=True,
        )
    cold_ms = (time.perf_counter() - t_cold) * 1000.0
    if cap["captured_gdn_cpu"] and stream_cap.captured_kv_cpu and capture_max > 0:
        prefix_cache.put_path_cpu(
            namespace_key=namespace_key,
            slot_digests=slot_digests,
            prefix_token_ids=input_ids[0, :capture_max],
            kv_by_layer_cpu=stream_cap.captured_kv_cpu,
            gdn_by_boundary_cpu=cap["captured_gdn_cpu"],
            boundary_slots=aligned_boundary_slots,
            cold_ms=cold_ms,
        )
    prefix_cache.record_request(
        mode="cold_aligned", hit_tokens=0, total_tokens=total_tokens
    )
    return outputs.last_hidden_state[0, start:].to(torch.bfloat16).contiguous()

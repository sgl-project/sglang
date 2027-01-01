# SPDX-License-Identifier: Apache-2.0
"""Pointer-safe persistent CUDA Graph runner for Cosmos3 GEN denoising steps.

Cosmos3 runs its UND pathway once on step 0 and caches the per-layer K/V and
GEN RoPE tables on ``transformer.cached_kv`` and
``transformer.cached_gen_rope_inputs``. For launch-bound GEN workloads (such as
T2I and short clips where total GEN tokens <= 4096), steps 1..N repeat the
exact same GEN graph while only updating dynamic per-step inputs (``latents``,
``timestep``, and optional audio/action latents).

Between requests ``transformer.reset_cache()`` replaces ``cached_kv`` and
``cached_gen_rope_inputs`` with fresh allocations. To keep captured graphs
pointer-safe across requests and CFG phase transitions (e.g. batched B=2 CFG
dropping to B=1 conditional after the guidance cutoff), each graph entry owns
persistent static copies of the required ``cached_kv`` and
``cached_gen_rope_inputs`` tensors, temporarily binds them only during capture
(restoring the original dicts in a ``finally`` block), and refreshes them once
whenever the request generation or cache tensor identity changes.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from sglang.multimodal_gen.runtime.managers.forward_context import (
    request_allows_lossless,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Capture launch-bound GEN shapes (T2I up to 1280x1280 B=2 and short clips)
# while skipping large GPU-saturated T2V sequences where eager execution already
# saturates the GPU and graph-pool memory yields no latency gain.
COSMOS3_GEN_GRAPH_MAX_TOKENS = 4096
COSMOS3_GEN_GRAPH_MAX_ENTRIES = 16

_OPTIONAL_TENSOR_NAMES = (
    "noisy_frame_mask",
    "sound_latents",
    "action_latents",
    "action_domain_ids",
    "action_noisy_mask",
)


def _tensor_sig(t: torch.Tensor | None) -> tuple[Any, ...] | None:
    if t is None:
        return None
    return (tuple(t.shape), t.dtype, t.device)


def _clone_output(
    out: torch.Tensor | tuple[torch.Tensor, ...],
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    if isinstance(out, tuple):
        return tuple(t.clone() for t in out)
    return out.clone()


@dataclass
class _Cosmos3GenGraphEntry:
    graph: torch.cuda.CUDAGraph
    static_inputs: dict[str, torch.Tensor]
    static_kv: dict[str, list[tuple[torch.Tensor, torch.Tensor]]]
    static_rope: dict[str, tuple[torch.Tensor, torch.Tensor]]
    static_output: torch.Tensor | tuple[torch.Tensor, ...]
    last_sync_token: tuple[Any, ...]


class Cosmos3GenGraphRunner:
    """Bounded LRU CUDA Graph cache for Cosmos3 GEN steps."""

    def __init__(
        self,
        *,
        max_gen_tokens: int = COSMOS3_GEN_GRAPH_MAX_TOKENS,
        max_entries: int = COSMOS3_GEN_GRAPH_MAX_ENTRIES,
    ) -> None:
        self.max_gen_tokens = max_gen_tokens
        self.max_entries = max_entries
        self._entries: OrderedDict[tuple[Any, ...], _Cosmos3GenGraphEntry] = (
            OrderedDict()
        )
        self._warmed_keys: set[tuple[Any, ...]] = set()
        self._failed_keys: set[tuple[Any, ...]] = set()
        self._pool: Any | None = None

    def clear(self) -> None:
        self._entries.clear()
        self._warmed_keys.clear()
        self._failed_keys.clear()
        self._pool = None

    @staticmethod
    def _resolve_cache_keys(
        cache_key: str,
        cfg_text_branches: Sequence[tuple[str, Any, Any, Any]] | None,
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]] | None:
        if cfg_text_branches is not None:
            if len(cfg_text_branches) != 2:
                return None
            b0_key = cfg_text_branches[0][0]
            b1_key = cfg_text_branches[1][0]
            combined_rope_key = f"__ragged__:{b0_key}:{b1_key}"
            kv_keys = tuple(dict.fromkeys((b0_key, b1_key)))
            required_rope_keys = tuple(
                dict.fromkeys((b0_key, b1_key, combined_rope_key))
            )
            static_rope_keys = (combined_rope_key,)
            return kv_keys, required_rope_keys, static_rope_keys
        return (cache_key,), (cache_key,), (cache_key,)

    @staticmethod
    def _compute_gen_tokens(
        transformer: nn.Module,
        hidden_states: torch.Tensor,
        sound_latents: torch.Tensor | None,
        action_latents: torch.Tensor | None,
    ) -> int:
        p = int(getattr(transformer, "latent_patch_size", 2))
        b, _, t_lat, h_lat, w_lat = hidden_states.shape
        hp = (h_lat + p - 1) // p
        wp = (w_lat + p - 1) // p
        tokens = b * t_lat * hp * wp
        if action_latents is not None:
            tokens += b * int(action_latents.shape[1])
        if sound_latents is not None:
            tokens += b * int(sound_latents.shape[2])
        return tokens

    @staticmethod
    def _build_warmup_key(
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        optional_tensors: dict[str, torch.Tensor | None],
        is_ragged_cfg: bool,
        transfer_share_vision_temporal_positions: bool,
    ) -> tuple[Any, ...]:
        return (
            _tensor_sig(hidden_states),
            _tensor_sig(timestep),
            tuple(_tensor_sig(optional_tensors[k]) for k in _OPTIONAL_TENSOR_NAMES),
            is_ragged_cfg,
            bool(transfer_share_vision_temporal_positions),
        )

    def mark_warmed(
        self,
        *,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        noisy_frame_mask: torch.Tensor | None,
        sound_latents: torch.Tensor | None,
        action_latents: torch.Tensor | None,
        action_domain_ids: torch.Tensor | None,
        action_noisy_mask: torch.Tensor | None,
        is_ragged_cfg: bool,
        transfer_share_vision_temporal_positions: bool,
    ) -> None:
        if not hidden_states.is_cuda or not timestep.is_cuda:
            return
        optional_tensors = {
            "noisy_frame_mask": noisy_frame_mask,
            "sound_latents": sound_latents,
            "action_latents": action_latents,
            "action_domain_ids": action_domain_ids,
            "action_noisy_mask": action_noisy_mask,
        }
        self._warmed_keys.add(
            self._build_warmup_key(
                hidden_states,
                timestep,
                optional_tensors,
                is_ragged_cfg,
                transfer_share_vision_temporal_positions,
            )
        )

    def _is_eligible(
        self,
        *,
        transformer: Any,
        server_args: Any | None,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        optional_tensors: dict[str, torch.Tensor | None],
        control_latents: Any | None,
        extra_kwargs: dict[str, Any],
    ) -> bool:
        if (
            not request_allows_lossless()
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or not current_platform.is_cuda()
            or current_platform.is_rocm()
            or current_platform.is_npu()
            or not isinstance(transformer, nn.Module)
            or not hidden_states.is_cuda
            or hidden_states.ndim != 5
            or not timestep.is_cuda
            or control_latents is not None
            or bool(extra_kwargs)
            or torch.cuda.is_current_stream_capturing()
        ):
            return False

        for tensor in optional_tensors.values():
            if tensor is not None and (
                not tensor.is_cuda or tensor.device != hidden_states.device
            ):
                return False

        if timestep.device != hidden_states.device:
            return False

        if (
            getattr(transformer, "_gen_layers_torch_compiled", False)
            or getattr(transformer, "step_precision_controller", None) is not None
            or getattr(transformer, "sp_size", 1) != 1
            or getattr(transformer, "tp_size", 1) != 1
            or bool(getattr(transformer, "layerwise_offload_managers", None))
            or bool(getattr(transformer, "_forward_hooks", None))
            or bool(getattr(transformer, "_forward_pre_hooks", None))
        ):
            return False

        gen_layers = getattr(transformer, "gen_layers", None)
        if isinstance(gen_layers, nn.ModuleList):
            for layer in gen_layers:
                if getattr(layer, "_forward_hooks", None) or getattr(
                    layer, "_forward_pre_hooks", None
                ):
                    return False

        if server_args is not None and (
            getattr(server_args, "enable_torch_compile", False)
            or getattr(server_args, "dit_layerwise_offload", False)
            or getattr(server_args, "dit_cpu_offload", False)
            or getattr(server_args, "use_fsdp_inference", False)
            or getattr(server_args, "lora_path", None) is not None
        ):
            return False

        gen_tokens = self._compute_gen_tokens(
            transformer,
            hidden_states,
            optional_tensors["sound_latents"],
            optional_tensors["action_latents"],
        )
        return 0 < gen_tokens <= self.max_gen_tokens

    def try_run(
        self,
        *,
        transformer: Any,
        server_args: Any | None,
        req_gen: int,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        fps: float,
        cache_key: str,
        noisy_frame_mask: torch.Tensor | None,
        sound_latents: torch.Tensor | None,
        action_latents: torch.Tensor | None,
        action_domain_ids: torch.Tensor | None,
        action_noisy_mask: torch.Tensor | None,
        action_fps: float | None,
        action_start_frame_offset: int,
        control_latents: Any | None,
        transfer_share_vision_temporal_positions: bool,
        cfg_text_branches: Sequence[tuple[str, Any, Any, Any]] | None,
        extra_kwargs: dict[str, Any],
        call_transformer: Callable[..., torch.Tensor | tuple[torch.Tensor, ...]],
    ) -> torch.Tensor | tuple[torch.Tensor, ...] | None:
        """Run a captured GEN graph or capture one; return ``None`` to fall back to eager."""
        optional_tensors = {
            "noisy_frame_mask": noisy_frame_mask,
            "sound_latents": sound_latents,
            "action_latents": action_latents,
            "action_domain_ids": action_domain_ids,
            "action_noisy_mask": action_noisy_mask,
        }
        if not self._is_eligible(
            transformer=transformer,
            server_args=server_args,
            hidden_states=hidden_states,
            timestep=timestep,
            optional_tensors=optional_tensors,
            control_latents=control_latents,
            extra_kwargs=extra_kwargs,
        ):
            return None

        resolved = self._resolve_cache_keys(cache_key, cfg_text_branches)
        if resolved is None:
            return None
        kv_keys, required_rope_keys, static_rope_keys = resolved

        cached_kv = getattr(transformer, "cached_kv", None)
        cached_rope = getattr(transformer, "cached_gen_rope_inputs", None)
        if not isinstance(cached_kv, dict) or not isinstance(cached_rope, dict):
            return None

        device = hidden_states.device
        for k in kv_keys:
            layers_kv = cached_kv.get(k)
            if not isinstance(layers_kv, list) or not layers_kv:
                return None
            for pair in layers_kv:
                if (
                    not isinstance(pair, tuple)
                    or len(pair) != 2
                    or not isinstance(pair[0], torch.Tensor)
                    or not isinstance(pair[1], torch.Tensor)
                    or pair[0].device != device
                    or pair[1].device != device
                ):
                    return None

        for rk in required_rope_keys:
            rope_pair = cached_rope.get(rk)
            if (
                not isinstance(rope_pair, tuple)
                or len(rope_pair) != 2
                or not isinstance(rope_pair[0], torch.Tensor)
                or not isinstance(rope_pair[1], torch.Tensor)
                or rope_pair[0].device != device
                or rope_pair[1].device != device
            ):
                return None

        kv_sig = tuple(
            (
                k,
                len(cached_kv[k]),
                tuple(
                    (tuple(ku.shape), ku.dtype, tuple(vu.shape), vu.dtype)
                    for ku, vu in cached_kv[k]
                ),
            )
            for k in kv_keys
        )
        rope_sig = tuple(
            (
                rk,
                tuple(cached_rope[rk][0].shape),
                cached_rope[rk][0].dtype,
                tuple(cached_rope[rk][1].shape),
                cached_rope[rk][1].dtype,
            )
            for rk in static_rope_keys
        )
        graph_key = (
            _tensor_sig(hidden_states),
            _tensor_sig(timestep),
            tuple(_tensor_sig(optional_tensors[k]) for k in _OPTIONAL_TENSOR_NAMES),
            cache_key,
            kv_keys,
            static_rope_keys,
            round(float(fps), 4),
            bool(transfer_share_vision_temporal_positions),
            int(action_start_frame_offset),
            round(float(action_fps), 4) if action_fps is not None else None,
            kv_sig,
            rope_sig,
        )
        if graph_key in self._failed_keys:
            return None

        sync_token = (
            req_gen,
            id(cached_kv),
            id(cached_rope),
            tuple(id(cached_kv[k][0][0]) for k in kv_keys),
            tuple(id(cached_rope[rk][0]) for rk in static_rope_keys),
        )

        entry = self._entries.get(graph_key)
        if entry is not None:
            self._entries.move_to_end(graph_key)
            if entry.last_sync_token != sync_token:
                for k in kv_keys:
                    for (dst_k, dst_v), (src_k, src_v) in zip(
                        entry.static_kv[k], cached_kv[k]
                    ):
                        dst_k.copy_(src_k)
                        dst_v.copy_(src_v)
                for rk in static_rope_keys:
                    dst_cs, dst_pos = entry.static_rope[rk]
                    src_cs, src_pos = cached_rope[rk]
                    dst_cs.copy_(src_cs)
                    dst_pos.copy_(src_pos)
                entry.last_sync_token = sync_token

            entry.static_inputs["hidden_states"].copy_(hidden_states)
            entry.static_inputs["timestep"].copy_(timestep)
            for name in _OPTIONAL_TENSOR_NAMES:
                src = optional_tensors[name]
                if src is not None:
                    entry.static_inputs[name].copy_(src)

            entry.graph.replay()
            return _clone_output(entry.static_output)

        warmup_key = self._build_warmup_key(
            hidden_states,
            timestep,
            optional_tensors,
            cfg_text_branches is not None,
            transfer_share_vision_temporal_positions,
        )
        if warmup_key not in self._warmed_keys:
            return None

        # Capture a fresh graph entry while keeping transformer.cached_kv and
        # transformer.cached_gen_rope_inputs restored once capture completes.
        static_inputs: dict[str, torch.Tensor] = {
            "hidden_states": hidden_states.detach().clone(),
            "timestep": timestep.detach().clone(),
        }
        for name in _OPTIONAL_TENSOR_NAMES:
            src = optional_tensors[name]
            if src is not None:
                static_inputs[name] = src.detach().clone()

        static_kv: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {
            k: [(ku.detach().clone(), vu.detach().clone()) for ku, vu in cached_kv[k]]
            for k in kv_keys
        }
        static_rope: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
            rk: (
                cached_rope[rk][0].detach().clone(),
                cached_rope[rk][1].detach().clone(),
            )
            for rk in static_rope_keys
        }

        if len(self._entries) >= self.max_entries:
            self._entries.popitem(last=False)

        saved_kv = {k: cached_kv[k] for k in kv_keys}
        saved_rope = {rk: cached_rope[rk] for rk in static_rope_keys}

        try:
            with torch.cuda.device(device):
                if self._pool is None:
                    self._pool = torch.cuda.graph_pool_handle()
                for k in kv_keys:
                    cached_kv[k] = static_kv[k]
                for rk in static_rope_keys:
                    cached_rope[rk] = static_rope[rk]

                torch.cuda.current_stream(device).synchronize()
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg, pool=self._pool):
                    static_output = call_transformer(
                        hidden_states=static_inputs["hidden_states"],
                        timestep=static_inputs["timestep"],
                        noisy_frame_mask=static_inputs.get("noisy_frame_mask"),
                        sound_latents=static_inputs.get("sound_latents"),
                        action_latents=static_inputs.get("action_latents"),
                        action_domain_ids=static_inputs.get("action_domain_ids"),
                        action_noisy_mask=static_inputs.get("action_noisy_mask"),
                    )
        except Exception as exc:
            logger.debug(
                "Cosmos3 GEN CUDA Graph capture failed (%s); falling back to eager.",
                exc,
            )
            self._failed_keys.add(graph_key)
            return None
        finally:
            for k in kv_keys:
                cached_kv[k] = saved_kv[k]
            for rk in static_rope_keys:
                cached_rope[rk] = saved_rope[rk]

        entry = _Cosmos3GenGraphEntry(
            graph=cg,
            static_inputs=static_inputs,
            static_kv=static_kv,
            static_rope=static_rope,
            static_output=static_output,
            last_sync_token=sync_token,
        )
        self._entries[graph_key] = entry
        entry.graph.replay()
        return _clone_output(entry.static_output)

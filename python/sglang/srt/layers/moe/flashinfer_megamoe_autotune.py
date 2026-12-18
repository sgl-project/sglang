# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Startup tuning and immutable capacity profiles for FlashInfer MegaMoE."""

from __future__ import annotations

import enum
import json
import logging
import os
from bisect import bisect_left
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from functools import cache, cached_property
from typing import Any

import torch

logger = logging.getLogger(__name__)


@dataclass
class _AutotuneContext:
    decode_num_tokens: int
    prefill_num_tokens: int
    tuner: Any
    # The managed store keeps knobs as FlashInfer protocol records, written as
    # they are tuned; the JSON cache keeps them as namespaced records, saved
    # when the context exits.
    managed: bool
    records: dict
    dirty: bool = False

    def lookup(self, key: str):
        if self.managed:
            return self.tuner.get_protocol_record(_CACHE_NAMESPACE, key)
        return self.records.get(key)

    def publish(self, key: str, knobs: dict) -> None:
        if self.lookup(key) == knobs:
            return
        if self.managed:
            self.tuner.publish_protocol_record(
                _CACHE_NAMESPACE, key, knobs, persist=True
            )
        else:
            self.records[key] = knobs
            self.dirty = True


_active_context: _AutotuneContext | None = None
# Keep direct knob records separate from the legacy native cache-file payloads.
_CACHE_NAMESPACE = "sglang_flashinfer_megamoe_knobs"


@contextmanager
def megamoe_autotune_context(
    decode_num_tokens: int,
    prefill_num_tokens: int,
    *,
    managed: bool,
):
    """Prepare profiles inside the engine's pre-capture FlashInfer autotune pass."""
    from flashinfer.autotuner import AutoTuner

    global _active_context
    tuner = AutoTuner.get()
    previous = _active_context
    context = _AutotuneContext(
        decode_num_tokens,
        prefill_num_tokens,
        tuner,
        managed,
        {} if managed else tuner.get_namespaced_records(_CACHE_NAMESPACE),
    )
    _active_context = context
    try:
        yield
    finally:
        _active_context = previous
        if context.dirty:
            tuner.publish_namespaced_records(_CACHE_NAMESPACE, context.records)


def forward_megamoe(mega, tensors, workspace=None):
    if mega.supports_output_view:
        return mega.forward(tensors, workspace=workspace, return_workspace_view=True)
    return mega.forward(tensors, workspace=workspace)


@cache
def _log_decode_workspace_skipped() -> None:
    logger.info(
        "SGLANG_FLASHINFER_MEGAMOE_DECODE_MAX_TOKENS_PER_RANK is unused: "
        "MegaMoE startup autotuning already prepares small-capacity profiles."
    )


def _capacities(limit: int) -> list[int]:
    limit = max(1, limit)
    return sorted({1 << i for i in range(limit.bit_length())} | {limit})


def _profile_inputs(tensors, capacity: int, num_experts: int):
    count = tensors.num_tokens
    if count:

        def resize(tensor):
            if capacity <= count:
                return tensor[:capacity]
            return tensor.repeat(
                ((capacity + count - 1) // count,) + (1,) * (tensor.ndim - 1)
            )[:capacity]

        hidden = resize(tensors.hidden_states)
        ids = resize(tensors.topk_ids)
        scores = resize(tensors.topk_weights)
        scales = resize(tensors.scales) if tensors.scales is not None else None
    else:
        # Idle ranks still enter every collective tuning iteration.
        hidden = tensors.hidden_states.new_zeros(
            (capacity, tensors.hidden_states.shape[1])
        )
        top_k = tensors.topk_ids.shape[1]
        ids = (
            torch.arange(
                capacity * top_k, dtype=tensors.topk_ids.dtype, device=hidden.device
            ).reshape(capacity, top_k)
            % num_experts
        )
        scores = tensors.topk_weights.new_full((capacity, top_k), 1.0 / top_k)
        scales = (
            tensors.scales.new_ones((capacity, *tensors.scales.shape[1:]))
            if tensors.scales is not None
            else None
        )
    return replace(
        tensors, hidden_states=hidden, topk_ids=ids, topk_weights=scores, scales=scales
    )


def _valid_knobs(knobs) -> bool:
    return isinstance(knobs, dict) and bool(knobs)


def _create_workspace_group(mega, profiles):
    create_group = getattr(mega, "create_workspace_group", None)
    if create_group is None:
        raise RuntimeError(
            "SGLANG_FLASHINFER_MEGAMOE_SHARE_SCRATCH requires "
            "FlashInfer with MoEEpMegaLayer.create_workspace_group support"
        )
    return create_group(profiles)


class MegaMoeTunedForward:
    """Own public workspace handles; FlashInfer pools their storage across layers.

    The caller installs this for backends with prepared weights and default
    ``knobs=None``. Preparation must precede ordinary forwarding and capture.
    """

    def __init__(
        self,
        bootstrap,
        fleet_params,
        backend,
        *,
        decode_max_tokens_per_rank=0,
        share_scratch=False,
    ):
        if backend.megakernel.knobs is not None:
            raise ValueError("MegaMoE startup tuning requires knobs=None")
        if backend.preprocess_weights or backend.transformed_weights is None:
            raise ValueError("MegaMoE startup tuning requires prepared weights")
        self.bootstrap = bootstrap
        self.fleet_params = fleet_params
        self.backend = backend
        self.workspaces: dict[int, Any] = {}
        self._fallback_used = False
        self._profile_capacities: tuple[int, ...] = ()
        # Optional smaller profile for decode-only forwards when startup tuning
        # does not run; 0 means none.
        self._decode_max_tokens_per_rank = decode_max_tokens_per_rank
        self._decode_workspace = None
        self._main_workspace = None
        self._share_scratch = share_scratch

    def _common_tokens(self, tensors) -> int:
        if self.bootstrap.world_size == 1:
            return tensors.num_tokens
        from sglang.srt.layers.dp_attention import get_dp_global_num_tokens

        counts = get_dp_global_num_tokens()
        if counts is None:
            raise RuntimeError(
                "MegaMoE workspace selection requires synchronized DP token counts"
            )
        return max(counts, default=0)

    def _untuned_workspace(self, mega, tensors):
        """The decode workspace if no DP rank extends and every rank fits, else None.

        MegaMoE is a lockstep collective, so the choice reads only DP-synchronized
        state; the token bound also keeps prefill-sized extend=False forwards out.
        """
        if not self._decode_max_tokens_per_rank:
            return None
        if self._decode_workspace is None:
            # Creation is an EP collective: every rank runs this first untuned
            # forward eagerly, and startup tuning refuses to follow it.
            if self._share_scratch:
                profiles = [
                    {"max_tokens_per_rank": self._decode_max_tokens_per_rank},
                    {"max_tokens_per_rank": self.fleet_params.max_tokens_per_rank},
                ]
                self._decode_workspace, self._main_workspace = _create_workspace_group(
                    mega, profiles
                )
            else:
                self._decode_workspace = mega.create_workspace(
                    self._decode_max_tokens_per_rank
                )
        from sglang.srt.layers.dp_attention import get_is_extend_in_batch

        if get_is_extend_in_batch():
            return self._main_workspace
        if self._common_tokens(tensors) > self._decode_max_tokens_per_rank:
            return self._main_workspace
        return self._decode_workspace

    @cached_property
    def _geometry_key(self) -> str:
        config = {}
        for item in fields(self.backend.megakernel):
            # Per-layer scale values do not change the pooled kernel geometry.
            if item.name in (
                "knobs",
                "input_norm_const",
                "fc1_norm_const",
                "fc1_alpha",
                "fc2_alpha",
            ):
                continue
            value = getattr(self.backend.megakernel, item.name)
            if isinstance(value, enum.Enum):
                # Enum fields (e.g. finalize_mode) are not JSON-serializable;
                # .name stays stable across processes for the cached key.
                config[item.name] = value.name
            elif is_dataclass(value):
                # A nested config, such as a fused shared expert, selects a
                # different kernel and is not JSON-serializable as an object.
                config[item.name] = asdict(value)
            elif not isinstance(value, torch.Tensor):
                config[item.name] = value
        # The enclosing flashinfer.autotune context validates runtime/compiler
        # metadata. This key only adds the MegaMoE configuration and geometry.
        return json.dumps(
            {
                "torch": torch.__version__,
                "mega_use_ncu": os.environ.get("MEGA_USE_NCU", "0"),
                "config": config,
                "world_size": self.bootstrap.world_size,
                "hidden": self.fleet_params.token_hidden_size,
                "num_experts": self.fleet_params.num_experts,
            },
            sort_keys=True,
        )

    def _broadcast(self, value):
        if self.bootstrap.world_size == 1:
            return value
        import torch.distributed as dist

        group = self.bootstrap.process_group
        values = [value]
        dist.broadcast_object_list(values, group=group, group_src=0)
        return values[0]

    def _tune(self, tensors, capacity: int):
        from flashinfer.moe_ep import MoEEpMegaLayer

        backend = replace(
            self.backend, megakernel=replace(self.backend.megakernel, knobs="auto")
        )
        temporary = MoEEpMegaLayer(
            bootstrap=self.bootstrap,
            fleet_params=replace(self.fleet_params, max_tokens_per_rank=capacity),
            weights=None,
            backend=backend,
        )
        try:
            temporary.warmup(tensors)
            knobs = temporary.get_tuned_knobs()
        finally:
            temporary.destroy()
        knobs = self._broadcast(knobs)
        if not _valid_knobs(knobs):
            raise RuntimeError("MegaMoE autotune did not return its selected knobs")
        return knobs

    def _profile_options(self, mega, inputs, capacity: int) -> dict:
        if hasattr(self.backend.megakernel, "kernel_variant"):
            tune_workspace = getattr(mega, "tune_workspace", None)
            if tune_workspace is None:
                raise RuntimeError(
                    "FlashInfer MegaMoE startup tuning requires MoEEpMegaLayer.tune_workspace"
                )
            config = tune_workspace(inputs, capacity, kernel_variant="auto")
            if config is None:
                return {}
            return {"kernel_variant": config.kernel_variant, "knobs": config.knobs}

        context = _active_context
        assert context is not None
        profile_key = f"{self._geometry_key}:{capacity}"
        # Rank zero decides whether every EP rank reuses or tunes this profile.
        # The context records also deduplicate layers with the same geometry.
        knobs = self._broadcast(
            context.lookup(profile_key) if self.bootstrap.rank == 0 else None
        )
        if not _valid_knobs(knobs):
            knobs = self._tune(inputs, capacity)
            if self.bootstrap.rank == 0:
                logger.info("MegaMoE tuned: capacity=%s, knobs=%s", capacity, knobs)
        context.publish(profile_key, knobs)
        # Restore tuple-valued knobs after AutoTuner's JSON round trip, as
        # FlashInfer's native cache loader does.
        knobs = {
            key: tuple(value) if isinstance(value, list) else value
            for key, value in knobs.items()
        }
        return {"knobs": knobs}

    def _prepare_profiles(self, mega, tensors, capacities: list[int]) -> None:
        workspaces = {}
        profiles = []
        num_experts = self.fleet_params.num_experts
        warmup_inputs = _profile_inputs(tensors, 1, num_experts)
        share_scratch = self._share_scratch and len(capacities) > 1
        try:
            for capacity in capacities:
                inputs = _profile_inputs(tensors, capacity, num_experts)
                options = self._profile_options(mega, inputs, capacity)
                if share_scratch:
                    profiles.append({"max_tokens_per_rank": capacity, **options})
                else:
                    workspace = mega.create_workspace(capacity, **options)
                    workspaces[capacity] = workspace
                    mega.warmup(warmup_inputs, workspace=workspace)
            if share_scratch:
                handles = _create_workspace_group(mega, profiles)
                workspaces.update(zip(capacities, handles, strict=True))
                for workspace in workspaces.values():
                    mega.warmup(warmup_inputs, workspace=workspace)
        except Exception:
            for workspace in reversed(workspaces.values()):
                workspace.destroy()
            raise
        self.workspaces = workspaces
        self._profile_capacities = tuple(workspaces)

    def __call__(self, mega, tensors):
        context = _active_context
        if context is None and not self.workspaces:
            self._fallback_used = True
            return forward_megamoe(
                mega, tensors, self._untuned_workspace(mega, tensors)
            )
        if context is not None and not self.workspaces:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "MegaMoE autotune must complete before CUDA graph capture"
                )
            if self._fallback_used:
                raise RuntimeError(
                    "MegaMoE autotune must precede its first ordinary forward"
                )
            import torch.distributed as dist

            if dist.is_initialized():
                group = self.bootstrap.process_group
                if (
                    dist.get_world_size(group) != self.bootstrap.world_size
                    or dist.get_rank(group) != self.bootstrap.rank
                ):
                    raise RuntimeError(
                        "FlashInfer MegaMoE startup tuning requires bootstrap "
                        "rank/world_size to match its EP process group"
                    )
            if self._decode_max_tokens_per_rank:
                _log_decode_workspace_skipped()
            # The startup dummy can be much larger than captured decode batches.
            # Keep small-N profiles bounded by decode, plus one prefill profile.
            capacities = set(_capacities(context.decode_num_tokens))
            capacities.add(context.prefill_num_tokens)
            self._prepare_profiles(mega, tensors, sorted(capacities))

        count = self._common_tokens(tensors)
        index = bisect_left(self._profile_capacities, count)
        if index < len(self._profile_capacities):
            return forward_megamoe(
                mega, tensors, self.workspaces[self._profile_capacities[index]]
            )
        raise ValueError(
            f"MegaMoE received {count} tokens per rank, exceeding its prepared "
            f"decode/prefill capacity {max(self.workspaces)}"
        )

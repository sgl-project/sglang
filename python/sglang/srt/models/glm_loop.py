# Copyright 2023-2024 SGLang Team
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
"""GLM LoopLM: the GLM-5 DSA/MLA MoE backbone run as repeated layer cycles.

The checkpoint's loop region is executed ``loop_cycles`` times. Each repeat is
its own effective layer slot with its own KV cache layer, sharing every
parameter with the first cycle (see ``configs/glm_loop``). A cycle's output is
blended back into its input by a per-token damp gate, and later cycles reuse
the Top-K the paired cycle-0 slot selected instead of running the indexer.
"""

from __future__ import annotations

import copy
import logging
import re
from typing import Iterable, Iterator, List, Optional, Tuple, Union

import torch
from torch import nn

from sglang.srt.configs.glm_loop import (
    LAYER_NAME_RE,
    GlmLoopConfig,
    GlmLoopLayout,
    GlmLoopStage,
    GlmLoopTextConfig,
    normalize_glm_loop_weight_name,
    resolve_glm_loop_layout,
    resolve_glm_loop_stage,
)
from sglang.srt.configs.model_config import dsa_layer_skips_topk, get_dsa_index_topk
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.layers.attention.dsa.dsa_loop import (
    CurrentBankWindow,
    PaddedQueryBuffer,
)
from sglang.srt.layers.cp.base import get_cp_strategy
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.logits_processor import get_in_autotune_dummy_run
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.modelopt_quant import ModelOptMixedPrecisionConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.forward_context import get_kv_layers
from sglang.srt.models.glm5_next import (
    Glm5NextDecoderLayer,
    Glm5NextForConditionalGeneration,
    Glm5NextModel,
)
from sglang.srt.models.glm_loop_pipeline import (
    CYCLE_BETA,
    CYCLE_INPUT,
    LoopHandoff,
    cycle0_topk_anchors,
)
from sglang.srt.runtime_context import get_parallel, get_platform

logger = logging.getLogger(__name__)

# `loop_region_gate_<region>_<cycle>`: region 1 is the single loop region of
# this generation; cycle indexes the damp gate of that cycle.
_GATE_RE = re.compile(r"^loop_region_gate_(\d+)_(\d+)\.(weight|bias)$")
_DAMP_GATE_RE = re.compile(r"^model\.loop_damp_gates\.(\d+)\.(weight|bias)$")


def remap_glm_loop_weight_name(name: str, layout: GlmLoopLayout) -> Optional[str]:
    """Map one checkpoint tensor name into the expanded-slot namespace.

    Returns ``None`` for the target-side MTP/NextN keys (physical layer id at
    or past ``physical_layers``); they are filtered before the coda shift, so
    a physical layer 78 cannot masquerade as effective slot 78 (a later-cycle
    slot).
    """
    name = normalize_glm_loop_weight_name(name)

    gate_match = _GATE_RE.match(name)
    if gate_match is not None:
        region, cycle, param = gate_match.groups()
        if int(region) != 1:
            raise ValueError(f"GLM LoopLM gate region must be 1, got {name!r}")
        if int(cycle) >= layout.cycles:
            raise ValueError(
                f"GLM LoopLM gate cycle {cycle} exceeds loop_cycles="
                f"{layout.cycles} in {name!r}"
            )
        return f"model.loop_damp_gates.{cycle}.{param}"

    layer_match = LAYER_NAME_RE.match(name)
    if layer_match is None:
        return name
    physical, suffix = int(layer_match.group(1)), layer_match.group(2)
    if physical >= layout.physical_layers:
        return None
    first_coda_physical = layout.first_cycle_start + layout.loop_layers
    if physical >= first_coda_physical:
        return f"model.layers.{physical + layout.coda_shift}.{suffix}"
    return name


def stage_weight_name(
    name: str, *, layout: GlmLoopLayout, stage: GlmLoopStage
) -> Optional[str]:
    """The local parameter a remapped tensor fills on this pipeline stage, or
    ``None``. A stage without a layer's cycle-0 slot loads its first later one."""
    layer_match = LAYER_NAME_RE.match(name)
    if layer_match is None:
        return name
    slot, suffix = int(layer_match.group(1)), layer_match.group(2)
    local = stage.first_local.get(layout.effective_to_physical[slot])
    if local is None:
        return None
    # A later cycle reuses cycle 0's Top-K and builds no indexer.
    if local != slot and suffix.startswith("self_attn.indexer."):
        return None
    return f"model.layers.{local}.{suffix}"


def iter_glm_loop_weights(
    weights: Iterable[Tuple[str, object]], layout: GlmLoopLayout
) -> Iterator[Tuple[str, object]]:
    """Wrap a ``(name, tensor)`` iterator with LoopLM name remapping."""
    for name, loaded_weight in weights:
        remapped = remap_glm_loop_weight_name(name, layout)
        if remapped is None:
            continue
        yield remapped, loaded_weight


_WHOLE_LAYER_RE = re.compile(r"^model\.layers\.(\d+)$")


def expand_glm_loop_quantization(quant_config, layout: GlmLoopLayout):
    if not isinstance(quant_config, ModelOptMixedPrecisionConfig):
        return quant_config
    destinations = {}
    for destination, source in layout.alias_pairs:
        destinations.setdefault(source, []).append(destination)

    def expanded(entries):
        for name, value in entries:
            whole_layer = _WHOLE_LAYER_RE.match(normalize_glm_loop_weight_name(name))
            if whole_layer is not None:
                physical = int(whole_layer.group(1))
                for slot, source in enumerate(layout.effective_to_physical):
                    if source == physical:
                        yield f"model.layers.{slot}", value
                continue
            name = remap_glm_loop_weight_name(name, layout)
            if name is None:
                continue
            yield name, value
            match = LAYER_NAME_RE.match(name)
            if match is not None:
                for destination in destinations.get(int(match.group(1)), ()):
                    yield f"model.layers.{destination}.{match.group(2)}", value

    quant_config = copy.copy(quant_config)
    quant_config.quantized_layers = dict(
        expanded(quant_config.quantized_layers.items())
    )
    quant_config.exclude_modules = list(
        dict(expanded((name, None) for name in quant_config.exclude_modules))
    )
    return quant_config


def iter_glm_loop_nextn_weights(
    weights: Iterable[Tuple[str, object]], layout: GlmLoopLayout
) -> Iterator[Tuple[str, object]]:
    """Keep only the MTP/NextN layer, renamed to the draft's own layer id.

    The draft module is built as a single layer, so the checkpoint's physical
    MTP id becomes the effective id the draft was constructed with.
    """
    prefix = f"model.layers.{layout.physical_layers}."
    effective_prefix = f"model.layers.{layout.effective_layers}."
    for name, loaded_weight in weights:
        normalized = normalize_glm_loop_weight_name(name)
        if normalized.startswith(prefix):
            yield effective_prefix + normalized[len(prefix) :], loaded_weight


def glm_loop_damp_gate_cycles(weight_names: Iterable[str]) -> set:
    """Cycles whose damp gate the checkpoint supplies, by remapped name."""
    seen: dict = {}
    for name in weight_names:
        match = _DAMP_GATE_RE.match(name)
        if match is not None:
            seen.setdefault(int(match.group(1)), set()).add(match.group(2))
    complete = set()
    for cycle, params in seen.items():
        if params != {"weight", "bias"}:
            raise ValueError(
                f"GLM LoopLM damp gate {cycle} is incomplete: loaded "
                f"{sorted(params)}, need weight and bias"
            )
        complete.add(cycle)
    return complete


class GlmLoopState:
    """Per-forward state shared by the slots of one loop pass.

    ``cycle0_topk[offset]`` is the Top-K that cycle-0's slot at ``offset``
    attended; the paired later-cycle slots read it instead of running the
    indexer. ``cycle_input`` and ``beta`` carry the damp blend across a region,
    ``current_bank`` holds the window slots every later cycle attends,
    ``query_buffer`` the head-padded query every slot assembles its MLA query in,
    and ``incoming_kv`` the cycle-0 KV rows an earlier pipeline stage sent.
    """

    __slots__ = (
        "cycle0_topk",
        "cycle_input",
        "beta",
        "current_bank",
        "query_buffer",
        "incoming_kv",
    )

    def __init__(self, layout: GlmLoopLayout, *, first_later_slot: Optional[int]):
        self.cycle0_topk: List[Optional[torch.Tensor]] = [None] * layout.loop_layers
        self.cycle_input: Optional[torch.Tensor] = None
        self.beta: Optional[torch.Tensor] = None
        # The first later-cycle slot builds the window the others reuse.
        self.current_bank = CurrentBankWindow(builder_layer_id=first_later_slot)
        self.query_buffer = PaddedQueryBuffer()
        self.incoming_kv: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self.cycle0_topk = [None] * len(self.cycle0_topk)
        self.cycle_input = None
        self.beta = None
        self.current_bank.reset()
        self.query_buffer.reset()
        self.incoming_kv = None


class GlmLoopSlot:
    """One effective slot's part in the Top-K schedule.

    A prelude or coda slot keeps the plain adjacent chain. A cycle-0 slot
    publishes the Top-K it attended for its paired later-cycle slots, and a
    later-cycle slot reads that instead of running the indexer.
    """

    __slots__ = (
        "_state",
        "_offset",
        "_index_topk",
        "_slot",
        "is_cycle0",
        "is_later_cycle",
        "_is_last_cycle",
    )

    def __init__(
        self,
        state: GlmLoopState,
        *,
        slot: int,
        offset: int = 0,
        index_topk: int = 0,
        is_cycle0: bool = False,
        is_later_cycle: bool = False,
        is_last_cycle: bool = False,
    ):
        self._state = state
        self._slot = slot
        self._offset = offset
        self._index_topk = index_topk
        self.is_cycle0 = is_cycle0
        self.is_later_cycle = is_later_cycle
        self._is_last_cycle = is_last_cycle

    def before(self, prev_topk_indices: Optional[torch.Tensor]):
        """The Top-K this slot attends: its paired snapshot, or the chain's."""
        if not self.is_later_cycle:
            return prev_topk_indices
        paired = self._state.cycle0_topk[self._offset]
        if paired is None:
            raise RuntimeError(
                f"GLM LoopLM slot {self._slot} has no cycle-0 Top-K to reuse "
                f"for loop offset {self._offset}"
            )
        return paired

    def after(
        self,
        topk_indices: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ):
        """The Top-K this slot hands to the next one, publishing cycle 0's."""
        if self.is_cycle0:
            anchor = _cycle0_topk(
                topk_indices,
                forward_batch=forward_batch,
                index_topk=self._index_topk,
                slot=self._slot,
            )
            self._state.cycle0_topk[self._offset] = anchor
            return anchor
        if not self.is_later_cycle:
            return topk_indices
        # The value a later cycle produces is never the next slot's input: its
        # successor is either another paired slot or a full indexer layer.
        paired = self._state.cycle0_topk[self._offset]
        if self._is_last_cycle:
            self._state.cycle0_topk[self._offset] = None
        return paired


def damp_beta(gate: nn.Module, cycle_input: torch.Tensor) -> torch.Tensor:
    """Per-token damp coefficient ``beta = sigmoid(gate(rms_norm(x)))``.

    The RMSNorm before the gate is parameter-free and takes no explicit eps,
    matching the training reference (torch picks the dtype default rather than
    the transformer's rms_norm_eps).
    """
    gate_input = torch.nn.functional.rms_norm(cycle_input, (cycle_input.size(-1),))
    return torch.sigmoid(gate(gate_input))


def blend_cycle_output(
    cycle_output: torch.Tensor,
    cycle_input: Optional[torch.Tensor],
    beta: Optional[torch.Tensor],
) -> torch.Tensor:
    """Commit one loop cycle: ``x_{k+1} = x_k + beta_k * (z_k - x_k)``."""
    if cycle_input is None or beta is None:
        raise RuntimeError("GLM LoopLM cycle commit is missing its input or beta")
    return cycle_input + beta * (cycle_output - cycle_input)


def attach_padded_query_buffer(attn: nn.Module, buffer: PaddedQueryBuffer) -> None:
    """Let an MLA slot assemble its query in ``buffer`` whenever its sparse
    kernel reads a head-padded query; other kernels keep the split q_nope/q_pe.
    Its decode-phase rows run the split-K sparse decode on flashmla_sparse."""
    attn.loop_query_buffer = buffer
    attn.attn_mqa.loop_padded_query = True
    attn.attn_mqa.loop_split_decode = True


def enable_small_m_gemv(layer: nn.Module) -> None:
    """Run the layer's few-row block-FP8 projections on fp8_block_gemv."""
    for module in layer.modules():
        if isinstance(module, LinearBase):
            module.fp8_small_m_gemv = True


def serve_block_fp8_experts_as_mxfp8(quant_config) -> None:
    """Default the 128x128 block-FP8 experts to MXFP8 on the TRT-LLM MoE when
    they are expert-parallel, unless the quantization config already decides;
    must precede the layers. Expert parallelism is the validated layout."""
    if quant_config is not None and quant_config.block_fp8_moe_as_mxfp8 is None:
        quant_config.block_fp8_moe_as_mxfp8 = get_parallel().moe_ep_size > 1


def alias_module_parameters(dst: nn.Module, src: nn.Module) -> None:
    """Point every registered Parameter of ``dst`` at ``src``'s Parameter.

    Only parameters are shared; the module objects (and so layer ids,
    RadixAttention state and KV cache layer ids) stay independent.
    ``remove_duplicate=False`` keeps every registration path, so a parameter
    reachable under two attribute names is aliased under both.
    """
    src_params = {
        name: parameter
        for name, parameter in src.named_parameters(remove_duplicate=False)
        if not (name.startswith("self_attn.indexer.") and dst.self_attn.indexer is None)
    }
    dst_params = dict(dst.named_parameters(remove_duplicate=False))
    if src_params.keys() != dst_params.keys():
        raise RuntimeError(
            "GLM LoopLM alias layers have different parameter trees: "
            f"src={sorted(src_params.keys())} dst={sorted(dst_params.keys())}"
        )
    for name, parameter in src_params.items():
        parent_name, _, leaf_name = name.rpartition(".")
        parent = dst.get_submodule(parent_name) if parent_name else dst
        setattr(parent, leaf_name, parameter)


def _sync_moe_correction_bias(layer: nn.Module) -> None:
    """Re-point the router-bias copies that ``named_parameters()`` cannot see.

    ``DeepseekV2MoE.__init__`` captures ``gate.e_score_correction_bias`` in the
    TopK config and, on a2a backends, as a plain ``.data`` reference. Both
    still point at the alias layer's own uninitialized tensor after
    ``alias_module_parameters``, and the loader never fills it: the
    later-cycle names never appear after the weight remap.
    """
    mlp = layer.mlp
    gate = getattr(mlp, "gate", None)
    gate_bias = getattr(gate, "e_score_correction_bias", None)
    if gate_bias is None:
        return
    topk = getattr(mlp, "topk", None)
    topk_config = getattr(topk, "topk_config", None)
    if topk_config is not None and topk_config.correction_bias is not None:
        topk_config.correction_bias = gate_bias
    if getattr(mlp, "correction_bias", None) is not None:
        mlp.correction_bias = gate_bias.data


# The stage hand-off fields that hold one row per token, by name: a producer
# may pad its rows (for example to its attention-TP width), so a field is a
# token field by its name and never by the size of its first dimension.
_TOKEN_ROW_FIELDS = (
    "hidden_states",
    "residual",
    "topk_indices",
    CYCLE_INPUT,
    CYCLE_BETA,
)
_TOKEN_ROW_PAD_VALUES = {"topk_indices": -1}


def _pad_token_rows(
    value: torch.Tensor, target_rows: int, *, fill_value: int = 0
) -> torch.Tensor:
    pad_rows = target_rows - value.shape[0]
    if pad_rows == 0:
        return value
    pad_shape = (pad_rows, *value.shape[1:])
    padding = (
        value.new_zeros(pad_shape)
        if fill_value == 0
        else torch.full(pad_shape, fill_value, dtype=value.dtype, device=value.device)
    )
    return torch.cat((value, padding), dim=0)


def _receiver_row_count(
    positions: Optional[torch.Tensor], forward_batch: Optional[ForwardBatch]
) -> Optional[int]:
    if positions is not None:
        return int(positions.shape[-1])
    if forward_batch is None:
        return None
    for attr in ("positions", "mrope_positions"):
        tensor = getattr(forward_batch, attr, None)
        if tensor is not None:
            return int(tensor.shape[-1])
    input_ids = getattr(forward_batch, "input_ids", None)
    if input_ids is not None:
        return int(input_ids.shape[0])
    return None


def _logical_row_count(forward_batch: Optional[ForwardBatch]) -> Optional[int]:
    if forward_batch is None:
        return None
    cp_meta = getattr(forward_batch, "attn_cp_metadata", None)
    if cp_meta is not None and getattr(cp_meta, "total_seq_lens", None) is not None:
        return int(cp_meta.total_seq_lens)
    for attr in ("_original_num_tokens", "global_num_token_non_padded_cpu"):
        count = getattr(forward_batch, attr, None)
        if count is not None:
            return int(count)
    return None


def _normalize_token_field(
    value: torch.Tensor,
    *,
    name: str,
    logical_rows: Optional[int],
    target_rows: int,
) -> torch.Tensor:
    incoming_rows = value.shape[0]
    if logical_rows is not None and incoming_rows < logical_rows:
        raise ValueError(
            f"PP hand-off field {name!r} has {incoming_rows} rows, "
            f"fewer than logical_rows={logical_rows}"
        )
    prefix_rows = (
        min(incoming_rows, target_rows)
        if logical_rows is None
        else min(logical_rows, target_rows)
    )
    if prefix_rows == incoming_rows == target_rows:
        return value
    trimmed = value[:prefix_rows]
    if prefix_rows == target_rows:
        return trimmed
    return _pad_token_rows(
        trimmed,
        target_rows,
        fill_value=_TOKEN_ROW_PAD_VALUES.get(name, 0),
    )


def _shard_query_rows(
    proxy: PPProxyTensors, forward_batch: ForwardBatch
) -> PPProxyTensors:
    # The previous stage sends every row; this CP rank keeps its query shard of
    # the logical rows and drops any padding the producer added.
    strategy = get_cp_strategy()
    rows = forward_batch.attn_cp_metadata.total_seq_lens
    sharded = {}
    for name, value in proxy.tensors.items():
        if name in _TOKEN_ROW_FIELDS and value is not None:
            if value.shape[0] < rows:
                raise ValueError(
                    f"PP hand-off field {name!r} has {value.shape[0]} rows, "
                    f"fewer than logical_rows={rows}"
                )
            sharded[name] = strategy.shard_hidden_states(value[:rows], forward_batch)
        else:
            sharded[name] = value
    return PPProxyTensors(sharded)


def _normalize_pipeline_input(
    proxy: PPProxyTensors,
    positions: Optional[torch.Tensor],
    forward_batch: Optional[ForwardBatch],
    *,
    shard_cp: bool,
) -> PPProxyTensors:
    if shard_cp:
        return _shard_query_rows(proxy, forward_batch)
    target_rows = _receiver_row_count(positions, forward_batch)
    if target_rows is None:
        return proxy
    logical_rows = _logical_row_count(forward_batch)
    updated = {}
    changed = False
    for name, value in proxy.tensors.items():
        if name in _TOKEN_ROW_FIELDS and value is not None:
            normalized = _normalize_token_field(
                value,
                name=name,
                logical_rows=logical_rows,
                target_rows=target_rows,
            )
            if normalized is not value:
                changed = True
            updated[name] = normalized
        else:
            updated[name] = value
    return PPProxyTensors(updated) if changed else proxy


def _gather_query_rows(proxy: PPProxyTensors, forward_batch: ForwardBatch) -> None:
    # The next stage runs without query shards: send every row in sequence order.
    strategy = get_cp_strategy()
    for name in _TOKEN_ROW_FIELDS:
        value = proxy.tensors.get(name)
        if value is not None:
            proxy.tensors[name] = strategy.gather_hidden_states(value, forward_batch)


class GlmLoopSharedSlots:
    """The loop's parameter sharing, as the loader's weight-sharing contract.

    The quantization postprocess must run once per physical layer: re-running
    it on an alias would transform the shared storage twice. Alias modules
    carry ``quantized_parameters_are_shared``, which the loader's module walk
    skips. :meth:`snapshot_sources` records the source modules before the
    postprocess and :meth:`rebind` then hands each alias whatever the
    postprocess changed: replaced Parameters, new scale buffers, and the plain
    attributes a kernel backend materializes once per layer.
    """

    def __init__(
        self, layers: nn.ModuleList, alias_pairs: Iterable[Tuple[int, int]]
    ) -> None:
        self._layers = layers
        self._alias_pairs = tuple(alias_pairs)
        self._source_states: Optional[dict] = None
        for dst_slot, _ in self._alias_pairs:
            for module in layers[dst_slot].modules():
                module.quantized_parameters_are_shared = True

    def snapshot_sources(self) -> None:
        """Record each quantized source module once the checkpoint is loaded."""
        self._source_states = {}
        for _, src_slot in self._alias_pairs:
            for src in self._layers[src_slot].modules():
                if getattr(src, "quant_method", None) is not None:
                    self._source_states[id(src)] = (
                        dict(vars(src)),
                        dict(vars(src.quant_method)),
                    )

    def rebind(self) -> None:
        if self._source_states is None:
            raise RuntimeError(
                "GLM LoopLM alias rebind needs the pre-postprocess snapshot "
                "that load_weights takes"
            )
        for dst_slot, src_slot in self._alias_pairs:
            src_layer, dst_layer = self._layers[src_slot], self._layers[dst_slot]
            # Later cycles reuse Top-K and have no indexer, even when their
            # paired cycle-0 layer owns one.
            for name, dst in dst_layer.named_modules():
                src = src_layer.get_submodule(name) if name else src_layer
                # Copy the registration dicts, not the module: layer ids,
                # streams and KV cache layer ids stay independent.
                dst._parameters = src._parameters.copy()
                if getattr(src, "quant_method", None) is None:
                    continue
                if type(src.quant_method) is not type(dst.quant_method):
                    raise RuntimeError(
                        f"GLM LoopLM quantization differs across aliases at {name}"
                    )
                dst._buffers = src._buffers.copy()
                dst._non_persistent_buffers_set = src._non_persistent_buffers_set.copy()
                module_state, method_state = self._source_states[id(src)]
                _mirror_changed_attributes(dst, src, module_state)
                _mirror_changed_attributes(
                    dst.quant_method, src.quant_method, method_state
                )
                dispatcher = getattr(dst, "dispatcher", None)
                if dispatcher is not None:
                    dispatcher.set_quant_config(src.dispatcher.quant_config)
            _sync_moe_correction_bias(dst_layer)
            _sync_mla_derived_tensors(dst_layer.self_attn, src_layer.self_attn)
        self._source_states = None


# Shared or re-registered by GlmLoopSharedSlots.rebind itself.
_MODULE_REGISTRIES = frozenset(
    ("_parameters", "_buffers", "_modules", "_non_persistent_buffers_set")
)


def _mirror_changed_attributes(dst, src, before: dict) -> None:
    """Give ``dst`` every plain attribute ``src`` gained or rebound since ``before``."""
    for key, value in vars(src).items():
        if key in _MODULE_REGISTRIES:
            continue
        if key not in before or before[key] is not value:
            vars(dst)[key] = value


def _sync_mla_derived_tensors(dst_attn: nn.Module, src_attn: nn.Module) -> None:
    """Share the post-load MLA tensors derived from ``kv_b_proj.weight``.

    The parent loader derives them only for slots whose weights appear in the
    checkpoint; an alias holds the shared ``kv_b_proj`` Parameter but its own
    derived tensors stay None.
    """
    for attr in ("w_kc", "w_vc", "w_scale", "w_scale_k", "w_scale_v"):
        setattr(dst_attn, attr, getattr(src_attn, attr))
    dst_attn.use_deep_gemm_bmm = src_attn.use_deep_gemm_bmm


class GlmLoopDecoderLayer(Glm5NextDecoderLayer):
    """One effective slot: a GLM-5-Next layer plus its loop role.

    The role is installed once after construction (see
    :meth:`GlmLoopModel._configure_loop_slots`); a prelude or coda slot keeps
    the plain behavior of the base layer.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loop_slot: Optional[GlmLoopSlot] = None
        self.loop_layout: Optional[GlmLoopLayout] = None
        self.loop_state: Optional[GlmLoopState] = None
        self.loop_damp_gates: Optional[nn.ModuleList] = None
        self.loop_region_entry = False

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator=None,
        gemm_output_zero_allocator=None,
        prev_topk_indices: Optional[torch.Tensor] = None,
        capture_output=None,
    ):
        if self.loop_region_entry:
            hidden_states = self._enter_region(hidden_states, forward_batch)
        attended_topk = self.loop_slot.before(prev_topk_indices)

        hidden_states, topk_indices = super().forward(
            positions,
            hidden_states,
            forward_batch,
            zero_allocator,
            gemm_output_zero_allocator,
            prev_topk_indices=attended_topk,
            capture_output=capture_output,
        )

        return hidden_states, self.loop_slot.after(topk_indices, forward_batch)

    def _enter_region(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        """Commit the previous region and open this one on a raw residual.

        The damp blend and the gate need the materialized residual stream, so
        the fused output/residual pair is folded first and the blended value
        becomes the next region's written residual.
        """
        layout, state = self.loop_layout, self.loop_state
        stream = residual_batch.stream_of(forward_batch)
        mode = forward_batch.forward_mode
        if (
            (stream.pending is None or stream.pending.update.is_plain_add)
            and get_parallel().attn_dp_size == 1
            and (mode.is_decode_or_idle() or mode.is_target_verify())
        ):
            from sglang.kernels.ops.elementwise.glm_loop_region_entry import (
                can_use_glm_loop_region_entry,
                glm_loop_region_entry,
            )
            from sglang.srt.batch_invariant_ops.batch_invariant_ops import (
                is_batch_invariant_mode_enabled,
            )
            from sglang.srt.layers.communication import ar_fusion
            from sglang.srt.layers.layer_boundary.fusions.moe_finalize import (
                MoeDeferredFinalize,
            )
            from sglang.srt.layers.layer_boundary.output import complete_owed
            from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
                can_fuse_all_reduce,
            )
            from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
                is_in_breakable_cuda_graph,
            )

            exported_hidden, residual = stream.export(hidden_states, takes_handoff=True)
            if isinstance(exported_hidden, MoeDeferredFinalize):
                tp = get_parallel().tp_size
                hidden_dim = int(exported_hidden.routed_output.shape[-1])
                if (
                    tp > 1
                    and exported_hidden.m <= 16
                    and exported_hidden.routed_output.dtype == torch.bfloat16
                    and (
                        exported_hidden.gated_shared_output is None
                        or exported_hidden.gated_shared_output.dtype == torch.bfloat16
                    )
                    and not is_in_breakable_cuda_graph()
                    and not is_batch_invariant_mode_enabled()
                    and ar_fusion.get_registered_comm(tp) is not None
                    and ar_fusion.prepushed_one_shot(tp, exported_hidden.m)
                    and can_fuse_all_reduce(exported_hidden.m, hidden_dim)
                ):
                    exported_hidden = ar_fusion.moe_finalize_all_reduce(
                        world_size=tp,
                        gemm2_out=exported_hidden.routed_output,
                        expanded_idx_to_permuted_idx=exported_hidden.permuted_indices.reshape(
                            -1
                        ),
                        expert_weights=exported_hidden.expert_weights,
                        shared_output=exported_hidden.gated_shared_output,
                        prefetch_metadata=exported_hidden.prefetch_metadata,
                    )
                else:
                    exported_hidden = complete_owed(exported_hidden)
            else:
                exported_hidden = complete_owed(exported_hidden)
            do_blend = self.layer_id != layout.first_cycle_start
            do_gate = self.layer_id < layout.first_coda_slot
            cycle_input = state.cycle_input if do_blend else None
            beta_in = state.beta if do_blend else None
            gate = (
                self.loop_damp_gates[layout.cycle_index(self.layer_id)]
                if do_gate
                else None
            )
            gate_w = gate.weight if gate is not None else None
            gate_b = gate.bias if gate is not None else None
            if (
                exported_hidden.shape[0] <= 16
                and not is_batch_invariant_mode_enabled()
                and can_use_glm_loop_region_entry(
                    exported_hidden, residual, cycle_input, beta_in, gate_w, gate_b
                )
            ):
                next_hidden, cycle_input_out, beta_out = glm_loop_region_entry(
                    exported_hidden,
                    residual=residual,
                    cycle_input=cycle_input,
                    beta_in=beta_in,
                    gate_w=gate_w,
                    gate_b=gate_b,
                )
                state.cycle_input = cycle_input_out
                state.beta = beta_out
                return residual_batch.set_written(next_hidden, forward_batch)
            if residual is not None:
                exported_hidden = exported_hidden + residual
            hidden_states = stream.write(exported_hidden)
        else:
            hidden_states = residual_batch.fold(hidden_states, forward_batch)

        if self.layer_id != layout.first_cycle_start:
            hidden_states = blend_cycle_output(
                hidden_states, state.cycle_input, state.beta
            )

        if self.layer_id < layout.first_coda_slot:
            cycle = layout.cycle_index(self.layer_id)
            state.beta = damp_beta(self.loop_damp_gates[cycle], hidden_states)
            # The layer's fused residual path may reuse the input storage,
            # while the blend still needs the unmodified cycle input.
            state.cycle_input = hidden_states
            hidden_states = hidden_states.clone()
        else:
            state.cycle_input = None
            state.beta = None
        return residual_batch.set_written(hidden_states, forward_batch)


def _cycle0_topk(
    topk_indices: Optional[torch.Tensor],
    *,
    forward_batch: ForwardBatch,
    index_topk: int,
    slot: int,
) -> torch.Tensor:
    """The cycle-0 anchor its paired later-cycle slots read.

    Every Top-K backend returns a freshly allocated tensor that no later call
    writes to, so holding the reference keeps the anchor intact.
    """
    if topk_indices is None:
        if forward_batch.forward_mode.is_idle():
            # An idle DP rank has no query to select Top-K for, but still runs
            # every slot for the MoE collectives; the paired cycles take this
            # empty selection through their normal reuse path.
            return torch.empty(
                (0, index_topk),
                dtype=torch.int32,
                device=forward_batch.input_ids.device,
            )
        raise RuntimeError(f"GLM LoopLM cycle-0 slot {slot} returned no Top-K")
    return topk_indices


class GlmLoopModel(Glm5NextModel):
    """The backbone with the slots that repeat a physical layer aliased onto the
    parameters of its first slot on this pipeline stage."""

    def __init__(
        self,
        config: GlmLoopTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        self.loop_layout = resolve_glm_loop_layout(config)
        if self.loop_layout is None:
            raise ValueError("GlmLoopModel requires a GLM LoopLM config")
        # Physical loop layer -> its first slot built here, which holds the
        # parameters; read by _build_layer during super().__init__().
        self._loop_alias_sources: dict = {}
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self._loop_alias_sources.clear()

        self.loop_stage = resolve_glm_loop_stage(
            self.loop_layout, start=self.start_layer, end=self.end_layer
        )
        self.loop_state = GlmLoopState(
            self.loop_layout, first_later_slot=self.loop_stage.first_later_slot
        )
        self.loop_handoff = LoopHandoff(
            layout=self.loop_layout,
            stage=self.loop_stage,
            topk_anchors=cycle0_topk_anchors(config, self.loop_layout),
        )
        self.loop_damp_gates = self._build_damp_gates(config)
        self._configure_loop_slots()
        self.shared_slots = GlmLoopSharedSlots(self.layers, self.loop_stage.alias_pairs)

    def pipeline_layer_range(self):
        if not get_parallel().pp_stage_tp_sizes:
            return None
        layout = self.loop_layout
        cuts = (
            0,
            layout.first_cycle_start,
            layout.first_coda_slot,
            layout.effective_layers,
        )
        stage = get_parallel().pp_rank
        return cuts[stage], cuts[stage + 1]

    def receive_pipeline_input(self, proxy, forward_batch):
        if self.start_layer == self.loop_layout.first_coda_slot:
            # The middle stage already committed the final cycle's damp gate.
            residual_batch.start(forward_batch)
            hidden_states = proxy["hidden_states"]
            target_rows = _receiver_row_count(None, forward_batch)
            if target_rows is not None and hidden_states.shape[0] != target_rows:
                hidden_states = _normalize_token_field(
                    hidden_states,
                    name="hidden_states",
                    logical_rows=_logical_row_count(forward_batch),
                    target_rows=target_rows,
                )
            return hidden_states
        return super().receive_pipeline_input(proxy, forward_batch)

    def _build_layer(self, idx: int, prefix: str, quant_config) -> nn.Module:
        layer = GlmLoopDecoderLayer(
            config=self.config,
            layer_id=idx,
            quant_config=quant_config,
            prefix=prefix,
            alt_stream=self.alt_stream,
            cp_moe_fp8_transport=self.cp_moe_fp8_transport,
        )
        if not self.loop_layout.is_loop_slot(idx):
            return layer
        source = self._loop_alias_sources.setdefault(
            self.loop_layout.effective_to_physical[idx], layer
        )
        if source is not layer:
            # One duplicate layer is allocated transiently before its
            # parameters are dropped for the first slot's storage.
            alias_module_parameters(layer, source)
            _sync_moe_correction_bias(layer)
        return layer

    def _build_damp_gates(self, config: GlmLoopTextConfig) -> Optional[nn.ModuleList]:
        """One gate per cycle; a single-cycle model runs one plain pass."""
        if self.loop_layout.cycles <= 1:
            return None
        return nn.ModuleList(
            [
                nn.Linear(config.hidden_size, 1, bias=True)
                for _ in range(self.loop_layout.cycles)
            ]
        )

    def _configure_loop_slots(self) -> None:
        layout = self.loop_layout
        index_topk = get_dsa_index_topk(self.config)
        last_cycle = layout.cycles - 1
        for slot, layer in enumerate(self.layers):
            if not isinstance(layer, GlmLoopDecoderLayer):
                continue
            layer.loop_state = self.loop_state
            layer.loop_layout = layout
            # Keep the gates registered only on the model so named_parameters
            # retains the checkpoint's model.loop_damp_gates.* loader paths.
            object.__setattr__(layer, "loop_damp_gates", self.loop_damp_gates)
            layer.loop_region_entry = (
                layout.cycles > 1
                and slot in layout.region_boundaries
                and not (slot == self.start_layer == layout.first_coda_slot)
            )
            cycle = (
                layout.cycle_index(slot)
                if layout.cycles > 1 and layout.is_loop_slot(slot)
                else None
            )
            offset = layout.loop_offset(slot) if cycle is not None else 0
            layer.loop_slot = GlmLoopSlot(
                self.loop_state,
                slot=slot,
                offset=offset,
                index_topk=index_topk,
                is_cycle0=cycle == 0,
                is_later_cycle=cycle is not None and cycle > 0,
                is_last_cycle=cycle == last_cycle,
            )
            attach_padded_query_buffer(layer.self_attn, self.loop_state.query_buffer)
            enable_small_m_gemv(layer)
            if cycle is None:
                continue
            # Cycle 0 hands the Top-K it attended to its paired slots even
            # when the next slot computes its own, and both must run MLA: the
            # backend's batch-level MHA one-shot produces no Top-K and cannot
            # read the two cycle banks.
            attn = layer.self_attn
            attn.loop_force_mla = True
            attn.attn_mqa.loop_force_mla = True
            attn.loop_return_topk = cycle == 0
            if cycle > 0:
                attn.attn_mqa.loop_prefix_layer_id = layout.first_cycle_start + offset
                attn.attn_mqa.loop_window = self.config.loop_swa_window
                attn.attn_mqa.loop_current_bank = self.loop_state.current_bank
        if self._uses_index_share():
            self._force_mla_on_every_slot()

    def _uses_index_share(self) -> bool:
        """Whether a prelude, cycle-0 or coda slot reuses an anchor's Top-K.

        Later cycles always reuse cycle 0's Top-K, so they do not count.
        """
        layout = self.loop_layout
        return any(
            dsa_layer_skips_topk(self.config, slot)
            for slot in range(layout.effective_layers)
            if not (layout.is_loop_slot(slot) and layout.cycle_index(slot) > 0)
        )

    def _force_mla_on_every_slot(self) -> None:
        """Keep an IndexShare chain on MLA through the prelude and coda too.

        The batch-level dense MHA one-shot selects no Top-K for a shared slot
        to reuse. The reference implementation runs every slot on MLA under
        IndexShare, so a short prefill also takes the same kernels as there.
        """
        for layer in self.layers:
            if isinstance(layer, GlmLoopDecoderLayer):
                layer.self_attn.loop_force_mla = True
                layer.self_attn.attn_mqa.loop_force_mla = True

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:
        # Normalize every token field of the hand-off to this stage's row
        # layout before parent forward reads hidden states, residual and Top-K.
        if pp_proxy_tensors is not None:
            shard_cp = (
                self.start_layer != self.loop_layout.first_coda_slot
                and is_cp_active(forward_batch)
            )
            pp_proxy_tensors = _normalize_pipeline_input(
                pp_proxy_tensors, positions, forward_batch, shard_cp=shard_cp
            )
        # The parent's parameters by name: the prefill graph runner binds the
        # CP-local input_embeds only to a forward that declares it.
        try:
            if self.loop_stage.receives_cycle:
                pp_proxy_tensors = self._open_received_cycle(
                    pp_proxy_tensors, forward_batch
                )
            result = super().forward(
                input_ids,
                positions,
                forward_batch,
                input_embeds=input_embeds,
                pp_proxy_tensors=pp_proxy_tensors,
            )
            if (
                self.end_layer == self.loop_layout.first_coda_slot
                and not self.pp_group.is_last_rank
            ):
                # Keep both cycles, their Top-K snapshots, and their gate input on
                # the loop stage. The coda consumes one materialized residual.
                hidden = result["hidden_states"]
                residual = result.tensors.pop("residual", None)
                if residual is not None:
                    hidden = hidden + residual
                if self.loop_layout.cycles > 1:
                    hidden = blend_cycle_output(
                        hidden, self.loop_state.cycle_input, self.loop_state.beta
                    )
                result.tensors["hidden_states"] = hidden
                if is_cp_active(forward_batch):
                    _gather_query_rows(result, forward_batch)
            elif self.loop_stage.sends_cycle:
                self.loop_handoff.send(
                    result,
                    state=self.loop_state,
                    kv_layers=get_kv_layers(),
                    loc=forward_batch.out_cache_loc,
                )
            return result
        finally:
            self.loop_state.reset()

    def _open_received_cycle(
        self, proxy: PPProxyTensors, forward_batch: ForwardBatch
    ) -> PPProxyTensors:
        kv_layers = get_kv_layers()
        if get_in_autotune_dummy_run():
            fields = self.loop_handoff.dummy_fields(
                proxy["hidden_states"],
                kv_layers=kv_layers,
                index_topk=get_dsa_index_topk(self.config),
            )
            proxy = PPProxyTensors({**proxy.tensors, **fields})
        return self.loop_handoff.receive(
            proxy,
            state=self.loop_state,
            kv_layers=kv_layers,
            loc=forward_batch.out_cache_loc,
        )


class GlmLoopForConditionalGeneration(Glm5NextForConditionalGeneration):
    """GLM-5 LoopLM, with the GLM-5-Next vision tower."""

    def __init__(
        self,
        config: GlmLoopConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        self.loop_layout = resolve_glm_loop_layout(config)
        if self.loop_layout is None:
            raise ValueError(
                "GlmLoopForConditionalGeneration requires the loop_* layout "
                "fields in the checkpoint config"
            )
        self._mla_weight_names = None
        quant_config = expand_glm_loop_quantization(quant_config, self.loop_layout)
        serve_block_fp8_experts_as_mxfp8(quant_config)
        super().__init__(config, quant_config=quant_config, prefix=prefix)

    def _build_model(self, text_config, quant_config, prefix: str) -> nn.Module:
        return GlmLoopModel(text_config, quant_config, prefix=prefix)

    def post_load_weights(self, is_nextn: bool = False, weight_names=None) -> None:
        # Recorded so the quantization postprocess can re-derive the MLA
        # tensors for exactly the slots the checkpoint supplies.
        self._mla_weight_names = weight_names
        super().post_load_weights(is_nextn=is_nextn, weight_names=weight_names)

    def rebind_shared_parameters(self) -> None:
        """Re-point the later cycles after the loader's quantization postprocess.

        That postprocess requantizes block-FP8 ``kv_b_proj`` to DeepGEMM's UE8M0
        scales, moving it by about one part in forty, so the ``w_kc`` / ``w_vc``
        derived during loading no longer match the weight the rest of the stack
        uses. They are re-derived from the final representation here, before the
        later-cycle slots take their copy.
        """
        # An encoder-only server builds the vision tower alone.
        if self.model is None:
            return
        if self.quant_config is not None:
            super().post_load_weights(
                is_nextn=False, weight_names=self._mla_weight_names
            )
        self.model.shared_slots.rebind()

    def load_weights(
        self, weights: Iterable[Tuple[str, torch.Tensor]], is_nextn: bool = False
    ):
        if is_nextn:
            raise ValueError(
                "GLM LoopLM NextN weights load through "
                "GlmLoopForConditionalGenerationNextN"
            )
        gate_names: set = set()

        def remapped():
            # Streamed: the checkpoint's tensors must not all be held at once.
            for name, loaded_weight in iter_glm_loop_weights(weights, self.loop_layout):
                if self.model is not None and self.pp_group.world_size > 1:
                    name = stage_weight_name(
                        name, layout=self.loop_layout, stage=self.model.loop_stage
                    )
                    if name is None:
                        continue
                if name.startswith("model.loop_damp_gates."):
                    gate_names.add(name)
                yield name, loaded_weight

        result = super().load_weights(remapped(), is_nextn=False)
        self._check_damp_gates(gate_names)
        if self.model is not None:
            # The loader's quantization postprocess runs next.
            self.model.shared_slots.snapshot_sources()
        return result

    def precompile_kernels_after_loading(self) -> None:
        super().precompile_kernels_after_loading()
        if self.model is None or not get_platform().is_sm100 or self.config.mhc:
            return
        from sglang.kernels.ops.gemm.fused_a_gemm import (
            fused_a_gemm_weight_eligible,
        )
        from sglang.kernels.ops.layernorm.norm import (
            RMSNormMode,
            can_use_dual_rmsnorm_mxfp8_g32,
            can_use_rmsnorm_mega_g32,
            precompile_dual_rmsnorm_mxfp8_g32,
            precompile_rmsnorm,
            precompile_rmsnorm_mega_g32,
        )
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.layers.moe.mega_moe import (
            _is_lora_enabled,
            is_mega_moe_experts_ready,
            make_mega_prequant_provider,
        )
        from sglang.srt.lora.layers import BaseLayerWithLoRA
        from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
        from sglang.srt.utils.log_utils import log_info_on_rank0

        lora_enabled = _is_lora_enabled()
        can_mega_norm = can_use_rmsnorm_mega_g32(
            self.config.hidden_size, torch.bfloat16
        )
        skip_input_layers = skip_q_layers = mega_prequant_layers = 0
        for layer_id in range(self.start_layer, self.end_layer):
            layer = self.model.layers[layer_id]
            attn = layer.self_attn
            if (
                not lora_enabled
                and not layer.is_linear_attn
                and getattr(attn, "skip_topk", False)
                and not getattr(attn, "is_nextn", False)
                and getattr(attn, "q_lora_rank", None) is not None
                and getattr(attn, "attn_output_gate", None) is None
                and not getattr(attn, "is_packed_weight", False)
            ):
                qkv_proj = getattr(attn, "fused_qkv_a_proj_with_mqa", None)
                if (
                    layer.input_layernorm._attach_mxfp8_g32
                    and _attn_boundary_passes_norm_directly(layer)
                    and qkv_proj is not None
                    and not hasattr(attn, "q_a_proj")
                    and not isinstance(qkv_proj, BaseLayerWithLoRA)
                    and not fused_a_gemm_weight_eligible(
                        qkv_proj, backend=getattr(attn, "fused_a_gemm_backend", None)
                    )
                ):
                    layer.input_layernorm._skip_bf16_out = True
                    skip_input_layers += 1
                q_b_proj = getattr(attn, "q_b_proj", None)
                if (
                    getattr(attn, "q_a_norm_mxfp8", False)
                    and q_b_proj is not None
                    and not isinstance(q_b_proj, BaseLayerWithLoRA)
                    and getattr(attn, "dcp_size", 1) == 1
                    and getattr(attn, "q_b_proj_qrep", None) is None
                    and getattr(attn, "q_b_proj_qrep_weight", None) is None
                    and not fused_a_gemm_weight_eligible(
                        q_b_proj, backend=getattr(attn, "fused_a_gemm_backend", None)
                    )
                ):
                    attn._skip_q_bf16_out = True
                    skip_q_layers += 1
            if (
                can_mega_norm
                and layer.is_layer_sparse
                and isinstance(layer.mlp, DeepseekV2MoE)
                and type(layer.post_attention_layernorm) is RMSNorm
                and not layer.post_attention_layernorm._attach_mxfp8_g32
                and layer.mlp.moe_a2a_backend.is_megamoe()
                and is_mega_moe_experts_ready(layer.mlp.experts)
            ):
                layer.post_attention_layernorm._mega_prequant_provider = (
                    make_mega_prequant_provider(layer.mlp)
                )
                mega_prequant_layers += 1

        if skip_input_layers or skip_q_layers or mega_prequant_layers:
            log_info_on_rank0(
                logger,
                "GLM LoopLM MXFP8 norm opts: "
                f"skip_input_bf16={skip_input_layers}, "
                f"skip_q_bf16={skip_q_layers}, "
                f"mega_prequant={mega_prequant_layers}",
            )
        if skip_input_layers:
            precompile_rmsnorm(
                self.config.hidden_size,
                torch.bfloat16,
                RMSNormMode.PLAIN,
                False,
                mxfp8_g32=True,
                skip_bf16_out=True,
            )
            precompile_rmsnorm(
                self.config.hidden_size,
                torch.bfloat16,
                RMSNormMode.FUSED_ADD,
                False,
                mxfp8_g32=True,
                skip_bf16_out=True,
            )
        if skip_q_layers:
            precompile_rmsnorm(
                self.config.q_lora_rank,
                torch.bfloat16,
                RMSNormMode.PLAIN,
                False,
                mxfp8_g32=True,
                skip_bf16_out=True,
            )
            if can_use_dual_rmsnorm_mxfp8_g32(
                self.config.q_lora_rank, self.config.kv_lora_rank, torch.bfloat16
            ):
                precompile_dual_rmsnorm_mxfp8_g32(
                    self.config.q_lora_rank,
                    self.config.kv_lora_rank,
                    torch.bfloat16,
                    skip_q_out=True,
                )
        if mega_prequant_layers:
            precompile_rmsnorm_mega_g32(self.config.hidden_size)

    def _check_damp_gates(self, weight_names: Iterable[str]) -> None:
        if self.loop_layout.cycles <= 1:
            return
        expected = set(range(self.loop_layout.cycles))
        present = glm_loop_damp_gate_cycles(weight_names)
        if present != expected:
            raise RuntimeError(
                "GLM LoopLM damp gates incomplete: the checkpoint supplies "
                f"cycles {sorted(present)}, the layout needs {sorted(expected)}"
            )

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        text_config = getattr(config, "text_config", config)
        layout = resolve_glm_loop_layout(config)
        return ModelConfigForExpertLocation(
            num_layers=text_config.num_hidden_layers,
            num_logical_experts=text_config.n_routed_experts,
            num_groups=None,
            # A later-cycle slot routes through its cycle-0 slot's experts.
            shared_layers=layout.alias_pairs if layout is not None else (),
        )


def _attn_boundary_passes_norm_directly(layer) -> bool:
    """Whether every entry path on ``layer.attn_boundary`` delivers the norm's
    returned tensor directly to the QKV projection with no intervening BF16 move
    or gather."""
    from sglang.srt.layers.layer_boundary.prepare import reads_quantized

    boundary = layer.__dict__.get("attn_boundary")
    plan = getattr(boundary, "plan", None)
    paths = getattr(plan, "paths", None)
    declaration = getattr(boundary, "declaration", None)
    if (
        not paths
        or getattr(plan, "qkv_latent_func", None) is None
        or getattr(declaration, "row_transport", None) is not None
    ):
        return False
    return all(reads_quantized(path.entry) for path in paths.values())


EntryClass = [GlmLoopForConditionalGeneration]

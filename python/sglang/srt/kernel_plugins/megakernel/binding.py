# SPDX-License-Identifier: Apache-2.0
"""SRT model-forward binding, worker agreement and access to live runtime state."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Collection,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    cast,
    runtime_checkable,
)

import torch

from sglang.kernels.plugin_kernels.megakernel.spec import (
    ENTRIES,
    GRAPH_VARIANT_RUNNERS,
    BuildContext,
    BuiltMegakernel,
    MegakernelSpec,
    SpeculativeRuntimeHooks,
    SupportsDecodeTensorEntry,
    SupportsPrefillBody,
    WeightRelayout,
    find_spec,
    find_spec_with_path,
    find_spec_with_registration,
    spec_registered,
)
from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.megakernel import lifecycle
from sglang.srt.kernel_plugins.megakernel.lifecycle import (
    InstalledMegakernel,
    MegakernelBuild,
    MegakernelSelection,
    ProviderBinding,
    _gather_tp,
    _local_phase,
    active_flag,
    apply_provider_hooks,
    get_megakernel_selection,
    installed_megakernel,
    megakernel_state,
)
from sglang.srt.kernel_plugins.megakernel.validation import (
    deadline_s as wait_deadline_s,
)
from sglang.srt.kernel_plugins.megakernel.validation import (
    megakernel_config_disable_reasons,
    requirement_reasons,
)
from sglang.srt.layers.attention.linear.utils import (
    pp_spec_stable_rows_enabled,
    select_verify_intermediate_state_indices,
)
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.plugins import GENERAL_PLUGINS_GROUP
from sglang.srt.plugins.hook_registry import HookSource
from sglang.srt.runtime_context import (
    get_device,
    get_exec,
    get_memory,
    get_model,
    get_parallel,
    get_spec,
)

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.layers.attention.graph_variants import AttentionGraphVariants
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )

from sglang.srt.kernel_plugins.megakernel.dispatch import _Dispatch
from sglang.srt.kernel_plugins.megakernel.views import (
    _VIEW_DTYPES,
    DsaView,
    ForwardView,
    HybridForwardView,
    HybridPoolView,
    HybridStepView,
    IndexerPoolView,
    KdaPoolView,
    KdaStateView,
    KdaStepView,
    MlaPoolView,
    MlaStepView,
    PreparationView,
)

logger = logging.getLogger(__name__)
FLAG = "--enable-megakernel"

# Called by a megakernel, tolerated until offered as data (its contract test pins
# both lists).
TOLERATED_CALLABLES = (
    "ForwardView.attention",  # the attention backend's own forward
    "ForwardView.store_cache",  # the KV write
    "ForwardView.swa_out_cache_loc",
    "ForwardView.low_ratio_sources",  # compressor / indexer inputs
    "ForwardView.core_compressor",
    "KdaStepView.track_decode_state",  # host snapshots after the fused forward
    "KvPoolView.set_swa_key_buffer_radix_fused_norm_rope",  # the fused SWA key write
    "KvPoolView.pool",  # passed back to SGLang's own draft KV store only
    "sglang.kernels.ops",  # SGLang's kernel ops
    "the replaced model's modules, weights and quant methods",
)
# Written into SGLang's objects, tolerated until SGLang owns these buffers.
TOLERATED_WRITES = (
    "ForwardView.metadata.q_pad_buffer",
    "ForwardView.metadata.low_ratio_req_indices",
    "ForwardView.metadata.low_ratio_pos_i64",
)
# Read, tolerated: configuration, not runtime state.
TOLERATED_READS = (
    "runtime_context getters (get_parallel, get_exec, get_spec, get_platform)",
    "capture-mode queries (get_is_capture_mode, is_in_breakable_cuda_graph)",
    "MegakernelBinding.engram_host_table",  # the per-layer host table object
)
# Called by a megakernel on a DSA (sparse MLA) backend, tolerated until offered as
# data.
TOLERATED_DSA_CALLABLES = (
    "KvPoolView.set_mla_kv_buffer",  # the MLA key write
    "DsaView.indexer_metadata",  # the indexer's metadata of the running forward
)
# Written into the DSA pool by a megakernel (the step's rows, at its out_cache_loc),
# tolerated until SGLang owns the writes.
TOLERATED_DSA_WRITES = (
    "KvPoolView.get_key_buffer",  # the MLA key rows
    "KvPoolView.get_index_k_with_scale_buffer",  # the index-K rows and their scales
)


class MegakernelBinding:
    """Built at install, before the KV pools exist; read at build or forward. Each
    source is sealed at the first read that finds it; ``assert_live`` (after the
    decode graphs are captured) raises once one was reallocated."""

    def __init__(self, *, model: torch.nn.Module, role: str = "target"):
        self.is_capturing: Callable[[], bool] = lambda: False
        self.model = model
        self.role = role  # "target" or "draft"
        self._sealed: dict[str, tuple] = {}
        self._cache_sources: dict[int, tuple] = {}
        # (pool, req_pool) and their tensor identities
        self._hybrid_sources: Optional[tuple] = None
        self._hybrid_identity: Optional[tuple] = None
        # The pools as the megakernel last saw them: at preparation, then again
        # once post-capture sizing has set their serving size.
        self.prepared_view: Optional[PreparationView] = None
        # a sealed source assert_live does not re-read itself -> its re-read
        self._sources: dict[str, Callable[[], Any]] = {}
        self._dsa_backends: list[AttentionBackend] = []
        self._verify_backend = None
        self._verify_aux_width = 0
        self._verify_dtype = None
        self._verify_scratch_identity: Optional[tuple] = None
        self._verify_captures: dict[str, tuple[torch.Tensor, Callable]] = {}

    def forward_view(
        self, forward_batch: Any = None
    ) -> ForwardView | HybridForwardView:
        """The view of the forward running now (a target step or a draft step)."""
        # imported here: hybrid_linear_attn_backend imports model_runner, which
        # imports this module
        from sglang.srt.layers.attention.dsa_backend import DSAMetadata
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            HybridLinearAttnBackend,
        )

        backend = get_attn_backend()
        self._seal("kv_pool", backend.token_to_kv_pool)
        if forward_batch is not None and isinstance(backend, HybridLinearAttnBackend):
            from sglang.srt.layers.attention.trtllm_mla_backend import TRTLLMMLABackend

            full_backend = backend.full_attn_backend
            full = (
                full_backend.forward_decode_metadata
                if isinstance(full_backend, TRTLLMMLABackend)
                else full_backend.forward_metadata
            )
            linear = backend.linear_attn_backend.forward_metadata
            if isinstance(full, DSAMetadata):
                block_table = full.real_page_table
                lengths = full.cache_seqlens_int32
            else:
                block_table = full.block_kv_indices
                lengths = full.seq_lens_k
            q, scratch, aux = 1, None, None
            if forward_batch.forward_mode.is_target_verify():
                q, scratch, aux = self._verify_step(backend, forward_batch, full)
            return HybridForwardView(
                hybrid=HybridStepView(
                    mla=MlaStepView(
                        block_table=block_table,
                        sequence_lengths=lengths,
                        write_slots=forward_batch.out_cache_loc,
                        tokens_per_request=q,
                    ),
                    kda=KdaStepView(
                        state_indices=linear.mamba_cache_indices,
                        verify_scratch_indices=scratch,
                    ),
                    aux_hidden_states=aux,
                )
            )
        view = ForwardView(backend, self._seal_cache, forward_batch=forward_batch)
        dsa = view.dsa
        if dsa is not None:
            self._seal_dsa_buffers(backend, dsa)
        return view

    def prefill_view(self) -> ForwardView:
        """The view for an eager prefill step, without graph-static decode metadata."""
        return self.forward_view(forward_batch=None)

    def relayout_weights(self, specs: Sequence[WeightRelayout]) -> list[torch.Tensor]:
        """Per spec, a new [sum of rows, cols + row_pad] storage holding its parameters'
        rows in order, the pad zero, and each parameter rebound to its rows' first cols
        columns, so the model's own forward reads the same values. Only during the
        build, which precedes KV sizing and graph capture; once installed, online weight
        updates are refused, so the views stay the parameters. Refused under
        remote-instance weight transfer, which registers the parameters' addresses
        first. Moves one spec at a time, so the extra memory is one spec's storage;
        raises naming a parameter that cannot move."""
        if installed_megakernel(self.model) is not None:
            raise RuntimeError(
                "relayout_weights runs only while the megakernel builds, before it is "
                "installed"
            )
        if _weight_addresses_published(self.role):
            raise RuntimeError(
                "relayout_weights: remote-instance weight transfer registers parameter "
                "addresses before the build, and moved weights would leave them stale"
            )
        params = _relayout_params(self.model, specs)
        storages = []
        for spec in specs:
            moved = [params[name] for name in spec.params]
            cols = moved[0].shape[1]
            storage = moved[0].new_empty(
                (sum(param.shape[0] for param in moved), cols + spec.row_pad)
            )
            storage[:, cols:].zero_()
            row = 0
            for param in moved:
                rows = param.shape[0]
                storage[row : row + rows, :cols].copy_(param.data)
                param.data = storage[row : row + rows, :cols]
                row += rows
            storages.append(storage)
        return storages

    def preparation_view(self, model_runner: ModelRunner) -> PreparationView:
        view = self.pool_view(
            model_runner.token_to_kv_pool, model_runner.req_to_token_pool
        )
        if view.hybrid is not None and any(
            state.intermediate_ssm is not None
            for state in view.hybrid.kda.states.values()
        ):
            if any(
                state.intermediate_ssm is None
                for state in view.hybrid.kda.states.values()
            ):
                raise ValueError("megakernel verify state is incomplete")
            self._verify_backend = model_runner.attn_backend.linear_attn_backend
            self._check_verify_ownership()
            self._verify_aux_width = int(model_runner.get_aux_hidden_states_width())
            self._verify_dtype = model_runner.dtype
            indices = self._verify_backend.verify_intermediate_state_indices
            if (
                self._verify_aux_width <= 0
                or indices.dtype != torch.int32
                or indices.ndim != 1
            ):
                raise ValueError(
                    "megakernel verify needs auxiliary storage and int32 scratch rows"
                )
            self._verify_scratch_identity = _identity(indices)
        return view

    def _check_verify_ownership(self) -> None:
        if (
            pp_spec_stable_rows_enabled()
            or self._verify_backend.accept_count is not None
        ):
            raise ValueError(
                "megakernel hybrid verify does not support PP-stable rows or fused acceptance"
            )

    def _verify_step(self, backend, batch, full):
        linear = backend.linear_attn_backend
        if linear is not self._verify_backend or self._verify_aux_width <= 0:
            raise RuntimeError(
                "megakernel hybrid verify was not prepared for this backend"
            )
        self._check_verify_ownership()
        spec, metadata = batch.spec_info, linear.forward_metadata
        if (
            spec is None
            or spec.draft_token_num not in (4, 5, 6, 7, 8)
            or batch.ragged_verify_layout is not None
            or metadata.retrieve_parent_token is not None
        ):
            raise ValueError("megakernel hybrid verify requires uniform q4-8 metadata")
        q, requests = int(spec.draft_token_num), int(batch.batch_size)
        rows = requests * q
        if (
            batch.input_ids.shape != (rows,)
            or batch.out_cache_loc.shape != (rows,)
            or metadata.mamba_cache_indices.shape != (requests,)
            or full.seq_lens_k.shape != (requests,)
            or full.block_kv_indices.shape[0] != requests
            or metadata.query_start_loc is None
            or metadata.query_start_loc.shape != (requests + 1,)
        ):
            raise ValueError("megakernel hybrid verify request/token metadata differs")
        scratch = select_verify_intermediate_state_indices(
            linear.verify_intermediate_state_indices,
            batch.req_pool_indices,
            None,
            linear.req_to_token_pool.size,
        )[:requests]
        if scratch.shape != (requests,):
            raise ValueError("megakernel verify scratch table is too small")
        aux = batch.aux_hidden_states_buffer
        shape = (rows, self._verify_aux_width)
        capturing = self.is_capturing()
        if aux is None:
            if capturing:
                raise RuntimeError(
                    "megakernel capture requires the runner auxiliary buffer"
                )
            aux = torch.empty(
                shape, dtype=self._verify_dtype, device=batch.input_ids.device
            )
            batch.aux_hidden_states_buffer = aux
        if (
            aux.shape != shape
            or aux.dtype != self._verify_dtype
            or aux.device != batch.input_ids.device
            or not aux.is_contiguous()
        ):
            raise ValueError("megakernel verify auxiliary buffer layout differs")
        if capturing:
            # Retain each bucket's owners; switching metadata for another bucket
            # must not conceal replacement of a captured tensor.
            for name, tensor, current in (
                ("block_table", full.block_kv_indices, lambda: full.block_kv_indices),
                ("lengths", full.seq_lens_k, lambda: full.seq_lens_k),
                ("write_slots", batch.out_cache_loc, lambda: batch.out_cache_loc),
                (
                    "state_indices",
                    metadata.mamba_cache_indices,
                    lambda: metadata.mamba_cache_indices,
                ),
                ("aux", aux, lambda: batch.aux_hidden_states_buffer),
            ):
                key = f"q{q}/b{requests}/{name}"
                previous = self._verify_captures.get(key)
                if previous is not None and _identity(previous[0]) != _identity(tensor):
                    raise RuntimeError(f"megakernel captured verify {key} changed")
                self._verify_captures[key] = tensor, current
        return q, scratch, aux

    def check_capture_aux(self, runner) -> None:
        for name, (tensor, _) in self._verify_captures.items():
            if name.endswith("/aux"):
                owner = runner.buffers.aux_hidden_states
                if owner is None or _identity(owner[: tensor.shape[0]]) != _identity(
                    tensor
                ):
                    raise RuntimeError(
                        "megakernel captured auxiliary buffer differs from runner"
                    )

    def pool_view(
        self, pool: Any, req_pool: Any, *, reserved_capacity: Optional[int] = None
    ) -> PreparationView:
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

        if not (isinstance(pool, HybridLinearKVPool) and pool.use_mla):
            return PreparationView()
        full = pool.full_kv_pool
        mapping = dict(pool.full_attention_layer_id_mapping)
        mamba_mapping = dict(req_pool.mamba_map)
        caches = {
            layer: full.kv_buffer[index].view(-1, pool.page_size, full.kv_cache_dim)
            for layer, index in mapping.items()
        }
        states = {}
        for layer in mamba_mapping:
            states[layer] = _hybrid_kda_state(pool, layer)
        indexer = None
        if pool.use_dsa:
            indexer = IndexerPoolView(
                page_size=full.index_page_size,
                caches={
                    layer: full.get_index_k_with_scale_buffer(index)
                    for layer, index in mapping.items()
                },
            )
        hybrid = HybridPoolView(
            mla=MlaPoolView(
                reserved_capacity=(
                    full.size if reserved_capacity is None else reserved_capacity
                ),
                serving_capacity=full.size,
                post_capture_active=full.post_capture_active,
                page_size=pool.page_size,
                logical_dtype_code=next(
                    code for code, dtype in _VIEW_DTYPES.items() if dtype == full.dtype
                ),
                storage_dtype_code=next(
                    code
                    for code, dtype in _VIEW_DTYPES.items()
                    if dtype == full.store_dtype
                ),
                layer_mapping=mapping,
                caches=caches,
            ),
            kda=KdaPoolView(
                capacity=req_pool.mamba_pool.size,
                layer_mapping=mamba_mapping,
                states=states,
            ),
            indexer=indexer,
        )
        self._hybrid_sources = pool, req_pool
        self._hybrid_identity = self._pool_identity(pool, req_pool)
        self.prepared_view = PreparationView(hybrid=hybrid)
        return self.prepared_view

    def refresh_pool_view(self) -> Optional[PreparationView]:
        """Re-read the prepared hybrid pools after post-capture sizing. Sizing
        backs the pools in place and narrows the state tensors to the serving
        slots, so the view takes the serving capacities and shapes; a buffer
        that moved or changed its layout is still refused."""
        if self._hybrid_sources is None:
            return None
        before = self._hybrid_identity
        after = self._pool_identity(*self._hybrid_sources)
        # (data_ptr, shape, dtype, stride): only the shape may change.
        if len(before) != len(after) or any(
            (old[0], old[2], old[3]) != (new[0], new[2], new[3])
            for old, new in zip(before, after)
        ):
            raise RuntimeError("megakernel hybrid buffers moved during sizing")
        return self.pool_view(
            *self._hybrid_sources,
            reserved_capacity=self.prepared_view.hybrid.mla.reserved_capacity,
        )

    @staticmethod
    def _pool_identity(pool: Any, req_pool: Any) -> tuple:
        full = pool.full_kv_pool
        tensors = list(full.kv_buffer)
        if pool.use_dsa:
            tensors.extend(full.index_k_with_scale_buffer)
        for layer in req_pool.mamba_map:
            state = _hybrid_kda_state(pool, layer)
            tensors.extend((*state.conv, state.temporal))
            tensors.extend(state.intermediate_conv_window)
            if state.intermediate_ssm is not None:
                tensors.append(state.intermediate_ssm)
        return tuple(_identity(tensor) for tensor in tensors)

    def finish_step(self, forward_batch: Any) -> None:
        # Prefix-cache snapshot; runs once every layer's state is final.
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            HybridLinearAttnBackend,
        )

        backend = get_attn_backend()
        if not isinstance(backend, HybridLinearAttnBackend):
            return
        linear = backend.linear_attn_backend
        req_pool = linear.req_to_token_pool
        last_layer = max(req_pool.mamba_map)
        state = linear.state_layer_cache(last_layer)
        linear.track_mamba_state_decode(
            forward_batch,
            state.conv[0],
            state.temporal,
            linear.forward_metadata.mamba_cache_indices,
            layer_id=last_layer,
        )

    def engram_history(self) -> Optional[torch.Tensor]:
        """The model's Engram hash history ``[slots + 1, width]`` int32, or None."""
        history = self._history()
        if history is None or history.shape[1] == 0:
            return None
        self._seal("engram_history", history)
        return history

    def engram_host_table(self, engram: torch.nn.Module) -> Any:
        """The host table of one of the model's Engram layers, or None."""
        return engram.embed.host_table

    def assert_live(self) -> None:
        if (
            self._hybrid_sources is not None
            and self._pool_identity(*self._hybrid_sources) != self._hybrid_identity
        ):
            raise RuntimeError("megakernel hybrid buffers changed after preparation")
        if self._verify_backend is not None:
            self._check_verify_ownership()
            if (
                _identity(self._verify_backend.verify_intermediate_state_indices)
                != self._verify_scratch_identity
            ):
                raise RuntimeError(
                    "megakernel verify scratch indices changed after preparation"
                )
        for name, (tensor, current) in self._verify_captures.items():
            if _identity(current()) != _identity(tensor):
                raise RuntimeError(f"megakernel captured verify {name} changed")
        current = {
            "kv_pool": self._current_pool,
            "engram_history": self._history,
            **self._sources,
        }
        for name, sealed in self._sealed.items():
            if _identity(current[name]()) != sealed:
                raise RuntimeError(
                    f"megakernel binding: {name} was reallocated after its first read"
                )

        for layer_id, identity in self._cache_sources.items():
            value = self._current_pool().get_key_buffer(layer_id)
            if _identity(value) != identity:
                raise RuntimeError(
                    f"megakernel binding: kv_cache[{layer_id}] was reallocated "
                    "after its first read"
                )

    def _seal_cache(self, layer_id: int, value: torch.Tensor) -> None:
        identity = _identity(value)
        if self._cache_sources.setdefault(layer_id, identity) != identity:
            raise RuntimeError(
                f"megakernel binding: kv_cache[{layer_id}] was reallocated "
                "after its first read"
            )

    def _seal(
        self, name: str, value: Any, current: Optional[Callable[[], Any]] = None
    ) -> None:
        self._sealed.setdefault(name, _identity(value))
        if current is not None:
            self._sources.setdefault(name, current)

    def _current_pool(self) -> Any:
        return get_attn_backend().token_to_kv_pool

    def _seal_dsa_buffers(self, backend: AttentionBackend, dsa: DsaView) -> None:
        # An EAGLE draft runs one DSA backend per step and one for draft extend,
        # each owning its KV counter; each backend's buffers are sealed by its index.
        index = next(
            (i for i, known in enumerate(self._dsa_backends) if known is backend), None
        )
        if index is None:
            index = len(self._dsa_backends)
            self._dsa_backends.append(backend)
        for name, buffer in _dsa_buffers(dsa).items():
            if buffer is not None:
                self._seal(
                    f"{name}[{index}]",
                    buffer,
                    lambda name=name: _dsa_buffers(dsa)[name],
                )

    def _history(self) -> Optional[torch.Tensor]:
        # only models with Engram layers have a hasher
        hasher = getattr(self.model, "engram_hasher", None)
        return None if hasher is None else hasher.history


def _weight_addresses_published(role: str) -> bool:
    """Whether remote-instance weight transfer may have registered this model's
    parameter addresses before the build: a transfer-engine seed, or a model loaded by
    remote_instance (ModelExpress registers the weights it loads in its own loader)."""
    cfg = get_model()
    load_format = get_spec().speculative_draft_load_format if role == "draft" else None
    return bool(cfg.remote_instance_weight_loader_start_seed_via_transfer_engine) or (
        (load_format or cfg.load_format) == "remote_instance"
    )


def _relayout_params(
    model: torch.nn.Module, specs: Sequence[WeightRelayout]
) -> dict[str, torch.nn.Parameter]:
    """The model's parameters by name, once every spec names movable ones: each named
    once, contiguous dense 2-D and non-empty, alone on its storage (not tied or a view
    of another), and alike in dtype, device and columns within its spec."""
    params: dict[str, torch.nn.Parameter] = {}
    on_storage: dict[int, set[str]] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        params[name] = param
        on_storage.setdefault(param.untyped_storage().data_ptr(), set()).add(name)
    seen: set[str] = set()
    for spec in specs:
        if not spec.params or spec.row_pad < 0:
            raise ValueError(f"weight relayout {spec}: no parameters or row_pad < 0")
        head = None
        for name in spec.params:
            param = params.get(name)
            if param is None:
                raise ValueError(f"weight relayout: {name} is not a parameter")
            if name in seen:
                raise ValueError(f"weight relayout: {name} is named more than once")
            seen.add(name)
            if (
                param.layout != torch.strided
                or param.dim() != 2
                or param.numel() == 0
                or not param.is_contiguous()
            ):
                raise ValueError(
                    f"weight relayout: {name} is not a contiguous dense non-empty 2-D "
                    f"tensor (shape {tuple(param.shape)}, strides {param.stride()})"
                )
            sharing = on_storage[param.untyped_storage().data_ptr()] - {name}
            if sharing:
                raise ValueError(
                    f"weight relayout: {name} shares its storage with {sorted(sharing)}"
                )
            head = param if head is None else head
            if (param.dtype, param.device, param.shape[1]) != (
                head.dtype,
                head.device,
                head.shape[1],
            ):
                raise ValueError(
                    f"weight relayout: {name} ({param.dtype}, {param.device}, "
                    f"{param.shape[1]} columns) differs from {spec.params[0]} "
                    f"({head.dtype}, {head.device}, {head.shape[1]} columns)"
                )
    return params


def _dsa_buffers(dsa: DsaView) -> dict[str, Optional[torch.Tensor]]:
    """The DSA backend's buffers a captured step reads by address, sealed per backend."""
    return {
        "dsa_workspace": dsa.workspace_buffer,
        "dsa_kv_counter": dsa.multi_ctas_kv_counter_buffer,
    }


def _hybrid_kda_state(pool: Any, layer: int) -> KdaStateView:
    from sglang.srt.mem_cache.kv.decl import STATE_PART
    from sglang.srt.mem_cache.memory_pool import MambaPool

    route = pool.layer_router.read(layer, STATE_PART)
    state = route.view.mamba2_layer_cache(route.view_layer_id)
    if not pool.use_dsa and (
        state.replayssm_d is not None or state.replayssm_rawv is not None
    ):
        raise ValueError("megakernel MLA/KDA state view does not support ReplaySSM")
    windows, checkpoints = (), None
    if isinstance(state, MambaPool.SpeculativeState):
        windows = tuple(state.intermediate_conv_window)
        checkpoints = state.intermediate_ssm
    return KdaStateView(tuple(state.conv), state.temporal, windows, checkpoints)


def _identity(value: Any) -> tuple:
    if isinstance(value, torch.Tensor):
        return (value.data_ptr(), tuple(value.shape), value.dtype, value.stride())
    return (id(value),)


def deadline_s(watchdog_timeout: Optional[float]) -> float:
    """Public binding entry used by GLM to check its compiled wait timeout."""
    return wait_deadline_s(watchdog_timeout)


@dataclass(kw_only=True)
class _InstalledMegakernel(InstalledMegakernel):
    tensor_entry: Any = None

    def agreement(self):
        variants = _offered_graph_variants(self.built)
        _refuse(
            [
                f"graph_variants names {runner!r}, not a runner of "
                f"{list(GRAPH_VARIANT_RUNNERS)}"
                for runner in sorted(variants)
                if runner not in GRAPH_VARIANT_RUNNERS
            ]
        )
        return {
            "entries": _offered_entries(self.built),
            "graph variants": sorted(
                (runner, tuple(v.capture_labels)) for runner, v in variants.items()
            ),
        }

    def prepare_resources(self, runner: ModelRunner) -> None:
        # Graph warmup can reset and run again on recapture.
        if self.prepare is not None:
            view = (
                self.binding.preparation_view(runner)
                if self.tensor_entry is None
                else self.tensor_entry.pool_view(
                    runner.token_to_kv_pool, runner.req_to_token_pool
                )
            )
            self.prepare(self.built, view)
        own_state = megakernel_state(runner.model)
        if own_state is not None:
            runner.token_to_kv_pool_allocator.state.own_state = own_state


def _installed(model: Optional[torch.nn.Module]) -> Optional[_InstalledMegakernel]:
    installed = installed_megakernel(model)
    return installed if isinstance(installed, _InstalledMegakernel) else None


def built_megakernel(model: Optional[torch.nn.Module]) -> Optional[BuiltMegakernel]:
    """Compatibility for sgl-nvidia-mega until sgl-project/sgl-nvidia-mega#196 lands."""
    return lifecycle.built_megakernel(model)


def refresh_megakernel_pool_view(
    model: Optional[torch.nn.Module],
) -> Optional[PreparationView]:
    """After post-capture sizing: refresh the binding's view of the pools the
    megakernel was prepared on (serving capacities, narrowed state tensors)."""
    installed = _installed(model)
    if installed is None or not isinstance(installed.binding, MegakernelBinding):
        return None
    return installed.binding.refresh_pool_view()


def bind_speculative_runtime_hooks(
    model: torch.nn.Module,
    defaults: SpeculativeRuntimeHooks,
    *,
    enabled: bool,
) -> SpeculativeRuntimeHooks:
    """Resolve the target-side speculative runtime hooks once, at binding.

    The caller's stock hooks are returned by identity when the runtime master
    switch is off or the built provider has no factory. Provider presence must agree
    across ranks before any rank can call it.
    """
    if not enabled:
        return defaults

    installed = _installed(model)
    factory = None if installed is None else installed.built.speculative_runtime_hooks
    megakernel_agree(
        factory is not None,
        what="speculative runtime hooks factory presence",
    )
    if factory is None:
        return defaults

    hooks = factory(defaults)
    if not isinstance(hooks, SpeculativeRuntimeHooks):
        raise TypeError(
            "speculative runtime hooks factory must return SpeculativeRuntimeHooks"
        )
    if not callable(hooks.local_keys):
        raise TypeError("local_keys must be callable")
    return hooks


def megakernel_agree(value: Any, *, what: str, group: Any = None) -> None:
    """Raise on every rank unless every rank of group (default: the TP group) holds
    the same value; ranks that differ would wait in different collectives."""
    values = _gather_tp(value, group=group)
    if any(v != value for v in values):
        raise RuntimeError(
            f"{active_flag()}: the ranks' {what} differ: "
            + "; ".join(f"rank {rank}: {v}" for rank, v in enumerate(values))
        )


def megakernel_draft_sampler(draft_model: torch.nn.Module) -> Optional[Callable]:
    """The built draft spec's draft_sampler factory, or None for SGLang's proposal."""
    installed = _installed(draft_model)
    return None if installed is None else installed.built.draft_sampler


def megakernel_entry(model: torch.nn.Module, name: str) -> Optional[Callable]:
    """The offered entry, or None for SGLang's own path."""
    assert name in ENTRIES, name
    # Only the forward binding agrees on draft entries and graph variants across TP.
    installed = _installed(model)
    return None if installed is None else _entries(installed.built)[name]


def megakernel_graph_variants(
    model: torch.nn.Module, runner: str, *, batch_sizes: Collection[int]
) -> Optional[AttentionGraphVariants]:
    """Return the variants captured for a runner's megakernel batch sizes."""
    assert runner in GRAPH_VARIANT_RUNNERS, runner
    installed = _installed(model)
    if installed is None:
        return None
    variants = _offered_graph_variants(installed.built).get(runner)
    if variants is None or not batch_sizes:
        return None
    logger.info(
        "megakernel: the %s graphs of batch sizes %s capture the attention variants %s",
        runner,
        sorted(batch_sizes),
        list(variants.capture_labels),
    )
    return variants


def megakernel_verify_variants(
    model: torch.nn.Module, *, capture_bs: Collection[int], tokens_per_request: int
) -> tuple[Optional[AttentionGraphVariants], Optional[frozenset[int]]]:
    """Return target-verify variants and the captured batch sizes that use them."""
    installed = _installed(model)
    if installed is None:
        return None, None
    sizes = frozenset(
        bs for bs in capture_bs if bs * tokens_per_request in installed.built.widths
    )
    variants = megakernel_graph_variants(model, "target_verify", batch_sizes=sizes)
    return (None, None) if variants is None else (variants, sizes)


def _entries(built: BuiltMegakernel) -> Mapping[str, Optional[Callable]]:
    return {
        "draft_sampler": built.draft_sampler,
        "draft_loop": built.draft_loop,
        "draft_extend": built.draft_extend,
        "begin_draft_round": built.begin_draft_round,
        "draft_step_fold": getattr(built, "draft_step_fold", None),  # optional
    }


def _offered_entries(built: BuiltMegakernel) -> tuple[str, ...]:
    return tuple(name for name, entry in _entries(built).items() if entry is not None)


def _offered_graph_variants(
    built: Optional[BuiltMegakernel],
) -> Mapping[str, AttentionGraphVariants]:
    return {} if built is None or built.graph_variants is None else built.graph_variants


def _decode_entry_kind(built: BuiltMegakernel) -> int:
    return (
        built.tensor_binding_kind if isinstance(built, SupportsDecodeTensorEntry) else 0
    )


def _layout_reasons() -> list[str]:
    """Pool layouts no megakernel can address, whichever steps or entries it
    offers: a target step reads the same pools as the draft entries."""
    if (
        get_memory().enable_unified_memory
        and get_exec().mamba.enable_linear_replayssm_spec
    ):
        # A megakernel addresses the ReplaySSM speculative ring by request slot and
        # its cursors with unit stride; unified memory keeps the ring in units of its
        # request sub-pool and the cursors strided inside each unit.
        return [
            "the ReplaySSM speculative ring of --enable-linear-replayssm-spec is "
            "not addressable under --enable-unified-memory"
        ]
    return []


def _model_disable_reasons(
    *, spec: MegakernelSpec, model: torch.nn.Module, hf_config: PretrainedConfig
) -> list[str]:
    """This rank's reasons the loaded model cannot run the spec."""
    reasons = []
    if spec.model_disable_reasons is not None:
        reasons += spec.model_disable_reasons(model, hf_config)
    if "forward" in model.__dict__:
        reasons.append("the model's forward is already replaced on this instance")
    return reasons


@runtime_checkable
class ForwardOptions(Protocol):
    """Extra fields the forward binding reads from a provider's own spec."""

    binding: str
    prefill_graph: bool
    tensor_verify_binding_kind: int
    tensor_verify_build: Callable[[Any, float], BuiltMegakernel] | None


class ForwardAdapters(Protocol):
    """Host adapters exposed by a forward provider for its supported models."""

    BINDING_KINDS: Mapping[str, type]

    def binding_class(
        self, architectures: Optional[list[str]], kind: str = ""
    ) -> type: ...
    def tensor_entry(self, kind: int, binding: MegakernelBinding) -> Any: ...
    def supports_tensor_verify(self, tensor_entry: Any, *, spec_name: str) -> bool: ...
    def build_widths(
        self, max_rows: int, tokens: int, architectures: Any, *, is_draft: bool
    ) -> tuple[int, ...]: ...


class ForwardBinding(ProviderBinding):
    """Model-forward integration. The provider supplies device operations and model adapters."""

    entry_point: str
    log_prefix: str = ""
    flag_sets_env: frozenset[str] = frozenset()
    adapters: ForwardAdapters

    def get_device_target(self, device_id: int) -> str | None:
        raise NotImplementedError

    def target_before_init(self, device_id: int) -> str | None:
        raise NotImplementedError

    def device_reasons(self, spec: MegakernelSpec, device_id: int) -> list[str]:
        return []

    def free_memory(self) -> int:
        raise NotImplementedError

    def is_capturing(self) -> bool:
        raise NotImplementedError

    def check_spec(self, spec, why):
        if spec is None:
            return None, [
                why or f"{self.entry_point} did not register a matching provider"
            ]
        if not isinstance(spec, ForwardOptions):
            return None, [
                f"{spec.name} lacks forward binding, prefill or tensor verify options"
            ]
        return spec, []

    def megakernel_disable_reasons(self, *, cfg, hf_config, isa):
        spec, why = find_spec(architectures=hf_config.architectures, isa=isa)
        spec, reasons = self.check_spec(spec, why)
        if spec is not None:
            reasons += megakernel_config_disable_reasons(
                spec=spec, cfg=cfg, hf_config=hf_config
            )
        return spec, reasons

    def set_flag_env(self, spec: Optional[MegakernelSpec]) -> list[str]:
        """Set each variable of self.flag_sets_env that the spec requires and the user left
        unset to the spec's value; return their names."""
        if spec is None:
            return []
        names = [
            name
            for name in spec.requires.env
            if name in self.flag_sets_env and not getattr(envs, name).is_set()
        ]
        for name in names:
            getattr(envs, name).set(spec.requires.env[name])
        return names

    def resolve(self, server_args: Any) -> None:
        """Resolution step: fail before the weights load when the flag cannot be served,
        listing every reason. The model processes, started after it, inherit what it sets
        for the spec (flag_sets_env)."""
        cfg = resolving_view(server_args)
        env_set = []
        model_config = model_config_of(server_args)
        hf_config = model_config.hf_config
        target = self.get_device_target(cfg.base_gpu_id)
        if target is None:
            raise ValueError(
                f"{FLAG}: no device target is visible for {self.entry_point}"
            )
        selected, registration, why = find_spec_with_registration(
            architectures=hf_config.architectures, isa=target
        )
        spec, reasons = self.check_spec(selected, why)
        if spec is not None:
            env_set = self.set_flag_env(spec)
            try:
                reasons += megakernel_config_disable_reasons(
                    spec=spec, cfg=cfg, hf_config=hf_config, model_config=model_config
                )
            except Exception:
                for name in env_set:
                    getattr(envs, name).clear()
                raise
        if cfg.enable_amd_monokernel:
            # both replace the model's forward, which would fail only after weights load
            reasons.append("--enable-amd-monokernel is also set; use one of the two")
        if getattr(cfg, "enable_xpu_monokernel", False):
            reasons.append("--enable-xpu-monokernel is also set; use one of the two")
        if reasons:
            # a refused setup leaves the environment as it was
            for name in env_set:
                getattr(envs, name).clear()
            raise ValueError(
                f"{FLAG} cannot run this setup:\n  - " + "\n  - ".join(reasons)
            )
        logger.warning("%s is experimental. Its kernels and coverage may change.", FLAG)
        architecture, path = registration
        server_args._megakernel_selection = MegakernelSelection(
            architecture,
            target,
            path,
            spec.api_version,
            name=spec.name,
            allow_default=True,
            has_request_validator=spec.request_disable_reasons is not None,
        )
        logger.info("%s: %s on %s", FLAG, spec.name, target)
        for name in env_set:
            logger.info(
                "%s: set %s=%s for %s", FLAG, name, getattr(envs, name).get(), spec.name
            )

    def install_hooks(self, server_args: Any, *, gpu_id: int) -> None:
        """Register the served spec's hooks on SGLang's code and apply them; runs in each
        model process before its workers and model are built, and only with the flag."""
        archs = model_config_of(server_args).hf_config.architectures
        spec, path, _ = find_spec_with_path(
            architectures=archs, isa=self.target_before_init(gpu_id)
        )
        expected = get_megakernel_selection(server_args)
        if (
            spec is not None
            and expected is not None
            and (path, spec.name, spec.api_version) != expected.identity
        ):
            raise ValueError(
                f"{FLAG}: worker hook provider {path!r} differs from launch selection {expected!r}"
            )
        if spec is None or spec.register_hooks is None:
            return
        apply_provider_hooks(spec, self._plugin_source())

    def _plugin_source(self) -> HookSource:
        dist = next(
            (
                ep.dist.name
                for ep in entry_points(group=GENERAL_PLUGINS_GROUP)
                if ep.name == self.entry_point and ep.dist
            ),
            None,
        )
        return HookSource(plugin_name=self.entry_point, dist_name=dist)

    def find_spec_on_every_rank(
        self,
        *,
        hf_config: PretrainedConfig,
        is_draft: bool,
        selection: MegakernelSelection | None = None,
    ) -> Optional[MegakernelSpec]:
        """The spec every rank found; for a draft model, None when no rank has one
        registered; else raise on every rank."""
        archs = hf_config.architectures
        gpu_id = get_device().gpu_id
        target = self.get_device_target(gpu_id)
        spec, path, why = find_spec_with_path(architectures=archs, isa=target)
        spec, errors = self.check_spec(spec, why)
        why = "; ".join(errors)
        identity = None if spec is None else (path, spec.name, spec.api_version)
        if (
            identity is not None
            and not is_draft
            and selection is not None
            and selection.identity != identity
        ):
            why = (
                f"device {gpu_id} ({target}) selected {identity!r}, "
                f"but launch validated {selection!r}"
            )
            identity = None
        # Ranks branch together; one skipping the collectives below would hang its peers.
        lookups = _gather_tp(
            (
                spec_registered(archs, target=target) or spec_registered(archs),
                why,
                identity,
            )
        )
        if not any(is_registered for is_registered, _, _ in lookups):
            if is_draft:
                # A draft model may have no registered spec.
                logger.info("megakernel: %s; %s keeps its own forward", why, archs)
                return None
            # resolution found the target's spec, so the plugin failed to load here
            _refuse(
                [
                    f"{why} in the model workers, though argument resolution found it; "
                    "see 'Failed to load plugin' or 'Failed to execute general plugin' "
                    "above"
                ]
            )
        _refuse(
            [
                f"rank {rank}: {why}"
                for rank, (_, why, identity) in enumerate(lookups)
                if identity is None
            ]
        )
        if len({identity for *_, identity in lookups}) > 1:
            raise ValueError(
                f"{FLAG}: the ranks load different specs: "
                + "; ".join(
                    f"rank {r}: {ident}" for r, (*_, ident) in enumerate(lookups)
                )
            )
        return spec

    def requirement_reasons(
        self, *, spec: MegakernelSpec, hf_config: PretrainedConfig
    ) -> list[str]:
        """The spec's requirements this runner can check without the server arguments."""
        reasons = requirement_reasons(
            spec=spec,
            hf_config=hf_config,
            tp_size=get_parallel().tp_size,
            graph=get_exec().graph.cuda_graph_config,
        )
        kind = cast(ForwardOptions, spec).binding
        if kind and kind not in self.adapters.BINDING_KINDS:
            reasons.append(
                f"binding {kind!r} is not one of {sorted(self.adapters.BINDING_KINDS)}"
            )
        return reasons

    def plan(
        self,
        model_runner: ModelRunner,
    ) -> MegakernelBuild[_InstalledMegakernel] | None:
        """Validate the worker and describe how to bind the selected provider."""
        model = model_runner.model
        hf_config = model_runner.model_config.hf_config
        is_draft = model_runner.is_draft_worker
        spec = self.find_spec_on_every_rank(
            hf_config=hf_config,
            is_draft=is_draft,
            selection=get_megakernel_selection(model_runner.server_args),
        )
        if spec is None:
            return
        # Argument resolution checks the target against launch settings. Installation
        # checks the selected provider against this worker and its loaded model.
        options = cast(ForwardOptions, spec)

        def requirements():
            reasons = self.requirement_reasons(spec=spec, hf_config=hf_config)
            reasons += self.device_reasons(spec, get_device().gpu_id)
            return reasons

        reasons = _local_phase("worker requirements", requirements)
        if is_draft:
            # All ranks decline an optional draft together, before model validation.
            unmet = sorted(set().union(*_gather_tp(reasons)))
            if unmet:
                if get_parallel().tp_rank == 0:
                    logger.info(
                        "megakernel: %s does not serve this setup (%s); the draft "
                        "keeps its own forward",
                        spec.name,
                        "; ".join(unmet),
                    )
                return

        def preflight():
            tokens = _tokens_per_request()
            tensor_verify = tokens > 1 and options.tensor_verify_build is not None
            errors = reasons + _layout_reasons()
            if not tensor_verify:
                errors += _model_disable_reasons(
                    spec=spec, model=model, hf_config=hf_config
                )
            _refuse(errors)
            binding = self.adapters.binding_class(
                hf_config.architectures, kind=options.binding
            )(model=model, role="draft" if is_draft else "target")
            if isinstance(binding, MegakernelBinding):
                binding.is_capturing = self.is_capturing
            tensor_entry = (
                self.adapters.tensor_entry(options.tensor_verify_binding_kind, binding)
                if tensor_verify
                else None
            )
            return (
                tokens,
                tensor_entry,
                binding,
                deadline_s(get_device().watchdog_timeout),
                self.free_memory(),
            )

        tokens, tensor_entry, binding, timeout, free_before = _local_phase(
            "model validation", preflight
        )
        # The adapter may need TP agreement. All ranks must finish preflight first.
        if tensor_entry is not None and not self.adapters.supports_tensor_verify(
            tensor_entry, spec_name=spec.name
        ):
            return None
        context = BuildContext(
            widths=self.adapters.build_widths(
                spec.max_rows, tokens, hf_config.architectures, is_draft=is_draft
            ),
            tokens_per_request=tokens,
            deadline_s=timeout,
            binding=None
            if tokens > 1 and options.tensor_verify_binding_kind
            else binding,
        )
        start = time.perf_counter()

        def build_verify():
            weights = tensor_entry.weights_view(
                int(get_model().context_length), query_width=tokens
            )
            return options.tensor_verify_build(weights, float(context.deadline_s))

        def bind(built):
            entry = tensor_entry
            if entry is None and _decode_entry_kind(built):
                entry = self.adapters.tensor_entry(built.tensor_binding_kind, binding)
            return _InstalledMegakernel(
                built=built, binding=binding, prepare=spec.prepare, tensor_entry=entry
            )

        def stage_dispatch(installed):
            built = installed.built
            built_s = time.perf_counter() - start
            used_mib = (free_before - self.free_memory()) / 2**20
            if not built.widths:
                # A spec may cover no step while offering only draft-side entries.
                entries = _offered_entries(built)
                if built.draft_sampler is not None:
                    offers = "draft sampler"
                elif entries:
                    offers = "entries " + ", ".join(entries)
                else:
                    offers = "no step and no draft sampler"
                logger.info("megakernel: %s: %s", spec.name, offers)
                return
            logger.info(
                self.log_prefix
                + "megakernel: active (%s: %s; widths %s; %s numerics; built in %.1f s, "
                "%.1f MiB; wait deadline %.0f s)",
                spec.name,
                built.summary(),
                list(built.widths),
                spec.numerics.kind.value,
                built_s,
                used_mib,
                context.deadline_s,
            )
            return _stage_forward(
                model_runner,
                spec=spec,
                installed=installed,
                prefill_graph=options.prefill_graph,
                is_capturing=self.is_capturing,
                log_prefix=self.log_prefix,
            )

        return MegakernelBuild(
            spec=spec,
            context=context,
            bind=bind,
            stage_dispatch=stage_dispatch,
            build_override=build_verify if tensor_entry is not None else None,
        )


def _stage_forward(
    model_runner: ModelRunner,
    *,
    spec: MegakernelSpec,
    installed: _InstalledMegakernel,
    prefill_graph: bool,
    is_capturing: Callable[[], bool],
    log_prefix: str = "",
) -> Callable[[], None]:
    """Prepare the forward and graph checks before publishing on any TP rank."""
    dispatch = _Dispatch(
        built=installed.built,
        original=model_runner.model.forward,
        binding=installed.binding,
        tensor_entry=installed.tensor_entry,
        is_capturing=is_capturing,
    )
    forward = dispatch.wrapped()
    prefill = (
        _stage_prefill_body(model_runner.model, spec=spec, dispatch=dispatch)
        if prefill_graph
        else None
    )
    capture = (
        _CaptureCheck(
            spec=spec,
            dispatch=dispatch,
            log_prefix=log_prefix,
            entries_only=installed.entries_only,
        )
        if _decode_graphs_enabled()
        else None
    )

    def publish():
        model_runner.model.forward = forward
        if prefill is not None:
            prefill()
        if capture is not None:
            model_runner.capture_tail_hooks.append(capture)

    return publish


def _stage_prefill_body(
    model: torch.nn.Module, *, spec: MegakernelSpec, dispatch: _Dispatch
) -> Callable[[], None]:
    """Resolve the prefill graph body before publishing either forward."""
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
        _resolve_transformer_layer_model,
        set_external_prefill_body,
    )

    if not isinstance(dispatch.built, SupportsPrefillBody):
        _refuse([f"{spec.name} sets prefill_graph without SupportsPrefillBody"])
    layer_model = _resolve_transformer_layer_model(model)
    forward = dispatch.wrapped_body(layer_model.forward)

    def publish():
        layer_model.forward = forward
        set_external_prefill_body(model, dispatch.built)
        logger.info("megakernel: %s plans the prefill body", spec.name)

    return publish


class _CaptureCheck:
    """Once every decode graph is captured, log the ones that run the megakernel and
    refuse a runner none of whose graphs do."""

    def __init__(
        self,
        *,
        spec: MegakernelSpec,
        dispatch: _Dispatch,
        log_prefix: str = "",
        entries_only: bool = False,
    ):
        self.log_prefix = log_prefix
        self.entries_only = entries_only
        self.spec, self.dispatch = spec, dispatch
        self.is_done = False

    def __call__(
        self,
        runner: DecodeCudaGraphRunner,
        out: Any,
        forward_batch: ForwardBatch,
        num_tokens: int,
    ) -> None:
        captured = self.dispatch.captured
        if self.is_done or not set(runner.capture_bs) <= set(captured):
            return
        self.is_done = True
        if isinstance(self.dispatch.binding, MegakernelBinding):
            self.dispatch.binding.check_capture_aux(runner)
        self.dispatch.binding.assert_live()
        routed = sorted(bs for bs, step in captured.items() if step is not None)
        if not routed and not self.entries_only:
            raise ValueError(
                f"{active_flag()}: none of the {len(captured)} captured decode graphs "
                f"(batch sizes {sorted(captured)}) runs {self.spec.name}"
            )
        logger.info(
            self.log_prefix
            + "megakernel: %s runs the decode graphs of batch sizes %s (%d of "
            "%d); every other step runs the standard forward",
            self.spec.name,
            routed,
            len(routed),
            len(captured),
        )


def _tokens_per_request() -> int:
    """Tokens per request of this server's decode-phase steps."""
    spec_config = get_spec()
    if spec_config.speculative_algorithm is None:
        return 1
    return int(spec_config.speculative_num_draft_tokens or 1)


def _decode_graphs_enabled() -> bool:
    graph = get_exec().graph.cuda_graph_config
    return graph is not None and graph.decode.backend != Backend.DISABLED


def _refuse(reasons: list[str]) -> None:
    if reasons:
        raise ValueError(
            f"{active_flag()} cannot run this setup:\n  - " + "\n  - ".join(reasons)
        )


def megakernel_tensor_graph_variants(
    model: torch.nn.Module, existing: Optional[AttentionGraphVariants]
) -> Optional[AttentionGraphVariants]:
    installed = _installed(model)
    entry = None if installed is None else installed.tensor_entry
    return (
        entry.graph_variants() if existing is None and entry is not None else existing
    )


def megakernel_can_run_graph(
    model: torch.nn.Module, forward_batch: ForwardBatch
) -> bool:
    installed = _installed(model)
    if (
        installed is None
        or installed.tensor_entry is None
        or not _decode_entry_kind(installed.built)
    ):
        return True
    return installed.tensor_entry.can_run_graph(installed.built, forward_batch)


def configure_megakernel_aux(model: torch.nn.Module, layer_ids: Any) -> None:
    installed = _installed(model)
    if installed is not None and installed.tensor_entry is not None:
        installed.tensor_entry.configure_aux(installed.built, layer_ids)

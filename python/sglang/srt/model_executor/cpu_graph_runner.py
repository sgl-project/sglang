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
"""Run the model with cpu torch compile."""

# The implementation of CPUGraphRunner follows the CudaGraphRunner

from __future__ import annotations

import bisect
import copy
import itertools
import logging
import types
from contextlib import contextmanager
from typing import TYPE_CHECKING, Callable, Optional, Union

import torch
import torch.nn.functional as F
import tqdm

from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import (
    require_attn_tp_gather,
    require_gathered_buffer,
    require_mlp_sync,
    require_mlp_tp_gather,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.mem_cache.kv.decl import STATE_PART
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    PPProxyTensors,
    enable_num_token_non_padded,
    get_required_capture_hidden_mode,
    get_server_return_hidden_states_mode,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
from sglang.srt.model_loader.utils import resolve_language_model
from sglang.srt.runtime_context import (
    get_exec,
    get_flags,
    get_lora,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.utils import empty_context, get_free_cpu_memory, log_info_on_rank0
from sglang.srt.utils.patch_torch import monkey_patch_torch_compile

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# skip_cross_attention capture-mode helpers (CPU graph only)
# ---------------------------------------------------------------------------
# When CPUGraphRunner captures two graphs per batch size (one with cross-
# attention, one without), it uses this context variable so that
# encoder-decoder models (e.g. mllama) receive a compile-time-constant value
# for skip_cross_attention instead of a data-dependent branch to avoid recompiles.

_capture_skip_cross_attention: Optional[bool] = None
_compile_wrapper_counter = itertools.count()
# Dynamo requires an explicit upper bound for marked dynamic dimensions. Use a
# practical sentinel rather than a capture-bucket size so one graph can serve
# arbitrary request sizes within the model/runtime limits.
_DYNAMIC_DIM_MAX = 2**31 - 1

# ---------------------------------------------------------------------------
# Dynamo-compatible layer boundary containers
# ---------------------------------------------------------------------------
# TorchDynamo's tracer cannot instantiate C-extension msgspec.Struct instances
# directly via object.__new__, raising InternalTorchDynamoError. These lightweight
# __slots__ classes provide compatible interfaces during graph capture and replay.


class _DynamoCompatibleContribution:
    __slots__ = ("value", "update", "owed")

    def __init__(self, value, update, owed=None):
        self.value = value
        self.update = update
        self.owed = owed

    def for_boundary(self):
        from sglang.srt.layers.layer_boundary.output import (
            DeferredFinalize,
            UnreducedOutput,
        )

        if isinstance(self.owed, (UnreducedOutput, DeferredFinalize)):
            return self.owed
        return self.value

    def complete(self):
        from sglang.srt.layers.layer_boundary.residual.stream import DeclaredSum

        if isinstance(self.owed, DeclaredSum):
            value = self.owed.complete(self.value)
        elif self.owed is not None:
            value = self.owed.complete()
        else:
            return self.value
        self.value, self.owed = value, None
        return value

    def release(self):
        self.value = None
        self.owed = None


class _DynamoCompatibleDeclaredSum:
    __slots__ = ("group", "complete_sum")

    def __init__(self, group, complete_sum=None):
        self.group = group
        self.complete_sum = complete_sum

    def complete(self, value):
        if self.complete_sum is not None:
            return self.complete_sum(value)
        from sglang.srt.layers.layer_boundary.layout import _sum_group

        return _sum_group(self.group).all_reduce(value)


class _DynamoCompatibleOwedOutput:
    __slots__ = ("contribution",)

    def __init__(self, contribution):
        self.contribution = contribution


class _DynamoCompatibleExitDecision:
    __slots__ = ("defer_moe_finalize", "sum_in_reduce_scatter", "complete")

    def __init__(self, defer_moe_finalize, sum_in_reduce_scatter, complete):
        self.defer_moe_finalize = defer_moe_finalize
        self.sum_in_reduce_scatter = sum_in_reduce_scatter
        self.complete = complete


class _DynamoCompatibleUnreducedOutput:
    __slots__ = ("partial", "group", "reduce_to_dp_local", "complete_sum")

    def __init__(self, partial, group=None, reduce_to_dp_local=None, complete_sum=None):
        self.partial = partial
        self.group = group
        self.reduce_to_dp_local = reduce_to_dp_local
        self.complete_sum = complete_sum

    def complete(self):
        if self.complete_sum is not None:
            return self.complete_sum(self.partial)
        if self.reduce_to_dp_local is not None:
            return self.reduce_to_dp_local(self.partial)
        return self.group.all_reduce(self.partial)


_cpu_graph_patch_depth = 0
_saved_patch_state = None


# Re-entrant context manager patching layer boundary classes during capture and replay.
# Holding this context during capture and replay prevents Dynamo global guard failures
# (___check_obj_id) and graph breaks, while restoring original classes outside CPU graph.
@contextmanager
def cpu_graph_patch_boundary_classes():
    global _cpu_graph_patch_depth, _saved_patch_state
    if _cpu_graph_patch_depth == 0:
        import msgspec.structs

        import sglang.srt.layers.layer_boundary.residual.stream as stream_mod
        from sglang.srt.layers.layer_boundary import exit as exit_mod
        from sglang.srt.layers.layer_boundary import output as output_mod
        from sglang.srt.layers.layer_boundary import prepare as prepare_mod
        from sglang.srt.layers.layer_boundary import stage as stage_mod
        from sglang.srt.layers.layer_boundary.fusions import allreduce as allreduce_mod
        from sglang.srt.layers.layer_boundary.fusions import cutedsl as cutedsl_mod
        from sglang.srt.layers.layer_boundary.residual import access as access_mod

        declared_sum_modules = (stream_mod, prepare_mod, stage_mod)
        owed_output_modules = (stream_mod, access_mod)
        unreduced_output_modules = (
            stream_mod,
            prepare_mod,
            access_mod,
            exit_mod,
            output_mod,
            allreduce_mod,
            cutedsl_mod,
        )

        import sglang.srt.distributed.communication_op as comm_mod
        import sglang.srt.distributed.parallel_state as ps_mod

        # Temporarily unwrap deprecated getters in parallel_state and communication_op
        # to avoid graph breaks caused by sys._getframe() inside _warn_if_called_from_outside.
        unwrapped_getters = []
        for name in getattr(ps_mod, "_CONTEXT_NAME_OF", ()):
            fn = getattr(ps_mod, name, None)
            if fn and hasattr(fn, "__wrapped__"):
                unwrapped_getters.append((ps_mod, name, fn))
                setattr(ps_mod, name, fn.__wrapped__)
            comm_fn = getattr(comm_mod, name, None)
            if comm_fn and hasattr(comm_fn, "__wrapped__"):
                unwrapped_getters.append((comm_mod, name, comm_fn))
                setattr(comm_mod, name, comm_fn.__wrapped__)

        orig_replace = msgspec.structs.replace

        def compat_replace(obj, **changes):
            if isinstance(obj, msgspec.Struct):
                return orig_replace(obj, **changes)
            cls = type(obj)
            slots = getattr(cls, "__slots__", None)
            if slots is not None:
                kwargs = {s: getattr(obj, s) for s in slots}
                kwargs.update(changes)
                return cls(**kwargs)
            return orig_replace(obj, **changes)

        _saved_patch_state = {
            "contribution": stream_mod.Contribution,
            "declared_sum": [(m, m.DeclaredSum) for m in declared_sum_modules],
            "owed_output": [(m, m.OwedOutput) for m in owed_output_modules],
            "exit_decision": exit_mod.ExitDecision,
            "unreduced_output": [
                (m, m.UnreducedOutput) for m in unreduced_output_modules
            ],
            "unwrapped_getters": unwrapped_getters,
            "replace": orig_replace,
        }

        stream_mod.Contribution = _DynamoCompatibleContribution
        for m in declared_sum_modules:
            m.DeclaredSum = _DynamoCompatibleDeclaredSum
        for m in owed_output_modules:
            m.OwedOutput = _DynamoCompatibleOwedOutput
        exit_mod.ExitDecision = _DynamoCompatibleExitDecision
        for m in unreduced_output_modules:
            m.UnreducedOutput = _DynamoCompatibleUnreducedOutput
        msgspec.structs.replace = compat_replace

    _cpu_graph_patch_depth += 1
    try:
        yield
    finally:
        _cpu_graph_patch_depth -= 1
        if _cpu_graph_patch_depth == 0:
            import msgspec.structs

            import sglang.srt.layers.layer_boundary.residual.stream as stream_mod
            from sglang.srt.layers.layer_boundary import exit as exit_mod

            stream_mod.Contribution = _saved_patch_state["contribution"]
            for m, orig in _saved_patch_state["declared_sum"]:
                m.DeclaredSum = orig
            for m, orig in _saved_patch_state["owed_output"]:
                m.OwedOutput = orig
            exit_mod.ExitDecision = _saved_patch_state["exit_decision"]
            for m, orig in _saved_patch_state["unreduced_output"]:
                m.UnreducedOutput = orig
            for mod, name, orig in _saved_patch_state["unwrapped_getters"]:
                setattr(mod, name, orig)
            msgspec.structs.replace = _saved_patch_state["replace"]
            _saved_patch_state = None


def _compile_wrapper_forward(self, *args, **kwargs):
    with torch.no_grad():
        if self.model_forward is None:
            return self.model(*args, **kwargs)
        return self.model_forward(*args, **kwargs)


def _make_compile_wrapper(
    model: torch.nn.Module, model_forward: Optional[Callable] = None
) -> torch.nn.Module:
    wrapper_id = next(_compile_wrapper_counter)
    forward_code = _compile_wrapper_forward.__code__.replace(
        co_firstlineno=wrapper_id + 1
    )
    forward = types.FunctionType(
        forward_code,
        globals(),
        f"cpu_graph_forward_{wrapper_id}",
    )
    wrapper_type = type(
        f"CPUGraphCompileWrapper{wrapper_id}",
        (torch.nn.Module,),
        {"forward": forward},
    )
    wrapper = wrapper_type()
    wrapper.model = model
    wrapper.model_forward = model_forward
    return wrapper


class _PrefillForwardDispatcher:
    """Keep the model's ``forward`` attribute stable across graph replays.

    Different prefill buckets need different compiled callables, so the
    callable changes through ``active_forward`` instead of replacing
    ``module.forward`` for every request. This avoids Dynamo guards on the
    module instance dictionary changing during serving.
    """

    def __init__(self, original_forward: Callable):
        self.original_forward = original_forward
        self.active_forward: Optional[Callable] = None

    def __call__(self, *args, **kwargs):
        if self.active_forward is None:
            return self.original_forward(*args, **kwargs)
        return self.active_forward(*args, **kwargs)


def _install_prefill_forward_dispatcher(
    model: torch.nn.Module,
) -> _PrefillForwardDispatcher:
    dispatcher = getattr(model, "_sglang_prefill_forward_dispatcher", None)
    if not isinstance(dispatcher, _PrefillForwardDispatcher):
        dispatcher = _PrefillForwardDispatcher(model.forward)
        model._sglang_prefill_forward_dispatcher = dispatcher
    model.forward = dispatcher
    return dispatcher


@contextmanager
def _use_prefill_forward(
    dispatcher: _PrefillForwardDispatcher, compiled_forward: Callable
):
    previous = dispatcher.active_forward
    dispatcher.active_forward = compiled_forward
    try:
        yield
    finally:
        dispatcher.active_forward = previous


@contextmanager
def _disable_duck_shape():
    try:
        import torch.fx.experimental._config as fx_config
    except ImportError:
        yield
        return

    previous = fx_config.use_duck_shape
    fx_config.use_duck_shape = False
    try:
        yield
    finally:
        fx_config.use_duck_shape = previous


@contextmanager
def _disable_cpu_graph_custom_op_aliasing_check():
    try:
        import torch._functorch.config as functorch_config
    except ImportError:
        yield
        return

    if not hasattr(functorch_config, "check_custom_op_aliasing"):
        yield
        return

    with functorch_config.patch(check_custom_op_aliasing=False):
        yield


def get_capture_skip_cross_attention() -> Optional[bool]:
    """Return the active skip_cross_attention override, or None if not set."""
    return _capture_skip_cross_attention


@contextmanager
def capture_with_skip_cross_attention(skip: bool):
    """Pin skip_cross_attention to *skip* for the duration of the context."""
    global _capture_skip_cross_attention
    previous = _capture_skip_cross_attention
    _capture_skip_cross_attention = skip
    try:
        yield
    finally:
        _capture_skip_cross_attention = previous


def _mark_dynamic(
    *tensors: Optional[torch.Tensor], max_value: Optional[int] = None
) -> None:
    """Mark dim 0 dynamic with a broad runtime-compatible range."""
    dynamic_max = max_value or _DYNAMIC_DIM_MAX
    for t in tensors:
        if t is not None:
            if t.ndim > 0 and t.shape[0] == 1:
                torch._dynamo.maybe_mark_dynamic(t, 0)
            else:
                torch._dynamo.mark_dynamic(
                    t, 0, min=1, max=max(dynamic_max, int(t.shape[0]))
                )


def _mark_dynamic_axis(
    tensor: Optional[torch.Tensor], dim: int, max_value: Optional[int] = None
) -> None:
    if tensor is not None:
        if tensor.ndim > 0 and tensor.shape[dim] == 1:
            torch._dynamo.maybe_mark_dynamic(tensor, dim)
        else:
            dynamic_max = max_value or _DYNAMIC_DIM_MAX
            torch._dynamo.mark_dynamic(
                tensor, dim, min=1, max=max(dynamic_max, int(tensor.shape[dim]))
            )


if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner


@contextmanager
def patch_model(
    model: torch.nn.Module,
    enable_compile: bool,
    tp_group: GroupCoordinator,
    dynamic: Optional[bool] = None,
    model_forward: Optional[Callable] = None,
):
    """Patch the model to make it compatible with torch.compile"""
    backup_ca_comm = None

    try:
        if enable_compile:
            backup_ca_comm = tp_group.ca_comm
            # Use custom-allreduce here.
            # We found the custom allreduce is much faster than the built-in allreduce in torch,
            # even with ENABLE_INTRA_NODE_COMM=1.
            # tp_group.ca_comm = None
            with (
                cpu_graph_patch_boundary_classes(),
                _disable_duck_shape(),
                _disable_cpu_graph_custom_op_aliasing_check(),
                torch._dynamo.config.patch(allow_unspec_int_on_nn_module=True),
            ):
                compile_backend = envs.SGLANG_CPU_GRAPH_COMPILE_BACKEND.get()
                yield torch.compile(
                    _make_compile_wrapper(model, model_forward),
                    backend=compile_backend,
                    dynamic=dynamic,
                )
        else:
            yield model.forward
    finally:
        if enable_compile:
            tp_group.ca_comm = backup_ca_comm


def _get_mamba_pool(model_runner: ModelRunner):
    token_to_kv_pool = getattr(model_runner, "token_to_kv_pool", None)
    layer_router = getattr(token_to_kv_pool, "layer_router", None)
    if layer_router is None:
        return None
    return layer_router.part_view(STATE_PART)


def _install_cpu_compile_layer_caches(model_runner: ModelRunner):
    mamba_pool = _get_mamba_pool(model_runner)
    if mamba_pool is None or mamba_pool.mamba_cache is None:
        return
    mamba_cache = mamba_pool.mamba_cache

    layer_caches = [
        mamba_cache.at_layer_idx(layer_idx)
        for layer_idx in range(mamba_pool.num_mamba_layers)
    ]

    def get_layer_cache(layer_id: int):
        return layer_caches[layer_id]

    mamba_pool.mamba2_layer_cache = get_layer_cache


def set_torch_compile_config():
    import torch._dynamo.config
    import torch._inductor.config

    torch._inductor.config.fx_graph_cache = True  # Experimental feature to reduce compilation times, will be on by default in future
    torch._inductor.config.freezing = True
    torch._dynamo.config.accumulated_cache_size_limit = 1024
    if hasattr(torch._dynamo.config, "cache_size_limit"):
        torch._dynamo.config.cache_size_limit = 1024
    torch._dynamo.config.assume_static_by_default = True
    register_inductor_fallback_ops()
    monkey_patch_torch_compile()


def get_batch_sizes_to_capture(model_runner: ModelRunner):
    # CPU decode graph buckets are normalized into decode.bs by ServerArgs.
    # Users can customize them with --cuda-graph-bs-decode.
    capture_bs = get_exec().graph.cuda_graph_config.decode.bs
    assert capture_bs and min(capture_bs) > 0, f"{capture_bs=}"
    capture_bs = [bs for bs in capture_bs if bs <= model_runner.req_to_token_pool.size]
    capture_bs = list(sorted(set(capture_bs)))
    assert len(capture_bs) > 0 and capture_bs[0] > 0, f"{capture_bs=}"
    return capture_bs


_CPU_COMPILE_FAKE_OPS: set[str] = set()
_CPU_COMPILE_FAKE_OPS_REGISTERED = False
_CPU_COMPILE_FAKE_TP_SIZE: int = 1


def register_cpu_compile_fake(op_name: str):
    def decorator(fn):
        try:
            torch.library.register_fake(f"sgl_kernel::{op_name}")(fn)
            _CPU_COMPILE_FAKE_OPS.add(op_name)
        except (RuntimeError, AttributeError):
            pass
        return fn

    return decorator


def register_inductor_fallback_ops():
    from torch._inductor.lowering import lowerings, make_fallback

    sgl_kernel_ops = torch.ops.sgl_kernel
    for op_name in sorted(_CPU_COMPILE_FAKE_OPS):
        try:
            op = getattr(getattr(sgl_kernel_ops, op_name), "default")
        except AttributeError:
            continue
        if op not in lowerings:
            make_fallback(op, warn=False)


def register_fake_ops(tp_size: int):
    """
    Registers fake/meta implementations for all custom sgl_kernel CPU operators
    using torch.library.register_fake to support torch.compile
    """
    global _CPU_COMPILE_FAKE_OPS_REGISTERED, _CPU_COMPILE_FAKE_TP_SIZE
    _CPU_COMPILE_FAKE_TP_SIZE = tp_size
    if _CPU_COMPILE_FAKE_OPS_REGISTERED:
        return

    def add_position_dependency(output, positions):
        position_zero = positions.to(output.dtype).sum() * 0
        return output + position_zero

    none_return_ops = [
        "shm_allreduce",
        "shm_allgather_into_tensor",
        "shm_reduce_scatter_tensor",
        "bmm_cpu",
        "fused_add_rmsnorm_cpu",
        "decode_attention_cpu",
        "extend_attention_cpu",
        "gemma_fused_add_rmsnorm_cpu",
        "fused_sigmoid_mul_cpu",
        "silu_and_mul_clamp_cpu",
        "rotary_embedding_cpu",
        "apply_rotary_pos_emb_cpu",
        "apply_rotary_emb_cpu",
        "multimodal_rotary_embedding_cpu",
        "apply_multidimensional_rope_cpu",
        "store_cache_cpu",
    ]
    for op in none_return_ops:

        @register_cpu_compile_fake(op)
        def _(*args, **kwargs):
            return

    for op in [
        "rmsnorm_cpu",
        "layernorm_cpu",
        "fused_add_layernorm_cpu",
        "l2norm_cpu",
        "fused_rmsnorm_gated_cpu",
        "mamba_gated_rmsnorm_cpu",
        "shared_expert_cpu",
        "causal_conv1d_update_cpu",
        "causal_conv1d_fwd_cpu",
        "gemma_rmsnorm_cpu",
        "gemma3_rmsnorm_cpu",
        "gemma4_rmsnorm_cpu",
    ]:

        @register_cpu_compile_fake(op)
        def _(input, *args, **kwargs):
            return torch.empty_like(input)

    @register_cpu_compile_fake("fused_qk_rmsnorm_cpu")
    def _(q, k, *args, **kwargs):
        return torch.empty_like(q), torch.empty_like(k)

    @register_cpu_compile_fake("fused_qk_rmsnorm_sumsq_cpu")
    def _(q, k):
        return torch.empty((q.shape[0], 2), dtype=torch.float32, device=q.device)

    @register_cpu_compile_fake("fused_qk_rmsnorm_apply_from_stats_cpu")
    def _(q, k, *args, **kwargs):
        return torch.empty_like(q), torch.empty_like(k)

    @register_cpu_compile_fake("fused_dual_residual_rmsnorm_cpu")
    def _(x, residual, w1, w2, eps):
        return torch.empty_like(x), torch.empty_like(x)

    @register_cpu_compile_fake("mhc_pre_cpu")
    def _(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight=None,
        norm_eps=None,
        eps_outside_sqrt=False,
        n_splits_pre=32,
    ):
        num_tokens, hc_mult, hidden_size = residual.shape
        post_mix = residual.new_empty((num_tokens, hc_mult, 1), dtype=torch.float32)
        comb_mix = residual.new_empty(
            (num_tokens, hc_mult, hc_mult), dtype=torch.float32
        )
        layer_input = residual.new_empty((num_tokens, hidden_size))
        return post_mix, comb_mix, layer_input

    @register_cpu_compile_fake("mhc_post_cpu")
    def _(x, residual, post_layer_mix, comb_res_mix):
        return torch.empty_like(residual)

    @register_cpu_compile_fake("mhc_fused_post_pre_cpu")
    def _(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight=None,
        norm_eps=None,
        eps_outside_sqrt=False,
    ):
        num_tokens, hc_mult, hidden_size = residual.shape
        cur_residual = torch.empty_like(residual)
        post_mix = residual.new_empty((num_tokens, hc_mult, 1), dtype=torch.float32)
        comb_mix = residual.new_empty(
            (num_tokens, hc_mult, hc_mult), dtype=torch.float32
        )
        layer_input = residual.new_empty((num_tokens, hidden_size))
        return cur_residual, post_mix, comb_mix, layer_input

    @register_cpu_compile_fake("hc_split_sinkhorn_cpu")
    def _(mixes, hc_scale, hc_base, sinkhorn_iters, eps):
        b, s, _ = mixes.shape
        pre = mixes.new_empty((b, s, 4), dtype=torch.float32)
        post = mixes.new_empty((b, s, 4), dtype=torch.float32)
        comb = mixes.new_empty((b, s, 4, 4), dtype=torch.float32)
        return pre, post, comb

    @register_cpu_compile_fake("hc_mix_stats_sinkhorn_cpu")
    def _(
        x_flat,
        fn,
        hc_scale,
        hc_base,
        sinkhorn_iters,
        rms_eps,
        hc_eps,
    ):
        num_tokens = x_flat.shape[0]
        pre = x_flat.new_empty((num_tokens, 4), dtype=torch.float32)
        post = x_flat.new_empty((num_tokens, 4), dtype=torch.float32)
        comb = x_flat.new_empty((num_tokens, 4, 4), dtype=torch.float32)
        return pre, post, comb

    @register_cpu_compile_fake("hc_combine_cpu")
    def _(x_flat, pre):
        return x_flat.new_empty((x_flat.shape[0], x_flat.shape[1] // 4))

    @register_cpu_compile_fake("fused_qk_gemma_rmsnorm_cpu")
    def _(q, k, q_weight, k_weight, eps, head_dim):
        return torch.empty_like(q), torch.empty_like(k)

    @register_cpu_compile_fake("fused_qk_gemma_rmsnorm_with_gate_cpu")
    def _(q_gate, k, q_weight, k_weight, eps, head_dim, num_head):
        seq_len = q_gate.shape[0]
        num_head_kv = k.shape[1] // head_dim
        q_out = q_gate.new_empty((seq_len * num_head, head_dim))
        k_out = k.new_empty((seq_len * num_head_kv, head_dim))
        gate_out = q_gate.new_empty((seq_len * num_head, head_dim))
        return q_out, k_out, gate_out

    if hasattr(torch.ops.sgl_kernel, "gemma4_fused_routing_cpu"):

        @register_cpu_compile_fake("gemma4_fused_routing_cpu")
        def _gemma4_fused_routing_cpu_fake(gating_output, per_expert_scale, topk):
            output_shape = (gating_output.shape[0], topk)
            return (
                gating_output.new_empty(output_shape, dtype=torch.float32),
                gating_output.new_empty(output_shape, dtype=torch.int32),
            )

    if hasattr(torch.ops.sgl_kernel, "gemma_routing_post_topk_cpu"):

        @register_cpu_compile_fake("gemma_routing_post_topk_cpu")
        def _gemma_routing_post_topk_cpu_fake(topk_logits, topk_ids, per_expert_scale):
            return (
                topk_logits.new_empty(topk_logits.shape, dtype=torch.float32),
                topk_ids.new_empty(topk_ids.shape, dtype=torch.int32),
            )

    if hasattr(torch.ops.sgl_kernel, "gemma_qkv_rmsnorm_cpu"):

        @register_cpu_compile_fake("gemma_qkv_rmsnorm_cpu")
        def _gemma_qkv_rmsnorm_cpu_fake(
            q, k, v, q_weight, k_weight, num_q_heads, num_kv_heads, head_dim, eps
        ):
            return None

    if hasattr(torch.ops.sgl_kernel, "gemma_rmsnorm_residual_scalar_cpu"):

        @register_cpu_compile_fake("gemma_rmsnorm_residual_scalar_cpu")
        def _gemma_rmsnorm_residual_scalar_cpu_fake(
            input, weight, residual, scalar, eps
        ):
            return torch.empty_like(input)

    if hasattr(torch.ops.sgl_kernel, "gemma_dual_rmsnorm_residual_scalar_cpu"):

        @register_cpu_compile_fake("gemma_dual_rmsnorm_residual_scalar_cpu")
        def _gemma_dual_rmsnorm_residual_scalar_cpu_fake(
            x1, weight1, x2, weight2, weight3, residual, scalar, eps1, eps2, eps3
        ):
            return torch.empty_like(x1)

    @register_cpu_compile_fake("shm_allgather")
    def _(data, dim):
        return torch.cat([data] * _CPU_COMPILE_FAKE_TP_SIZE, dim=dim)

    @register_cpu_compile_fake("fused_experts_cpu")
    def _(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        inplace,
        moe_comp_method,
        w1_scale,
        w2_scale,
        w1_zero,
        w2_zero,
        block_size,
        w1_bias,
        w2_bias,
        alpha,
        limit,
        is_vnni,
        activation=None,
    ):
        if inplace:
            return hidden_states
        return torch.empty_like(hidden_states, dtype=torch.bfloat16)

    @register_cpu_compile_fake("qkv_proj_with_rope")
    def _(
        hidden_states,
        q_a_proj_weight,
        q_b_proj_weight,
        kv_a_proj_weight,
        w_kc,
        q_a_layernorm_weight,
        kv_a_layernorm_weight,
        positions,
        cos_sin_cache,
        eps,
        use_int8_w8a8,
        use_fp8_w8a16,
        q_a_proj_scale,
        q_b_proj_scale,
        kv_a_proj_scale,
        w_scale,
        is_vnni,
        block_size,
    ):
        num_seqs = hidden_states.shape[0]
        num_heads = w_kc.shape[0]
        kv_lora_rank = w_kc.shape[1]
        qk_rope_head_dim = kv_a_proj_weight.shape[0] - kv_lora_rank
        q_input = torch.empty(
            num_seqs,
            num_heads,
            kv_lora_rank + qk_rope_head_dim,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        k_input = torch.empty(
            num_seqs,
            1,
            kv_lora_rank + qk_rope_head_dim,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        q_input = add_position_dependency(q_input, positions)
        k_input = add_position_dependency(k_input, positions)
        v_input = k_input.narrow(-1, 0, kv_lora_rank)
        return q_input, k_input, v_input

    @register_cpu_compile_fake("qkv_proj_with_rope_fused_weight")
    def _(
        hidden_states,
        q_a_proj_weight,
        q_b_proj_weight,
        w_kc,
        q_a_layernorm_weight,
        kv_a_layernorm_weight,
        positions,
        cos_sin_cache,
        eps,
        use_int8_w8a8,
        use_fp8_w8a16,
        qkv_a_proj_scale,
        q_b_proj_scale,
        w_scale,
        is_vnni,
        block_size,
        q_lora_rank,
        kv_lora_rank,
        qk_rope_head_dim,
    ):
        num_seqs = hidden_states.shape[0]
        num_heads = w_kc.shape[0]
        kv_lora_rank = w_kc.shape[1]
        weight_chunks = torch.split(
            q_a_proj_weight, [q_lora_rank, kv_lora_rank + qk_rope_head_dim], dim=0
        )
        qk_rope_head_dim = weight_chunks[1].shape[0] - kv_lora_rank
        q_input = torch.empty(
            num_seqs,
            num_heads,
            kv_lora_rank + qk_rope_head_dim,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        k_input = torch.empty(
            num_seqs,
            1,
            kv_lora_rank + qk_rope_head_dim,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        q_input = add_position_dependency(q_input, positions)
        k_input = add_position_dependency(k_input, positions)
        v_input = k_input.narrow(-1, 0, kv_lora_rank)
        return q_input, k_input, v_input

    def get_n_size(mat2, is_vnni):
        tile_n = 16
        if mat2.dtype == torch.float32:
            return mat2.shape[1]
        if not is_vnni and mat2.dim() == 2 and mat2.shape[0] < tile_n:
            return mat2.shape[1]
        return mat2.shape[0]

    @register_cpu_compile_fake("weight_packed_linear")
    def _(mat1, mat2, bias, is_vnni):
        N = get_n_size(mat2, is_vnni)
        # The non-FMA kernel flattens leading dimensions for GEMM and restores
        # them before returning. The FP32/FMA path only accepts a 2D mat1.
        output_shape = (
            list(mat1.shape) if mat2.dtype != torch.float32 else [mat1.shape[0], N]
        )
        output_shape[-1] = N
        return mat1.new_empty(output_shape)

    @register_cpu_compile_fake("per_token_quant_int8_cpu")
    def _(input):
        M = input.shape[0]
        # The C++ kernel stores quantized values as uint8, not signed int8.
        Aq = input.new_empty(input.shape, dtype=torch.uint8)
        As = input.new_empty(M, dtype=torch.float32)
        return Aq, As

    @register_cpu_compile_fake("sgl_per_token_group_quant_8bit_cpu")
    def _(input, group_size, eps):
        scale_shape = (*input.shape[:-1], input.shape[-1] // group_size)
        return (
            torch.empty_like(input, dtype=torch.float8_e4m3fn),
            input.new_empty(scale_shape, dtype=torch.float32),
        )

    @register_cpu_compile_fake("sgl_per_token_quant_fp8_cpu")
    def _(input):
        return (
            torch.empty_like(input, dtype=torch.float8_e4m3fn),
            input.new_empty(input.shape[0], 1, dtype=torch.float32),
        )

    @register_cpu_compile_fake("sgl_per_tensor_quant_fp8_cpu")
    def _(input, scale):
        return (
            torch.empty_like(input, dtype=torch.float8_e4m3fn),
            input.new_empty(1, dtype=torch.float32),
        )

    @register_cpu_compile_fake("mxfp8_group_quantize_cpu")
    def _(input):
        return (
            torch.empty_like(input, dtype=torch.float8_e4m3fn),
            input.new_empty(input.shape[0], input.shape[1] // 32, dtype=torch.uint8),
        )

    @register_cpu_compile_fake("int8_scaled_mm_cpu")
    def _(mat1, mat2, scales1, scales2, bias, out_dtype, is_vnni):
        M = mat1.shape[0]
        N = mat2.shape[0]
        out = mat1.new_empty(M, N, dtype=out_dtype)
        return out

    @register_cpu_compile_fake("grouped_topk_cpu")
    def _(
        hidden_states,
        gating_output,
        topk,
        renormalize,
        num_expert_group,
        topk_group,
        num_fused_shared_experts,
        routed_scaling_factor,
        num_token_non_padded,
    ):
        num_tokens = hidden_states.shape[0]
        shape = (num_tokens, topk)
        device = hidden_states.device
        topk_weights = torch.empty(shape, device=device, dtype=torch.float32)
        topk_ids = torch.empty(shape, device=device, dtype=torch.int)
        return topk_weights, topk_ids

    @register_cpu_compile_fake("biased_grouped_topk_cpu")
    def _(
        hidden_states,
        gating_output,
        correction_bias,
        topk,
        renormalize,
        num_expert_group,
        topk_group,
        num_fused_shared_experts,
        routed_scaling_factor,
        num_token_non_padded,
        shared_expert_weight=1.0,
    ):
        num_tokens = hidden_states.shape[0]
        shape = (num_tokens, topk)
        device = hidden_states.device
        topk_weights = torch.empty(shape, device=device, dtype=torch.float32)
        topk_ids = torch.empty(shape, device=device, dtype=torch.int)
        return topk_weights, topk_ids

    @register_cpu_compile_fake("topk_sigmoid_cpu")
    def _(hidden_states, gating_output, topk, renormalize, correction_bias=None):
        num_tokens = hidden_states.shape[0]
        shape = (num_tokens, topk)
        return (
            torch.empty(shape, device=hidden_states.device, dtype=torch.float),
            torch.empty(shape, device=hidden_states.device, dtype=torch.int),
        )

    @register_cpu_compile_fake("fused_moe_router_cpu")
    def _(
        moe_softcapping,
        hidden_states,
        gating_output,
        topk,
        renormalize,
        correction_bias=None,
    ):
        shape = (hidden_states.shape[0], topk)
        return (
            torch.empty(shape, device=hidden_states.device, dtype=torch.float32),
            torch.empty(shape, device=hidden_states.device, dtype=torch.int32),
        )

    @register_cpu_compile_fake("topk_softmax_cpu")
    def _(
        hidden_states,
        gating_output,
        topk,
        renormalize,
        correction_bias=None,
    ):
        num_tokens = hidden_states.shape[0]
        shape = (num_tokens, topk)
        return (
            torch.empty(shape, device=hidden_states.device, dtype=torch.float),
            torch.empty(shape, device=hidden_states.device, dtype=torch.int),
        )

    @register_cpu_compile_fake("topk_sqrtsoftplus_cpu")
    def _(
        hidden_states,
        gating_output,
        topk,
        renormalize,
        correction_bias=None,
    ):
        num_tokens = hidden_states.shape[0]
        shape = (num_tokens, topk)
        return (
            torch.empty(shape, device=hidden_states.device, dtype=torch.float32),
            torch.empty(shape, device=hidden_states.device, dtype=torch.int32),
        )

    for act_op in [
        "silu_and_mul_cpu",
        "gelu_tanh_and_mul_cpu",
        "gelu_and_mul_cpu",
    ]:

        @register_cpu_compile_fake(act_op)
        def _(input):
            sizes = list(input.shape)
            last_dim = input.dim() - 1
            d = sizes[last_dim] // 2
            sizes[last_dim] = d
            return input.new_empty(sizes)

    @register_cpu_compile_fake("fp8_per_tensor_scaled_mm_cpu")
    @register_cpu_compile_fake("int8_scaled_mm_with_quant")
    def _(
        mat1,
        mat2,
        scales2,
        bias,
        out_dtype,
        is_vnni,
    ):
        M = mat1.shape[0]
        N = mat2.shape[0]
        return mat1.new_empty(M, N, dtype=out_dtype)

    @register_cpu_compile_fake("fp8_scaled_mm_cpu")
    def _(mat1, mat2, scales2, block_size, bias, out_dtype, is_vnni, input_scale=None):
        n = mat2.shape[0] * mat2.shape[3] if mat2.ndim == 4 else mat2.shape[0]
        return mat1.new_empty((*mat1.shape[:-1], n), dtype=out_dtype)

    @register_cpu_compile_fake("mxfp4_scaled_mm_cpu")
    def _(mat1, mat2, scales2, bias, is_vnni):
        sizes = list(mat1.shape)
        sizes[-1] = mat2.shape[0]
        return mat1.new_empty(sizes)

    @register_cpu_compile_fake("int4_scaled_mm_cpu")
    def _(x, w, w_zeros, w_scales, bias):
        sizes = list(x.shape)
        sizes[-1] = w_scales.shape[0] * w_scales.shape[-1]
        return x.new_empty(sizes)

    @register_cpu_compile_fake("fused_linear_sigmoid_mul")
    def _(
        mat1,
        mat2,
        bias,
        is_vnni,
        post_mul_mat,
    ):
        M = mat1.shape[0]
        N = post_mul_mat.shape[1]
        return mat1.new_empty(M, N)

    @register_cpu_compile_fake("fused_qkvzba_split_reshape_cat_cpu")
    def _(mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v):
        batch = mixed_qkvz.shape[0]
        qkv_dim = num_heads_qk * head_qk * 2 + num_heads_v * head_v
        mixed_qkv = mixed_qkvz.new_empty(batch, qkv_dim)
        z = mixed_qkvz.new_empty(batch, num_heads_v, head_v)
        b = mixed_ba.new_empty(batch, num_heads_v)
        a = mixed_ba.new_empty(batch, num_heads_v)
        return mixed_qkv, z, b, a

    @register_cpu_compile_fake("fused_qkvzba_split_reshape_cat_contiguous_cpu")
    def _(mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v):
        batch = mixed_qkvz.shape[0]
        qkv_dim = num_heads_qk * head_qk * 2 + num_heads_v * head_v
        mixed_qkv = mixed_qkvz.new_empty(batch, qkv_dim)
        z = mixed_qkvz.new_empty(batch, num_heads_v, head_v)
        b = mixed_ba.new_empty(batch, num_heads_v)
        a = mixed_ba.new_empty(batch, num_heads_v)
        return mixed_qkv, z, b, a

    @register_cpu_compile_fake("fused_input_proj_cpu")
    def _(hidden_states, qkvz_weight, ba_weight, is_vnni):
        batch = hidden_states.shape[0]
        qkvz_dim = qkvz_weight.shape[0]
        ba_dim = ba_weight.shape[0]
        return hidden_states.new_empty(batch, qkvz_dim), hidden_states.new_empty(
            batch, ba_dim
        )

    @register_cpu_compile_fake("fused_sigmoid_gating_delta_rule_update_cpu")
    def _(
        A_log,
        dt_bias,
        q,
        k,
        v,
        a,
        b,
        initial_state_source,
        initial_state_indices,
        cu_seqlens,
        use_qk_l2norm_in_kernel,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        is_kda=False,
        lower_bound=None,
        disable_state_update=False,
        intermediate_states_buffer=None,
        intermediate_state_indices=None,
        cache_steps=None,
        retrieve_parent_token=None,
    ):
        assert q.dim() == 4
        assert v.dim() == 4
        batch_size = q.shape[1]
        seq_len = q.shape[0]
        v_num_heads = v.shape[2]
        v_head_dim = v.shape[3]
        if is_kda:
            return q.new_empty(seq_len, batch_size, v_num_heads, v_head_dim)
        return q.new_empty(batch_size, seq_len, v_num_heads, v_head_dim)

    @register_cpu_compile_fake("fused_gdn_gating_cpu")
    def _(A_log, a, b, dt_bias):
        batch = a.shape[0]
        num_heads = a.shape[1]
        out = a.new_empty(1, batch, num_heads, dtype=torch.float)
        beta = b.new_empty(1, batch, num_heads)
        return out, beta

    @register_cpu_compile_fake("chunk_gated_delta_rule_cpu")
    def _(
        query,
        key,
        value,
        g,
        beta,
        initial_state,
        output_final_state,
        cu_seqlens,
        head_first,
        use_qk_l2norm_in_kernel,
        initial_state_indices,
        eps=1e-6,
    ):
        output = torch.empty_like(value)
        assert initial_state is not None
        return output

    @register_cpu_compile_fake("chunk_kda_cpu")
    def _(
        query,
        key,
        value,
        g,
        beta,
        scale,
        initial_state,
        initial_state_indices,
        cu_seqlens,
        use_qk_l2norm_in_kernel=False,
        A_log=None,
        dt_bias=None,
        lower_bound=None,
        beta_is_raw=False,
        track_state=None,
        track_chunk_idx=None,
        eps=1e-6,
        out=None,
    ):
        output = out if out is not None else torch.empty_like(value)
        assert initial_state is not None
        return output

    @register_cpu_compile_fake("conv3d_embed_cpu")
    def _(x, weight, bias=None, is_vnni=False):
        c_out = bias.shape[0] if bias is not None else weight.shape[0]
        # CPU conv3d is a patch-embedding GEMM whose D/H/W output is one.
        return x.new_empty((x.shape[0], c_out))

    _CPU_COMPILE_FAKE_OPS_REGISTERED = True


def validate_cpu_graph_dp_support(
    *,
    attn_dp_enabled: bool,
    require_mlp_tp_gather: bool,
    require_mlp_sync: bool,
    require_gathered_buffer: bool,
    require_attn_tp_gather: bool,
) -> None:
    assert not require_mlp_tp_gather, (
        "CPUGraphRunner does not support MLP TP gather yet."
    )
    assert not require_mlp_sync, "CPUGraphRunner does not support MLP sync yet."
    assert not require_gathered_buffer, (
        "CPUGraphRunner does not support gathered buffer yet."
    )
    assert not require_attn_tp_gather, (
        "CPUGraphRunner does not support attn TP gather yet."
    )
    assert not attn_dp_enabled, "CPUGraphRunner does not support DP attention yet."


def _is_primary_capture_rank() -> bool:
    parallel = get_parallel()
    return (getattr(parallel, "dp_rank", 0) or 0) == 0 and parallel.tp_rank == 0


class CPUGraphRunner:
    """CPU torch.compile runner for decode and prefill buckets.

    Decode uses batch-size buckets. Prefill uses total-token buckets. Static
    padding follows the server setting; ``SGLANG_TORCH_DYNAMIC_SHAPE=1`` adds
    one dynamic fallback per phase, while the default is eager fallback.
    """

    graphs: dict = {}
    graphs_cross: dict = {}
    decode_dynamic_graphs: dict = {}
    decode_dynamic_batch_templates: dict = {}
    disable_padding: bool = False
    max_bs: int = 0
    model_is_mrope: bool = False
    is_generation: bool = True
    capture_num_tokens: list = []
    prefill_graphs: dict = {}
    prefill_graphs_bs1: dict = {}
    prefill_dynamic_graph: Optional[Callable] = None
    prefill_dynamic_graph_bs1: Optional[Callable] = None
    capture_hidden_mode: CaptureHiddenMode = CaptureHiddenMode.NULL
    skip_guard_eval_on_replay: bool = False

    def __init__(self, model_runner: ModelRunner):
        # Parse args
        self.model_runner = model_runner
        self.device = model_runner.device
        # Decode steps (and hence decode graphs) only exist for generation
        # models -- embedding/reward/classification models only ever run
        # EXTEND. Gate the decode-only setup below on this instead of
        # skipping construction entirely (that would also deny non-generation
        # models the prefill graph, which *is* meaningful for them).
        self.is_generation = model_runner.is_generation
        self.return_hidden_states_mode = (
            CaptureHiddenMode.NULL
            if model_runner.is_draft_worker
            else get_server_return_hidden_states_mode()
        )
        # bs -> compiled fn (text-only / skip_cross_attention=True)
        self.graphs = {}
        # bs -> compiled fn (cross-attention / skip_cross_attention=False, enc-dec only)
        self.graphs_cross = {}
        # Dynamic decode fallback keyed by skip_cross_attention.
        self.decode_dynamic_graphs = {}
        self.decode_dynamic_batch_templates = {}
        self.output_buffers = {}
        self.enable_torch_compile = get_flags().capture.enable_torch_compile
        if self.enable_torch_compile:
            _install_cpu_compile_layer_caches(self.model_runner)
        self.enable_dynamic_graph = envs.SGLANG_TORCH_DYNAMIC_SHAPE.get()
        self.disable_padding = get_exec().graph.disable_cuda_graph_padding
        self.is_encoder_decoder = model_runner.model_config.is_encoder_decoder
        self.skip_guard_eval_on_replay = self._init_skip_guard_eval()
        self.model_is_mrope = model_runner.model_config.model_is_mrope
        self.require_gathered_buffer = require_gathered_buffer()
        self.require_mlp_tp_gather = require_mlp_tp_gather()
        self.require_mlp_sync = require_mlp_sync()
        self.require_attn_tp_gather = require_attn_tp_gather()
        self.enable_two_batch_overlap = get_exec().overlap.enable_two_batch_overlap
        self.enable_profile_cuda_graph = get_exec().graph.enable_profile_cuda_graph
        self.tp_size = get_parallel().tp_size
        self.dp_size = get_parallel().num_dp_ranks
        self.pp_size = get_parallel().pp_size

        self.capture_forward_mode = ForwardMode.DECODE
        self.capture_hidden_mode = self.return_hidden_states_mode
        self._prefill_graph_model = self._get_prefill_graph_model()
        self._prefill_uses_eager_logits_tail = (
            self._prefill_graph_model is not self.model_runner.model
        )
        self._prefill_forward_dispatcher = None
        existing_dispatcher = getattr(
            self._prefill_graph_model, "_sglang_prefill_forward_dispatcher", None
        )
        # Compile the real bound method, not the dispatcher. The dispatcher is
        # only the stable bridge used when outer model.forward calls this module.
        self._prefill_original_forward = (
            (
                existing_dispatcher.original_forward
                if isinstance(existing_dispatcher, _PrefillForwardDispatcher)
                else self._prefill_graph_model.forward
            )
            if self._prefill_uses_eager_logits_tail
            else None
        )
        if self._prefill_uses_eager_logits_tail:
            # Install before decode capture so every decode graph sees the same
            # instance-level forward shape; prefill only changes active_forward.
            self._prefill_forward_dispatcher = _install_prefill_forward_dispatcher(
                self._prefill_graph_model
            )
        # Static capture width: CPU graphs are decode-only.
        self.captured_req_width = 1

        assert not get_lora().enable_lora, "CPUGraphRunner does not support LoRA yet."
        assert not self.enable_two_batch_overlap, (
            "CPUGraphRunner does not support two batch overlap yet."
        )
        validate_cpu_graph_dp_support(
            attn_dp_enabled=get_parallel().attn_dp_enabled,
            require_mlp_tp_gather=self.require_mlp_tp_gather,
            require_mlp_sync=self.require_mlp_sync,
            require_gathered_buffer=self.require_gathered_buffer,
            require_attn_tp_gather=self.require_attn_tp_gather,
        )
        assert model_runner.spec_algorithm.is_none(), (
            "CPUGraphRunner does not support speculative inference yet."
        )

        assert self.pp_size == 1, "CPUGraphRunner does not support PP yet."

        decode_disabled = check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED)
        if self.is_generation and not decode_disabled:
            # Batch sizes to capture
            self.capture_bs = get_batch_sizes_to_capture(model_runner)
            log_info_on_rank0(logger, f"Capture cpu graph bs {self.capture_bs}")
            self.dynamic_decode_max_bs = model_runner.req_to_token_pool.size
            # bs -> ForwardBatch (text-only / skip_cross_attention=True)
            self.captured_forward_batches = {}
            # bs -> ForwardBatch (cross-attention / skip=False, enc-dec only)
            self.captured_forward_batches_cross = {}
            # Attention backend
            self.max_bs = max(self.capture_bs)
            if self.enable_dynamic_graph:
                self.dynamic_capture_bs = min(
                    self.max_bs + 1, model_runner.req_to_token_pool.size
                )
            else:
                self.dynamic_capture_bs = self.max_bs
            self.capture_buffer_bs = max(self.max_bs, self.dynamic_capture_bs)
            self.capture_buffer_num_token = (
                self.capture_buffer_bs * self.captured_req_width
            )
            self.model_runner.attn_backend.init_cpu_graph_state(
                self.capture_buffer_bs, self.capture_buffer_num_token
            )

            self.encoder_len_fill_value = 0
            self.seq_len_fill_value = (
                self.model_runner.attn_backend.get_cpu_graph_seq_len_fill_value()
            )
        else:
            # No decode steps for non-generation (embedding/reward/classification)
            # models or when decode graph is disabled -- leave decode state empty;
            # can_run_graph rejects DECODE mode below and everything falls through to the prefill path.
            self.capture_bs = []
            self.captured_forward_batches = {}
            self.captured_forward_batches_cross = {}
            self.max_bs = 0
            self.encoder_len_fill_value = 0
            self.seq_len_fill_value = 0

        if self.enable_torch_compile:
            register_fake_ops(self.tp_size)
            set_torch_compile_config()

        if self.is_generation and not decode_disabled:
            # Graph inputs
            with torch.device(self.device):
                self.input_ids = torch.zeros(
                    (self.capture_buffer_num_token,), dtype=torch.int64
                )
                self.req_pool_indices = torch.zeros(
                    (self.capture_buffer_bs,), dtype=torch.int64
                )
                self.seq_lens = torch.full(
                    (self.capture_buffer_bs,),
                    self.seq_len_fill_value,
                    dtype=torch.int64,
                )
                self.out_cache_loc = torch.zeros(
                    (self.capture_buffer_num_token,), dtype=torch.int64
                )
                self.positions = torch.zeros(
                    (self.capture_buffer_num_token,), dtype=torch.int64
                )
                self.mrope_positions = torch.zeros(
                    (3, self.capture_buffer_num_token), dtype=torch.int64
                )
                self.num_token_non_padded = torch.zeros((1,), dtype=torch.int64)
                self.custom_mask = torch.ones(
                    (
                        (
                            self.seq_lens[: self.capture_buffer_bs].sum().item()
                            + self.capture_buffer_num_token
                        )
                        * self.captured_req_width
                    ),
                    dtype=torch.bool,
                    device=self.device,
                )
                if self.is_encoder_decoder:
                    self.encoder_lens = torch.full(
                        (self.capture_buffer_bs,),
                        self.encoder_len_fill_value,
                        dtype=torch.int64,
                    )
                else:
                    self.encoder_lens = None
        else:
            self.encoder_lens = None

        # --- Prefill (EXTEND) graph state -------------------------------
        # bs is NOT the bucket axis here (num_tokens is) -- see class
        # docstring section on prefill design. Disabled (empty bucket list)
        # for encoder-decoder models (skip_cross_attention dual-graph capture
        # is not implemented for prefill), when cuda_graph_config.prefill.bs
        # isn't configured, or when prefill.backend is explicitly 'disabled' --
        # can_run_graph then simply rejects EXTEND batches and callers fall
        # back to eager, exactly like today.
        prefill_disabled = check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED)
        self.capture_num_tokens = (
            sorted(get_exec().graph.cuda_graph_config.prefill.bs or [])
            if not self.is_encoder_decoder and not prefill_disabled
            else []
        )
        if get_exec().graph.cuda_graph_config.prefill.bs and self.is_encoder_decoder:
            log_info_on_rank0(
                logger,
                "Skipping CPU prefill graph for encoder-decoder model "
                "(unsupported in v1).",
            )
        # num_tokens bucket -> compiled callable (bs dynamic inside).
        self.prefill_graphs: dict = {}
        self.prefill_graphs_bs1: dict = {}
        # Single fallback callable (num_tokens *and* bs both dynamic), used for
        # any num_tokens that doesn't exactly match a configured bucket.
        self.prefill_dynamic_graph: Optional[Callable] = None
        self.prefill_dynamic_graph_bs1: Optional[Callable] = None
        self.prefill_dynamic_batch_template: Optional[ForwardBatch] = None
        configured_prefill_max_tokens = get_schedule().max_prefill_tokens
        self.dynamic_prefill_max_tokens = max(
            int(configured_prefill_max_tokens or 0),
            self.capture_num_tokens[-1] if self.capture_num_tokens else 0,
            1,
        )
        if self.capture_num_tokens:
            self.prefill_max_num_tokens = self.capture_num_tokens[-1]
            self.prefill_max_bs = model_runner.req_to_token_pool.size
            # bs values used to warm up every bucket / the dynamic fallback so
            # the request axis is established as a symbolic range before
            # serving starts (design notes doc, section 9.4). Two
            # well-separated values (>=2) force torch.compile to generate a
            # symbolic shape graph immediately without specializing on size 1.
            start_bs = 2 if self.prefill_max_bs >= 2 else 1
            self.prefill_warmup_bs_values = list(
                dict.fromkeys([start_bs, min(4, self.prefill_max_bs), 1])
            )

        # Capture
        try:
            # use model_capture_mode for encoder-decoder models to
            # set skip_cross_attention to avoid
            # "Graph Break Reason: Data-dependent branching" caused by
            # skip_cross_attention = forward_batch.encoder_lens.max() == 0
            capture_context = (
                model_capture_mode if self.is_encoder_decoder else empty_context
            )
            with cpu_graph_patch_boundary_classes():
                if self.capture_bs:
                    with capture_context():
                        self.capture()
                if self.capture_num_tokens:
                    self.capture_prefill()
        except RuntimeError as e:
            raise Exception(
                f"Capture CPU graph failed: {e}\n{CPU_GRAPH_CAPTURE_FAILED_MSG}"
            )

    def _init_skip_guard_eval(self) -> bool:
        if not self.enable_torch_compile:
            return False
        if not envs.SGLANG_CPU_GRAPH_SKIP_GUARD_EVAL_UNSAFE.get():
            return False

        logger.warning(
            "CPUGraphRunner: SGLANG_CPU_GRAPH_SKIP_GUARD_EVAL_UNSAFE is enabled. "
            "Dynamo guard evaluation is skipped during static CPU decode graph replay. "
            "Ensure input shapes, dtypes, strides, and control flow match capture exactly, "
            "or silent numerical errors / crashes may occur."
        )
        return True

    def _get_skip_guard_context(self):
        if self.skip_guard_eval_on_replay:
            return torch.compiler.set_stance(skip_guard_eval_unsafe=True)
        return empty_context()

    def _get_skip_cross_attention(self, forward_batch: ForwardBatch) -> bool:
        """Return True when cross-attention layers should be skipped.

        Non-encoder-decoder models have no cross-attention at all, so they
        always use self.graphs (the skip=True / text-only graph dict).
        For encoder-decoder models, skip when no request in the batch has
        encoder output (i.e. no images).
        """
        if not self.is_encoder_decoder:
            return True
        return bool(forward_batch.encoder_lens.max() == 0)

    def can_run_graph(self, forward_batch: ForwardBatch):
        if forward_batch.forward_mode.is_extend():
            return self._can_run_prefill_graph(forward_batch)

        if forward_batch.return_hidden_states_before_norm:
            return False
        if self.capture_hidden_mode < forward_batch.capture_hidden_mode:
            return False

        skip_cross_attention = self._get_skip_cross_attention(forward_batch)
        graphs = self.graphs if skip_cross_attention else self.graphs_cross
        if forward_batch.batch_size in graphs:
            return True
        if not self.disable_padding and forward_batch.batch_size <= self.max_bs:
            return True
        # PyTorch's dynamic symbols use a default lower bound of 2.  Keep a
        # size-one request on the static/padding path instead of tracing a
        # dynamic decode graph with an invalid lower bound.
        if forward_batch.batch_size == 1:
            return False
        return self.enable_dynamic_graph and (
            self.decode_dynamic_graphs.get(skip_cross_attention) is not None
        )

    def capture(self) -> None:
        with self.model_runner.model_context():
            self._capture()

    def _capture(self) -> None:
        capture_range = (
            tqdm.tqdm(list(reversed(self.capture_bs)))
            if _is_primary_capture_rank()
            else reversed(self.capture_bs)
        )
        for bs in capture_range:
            if _is_primary_capture_rank():
                avail_mem = get_free_cpu_memory() / (1 << 30)
                capture_range.set_description(
                    f"Capturing batches ({bs=} {avail_mem=:.2f} GB)"
                )

            with patch_model(
                self.model_runner.model,
                bs in self.capture_bs,
                tp_group=get_parallel().tp_group,
                dynamic=False,
            ) as forward:
                graph, output_buffers = self.capture_one_batch_size(
                    bs, forward, skip_cross_attention=True
                )
                self.graphs[bs] = graph
                self.output_buffers[bs] = output_buffers
            if self.is_encoder_decoder:
                # Use a separate compile wrapper so skip_guard_eval_unsafe cannot
                # reuse the text-only graph for the cross-attention branch.
                with patch_model(
                    self.model_runner.model,
                    bs in self.capture_bs,
                    tp_group=get_parallel().tp_group,
                    dynamic=False,
                ) as forward_cross:
                    graph_cross, _ = self.capture_one_batch_size(
                        bs, forward_cross, skip_cross_attention=False
                    )
                    self.graphs_cross[bs] = graph_cross

        # Re-init states for qwen3-next as
        # torch.compile may change the states
        self._reset_mamba_cache_if_needed()
        if not self.capture_num_tokens:
            self._compile_decode_dynamic_graphs()

    def _reset_mamba_cache_if_needed(self) -> None:
        mamba_pool = _get_mamba_pool(self.model_runner)
        if mamba_pool is None or mamba_pool.mamba_cache is None:
            return
        mamba_cache = mamba_pool.mamba_cache

        def _zero_nested(obj):
            if isinstance(obj, torch.Tensor):
                obj.zero_()
            elif isinstance(obj, (list, tuple)):
                for it in obj:
                    _zero_nested(it)

        for v in vars(mamba_cache).values():
            _zero_nested(v)

        for name in (
            "replayssm_write_pos",
            "replayssm_cache_base",
            "replayssm_is_flush",
            "req_index_to_mamba_index_mapping",
            "req_index_to_mamba_ping_pong_track_buffer_mapping",
        ):
            value = getattr(mamba_pool, name, None)
            if isinstance(value, torch.Tensor):
                value.zero_()

    def capture_one_batch_size(
        self,
        bs: int,
        forward: Callable,
        skip_cross_attention: bool = False,
        mark_dynamic: bool = False,
        save_captured_batch: bool = True,
    ):
        num_tokens = bs * self.captured_req_width

        # Graph inputs
        input_ids = self.input_ids[:num_tokens]
        req_pool_indices = self.req_pool_indices[:bs]
        seq_lens = self.seq_lens[:bs]
        out_cache_loc = self.out_cache_loc[:num_tokens]
        positions = self.positions[:num_tokens]
        if mark_dynamic:
            # A dynamic slice must not retain the larger capture buffer as its
            # view base. Dynamo otherwise guards on base.size() == view.size()
            # and specializes the dynamic callable for every warmup bucket.
            input_ids = input_ids.clone()
            req_pool_indices = req_pool_indices.clone()
            seq_lens = seq_lens.clone()
            out_cache_loc = out_cache_loc.clone()
            positions = positions.clone()
        # Runtime mRoPE positions are [3, token_count] contiguous tensors.
        # Do not trace a view with the parent buffer's max-batch stride, and do
        # not introduce a Tensor input for models that never use mRoPE.
        # Use model config here because this is capture-time model metadata,
        # not a runtime model-specific forward branch.
        mrope_positions = (
            self.mrope_positions[:, :num_tokens].contiguous()
            if self.model_is_mrope
            else None
        )
        self.num_token_non_padded[...] = num_tokens
        if self.is_encoder_decoder:
            encoder_lens = self.encoder_lens[:bs]
            if mark_dynamic:
                encoder_lens = encoder_lens.clone()
        else:
            encoder_lens = None

        spec_info = self.get_spec_info(num_tokens)
        self.capture_hidden_mode = get_required_capture_hidden_mode(
            self.capture_hidden_mode,
            spec_info,
        )

        forward_batch = ForwardBatch(
            forward_mode=self.capture_forward_mode,
            batch_size=bs,
            input_ids=input_ids,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            out_cache_loc=out_cache_loc,
            seq_lens_sum=seq_lens.sum().item(),
            encoder_lens=encoder_lens,
            encoder_lens_cpu=encoder_lens,
            return_logprob=False,
            positions=positions,
            mrope_positions=mrope_positions,
            spec_algorithm=self.model_runner.spec_algorithm,
            spec_info=spec_info,
            capture_hidden_mode=self.capture_hidden_mode,
            num_token_non_padded=(
                self.num_token_non_padded if enable_num_token_non_padded() else None
            ),
            global_forward_mode=self.capture_forward_mode,
        )
        self.model_runner.runner_ids.bind_runner_slots(forward_batch)
        # Wrap all forward calls with capture_with_skip_cross_attention so that
        # mllama (and any other encoder-decoder model) sees the correct compile-
        # time constant for skip_cross_attention during tracing.
        skip_ctx = (
            capture_with_skip_cross_attention(skip_cross_attention)
            if self.is_encoder_decoder
            else empty_context()
        )
        with skip_ctx:
            with forward_context(
                ForwardContext(attn_backend=self.model_runner.attn_backend),
                forward_batch=forward_batch,
            ):
                self.model_runner.attn_backend.init_forward_metadata_capture_cpu_graph(
                    bs,
                    num_tokens,
                    req_pool_indices,
                    seq_lens,
                    out_cache_loc,
                    None,
                    forward_batch.forward_mode,
                    forward_batch.spec_info,
                )
                if mark_dynamic:
                    self._mark_dynamic_decode_inputs(forward_batch)
                with torch.no_grad():
                    get_parallel().tp_group.barrier()
                    self.model_runner.model.forward(
                        forward_batch.input_ids,
                        forward_batch.positions,
                        forward_batch,
                    )

                # Run and capture
                def run_once():
                    # Clean intermediate result cache for DP attention
                    forward_batch.dp_local_start_pos = (
                        forward_batch.dp_local_num_tokens
                    ) = None
                    logits_output_or_pp_proxy_tensors = forward(
                        forward_batch.input_ids,
                        forward_batch.positions,
                        forward_batch,
                    )
                    return logits_output_or_pp_proxy_tensors

                with torch.no_grad():
                    for _ in range(2):
                        get_parallel().tp_group.barrier()
                        out = run_once()
                    # Save the captured forward_batch in the appropriate dict
                    if save_captured_batch:
                        if skip_cross_attention:
                            self.captured_forward_batches[bs] = forward_batch
                        else:
                            self.captured_forward_batches_cross[bs] = forward_batch
                    if mark_dynamic:
                        self.decode_dynamic_batch_templates[skip_cross_attention] = (
                            forward_batch
                        )
                    return forward, out

    def _mark_dynamic_decode_inputs(self, forward_batch: ForwardBatch) -> None:
        for name, value in vars(forward_batch).items():
            if not isinstance(value, torch.Tensor) or value.ndim == 0:
                continue
            dim = value.ndim - 1 if name == "mrope_positions" else 0
            _mark_dynamic_axis(value, dim, max_value=self.dynamic_decode_max_bs)
        attn_backend = getattr(
            getattr(self, "model_runner", None), "attn_backend", None
        )
        swa_out_cache_loc = getattr(attn_backend, "swa_out_cache_loc", None)
        if swa_out_cache_loc is not None:
            _mark_dynamic_axis(
                swa_out_cache_loc, 0, max_value=self.dynamic_decode_max_bs
            )

    def _refresh_dynamic_forward_batch_metadata(
        self,
        dynamic_forward_batch: ForwardBatch,
        forward_batch: ForwardBatch,
        include_extend_metadata: bool,
    ) -> None:
        dynamic_forward_batch.return_logprob = forward_batch.return_logprob
        dynamic_forward_batch.is_prefill_only = forward_batch.is_prefill_only
        dynamic_forward_batch.return_pooled_hidden_states = (
            forward_batch.return_pooled_hidden_states
        )
        dynamic_forward_batch.sampling_info = forward_batch.sampling_info
        dynamic_forward_batch.spec_algorithm = forward_batch.spec_algorithm
        dynamic_forward_batch.spec_info = forward_batch.spec_info
        dynamic_forward_batch.rids = copy.copy(forward_batch.rids)
        dynamic_forward_batch.lora_ids = copy.copy(forward_batch.lora_ids)
        dynamic_forward_batch.encoder_lens_cpu = copy.copy(
            forward_batch.encoder_lens_cpu
        )
        dynamic_forward_batch.encoder_cached = copy.copy(forward_batch.encoder_cached)
        if include_extend_metadata:
            dynamic_forward_batch.extend_num_tokens = forward_batch.extend_num_tokens
            dynamic_forward_batch.extend_seq_lens_cpu = copy.copy(
                forward_batch.extend_seq_lens_cpu
            )
            dynamic_forward_batch.extend_prefix_lens_cpu = copy.copy(
                forward_batch.extend_prefix_lens_cpu
            )
            dynamic_forward_batch.extend_logprob_start_lens_cpu = copy.copy(
                forward_batch.extend_logprob_start_lens_cpu
            )
            dynamic_forward_batch.top_logprobs_nums = copy.copy(
                forward_batch.top_logprobs_nums
            )
            dynamic_forward_batch.input_candidate_selectors = copy.copy(
                forward_batch.input_candidate_selectors
            )
            dynamic_forward_batch.token_ids_logprobs = copy.copy(
                forward_batch.token_ids_logprobs
            )
            dynamic_forward_batch.multi_item_delimiter_indices = copy.copy(
                forward_batch.multi_item_delimiter_indices
            )
            dynamic_forward_batch.token_indices_to_pool = copy.copy(
                forward_batch.token_indices_to_pool
            )
            dynamic_forward_batch.mamba_prefill_track_mask_cpu = copy.copy(
                forward_batch.mamba_prefill_track_mask_cpu
            )
            dynamic_forward_batch.mamba_track_seqlens_cpu = copy.copy(
                forward_batch.mamba_track_seqlens_cpu
            )
            dynamic_forward_batch.decision_layouts = copy.copy(
                forward_batch.decision_layouts
            )
            dynamic_forward_batch.extend_is_final_cpu = copy.copy(
                forward_batch.extend_is_final_cpu
            )

    @staticmethod
    def _clear_dynamic_batch_template_references(
        dynamic_forward_batch: ForwardBatch,
    ) -> None:
        dynamic_forward_batch.sampling_info = None
        dynamic_forward_batch.spec_info = None
        dynamic_forward_batch.rids = None
        dynamic_forward_batch.lora_ids = None
        dynamic_forward_batch.token_indices_to_pool = None
        dynamic_forward_batch.multi_item_delimiter_indices = None
        dynamic_forward_batch.token_ids_logprobs = None
        dynamic_forward_batch.mm_inputs = None

    def _compile_decode_dynamic_graph(self, skip_cross_attention: bool) -> Callable:
        with patch_model(
            self.model_runner.model,
            self.enable_torch_compile,
            tp_group=get_parallel().tp_group,
            dynamic=True,
        ) as forward:
            dynamic_warmup_bs = [
                bs
                for bs in sorted(set(self.capture_bs + [self.dynamic_capture_bs]))
                if bs >= 2
            ]
            for bs in dynamic_warmup_bs:
                self.capture_one_batch_size(
                    bs,
                    forward,
                    skip_cross_attention=skip_cross_attention,
                    mark_dynamic=True,
                    save_captured_batch=False,
                )
        return forward

    def _prepare_dynamic_decode_batch(
        self, forward_batch: ForwardBatch, skip_cross_attention: bool
    ) -> ForwardBatch:
        """Reuse the capture-time ForwardBatch structure for Dynamo stability.

        Note [Single-threaded Invariant for Dynamic Batch Templates]:
        The template is refreshed in place across requests to ensure TorchDynamo
        guards and object identifiers remain stable. This assumes ModelRunner
        processes forward passes strictly sequentially within each worker process.
        """
        template = self.decode_dynamic_batch_templates.get(skip_cross_attention)
        if template is None:
            return forward_batch

        dynamic_forward_batch = template
        for name, value in vars(forward_batch).items():
            if isinstance(value, torch.Tensor):
                setattr(dynamic_forward_batch, name, value)
            elif (
                value is None
                and getattr(dynamic_forward_batch, name, None) is not None
                and isinstance(getattr(dynamic_forward_batch, name), torch.Tensor)
            ):
                setattr(dynamic_forward_batch, name, None)
        dynamic_forward_batch.forward_mode = self.capture_forward_mode
        dynamic_forward_batch.global_forward_mode = self.capture_forward_mode
        dynamic_forward_batch.batch_size = forward_batch.batch_size
        dynamic_forward_batch.seq_lens_sum = forward_batch.seq_lens_sum
        dynamic_forward_batch.capture_hidden_mode = forward_batch.capture_hidden_mode
        dynamic_forward_batch.return_hidden_states_before_norm = (
            forward_batch.return_hidden_states_before_norm
        )
        if (
            forward_batch.mm_inputs is not None
            and not forward_batch.contains_mm_inputs()
        ):
            dynamic_forward_batch.mm_inputs = None
        else:
            dynamic_forward_batch.mm_inputs = forward_batch.mm_inputs
        dynamic_forward_batch.encoder_out_cache_loc = None
        self._refresh_dynamic_forward_batch_metadata(
            dynamic_forward_batch,
            forward_batch,
            include_extend_metadata=False,
        )
        return dynamic_forward_batch

    def _validate_capture_hidden_mode(self, forward_batch: ForwardBatch) -> None:
        if self.capture_hidden_mode < forward_batch.capture_hidden_mode:
            raise RuntimeError(
                "The runtime hidden-state mode exceeds the fixed CPU graph "
                f"capture mode ({self.capture_hidden_mode.name})."
            )

    def prepare_replay(
        self,
        forward_batch: ForwardBatch,
        skip: bool = False,
    ):
        self._validate_capture_hidden_mode(forward_batch)

        graphs = self.graphs_cross if not skip else self.graphs
        cfbs = (
            self.captured_forward_batches_cross
            if not skip
            else self.captured_forward_batches
        )

        raw_bs = forward_batch.batch_size
        if raw_bs in graphs:
            # Use the same ForwardBatch object and storage that were traced.
            # Passing the live scheduler tensors for an exact bucket makes
            # Dynamo observe a different dynamic-marker/storage state than it
            # saw during capture, even when all visible shapes match.
            captured_forward_batch = cfbs[raw_bs]
            assert captured_forward_batch is not None
            captured_forward_batch.input_ids.copy_(forward_batch.input_ids)
            captured_forward_batch.req_pool_indices.copy_(
                forward_batch.req_pool_indices
            )
            captured_forward_batch.seq_lens.copy_(forward_batch.seq_lens)
            captured_forward_batch.out_cache_loc.copy_(forward_batch.out_cache_loc)
            captured_forward_batch.positions.copy_(forward_batch.positions)
            if captured_forward_batch.mrope_positions is not None:
                assert forward_batch.mrope_positions is not None
                captured_forward_batch.mrope_positions.copy_(
                    forward_batch.mrope_positions
                )
            # Keep encoder_out_cache_loc consistent with the captured graph (None).
            if self.is_encoder_decoder:
                # encoder_out_cache_loc is never accessed during decode (k/v are
                # None so the KV-write path is skipped in the kernel).  Use None
                # consistently at both capture time and runtime.
                captured_forward_batch.encoder_lens.copy_(forward_batch.encoder_lens)
                forward_batch.encoder_out_cache_loc = None
                captured_forward_batch.encoder_out_cache_loc = None
            if enable_num_token_non_padded():
                src_num_token = (
                    forward_batch.num_token_non_padded
                    if forward_batch.num_token_non_padded is not None
                    else forward_batch.global_num_token_non_padded
                )
                if (
                    src_num_token is not None
                    and captured_forward_batch.num_token_non_padded is not None
                ):
                    captured_forward_batch.num_token_non_padded.copy_(src_num_token)
            self._refresh_dynamic_forward_batch_metadata(
                captured_forward_batch,
                forward_batch,
                include_extend_metadata=False,
            )
            self.model_runner.attn_backend.init_forward_metadata_replay_cpu_graph(
                captured_forward_batch
            )
            return captured_forward_batch

        raw_num_token = raw_bs * self.captured_req_width
        index = bisect.bisect_left(self.capture_bs, raw_bs)
        bs = self.capture_bs[index]
        assert bs > raw_bs
        self.raw_bs = raw_bs
        self.raw_num_token = raw_num_token
        self.bs = bs

        captured_forward_batch = cfbs[bs]
        assert captured_forward_batch is not None
        captured_forward_batch.seq_lens.fill_(self.seq_len_fill_value)
        captured_forward_batch.out_cache_loc.zero_()
        # Pair with seq_lens fill: padded rows must point at reserved
        # req_pool slot 0 (req_to_token[0, :] is all zeros from init).
        captured_forward_batch.req_pool_indices.zero_()
        captured_forward_batch.input_ids[:raw_num_token].copy_(forward_batch.input_ids)
        captured_forward_batch.req_pool_indices[:raw_bs].copy_(
            forward_batch.req_pool_indices
        )
        captured_forward_batch.seq_lens[:raw_bs].copy_(forward_batch.seq_lens)
        captured_forward_batch.out_cache_loc[:raw_num_token].copy_(
            forward_batch.out_cache_loc
        )
        captured_forward_batch.positions[:raw_num_token].copy_(forward_batch.positions)
        if captured_forward_batch.mrope_positions is not None:
            assert forward_batch.mrope_positions is not None
            captured_forward_batch.mrope_positions[:, raw_num_token:].zero_()
            captured_forward_batch.mrope_positions[:, :raw_num_token].copy_(
                forward_batch.mrope_positions
            )

        if self.is_encoder_decoder:
            captured_forward_batch.encoder_lens.fill_(self.encoder_len_fill_value)
            captured_forward_batch.encoder_lens[:raw_bs].copy_(
                forward_batch.encoder_lens
            )
            captured_forward_batch.encoder_out_cache_loc = None
        if enable_num_token_non_padded():
            src_num_token = (
                forward_batch.num_token_non_padded
                if forward_batch.num_token_non_padded is not None
                else forward_batch.global_num_token_non_padded
            )
            if (
                src_num_token is not None
                and captured_forward_batch.num_token_non_padded is not None
            ):
                captured_forward_batch.num_token_non_padded.copy_(src_num_token)
        self._refresh_dynamic_forward_batch_metadata(
            captured_forward_batch,
            forward_batch,
            include_extend_metadata=False,
        )

        self.model_runner.attn_backend.init_forward_metadata_replay_cpu_graph(
            captured_forward_batch
        )
        return captured_forward_batch

    def execute(
        self,
        forward_batch: ForwardBatch,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
        **kwargs,
    ) -> Union[LogitsProcessorOutput, PPProxyTensors]:
        with cpu_graph_patch_boundary_classes():
            if forward_batch.forward_mode.is_extend():
                return self._execute_prefill_graph(
                    forward_batch, pp_proxy_tensors=pp_proxy_tensors, **kwargs
                )

            assert pp_proxy_tensors is None, (
                "PPProxyTensors is not supported in CPUGraphRunner yet."
            )

            replay_context = (
                model_capture_mode if self.is_encoder_decoder else empty_context
            )
            # Determine which compiled graph to use and pin skip_cross_attention so
            # that any torch.compile re-tracing sees the same compile-time constant.
            skip = self._get_skip_cross_attention(forward_batch)
            graphs = self.graphs_cross if not skip else self.graphs
            skip_ctx = (
                capture_with_skip_cross_attention(skip)
                if self.is_encoder_decoder
                else empty_context()
            )
            with _disable_cpu_graph_custom_op_aliasing_check(), replay_context():
                with skip_ctx:
                    dynamic_graph = self.decode_dynamic_graphs.get(skip)
                    can_pad = (
                        not self.disable_padding
                        and forward_batch.batch_size <= self.max_bs
                    )
                    if (
                        forward_batch.batch_size not in graphs
                        and not can_pad
                        and dynamic_graph is not None
                    ):
                        dynamic_forward_batch = self._prepare_dynamic_decode_batch(
                            forward_batch, skip
                        )
                        self.model_runner.attn_backend.init_forward_metadata_replay_cpu_graph(
                            dynamic_forward_batch
                        )
                        self._mark_dynamic_decode_inputs(dynamic_forward_batch)
                        with forward_context(
                            ForwardContext(attn_backend=self.model_runner.attn_backend),
                            forward_batch=dynamic_forward_batch,
                        ):
                            try:
                                return dynamic_graph(
                                    dynamic_forward_batch.input_ids,
                                    dynamic_forward_batch.positions,
                                    dynamic_forward_batch,
                                )
                            finally:
                                self._clear_dynamic_batch_template_references(
                                    dynamic_forward_batch
                                )
                    prepared_forward_batch = self.prepare_replay(
                        forward_batch, skip=skip
                    )
                    try:
                        with (
                            forward_context(
                                ForwardContext(
                                    attn_backend=self.model_runner.attn_backend
                                ),
                                forward_batch=prepared_forward_batch,
                            ),
                            self._get_skip_guard_context(),
                        ):
                            output = graphs[prepared_forward_batch.batch_size](
                                prepared_forward_batch.input_ids,
                                prepared_forward_batch.positions,
                                prepared_forward_batch,
                            )
                    except RuntimeError as e:
                        if "skip_guard_eval_unsafe" in str(e):
                            logger.error(
                                "Unexpected recompilation triggered while replaying static CPU decode graph "
                                "with skip_guard_eval_unsafe enabled (batch_size=%s). This usually indicates "
                                "an uncompiled control-flow branch or dynamo cache invalidation during replay. "
                                "Disable SGLANG_CPU_GRAPH_SKIP_GUARD_EVAL_UNSAFE to diagnose.",
                                prepared_forward_batch.batch_size,
                            )
                        raise
            if forward_batch.batch_size in graphs:
                return output

            assert isinstance(output, LogitsProcessorOutput)
            return LogitsProcessorOutput(
                next_token_logits=output.next_token_logits[: self.raw_num_token],
                hidden_states=(
                    output.hidden_states[: self.raw_num_token]
                    if output.hidden_states is not None
                    else None
                ),
                last_hidden_states=(
                    output.last_hidden_states[: self.raw_num_token]
                    if output.last_hidden_states is not None
                    else None
                ),
            )

    def get_spec_info(self, num_tokens: int):
        spec_info = None
        spec_config = get_spec()
        speculative_algorithm = (
            spec_config.speculative_algorithm if spec_config is not None else None
        )
        if speculative_algorithm is not None and (
            speculative_algorithm.is_eagle() or speculative_algorithm.is_standalone()
        ):
            from sglang.srt.speculative.eagle_info import EagleVerifyInput

            if self.model_runner.is_draft_worker:
                raise RuntimeError("This should not happen.")
            else:
                spec_info = EagleVerifyInput(
                    draft_token=None,
                    custom_mask=self.custom_mask,
                    positions=None,
                    retrieve_index=None,
                    retrieve_next_token=None,
                    retrieve_next_sibling=None,
                    retrieve_cum_len=None,
                    spec_steps=spec_config.speculative_num_steps,
                    topk=spec_config.speculative_eagle_topk,
                    draft_token_num=spec_config.speculative_num_draft_tokens,
                    capture_hidden_mode=CaptureHiddenMode.FULL,
                    seq_lens_sum=None,
                    seq_lens_cpu=None,
                )

        return spec_info

    # ------------------------------------------------------------------
    # Prefill (EXTEND) graph: dummy batch construction
    # ------------------------------------------------------------------

    def _build_prefill_dummy_forward_batch(
        self, num_tokens: int, bs: int
    ) -> ForwardBatch:
        """Build a dummy EXTEND ForwardBatch with `bs` requests sharing
        `num_tokens` total tokens (split as evenly as possible), no cached
        prefix. Simplified vs. PrefillCudaGraphRunner.capture_prepare: no mamba
        track / multimodal / pp_proxy support (v1 scope, see class docstring).
        """
        assert bs <= num_tokens, f"{bs=} must be <= {num_tokens=}"
        base = num_tokens // bs
        lens_cpu = [base] * bs
        lens_cpu[-1] += num_tokens - base * bs  # remainder goes to the last request
        start_loc_cpu = [0]
        for l in lens_cpu[:-1]:
            start_loc_cpu.append(start_loc_cpu[-1] + l)

        with torch.device(self.device):
            req_pool_indices = torch.arange(bs, dtype=torch.int64)
            extend_seq_lens = torch.tensor(lens_cpu, dtype=torch.int32)
            extend_prefix_lens = torch.zeros((bs,), dtype=torch.int32)
            extend_start_loc = torch.tensor(start_loc_cpu, dtype=torch.int32)
            seq_lens = torch.tensor(
                lens_cpu, dtype=torch.int64
            )  # no cached prefix in the dummy batch
            input_ids = torch.zeros((num_tokens,), dtype=torch.int64)
            out_cache_loc = torch.zeros((num_tokens,), dtype=torch.int64)
            positions = torch.cat(
                [torch.arange(l, dtype=torch.int64) for l in lens_cpu]
            )
            mrope_positions = (
                positions.unsqueeze(0).repeat(3, 1) if self.model_is_mrope else None
            )
            num_token_non_padded = (
                torch.tensor([num_tokens], dtype=torch.int64)
                if enable_num_token_non_padded()
                else None
            )

        return ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=bs,
            input_ids=input_ids,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            seq_lens_cpu=torch.tensor(lens_cpu, dtype=torch.int64),
            out_cache_loc=out_cache_loc,
            seq_lens_sum=num_tokens,
            extend_num_tokens=num_tokens,
            extend_seq_lens=extend_seq_lens,
            extend_prefix_lens=extend_prefix_lens,
            extend_start_loc=extend_start_loc,
            extend_seq_lens_cpu=lens_cpu,
            extend_prefix_lens_cpu=[0] * bs,
            extend_logprob_start_lens_cpu=lens_cpu,
            return_logprob=False,
            positions=positions,
            mrope_positions=mrope_positions,
            spec_algorithm=self.model_runner.spec_algorithm,
            spec_info=None,
            capture_hidden_mode=self.capture_hidden_mode,
            num_token_non_padded=num_token_non_padded,
            global_forward_mode=ForwardMode.EXTEND,
        )

    def _mark_dynamic_request_axis(self, forward_batch: ForwardBatch) -> None:
        _mark_dynamic(
            forward_batch.req_pool_indices,
            forward_batch.seq_lens,
            forward_batch.seq_lens_cpu,
            forward_batch.extend_seq_lens,
            forward_batch.extend_prefix_lens,
            forward_batch.extend_start_loc,
            max_value=self.prefill_max_bs,
        )

    def _mark_dynamic_token_axis(self, forward_batch: ForwardBatch) -> None:
        _mark_dynamic(
            forward_batch.input_ids,
            forward_batch.positions,
            forward_batch.out_cache_loc,
            max_value=self.dynamic_prefill_max_tokens,
        )
        _mark_dynamic_axis(
            forward_batch.mrope_positions,
            1,
            max_value=self.dynamic_prefill_max_tokens,
        )

    def _mark_dynamic_prefill_metadata(self) -> None:
        backend = self.model_runner.attn_backend
        for candidate in (backend, getattr(backend, "linear_attn_backend", None)):
            metadata = getattr(candidate, "forward_metadata", None)
            if metadata is not None:
                _mark_dynamic(
                    getattr(metadata, "query_start_loc", None),
                    getattr(metadata, "mamba_cache_indices", None),
                    max_value=self.prefill_max_bs + 1,
                )

    # ------------------------------------------------------------------
    # Prefill (EXTEND) graph: capture / warmup
    # ------------------------------------------------------------------

    def _get_prefill_graph_model(self) -> torch.nn.Module:
        # Keep the model's outer forward eager so it owns embeddings, optional
        # multimodal preprocessing, and output handling. Compile the resolved
        # language-model body that the outer forward invokes.
        model = self.model_runner.model
        pp_group = getattr(model, "pp_group", None)
        if self.is_generation and (pp_group is None or pp_group.is_last_rank):
            try:
                layer_model = resolve_language_model(model)
            except AttributeError:
                layer_model = getattr(model, "language_model", model)

            seen = set()
            while not hasattr(layer_model, "layers") and hasattr(layer_model, "model"):
                model_id = id(layer_model)
                if model_id in seen:
                    return model
                seen.add(model_id)
                layer_model = layer_model.model

            if hasattr(layer_model, "layers"):
                return layer_model
        return model

    def _run_prefill_once(
        self,
        compiled_fn: Callable,
        forward_batch: ForwardBatch,
        *,
        dynamic_token_axis: bool = False,
        **kwargs,
    ):
        # Metadata prep happens *outside* the compiled callable, exactly like
        # decode already does above -- CPU never needs a separate "capture-time"
        # metadata initializer the way CUDA graphs do (see class docstring).
        original_num_token_non_padded_cpu = (
            forward_batch.global_num_token_non_padded_cpu
        )
        # CPU Intel AMX graphs do not use the DP-only host token count.  Leaving
        # it populated makes linear attention guard on a varying Python int.
        forward_batch.global_num_token_non_padded_cpu = None
        with forward_context(
            ForwardContext(attn_backend=self.model_runner.attn_backend),
            forward_batch=forward_batch,
        ):
            try:
                self.model_runner.attn_backend.init_forward_metadata_replay_cpu_graph(
                    forward_batch
                )
                swa_out_cache_loc = getattr(
                    self.model_runner.attn_backend, "swa_out_cache_loc", None
                )
                if (
                    self.enable_torch_compile
                    and dynamic_token_axis
                    and swa_out_cache_loc is not None
                ):
                    _mark_dynamic_axis(
                        swa_out_cache_loc,
                        0,
                        max_value=self.dynamic_prefill_max_tokens,
                    )
                if self.enable_torch_compile and forward_batch.batch_size >= 2:
                    self._mark_dynamic_prefill_metadata()
                with _disable_cpu_graph_custom_op_aliasing_check(), torch.no_grad():
                    if self._prefill_uses_eager_logits_tail:
                        # The outer model retains its normal forward contract; the
                        # dispatcher redirects only its inner LM call for this graph.
                        with _use_prefill_forward(
                            self._prefill_forward_dispatcher, compiled_fn
                        ):
                            return self.model_runner.model.forward(
                                forward_batch.input_ids,
                                forward_batch.positions,
                                forward_batch,
                                **kwargs,
                            )
                    return compiled_fn(
                        forward_batch.input_ids,
                        forward_batch.positions,
                        forward_batch,
                        **kwargs,
                    )
            finally:
                forward_batch.global_num_token_non_padded_cpu = (
                    original_num_token_non_padded_cpu
                )
                if forward_batch is getattr(
                    self, "prefill_dynamic_batch_template", None
                ):
                    self._clear_dynamic_batch_template_references(forward_batch)

    def _warmup_prefill_callable(
        self,
        compiled_fn: Callable,
        num_tokens: int,
        mark_token_axis_dynamic: bool,
        warmup_bs_values: Optional[list[int]] = None,
        mark_request_axis_dynamic: bool = True,
        save_dynamic_template: bool = True,
    ) -> None:
        warmup_kwargs = {} if self.is_generation else {"get_embedding": True}
        for bs in warmup_bs_values or self.prefill_warmup_bs_values:
            if bs > num_tokens:
                continue
            fb = self._build_prefill_dummy_forward_batch(num_tokens, bs)
            if self.enable_torch_compile and mark_request_axis_dynamic:
                self._mark_dynamic_request_axis(fb)
            if self.enable_torch_compile and mark_token_axis_dynamic:
                self._mark_dynamic_token_axis(fb)
            if mark_token_axis_dynamic and save_dynamic_template:
                self.prefill_dynamic_batch_template = fb
            # Run twice: the first call triggers tracing/compilation, the second
            # exercises the already-compiled artifact (mirrors
            # capture_one_batch_size above).
            for _ in range(2):
                get_parallel().tp_group.barrier()
                if mark_token_axis_dynamic:
                    self._run_prefill_once(
                        compiled_fn, fb, dynamic_token_axis=True, **warmup_kwargs
                    )
                else:
                    self._run_prefill_once(compiled_fn, fb, **warmup_kwargs)

    def _compile_prefill_bucket(self, num_tokens: int) -> Callable:
        with patch_model(
            self._prefill_graph_model,
            self.enable_torch_compile,
            tp_group=get_parallel().tp_group,
            dynamic=None,
            model_forward=(
                self._prefill_original_forward
                if self._prefill_uses_eager_logits_tail
                else None
            ),
        ) as forward:
            dynamic_warmup_bs = [
                bs for bs in self.prefill_warmup_bs_values if bs >= 2
            ] or [1]
            self._warmup_prefill_callable(
                forward,
                num_tokens,
                mark_token_axis_dynamic=False,
                warmup_bs_values=dynamic_warmup_bs,
            )
        return forward

    def _compile_prefill_bucket_bs1(self, num_tokens: int) -> Callable:
        with patch_model(
            self._prefill_graph_model,
            self.enable_torch_compile,
            tp_group=get_parallel().tp_group,
            dynamic=False,
            model_forward=(
                self._prefill_original_forward
                if self._prefill_uses_eager_logits_tail
                else None
            ),
        ) as forward:
            self._warmup_prefill_callable(
                forward,
                num_tokens,
                mark_token_axis_dynamic=False,
                warmup_bs_values=[1],
                mark_request_axis_dynamic=False,
            )
        return forward

    def _prepare_dynamic_prefill_batch(
        self, forward_batch: ForwardBatch
    ) -> ForwardBatch:
        """Reuse the capture-time ForwardBatch structure for Dynamo stability.

        Note [Single-threaded Invariant for Dynamic Batch Templates]:
        The template is refreshed in place across requests to ensure TorchDynamo
        guards and object identifiers remain stable. This assumes ModelRunner
        processes forward passes strictly sequentially within each worker process.
        """
        template = self.prefill_dynamic_batch_template
        if template is None:
            return forward_batch

        dynamic_forward_batch = template
        # Reuse the capture-time ForwardBatch structure for Dynamo stability;
        # only tensor fields and request metadata are refreshed per request.
        for name, value in vars(forward_batch).items():
            if isinstance(value, torch.Tensor):
                setattr(dynamic_forward_batch, name, value)
            elif (
                value is None
                and getattr(dynamic_forward_batch, name, None) is not None
                and isinstance(getattr(dynamic_forward_batch, name), torch.Tensor)
            ):
                setattr(dynamic_forward_batch, name, None)
        dynamic_forward_batch.forward_mode = ForwardMode.EXTEND
        dynamic_forward_batch.global_forward_mode = ForwardMode.EXTEND
        dynamic_forward_batch.batch_size = forward_batch.batch_size
        dynamic_forward_batch.seq_lens_sum = forward_batch.seq_lens_sum
        dynamic_forward_batch.capture_hidden_mode = forward_batch.capture_hidden_mode
        dynamic_forward_batch.return_hidden_states_before_norm = (
            forward_batch.return_hidden_states_before_norm
        )
        if (
            forward_batch.mm_inputs is not None
            and not forward_batch.contains_mm_inputs()
        ):
            dynamic_forward_batch.mm_inputs = None
        else:
            dynamic_forward_batch.mm_inputs = forward_batch.mm_inputs
        self._refresh_dynamic_forward_batch_metadata(
            dynamic_forward_batch,
            forward_batch,
            include_extend_metadata=True,
        )
        dynamic_forward_batch.global_num_token_non_padded_cpu = None
        return dynamic_forward_batch

    def _compile_prefill_dynamic_fallback(self) -> Callable:
        with patch_model(
            self._prefill_graph_model,
            self.enable_torch_compile,
            tp_group=get_parallel().tp_group,
            dynamic=True,
            model_forward=(
                self._prefill_original_forward
                if self._prefill_uses_eager_logits_tail
                else None
            ),
        ) as forward:
            # Warm up at two distinct num_tokens (as well as two distinct bs) so
            # both axes are established as symbolic, not just bs.
            for num_tokens in sorted(
                {self.prefill_max_num_tokens, max(self.prefill_max_num_tokens // 2, 1)}
            ):
                dynamic_warmup_bs = [
                    bs for bs in self.prefill_warmup_bs_values if bs >= 2
                ] or [1]
                self._warmup_prefill_callable(
                    forward,
                    num_tokens,
                    mark_token_axis_dynamic=True,
                    warmup_bs_values=dynamic_warmup_bs,
                )
        return forward

    def _compile_prefill_dynamic_batch_one(self) -> Callable:
        with patch_model(
            self._prefill_graph_model,
            self.enable_torch_compile,
            tp_group=get_parallel().tp_group,
            dynamic=True,
            model_forward=(
                self._prefill_original_forward
                if self._prefill_uses_eager_logits_tail
                else None
            ),
        ) as forward:
            self._warmup_prefill_callable(
                forward,
                self.prefill_max_num_tokens,
                mark_token_axis_dynamic=True,
                warmup_bs_values=[1],
                mark_request_axis_dynamic=False,
                save_dynamic_template=False,
            )
        return forward

    def _rewarm_decode_dynamic_graphs(self) -> None:
        """Re-establish decode variants after prefill warmup.

        Decode and prefill use separate compiled callables, but Dynamo guards
        the shared model forward code by ``ForwardMode``. Prefill capture runs
        after the initial decode capture, so warm one representative decode
        shape once more at the end of startup before requests can switch back
        to DECODE. The initial decode capture already covers every bucket.
        """
        representative_bs = self.dynamic_capture_bs
        if representative_bs < 2:
            return
        for skip_cross_attention, compiled_fn in self.decode_dynamic_graphs.items():
            self.capture_one_batch_size(
                representative_bs,
                compiled_fn,
                skip_cross_attention=skip_cross_attention,
                mark_dynamic=True,
                save_captured_batch=False,
            )

    def _compile_decode_dynamic_graphs(self) -> None:
        if not (
            self.is_generation
            and not check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED)
            and self.enable_dynamic_graph
            and self.enable_torch_compile
        ):
            return

        log_info_on_rank0(logger, "Compiling CPU decode dynamic fallback graph last")
        self.decode_dynamic_graphs[True] = self._compile_decode_dynamic_graph(
            skip_cross_attention=True
        )
        if self.is_encoder_decoder:
            self.decode_dynamic_graphs[False] = self._compile_decode_dynamic_graph(
                skip_cross_attention=False
            )
        if self.capture_num_tokens:
            self._rewarm_decode_dynamic_graphs()
        self._reset_mamba_cache_if_needed()

    def capture_prefill(self) -> None:
        capture_range = (
            tqdm.tqdm(list(reversed(self.capture_num_tokens)))
            if _is_primary_capture_rank()
            else reversed(self.capture_num_tokens)
        )
        for num_tokens in capture_range:
            if _is_primary_capture_rank():
                capture_range.set_description(
                    f"Capturing prefill num_tokens ({num_tokens=})"
                )
            if self.prefill_max_bs >= 2 and num_tokens >= 2:
                self.prefill_graphs[num_tokens] = self._compile_prefill_bucket(
                    num_tokens
                )
            self.prefill_graphs_bs1[num_tokens] = self._compile_prefill_bucket_bs1(
                num_tokens
            )

        if self.enable_dynamic_graph:
            log_info_on_rank0(logger, "Compiling CPU prefill dynamic fallback graph")
            if self.prefill_max_bs >= 2:
                self.prefill_dynamic_graph = self._compile_prefill_dynamic_fallback()
            self.prefill_dynamic_graph_bs1 = self._compile_prefill_dynamic_batch_one()

        self._compile_decode_dynamic_graphs()
        # Prefill warmups run after the decode capture reset and mutate the
        # recurrent cache again. Clear all capture-time state before serving.
        self._reset_mamba_cache_if_needed()

    # ------------------------------------------------------------------
    # Prefill (EXTEND) graph: runtime
    # ------------------------------------------------------------------

    def _can_run_prefill_graph(self, forward_batch: ForwardBatch) -> bool:
        if not self.capture_num_tokens:
            return False
        if forward_batch.return_logprob and not self._prefill_uses_eager_logits_tail:
            return False
        if forward_batch.input_embeds is not None:
            return False
        if forward_batch.replace_embeds is not None:
            return False
        if forward_batch.return_hidden_states_before_norm:
            return False
        if self.capture_hidden_mode < forward_batch.capture_hidden_mode:
            return False
        if forward_batch.batch_size > self.prefill_max_bs:
            return False

        raw_num_tokens = forward_batch.input_ids.shape[0]
        if forward_batch.contains_mm_inputs():
            # Vision preprocessing depends on Python-side multimodal objects;
            # keep that path eager until it has a tensor-only graph contract.
            return False
        if raw_num_tokens > self.dynamic_prefill_max_tokens:
            return False
        if forward_batch.batch_size == 1:
            if raw_num_tokens in self.prefill_graphs_bs1:
                return True
            return (
                self._get_prefill_padding_bucket(raw_num_tokens) is not None
                or self.prefill_dynamic_graph_bs1 is not None
            )

        if raw_num_tokens > self.prefill_max_num_tokens:
            return self.prefill_dynamic_graph is not None
        if raw_num_tokens in self.prefill_graphs:
            return True
        return (
            self._get_prefill_padding_bucket(raw_num_tokens) is not None
            or self.prefill_dynamic_graph is not None
        )

    def _get_prefill_padding_bucket(self, raw_num_tokens: int) -> Optional[int]:
        if self.disable_padding or raw_num_tokens > self.prefill_max_num_tokens:
            return None

        idx = bisect.bisect_left(self.capture_num_tokens, raw_num_tokens)
        if idx >= len(self.capture_num_tokens):
            return None

        candidate = self.capture_num_tokens[idx]
        diff = candidate - raw_num_tokens
        if diff / float(raw_num_tokens) <= 0.20 or diff <= 64:
            return candidate
        return None

    def _execute_prefill_graph(
        self,
        forward_batch: ForwardBatch,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
        **kwargs,
    ) -> Union[LogitsProcessorOutput, PPProxyTensors]:
        assert pp_proxy_tensors is None, (
            "PPProxyTensors is not supported in CPUGraphRunner's prefill path yet."
        )

        if (
            forward_batch.mm_inputs is not None
            and not forward_batch.contains_mm_inputs()
        ):
            forward_batch = copy.copy(forward_batch)
            forward_batch.mm_inputs = None

        raw_num_tokens = forward_batch.input_ids.shape[0]
        use_batch_one_graph = forward_batch.batch_size == 1
        graph_map = (
            self.prefill_graphs_bs1 if use_batch_one_graph else self.prefill_graphs
        )
        compiled_fn = graph_map.get(raw_num_tokens)
        using_dynamic_fallback = False

        if compiled_fn is None:
            padded_num_tokens = self._get_prefill_padding_bucket(raw_num_tokens)

            if padded_num_tokens is not None and padded_num_tokens in graph_map:
                compiled_fn = graph_map[padded_num_tokens]
                pad_len = padded_num_tokens - raw_num_tokens
                padded_fb = copy.copy(forward_batch)
                padded_fb.input_ids = F.pad(
                    forward_batch.input_ids, (0, pad_len), value=0
                )
                padded_fb.positions = F.pad(
                    forward_batch.positions, (0, pad_len), value=0
                )
                if forward_batch.mrope_positions is not None:
                    padded_fb.mrope_positions = F.pad(
                        forward_batch.mrope_positions, (0, pad_len), value=0
                    )
                if forward_batch.out_cache_loc is not None:
                    padded_fb.out_cache_loc = F.pad(
                        forward_batch.out_cache_loc, (0, pad_len), value=0
                    )
                if forward_batch.token_type_ids is not None:
                    padded_fb.token_type_ids = F.pad(
                        forward_batch.token_type_ids, (0, pad_len), value=0
                    )
                forward_batch = padded_fb
            else:
                using_dynamic_fallback = True
                if use_batch_one_graph and self.prefill_dynamic_graph_bs1 is not None:
                    compiled_fn = self.prefill_dynamic_graph_bs1
                elif not use_batch_one_graph and self.prefill_dynamic_graph is not None:
                    compiled_fn = self.prefill_dynamic_graph
                    forward_batch = self._prepare_dynamic_prefill_batch(forward_batch)

        assert compiled_fn is not None, (
            f"No suitable prefill graph found for batch_size={forward_batch.batch_size}, "
            f"num_tokens={raw_num_tokens}."
        )

        if self.enable_torch_compile and not use_batch_one_graph:
            self._mark_dynamic_request_axis(forward_batch)
        if self.enable_torch_compile and using_dynamic_fallback:
            self._mark_dynamic_token_axis(forward_batch)

        if using_dynamic_fallback:
            output = self._run_prefill_once(
                compiled_fn, forward_batch, dynamic_token_axis=True, **kwargs
            )
        else:
            output = self._run_prefill_once(compiled_fn, forward_batch, **kwargs)
        if isinstance(output, LogitsProcessorOutput):
            if output.hidden_states is not None:
                output.hidden_states = output.hidden_states[:raw_num_tokens]
            if output.last_hidden_states is not None:
                output.last_hidden_states = output.last_hidden_states[:raw_num_tokens]
        return output


CPU_GRAPH_CAPTURE_FAILED_MSG = (
    "Possible solutions:\n"
    "1. set --mem-fraction-static to a smaller value (e.g., 0.8 or 0.7)\n"
    "2. set --torch-compile-max-bs to a smaller value (e.g., 8)\n"
    "3. disable torch compile by not using --enable-torch-compile\n"
    "Open an issue on GitHub https://github.com/sgl-project/sglang/issues/new/choose \n"
)

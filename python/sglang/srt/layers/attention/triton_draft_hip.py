"""ROCm draft attention with BF16 dots and rank-local DCP sliding windows."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.attention.mla_window_indices import mla_window_sparse_indices
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import is_gfx95_supported, is_hip

if TYPE_CHECKING:
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing


def init_draft_backend(backend: TritonAttnBackend, model_runner: ModelRunner) -> None:
    """Configure a ROCm draft worker's Triton backend once its DCP size is final."""
    from sglang.srt.speculative.dflash_utils import parse_dflash_draft_config

    algorithm = model_runner.spec_algorithm
    # DFLASH / DSPARK draft KV follows --kv-cache-dtype unless
    # --speculative-draft-kv-cache-dtype says otherwise; keep q and the attention
    # math in BF16 over it instead of casting q and the probabilities to FP8.
    backend.draft_bf16_dot = algorithm.is_dflash_family()
    # A DFLASH draft never runs forward_decode, so its graphs skip the split-KV
    # decode partials (all heads under DCP: ~14.5 GiB a rank for K3.1's MLA5 draft).
    backend.runs_decode = not algorithm.is_dflash()
    # The monokernel's DFLASH MLA draft verifies on its own tuning of the
    # grouped-head kernel (a sliding window, two heads a tile); nothing else does.
    if (
        algorithm.is_dflash()
        and backend.use_mla
        and backend.topk == 1
        and is_gfx95_supported()
        and get_exec().kernel.enable_amd_monokernel
        and parse_dflash_draft_config(
            draft_hf_config=model_runner.model_config.hf_config
        ).is_mla
    ):
        from sglang.kernels.ops.attention.verify_mla_draft import verify_mla_draft_fwd

        backend.verify_mla_draft_fwd = torch.compiler.disable(verify_mla_draft_fwd)
    if algorithm.is_dflash() and backend.use_mla and backend.dcp_size > 1:
        backend.mla_dcp_window_verify = MlaDcpWindowVerify(backend)
        # Each layer applies its own window there, so the backend builds no
        # window rail.
        backend.sliding_window_size = None
    _init_dspark_gqa_fastpath(backend, model_runner)


def _is_gfx950_device(device_index: int) -> bool:
    # TritonAttnBackend.__init__ gates draft init on homogeneous is_gfx95_supported();
    # checking model_runner.gpu_id here prevents gfx950-only fastpaths from binding
    # on a non-gfx950 rank without touching shared triton_backend.py.
    if not is_hip():
        return False
    arch = torch.cuda.get_device_properties(device_index).gcnArchName.split(":")[0]
    return arch == "gfx950"


def _init_dspark_gqa_fastpath(
    backend: TritonAttnBackend, model_runner: ModelRunner
) -> None:
    """Enable ROCm split-KV windowed verify and skip dead proposal KV writes for
    non-M3.1 gfx950 GQA DSpark drafts without touching shared TritonAttnBackend."""
    import contextvars
    import functools

    from sglang.srt.layers.attention.triton_backend_hip import (
        is_minimax_m31_dspark_draft,
        should_skip_proposal_kv_save,
    )

    backend.skip_proposal_kv_save = False
    if (
        not model_runner.spec_algorithm.is_dspark()
        or backend.use_mla
        or not backend.use_verify_shared_kv
        or not _is_gfx950_device(model_runner.gpu_id)
        or is_minimax_m31_dspark_draft(model_runner.model_config.hf_config)
    ):
        return

    from sglang.kernels.ops.attention.verify_gqa_window_hip import (
        verify_gqa_window_hip_fwd,
    )

    runner_cache = {}
    verify_kernel = functools.partial(
        verify_gqa_window_hip_fwd,
        allow_sliding_window=True,
        bf16_dot=backend.draft_bf16_dot,
        runner_cache=runner_cache,
    )
    base_verify_fwd = backend.verify_shared_kv_fwd
    skip_verify_for_lse: contextvars.ContextVar[bool] = contextvars.ContextVar(
        "dspark_gqa_skip_verify_for_lse", default=False
    )

    def _dspark_verify_fwd(*args, **kwargs):
        if skip_verify_for_lse.get():
            return False
        # Keep non-windowed non-FP8 shapes on base_verify_fwd where it is faster;
        # FP8 caches under draft_bf16_dot need verify_kernel's BF16 dot, and
        # windowed or non-power-of-two GQA shapes decline in base_verify_fwd.
        k_buffer = args[4] if len(args) > 4 else kwargs.get("k_buffer")
        needs_bf16_dot_fp8 = (
            backend.draft_bf16_dot
            and isinstance(k_buffer, torch.Tensor)
            and k_buffer.dtype == torch.float8_e4m3fn
        )
        if not needs_bf16_dot_fp8 and base_verify_fwd(*args, **kwargs):
            return True
        return verify_kernel(*args, **kwargs)

    backend.verify_shared_kv_fwd = torch.compiler.disable(_dspark_verify_fwd)
    # Direct-KV Triton proposal attends to (k, v) in registers, and verify
    # reinjects every committed row from target hidden states before any
    # future read, so writing speculative proposal rows to the KV pool is dead.
    backend.skip_proposal_kv_save = (
        backend.dcp_size == 1
        and get_parallel().attn_dcp_size == 1
        and not get_exec().deterministic.enable_deterministic_inference
    )

    base_forward_extend = backend.forward_extend

    @functools.wraps(base_forward_extend)
    def _dspark_gqa_forward_extend(
        q,
        k,
        v,
        layer,
        forward_batch,
        save_kv_cache=True,
        sinks=None,
        score_mod=None,
        aux_tensors=None,
        rel_bias=None,
        return_lse=False,
        *args,
        **kwargs,
    ):
        if (
            save_kv_cache
            and backend.skip_proposal_kv_save
            and should_skip_proposal_kv_save(forward_batch)
        ):
            save_kv_cache = False
        token = skip_verify_for_lse.set(True) if return_lse else None
        try:
            return base_forward_extend(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache,
                sinks,
                score_mod,
                aux_tensors,
                rel_bias,
                return_lse,
                *args,
                **kwargs,
            )
        finally:
            if token is not None:
                skip_verify_for_lse.reset(token)

    backend.forward_extend = _dspark_gqa_forward_extend


def check_dcp_mla_draft(draft_hf_config) -> None:
    """Refuse the DFLASH MLA drafts this backend cannot serve under DCP; a compact
    draft window is settled later, as for the MLA-only backends."""
    from sglang.srt.speculative.dflash_utils import (
        get_dflash_layer_types,
        parse_dflash_draft_config,
    )

    if not parse_dflash_draft_config(draft_hf_config=draft_hf_config).is_mla:
        return
    # Only the ROCm MLA forward (SGLANG_USE_AITER) hands this backend a DCP verify
    # window with gathered heads and merges its rank-local partials.
    if not envs.SGLANG_USE_AITER.get():
        raise ValueError(
            "On ROCm, DFLASH mla drafts run on the triton draft attention backend "
            "under --dcp-size > 1 only with SGLANG_USE_AITER=1; otherwise serve "
            "them without DCP."
        )
    layer_types = get_dflash_layer_types(draft_hf_config)
    if not layer_types or any(t != "sliding_attention" for t in layer_types):
        raise ValueError(
            "The triton draft attention backend serves only sliding_attention "
            f"DFLASH mla drafts under --dcp-size > 1 (layer_types={layer_types}); "
            "serve full-attention drafts without DCP."
        )


class MlaDcpWindowVerify:
    """Attend to this rank's keys in [p - window, p] and return partials for DCP.

    Read window rows from req_to_token or the draft ring, without a global prefix rail.
    """

    def __init__(self, backend: TritonAttnBackend):
        self.backend = backend
        # The DFLASH worker hands the ring over (set_draft_kv_ring) after the backends exist.
        self.draft_kv_ring: Optional[DFlashDraftKVRing] = None
        # Built at the first sliding layer of a forward and reused by the next ones:
        # (forward_batch, layer_id, window, indices, counts).
        self._index_cache = None

    def window_sparse_indices(
        self, layer: RadixAttention, forward_batch: ForwardBatch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reuse rank-local window indices across consecutive matching draft layers."""
        cache = self._index_cache
        if (
            cache is not None
            and cache[0] is forward_batch
            and cache[1] == layer.layer_id - 1
            and cache[2] == layer.sliding_window_size
        ):
            indices, counts = cache[3], cache[4]
        else:
            backend = self.backend
            ring = self.draft_kv_ring
            indices, counts = mla_window_sparse_indices(
                req_to_token=backend.req_to_token,
                req_pool_indices=forward_batch.req_pool_indices,
                positions=forward_batch.positions,
                window_left=layer.sliding_window_size,
                dcp_size=backend.dcp_size,
                dcp_rank=backend.dcp_rank,
                page_size=backend.page_size,
                v2p=None if ring else backend.runner_ids.full_v2p_table,
                ring_rows_per_req=ring.rows_per_req if ring else 0,
                min_pos=ring.min_pos if ring else None,
            )
        self._index_cache = (
            forward_batch,
            layer.layer_id,
            layer.sliding_window_size,
            indices,
            counts,
        )
        return indices, counts

    def forward(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        causal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rank-local (out, base-2 lse) of one layer; the window's own keys are
        read back from the cache, where the caller wrote them."""
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla import (
            triton_sparse_mla_fwd,
        )

        if not (causal and forward_batch.forward_mode.is_target_verify()):
            raise NotImplementedError(
                "DCP Triton extend applies a sliding window only to causal MLA "
                "target-verify forwards"
            )
        indices, _ = self.window_sparse_indices(layer, forward_batch)
        q = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        out, lse = triton_sparse_mla_fwd(
            q_nope=q[..., : layer.v_head_dim],
            q_rope=q[..., layer.v_head_dim :],
            kv=self.backend.token_to_kv_pool.get_key_buffer(layer.layer_id),
            indices=indices.unsqueeze(1),
            sm_scale=layer.scaling,
            d_v=layer.v_head_dim,
            return_lse=True,
            # A raw FP8 cache is upcast; q stays BF16.
            bf16_dot=True,
        )
        # The kernel's LSE is natural log and the merge of Triton partials is base 2
        # (is_mla_dcp_lse_base_on_e); -inf rows (no owned key) stay -inf.
        return out.squeeze(0).flatten(1), lse * math.log2(math.e)

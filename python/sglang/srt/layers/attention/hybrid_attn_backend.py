from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.layers.attention.base_attn_backend import (
    AttentionBackend,
    SharedReadEnds,
)
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import BaseIndexerMetadata
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import (
    get_exec,
    get_spec,
)

if TYPE_CHECKING:
    from sglang.srt.layers.attention.graph_variants import AttentionGraphVariants
    from sglang.srt.layers.attention.verify_mask import VerifyMask
    from sglang.srt.speculative.spec_info import SpecInput


class HybridAttnBackend(AttentionBackend):
    """Support different backends for prefill and decode."""

    def physical_rows(self, batch, *, sub_pool: str = IdSpaceKind.FULL):
        return self._select_backend(batch.forward_mode).physical_rows(
            batch, sub_pool=sub_pool
        )

    def __init__(
        self,
        model_runner: ModelRunner,
        prefill_backend: AttentionBackend,
        decode_backend: AttentionBackend,
    ):
        self.model_runner = model_runner
        self.prefill_backend = prefill_backend
        self.decode_backend = decode_backend
        self.data_type = model_runner.kv_cache_dtype
        self._token_to_kv_pool = None
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.runner_ids = model_runner.runner_ids
        self.spec_attn_is_decode = get_spec().speculative_attention_mode == "decode"
        self.spec_attn_is_prefill = get_spec().speculative_attention_mode == "prefill"
        # Gates the FutureMap's per-step seq_lens D2H (decide_needs_cpu_seq_lens
        # ORs it across backends). Count only what runs in the spec decode loop:
        # decode always, prefill only when mode=prefill routes verify to it --
        # else a cpu-lens prefill backend forces the D2H on steps it never serves.
        self.needs_cpu_seq_lens = decode_backend.needs_cpu_seq_lens or (
            self.spec_attn_is_prefill and prefill_backend.needs_cpu_seq_lens
        )
        # _select_backend routes EXTEND to prefill_backend unconditionally.
        self.extend_dummy_seqs_capped_by_req_pool = getattr(
            prefill_backend, "extend_dummy_seqs_capped_by_req_pool", False
        )
        # The child that served the latest init_forward_metadata* call.
        self._active_backend = prefill_backend

    @property
    def forward_metadata(self):
        return self._active_backend.forward_metadata

    @forward_metadata.setter
    def forward_metadata(self, value):
        self._active_backend.forward_metadata = value

    def snapshot_forward_metadata(self):
        return self._active_backend, self._active_backend.forward_metadata

    def restore_forward_metadata(self, snapshot) -> None:
        backend, metadata = snapshot
        self._active_backend = backend
        backend.forward_metadata = metadata

    @property
    def token_to_kv_pool(self):
        return self._token_to_kv_pool

    @token_to_kv_pool.setter
    def token_to_kv_pool(self, pool) -> None:
        # A frozen-KV MTP draft swaps its backend's pool for the target's around
        # each forward (target_kv_pool_view). The children do the KV reads and
        # derive their layer router from their own pool, so the swap must reach
        # them too, not only this wrapper.
        self._token_to_kv_pool = pool
        for child in (self.prefill_backend, self.decode_backend):
            if getattr(child, "token_to_kv_pool", None) is not pool:
                child.token_to_kv_pool = pool

    def window_capacity_children(self) -> list:
        return [self.prefill_backend, self.decode_backend]

    def requires_eager_metadata_for(self, forward_mode: ForwardMode) -> bool:
        return self._select_backend(forward_mode).requires_eager_metadata_for(
            forward_mode
        )

    def resolve(self, forward_mode: ForwardMode) -> AttentionBackend:
        return self._select_backend(forward_mode).resolve(forward_mode)

    @property
    def supports_ragged_verify_graph(self) -> bool:
        # Ragged verify is TARGET_VERIFY-only; delegate to its executor.
        return self.target_verify_backend().supports_ragged_verify_graph

    def target_verify_backend(self) -> AttentionBackend:
        """The backend that runs target verify: the decode backend when
        speculative_attention_mode is "decode", else the prefill backend."""
        return self.decode_backend if self.spec_attn_is_decode else self.prefill_backend

    def _select_backend(self, forward_mode: ForwardMode) -> AttentionBackend:
        """
        Select the appropriate attention backend based on the forward mode.

        Args:
            forward_mode: The current forward mode indicating the operation type

        Returns:
            The selected attention backend (prefill or decode)

        Note:
            - decode_or_idle: Always uses decode backend
            - target_verify: Uses decode backend if speculative_attention_mode is "decode", otherwise prefill backend
            - prefill: Always uses prefill backend
        """
        if forward_mode.is_decode_or_idle():
            return self.decode_backend
        elif forward_mode.is_target_verify():
            return self.target_verify_backend()
        else:
            return self.prefill_backend

    def shared_read_ends(self, fm: ForwardMode) -> SharedReadEnds:
        return self._select_backend(fm).shared_read_ends(fm)

    def get_decode_graph_variants(
        self, capture_forward_mode: ForwardMode, captured_req_width: int
    ) -> Optional[AttentionGraphVariants]:
        return self._select_backend(capture_forward_mode).get_decode_graph_variants(
            capture_forward_mode, captured_req_width
        )

    def _snapshot_prefill_shared_reads(
        self, forward_batch: ForwardBatch
    ) -> SharedReadEnds:
        backend = self._select_backend(forward_batch.forward_mode)
        return backend._snapshot_prefill_shared_reads(forward_batch)

    def get_fused_kv_write_buffers(self, layer, forward_batch):
        return self._select_backend(
            forward_batch.forward_mode
        ).get_fused_kv_write_buffers(layer, forward_batch)

    @property
    def supports_full_cuda_graph_chunked_prefix(self) -> bool:
        return self.prefill_backend.supports_full_cuda_graph_chunked_prefix

    @property
    def dllm_attention(self):
        return self.prefill_backend.dllm_attention

    @property
    def supports_prefill_cuda_graph_max_context_size(self) -> bool:
        return self.prefill_backend.supports_prefill_cuda_graph_max_context_size

    @property
    def prefill_cuda_graph_default_max_seq_len(self) -> Optional[int]:
        return self.prefill_backend.prefill_cuda_graph_default_max_seq_len

    def prepare_full_cuda_graph_chunked_prefix(
        self,
        forward_batch: ForwardBatch,
        *,
        in_capture: bool,
    ) -> None:
        self.prefill_backend.prepare_full_cuda_graph_chunked_prefix(
            forward_batch, in_capture=in_capture
        )

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        backend = self._select_backend(forward_batch.forward_mode)
        self._active_backend = backend
        backend.init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        backend = self._select_backend(forward_batch.forward_mode)
        self._active_backend = backend
        backend.init_forward_metadata_in_graph(forward_batch)

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        backend = self._select_backend(forward_batch.forward_mode)
        self._active_backend = backend
        backend.init_forward_metadata(forward_batch)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        self.decode_backend.init_cuda_graph_state(max_bs, max_num_tokens)
        if get_exec().dllm.dllm_algorithm is not None or (
            get_spec().speculative_algorithm is not None and self.spec_attn_is_prefill
        ):
            # DLLM and prefill-backed verification capture the prefill backend.
            self.prefill_backend.init_cuda_graph_state(max_bs, max_num_tokens)

    def get_cuda_graph_seq_len_fill_value(self):
        if get_exec().dllm.dllm_algorithm is not None:
            return self.prefill_backend.get_cuda_graph_seq_len_fill_value()
        return self.decode_backend.get_cuda_graph_seq_len_fill_value()

    def init_mha_chunk_metadata(
        self, forward_batch: ForwardBatch, disable_flashinfer_ragged: bool = False
    ):
        # Chunked-prefix / one-shot MHA metadata is a prefill concern. Without
        # this delegation the MLA MHA path silently skips (re)planning its
        # ragged wrappers when the full-attn backend is this prefill/decode
        # split (e.g. --decode-attention-backend trtllm_mla), and any
        # prefix-cache-hit extend batch then runs against a stale plan:
        #   ValueError: q.shape[0] (...) does not match qo_indptr[-1] (...)
        init = getattr(self.prefill_backend, "init_mha_chunk_metadata", None)
        if init is not None:
            init(forward_batch, disable_flashinfer_ragged)

    @property
    def verify_mask(self) -> Optional[VerifyMask]:
        return self._select_backend(ForwardMode.TARGET_VERIFY).verify_mask

    def update_verify_buffers_to_fill_after_draft(
        self, spec_info: SpecInput, cuda_graph_bs: Optional[int]
    ):
        # Plan-stream fixup goes to the same child that handed out the mask.
        self._select_backend(
            ForwardMode.TARGET_VERIFY
        ).update_verify_buffers_to_fill_after_draft(spec_info, cuda_graph_bs)

    def validate_elastic_cuda_graph_recapture(self) -> None:
        backend = (
            self.prefill_backend
            if get_exec().dllm.dllm_algorithm is not None
            else self.decode_backend
        )
        backend.validate_elastic_cuda_graph_recapture()

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        **kwargs,
    ):
        return self.decode_backend.forward_decode(
            q, k, v, layer, forward_batch, save_kv_cache, **kwargs
        )

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        **kwargs,
    ):
        backend = self._select_backend(forward_batch.forward_mode)
        return backend.forward_extend(
            q, k, v, layer, forward_batch, save_kv_cache, **kwargs
        )

    def get_indexer_metadata(
        self, layer_id: int, forward_batch: ForwardBatch
    ) -> Optional[BaseIndexerMetadata]:
        backend = self._select_backend(forward_batch.forward_mode)
        return backend.get_indexer_metadata(layer_id, forward_batch)

    def update_mamba_state_after_mtp_verify(self, *args, **kwargs):
        return self.target_verify_backend().update_mamba_state_after_mtp_verify(
            *args, **kwargs
        )

    def forward_state_slots(self, *args, **kwargs):
        return self.target_verify_backend().forward_state_slots(*args, **kwargs)

    def forward(
        self,
        q: torch.Tensor = None,
        k: torch.Tensor = None,
        v: torch.Tensor = None,
        layer: RadixAttention = None,
        forward_batch: ForwardBatch = None,
        save_kv_cache: bool = True,
        **kwargs,
    ):
        """Delegate forward to the appropriate backend based on forward mode."""
        backend = self._select_backend(forward_batch.forward_mode)
        return backend.forward(
            q=q,
            k=k,
            v=v,
            layer=layer,
            forward_batch=forward_batch,
            save_kv_cache=save_kv_cache,
            **kwargs,
        )

"""Apply Ling's selected token indices to the ordinary BF16 MLA cache."""

import logging

import msgspec
import torch

from sglang.srt.layers.attention.base_attn_backend import (
    AttentionBackend,
    SharedReadEnds,
)
from sglang.srt.layers.attention.ling.csa_metadata import transform_ling_csa_indices
from sglang.srt.layers.attention.ling.csa_pending import LingCSAPendingCache
from sglang.srt.runtime_context import get_exec, get_spec

logger = logging.getLogger(__name__)


class LingCSAVerifyWorkspace(msgspec.Struct):
    """Provisional members of one DSpark window, consumed once after acceptance."""

    window: int
    raw_key: torch.Tensor
    raw_gate: torch.Tensor | None
    positions: torch.Tensor
    generation: torch.Tensor

    @classmethod
    def allocate(cls, pending, window: int):
        if window <= 1:
            raise ValueError("Ling CSA verify requires a draft window > 1")
        slots, _, dim = pending.raw_key.shape
        keys = pending.raw_key.new_zeros((slots, window, dim))
        anchors = pending.block_start_position
        return cls(
            window,
            keys,
            torch.zeros_like(keys) if pending.raw_gate is not None else None,
            anchors.new_zeros((slots, window, anchors.shape[1])),
            torch.full_like(pending.generation, -1),
        )


class LingCSABackend(AttentionBackend):
    """DSA sub-backends for compressed Ling index pages and shared MLA KV."""

    def __init__(self, runner):
        self.token_to_kv_pool = runner.token_to_kv_pool
        self.req_to_token_pool = runner.req_to_token_pool
        self.runner_ids = runner.runner_ids
        pool = self.token_to_kv_pool
        full_pool = getattr(pool, "full_kv_pool", pool)
        self.pending_cache = getattr(full_pool, "_indexpool_ring", None)
        if not isinstance(self.pending_cache, LingCSAPendingCache):
            raise RuntimeError("Ling CSA requires a request tail cache")
        self.pending_cache.config.validate_page_size(pool.page_size)
        # Allocate only for DSpark, outside graph capture.
        spec = get_spec()
        if spec.speculative_algorithm == "DSPARK":
            self.verify_workspaces = {
                layer: LingCSAVerifyWorkspace.allocate(
                    tail, spec.speculative_num_draft_tokens
                )
                for layer, tail in self.pending_cache.pending.items()
            }
            self.pending_cache.register_on_alloc_rows(self._invalidate_verify_slots)
            self._verify_indexers = self._bind_verify_indexers(runner.model)
            self.commit_verify_state = self._commit_verify_state
        self.kv_cache_dtype = runner.kv_cache_dtype
        self.data_type = runner.dtype
        kernel = get_exec().kernel
        # Explicit FA3 uses direct sparse MLA. The DSA backend uses paged
        # FA3 only when selected for decode.
        direct_sparse = kernel.attention_backend == "fa3"
        self.dsa_prefill_impl = (
            "flashmla_sparse" if direct_sparse else kernel.dsa_prefill_backend
        )
        self.dsa_decode_impl = (
            "flashmla_sparse" if direct_sparse else kernel.dsa_decode_backend
        )
        self.num_splits = int(get_exec().deterministic.enable_deterministic_inference)
        logger.info(
            "Ling CSA DSA backend prefill=%s decode=%s",
            self.dsa_prefill_impl,
            self.dsa_decode_impl,
        )

    def _invalidate_verify_slots(self, slots):
        for layer, workspace in self.verify_workspaces.items():
            workspace.generation[slots] = -1
            # A new request can start verify at a page-aligned cached prefix.
            # The commit kernel expects -1 when no tail has been carried in.
            self.pending_cache.pending[layer].expected_prefix[slots] = -1

    def _bind_verify_indexers(self, model):
        # VL and text wrappers both expose the local decoder through .model.
        while hasattr(model, "model") and not hasattr(model, "layers"):
            model = model.model
        if not hasattr(model, "layers"):
            raise RuntimeError("Ling CSA verify could not locate the decoder layers")
        return {
            layer_id: model.layers[layer_id].attention.indexer
            for layer_id in self.pending_cache.pending
        }

    def _commit_verify_state(self, *, req_pool_indices, prefix_lens, commit_lens):
        """Consolidate each compressed index layer after DSpark acceptance."""
        from sglang.kernels.ops.quantization.act_quant_triton import act_quant
        from sglang.srt.layers.attention.ling.csa_ops import update_verify_pending

        cache = self.pending_cache
        slots = req_pool_indices.long()
        if not slots.numel():
            return
        generations = cache.generations[slots]
        active = slots > 0
        for layer_id, indexer in self._verify_indexers.items():
            completed = update_verify_pending(
                self.verify_workspaces[layer_id],
                cache.pending[layer_id],
                indexer.wk_gate_ape if indexer.weighted_pooling else None,
                self.req_to_token_pool.req_to_token,
                cache.config.compress_ratio,
                request_slots=slots,
                generations=generations,
                prefix_lens=prefix_lens,
                active=active,
                commit_lens=commit_lens,
            )
            buffer = self.token_to_kv_pool.get_index_k_with_scale_buffer(layer_id)
            indexer.store_completed_blocks(completed, buffer, act_quant)

    def shared_read_ends(self, fm):
        # The indexer reads slot generations during replay. Verify reads them
        # and the request table again after replay, so keep the scheduler fence
        # until the commit finishes to prevent premature slot reuse.
        if fm.is_decode():
            return SharedReadEnds.POST_REPLAY
        return SharedReadEnds.UNKNOWN

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        # The first indexer builds the shared metadata from static graph inputs.
        # Its device operations are captured and rerun on every decode replay.
        pass

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def forward_extend(
        self,
        q,
        k,
        v,
        layer,
        forward_batch,
        save_kv_cache=True,
        *,
        q_rope,
        k_rope,
        topk_indices,
        **kwargs,
    ):
        # Target verification enters through extend, but each query has its
        # own causal prefix and uses the configured DSA decode backend.
        if forward_batch.forward_mode.is_target_verify():
            return self.forward_decode(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache,
                q_rope=q_rope,
                k_rope=k_rope,
                topk_indices=topk_indices,
            )
        return ling_sparse_mla(
            layer, forward_batch, q, q_rope, k, k_rope, topk_indices, save_kv_cache
        )

    def forward_decode(
        self,
        q,
        k,
        v,
        layer,
        forward_batch,
        save_kv_cache=True,
        *,
        q_rope,
        k_rope,
        topk_indices,
        **kwargs,
    ):
        if q.shape[0] == 0:
            return q
        if self.dsa_decode_impl == "flashmla_sparse":
            return ling_sparse_mla(
                layer, forward_batch, q, q_rope, k, k_rope, topk_indices, save_kv_cache
            )
        from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache

        kv = _store_and_read_kv(layer, forward_batch, k, k_rope, save_kv_cache)
        meta = forward_batch.ling_csa_metadata
        # FA3 consumes one token per page after expanding logical CSA IDs.
        slots = transform_ling_csa_indices(topk_indices, meta, page_size=64)
        lengths = meta.valid_counts.to(torch.int32)
        cu_q = torch.arange(len(q) + 1, dtype=torch.int32, device=q.device)
        cu_k = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
        latent = layer.v_head_dim
        return flash_attn_with_kvcache(
            q=q_rope,
            qv=q,
            k_cache=kv[:, :, latent:].unsqueeze(1),
            v_cache=kv[:, :, :latent].unsqueeze(1),
            page_table=slots,
            cache_seqlens=lengths,
            cu_seqlens_q=cu_q,
            cu_seqlens_k_new=cu_k,
            max_seqlen_q=1,
            softmax_scale=layer.scaling,
            causal=True,
            softcap=layer.logit_cap,
            num_splits=self.num_splits,
        )


def ling_sparse_mla(layer, batch, q, q_rope, k, k_rope, indices, save_kv_cache):
    if q.shape[0] == 0:
        return q
    from sglang.kernels.ops.attention.flash_mla_interface import flash_mla_sparse_fwd

    kv = _store_and_read_kv(layer, batch, k, k_rope, save_kv_cache)
    metadata = batch.ling_csa_metadata
    sm = torch.cuda.get_device_capability(q.device)[0]
    # A long prefill would otherwise materialize int64 mapping temporaries and
    # a padded [tokens, 128, 576] query for the entire chunk at once.
    chunk_rows = 1024
    result = (
        torch.empty_like(q, memory_format=torch.contiguous_format)
        if len(q) > chunk_rows
        else None
    )
    for start in range(0, len(q), chunk_rows):
        rows = slice(start, start + chunk_rows)
        layout = (
            metadata
            if result is None
            else msgspec.structs.replace(
                metadata,
                visible_lengths=metadata.visible_lengths[rows],
                query_request_indices=metadata.query_request_indices[rows],
                real_page_table=(
                    metadata.real_page_table[rows]
                    if metadata.is_target_verify
                    else metadata.real_page_table
                ),
            )
        )
        slots = transform_ling_csa_indices(indices[rows], layout, page_size=64)
        output = _flash_sparse(
            q[rows], q_rope[rows], kv, slots, layer.scaling, sm, flash_mla_sparse_fwd
        )
        if result is None:
            return output
        result[rows] = output
        del output
    return result


def _flash_sparse(q, q_rope, kv, slots, scale, sm_major, kernel):
    """Pad local TP heads to a FlashMLA tile without changing the shared KV head."""
    rows, heads, latent = q.shape
    tile = 128 if sm_major >= 10 else 64
    outputs = []
    for start in range(0, heads, tile):
        count = min(tile, heads - start)
        query = q.new_zeros((rows, tile, latent + q_rope.shape[-1]))
        query[:, :count, :latent] = q[:, start : start + count]
        query[:, :count, latent:] = q_rope[:, start : start + count]
        output, _, _ = kernel(
            q=query,
            kv=kv,
            indices=slots.unsqueeze(1),
            sm_scale=scale,
            d_v=latent,
        )
        outputs.append(output[:, :count])
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)


def _store_and_read_kv(layer, batch, k, k_rope, save_kv_cache):
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc
    from sglang.srt.model_executor.forward_context import get_kv_layers

    layers = get_kv_layers()
    if save_kv_cache:
        layers.layer(layer.layer_id).store_mla(
            layer, KVWriteLoc.for_layer(batch, layer), k, k_rope
        )
    return layers.read(layer.layer_id).key()

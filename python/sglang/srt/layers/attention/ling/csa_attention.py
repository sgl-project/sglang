"""Sparse attention over the original BF16 MLA cache using physical token slots."""

import msgspec
import torch

from sglang.srt.layers.attention import base_attn_backend as base
from sglang.srt.layers.attention.ling.csa_ops import update_verify_pending
from sglang.srt.layers.attention.ling.csa_pending import LingCSAPendingCache
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_context import get_kv_layers
from sglang.srt.runtime_context import get_exec, get_spec


class LingCSAVerifyWorkspace(msgspec.Struct):
    window: int
    raw_key: torch.Tensor
    raw_gate: torch.Tensor | None
    positions: torch.Tensor
    generation: torch.Tensor

    @classmethod
    def allocate(cls, pending, window):
        if not 2 <= window <= 16:
            raise ValueError("Ling CSA requires a DSpark window of 2 to 16 tokens")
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


class LingCSABackend(base.AttentionBackend):
    def __init__(self, runner):
        self.token_to_kv_pool = pool = runner.token_to_kv_pool
        self.req_to_token_pool = runner.req_to_token_pool
        self.runner_ids = runner.runner_ids
        self.kv_cache_dtype, self.data_type = runner.kv_cache_dtype, runner.dtype
        full_pool = getattr(pool, "full_kv_pool", pool)
        self.pending_cache = cache = getattr(full_pool, "_indexpool_ring", None)
        if not isinstance(cache, LingCSAPendingCache):
            raise RuntimeError("Ling CSA requires a request tail cache")
        cache.config.validate_page_size(pool.page_size)
        kernel = get_exec().kernel
        self.use_fa3 = (
            kernel.attention_backend != "fa3" and kernel.dsa_decode_backend == "fa3"
        )
        self.num_splits = int(get_exec().deterministic.enable_deterministic_inference)

        spec = get_spec()
        if spec.speculative_algorithm == "DSPARK":
            self.verify_window = window = spec.speculative_num_draft_tokens
            self.verify_workspaces = {
                layer: LingCSAVerifyWorkspace.allocate(tail, window)
                for layer, tail in cache.pending.items()
            }
            cache.register_on_alloc_rows(self._invalidate_verify_slots)
            model = runner.model
            while not hasattr(model, "layers"):
                model = model.model
            layers = model.layers
            self._indexers = {i: layers[i].attention.indexer for i in cache.pending}
            self.commit_verify_state = self._commit_verify_state

    def _invalidate_verify_slots(self, slots):
        for layer, workspace in self.verify_workspaces.items():
            workspace.generation[slots] = -1
            self.pending_cache.pending[layer].expected_prefix[slots] = -1

    def _commit_verify_state(self, *, req_pool_indices, prefix_lens, commit_lens):
        if not len(req_pool_indices):
            return
        cache = self.pending_cache
        slots = req_pool_indices.long()
        vectors = slots, prefix_lens, commit_lens, slots > 0, cache.generations[slots]
        table = self.req_to_token_pool.req_to_token
        for i, indexer in self._indexers.items():
            workspace = self.verify_workspaces[i]
            blocks = update_verify_pending(
                workspace, cache.pending[i], indexer.wk_gate_ape, table, *vectors
            )
            buffer = self.token_to_kv_pool.get_index_k_with_scale_buffer(i)
            indexer.store_completed_blocks(blocks, buffer)

    def shared_read_ends(self, fm):
        # Verify reads request state again after replay during acceptance.
        if fm.is_decode():
            return base.SharedReadEnds.POST_REPLAY
        return base.SharedReadEnds.UNKNOWN

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        # The first indexer captures metadata construction inside the graph.
        pass

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def forward_extend(
        self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs
    ):
        if not len(q):
            return q
        q_rope, k_rope = kwargs["q_rope"], kwargs["k_rope"]
        topk_indices = kwargs["topk_indices"]
        layers = get_kv_layers()
        if save_kv_cache:
            loc = KVWriteLoc.for_layer(forward_batch, layer)
            layers.layer(layer.layer_id).store_mla(layer, loc, k, k_rope)
        kv = layers.read(layer.layer_id).key()
        meta = forward_batch.ling_csa_metadata
        if not self.use_fa3 or not (meta.is_decode or meta.verify_window):
            return _flash_sparse(q, q_rope, kv, topk_indices, layer.scaling)

        from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache

        lengths = meta.valid_counts
        cu_k = lengths.cumsum(0, dtype=torch.int32)
        latent = layer.v_head_dim
        return flash_attn_with_kvcache(
            q=q_rope,
            qv=q,
            k_cache=kv[:, :, latent:].unsqueeze(1),
            v_cache=kv[:, :, :latent].unsqueeze(1),
            page_table=topk_indices,
            cache_seqlens=lengths,
            cu_seqlens_q=torch.arange(len(q) + 1, dtype=torch.int32, device=q.device),
            cu_seqlens_k_new=torch.nn.functional.pad(cu_k, (1, 0)),
            max_seqlen_q=1,
            softmax_scale=layer.scaling,
            causal=True,
            softcap=layer.logit_cap,
            num_splits=self.num_splits,
        )

    forward_decode = forward_extend


def _flash_sparse(q, q_rope, kv, slots, scale):
    from sglang.kernels.ops.attention import flash_mla_interface as mla

    rows, heads, latent = q.shape
    sm = torch.cuda.get_device_capability(q.device)[0]
    bf16 = q.dtype == kv.dtype == torch.bfloat16
    shape_ok = (latent, q_rope.size(-1)) == (512, 64)
    small = bf16 and shape_ok and sm == 10 and 1 <= heads <= 32
    tile = 64 if small or sm == 9 else 128
    chunk_rows = 1024
    result = q.new_empty(q.shape) if rows > chunk_rows or heads > tile else None
    for start in range(0, rows, chunk_rows):
        chunk = slice(start, start + chunk_rows)
        indices = slots[chunk].unsqueeze(1)
        query = q.new_zeros((len(indices), tile, latent + q_rope.size(-1)))
        for h in range(0, heads, tile):
            count = min(tile, heads - h)
            query[:, :count, :latent] = q[chunk, h : h + count]
            query[:, :count, latent:] = q_rope[chunk, h : h + count]
            if small:
                output, _, _ = mla.flash_mla_sparse_fwd_small_heads(
                    query, kv, indices, scale, 8 if heads <= 8 else 32
                )
            else:
                output, _, _ = mla.flash_mla_sparse_fwd(
                    query, kv, indices, scale, latent
                )
            if result is None:
                return output[:, :count]
            result[chunk, h : h + count] = output[:, :count]
    return result

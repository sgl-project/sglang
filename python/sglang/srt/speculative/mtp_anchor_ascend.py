"""Token-addressed attention for the private DMTP runners on Ascend."""

import os

import torch
from torch.nn.functional import scaled_dot_product_attention

from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs


def _attention(query, keys, values, *, scale, causal):
    query = query.transpose(0, 1).unsqueeze(0)
    keys = keys.transpose(0, 1).unsqueeze(0)
    values = values.transpose(0, 1).unsqueeze(0)
    mask = None
    if causal:
        kv_len, q_len = keys.shape[-2], query.shape[-2]
        rows = torch.arange(kv_len - q_len, kv_len, device=query.device)
        cols = torch.arange(kv_len, device=query.device)
        mask = cols[None, :] <= rows[:, None]
    output = scaled_dot_product_attention(
        query,
        keys,
        values,
        attn_mask=mask,
        enable_gqa=query.shape[1] != keys.shape[1],
        scale=scale,
    )
    return output.squeeze(0).transpose(0, 1).flatten(1)


class AscendDMTPAttention:
    def __init__(self, backend, *, draft_block, window=4096):
        if getattr(backend, "use_mla", False):
            raise ValueError("Ascend DMTP requires dense, unquantized attention")
        self.backend = backend
        self.draft_block = draft_block
        self.window = window
        self.slots = getattr(backend, "speculative_num_draft_tokens", 8)

    def _visible_slots(self, batch):
        if self.draft_block:
            prefixes = batch.seq_lens.tolist()
            query_lens = [self.slots] * batch.batch_size
        else:
            prefixes = batch.extend_prefix_lens_cpu
            query_lens = batch.extend_seq_lens_cpu
        mapping = self.backend.req_to_token_pool.req_to_token
        blocks = (
            batch.out_cache_loc.reshape(batch.batch_size, self.slots)
            if self.draft_block
            else None
        )
        result = []
        for index, (req, prefix, width) in enumerate(
            zip(
                batch.req_pool_indices.tolist(),
                prefixes,
                query_lens,
                strict=True,
            )
        ):
            if self.draft_block:
                cached = mapping[req, max(0, prefix - self.window) : prefix]
                slots = torch.cat((cached, blocks[index]))
            else:
                slots = mapping[req, : prefix + width]
            result.append(slots.long())
        return result

    def _save_kv(self, k, v, layer, batch, save_kv_cache):
        if not save_kv_cache:
            return
        backend = self.backend
        metadata = backend.forward_metadata
        backend.token_to_kv_pool.set_kv_buffer(
            layer,
            KVWriteLoc.for_batch(
                batch,
                window_locs=window_write_locs(
                    getattr(backend, "runner_ids", None),
                    getattr(metadata, "swa_out_cache_loc", None),
                ),
            ),
            k,
            v,
        )

    def fixed_anchor(self, q, k, v, layer, batch, visible_slots, visible_mask, save_kv_cache):
        self._save_kv(k, v, layer, batch, save_kv_cache)
        backend = self.backend
        pool = backend.token_to_kv_pool
        bs = batch.batch_size
        width = visible_slots.shape[1]
        query = q.reshape(bs, self.slots, layer.tp_q_head_num, layer.qk_head_dim).transpose(1, 2)
        keys = pool.get_key_buffer(layer.layer_id).reshape(
            -1, layer.tp_k_head_num * layer.qk_head_dim
        )
        values = pool.get_value_buffer(layer.layer_id).reshape(
            -1, layer.tp_v_head_num * layer.v_head_dim
        )
        key = keys.index_select(0, visible_slots.reshape(-1)).reshape(
            bs, width, layer.tp_k_head_num, layer.qk_head_dim
        )
        value = values.index_select(0, visible_slots.reshape(-1)).reshape(
            bs, width, layer.tp_v_head_num, layer.v_head_dim
        )
        mask = (
            visible_mask[:, None, None, :]
            .expand(bs, layer.tp_q_head_num, self.slots, width)
            .contiguous()
        )
        output = scaled_dot_product_attention(
            query,
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=mask,
            enable_gqa=query.shape[1] != key.shape[2],
            scale=layer.scaling,
        )
        return output.transpose(1, 2).reshape(bs * self.slots, -1)

    def __call__(self, q, k, v, layer, batch, save_kv_cache=True, **kwargs):
        backend = self.backend
        pool = backend.token_to_kv_pool
        self._save_kv(k, v, layer, batch, save_kv_cache)
        keys = pool.get_key_buffer(layer.layer_id).reshape(
            -1, layer.tp_k_head_num, layer.qk_head_dim
        )
        values = pool.get_value_buffer(layer.layer_id).reshape(
            -1, layer.tp_v_head_num, layer.v_head_dim
        )
        q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
        outputs = []
        start = 0
        for index, slots in enumerate(self._visible_slots(batch)):
            width = self.slots if self.draft_block else batch.extend_seq_lens_cpu[index]
            end = start + width
            outputs.append(
                _attention(
                    q[start:end],
                    keys.index_select(0, slots),
                    values.index_select(0, slots),
                    scale=layer.scaling,
                    causal=not self.draft_block,
                )
            )
            start = end
        return torch.cat(outputs, dim=0)


class AnchorAscendForward:
    def __init__(self, backend, *, window=4096):
        if window != 4096:
            raise ValueError("Non-4096 anchor windows are not supported on Ascend")
        assert backend.page_size in (1, 16)
        self.backend = backend
        self.original = backend.forward_mtp
        self.page_size = backend.page_size
        self.slots = backend.speculative_num_draft_tokens
        assert self.slots == 8
        self.attention = AscendDMTPAttention(
            backend, draft_block=True, window=window
        )
        self.capture_calls = self.eager_calls = self.fixed_preparations = 0
        self.fixed_mode = False
        self.fixed_eager = os.getenv("SGLANG_DMTP_ASCEND_FIXED_SDPA_EAGER", "0") == "1"
        device = backend.req_to_token_pool.req_to_token.device
        self.window = window
        self.offsets = torch.arange(self.window, dtype=torch.long, device=device)
        self.visible_slots = torch.empty(
            (32, self.window + self.slots), dtype=torch.long, device=device
        )
        self.visible_mask = torch.empty(
            (32, self.window + self.slots), dtype=torch.bool, device=device
        )
        self.block_slots = torch.zeros((32, self.slots), dtype=torch.long, device=device)
        original_init = getattr(backend, "init_forward_metadata", None)

        def init_forward_metadata(batch):
            original_init(batch)
            self.fixed_mode = self.fixed_eager and batch.forward_mode.is_target_verify()
            if self.fixed_mode:
                self.prepare_fixed_metadata(batch)

        original_init_out_graph = getattr(
            backend, "init_forward_metadata_out_graph", None
        )

        def init_forward_metadata_out_graph(batch, in_capture=False):
            verify_prefix = (
                batch.seq_lens[: batch.batch_size].clone()
                if in_capture and batch.forward_mode.is_target_verify()
                else None
            )
            original_init_out_graph(batch, in_capture=in_capture)
            self.fixed_mode = (
                getattr(backend, "graph_mode", False)
                and batch.forward_mode.is_target_verify()
            )
            if self.fixed_mode:
                metadata = getattr(backend, "forward_metadata", None)
                metadata_lens = getattr(metadata, "seq_lens", None)
                valid = metadata_lens is not None
                if valid and in_capture:
                    expected = verify_prefix + self.slots
                    valid = torch.equal(
                        batch.seq_lens[: batch.batch_size], expected
                    ) and torch.equal(metadata_lens[: batch.batch_size], expected)
                elif valid:
                    seq_lens_cpu = getattr(batch, "seq_lens_cpu", None)
                    metadata_lens_cpu = getattr(metadata, "seq_lens_cpu_list", None)
                    valid = (
                        metadata_lens.data_ptr() == batch.seq_lens.data_ptr()
                        and seq_lens_cpu is not None
                        and metadata_lens_cpu is not None
                        and metadata_lens_cpu
                        == seq_lens_cpu[: batch.batch_size].int().tolist()
                    )
                if not valid:
                    raise RuntimeError(
                        "Ascend DMTP fixed graphs require dense target-verify metadata: "
                        f"out-graph batch and metadata seq_lens must equal prefix + {self.slots}"
                    )

        original_init_in_graph = getattr(backend, "init_forward_metadata_in_graph", None)

        def init_forward_metadata_in_graph(batch):
            if original_init_in_graph is not None:
                original_init_in_graph(batch)
            if self.fixed_mode and batch.forward_mode.is_target_verify():
                self.prepare_fixed_metadata(
                    batch,
                    native_verify_layout=getattr(backend, "graph_mode", False),
                )

        if original_init is not None:
            backend.init_forward_metadata = init_forward_metadata
        if original_init_out_graph is not None:
            backend.init_forward_metadata_out_graph = init_forward_metadata_out_graph
            backend.init_forward_metadata_in_graph = init_forward_metadata_in_graph

    def _visible_slots(self, batch):
        return self.attention._visible_slots(batch)

    def prepare_fixed_metadata(self, batch, native_verify_layout=False):
        bs = batch.batch_size
        assert 1 <= bs <= 32
        assert batch.out_cache_loc is not None
        raw_bs = batch.out_cache_loc.numel() // self.slots
        assert 1 <= raw_bs <= bs
        prefix = batch.seq_lens[:bs].long()
        if native_verify_layout:
            prefix = prefix - self.slots
        prefix = prefix.clamp_min(0)
        kept = prefix.clamp(max=self.window)
        positions = (prefix[:, None] - self.window + self.offsets[None, :]).clamp_min(0)
        mapping = self.backend.req_to_token_pool.req_to_token
        prefix_slots = mapping[batch.req_pool_indices[:bs].long()[:, None], positions]
        self.block_slots[:bs].zero_()
        self.block_slots[:raw_bs].copy_(
            batch.out_cache_loc.reshape(raw_bs, self.slots).long()
        )
        self.visible_slots[:bs, : self.window].copy_(prefix_slots)
        self.visible_slots[:bs, self.window :].copy_(self.block_slots[:bs])
        self.visible_mask[:bs, : self.window].copy_(
            self.offsets[None, :] >= (self.window - kept)[:, None]
        )
        self.visible_mask[:bs, self.window :].fill_(True)
        self.fixed_preparations += 1

    def __call__(self, q, k, v, layer, batch, save_kv_cache=True, **kwargs):
        if not batch.forward_mode.is_target_verify():
            return self.original(q, k, v, layer, batch, save_kv_cache, **kwargs)
        assert 1 <= batch.batch_size <= 32 and q.shape[0] == batch.batch_size * self.slots
        capturing = torch.npu.is_current_stream_capturing()
        if capturing:
            self.capture_calls += 1
        else:
            self.eager_calls += 1
        if self.fixed_mode:
            assert not capturing or batch.out_cache_loc.numel() == batch.batch_size * self.slots
            return self.attention.fixed_anchor(
                q,
                k,
                v,
                layer,
                batch,
                self.visible_slots[: batch.batch_size],
                self.visible_mask[: batch.batch_size],
                save_kv_cache,
            )
        return self.attention(q, k, v, layer, batch, save_kv_cache, **kwargs)


def install_native_ascend_attention(backend):
    full_attention = getattr(backend, "full_attn_backend", backend)
    if type(full_attention).__name__ != "AscendAttnBackend":
        raise ValueError("Ascend DMTP requires the dense Ascend attention backend")
    full_attention.forward_extend = AscendDMTPAttention(
        full_attention, draft_block=False
    )

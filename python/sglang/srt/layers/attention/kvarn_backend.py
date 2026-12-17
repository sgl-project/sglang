# SPDX-License-Identifier: Apache-2.0
"""KVarN attention for direct-indexed full attention layers."""

import logging
from copy import copy

import torch

from sglang.kernels.ops.attention.kvarn import kvarn_attention
from sglang.kernels.ops.attention.kvarn.hadamard import build_hadamard
from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kvarn_pool import KVarNPool


class KVarNAttnBackend(AttentionBackend):
    needs_cpu_seq_lens = False

    def __init__(self, runner):
        self.token_to_kv_pool = root = runner.token_to_kv_pool
        self.pool = pool = getattr(root, "full_kv_pool", root)
        if not isinstance(pool, KVarNPool):
            raise ValueError("KVarN requires static KVarN storage for full attention")
        self.mapping = getattr(root, "full_attention_layer_id_mapping", None)
        self.req_to_token_pool = runner.req_to_token_pool
        self.table = self.req_to_token_pool.req_to_token
        pool.req_to_token = self.table
        self.draft_step = -1
        layout = pool.layout
        if self.table.shape[0] > layout.requests + 1:
            raise ValueError("KVarN request table exceeds the reserved tail rows")
        d = layout.dim
        n = max(layout.chunk, layout.requests)
        before = torch.cuda.memory_allocated(pool.device)
        self.counts = None
        if envs.SGLANG_KVARN_COUNT.get():
            self.counts = pool.kvarn_counts = torch.zeros(
                2, device=pool.device, dtype=torch.int64
            )
        self.rotation = build_hadamard(d, torch.device("cpu")).to(
            device=pool.device, dtype=torch.float16
        )
        self.workspace = tuple(
            torch.empty((n, h, d), device=pool.device, dtype=torch.float16)
            for h in (
                layout.queries,
                layout.heads,
                layout.heads,
                layout.queries,
            )
        ) + (
            # The PR rotates and caches in FP16, even for a BF16 model.
            torch.empty((n, layout.queries, d), device=pool.device, dtype=pool.dtype),
            torch.empty(
                (layout.requests, layout.queries, layout.splits, d + 2),
                device=pool.device,
                dtype=torch.float32,
            ),
        )
        if (
            self.rotation.nbytes + sum(t.nbytes for t in self.workspace)
            != layout.workspace_bytes
        ):
            raise RuntimeError("KVarN scratch differs from the reserved workspace")

        allocated = (
            pool.allocated_bytes + torch.cuda.memory_allocated(pool.device) - before
        )
        if allocated > pool.planned_bytes:
            raise RuntimeError("KVarN cache and scratch exceeded the allocation budget")
        logging.getLogger(__name__).info(
            "KVarN cache and scratch allocated %d of %d bytes",
            allocated,
            pool.planned_bytes,
        )

        sm_count = torch.cuda.get_device_properties(pool.device).multi_processor_count
        self.sm_count = sm_count
        self.plans = {layout.splits: (layout.splits, 4), 1: (1, 4)}
        if envs.SGLANG_KVARN_WARMUP.get():
            from sglang.kernels.ops.attention.kvarn.warmup import warmup

            with torch.cuda.device(pool.device):
                self.plans.update(
                    warmup(
                        pool,
                        self.table,
                        self.rotation,
                        self.workspace,
                        self.counts,
                        sm_count,
                        envs.SGLANG_KVARN_AUTOTUNE.get(),
                    )
                )
        logging.getLogger(__name__).info(
            "KVarN decode plans (splits, warps) %s, split batch limit %d",
            self.plans,
            sm_count // layout.heads if layout.adaptive else layout.requests,
        )

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        if max_bs > self.pool.layout.requests:
            raise ValueError("Limit decode graph batch sizes to --max-running-requests")

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
        # Capture uses the runner's stable device inputs directly. No duplicate
        # sequence arrays, CPU block lists or replay-time pointer updates.
        if in_capture and not (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            raise ValueError(
                "KVarN captures decode, target verify and draft extend only."
            )

    def forward_decode(
        self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs
    ):
        return self._run(q, k, v, layer, forward_batch, save_kv_cache, True, kwargs)

    def forward_extend(
        self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs
    ):
        return self._run(q, k, v, layer, forward_batch, save_kv_cache, False, kwargs)

    def _run(self, q, k, v, layer, fb, save, decode, extra):
        if (
            not save
            or k is None
            or v is None
            or layer.attn_type != AttentionType.DECODER
            or layer.is_cross_attention
            or layer.sliding_window_size > 0
            or layer.logit_cap
            or extra.get("sinks") is not None
        ):
            raise ValueError(
                "KVarN supports standard causal full attention with KV writes only"
            )
        idx = (
            self.mapping[layer.layer_id]
            if self.mapping is not None
            else layer.layer_id - self.pool.start_layer
        )
        keys = tuple(t[idx] for t in self.pool.keys)
        values = tuple(t[idx] for t in self.pool.values)
        mode = getattr(fb, "forward_mode", None)
        verify = mode is not None and mode.is_target_verify()
        extend = mode is not None and mode.is_draft_extend_v2()
        if verify or extend or self.draft_step >= 0:
            if getattr(fb, "ragged_verify_layout", None) is not None:
                raise ValueError("KVarN requires a uniform verification window")
            bs = fb.req_pool_indices.numel()
            width = (
                self.pool.layout.verify_width
                if self.draft_step >= 0
                else q.shape[0] // bs
            )
            if (
                not 0 < width <= self.pool.layout.verify_width
                or self.draft_step >= width
                or q.shape[0] != (bs if self.draft_step >= 0 else bs * width)
            ):
                raise ValueError("Invalid KVarN speculation window")
            return kvarn_attention(
                q,
                k,
                v,
                keys,
                values,
                self.table,
                fb.req_pool_indices,
                (fb.seq_lens - width).clamp_min(0) if extend else fb.seq_lens,
                None,
                None,
                fb.out_cache_loc,
                self.rotation,
                self.workspace,
                layer.scaling,
                self.pool.sink_directory[idx],
                self.counts,
                candidates=(self.pool.candidates[0, idx], self.pool.candidates[1, idx]),
                verify_width=width,
                draft_step=self.draft_step,
                accepted=fb.spec_info.num_accept_tokens if extend else None,
            )
        if not decode and (fb.extend_start_loc is None or fb.extend_seq_lens is None):
            raise ValueError(
                "KVarN extend requires ragged sequence offsets and lengths"
            )
        return kvarn_attention(
            q,
            k,
            v,
            keys,
            values,
            self.table,
            fb.req_pool_indices,
            fb.seq_lens,
            None if decode else fb.extend_start_loc,
            None if decode else fb.extend_seq_lens,
            fb.out_cache_loc,
            self.rotation,
            self.workspace,
            layer.scaling,
            self.pool.sink_directory[idx],
            self.counts,
            decode_plan=self.plans[
                self.pool.layout.decode_splits(
                    fb.req_pool_indices.numel(), self.sm_count
                )
            ]
            if decode
            else None,
        )


class KVarNMultiStepDraftBackend:
    """Step views share one pool and workspace. Only draft extend commits."""

    needs_cpu_seq_lens = False

    def __init__(self, backend, topk, steps):
        if topk != 1:
            raise ValueError("KVarN draft requires a linear chain (topk=1)")
        self.backend = backend
        self.attn_backends = []
        for step in range(steps - 1):
            child = copy(backend)
            child.draft_step = step
            self.attn_backends.append(child)

    def init_forward_metadata(self, forward_batch):
        pass

    def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
        pass

    def init_forward_metadata_in_graph(self, forward_batch):
        pass

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        self.backend.init_cuda_graph_state(max_bs, max_num_tokens)

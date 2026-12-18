"""Attention backend for ``--kv-cache-dtype nvfp4`` on Hopper (SM90).

The KV cache is the page-major NVFP4 pool (``SM90NVFP4TokenToKVPool``, 64-token pages, 144 bytes per token and KV
head). Per layer:

- store: the pool quantizes the new K / V into the page layout (CUDA writer, bit-exact with the NVFP4 reference);
- decode: ``sglang.kernels.ops.attention.sm90_nvfp4_paged_decode`` reads the 4-bit pages directly (TMA producer warp,
  in-register decode, wgmma), with split-KV for small batches;
- prefill without a cached prefix: FlashAttention-3 varlen over the fresh bf16 K / V;
- prefill over a cached prefix (radix-cache hit, chunked-prefill continuation): the prefix rows are gathered back to
  bf16 from the pages, joined with the fresh chunk, and attended in one FlashAttention-3 varlen call.

Limits (as the hpc_ops backend): SM90, page size 64, head_dim 128, 1 to 8 query heads per KV head, no sliding window,
no logit cap, no speculative decoding.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.attention.sm90_nvfp4_decode import (
    kernel_group,
    sm90_nvfp4_paged_decode,
)
from sglang.kernels.ops.attention.trtllm_mha_graph_metadata import (
    update_trtllm_mha_graph_metadata,
)
from sglang.kernels.ops.attention.trtllm_mha_page_table import (
    build_trtllm_mha_page_table,
)
from sglang.kernels.ops.kvcache.sm90_nvfp4_pages import gather_pages
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.memory_pool import KVWriteLoc

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner


logger = logging.getLogger(__name__)


def _has_key_bias(model) -> bool:
    """Whether the first attention layer's key projection (k_proj or fused qkv_proj) has a bias."""
    if model is None:
        return False
    for name, module in model.named_modules():
        if name.endswith((".qkv_proj", ".k_proj")):
            return getattr(module, "bias", None) is not None
    return False


PAGE_SIZE = 64
HEAD_DIM = 128


class _Metadata:
    __slots__ = (
        "seq_lens",
        "page_table",
        "cu_seqlens_k",
        # extend only
        "num_extend",
        "cu_seqlens_q",
        "max_seqlen_q",
        "ctx_cu_seqlens",
        "max_ctx_len",
        "num_ctx_tokens",
        "prefix_slots",
        "prefix_rows",
        "extend_rows",
    )

    def __init__(self, seq_lens=None, page_table=None, cu_seqlens_k=None):
        self.seq_lens = seq_lens
        self.page_table = page_table
        self.cu_seqlens_k = cu_seqlens_k
        self.prefix_slots = None


def _cumsum0(xs: torch.Tensor) -> torch.Tensor:
    return torch.cat([xs.new_zeros(1), torch.cumsum(xs, 0)])


class SM90NVFP4AttnBackend(AttentionBackend):
    needs_cpu_seq_lens: bool = False

    def __init__(self, model_runner: ModelRunner):
        super().__init__()
        from sglang.srt.runtime_context import get_parallel

        if torch.cuda.get_device_capability()[0] != 9:
            raise ValueError("sm90_nvfp4 backend requires an SM90 (Hopper) GPU")
        if model_runner.page_size != PAGE_SIZE:
            raise ValueError(
                f"sm90_nvfp4 backend requires --page-size {PAGE_SIZE}, got {model_runner.page_size}"
            )
        cfg = model_runner.model_config
        tp = get_parallel().attn_tp_size
        self.num_qo_heads = cfg.num_attention_heads // tp
        self.num_kv_heads = cfg.get_num_kv_heads(tp)
        if cfg.head_dim != HEAD_DIM or self.num_qo_heads % self.num_kv_heads:
            raise ValueError(
                f"sm90_nvfp4 backend: head_dim 128 and a whole number of query heads per KV head, got "
                f"head_dim {cfg.head_dim}, {self.num_qo_heads} / {self.num_kv_heads} heads"
            )
        kernel_group(self.num_qo_heads // self.num_kv_heads)  # raises outside 1..8
        if model_runner.sliding_window_size is not None:
            raise ValueError(
                "sm90_nvfp4 backend does not support sliding-window attention"
            )
        self.sm_scale = cfg.head_dim**-0.5
        self.device = model_runner.device
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.max_num_pages = (
            model_runner.req_to_token_pool.row_width + PAGE_SIZE - 1
        ) // PAGE_SIZE
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        k_mean_path = model_runner.server_args.kv_cache_k_mean_path
        if k_mean_path is not None:
            self.token_to_kv_pool.set_k_mean(
                self._local_k_mean(k_mean_path, cfg, get_parallel())
            )
        elif _has_key_bias(getattr(model_runner, "model", None)):
            logger.warning(
                "NVFP4 KV cache on SM90 without --kv-cache-k-mean-path, on a model whose "
                "key projection has a bias (e.g. the Qwen2 / Qwen2.5 family). Such keys "
                "carry a large per-channel offset, and 4-bit keys can lose most of the "
                "accuracy (GSM8K 83.6%% -> 2.4%% on Qwen2-7B-Instruct). Compute a mean with "
                "python -m sglang.srt.layers.quantization.kv_cache_k_mean."
            )
        self.graph_metadata: dict = {}
        self.forward_metadata: Optional[_Metadata] = None

    def _local_k_mean(self, path: str, cfg, parallel) -> list:
        """This rank's KV heads of the static K mean for the pool's layers (``--kv-cache-k-mean-path``)."""
        from sglang.srt.layers.quantization.kv_cache_k_mean import (
            load_k_mean,
            local_heads,
        )

        means = load_k_mean(
            path, cfg.num_hidden_layers, cfg.get_total_num_kv_heads(), HEAD_DIM
        )
        pool = self.token_to_kv_pool
        return [
            local_heads(
                means[pool.start_layer + i],
                parallel.attn_tp_rank,
                parallel.attn_tp_size,
                self.num_kv_heads,
            ).to(self.device)
            for i in range(pool.layer_num)
        ]

    # ---- metadata

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        bs = forward_batch.batch_size
        seq_lens = forward_batch.seq_lens.to(torch.int32)
        page_table = torch.empty(
            (bs, self.max_num_pages), dtype=torch.int32, device=seq_lens.device
        )
        build_trtllm_mha_page_table(
            req_to_token=self.req_to_token,
            req_pool_indices=forward_batch.req_pool_indices,
            cache_seqlens=seq_lens,
            page_table=page_table,
            page_size=PAGE_SIZE,
        )
        m = _Metadata(seq_lens, page_table)
        if not forward_batch.forward_mode.is_decode_or_idle():
            self._init_extend_metadata(m, forward_batch)
        self.forward_metadata = m

    def _init_extend_metadata(self, m: _Metadata, forward_batch: ForwardBatch):
        """Per-batch prefill indices, built once and reused by every layer: the context of request i is
        [its cached prefix rows, gathered from the pages | its new rows]."""
        dev = forward_batch.seq_lens.device
        ext = torch.tensor(forward_batch.extend_seq_lens_cpu, dtype=torch.int64)
        pre = torch.tensor(forward_batch.extend_prefix_lens_cpu, dtype=torch.int64)
        m.num_extend = int(ext.sum())
        m.max_seqlen_q = int(ext.max())
        m.cu_seqlens_q = _cumsum0(ext).to(torch.int32).to(dev, non_blocking=True)
        num_prefix = int(pre.sum())
        if num_prefix == 0:
            return
        ctx = pre + ext
        cu_ctx = _cumsum0(ctx)
        m.max_ctx_len = int(ctx.max())
        m.num_ctx_tokens = int(cu_ctx[-1])
        m.ctx_cu_seqlens = cu_ctx.to(torch.int32).to(dev, non_blocking=True)
        req = torch.arange(len(ext))
        req_p = torch.repeat_interleave(req, pre, output_size=num_prefix)
        pos_p = torch.arange(num_prefix) - _cumsum0(pre)[req_p]
        req_e = torch.repeat_interleave(req, ext, output_size=m.num_extend)
        pos_e = torch.arange(m.num_extend) - _cumsum0(ext)[req_e]
        host = torch.stack([req_p, pos_p, cu_ctx[req_p] + pos_p]).to(
            dev, non_blocking=True
        )
        m.extend_rows = (cu_ctx[req_e] + pre[req_e] + pos_e).to(dev, non_blocking=True)
        rows = forward_batch.req_pool_indices[host[0]]
        m.prefix_slots = self.req_to_token[rows, host[1]]
        m.prefix_rows = host[2]

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        self.graph_metadata = {
            "seq_lens": torch.zeros(max_bs, dtype=torch.int32, device=self.device),
            "cu_seqlens_k": torch.zeros(
                max_bs + 1, dtype=torch.int32, device=self.device
            ),
            "page_table": torch.zeros(
                max_bs, self.max_num_pages, dtype=torch.int32, device=self.device
            ),
        }

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ):
        bs = forward_batch.batch_size
        if not forward_batch.forward_mode.is_decode_or_idle():
            raise NotImplementedError("sm90_nvfp4 backend: CUDA graphs for decode only")
        if in_capture:
            g = self.graph_metadata
            self.graph_metadata[bs] = _Metadata(
                g["seq_lens"][:bs], g["page_table"][:bs, :], g["cu_seqlens_k"][: bs + 1]
            )
        self.forward_metadata = self.graph_metadata[bs]

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        bs = forward_batch.batch_size
        m = self.graph_metadata[bs]
        update_trtllm_mha_graph_metadata(
            req_pool_indices=forward_batch.req_pool_indices[:bs],
            seq_lens=forward_batch.seq_lens[:bs],
            req_to_token=self.req_to_token,
            cache_seqlens=m.seq_lens,
            cu_seqlens_k=m.cu_seqlens_k,
            page_table=m.page_table,
            bs=bs,
            seqlen_offset=0,
            max_seq_pages=self.max_num_pages,
            page_size=PAGE_SIZE,
        )
        self.forward_metadata = m

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        return 1

    # ---- forward

    def _check_layer(self, layer: RadixAttention, sinks=None):
        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            raise ValueError(
                "sm90_nvfp4 backend does not support sliding-window attention"
            )
        if layer.logit_cap > 0:
            raise ValueError("sm90_nvfp4 backend does not support logit capping")
        if sinks is not None:
            raise ValueError("sm90_nvfp4 backend does not support attention sinks")
        if layer.attn_type != AttentionType.DECODER:
            raise ValueError(
                f"sm90_nvfp4 backend supports causal decoder attention only, got {layer.attn_type.value}"
            )

    def _store(self, layer, forward_batch, k, v, save_kv_cache):
        if save_kv_cache and k is not None:
            self.kv_layers.layer(layer.layer_id).store(
                layer,
                KVWriteLoc(forward_batch.out_cache_loc),
                k,
                v,
                layer.k_scale,
                layer.v_scale,
            )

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
        self._check_layer(layer, kwargs.get("sinks"))
        q = q.view(-1, self.num_qo_heads, HEAD_DIM)
        self._store(layer, forward_batch, k, v, save_kv_cache)
        m = self.forward_metadata
        pool = self.token_to_kv_pool
        k_scale, v_scale = pool.get_global_scales(layer.layer_id)
        out_dtype = q.dtype
        if q.dtype != torch.bfloat16:
            q = q.to(torch.bfloat16)
        out = sm90_nvfp4_paged_decode(
            q,
            pool.get_pages(layer.layer_id),
            m.page_table,
            m.seq_lens,
            sm_scale=layer.scaling,
            k_scale=k_scale,
            v_scale=v_scale,
        )
        return out.to(out_dtype).view(-1, self.num_qo_heads * HEAD_DIM)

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
        from sglang.kernels.ops.attention.flash_attention_v3 import (
            flash_attn_varlen_func,
        )

        self._check_layer(layer, kwargs.get("sinks"))
        if k is None or v is None:
            raise NotImplementedError("sm90_nvfp4 backend: extend without fresh K / V")
        hq, hk = self.num_qo_heads, self.num_kv_heads
        q = q.view(-1, hq, HEAD_DIM)
        k = k.view(-1, hk, HEAD_DIM)
        v = v.view(-1, hk, HEAD_DIM)
        self._store(layer, forward_batch, k, v, save_kv_cache)
        m = self.forward_metadata
        n = m.num_extend
        out_dtype = q.dtype
        qn, kn, vn = (x[:n].to(torch.bfloat16) for x in (q, k, v))
        kw = dict(softmax_scale=layer.scaling, causal=True)
        if (
            m.prefix_slots is None
        ):  # no cached prefix: the new K / V are the whole context
            out = flash_attn_varlen_func(
                q=qn,
                k=kn,
                v=vn,
                cu_seqlens_q=m.cu_seqlens_q,
                cu_seqlens_k=m.cu_seqlens_q,
                max_seqlen_q=m.max_seqlen_q,
                max_seqlen_k=m.max_seqlen_q,
                **kw,
            )
        else:  # context = [cached prefix gathered from the pages | new rows], assembled in place
            pool = self.token_to_kv_pool
            k_scale, v_scale = pool.get_global_scales(layer.layer_id)
            kc = torch.empty(
                (m.num_ctx_tokens, hk, HEAD_DIM), dtype=torch.bfloat16, device=q.device
            )
            vc = torch.empty_like(kc)
            gather_pages(
                pool.get_pages(layer.layer_id),
                m.prefix_slots,
                k_scale,
                v_scale,
                out=(kc, vc),
                out_rows=m.prefix_rows,
            )
            mu = pool.get_k_mean(layer.layer_id)
            if (
                mu is not None
            ):  # the cached prefix holds K - mean; shift the new rows to match (exact for softmax)
                kn = (kn.float() - mu).to(torch.bfloat16)
            kc.index_copy_(0, m.extend_rows, kn)
            vc.index_copy_(0, m.extend_rows, vn)
            out = flash_attn_varlen_func(
                q=qn,
                k=kc,
                v=vc,
                cu_seqlens_q=m.cu_seqlens_q,
                cu_seqlens_k=m.ctx_cu_seqlens,
                max_seqlen_q=m.max_seqlen_q,
                max_seqlen_k=m.max_ctx_len,
                **kw,
            )
        out = out.to(out_dtype)
        if n < q.shape[0]:  # padding rows
            out = torch.cat([out, out.new_zeros(q.shape[0] - n, hq, HEAD_DIM)])
        return out.reshape(q.shape[0], hq * HEAD_DIM)

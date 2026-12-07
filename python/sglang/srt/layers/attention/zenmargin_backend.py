from __future__ import annotations

"""
Attention backend powered by ZenMargin (https://github.com/wrencanfly/ZenMargin): causal attention
whose tensor-core products all run on 4-bit (NVFP4) operands, over a KV cache stored in 4 bits only.

Every key and value is stored as two NVFP4 limbs under one per-head scale (``x1 = NVFP4(x)``,
``x2 = NVFP4(x - x1)``). Attention scores every key with the first limbs and adds the second limbs
only for the 64-key stages whose cheap score is within ``delta`` logits of the row's running
maximum (1% to 5% of stages at 32K to 64K). Keys are centred and Hadamard-rotated inside the
packing kernel.

KV layout. One page is one 64-token stage. The pool is a byte store: ``MHATokenToKVPool`` with
dtype uint8 and head_dim = v_head_dim = 144, i.e. 288 bytes per token and KV head (bf16: 512).
The K half of a page (64 tokens x H x 144 bytes) holds the limb-1 records ``[H, 9216]`` of the
page, the V half the limb-2 records.

New tokens are written in place (``zen_margin.paged.append_kv``): a key is encoded on its own,
and the 16-token value block it joins is re-quantised from the stored tokens plus the new ones, so
no 16-bit copy of any token is kept. Radix-cache matches are page-aligned, so shared prefixes are
always full pages that are never written again.

Quantisation statistics are fixed per layer and KV head (key scale, value scale, key mean) and
come from a calibration file (``SGLANG_ZENMARGIN_CALIB``). Running with
``SGLANG_ZENMARGIN_CALIBRATE=<path>`` computes attention exactly instead and writes that file
from the prompts it sees (prefill only, no prefix cache).

Requirements: NVIDIA SM120 (RTX 50-series / RTX PRO Blackwell), ``--page-size 64``,
head_dim 128, decoding with 4, 6, 7 or 8 query heads per KV head, default softmax scaling,
no sliding window, no logit cap, decoder-only attention. Enable it with
``--attention-backend zenmargin``.
"""

import functools
import importlib.util
import logging
from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.kernels.ops.attention.trtllm_mha_graph_metadata import (
    update_trtllm_mha_graph_metadata,
)
from sglang.srt.arg_groups.model_override_base import attention_backends_of
from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

# Two NVFP4 limb records of 9216 bytes per 64-token stage and KV head.
ZENMARGIN_BYTES_PER_TOKEN_HEAD = 288
_PAGE = 64
_HEAD_DIM = 128
_REC = 9216
_DECODE_GROUPS = (4, 6, 7, 8)


def uses_zenmargin_pool(server_args) -> bool:
    """True when the KV pool holds ZenMargin records. The arg post-process allows the backend only for
    both phases; a mix reaching here would build a pool the other backend misreads, so it is an error."""
    phases = attention_backends_of(server_args)
    if "zenmargin" in phases and phases != ("zenmargin", "zenmargin"):
        raise ValueError(
            f"zenmargin must serve both prefill and decode, got (prefill, decode) = {phases}"
        )
    return phases == ("zenmargin", "zenmargin")


@functools.cache
def has_zen_margin() -> bool:
    return importlib.util.find_spec("zen_margin") is not None


class ZenMarginMetadata(msgspec.Struct):
    """Per-forward-batch metadata of the zenmargin backend."""

    # [bs] int32 keys per request, the new tokens included
    kv_lens: torch.Tensor
    # [bs, max_pages] int32 page ids of each request, in order
    page_table: torch.Tensor
    # [bs] request rows
    req_idx: torch.Tensor
    # upper bound of kv_lens; fixed while a CUDA graph is in use
    max_kv: int
    # [J, 6] int32 write jobs of the new tokens (zen_margin.paged.append_kv), shared by all layers
    jobs: torch.Tensor
    # extend only (host lists): tokens already cached, new tokens, row offsets of each request's queries
    prefix: list = []
    new: list = []
    indptr: list = []


class ZenMarginAttnBackend(AttentionBackend):
    """ZenMargin attention over a two-limb NVFP4 paged KV cache."""

    def __init__(self, model_runner: ModelRunner):
        super().__init__()
        if not has_zen_margin():
            raise ImportError(
                "The zenmargin attention backend requires the `zen_margin` package. "
                "Install it from https://github.com/wrencanfly/ZenMargin"
            )
        import zen_margin.paged as zp

        self._zp = zp
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) != (12, 0):
            raise ValueError(
                "The zenmargin attention backend requires an SM120 GPU (RTX 50-series / "
                f"RTX PRO Blackwell), got sm{major}{minor}."
            )
        self.page_size = model_runner.page_size
        if self.page_size != _PAGE:
            raise ValueError(
                f"The zenmargin attention backend requires --page-size {_PAGE}, got {self.page_size}."
            )
        config = model_runner.model_config
        self.num_q_heads = config.num_attention_heads // get_parallel().tp_size
        self.num_kv_heads = config.get_num_kv_heads(get_parallel().tp_size)
        self.group = self.num_q_heads // self.num_kv_heads
        if config.head_dim != _HEAD_DIM or self.group not in _DECODE_GROUPS:
            raise ValueError(
                f"The zenmargin attention backend requires head_dim == {_HEAD_DIM} and "
                f"num_q_heads // num_kv_heads in {_DECODE_GROUPS}, got head_dim={config.head_dim}, "
                f"num_q_heads={self.num_q_heads}, num_kv_heads={self.num_kv_heads}."
            )

        self.device = model_runner.device
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.delta = envs.SGLANG_ZENMARGIN_DELTA.get()
        self.hadamard = True

        self.calibrate_out = envs.SGLANG_ZENMARGIN_CALIBRATE.get()
        self.scales = {}
        if self.calibrate_out:
            self.calib = {}
            logger.warning(
                f"ZenMargin calibration mode: attention is computed exactly, statistics go to {self.calibrate_out}"
            )
        else:
            path = envs.SGLANG_ZENMARGIN_CALIB.get()
            if not path:
                raise ValueError(
                    "The zenmargin attention backend needs fixed quantisation scales: set "
                    "SGLANG_ZENMARGIN_CALIB=<file> (make one with SGLANG_ZENMARGIN_CALIBRATE=<file>)."
                )
            saved = torch.load(path, map_location="cpu")
            for lid, (gk, gv, mu) in saved["layers"].items():
                self.scales[int(lid)] = (
                    gk.to(self.device).float().contiguous(),
                    gv.to(self.device).float().contiguous(),
                    mu.to(self.device).float().contiguous(),
                )
            logger.info(
                f"ZenMargin scales loaded from {path} ({len(self.scales)} layers)"
            )
        self.forward_metadata = None

    # ------------------------------------------------------------------ metadata
    def init_forward_metadata(self, forward_batch: ForwardBatch):
        mode = forward_batch.forward_mode
        bs = forward_batch.batch_size
        seq_lens = forward_batch.seq_lens_cpu
        if seq_lens is None:
            seq_lens = forward_batch.seq_lens.cpu()
        seq_lens = [int(x) for x in seq_lens.tolist()]
        if mode.is_decode_or_idle():
            new = [1] * bs
            prefix = [s - 1 for s in seq_lens]
        else:
            assert mode.is_extend(), f"zenmargin: unsupported forward mode {mode}"
            new = [int(x) for x in forward_batch.extend_seq_lens_cpu]
            prefix = [int(x) for x in forward_batch.extend_prefix_lens_cpu]
        indptr = [0]
        for n in new:
            indptr.append(indptr[-1] + n)
        max_kv = max(seq_lens) if seq_lens else 1
        max_pages = -(-max_kv // _PAGE)
        req_idx = forward_batch.req_pool_indices
        cols = torch.arange(max_pages, device=self.device) * _PAGE
        page_table = (self.req_to_token[req_idx[:, None], cols[None, :]] // _PAGE).to(
            torch.int32
        )
        kv_lens = forward_batch.seq_lens.to(torch.int32)
        if mode.is_decode_or_idle():
            jobs = self._zp.decode_jobs(kv_lens, page_table)
        else:
            jobs = self._zp.extend_jobs(prefix, new, page_table)
        self.forward_metadata = ZenMarginMetadata(
            kv_lens=kv_lens,
            page_table=page_table,
            req_idx=req_idx,
            max_kv=max_kv,
            jobs=jobs,
            prefix=prefix,
            new=new,
            indptr=indptr,
        )

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        self.max_kv_len = self.req_to_token.shape[1]
        self.max_num_pages = -(-self.max_kv_len // _PAGE)
        self.decode_graph_buffers = {
            "kv_lens": torch.ones(max_bs, dtype=torch.int32, device=self.device),
            "cu_seqlens_k": torch.zeros(
                max_bs + 1, dtype=torch.int32, device=self.device
            ),
            "page_table": torch.zeros(
                max_bs, self.max_num_pages, dtype=torch.int32, device=self.device
            ),
            "jobs": torch.zeros(max_bs, 6, dtype=torch.int32, device=self.device),
        }

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ):
        assert forward_batch.forward_mode.is_decode_or_idle(), (
            f"zenmargin: CUDA graphs cover decode only, got {forward_batch.forward_mode}"
        )
        bs = forward_batch.batch_size
        buf = self.decode_graph_buffers
        # the split count of the decode kernel follows max_kv, so it is fixed for the graph
        self.forward_metadata = ZenMarginMetadata(
            kv_lens=buf["kv_lens"][:bs],
            page_table=buf["page_table"][:bs],
            req_idx=forward_batch.req_pool_indices[:bs],
            max_kv=self.max_kv_len,
            jobs=buf["jobs"][:bs],
        )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        bs = forward_batch.batch_size
        md = self.forward_metadata
        update_trtllm_mha_graph_metadata(
            req_pool_indices=forward_batch.req_pool_indices[:bs],
            seq_lens=forward_batch.seq_lens[:bs],
            req_to_token=self.req_to_token,
            cache_seqlens=md.kv_lens,
            cu_seqlens_k=self.decode_graph_buffers["cu_seqlens_k"][: bs + 1],
            page_table=md.page_table,
            bs=bs,
            seqlen_offset=0,
            max_seq_pages=self.max_num_pages,
            page_size=_PAGE,
        )
        md.req_idx = forward_batch.req_pool_indices[:bs]
        md.jobs.copy_(self._zp.decode_jobs(md.kv_lens, md.page_table))

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    # ------------------------------------------------------------------ helpers
    def _check_layer(self, layer: RadixAttention):
        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            raise ValueError(
                "The zenmargin attention backend does not support sliding window."
            )
        if layer.logit_cap > 0:
            raise ValueError(
                "The zenmargin attention backend does not support logit cap."
            )

    def _records(self, layer_id: int):
        k_buf, v_buf = self.token_to_kv_pool.get_kv_buffer(layer_id)
        H = self.num_kv_heads
        return k_buf.view(-1, H, _REC), v_buf.view(-1, H, _REC)

    def _store(self, layer: RadixAttention, k: torch.Tensor, v: torch.Tensor):
        gk, gv, mu = self.scales[layer.layer_id]
        rec1, rec2 = self._records(layer.layer_id)
        H = self.num_kv_heads
        self._zp.append_kv(
            k.view(-1, H, _HEAD_DIM),
            v.view(-1, H, _HEAD_DIM),
            self.forward_metadata.jobs,
            rec1,
            rec2,
            gk,
            gv,
            mu,
            hadamard=self.hadamard,
        )

    # ------------------------------------------------------------------ calibration
    def _calibrate_extend(self, q, k, v, layer: RadixAttention):
        md = self.forward_metadata
        H, G = self.num_kv_heads, self.group
        k = k.view(-1, H, _HEAD_DIM)
        v = v.view(-1, H, _HEAD_DIM)
        q = q.view(-1, H * G, _HEAD_DIM)
        out = torch.empty_like(q)
        for b in range(len(md.new)):
            s, e = md.indptr[b], md.indptr[b + 1]
            if e == s:
                continue
            assert md.prefix[b] == 0, (
                "calibration mode needs whole prompts (--disable-radix-cache, no chunking)"
            )
            kk, vv = (
                k[s:e].transpose(0, 1).contiguous(),
                v[s:e].transpose(0, 1).contiguous(),
            )
            if e - s >= 1024:
                gk, gv, mu = self._zp.calibrate(kk, vv, hadamard=self.hadamard)
                cur = self.calib.get(layer.layer_id)
                if cur is None:
                    self.calib[layer.layer_id] = [gk, gv, mu, 1]
                else:
                    cur[0] = torch.maximum(cur[0], gk)
                    cur[1] = torch.maximum(cur[1], gv)
                    cur[2] = cur[2] + mu
                    cur[3] += 1
            o = torch.nn.functional.scaled_dot_product_attention(
                q[s:e].transpose(0, 1).unsqueeze(0),
                kk.unsqueeze(0),
                vv.unsqueeze(0),
                is_causal=True,
                scale=layer.scaling,
                enable_gqa=True,
            )
            out[s:e] = o[0].transpose(0, 1)
        if layer.layer_id == max(self.calib.keys(), default=-1):
            headroom = envs.SGLANG_ZENMARGIN_HEADROOM.get()
            layers = {
                lid: (gk.cpu() * headroom, gv.cpu() * headroom, (mu / n).cpu())
                for lid, (gk, gv, mu, n) in self.calib.items()
            }
            n_prompts = min(c[3] for c in self.calib.values())
            torch.save(
                {
                    "layers": layers,
                    "headroom": headroom,
                    "prompts": n_prompts,
                    "hadamard": self.hadamard,
                },
                self.calibrate_out,
            )
        return out.view(-1, H * G * _HEAD_DIM)

    # ------------------------------------------------------------------ forward
    def forward_extend(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        **kwargs,
    ):
        self._check_layer(layer)
        if self.calibrate_out:
            return self._calibrate_extend(q, k, v, layer)
        if save_kv_cache and k is not None:
            self._store(layer, k, v)
        md = self.forward_metadata
        gk, gv, _ = self.scales[layer.layer_id]
        rec1, rec2 = self._records(layer.layer_id)
        o = self._zp.prefill_paged(
            q.view(-1, self.num_q_heads, _HEAD_DIM),
            md.indptr,
            md.prefix,
            md.page_table,
            rec1,
            rec2,
            gk,
            gv,
            sm_scale=layer.scaling,
            delta=self.delta,
            hadamard=self.hadamard,
        )
        return o.view(-1, self.num_q_heads * _HEAD_DIM)

    def forward_decode(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        **kwargs,
    ):
        self._check_layer(layer)
        if self.calibrate_out:
            return torch.zeros_like(q).view(-1, self.num_q_heads * _HEAD_DIM)
        if save_kv_cache and k is not None:
            self._store(layer, k, v)
        md = self.forward_metadata
        gk, gv, _ = self.scales[layer.layer_id]
        rec1, rec2 = self._records(layer.layer_id)
        o = self._zp.decode_paged(
            q.view(-1, self.num_q_heads, _HEAD_DIM).contiguous(),
            md.kv_lens,
            md.page_table,
            md.max_kv,
            rec1,
            rec2,
            gk,
            gv,
            sm_scale=layer.scaling,
            delta=self.delta,
            hadamard=self.hadamard,
        )
        return o.view(-1, self.num_q_heads * _HEAD_DIM)

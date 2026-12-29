"""Marshals production tensors into the four fused kernels' ABIs and owns the
workspace.  Output matches aiter.dsa_topk_transform exactly: int32
physical page_size=1 slots, -1 padded, cache byte-compatible."""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader

logger = logging.getLogger(__name__)

_WARNED_TOO_NARROW = False
_WARNED_NO_WORKSPACE = False

# Kernel-source constraints. Every one of these is enforced by a RuntimeCheck or a
# compile-time constant in csrc/, not by taste:
HEAD_DIM = 128  # qk_rope_hadamard_quant.cuh / paged_mqa_logits.cuh
ROPE_DIM = 64  # qk_rope_hadamard_quant.cuh
N_HEADS = 32  # validated shape (grid.y of the qk kernel, MFMA n of the logits kernel)
INDEX_TOPK = 2048  # topk_transform.cuh: constexpr TOPK = 2048u
PAGE_SIZE = 64  # paged_mqa_logits.cuh: PAGE_TOK
CACHE_TOK_STRIDE = 132  # paged_mqa_logits.cuh: TOK_STRIDE (128 K bytes + 4 scale)
Q_LORA_RANK = 2048  # dual_gemv_bf16.cuh: Kq
HIDDEN_SIZE = 6144  # dual_gemv_bf16.cuh: Kk
QUANT_BLOCK = 128  # qk_rope_hadamard_quant.cuh: quant block == HEAD_DIM
MAX_ROWS = 48  # bs 8 x num_draft_tokens 6; dual_gemv_bf16.cuh kMaxRows matches it


def supported_hardware() -> bool:
    """Whether this device is one the kernels target, before asking whether the
    shape fits or whether they build. They are raw gfx950: MFMA, wave64 DPP and
    an e4m3fn fp8 cache throughout."""
    hip = current_arch().hip
    return hip is not None and hip.gcn_arch == "gfx950"


def model_shape_supported(
    *,
    head_dim: int,
    rope_head_dim: int,
    n_heads: int,
    index_topk: int,
    q_lora_rank: int,
    hidden_size: int,
    quant_block: int,
    scale_fmt: Optional[str],
    is_neox_style: bool,
    k_norm,
    num_init_tokens: int,
    num_local_tokens: int,
) -> bool:
    """Static (per-model) half of the gate. Evaluated once in ``Indexer.__init__``."""
    from sglang.srt.layers.layernorm import LayerNorm

    return (
        supported_hardware()
        and head_dim == HEAD_DIM
        and rope_head_dim == ROPE_DIM
        and n_heads == N_HEADS
        and index_topk == INDEX_TOPK
        and q_lora_rank == Q_LORA_RANK
        and hidden_size == HIDDEN_SIZE
        and quant_block == QUANT_BLOCK
        and scale_fmt == "ue8m0"
        # GLM-5.2 sets indexer_rope_interleave=True -> is_neox_style False, which
        # is what the qk kernel's interleaved rope implements.
        and not is_neox_style
        # The kernel does a LayerNorm with weight AND bias; RMSNorm has no bias
        # and different math (index_k_norm_type == "rms").
        and isinstance(k_norm, LayerNorm)
        # _mask_init_and_local_tokens must be a no-op: the fused pipeline has no
        # place to inject the +inf streaming-attention mask between B and C.
        and num_init_tokens == 0
        and num_local_tokens == 0
    )


class _Workspace:
    """Persistent buffers, allocated once outside any capture at the maximum size
    the process can ask for, so a captured graph never records a graph-private
    pointer and no later call can force a reallocation."""

    def __init__(self, *, device, max_cols: int, fp8_dtype):
        rows = MAX_ROWS
        cap = max(INDEX_TOPK, max_cols)
        gh_stride = loader.modules()[3].hist_stride()
        self.max_cols = max_cols
        self.logits = torch.empty((rows, max_cols), dtype=torch.float32, device=device)
        self.q_fp8 = torch.empty(
            (rows, N_HEADS, HEAD_DIM), dtype=fp8_dtype, device=device
        )
        self.head_gate = torch.empty(
            (rows, N_HEADS), dtype=torch.float32, device=device
        )
        self.q_proj = torch.empty(
            (rows, N_HEADS * HEAD_DIM), dtype=torch.bfloat16, device=device
        )
        self.kw = torch.empty(
            (rows, HEAD_DIM + N_HEADS), dtype=torch.bfloat16, device=device
        )
        self.ghist = torch.zeros((rows, gh_stride), dtype=torch.int32, device=device)
        self.cursor = torch.zeros((rows, 32), dtype=torch.int32, device=device)
        self.cand_idx = torch.empty((rows, cap), dtype=torch.int32, device=device)
        self.cand_val = torch.empty((rows, cap), dtype=torch.float32, device=device)
        # Row-expanded page table: metadata is per request, the kernels index
        # per row. Flat so a narrower width still views contiguously.
        self.page_table = torch.empty(
            (rows * (max_cols // PAGE_SIZE),), dtype=torch.int32, device=device
        )


# One workspace per (device, fp8 dtype), shared by all layers: the buffers are
# scratch, so per-layer copies would multiply the footprint by 79.
_WORKSPACES: Dict[Tuple[int, torch.dtype], _Workspace] = {}


def _workspace_key(device, fp8_dtype) -> Tuple[int, torch.dtype]:
    index = device.index if isinstance(device, torch.device) else device
    if index is None:
        index = torch.cuda.current_device()
    return (int(index), fp8_dtype)


def prealloc_workspace(*, device, max_cols: int, fp8_dtype) -> bool:
    """Create the shared workspace before the server sizes its memory pools, which
    divide whatever mem_get_info reports at that moment.  Idempotent; returns
    False if one exists."""
    key = _workspace_key(device, fp8_dtype)
    if key in _WORKSPACES:
        return False
    _WORKSPACES[key] = _Workspace(device=device, max_cols=max_cols, fp8_dtype=fp8_dtype)
    logger.info(
        "gfx950 fused DSA indexer: workspace preallocated (max_cols=%d, "
        "%.0f MiB) before pool sizing",
        max_cols,
        sum(
            t.numel() * t.element_size()
            for t in vars(_WORKSPACES[key]).values()
            if isinstance(t, torch.Tensor)
        )
        / (1 << 20),
    )
    return True


class Gfx950FusedIndexer:
    """Per-``Indexer`` state: merged weights, fp32 norm params, 2-D rope cache."""

    def __init__(self, indexer):
        self.indexer = indexer
        self.workspace: Optional[_Workspace] = None
        self._const = None
        # softmax_scale * n_heads**-0.5, folded exactly as _get_logits_head_gate
        # does (weights * n_heads**-0.5, then * q_scale * softmax_scale).
        self.weights_scale = float(indexer.n_heads) ** -0.5 * indexer.softmax_scale

    # -- setup-time derived constants (weights are frozen after load) ---------
    #
    # Derived lazily on purpose: this object is built in Indexer.__init__, which
    # runs before load_weights, so nothing here can be hoisted into __init__.
    # The first decode is after both weight load and the pre-capture warmup, so
    # the torch.cat below is never recorded into a CUDA graph.
    #
    # Known limitation: norm_w / norm_b, and on the bf16 path w_kw, are copies
    # taken once. An in-place weight update afterwards (RL weight sync writes
    # through param.data.copy_, keeping the same storage) is not observed here.
    # On the bf16 path w_q_b is a view and does track it, so a reload would
    # leave the two halves of the same GEMV on different weights; on the
    # block-FP8 path node 1 calls the live layers and only the norm is stale.
    # Indexer declares this through _derived_weight_cache_error, so online
    # weight updates are rejected rather than served stale.
    def _constants(self, need_rope_cache: bool = True):
        if self._const is None:
            ix = self.indexer
            if ix.wq_b.weight.dtype == ix.wk.weight.dtype == torch.bfloat16:
                # L1: [wk ; weights_proj] -> one [160, 6144] bf16 weight. A pure
                # weight-loader style merge: both are ReplicatedLinear over the
                # same x, so one 6144->160 GEMM is arithmetically the two GEMMs.
                w_kw = torch.cat(
                    [ix.wk.weight.detach(), ix.weights_proj.weight.detach()], dim=0
                ).contiguous()
                assert w_kw.dtype == torch.bfloat16, w_kw.dtype
                w_q_b = ix.wq_b.weight.detach()
                assert w_q_b.is_contiguous()
            else:
                # Block-FP8 wq_b / wk (GLM-5.3): node 1 runs the layers' own
                # GEMMs, the same ones the standard path runs.
                w_q_b = w_kw = None

            norm_w = ix.k_norm.weight.detach().float().contiguous()
            norm_b = ix.k_norm.bias.detach().float().contiguous()

            # MRoPE passes per-token rows to run() instead of the 2-D cache.
            cos2d, sin2d = (
                _rope_2d(ix.rotary_emb, ROPE_DIM) if need_rope_cache else (None, None)
            )
            self._const = (w_q_b, w_kw, norm_w, norm_b, cos2d, sin2d)
        return self._const

    def ensure_workspace(self, *, device, max_cols: int, fp8_dtype) -> bool:
        """Bind the preallocated workspace; False if there is none or it is narrower
        than this call's page table. Never allocates: Indexer.__init__ owns that."""
        ws = _WORKSPACES.get(_workspace_key(device, fp8_dtype))
        if ws is None:
            # Say so once, for the same reason as the width refusal below.
            global _WARNED_NO_WORKSPACE
            if not _WARNED_NO_WORKSPACE:
                _WARNED_NO_WORKSPACE = True
                logger.warning(
                    "gfx950 fused DSA indexer: no workspace was preallocated, so "
                    "the standard indexer runs instead."
                )
            return False
        self.workspace = ws
        if max_cols > ws.max_cols:
            # Say so once. This refusal turns the whole feature off for the
            # rest of the run while every other log line still reports it as
            # enabled, so an A/B against it silently measures two identical arms.
            global _WARNED_TOO_NARROW
            if not _WARNED_TOO_NARROW:
                _WARNED_TOO_NARROW = True
                logger.warning(
                    "gfx950 fused DSA indexer: workspace is %d columns wide "
                    "but this call needs %d, so the standard indexer runs "
                    "instead. The workspace must cover the decode graph's "
                    "page-table width.",
                    ws.max_cols,
                    max_cols,
                )
            return False
        return True

    # -- the four launches ---------------------------------------------------
    def run(
        self,
        *,
        x: torch.Tensor | Tuple[torch.Tensor, ...],
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        out_cache_loc: torch.Tensor,
        kv_cache: torch.Tensor,
        kv_cache_read: torch.Tensor,
        seqlens_int32: torch.Tensor,
        row_ends_int32: torch.Tensor,
        page_table_64: torch.Tensor,
        rows: int,
        rope_rows: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``rope_rows``: MRoPE's per-token ``[tokens, 64]`` fp32 ``[cos | sin]``
        table (``positions`` then index its rows) in place of the rope cache."""
        gemv, qk, logits_mod, topk_mod = loader.modules()
        w_q_b, w_kw, norm_w, norm_b, cos2d, sin2d = self._constants(
            need_rope_cache=rope_rows is None
        )
        if rope_rows is not None:
            half = ROPE_DIM // 2
            cos2d, sin2d = rope_rows[:, :half], rope_rows[:, half:]
        ws = self.workspace
        assert ws is not None

        cols = page_table_64.shape[1] * PAGE_SIZE
        q_fp8 = ws.q_fp8[:rows]
        head_gate = ws.head_gate[:rows]
        logits = ws.logits[:rows, :cols]

        # node 1: oq = q_lora @ wq_b.T and ok = x @ [wk ; weights_proj].T.
        if w_q_b is not None:
            # One launch. x may be the (fp8, scale, bf16) tuple; the GEMV takes bf16.
            x_bf16 = x[2] if isinstance(x, tuple) else x
            q_proj = ws.q_proj[:rows]
            kw = ws.kw[:rows]
            gemv.dual_gemv_bf16(q_lora[:rows], w_q_b, q_proj, x_bf16[:rows], w_kw, kw)
            k, weights = kw[:, :HEAD_DIM], kw[:, HEAD_DIM:]
        else:
            # Node 2 reads k and weights through their row stride, so the GEMM
            # outputs go in as they are.
            ix = self.indexer
            q_proj, _ = ix.wq_b(q_lora[:rows])
            k, _ = ix.wk(x)
            weights = ix._project_head_gates(x)
            k, weights = k[:rows], weights[:rows]

        # node 2: k_norm | rope | Hadamard(q,k) | act_quant(q) |
        # indexer_k_quant_and_cache(k) | head gate.  The Hadamard is inline, so
        # the gate checks the standard path applies it too (hadamard_preserved).
        qk.indexer_qk_rope_hadamard_quant_and_cache(
            q_proj.view(rows, N_HEADS, HEAD_DIM),
            q_fp8,
            weights,
            head_gate,
            k,
            kv_cache,
            out_cache_loc,
            norm_w,
            norm_b,
            positions,
            cos2d,
            sin2d,
            float(self.indexer.k_norm.variance_epsilon),
            float(self.weights_scale),
        )

        # Allocated before node 3, not between the two: logits_hist dirties the
        # histogram, and an OOM in between would leave it dirty for every later call.
        out = torch.empty((rows, INDEX_TOPK), dtype=torch.int32, device=logits.device)

        # --- node 3: paged MQA fp8 logits + fine histogram + coarse summary --
        logits_mod.logits_hist(
            q_fp8,
            kv_cache_read,
            head_gate,
            seqlens_int32,
            page_table_64,
            logits,
            ws.ghist[:rows],
            loader.LOGITS_BLOCKS_PER_ROW,
        )

        # --- node 4: top-k(2048) + page transform, fused refinement ---------
        topk_mod.topk_transform(
            logits,
            row_ends_int32,
            page_table_64,
            out,
            ws.ghist[:rows],
            ws.cursor[:rows],
            ws.cand_idx[:rows],
            ws.cand_val[:rows],
            loader.TOPK_G,
            PAGE_SIZE,
        )
        return out


def _rope_2d(rotary_emb, rope_dim: int):
    """cos/sin as 2-D [max_pos, rope_dim // 2] bf16 with unit last stride.  Both
    halves are strided views, so contiguous() copies; the pair is cached on the
    shared rope module rather than copied per layer."""
    half = rope_dim // 2
    cached = getattr(rotary_emb, "_dsa_fused_rope_2d", None)
    if cached is not None and cached[0].shape[1] == half:
        return cached
    cos = getattr(rotary_emb, "cos_cache", None)
    sin = getattr(rotary_emb, "sin_cache", None)
    if cos is None or sin is None:
        cache = rotary_emb.cos_sin_cache
        cos, sin = cache[..., :half], cache[..., half:]
    cos = cos.reshape(cos.shape[0], half).contiguous()
    sin = sin.reshape(sin.shape[0], half).contiguous()
    assert cos.dtype == torch.bfloat16 and sin.dtype == torch.bfloat16, (
        f"gfx950 fused indexer needs a bf16 rope cache, got {cos.dtype}/{sin.dtype}"
    )
    rotary_emb._dsa_fused_rope_2d = (cos, sin)
    return cos, sin

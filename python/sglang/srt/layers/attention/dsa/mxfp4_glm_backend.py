"""GLM-5.3 MXFP4 KV lane of the DSA attention backend.

``DeepseekSparseAttnBackend`` holds one ``GLM53MXFP4AttentionLane`` when its pool stores
``mxfp4_ds_mla`` rows (``dsa_kv_cache_store_mxfp4``), and ``None`` otherwise, so FP8 DSA
never reaches this code.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.runtime_context import get_exec, get_parallel

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

logger = logging.getLogger(__name__)

_GLM53_MXFP4_HEADS = (16, 32)
_GLM53_NOPE_WIDTH = 512
_GLM53_ROPE_WIDTH = 64
_GLM53_KV_ROW_BYTES = 400
_GLM53_TOPK = 2048
_GLM53_PAGE_SIZES = frozenset((1, 64))
_BACKEND = "mxfp4_ds_mla"


def _check_glm53_mxfp4_geometry(
    *,
    kv_cache_dtype: torch.dtype,
    num_q_heads: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    real_page_size: int,
    kv_width: int,
    topk: int,
) -> None:
    """Reject any geometry the MXFP4 kernels do not serve."""
    if kv_cache_dtype != torch.uint8:
        raise RuntimeError(
            f"GLM-5.3 MXFP4 attention requires the uint8 mxfp4_ds_mla pool, got kv_cache_dtype={kv_cache_dtype}."
        )
    if (
        num_q_heads not in _GLM53_MXFP4_HEADS
        or kv_lora_rank != _GLM53_NOPE_WIDTH
        or qk_rope_head_dim != _GLM53_ROPE_WIDTH
        or real_page_size not in _GLM53_PAGE_SIZES
        or kv_width != _GLM53_KV_ROW_BYTES
        or topk != _GLM53_TOPK
    ):
        raise RuntimeError(
            "GLM-5.3 MXFP4 attention supports only [heads=16 or 32, kv_lora_rank=512, "
            "qk_rope_head_dim=64, page_size=1 or 64, kv_width=400, topk=2048]; got "
            f"num_q_heads={num_q_heads}, kv_lora_rank={kv_lora_rank}, "
            f"qk_rope_head_dim={qk_rope_head_dim}, real_page_size={real_page_size}, "
            f"kv_width={kv_width}, topk={topk}."
        )


def _check_indexer_layout(page_size: int) -> None:
    """page_size 64 needs the HIP AITER preshuffle paged-MQA indexer; page_size 1
    uses the legacy flat rows. Checked once here instead of per indexer call."""
    from sglang.srt.layers.attention.dsa.utils import (
        aiter_can_use_preshuffle_paged_mqa,
    )

    if page_size > 1 and not aiter_can_use_preshuffle_paged_mqa():
        raise RuntimeError(
            "GLM-5.3 MXFP4 DSA indexer page_size=64 requires the HIP aiter "
            "preshuffle paged-MQA path"
        )


def _check_serving_geometry(*, num_q_heads: int, is_hip: bool, is_gfx95: bool) -> None:
    """The HIP kernels serve gfx950 at TP4/H16 or TP2/H32 with two-batch overlap off."""
    if not (is_hip and is_gfx95):
        raise ValueError("GLM-5.3 MXFP4 KV attention requires a gfx950 ROCm GPU")
    tp_size = get_parallel().attn_tp_size
    if (tp_size, num_q_heads) not in (
        (4, 16),
        (2, 32),
    ) or get_exec().overlap.enable_two_batch_overlap:
        raise ValueError(
            "GLM-5.3 MXFP4 KV attention requires TP4/H16 or TP2/H32 and "
            "two-batch overlap disabled"
        )


def _check_static(static: torch.Tensor, *, num_rows: int, topk: int, dtype) -> None:
    if (
        topk <= 0
        or num_rows <= 0
        or num_rows > static.shape[0]
        or topk != static.shape[1]
        or static.dtype != dtype
        or not static.is_contiguous()
    ):
        raise RuntimeError(
            f"GLM-5.3 MXFP4 graph workspace must cover [{num_rows}, {topk}] {dtype}; "
            f"got {list(static.shape)} {static.dtype}"
        )


class GLM53MXFP4AttentionLane:
    """MXFP4 attention state of one ``DeepseekSparseAttnBackend``.

    The graph workspaces are allocated by ``init_graph_state`` before capture; every
    batch uses a prefix of them so replays keep the captured addresses.
    """

    def __init__(
        self, backend: DeepseekSparseAttnBackend, *, is_hip: bool, is_gfx95: bool
    ):
        if (
            backend.hisparse_coordinator is not None
            or backend.attn_dcp_size != 1
            or backend.dsa_index_kpool != 1
        ):
            raise RuntimeError(
                "GLM-5.3 MXFP4 requires local, uncompressed DSA slots without HiSparse"
            )
        for impl in (backend.dsa_prefill_impl, backend.dsa_decode_impl):
            if impl != _BACKEND:
                raise RuntimeError(
                    f"The GLM-5.3 MXFP4 pool requires the {_BACKEND} DSA backend; "
                    f"got {impl!r}."
                )
        _check_glm53_mxfp4_geometry(
            kv_cache_dtype=backend.kv_cache_dtype,
            num_q_heads=backend.num_q_heads,
            kv_lora_rank=backend.kv_lora_rank,
            qk_rope_head_dim=backend.qk_rope_head_dim,
            real_page_size=backend.physical_page_size,
            kv_width=backend.kv_cache_dim,
            topk=backend.dsa_index_topk,
        )
        _check_serving_geometry(
            num_q_heads=backend.num_q_heads, is_hip=is_hip, is_gfx95=is_gfx95
        )
        _check_indexer_layout(backend.physical_page_size)
        self.pool = backend.token_to_kv_pool
        self.device = backend.device
        self.num_q_heads: int = backend.num_q_heads
        self.kv_lora_rank: int = backend.kv_lora_rank
        self.topk: int = backend.dsa_index_topk
        self.num_req_rows = int(backend.req_to_token.shape[0])
        self.kv_indptr: Optional[torch.Tensor] = None
        self.kv_indices: Optional[torch.Tensor] = None
        self.attn_sink: Optional[torch.Tensor] = None
        self.topk_out: Optional[torch.Tensor] = None
        self.page_table_result: Optional[torch.Tensor] = None
        self.dummy_logits: Optional[torch.Tensor] = None
        self.decode_out: Optional[torch.Tensor] = None
        self.prefill_out: Optional[torch.Tensor] = None

    @classmethod
    def create(
        cls, backend: DeepseekSparseAttnBackend, *, is_hip: bool, is_gfx95: bool
    ) -> Optional[GLM53MXFP4AttentionLane]:
        if not backend.token_to_kv_pool.dsa_kv_cache_store_mxfp4:
            return None
        return cls(backend, is_hip=is_hip, is_gfx95=is_gfx95)

    def require_mode(self, forward_mode, *, phase, use_mha, q_rope=None) -> None:
        from sglang.srt.layers.attention.dsa.mxfp4_glm_consumer import (
            glm53_mxfp4_require_plain_mode,
        )

        glm53_mxfp4_require_plain_mode(forward_mode, phase=phase)
        if use_mha and (
            phase != "prefill"
            or not forward_mode.is_extend_without_speculative()
            or q_rope is not None
        ):
            # Dense one-shot MHA is admitted only for plain prefix-free prefill,
            # where set_dsa_prefill_impl selected it (K/V never read back).
            raise RuntimeError("GLM-5.3 MXFP4 cannot enter the dense MHA fallback")

    def get_topk_workspace(
        self, *, num_rows: int, topk: int, max_num_tokens: Optional[int] = None
    ) -> torch.Tensor:
        """Pointer-stable indexer top-k output for a graph bucket."""
        if self.topk_out is None:
            raise RuntimeError(
                "GLM-5.3 MXFP4 graph decode requires the top-k workspace allocated by "
                "init_cuda_graph_state"
            )
        if max_num_tokens is not None and max_num_tokens > self.topk_out.shape[0]:
            raise RuntimeError(
                "GLM-5.3 MXFP4 top-k workspace is smaller than the graph"
            )
        _check_static(self.topk_out, num_rows=num_rows, topk=topk, dtype=torch.int32)
        return self.topk_out[:num_rows]

    def get_dummy_logits(self, *, num_rows: int, topk: int) -> torch.Tensor:
        """Pointer-stable zero logits for the K-only (dense decode) graph variant."""
        if self.dummy_logits is None:
            raise RuntimeError(
                "GLM-5.3 MXFP4 graph decode requires dummy logits allocated by "
                "init_cuda_graph_state"
            )
        _check_static(
            self.dummy_logits, num_rows=num_rows, topk=topk, dtype=torch.float32
        )
        return self.dummy_logits[:num_rows]

    def get_prefill_out(self, *, num_rows: int) -> torch.Tensor:
        """Pointer-stable prefill output for a batch slice."""
        if self.prefill_out is None:
            raise RuntimeError(
                "GLM-5.3 MXFP4 graph prefill requires the prefill output allocated by "
                "init_cuda_graph_state"
            )
        if num_rows <= 0 or num_rows > self.prefill_out.shape[0]:
            raise RuntimeError(
                "GLM-5.3 MXFP4 prefill output workspace must cover the active batch rows"
            )
        return self.prefill_out[:num_rows]

    def get_page_table_result(self, num_rows: int) -> Optional[torch.Tensor]:
        if self.page_table_result is None:
            return None
        return self.page_table_result[:num_rows]

    def init_graph_state(self, max_num_tokens: int) -> None:
        from sglang.kernels.ops.attention.dsa.mxfp4_glm53_hip import (
            glm53_hip_workspace,
        )

        glm53_hip_workspace(self.device)
        rows = max(max_num_tokens, self.num_req_rows)
        topk, device = self.topk, self.device
        self.kv_indptr = torch.arange(
            0, (rows + 1) * topk, topk, dtype=torch.int32, device=device
        )
        self.kv_indices = torch.zeros(rows * topk, dtype=torch.int32, device=device)
        # Persistent -inf sink, safe to bake into a graph.
        self.attn_sink = torch.full(
            (self.num_q_heads,), float("-inf"), dtype=torch.float32, device=device
        )
        self.topk_out = torch.empty((rows, topk), dtype=torch.int32, device=device)
        self.page_table_result = torch.empty(
            (rows, topk), dtype=torch.int32, device=device
        )
        self.dummy_logits = torch.zeros(
            (rows, topk), dtype=torch.float32, device=device
        )
        out_shape = (rows, self.num_q_heads, self.kv_lora_rank)
        self.decode_out = torch.empty(out_shape, dtype=torch.bfloat16, device=device)
        self.prefill_out = torch.empty(out_shape, dtype=torch.bfloat16, device=device)

    def forward_prefill(self, q_nope, q_rope, page_table_1, layer):
        from sglang.srt.layers.attention.dsa.mxfp4_glm_consumer import (
            glm53_mxfp4_prefill,
        )

        prefill_out = None
        if (
            self.prefill_out is not None
            and q_nope.shape[0] <= self.prefill_out.shape[0]
        ):
            prefill_out = self.get_prefill_out(num_rows=q_nope.shape[0])
        return glm53_mxfp4_prefill(
            self.pool.get_key_buffer(layer.layer_id),
            q_nope,
            q_rope,
            page_table_1.unsqueeze(1),
            layer.scaling,
            out=prefill_out,
        )

    def static_decode_indices(self, page_table_1) -> Optional[torch.Tensor]:
        """Read decode indices straight from a lane-owned top-k buffer.

        When the indexer already wrote a contiguous int32 [rows, topk] prefix of
        ``topk_out`` or ``page_table_result``, the kernels take it as the flat index
        stream and the per-layer copy into ``kv_indices`` is skipped.
        """
        if (
            page_table_1.dtype != torch.int32
            or page_table_1.ndim != 2
            or not page_table_1.is_contiguous()
        ):
            return None
        for base in (self.topk_out, self.page_table_result):
            if base is not None and page_table_1.data_ptr() == base.data_ptr():
                return page_table_1.view(-1)
        return None

    def forward_decode(self, q_nope, q_rope, page_table_1, layer, attn_sink):
        from sglang.srt.layers.attention.dsa.mxfp4_glm_consumer import (
            glm53_mxfp4_decode,
            glm53_mxfp4_refresh_decode_index_stream,
        )

        topk = page_table_1.shape[-1]
        if self.kv_indices is None:
            kv_indptr = torch.arange(
                0,
                (q_nope.shape[0] + 1) * topk,
                topk,
                dtype=torch.int32,
                device=q_nope.device,
            )
            if attn_sink is None:
                attn_sink = torch.full(
                    (q_nope.shape[1],),
                    float("-inf"),
                    dtype=torch.float32,
                    device=q_nope.device,
                )
            return glm53_mxfp4_decode(
                self.pool.get_key_buffer(layer.layer_id),
                q_nope,
                q_rope,
                page_table_1.to(torch.int32).contiguous().view(-1),
                kv_indptr,
                attn_sink,
                layer.scaling,
            )
        kv_indices = self.static_decode_indices(page_table_1)
        if kv_indices is None:
            glm53_mxfp4_refresh_decode_index_stream(
                static_indices=self.kv_indices,
                static_indptr=self.kv_indptr,
                topk_indices=page_table_1,
                num_queries=q_nope.shape[0],
                topk=topk,
            )
            kv_indices = self.kv_indices
        return glm53_mxfp4_decode(
            self.pool.get_key_buffer(layer.layer_id),
            q_nope,
            q_rope,
            kv_indices,
            self.kv_indptr[: q_nope.shape[0] + 1],
            self.attn_sink if attn_sink is None else attn_sink,
            layer.scaling,
            capture_safe=True,
            out=self.decode_out[: q_nope.shape[0]],
        )

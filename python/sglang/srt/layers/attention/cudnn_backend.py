from __future__ import annotations

"""
Attention backend backed by FlashInfer's cuDNN SDPA paged attention APIs
(``flashinfer.cudnn.cudnn_batch_prefill_with_kv_cache`` and
``flashinfer.cudnn.cudnn_batch_decode_with_kv_cache``).

Presents SGLang's MHA KV pool (default NHD or HND when
``SGLANG_USE_HND_KVCACHE=1``) as a zero-copy strided HND view
``(num_pages, num_kv_heads, page_size, head_dim)`` to cuDNN, builds dense
page tables on-device without D2H syncs, and supports CUDA graph capture
and replay for decode.
"""

import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.attention.trtllm_mha_graph_metadata import (
    update_trtllm_mha_graph_metadata,
)
from sglang.kernels.ops.attention.trtllm_mha_page_table import (
    build_trtllm_mha_page_table,
)
from sglang.kernels.ops.attention.utils import canonicalize_stride
from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import (
    AttentionBackend,
    resolve_window_kv_pool,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.layout.paged_view import paged_kv_view
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_buffer, get_parallel
from sglang.srt.utils import get_device_capability, is_flashinfer_available

if is_flashinfer_available():
    try:
        from flashinfer.cudnn import (
            cudnn_batch_decode_with_kv_cache,
            cudnn_batch_prefill_with_kv_cache,
        )
    except ImportError:
        cudnn_batch_decode_with_kv_cache = None
        cudnn_batch_prefill_with_kv_cache = None
else:
    cudnn_batch_decode_with_kv_cache = None
    cudnn_batch_prefill_with_kv_cache = None

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

_SUPPORTED_PAGE_SIZES = (16, 32, 64, 128)
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)


@functools.cache
def has_cudnn() -> bool:
    """Return True if ``cudnn`` (nvidia-cudnn-frontend) is importable."""
    try:
        import cudnn
    except Exception:
        return False
    return cudnn is not None


@dataclass(slots=True)
class CudnnMetadata:
    """Per-forward-batch metadata consumed by FlashInfer's cuDNN SDPA kernels."""

    # Per-request KV lengths (including tokens written this step), [bs], int32.
    cache_seqlens_int32: Optional[torch.Tensor] = None
    # 4-D view of cache_seqlens_int32, [bs, 1, 1, 1], int32 (cuDNN contract).
    actual_seq_lens_kv: Optional[torch.Tensor] = None
    # Per-request query lengths for extend, [bs, 1, 1, 1], int32.
    actual_seq_lens_q: Optional[torch.Tensor] = None
    # Cumulative token-unit query offsets for extend, [bs + 1], int32.
    cu_seqlens_q: Optional[torch.Tensor] = None
    # Scratch cumulative KV lengths written by update_trtllm_mha_graph_metadata.
    cu_seqlens_k: Optional[torch.Tensor] = None
    # Dense paged KV block table, [bs, num_pages], int32.
    page_table: Optional[torch.Tensor] = None
    max_seq_len_q: int = 1
    max_seq_len_kv: int = 1
    is_cuda_graph: bool = False


class CudnnAttnBackend(AttentionBackend):
    """cuDNN paged MHA/GQA attention backend via FlashInfer."""

    # Page tables are built on-device from seq_lens, avoiding the per-step
    # seq_lens_cpu D2H sync during overlap decode scheduling.
    needs_cpu_seq_lens: bool = False

    def __init__(
        self,
        model_runner: ModelRunner,
        init_new_workspace: bool = False,
    ):
        super().__init__()

        if not is_flashinfer_available() or not has_cudnn():
            raise ImportError(
                "The cudnn attention backend requires `flashinfer` and "
                "`nvidia-cudnn-frontend` (`cudnn` package). Install with "
                "`pip install nvidia-cudnn-frontend`."
            )

        if (
            cudnn_batch_decode_with_kv_cache is None
            or cudnn_batch_prefill_with_kv_cache is None
        ):
            raise RuntimeError(
                "The installed `flashinfer` package does not expose "
                "`flashinfer.cudnn` paged attention APIs "
                "(`cudnn_batch_prefill_with_kv_cache` / "
                "`cudnn_batch_decode_with_kv_cache`). Upgrade `flashinfer_python`."
            )

        major, minor = get_device_capability(getattr(model_runner, "gpu_id", None))
        if major is None or major < 8:
            raise ValueError(
                "The cudnn attention backend requires an NVIDIA GPU with "
                f"compute capability SM80 or later, got sm{major}{minor}."
            )

        parallel = get_parallel()
        if parallel.attn_cp_size > 1 or parallel.dcp_enabled:
            raise ValueError(
                "The cudnn attention backend does not support context "
                "parallelism (--attn-cp-size > 1 or --dcp-size > 1)."
            )

        self.page_size = model_runner.page_size
        if self.page_size not in _SUPPORTED_PAGE_SIZES:
            raise ValueError(
                "The cudnn attention backend requires --page-size in "
                f"{_SUPPORTED_PAGE_SIZES}, got {self.page_size}."
            )

        if (
            model_runner.dtype not in _SUPPORTED_DTYPES
            or model_runner.kv_cache_dtype != model_runner.dtype
        ):
            raise ValueError(
                "The cudnn attention backend only supports float16 or bfloat16 "
                "KV cache matching the model dtype, got "
                f"dtype={model_runner.dtype}, "
                f"kv_cache_dtype={model_runner.kv_cache_dtype}."
            )

        if getattr(
            model_runner.token_to_kv_pool_allocator, "hands_out_virtual_ids", False
        ):
            raise ValueError(
                "The cudnn attention backend does not support virtual-ID "
                "unified memory pools."
            )

        if resolve_window_kv_pool(model_runner) is not None:
            raise ValueError(
                "The cudnn attention backend does not support a separate "
                "hybrid SWA KV pool; pass --disable-hybrid-swa-memory."
            )

        self.data_type = model_runner.dtype
        self.kv_cache_dtype = model_runner.kv_cache_dtype
        self.device = model_runner.device
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        max_kv_len = model_runner.req_to_token_pool.row_width
        self.max_num_pages = (max_kv_len + self.page_size - 1) // self.page_size
        self.max_paged_kv_len = self.max_num_pages * self.page_size

        workspace_size = envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.get()
        if init_new_workspace:
            self.workspace_buffer = torch.empty(
                workspace_size, dtype=torch.uint8, device=self.device
            )
        else:
            self.workspace_buffer = get_buffer(
                "flashinfer_workspace",
                lambda: torch.empty(
                    workspace_size, dtype=torch.uint8, device=self.device
                ),
            )

        self.decode_cuda_graph_metadata: dict = {}
        self.forward_metadata: Optional[CudnnMetadata] = None

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        """Build per-iteration metadata for eager (non-CUDA-graph) execution."""
        batch_size = forward_batch.batch_size
        device = forward_batch.seq_lens.device
        cache_seqlens_int32 = forward_batch.seq_lens.to(torch.int32).contiguous()
        actual_seq_lens_kv = cache_seqlens_int32.view(batch_size, 1, 1, 1)

        if forward_batch.forward_mode.is_decode_or_idle():
            page_table = torch.zeros(
                (batch_size, self.max_num_pages), dtype=torch.int32, device=device
            )
            if batch_size > 0:
                build_trtllm_mha_page_table(
                    req_to_token=self.req_to_token,
                    req_pool_indices=forward_batch.req_pool_indices,
                    cache_seqlens=cache_seqlens_int32,
                    page_table=page_table,
                    page_size=self.page_size,
                )
            self.forward_metadata = CudnnMetadata(
                cache_seqlens_int32=cache_seqlens_int32,
                actual_seq_lens_kv=actual_seq_lens_kv,
                page_table=page_table,
                max_seq_len_q=1,
                max_seq_len_kv=self.max_paged_kv_len,
                is_cuda_graph=False,
            )
            return

        if forward_batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED):
            raise NotImplementedError(
                "The cudnn attention backend does not support forward mode "
                f"{forward_batch.forward_mode}."
            )

        extend_seq_lens_int32 = forward_batch.extend_seq_lens.to(
            torch.int32
        ).contiguous()
        actual_seq_lens_q = extend_seq_lens_int32.view(batch_size, 1, 1, 1)
        cu_seqlens_q = torch.nn.functional.pad(
            torch.cumsum(extend_seq_lens_int32, dim=0, dtype=torch.int32),
            (1, 0),
        )

        if forward_batch.extend_seq_lens_cpu is not None:
            max_seq_len_q = max(int(x) for x in forward_batch.extend_seq_lens_cpu)
        else:
            max_seq_len_q = int(extend_seq_lens_int32.max().item())

        if (
            forward_batch.extend_prefix_lens_cpu is not None
            and forward_batch.extend_seq_lens_cpu is not None
        ):
            max_seq_len_kv = max(
                int(p) + int(q)
                for p, q in zip(
                    forward_batch.extend_prefix_lens_cpu,
                    forward_batch.extend_seq_lens_cpu,
                )
            )
        elif (
            forward_batch.seq_lens_sum is not None
            and forward_batch.seq_lens_cpu is not None
        ):
            max_seq_len_kv = int(forward_batch.seq_lens_cpu.max().item())
        else:
            max_seq_len_kv = int(cache_seqlens_int32.max().item())

        # Bucket declared prefill bounds to powers of two so variable-length
        # prompts reuse cached cuDNN execution plans (keep s_q == 1 distinct).
        max_seq_len_q = max(1, max_seq_len_q)
        max_seq_len_kv = max(max_seq_len_q, max_seq_len_kv)
        max_seq_len_kv = min(
            self.max_paged_kv_len,
            max(self.page_size, 1 << (max_seq_len_kv - 1).bit_length()),
        )
        num_pages = max_seq_len_kv // self.page_size
        max_seq_len_q = (
            1
            if max_seq_len_q == 1
            else min(max_seq_len_kv, max(16, 1 << (max_seq_len_q - 1).bit_length()))
        )

        page_table = torch.zeros(
            (batch_size, num_pages), dtype=torch.int32, device=device
        )
        build_trtllm_mha_page_table(
            req_to_token=self.req_to_token,
            req_pool_indices=forward_batch.req_pool_indices,
            cache_seqlens=cache_seqlens_int32,
            page_table=page_table,
            page_size=self.page_size,
        )
        self.forward_metadata = CudnnMetadata(
            cache_seqlens_int32=cache_seqlens_int32,
            actual_seq_lens_kv=actual_seq_lens_kv,
            actual_seq_lens_q=actual_seq_lens_q,
            cu_seqlens_q=cu_seqlens_q,
            page_table=page_table,
            max_seq_len_q=max_seq_len_q,
            max_seq_len_kv=max_seq_len_kv,
            is_cuda_graph=False,
        )

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        """Pre-allocate static metadata buffers shared by captured decode graphs."""
        self.decode_cuda_graph_metadata = {
            "cache_seqlens": torch.zeros(max_bs, dtype=torch.int32, device=self.device),
            "cu_seqlens_k": torch.zeros(
                max_bs + 1, dtype=torch.int32, device=self.device
            ),
            "page_table": torch.zeros(
                (max_bs, self.max_num_pages), dtype=torch.int32, device=self.device
            ),
        }

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ):
        if not forward_batch.forward_mode.is_decode_or_idle():
            raise ValueError(
                "The cudnn attention backend only supports CUDA graphs for "
                f"decode, got {forward_batch.forward_mode}."
            )
        bs = forward_batch.batch_size
        if in_capture:
            cache_seqlens = self.decode_cuda_graph_metadata["cache_seqlens"][:bs]
            self.decode_cuda_graph_metadata[bs] = CudnnMetadata(
                cache_seqlens_int32=cache_seqlens,
                actual_seq_lens_kv=cache_seqlens.view(bs, 1, 1, 1),
                cu_seqlens_k=self.decode_cuda_graph_metadata["cu_seqlens_k"][: bs + 1],
                page_table=self.decode_cuda_graph_metadata["page_table"][:bs, :],
                max_seq_len_q=1,
                max_seq_len_kv=self.max_paged_kv_len,
                is_cuda_graph=True,
            )

        self.forward_metadata = self.decode_cuda_graph_metadata[bs]

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        """Refresh cache_seqlens (and its 4-D view) and page_table on-device."""
        bs = forward_batch.batch_size
        metadata = self.decode_cuda_graph_metadata[bs]
        update_trtllm_mha_graph_metadata(
            req_pool_indices=forward_batch.req_pool_indices[:bs],
            seq_lens=forward_batch.seq_lens[:bs],
            req_to_token=self.req_to_token,
            cache_seqlens=metadata.cache_seqlens_int32,
            cu_seqlens_k=metadata.cu_seqlens_k,
            page_table=metadata.page_table,
            bs=bs,
            seqlen_offset=0,
            max_seq_pages=self.max_num_pages,
            page_size=self.page_size,
        )
        self.forward_metadata = metadata

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        return 1

    def _check_layer_supported(self, layer: RadixAttention) -> None:
        if layer.is_cross_attention:
            raise ValueError(
                "The cudnn attention backend does not support cross attention."
            )
        if layer.logit_cap > 0:
            raise ValueError("The cudnn attention backend does not support logit cap.")
        if layer.pos_encoding_mode != "NONE":
            raise ValueError(
                "The cudnn attention backend only supports pos_encoding_mode='NONE', "
                f"got {layer.pos_encoding_mode!r}."
            )
        if layer.attn_type == AttentionType.DECODER_BIDIRECTIONAL:
            raise ValueError(
                "The cudnn attention backend does not support "
                "DECODER_BIDIRECTIONAL attention."
            )
        if (
            layer.attn_type == AttentionType.ENCODER_ONLY
            and layer.sliding_window_size >= 0
        ):
            raise ValueError(
                "The cudnn attention backend does not support sliding window with "
                "ENCODER_ONLY (bidirectional) attention."
            )

    def _paged_kv_buffers(
        self, layer: RadixAttention
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return zero-copy HND views ``(num_pages, num_kv_heads, page_size, head_dim)``."""
        k_cache_raw, v_cache_raw = self.kv_layers.read(layer.layer_id).kv()
        k_cache = paged_kv_view(
            k_cache_raw, self.page_size, layer.tp_k_head_num, layer.head_dim
        ).permute(0, 2, 1, 3)
        v_cache = paged_kv_view(
            v_cache_raw, self.page_size, layer.tp_v_head_num, layer.v_head_dim
        ).permute(0, 2, 1, 3)
        if layer.tp_k_head_num == 1:
            k_cache = canonicalize_stride(k_cache)
        if layer.tp_v_head_num == 1:
            v_cache = canonicalize_stride(v_cache)
        return k_cache, v_cache

    @staticmethod
    def _prepare_q_and_out(
        q: torch.Tensor, layer: RadixAttention, forward_batch: ForwardBatch
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        q_3d = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        if q_3d.stride(-1) != 1:
            q_3d = q_3d.contiguous()
        attn_out = getattr(forward_batch, "_attn_output", None)
        out = (
            attn_out.view(-1, layer.tp_q_head_num, layer.v_head_dim)
            if attn_out is not None
            else None
        )
        return q_3d, out

    @staticmethod
    def _prepare_sinks(kwargs: dict) -> Optional[torch.Tensor]:
        sinks = kwargs.get("sinks", None)
        if sinks is not None and (
            sinks.dtype != torch.float32 or not sinks.is_contiguous()
        ):
            sinks = sinks.to(torch.float32).contiguous()
        return sinks

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        self._check_layer_supported(layer)

        if save_kv_cache and k is not None:
            self.kv_layers.layer(layer.layer_id).store(
                layer,
                KVWriteLoc(forward_batch.out_cache_loc),
                k,
                v,
                layer.k_scale,
                layer.v_scale,
            )

        metadata = self.forward_metadata
        q_3d, out = self._prepare_q_and_out(q, layer, forward_batch)
        k_cache, v_cache = self._paged_kv_buffers(layer)
        sinks = self._prepare_sinks(kwargs)

        extra_kwargs = {}
        if layer.sliding_window_size >= 0:
            extra_kwargs["window_left"] = layer.sliding_window_size
        if sinks is not None:
            extra_kwargs["sinks"] = sinks

        o, _ = cudnn_batch_prefill_with_kv_cache(
            q_3d,
            k_cache,
            v_cache,
            layer.scaling,
            self.workspace_buffer,
            max_token_per_sequence=metadata.max_seq_len_q,
            max_sequence_kv=metadata.max_seq_len_kv,
            actual_seq_lens_q=metadata.actual_seq_lens_q,
            actual_seq_lens_kv=metadata.actual_seq_lens_kv,
            block_tables=metadata.page_table,
            causal=layer.attn_type != AttentionType.ENCODER_ONLY,
            return_lse=False,
            batch_offsets_q=metadata.cu_seqlens_q,
            batch_offsets_o=metadata.cu_seqlens_q,
            batch_offsets_units="tokens",
            out=out,
            is_cuda_graph_compatible=metadata.is_cuda_graph,
            **extra_kwargs,
        )
        return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        self._check_layer_supported(layer)

        if save_kv_cache and k is not None:
            self.kv_layers.layer(layer.layer_id).store(
                layer,
                KVWriteLoc(forward_batch.out_cache_loc),
                k,
                v,
                layer.k_scale,
                layer.v_scale,
            )

        metadata = self.forward_metadata
        q_3d, out = self._prepare_q_and_out(q, layer, forward_batch)
        k_cache, v_cache = self._paged_kv_buffers(layer)
        sinks = self._prepare_sinks(kwargs)

        extra_kwargs = {}
        if layer.sliding_window_size >= 0:
            extra_kwargs["window_left"] = layer.sliding_window_size
        if sinks is not None:
            extra_kwargs["sinks"] = sinks

        o = cudnn_batch_decode_with_kv_cache(
            q_3d,
            k_cache,
            v_cache,
            layer.scaling,
            self.workspace_buffer,
            max_sequence_kv=metadata.max_seq_len_kv,
            actual_seq_lens_kv=metadata.actual_seq_lens_kv,
            block_tables=metadata.page_table,
            is_cuda_graph_compatible=metadata.is_cuda_graph,
            out=out,
            return_lse=False,
            **extra_kwargs,
        )
        return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from numbers import Integral
from typing import TYPE_CHECKING, Any, ClassVar

import torch
import torch.distributed as dist

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
    UlyssesQKVFormat,
    trailing_padding_used_len,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context_or_none,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

if current_platform.is_npu():
    from sgl_kernel_npu.operators.attention import (
        fused_infer_attention_score,
        fused_infer_attention_score_v2,
    )
    from sgl_kernel_npu.operators.quant import dynamic_mx_quant

logger = init_logger(__name__)

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.server_args.server_args import ServerArgs


def load_mindiesd_quant_attention() -> Callable[..., torch.Tensor]:
    """Load the optional SDK and check its public quantized attention API."""
    try:
        from mindiesd import quant_attention
    except ImportError as error:
        raise ImportError(
            "Quantized Ascend FA requires a MindIE-SD build exposing the public "
            "quant_attention API and its native operators. Install a "
            "compatible MindIE-SD, torch_npu and CANN build."
        ) from error
    if not callable(quant_attention):
        raise ImportError("mindiesd.quant_attention must be callable")
    return quant_attention


def resolve_mx_fa_scheme(quant_config) -> str | None:
    """Resolve the opt-in MXFP8 attention scheme for an NPU quant config."""
    if (
        quant_config is None
        or not current_platform.is_npu()
        or not envs.SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION
    ):
        return None
    if type(quant_config).__name__ not in ("MXFP8Config", "ModelSlimConfig"):
        return None

    from sglang.srt.hardware_backend.npu.utils import is_ascend_950, is_npu_op_supported

    if not is_ascend_950():
        logger.warning_once(
            "MXFP8 attention is disabled because MXFP8 quantization is only "
            "supported on Ascend 950 devices."
        )
        return None

    required_ops = (
        "npu_dynamic_mx_quant",
        "npu_fused_infer_attention_score_v2",
    )
    missing_ops = [name for name in required_ops if not hasattr(torch.ops.npu, name)]
    required_dtypes = ("float8_e4m3fn", "float8_e8m0fnu")
    missing_dtypes = [name for name in required_dtypes if not hasattr(torch, name)]
    if missing_ops or missing_dtypes:
        missing_features = missing_ops + missing_dtypes
        logger.warning_once(
            "MXFP8 attention is disabled because the installed torch_npu does not "
            f"provide the required APIs: {', '.join(missing_features)}. "
            "Please install torch==2.10.0, torch_npu>=2.10.0.post4, and CANN>=9.1.1."
        )
        return None
    if not all(
        is_npu_op_supported(op)
        for op in (dynamic_mx_quant, fused_infer_attention_score_v2)
    ):
        logger.warning_once(
            "MXFP8 attention requires registered MX quantization and FIA V2 on this NPU."
        )
        return None
    return "MXFP8"


def _packed_boundaries(
    cu_seqlens: torch.Tensor,
    cu_seqlens_host: Sequence[int] | None,
    total_tokens: int,
    name: str,
) -> tuple[int, ...]:
    if cu_seqlens is None:
        raise ValueError(f"{name} is required for NPU packed attention")
    if cu_seqlens.ndim != 1 or cu_seqlens.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError(f"{name} must be a 1D int32 or int64 tensor")
    if cu_seqlens_host is not None and len(cu_seqlens_host) != cu_seqlens.numel():
        raise ValueError(f"{name} and its host copy must have the same length")

    boundaries = tuple(
        int(value)
        for value in (
            cu_seqlens.tolist() if cu_seqlens_host is None else cu_seqlens_host
        )
    )
    if len(boundaries) < 2 or boundaries[0] != 0:
        raise ValueError(f"{name} must start with 0 and contain at least one sequence")
    if boundaries[-1] != total_tokens:
        raise ValueError(
            f"{name} must end at the packed token count {total_tokens}, "
            f"got {boundaries[-1]}"
        )
    if any(stop < start for start, stop in pairwise(boundaries)):
        raise ValueError(f"{name} must be non-decreasing")
    return boundaries


def fused_infer_attention_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    cu_seqlens_q_host: Sequence[int] | None = None,
    cu_seqlens_k_host: Sequence[int] | None = None,
    softmax_scale: float | None = None,
    return_softmax_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    tensors = {"q": q, "k": k, "v": v}
    invalid_layouts = [name for name, tensor in tensors.items() if tensor.ndim != 3]
    if invalid_layouts:
        raise ValueError(
            "NPU packed attention requires q, k, and v in [T, N, D] layout; "
            f"invalid tensors: {', '.join(invalid_layouts)}"
        )
    invalid_devices = [
        name
        for name, tensor in tensors.items()
        if tensor.device.type != "npu" or tensor.device != q.device
    ]
    if invalid_devices:
        raise ValueError(
            "NPU packed attention requires q, k, and v on the same NPU; "
            f"invalid tensors: {', '.join(invalid_devices)}"
        )
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(
            "NPU packed attention requires q, k, and v with the same dtype"
        )
    if k.shape[:2] != v.shape[:2]:
        raise ValueError(
            "NPU packed attention requires matching K/V token and head counts"
        )
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("NPU packed attention requires matching Q/K head dimensions")

    q_boundaries = _packed_boundaries(
        cu_seqlens_q, cu_seqlens_q_host, q.shape[0], "cu_seqlens_q"
    )
    k_boundaries = _packed_boundaries(
        cu_seqlens_k, cu_seqlens_k_host, k.shape[0], "cu_seqlens_k"
    )
    if len(q_boundaries) != len(k_boundaries):
        raise ValueError("cu_seqlens_q and cu_seqlens_k must describe the same batch")

    q_nonempty = [stop > start for start, stop in pairwise(q_boundaries)]
    k_nonempty = [stop > start for start, stop in pairwise(k_boundaries)]
    if q_nonempty != k_nonempty:
        raise NotImplementedError(
            "NPU packed attention does not support a sequence that is empty only "
            "on the query or key/value side"
        )
    actual_seq_lengths = [
        stop for stop, nonempty in zip(q_boundaries[1:], q_nonempty) if nonempty
    ]
    actual_seq_lengths_kv = [
        stop for stop, nonempty in zip(k_boundaries[1:], k_nonempty) if nonempty
    ]
    if not actual_seq_lengths:
        output = torch.empty_like(q)
        if return_softmax_lse:
            lse = torch.empty(
                (q.shape[1], q.shape[0]), dtype=torch.float32, device=q.device
            )
            return output, lse
        return output

    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
        if q.shape == k.shape == v.shape:
            q, k, v = torch.stack((q, k, v), dim=0).unbind(0)
        else:
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()

    output, lse = fused_infer_attention_score(
        q,
        k,
        v,
        num_heads=q.shape[1],
        num_key_value_heads=k.shape[1],
        scale=q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale,
        input_layout="TND",
        actual_seq_lengths=actual_seq_lengths,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
        softmax_lse_flag=return_softmax_lse,
    )
    if not return_softmax_lse:
        return output
    if lse.shape != (q.shape[0], q.shape[1], 1):
        raise RuntimeError(
            "Unexpected Ascend TND softmax LSE shape: "
            f"expected {(q.shape[0], q.shape[1], 1)}, got {tuple(lse.shape)}"
        )
    return output, lse.squeeze(-1).transpose(0, 1).contiguous()


@dataclass(frozen=True)
class AscendFAMetadata:
    # None retains the existing native precision selection.
    precision: str | None = None
    fp8_fa_mode: str | None = "HIGH_PRECISION"
    head_chunk_size: int = 4
    qk_rotation: bool | None = None


class AscendFAMetadataBuilder(AttentionMetadataBuilder):
    def build(
        self,
        attention_backend_config: dict | None = None,
        ring_degree: int = 1,
        **kwargs: dict[str, Any],
    ) -> AscendFAMetadata:
        config = attention_backend_config or {}
        precision = config.get("precision")
        if "precision" in config and (not isinstance(precision, str) or not precision):
            raise ValueError("precision must be a non-empty string")
        if "fp8_fa_mode" in config and precision != "fp8":
            raise ValueError("fp8_fa_mode is only supported with precision=fp8")
        if "qk_rotation" in config and not isinstance(config["qk_rotation"], bool):
            raise ValueError("qk_rotation must be a boolean")
        if precision not in (None, "bf16") and ring_degree > 1:
            raise ValueError("Quantized Ascend FA does not support Ring/LSE")
        return AscendFAMetadata(
            precision=precision,
            fp8_fa_mode=config.get("fp8_fa_mode", "HIGH_PRECISION"),
            head_chunk_size=config.get("head_chunk_size", 4),
            qk_rotation=config.get("qk_rotation"),
        )


class AscendFABackend(AttentionBackend):
    @staticmethod
    def prepare_for_server_args(server_args: "ServerArgs") -> None:
        config = server_args.attention_backend_config or {}
        if config.get("precision") not in (None, "bf16"):
            load_mindiesd_quant_attention()

    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        return AttentionBackendEnum.FA

    @staticmethod
    def get_impl_cls() -> type["AscendFAImpl"]:
        return AscendFAImpl

    @staticmethod
    def get_builder_cls() -> type["AttentionMetadataBuilder"]:
        return AscendFAMetadataBuilder

    @classmethod
    def supports_ring_rotation(cls) -> bool:
        """Whether this backend can serve as the ring-attention kernel; the
        per-hop online-softmax merge needs the kernel's softmax LSE."""
        return True


def _mxfp8_v_straddle_layout(
    rank: int, world: int, s_local: int
) -> tuple[int, int, int, int]:
    """Return ``(lead_len, mid_len, trail_len, mid_blocks)`` for rank ``rank``.

    Global tokens owned by ``rank`` are ``[rank * s_local, (rank + 1) * s_local)``.
    Tokens belonging to a 64-token V-quantization block that straddles a rank
    boundary are carried in ``lead`` (rank > 0) or ``trail`` (rank < world - 1);
    all remaining interior tokens ``mid`` start on a 64-token boundary and
    either end on a 64-token boundary or at the true end of the global sequence.
    """
    g_start = rank * s_local
    g_end = g_start + s_local
    lead_len = (-g_start) % 64 if rank > 0 else 0
    trail_len = g_end % 64 if rank < world - 1 else 0
    mid_len = s_local - lead_len - trail_len
    mid_blocks = (mid_len + 63) // 64
    return lead_len, mid_len, trail_len, mid_blocks


def _mxfp8_straddle_record_bytes(
    world: int, s_local: int, head_dim: int, elem_bytes: int
) -> int:
    """Minimum per-token record width to carry Q/K MXFP8 + V interior/boundary."""
    scale_bytes = head_dim // 32
    qk_bytes = 2 * s_local * (head_dim + scale_bytes)
    max_v_bytes = 0
    for src_rank in range(world):
        lead_len, mid_len, trail_len, mid_blocks = _mxfp8_v_straddle_layout(
            src_rank, world, s_local
        )
        v_bytes = (
            mid_len * head_dim
            + mid_blocks * head_dim * 2
            + (lead_len + trail_len) * head_dim * elem_bytes
        )
        if v_bytes > max_v_bytes:
            max_v_bytes = v_bytes
    return (qk_bytes + max_v_bytes + s_local - 1) // s_local


class _AscendMXFP8UlyssesFormat(UlyssesQKVFormat):
    """Pre-A2A MXFP8 Q/K/V exchange format for Ascend 950 native FIA v2.

    When ``s_local % 64 == 0`` (fast path, any batch size), each (token, head)
    record packs contiguous uint8 slices:
      [q_fp8 (D) | k_fp8 (D) | v_fp8 (D) | q_scale (D/32) | k_scale (D/32) | v_scale (D/32)]
    where ``record_bytes = 3 * D + 3 * (D // 32)`` (396 B at D=128, ~51.56% of BF16).

    When ``s_local % 64 != 0`` (``B == 1``, ``s_local >= 128``), interior
    64-token V blocks still travel pre-quantized in MXFP8 while only the tiny
    boundary-straddling tokens (<= 63 per rank boundary) travel in 16-bit
    inside the same single ``all_to_all`` and are quantized once on the
    receiver so results remain bit-identical to post-gather MXFP8 quantization.
    """

    def __init__(
        self,
        impl: "AscendFAImpl",
        *,
        head_dim: int,
        out_dtype: torch.dtype,
        world: int,
        rank: int = 0,
        s_local: int = 0,
    ) -> None:
        self._impl = impl
        self._head_dim = head_dim
        self._scale_bytes = head_dim // 32
        self._out_dtype = out_dtype
        self._world = world
        self._rank = rank
        self._s_local = s_local
        self._straddle = s_local % 64 != 0
        if self._straddle:
            self.record_bytes = _mxfp8_straddle_record_bytes(
                world, s_local, head_dim, out_dtype.itemsize
            )
        else:
            self.record_bytes = 3 * head_dim + 3 * self._scale_bytes

    def encode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        if self._straddle:
            self._encode_straddle(q, k, v, out)
            return

        batch, s_local, heads, head_dim = q.shape
        h_local = heads // self._world
        t_local = batch * s_local
        scale_bytes = self._scale_bytes
        quant_dtype = torch.float8_e4m3fn

        if not self._impl.use_offline_qk_rotation:
            rotation = self._impl._get_rotation(q.device, q.dtype)
            q = torch.matmul(q, rotation)
            k = torch.matmul(k, rotation)

        q_tnd = q.reshape(t_local, heads, head_dim).contiguous()
        k_tnd = k.reshape(t_local, heads, head_dim).contiguous()
        v_tnd = v.reshape(t_local, heads, head_dim).contiguous()

        q_fp8, q_scale = dynamic_mx_quant(
            q_tnd, dst_type=quant_dtype, axis=self._impl._MXFP8_QK_QUANT_AXIS
        )
        k_fp8, k_scale = dynamic_mx_quant(
            k_tnd, dst_type=quant_dtype, axis=self._impl._MXFP8_QK_QUANT_AXIS
        )
        v_fp8, v_scale = dynamic_mx_quant(
            v_tnd, dst_type=quant_dtype, axis=self._impl._MXFP8_V_QUANT_AXIS
        )

        def _pack_dest_major(tensor: torch.Tensor, width: int) -> torch.Tensor:
            return (
                tensor.view(torch.uint8)
                .reshape(t_local, self._world, h_local, width)
                .permute(1, 0, 2, 3)
            )

        v_scale_packed = (
            v_scale.view(torch.uint8)
            .reshape(batch, s_local // 64, heads, head_dim, 2)
            .transpose(1, 2)
            .contiguous()
            .reshape(batch, heads, s_local, scale_bytes)
            .transpose(1, 2)
            .reshape(t_local, self._world, h_local, scale_bytes)
            .permute(1, 0, 2, 3)
        )

        out[..., :head_dim].copy_(_pack_dest_major(q_fp8, head_dim))
        out[..., head_dim : 2 * head_dim].copy_(_pack_dest_major(k_fp8, head_dim))
        out[..., 2 * head_dim : 3 * head_dim].copy_(_pack_dest_major(v_fp8, head_dim))
        offset = 3 * head_dim
        out[..., offset : offset + scale_bytes].copy_(
            _pack_dest_major(q_scale, scale_bytes)
        )
        offset += scale_bytes
        out[..., offset : offset + scale_bytes].copy_(
            _pack_dest_major(k_scale, scale_bytes)
        )
        offset += scale_bytes
        out[..., offset : offset + scale_bytes].copy_(v_scale_packed)

    def _encode_straddle(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        _, s_local, heads, head_dim = q.shape
        world = self._world
        h_local = heads // world
        elem_bytes = self._out_dtype.itemsize
        quant_dtype = torch.float8_e4m3fn

        if not self._impl.use_offline_qk_rotation:
            rotation = self._impl._get_rotation(q.device, q.dtype)
            q = torch.matmul(q, rotation)
            k = torch.matmul(k, rotation)

        q_tnd = q[0].contiguous()
        k_tnd = k[0].contiguous()
        v_tnd = v[0]

        q_fp8, q_scale = dynamic_mx_quant(
            q_tnd, dst_type=quant_dtype, axis=self._impl._MXFP8_QK_QUANT_AXIS
        )
        k_fp8, k_scale = dynamic_mx_quant(
            k_tnd, dst_type=quant_dtype, axis=self._impl._MXFP8_QK_QUANT_AXIS
        )

        lead_len, mid_len, trail_len, _ = _mxfp8_v_straddle_layout(
            self._rank, world, s_local
        )
        v_mid = v_tnd[lead_len : s_local - trail_len].contiguous()
        v_mid_fp8, v_mid_scale = dynamic_mx_quant(
            v_mid, dst_type=quant_dtype, axis=self._impl._MXFP8_V_QUANT_AXIS
        )

        def _pack_head_major(t_u8: torch.Tensor) -> torch.Tensor:
            t_part = t_u8.shape[0]
            return (
                t_u8.reshape(t_part, world, h_local, -1)
                .permute(1, 2, 0, 3)
                .reshape(world, h_local, -1)
            )

        out_flat = out.view(world, h_local, s_local * self.record_bytes)
        pos = 0
        for chunk in (
            _pack_head_major(q_fp8.view(torch.uint8)),
            _pack_head_major(k_fp8.view(torch.uint8)),
            _pack_head_major(q_scale.view(torch.uint8)),
            _pack_head_major(k_scale.view(torch.uint8)),
            _pack_head_major(v_mid_fp8.view(torch.uint8)),
            _pack_head_major(v_mid_scale.view(torch.uint8)),
        ):
            n = chunk.shape[-1]
            out_flat[..., pos : pos + n].copy_(chunk)
            pos += n

        if lead_len > 0:
            v_lead_u8 = v_tnd[:lead_len].contiguous().view(torch.uint8)
            chunk = _pack_head_major(v_lead_u8)
            n = lead_len * head_dim * elem_bytes
            out_flat[..., pos : pos + n].copy_(chunk)
            pos += n
        if trail_len > 0:
            v_trail_u8 = v_tnd[s_local - trail_len :].contiguous().view(torch.uint8)
            chunk = _pack_head_major(v_trail_u8)
            n = trail_len * head_dim * elem_bytes
            out_flat[..., pos : pos + n].copy_(chunk)

    def attend(self, received: torch.Tensor) -> torch.Tensor:
        if self._straddle:
            return self._attend_straddle(received)

        batch, s_global, h_local, _ = received.shape
        t_global = batch * s_global
        head_dim = self._head_dim
        scale_bytes = self._scale_bytes
        quant_dtype = torch.float8_e4m3fn
        scale_dtype = torch.float8_e8m0fnu

        q_fp8 = (
            received[..., :head_dim]
            .contiguous()
            .view(quant_dtype)
            .reshape(t_global, h_local, head_dim)
        )
        k_fp8 = (
            received[..., head_dim : 2 * head_dim]
            .contiguous()
            .view(quant_dtype)
            .reshape(t_global, h_local, head_dim)
        )
        v_fp8 = (
            received[..., 2 * head_dim : 3 * head_dim]
            .contiguous()
            .view(quant_dtype)
            .reshape(t_global, h_local, head_dim)
        )
        offset = 3 * head_dim
        q_scale = (
            received[..., offset : offset + scale_bytes]
            .contiguous()
            .view(scale_dtype)
            .reshape(t_global, h_local, head_dim // 64, 2)
        )
        offset += scale_bytes
        k_scale = (
            received[..., offset : offset + scale_bytes]
            .contiguous()
            .view(scale_dtype)
            .reshape(t_global, h_local, head_dim // 64, 2)
        )
        offset += scale_bytes
        v_scale = (
            received[..., offset : offset + scale_bytes]
            .transpose(1, 2)
            .contiguous()
            .reshape(batch, h_local, s_global // 64, head_dim, 2)
            .transpose(1, 2)
            .contiguous()
            .reshape(batch * (s_global // 64), h_local, head_dim, 2)
            .view(scale_dtype)
        )

        actual_seq_len = [s_global * i for i in range(1, batch + 1)]
        logger.info_once(
            "Using zero-dequantization MXFP8 Ulysses Ascend Flash Attention."
        )
        output = self._impl._run_mxfp8_attention_quantized(
            q_fp8,
            k_fp8,
            v_fp8,
            q_scale,
            k_scale,
            v_scale,
            actual_seq_qlen=actual_seq_len,
            actual_seq_kvlen=actual_seq_len,
            out_dtype=self._out_dtype,
        )
        return output.reshape(batch, s_global, h_local, head_dim)

    def _attend_straddle(self, received: torch.Tensor) -> torch.Tensor:
        _, s_global, h_local, _ = received.shape
        world = self._world
        s_local = s_global // world
        head_dim = self._head_dim
        scale_bytes = self._scale_bytes
        elem_bytes = self._out_dtype.itemsize
        quant_dtype = torch.float8_e4m3fn
        scale_dtype = torch.float8_e8m0fnu

        recv_flat = received.view(world, h_local, s_local * self.record_bytes)
        pos = 0
        n_qk = s_local * head_dim
        q_fp8 = (
            recv_flat[..., pos : pos + n_qk]
            .reshape(world, h_local, s_local, head_dim)
            .transpose(1, 2)
            .contiguous()
            .reshape(s_global, h_local, head_dim)
            .view(quant_dtype)
        )
        pos += n_qk
        k_fp8 = (
            recv_flat[..., pos : pos + n_qk]
            .reshape(world, h_local, s_local, head_dim)
            .transpose(1, 2)
            .contiguous()
            .reshape(s_global, h_local, head_dim)
            .view(quant_dtype)
        )
        pos += n_qk
        n_qks = s_local * scale_bytes
        q_scale = (
            recv_flat[..., pos : pos + n_qks]
            .reshape(world, h_local, s_local, head_dim // 64, 2)
            .transpose(1, 2)
            .contiguous()
            .reshape(s_global, h_local, head_dim // 64, 2)
            .view(scale_dtype)
        )
        pos += n_qks
        k_scale = (
            recv_flat[..., pos : pos + n_qks]
            .reshape(world, h_local, s_local, head_dim // 64, 2)
            .transpose(1, 2)
            .contiguous()
            .reshape(s_global, h_local, head_dim // 64, 2)
            .view(scale_dtype)
        )
        pos += n_qks

        total_v_blocks = (s_global + 63) // 64
        v_fp8_u8 = torch.empty(
            (s_global, h_local, head_dim), dtype=torch.uint8, device=received.device
        )
        v_scale_u8 = torch.empty(
            (total_v_blocks, h_local, head_dim, 2),
            dtype=torch.uint8,
            device=received.device,
        )
        leads: dict[int, torch.Tensor] = {}
        trails: dict[int, torch.Tensor] = {}

        for src_rank in range(world):
            lead_len, mid_len, trail_len, mid_blocks = _mxfp8_v_straddle_layout(
                src_rank, world, s_local
            )
            g_start = src_rank * s_local
            g_end = g_start + s_local
            p = pos

            n_vmid = mid_len * head_dim
            v_mid_fp8 = (
                recv_flat[src_rank, :, p : p + n_vmid]
                .reshape(h_local, mid_len, head_dim)
                .transpose(0, 1)
            )
            v_fp8_u8[g_start + lead_len : g_end - trail_len].copy_(v_mid_fp8)
            p += n_vmid

            n_vscale = mid_blocks * head_dim * 2
            v_mid_scale = (
                recv_flat[src_rank, :, p : p + n_vscale]
                .reshape(h_local, mid_blocks, head_dim, 2)
                .transpose(0, 1)
            )
            blk_start = (g_start + lead_len) // 64
            v_scale_u8[blk_start : blk_start + mid_blocks].copy_(v_mid_scale)
            p += n_vscale

            if lead_len > 0:
                n_lead = lead_len * head_dim * elem_bytes
                leads[src_rank] = (
                    recv_flat[src_rank, :, p : p + n_lead]
                    .reshape(h_local, lead_len, head_dim * elem_bytes)
                    .transpose(0, 1)
                    .contiguous()
                    .view(self._out_dtype)
                    .reshape(lead_len, h_local, head_dim)
                )
                p += n_lead
            if trail_len > 0:
                n_trail = trail_len * head_dim * elem_bytes
                trails[src_rank] = (
                    recv_flat[src_rank, :, p : p + n_trail]
                    .reshape(h_local, trail_len, head_dim * elem_bytes)
                    .transpose(0, 1)
                    .contiguous()
                    .view(self._out_dtype)
                    .reshape(trail_len, h_local, head_dim)
                )

        boundary_blocks: list[tuple[int, torch.Tensor]] = []
        for b in range(1, world):
            if (b - 1) in trails and b in leads:
                blk_idx = (b * s_local) // 64
                boundary_blocks.append(
                    (blk_idx, torch.cat((trails[b - 1], leads[b]), dim=0))
                )

        if boundary_blocks:
            stacked = torch.cat([t for _, t in boundary_blocks], dim=0).contiguous()
            b_fp8, b_scale = dynamic_mx_quant(
                stacked, dst_type=quant_dtype, axis=self._impl._MXFP8_V_QUANT_AXIS
            )
            b_fp8_u8 = b_fp8.view(torch.uint8)
            b_scale_u8 = b_scale.view(torch.uint8)
            for idx, (blk_idx, _) in enumerate(boundary_blocks):
                tok_start = blk_idx * 64
                v_fp8_u8[tok_start : tok_start + 64].copy_(
                    b_fp8_u8[idx * 64 : (idx + 1) * 64]
                )
                v_scale_u8[blk_idx : blk_idx + 1].copy_(b_scale_u8[idx : idx + 1])

        logger.info_once(
            "Using zero-dequantization MXFP8 Ulysses Ascend Flash Attention."
        )
        output = self._impl._run_mxfp8_attention_quantized(
            q_fp8,
            k_fp8,
            v_fp8_u8.view(quant_dtype),
            q_scale,
            k_scale,
            v_scale_u8.view(scale_dtype),
            actual_seq_qlen=[s_global],
            actual_seq_kvlen=[s_global],
            out_dtype=self._out_dtype,
        )
        return output.reshape(1, s_global, h_local, head_dim)


class AscendFAImpl(AttentionImpl):
    """Ascend FA with an optional MindIE-SD quantized attention delegate."""

    # FA v2 uses per-token-group quantization (mode 6) for Q/K and
    # per-channel-group quantization (mode 8) for V in the packed TND path.
    _MXFP8_LAYOUT = "TND"
    _MXFP8_QK_QUANT_AXIS = -1
    _MXFP8_V_QUANT_AXIS = 0
    _MXFP8_QK_QUANT_MODE = 6
    _MXFP8_V_QUANT_MODE = 8

    # Online Q/K rotations are deterministic CPU FP32 tensors shared
    # by all backend instances and keyed by head size. Applying the same
    # orthogonal matrix R preserves scores:
    # (Q @ R) @ (K @ R).T = Q @ R @ R.T @ K.T = Q @ K.T.
    # Offline checkpoint rotations do not use this generated-matrix cache.
    _rot_matrices: ClassVar[dict[int, torch.Tensor]] = {}

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool,
        softmax_scale: float,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        self.causal = causal
        self.softmax_scale = softmax_scale
        self._head_size = head_size
        self._extra_impl_args = extra_impl_args
        self._sd_metadata = None
        self._sd_executor = None
        quant_config = extra_impl_args.get("quant_config")
        self._mxfp8_requested = (
            quant_config is not None
            and envs.SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION
            and type(quant_config).__name__ in ("MXFP8Config", "ModelSlimConfig")
        )
        self._quant_scheme = resolve_mx_fa_scheme(quant_config)
        self.use_offline_qk_rotation = (
            quant_config.use_offline_qk_rotation
            if hasattr(quant_config, "use_offline_qk_rotation")
            else False
        )
        self._is_cross_attention = bool(
            extra_impl_args.get("is_cross_attention", False)
        )
        if self._quant_scheme is not None:
            self._mxfp8_head_chunk_size = envs.SGLANG_DIFFUSION_MXFP8_FA_HEAD_CHUNK_SIZE
            self._rot_device: torch.Tensor | None = None
            if not self.use_offline_qk_rotation:
                self._ensure_rot_matrix(head_size)

    def _resolve_metadata(self, attn_metadata) -> AscendFAMetadata | None:
        if self._is_cross_attention:
            return None
        if attn_metadata is None:
            context = get_forward_context_or_none()
            attn_metadata = context.attn_metadata if context is not None else None
        return attn_metadata if isinstance(attn_metadata, AscendFAMetadata) else None

    def _get_sd_executor(self, metadata: AscendFAMetadata | None):
        if metadata is None or metadata.precision in (None, "bf16"):
            return None
        if metadata != self._sd_metadata:
            config = {
                "precision": metadata.precision,
                "head_chunk_size": metadata.head_chunk_size,
            }
            if metadata.precision == "fp8":
                config["fp8_fa_mode"] = metadata.fp8_fa_mode
            if metadata.qk_rotation is not None:
                config["qk_rotation"] = metadata.qk_rotation
            executor = AscendQuantAttention(
                config,
                head_size=self._head_size,
                softmax_scale=self.softmax_scale,
                causal=self.causal,
                **self._extra_impl_args,
            )
            self._sd_executor = executor
            self._sd_metadata = metadata
        return self._sd_executor

    @classmethod
    def _ensure_rot_matrix(cls, head_size: int) -> None:
        if head_size in cls._rot_matrices:
            return
        generator = torch.Generator(device="cpu")
        generator.manual_seed(42)
        rotation, _ = torch.linalg.qr(
            torch.randn(
                head_size,
                head_size,
                generator=generator,
                device="cpu",
                dtype=torch.float32,
            )
        )
        cls._rot_matrices[head_size] = rotation

    def _get_rotation(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if (
            self._rot_device is None
            or self._rot_device.device != device
            or self._rot_device.dtype != dtype
        ):
            self._rot_device = self._rot_matrices[self._head_size].to(
                device=device, dtype=dtype
            )
        return self._rot_device

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
        return_softmax_lse: bool = False,
    ) -> torch.Tensor:
        metadata = self._resolve_metadata(attn_metadata)
        executor = self._get_sd_executor(metadata)
        if executor is not None:
            return executor.forward(
                query, key, value, attn_metadata, return_softmax_lse=return_softmax_lse
            )

        if (
            self._quant_scheme == "MXFP8"
            and (metadata is None or metadata.precision is None)
            and not self.causal
            and not self._is_cross_attention
            and query.shape[1:3] == key.shape[1:3]
            and key.shape == value.shape
            and query.shape[1] > 0
            and (query.shape[0] == 1 or query.shape[1] % 64 == 0)
        ):
            batch_size, query_length, num_heads, head_size = query.shape
            key_length = key.shape[1]
            actual_seq_qlen = [
                query_length * batch_index for batch_index in range(1, batch_size + 1)
            ]
            actual_seq_kvlen = [
                key_length * batch_index for batch_index in range(1, batch_size + 1)
            ]
            output = self._forward_mxfp8_tnd(
                query.reshape(-1, num_heads, head_size),
                key.reshape(-1, key.shape[2], head_size),
                value.reshape(-1, value.shape[2], head_size),
                actual_seq_qlen=actual_seq_qlen,
                actual_seq_kvlen=actual_seq_kvlen,
                return_softmax_lse=return_softmax_lse,
            )
            return output.reshape(batch_size, query_length, num_heads, head_size)

        mask = None
        num_heads, num_key_value_heads = query.shape[2], key.shape[2]
        if self.causal:
            seq_len = query.shape[1]
            mask = torch.triu(
                torch.ones(seq_len, seq_len, device=query.device), diagonal=1
            ).bool()[None]
        # transpose to bs, heads, seq_len, head_dim
        query = query.transpose(1, 2)
        key = key.transpose(1, 2).contiguous()
        value = value.transpose(1, 2).contiguous()
        output, lse = fused_infer_attention_score(
            query,
            key,
            value,
            num_heads=num_heads,
            num_key_value_heads=num_key_value_heads,
            scale=self.softmax_scale,
            input_layout="BNSD",
            softmax_lse_flag=return_softmax_lse,
            atten_mask=mask,
        )
        output = output.transpose(1, 2)
        if return_softmax_lse:
            return output, lse.squeeze(-1)
        return output

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
        attn_metadata: AscendFAMetadata | None = None,
    ) -> torch.Tensor:
        metadata = self._resolve_metadata(attn_metadata)
        executor = self._get_sd_executor(metadata)
        if executor is not None:
            return executor.forward_varlen(
                query,
                key,
                value,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                cu_seqlens_host=cu_seqlens_host,
            )

        del max_seqlen
        if (
            self._quant_scheme == "MXFP8"
            and (metadata is None or metadata.precision is None)
            and not self.causal
            and not self._is_cross_attention
            and query.shape == key.shape
            and key.shape == value.shape
            and query.shape[0] > 0
        ):
            boundaries = _packed_boundaries(
                cu_seqlens, cu_seqlens_host, query.shape[0], "cu_seqlens"
            )
            nonempty_segments = [
                (start, stop) for start, stop in pairwise(boundaries) if stop > start
            ]
            if not nonempty_segments:
                return torch.empty_like(query)
            if len(nonempty_segments) == 1 or all(
                (stop - start) % 64 == 0 for start, stop in nonempty_segments
            ):
                actual_seq_lengths = [stop for _, stop in nonempty_segments]
                return self._forward_mxfp8_tnd(
                    query,
                    key,
                    value,
                    actual_seq_qlen=actual_seq_lengths,
                    actual_seq_kvlen=actual_seq_lengths,
                )

        if self.causal:
            bounds = (
                cu_seqlens_host
                if cu_seqlens_host is not None
                else tuple(int(item) for item in cu_seqlens.tolist())
            )
            output = torch.empty_like(query)
            for start, stop in pairwise(bounds):
                if start == stop:
                    continue
                segment = self.forward(
                    query[start:stop].unsqueeze(0),
                    key[start:stop].unsqueeze(0),
                    value[start:stop].unsqueeze(0),
                    attn_metadata,
                )
                output[start:stop].copy_(segment[0])
            return output

        return fused_infer_attention_varlen(
            query,
            key,
            value,
            cu_seqlens,
            cu_seqlens,
            cu_seqlens_q_host=cu_seqlens_host,
            cu_seqlens_k_host=cu_seqlens_host,
            softmax_scale=self.softmax_scale,
        )

    def _forward_mxfp8_tnd(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        actual_seq_qlen: Sequence[int],
        actual_seq_kvlen: Sequence[int],
        return_softmax_lse: bool = False,
    ) -> torch.Tensor:
        if return_softmax_lse:
            raise NotImplementedError(
                "MXFP8 attention does not support returning softmax LSE"
            )

        logger.info_once("Using MXFP8 quantized Ascend Flash Attention.")
        if not self.use_offline_qk_rotation:
            rotation = self._get_rotation(query.device, query.dtype)
            query = torch.matmul(query, rotation)
            key = torch.matmul(key, rotation)

        num_heads = query.shape[1]
        num_kv_heads = key.shape[1]
        if num_heads != num_kv_heads:
            raise NotImplementedError("MXFP8 attention currently requires MHA")

        head_chunk_size = self._mxfp8_head_chunk_size
        if head_chunk_size > 0 and num_heads > head_chunk_size:
            num_groups, remainder = divmod(num_heads, head_chunk_size)
            head_groups = [head_chunk_size] * num_groups
            if remainder:
                head_groups.append(remainder)
            outputs = [
                self._run_mxfp8_attention(
                    query_chunk,
                    key_chunk,
                    value_chunk,
                    actual_seq_qlen=actual_seq_qlen,
                    actual_seq_kvlen=actual_seq_kvlen,
                )
                for query_chunk, key_chunk, value_chunk in zip(
                    query.split(head_groups, dim=1),
                    key.split(head_groups, dim=1),
                    value.split(head_groups, dim=1),
                )
            ]
            return torch.cat(outputs, dim=1)

        return self._run_mxfp8_attention(
            query,
            key,
            value,
            actual_seq_qlen=actual_seq_qlen,
            actual_seq_kvlen=actual_seq_kvlen,
        )

    def ulysses_qkv_format(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        group,
    ) -> UlyssesQKVFormat | None:
        from sglang.multimodal_gen.runtime.layers.usp import (
            _is_stream_capturing,
            ulysses_group_agrees,
        )

        if not self._mxfp8_requested and self._quant_scheme != "MXFP8":
            return None
        if self.causal or self._is_cross_attention:
            return None
        metadata = self._resolve_metadata(None)
        if metadata is not None and metadata.precision is not None:
            return None
        if query.ndim != 4 or query.shape != key.shape or key.shape != value.shape:
            return None
        if query.dtype not in (torch.bfloat16, torch.float16) or not (
            query.dtype == key.dtype == value.dtype
        ):
            return None
        world = dist.get_world_size(group)
        batch, s_local, heads, head_dim = query.shape
        if (
            world <= 1
            or batch <= 0
            or s_local <= 0
            or heads <= 0
            or head_dim <= 0
            or heads % world != 0
            or head_dim % 64 != 0
            or _is_stream_capturing(query.device)
        ):
            return None
        if s_local % 64 != 0 and (batch != 1 or s_local < 128):
            return None
        if not ulysses_group_agrees(
            "ascend_fa_mxfp8", self._quant_scheme == "MXFP8", query.device
        ):
            return None
        rank = dist.get_rank(group) if s_local % 64 != 0 else 0
        return _AscendMXFP8UlyssesFormat(
            self,
            head_dim=head_dim,
            out_dtype=query.dtype,
            world=world,
            rank=rank,
            s_local=s_local,
        )

    def _run_mxfp8_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        actual_seq_qlen: Sequence[int],
        actual_seq_kvlen: Sequence[int],
    ) -> torch.Tensor:
        quant_dtype = torch.float8_e4m3fn
        query = query.contiguous()
        key = key.contiguous()
        value = value.contiguous()
        query_fp8, query_scale = dynamic_mx_quant(
            query, dst_type=quant_dtype, axis=self._MXFP8_QK_QUANT_AXIS
        )
        key_fp8, key_scale = dynamic_mx_quant(
            key, dst_type=quant_dtype, axis=self._MXFP8_QK_QUANT_AXIS
        )
        value_fp8, value_scale = dynamic_mx_quant(
            value, dst_type=quant_dtype, axis=self._MXFP8_V_QUANT_AXIS
        )
        return self._run_mxfp8_attention_quantized(
            query_fp8,
            key_fp8,
            value_fp8,
            query_scale,
            key_scale,
            value_scale,
            actual_seq_qlen=actual_seq_qlen,
            actual_seq_kvlen=actual_seq_kvlen,
            out_dtype=query.dtype,
        )

    def _run_mxfp8_attention_quantized(
        self,
        query_fp8: torch.Tensor,
        key_fp8: torch.Tensor,
        value_fp8: torch.Tensor,
        query_scale: torch.Tensor,
        key_scale: torch.Tensor,
        value_scale: torch.Tensor,
        *,
        actual_seq_qlen: Sequence[int],
        actual_seq_kvlen: Sequence[int],
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        num_heads = query_fp8.shape[1]
        num_kv_heads = key_fp8.shape[1]
        if num_heads != num_kv_heads:
            raise NotImplementedError("MXFP8 attention currently requires MHA")

        head_chunk_size = self._mxfp8_head_chunk_size
        if head_chunk_size > 0 and num_heads > head_chunk_size:
            num_groups, remainder = divmod(num_heads, head_chunk_size)
            head_groups = [head_chunk_size] * num_groups
            if remainder:
                head_groups.append(remainder)
            outputs = [
                self._invoke_mxfp8_fia_v2(
                    q_c.contiguous(),
                    k_c.contiguous(),
                    v_c.contiguous(),
                    qs_c.contiguous(),
                    ks_c.contiguous(),
                    vs_c.contiguous(),
                    actual_seq_qlen=actual_seq_qlen,
                    actual_seq_kvlen=actual_seq_kvlen,
                    out_dtype=out_dtype,
                )
                for q_c, k_c, v_c, qs_c, ks_c, vs_c in zip(
                    query_fp8.split(head_groups, dim=1),
                    key_fp8.split(head_groups, dim=1),
                    value_fp8.split(head_groups, dim=1),
                    query_scale.split(head_groups, dim=1),
                    key_scale.split(head_groups, dim=1),
                    value_scale.split(head_groups, dim=1),
                )
            ]
            return torch.cat(outputs, dim=1)

        return self._invoke_mxfp8_fia_v2(
            query_fp8,
            key_fp8,
            value_fp8,
            query_scale,
            key_scale,
            value_scale,
            actual_seq_qlen=actual_seq_qlen,
            actual_seq_kvlen=actual_seq_kvlen,
            out_dtype=out_dtype,
        )

    def _invoke_mxfp8_fia_v2(
        self,
        query_fp8: torch.Tensor,
        key_fp8: torch.Tensor,
        value_fp8: torch.Tensor,
        query_scale: torch.Tensor,
        key_scale: torch.Tensor,
        value_scale: torch.Tensor,
        *,
        actual_seq_qlen: Sequence[int],
        actual_seq_kvlen: Sequence[int],
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        quant_dtype = torch.float8_e4m3fn
        scale_dtype = torch.float8_e8m0fnu
        return fused_infer_attention_score_v2(
            query_fp8,
            key_fp8,
            value_fp8,
            input_layout=self._MXFP8_LAYOUT,
            num_query_heads=query_fp8.shape[1],
            num_key_value_heads=key_fp8.shape[1],
            softmax_scale=self.softmax_scale,
            dequant_scale_query=query_scale,
            dequant_scale_key=key_scale,
            dequant_scale_value=value_scale,
            actual_seq_qlen=actual_seq_qlen,
            actual_seq_kvlen=actual_seq_kvlen,
            sparse_mode=0,
            query_quant_mode=self._MXFP8_QK_QUANT_MODE,
            key_quant_mode=self._MXFP8_QK_QUANT_MODE,
            value_quant_mode=self._MXFP8_V_QUANT_MODE,
            query_dtype=quant_dtype,
            key_dtype=quant_dtype,
            value_dtype=quant_dtype,
            dequant_scale_query_dtype=scale_dtype,
            dequant_scale_key_dtype=scale_dtype,
            dequant_scale_value_dtype=scale_dtype,
            out_dtype=out_dtype,
        )[0]

    def forward_ring_kv_chunk(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one Ascend TND ring chunk and return LSE in ``[H, Tq]``."""
        metadata = self._resolve_metadata(None)
        if metadata is not None and metadata.precision not in (None, "bf16"):
            raise NotImplementedError("MindIE-SD attention does not support Ring/LSE")
        cu_seqlens_q = torch.tensor(
            [0, query.shape[0]], dtype=torch.int32, device=query.device
        )
        cu_seqlens_k = torch.tensor(
            [0, key.shape[0]], dtype=torch.int32, device=key.device
        )
        return fused_infer_attention_varlen(
            query,
            key,
            value,
            cu_seqlens_q,
            cu_seqlens_k,
            cu_seqlens_q_host=(0, query.shape[0]),
            cu_seqlens_k_host=(0, key.shape[0]),
            softmax_scale=self.softmax_scale,
            return_softmax_lse=True,
        )


class AscendQuantAttention:
    """Internal MindIE-SD FP8/MXFP8/MXFP4 implementation for Ascend FA."""

    _rot_matrices: ClassVar[dict[int, torch.Tensor]] = {}

    def __init__(
        self,
        config: dict,
        *,
        head_size: int,
        causal: bool,
        softmax_scale: float | None,
        **extra_impl_args,
    ) -> None:
        if causal:
            raise ValueError("Quantized Ascend FA does not support causal attention")
        if extra_impl_args.get("dropout_p", 0.0):
            raise ValueError("Quantized Ascend FA does not support attention dropout")
        self.precision = config["precision"]
        if not isinstance(self.precision, str) or not self.precision:
            raise ValueError("precision must be a non-empty string")
        # SD owns supported precisions, mode normalization and mode/head-size
        # constraints. Only reject options that this adapter would not forward.
        self.fp8_fa_mode = None
        if self.precision == "fp8":
            self.fp8_fa_mode = config.get("fp8_fa_mode", "HIGH_PRECISION")
        elif "fp8_fa_mode" in config:
            raise ValueError("fp8_fa_mode is only supported with precision=fp8")
        self.head_chunk_size = config.get("head_chunk_size", 4)
        if (
            isinstance(self.head_chunk_size, bool)
            or not isinstance(self.head_chunk_size, Integral)
            or self.head_chunk_size < 0
        ):
            raise ValueError("head_chunk_size must be a non-negative integer")
        offline_rotation = getattr(
            extra_impl_args.get("quant_config"), "use_offline_qk_rotation", False
        )
        self.qk_rotation = config.get("qk_rotation", not offline_rotation)
        if not isinstance(self.qk_rotation, bool):
            raise ValueError("qk_rotation must be a boolean")
        if offline_rotation and self.qk_rotation:
            raise ValueError("qk_rotation=true conflicts with offline Q/K rotation")

        self.head_size = head_size
        self.softmax_scale = head_size**-0.5 if softmax_scale is None else softmax_scale
        self.packed_trailing_padding = bool(
            extra_impl_args.get("packed_trailing_padding", False)
        )
        self._rot_device: torch.Tensor | None = None
        if self.qk_rotation:
            self._ensure_rot_matrix(head_size)
        self._quant_attention = load_mindiesd_quant_attention()
        logger.info_once(
            f"Using Ascend FA: provider=mindiesd, precision={self.precision}, "
            f"fp8_fa_mode={self.fp8_fa_mode}, qk_rotation={self.qk_rotation}, "
            f"head_chunk_size={self.head_chunk_size}"
        )

    @classmethod
    def _ensure_rot_matrix(cls, head_size: int) -> None:
        if head_size not in cls._rot_matrices:
            # Match AscendFAImpl without changing its implementation or global RNG.
            generator = torch.Generator(device="cpu").manual_seed(42)
            rotation, _ = torch.linalg.qr(
                torch.randn(
                    head_size,
                    head_size,
                    generator=generator,
                    device="cpu",
                    dtype=torch.float32,
                )
            )
            cls._rot_matrices[head_size] = rotation

    def _get_rotation(self, query: torch.Tensor) -> torch.Tensor | None:
        if not self.qk_rotation:
            return None
        if (
            self._rot_device is None
            or self._rot_device.device != query.device
            or self._rot_device.dtype != query.dtype
        ):
            self._rot_device = self._rot_matrices[self.head_size].to(
                device=query.device, dtype=query.dtype
            )
        return self._rot_device

    def _validate_adapter_inputs(self, query, key, value, *, ndim: int) -> None:
        # Validate only the adapter's layout/configuration and slicing contract.
        # SD owns dtype, device, GQA and K/V shape validation for each native call.
        layout = "BSND" if ndim == 4 else "TND"
        if any(t.ndim != ndim for t in (query, key, value)):
            raise ValueError(f"MindIE-SD attention requires {layout} Q/K/V")
        if query.shape[-1] != self.head_size:
            raise ValueError("Query head dimension must match configured head_size")
        # Check before slicing: extra K/V batches or tokens would otherwise be
        # discarded, hiding the mismatch from the public SD entry point.
        if any(t.shape[0] != query.shape[0] for t in (key, value)):
            raise ValueError("Q/K/V batch sizes or packed token counts must match")

    def _forward_dense(self, query, key, value) -> torch.Tensor:
        # Match native Ascend FA's MHA head chunking. Preserve SDK handling of
        # GQA and invalid K/V head counts instead of slicing away mismatches.
        if (
            0 < self.head_chunk_size < query.shape[2]
            and query.shape[2] == key.shape[2] == value.shape[2]
        ):
            return torch.cat(
                [
                    self._run_attention(q, k, v)
                    for q, k, v in zip(
                        query.split(self.head_chunk_size, dim=2),
                        key.split(self.head_chunk_size, dim=2),
                        value.split(self.head_chunk_size, dim=2),
                    )
                ],
                dim=2,
            )
        return self._run_attention(query, key, value)

    def _run_attention(self, query, key, value) -> torch.Tensor:
        rotation = self._get_rotation(query)
        options = {}
        if self.precision == "fp8":
            options["fp8_fa_mode"] = self.fp8_fa_mode
        # SD applies rotation exactly once, before quantization. Preserve its
        # output dtype, including the current MXFP4 kernel's BF16 output.
        return self._quant_attention(
            query,
            key,
            value,
            precision=self.precision,
            layout="BSND",
            scale=self.softmax_scale,
            q_rot=rotation,
            k_rot=rotation,
            pre_tokens=2147483647,
            next_tokens=2147483647,
            **options,
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
        *,
        return_softmax_lse: bool = False,
    ) -> torch.Tensor:
        if return_softmax_lse:
            raise NotImplementedError("MindIE-SD attention does not return softmax LSE")
        self._validate_adapter_inputs(query, key, value, ndim=4)
        # FP8 requires B=1. MXFP8 groups V over flattened B*S, so isolate
        # batches unless their sequence boundaries are aligned to 64 tokens.
        split_batch = self.precision == "fp8" or (
            self.precision == "mxfp8" and key.shape[1] % 64 != 0
        )
        # Send zero-batch inputs to SD validation instead of torch.cat([]).
        if not split_batch or query.shape[0] <= 1:
            return self._forward_dense(query, key, value)
        return torch.cat(
            [
                self._forward_dense(query[i : i + 1], key[i : i + 1], value[i : i + 1])
                for i in range(query.shape[0])
            ],
            dim=0,
        )

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        self._validate_adapter_inputs(query, key, value, ndim=3)
        if cu_seqlens.ndim != 1 or cu_seqlens.dtype not in (torch.int32, torch.int64):
            raise ValueError("cu_seqlens must be a 1D int32 or int64 tensor")
        bounds = (
            tuple(cu_seqlens.tolist()) if cu_seqlens_host is None else cu_seqlens_host
        )
        if (
            len(bounds) < 2
            or len(bounds) != cu_seqlens.numel()
            or any(isinstance(x, bool) or not isinstance(x, Integral) for x in bounds)
            or bounds[0] != 0
            or bounds[-1] != query.shape[0]
            or any(start > stop for start, stop in zip(bounds[:-1], bounds[1:]))
        ):
            raise ValueError("cu_seqlens must monotonically cover all packed tokens")
        if (
            isinstance(max_seqlen, bool)
            or not isinstance(max_seqlen, Integral)
            or max_seqlen < 0
        ):
            raise ValueError("max_seqlen must be a non-negative integer")
        if self.packed_trailing_padding:
            used = trailing_padding_used_len(query.shape[0], max_seqlen, bounds)
            if used is not None:
                bounds = (0, used)
        if any(
            stop - start > max_seqlen for start, stop in zip(bounds[:-1], bounds[1:])
        ):
            raise ValueError("Packed sequence length exceeds max_seqlen")

        output = None
        for start, stop in zip(bounds[:-1], bounds[1:]):
            if start == stop:
                continue
            segment = self._forward_dense(
                query[start:stop].unsqueeze(0),
                key[start:stop].unsqueeze(0),
                value[start:stop].unsqueeze(0),
            )
            if output is None:
                output = segment.new_zeros(query.shape)
            output[start:stop].copy_(segment[0])
        return torch.zeros_like(query) if output is None else output

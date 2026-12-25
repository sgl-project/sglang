# SPDX-License-Identifier: Apache-2.0
"""SANA-WM self-attention, camera conditioning and text cross-attention."""

from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.kernels.ops import diffusion as diffusion_ops
from sglang.kernels.ops.diffusion import BitExactFusionGate
from sglang.multimodal_gen.runtime.layers.attention import LocalAttention
from sglang.multimodal_gen.runtime.models.dits.sana_blocks.cache import (
    _CACHE_TYPE_CONCAT,
    _CACHE_TYPE_STATE,
    _SLOT_CAM_K,
    _SLOT_CAM_V,
    _SLOT_K,
    _SLOT_SHORTCONV,
    _SLOT_TYPE_FLAG,
    _SLOT_V,
    _tensor_cache_key,
)
from sglang.multimodal_gen.runtime.models.dits.sana_blocks.camera import (
    _downscale_to_reference_rms,
)
from sglang.multimodal_gen.runtime.models.dits.sana_blocks.chunks import (
    _sana_wm_chunked_attention,
    _sana_wm_padded_scale,
    _sana_wm_sdpa,
)
from sglang.multimodal_gen.runtime.models.dits.sana_blocks.gdn import (
    _compute_frame_gates,
    _gdn_scan_bidirectional,
    _gdn_scan_cached,
    _single_path_delta_scan_bidirectional,
    _single_path_delta_scan_cached,
)
from sglang.multimodal_gen.runtime.models.dits.sana_blocks.layers import _RMSNorm
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)

logger = init_logger(__name__)

_SANA_WM_TEMPORAL_K = BitExactFusionGate(
    "SANA-WM dense temporal K filter", per_signature=True
)
_SANA_WM_TRITON_GDN_DISABLED_REASON: Optional[str] = None
_SANA_WM_TRITON_GDN_FALLBACK_LOGGED = False
_SANA_WM_TRITON_CAM_GDN_DISABLED_REASON: Optional[str] = None
_SANA_WM_TRITON_CAM_GDN_FALLBACK_LOGGED = False


def _log_sana_wm_triton_gdn_fallback(reason: str) -> None:
    global _SANA_WM_TRITON_GDN_FALLBACK_LOGGED
    if not _SANA_WM_TRITON_GDN_FALLBACK_LOGGED:
        logger.warning(
            "SANA-WM Triton GDN fast path is unavailable; falling back to torch "
            "GDN scan. reason=%s",
            reason,
        )
        _SANA_WM_TRITON_GDN_FALLBACK_LOGGED = True


def _log_sana_wm_triton_cam_gdn_fallback(reason: str) -> None:
    global _SANA_WM_TRITON_CAM_GDN_FALLBACK_LOGGED
    if not _SANA_WM_TRITON_CAM_GDN_FALLBACK_LOGGED:
        logger.warning(
            "SANA-WM Triton camera GDN fast path is unavailable; falling back "
            "to torch camera scan. reason=%s",
            reason,
        )
        _SANA_WM_TRITON_CAM_GDN_FALLBACK_LOGGED = True


class _ShortConvolution(nn.Module):
    """Depth-wise causal Conv1d along the temporal axis.

    Weight shape ``(hidden_size, 1, K)`` (groups=hidden_size). Input is
    ``(B, T, C)`` with causal padding of ``K-1`` on the left.
    """

    def __init__(self, hidden_size: int, kernel_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.zeros(hidden_size, 1, kernel_size))
        # identity init: last tap = 1. The released SANA-WM checkpoint has no
        # ShortConvolution bias, so keep this module bias-free.
        with torch.no_grad():
            self.weight[:, 0, -1] = 1.0

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None]:
        # x: (B, T, C) -> (B, C, T) for conv1d
        x_bct = x.transpose(1, 2)
        x_pad = F.pad(x_bct, (self.kernel_size - 1, 0))
        y = F.conv1d(x_pad, self.weight, bias=None, groups=self.hidden_size)
        return y.transpose(1, 2), None


def _bidirectional_short_conv(
    x: torch.Tensor,  # (B*S, T, C)
    conv: _ShortConvolution,
) -> torch.Tensor:
    """Forward + backward causal pass minus the shared center tap (symmetric/non-causal filter)."""
    y_fwd, _ = conv(x)
    y_bwd, _ = conv(x.flip(1))
    y_bwd = y_bwd.flip(1)
    w_center = conv.weight[:, 0, -1]  # (C,)
    center = x * w_center.view(1, 1, -1)
    return (y_fwd + y_bwd - center).to(x.dtype)


def _temporal_short_conv_cached(
    x: torch.Tensor,  # (B, N=T*S, C)
    conv: "_ShortConvolution",
    HW: Tuple[int, int, int],
    *,
    prefix: Optional[torch.Tensor] = None,
    save_prefix: bool = True,
    bidirectional: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Chunk-causal short conv on K for streaming `forward_long` (cache slot 4).

    The FORWARD (causal) pass prepends the previous chunk's last ``kernel-1``
    frames so it stays continuous across chunks; the BACKWARD pass (when
    ``bidirectional``) is recomputed intra-chunk. The last ``kernel-1`` input
    frames are returned as the next chunk's ``prefix``. A single chunk with no
    prefix reduces to ``_bidirectional_short_conv``.
    """
    B, N, C = x.shape
    T, H, W = HW
    S = H * W
    pad = conv.kernel_size - 1
    xt = x.view(B, T, S, C).permute(0, 2, 1, 3).contiguous().reshape(B * S, T, C)

    if prefix is not None:
        prefix = prefix.to(device=xt.device, dtype=xt.dtype)
        y_fwd, _ = conv(torch.cat([prefix, xt], dim=1))
        y_fwd = y_fwd[:, -T:]
    else:
        y_fwd, _ = conv(xt)

    if bidirectional:
        y_bwd, _ = conv(xt.flip(1))
        y_bwd = y_bwd.flip(1)
        center = xt * conv.weight[:, 0, -1].view(1, 1, -1)
        y = (y_fwd + y_bwd - center).to(xt.dtype)
    else:
        y = y_fwd.to(xt.dtype)

    new_prefix = xt[:, -pad:].detach().clone() if (save_prefix and pad > 0) else prefix
    y = y.reshape(B, S, T, C).permute(0, 2, 1, 3).reshape(B, N, C)
    return y, new_prefix


def _slice_rope_to_current_chunk(
    rotary_emb: Optional[torch.Tensor], current_tokens: int
) -> Optional[torch.Tensor]:
    """Defensive no-op: keep the trailing ``current_tokens`` of a RoPE table.

    ``forward_long`` builds ``freqs`` windowed to exactly the chunk, so this is
    a no-op there; it only trims if a caller hands in a wider table."""
    if rotary_emb is None or rotary_emb.shape[-2] == current_tokens:
        return rotary_emb
    return rotary_emb[..., -current_tokens:, :]


def _apply_rotary_emb_dn(
    hidden_states: torch.Tensor, freqs: torch.Tensor
) -> torch.Tensor:
    """Apply complex RoPE to a tensor of shape ``(B, H, D, N)`` (GDN layout).

    ``freqs`` is complex with shape ``(1, 1, N, D/2)``.
    """
    # (B, H, D, N) -> (B, H, N, D)
    x = hidden_states.permute(0, 1, 3, 2).to(torch.float64).contiguous()
    x_c = torch.view_as_complex(x.unflatten(-1, (-1, 2)))
    y = torch.view_as_real(x_c * freqs).flatten(-2, -1)
    return y.permute(0, 1, 3, 2).type_as(hidden_states)


def _apply_rotary_emb_bhnd(
    hidden_states: torch.Tensor, freqs: torch.Tensor
) -> torch.Tensor:
    """Apply complex RoPE to ``(B, H, N, D)`` (softmax attention layout)."""
    x = hidden_states.to(torch.float64).contiguous()
    x_c = torch.view_as_complex(x.unflatten(-1, (-1, 2)))
    y = torch.view_as_real(x_c * freqs).flatten(-2, -1)
    return y.type_as(hidden_states)


class BidirectionalGDNUCPESinglePathLiteLA(nn.Module):
    """Bidirectional GDN main branch + UCPE camera branch (single-path
    output: ``main + out_proj_cam(cam_raw)`` then shared output gate +
    shared output projection).
    """

    def __init__(
        self,
        in_dim: int,
        heads: int,
        head_dim: int,
        qk_norm: bool = True,
        conv_kernel_size: int = 4,
        k_conv_only: bool = True,
        eps: float = 1e-8,
        softmax_main: bool = False,
        update_rule: str = "torch_chunk",
        cam_update_rule: str = "torch_chunk",
        chunk_gdn_chunk_size: int = 21,
        use_chunked_softmax_attention: bool = False,
        gdn_backend: str = "auto",
    ) -> None:
        super().__init__()
        out_dim = heads * head_dim
        assert out_dim == in_dim, (
            f"in_dim ({in_dim}) must equal heads*head_dim ({out_dim})"
        )
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.heads = heads
        self.dim = head_dim
        self.eps = eps
        self.softmax_main = softmax_main
        self.update_rule = update_rule
        self.cam_update_rule = cam_update_rule
        self.chunk_gdn_chunk_size = chunk_gdn_chunk_size
        self.use_chunked_softmax_attention = use_chunked_softmax_attention
        self.gdn_backend = gdn_backend
        if self.update_rule not in ("torch_chunk", "torch_recurrent"):
            raise ValueError(f"Unsupported SANA-WM update_rule: {self.update_rule}")
        if self.cam_update_rule not in ("torch_chunk", "torch_recurrent"):
            raise ValueError(
                f"Unsupported SANA-WM cam_update_rule: {self.cam_update_rule}"
            )
        if self.gdn_backend not in ("auto", "torch", "triton"):
            raise ValueError(
                "Unsupported SANA-WM gdn_backend: "
                f"{self.gdn_backend}. Expected one of auto, torch, triton."
            )

        # Fused QKV + output proj (proj shared with cam branch).
        self.qkv = nn.Linear(in_dim, 3 * out_dim, bias=False)
        self.proj = nn.Linear(out_dim, out_dim, bias=True)

        if qk_norm:
            self.q_norm = _RMSNorm(in_dim, eps=1e-5)
            self.k_norm = _RMSNorm(in_dim, eps=1e-5)
            self.q_norm_cam = _RMSNorm(in_dim, eps=1e-5)
            self.k_norm_cam = _RMSNorm(in_dim, eps=1e-5)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
            self.q_norm_cam = nn.Identity()
            self.k_norm_cam = nn.Identity()

        # Also held by the softmax variant for state_dict compat.
        self.beta_proj = nn.Linear(in_dim, heads, bias=True)
        self.gate_proj = nn.Linear(in_dim, heads, bias=True)
        self.A_log = nn.Parameter(torch.log(torch.empty(heads).uniform_(0, 16)))
        self.dt_bias = nn.Parameter(torch.full((heads,), -5.0))
        self.register_buffer("recall_gate", torch.zeros(1))
        self.output_gate = nn.Linear(in_dim, out_dim, bias=True)

        # Short convs on K (k_conv_only=True). The upstream softmax variant
        # ``BidirectionalSoftmaxUCPESinglePathLiteLA`` does NOT carry these
        # short convs in either the main or the cam branch, so the released
        # checkpoint has no conv_k/conv_k_cam tensors for softmax blocks
        # (indices {3, 7, 11, 15, 19} when softmax_every_n=4). Creating them
        # here would leave the loader staring at missing checkpoint keys it
        # cannot synthesize. Skip creation when softmax_main=True.
        if conv_kernel_size > 0 and not softmax_main:
            self.conv_k = _ShortConvolution(out_dim, conv_kernel_size)
            if not k_conv_only:
                self.conv_q = _ShortConvolution(out_dim, conv_kernel_size)
                self.conv_v = _ShortConvolution(out_dim, conv_kernel_size)
            else:
                self.conv_q = None
                self.conv_v = None
        else:
            self.conv_k = self.conv_q = self.conv_v = None
        self.conv_kernel_size = conv_kernel_size
        self.k_conv_only = k_conv_only

        # Camera branch: separate QKV + zero-init output proj + separate K
        # ShortConvolution. Both branches share ``proj``.
        self.q_proj_cam = nn.Linear(in_dim, out_dim, bias=True)
        self.k_proj_cam = nn.Linear(in_dim, out_dim, bias=True)
        self.v_proj_cam = nn.Linear(in_dim, out_dim, bias=True)
        self.out_proj_cam = nn.Linear(out_dim, out_dim, bias=True)
        nn.init.zeros_(self.out_proj_cam.weight)
        nn.init.zeros_(self.out_proj_cam.bias)
        if conv_kernel_size > 0 and not softmax_main:
            self.conv_k_cam = _ShortConvolution(out_dim, conv_kernel_size)
            if not k_conv_only:
                self.conv_q_cam = _ShortConvolution(out_dim, conv_kernel_size)
                self.conv_v_cam = _ShortConvolution(out_dim, conv_kernel_size)
            else:
                self.conv_q_cam = None
                self.conv_v_cam = None
        else:
            self.conv_k_cam = self.conv_q_cam = self.conv_v_cam = None

        # Softmax-variant blocks route attention through SGLang's pluggable
        # backend (FA3 / FlashInfer / Triton / SDPA). GDN blocks compute
        # attention via the scan path and don't go through this.
        if softmax_main:
            self.softmax_attn = LocalAttention(
                num_heads=heads,
                head_size=head_dim,
                capture_dense_attention=True,
            )
        self._triton_rope_tables_cache: Optional[
            Tuple[Tuple, Tuple[torch.Tensor, torch.Tensor]]
        ] = None
        self._triton_norm_weights_cache: Optional[
            Tuple[Tuple, Tuple[torch.Tensor, torch.Tensor]]
        ] = None
        self._cam_qkv_params_cache: Optional[
            Tuple[Tuple, Tuple[torch.Tensor, torch.Tensor]]
        ] = None

    # ------------------------------------------------------------------ #

    @staticmethod
    def _temporal_short_conv(
        x: torch.Tensor,  # (B, N, C)
        conv: _ShortConvolution,
        HW: Tuple[int, int, int],
        bidirectional: bool = True,
    ) -> torch.Tensor:
        B, N, C = x.shape
        T, H, W = HW
        S = H * W
        # (B, T, S, C) -> (B*S, T, C): T onto the time axis for the conv.
        y = x.view(B, T, S, C).permute(0, 2, 1, 3).contiguous().reshape(B * S, T, C)
        if bidirectional:
            y = _bidirectional_short_conv(y, conv)
        else:
            y, _ = conv(y)
        # back to (B, T*S, C)
        return y.reshape(B, S, T, C).permute(0, 2, 1, 3).reshape(B, N, C)

    # ------------------------------------------------------------------ #

    def _dense_temporal_k(
        self, x: torch.Tensor, conv: _ShortConvolution, HW: Tuple[int, int, int]
    ) -> torch.Tensor:
        def reference():
            return self._temporal_short_conv(x, conv, HW, bidirectional=True)

        if (
            not x.is_cuda
            or x.dtype != torch.bfloat16
            or x.stride(-1) != 1
            or x.numel() == 0
            or type(conv) is not _ShortConvolution
            or conv.kernel_size != 4
            or conv.weight.dtype != x.dtype
            or not conv.weight.is_contiguous()
            or "forward" in vars(conv)
            or conv._compiled_call_impl is not None
            or conv._forward_pre_hooks
            or conv._forward_hooks
            or nn.modules.module._global_forward_pre_hooks
            or nn.modules.module._global_forward_hooks
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or not current_arch().is_sm_at_least(10)
        ):
            return reference()
        return _SANA_WM_TEMPORAL_K.run(
            lambda: diffusion_ops.sana_wm_bidirectional_short_conv(x, conv.weight, HW),
            reference,
            sig=(
                x.shape,
                x.stride(),
                x.device,
                tuple(HW),
                torch.backends.cudnn.enabled,
                torch.backends.cudnn.deterministic,
                torch.backends.cudnn.benchmark,
                torch.backends.cudnn.allow_tf32,
            ),
            logger=logger,
        )

    def _get_cam_qkv_params(self) -> Tuple[torch.Tensor, torch.Tensor]:
        weights = (
            self.q_proj_cam.weight,
            self.k_proj_cam.weight,
            self.v_proj_cam.weight,
        )
        biases = (
            self.q_proj_cam.bias,
            self.k_proj_cam.bias,
            self.v_proj_cam.bias,
        )
        if torch.is_grad_enabled():
            return torch.cat(weights, dim=0), torch.cat(biases, dim=0)

        key = (
            "cam_qkv_params",
            tuple(_tensor_cache_key(weight) for weight in weights),
            tuple(_tensor_cache_key(bias) for bias in biases),
        )
        cached = self._cam_qkv_params_cache
        if cached is not None and cached[0] == key:
            return cached[1]

        params = (
            torch.cat(weights, dim=0).contiguous(),
            torch.cat(biases, dim=0).contiguous(),
        )
        self._cam_qkv_params_cache = (key, params)
        return params

    def _cam_qkv(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv_weight, qkv_bias = self._get_cam_qkv_params()
        return F.linear(x, qkv_weight, qkv_bias).chunk(3, dim=-1)

    # ------------------------------------------------------------------ #

    def _triton_gdn_unavailable_reason(
        self,
        qkv: torch.Tensor,
        beta: torch.Tensor,
        decay: torch.Tensor,
        HW: Tuple[int, int, int],
    ) -> Optional[str]:
        if self.gdn_backend == "torch":
            return "gdn_backend=torch"
        if _SANA_WM_TRITON_GDN_DISABLED_REASON is not None:
            return _SANA_WM_TRITON_GDN_DISABLED_REASON
        if self.training or torch.is_grad_enabled():
            return "requires eval/inference mode"
        if not qkv.is_cuda:
            return "requires CUDA tensor"
        if qkv.dtype not in (torch.float16, torch.bfloat16):
            return f"requires fp16/bf16 qkv, got {qkv.dtype}"
        if not qkv.is_contiguous():
            return "qkv must be contiguous"
        if beta.ndim != 4:
            return f"requires beta shape (B, H, T, S), got {tuple(beta.shape)}"

        B, N, three, heads, head_dim = qkv.shape
        T, H_sp, W_sp = HW
        S = H_sp * W_sp
        if three != 3:
            return f"requires qkv third dim=3, got {three}"
        if N != T * S:
            return f"requires N=T*S, got N={N}, T*S={T * S}"
        if head_dim > 128:
            return f"requires head_dim <= 128, got {head_dim}"
        if beta.shape != (B, heads, T, S):
            return f"requires beta shape {(B, heads, T, S)}, got {tuple(beta.shape)}"
        if decay.shape != (B, heads, T):
            return f"requires decay shape {(B, heads, T)}, got {tuple(decay.shape)}"
        if not hasattr(self.q_norm, "weight") or not hasattr(self.k_norm, "weight"):
            return "requires learned q/k RMSNorm weights"
        return None

    def _get_triton_norm_weights(self) -> Tuple[torch.Tensor, torch.Tensor]:
        q_weight = self.q_norm.weight
        k_weight = self.k_norm.weight
        key = (
            "triton_norm_weights",
            _tensor_cache_key(q_weight),
            _tensor_cache_key(k_weight),
        )
        cached = self._triton_norm_weights_cache
        if cached is not None and cached[0] == key:
            return cached[1]

        weights = (
            q_weight.float().contiguous(),
            k_weight.float().contiguous(),
        )
        self._triton_norm_weights_cache = (key, weights)
        return weights

    def _get_triton_rope_tables(
        self,
        prepare_rope_tables: Callable,
        rotary_emb: Optional[torch.Tensor],
        *,
        N: int,
        head_dim: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # The eager cache only owns the last grid's tables. Record their
        # construction in the graph so another resolution cannot free them.
        if is_in_breakable_cuda_graph():
            return prepare_rope_tables(rotary_emb, N, head_dim, device)

        key = (
            "triton_rope_tables",
            N,
            head_dim,
            str(device),
            None if rotary_emb is None else _tensor_cache_key(rotary_emb),
        )
        cached = self._triton_rope_tables_cache
        if cached is not None and cached[0] == key:
            return cached[1]

        tables = prepare_rope_tables(rotary_emb, N, head_dim, device)
        self._triton_rope_tables_cache = (key, tables)
        return tables

    def _maybe_main_branch_triton_gdn(
        self,
        qkv: torch.Tensor,
        beta: torch.Tensor,
        decay: torch.Tensor,
        HW: Tuple[int, int, int],
        rotary_emb: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        global _SANA_WM_TRITON_GDN_DISABLED_REASON

        reason = self._triton_gdn_unavailable_reason(qkv, beta, decay, HW)
        if reason is not None:
            if self.gdn_backend == "triton":
                raise RuntimeError(f"SANA-WM Triton GDN backend unavailable: {reason}")
            return None

        try:
            from sglang.kernels.ops.diffusion import (
                fused_bigdn_func,
                fused_qk_inv_rms,
                prepare_rope_tables,
            )

            B, N, _, heads, head_dim = qkv.shape
            T, H_sp, W_sp = HW
            S = H_sp * W_sp
            q_norm_weight, k_norm_weight = self._get_triton_norm_weights()
            norm_eps = float(getattr(self.q_norm, "eps", 1e-5))
            q_inv_rms, k_inv_rms = fused_qk_inv_rms(qkv, eps=norm_eps)
            rope_cos, rope_sin = self._get_triton_rope_tables(
                prepare_rope_tables,
                rotary_emb,
                N=N,
                head_dim=head_dim,
                device=qkv.device,
            )
            out = fused_bigdn_func(
                qkv,
                q_inv_rms,
                k_inv_rms,
                q_norm_weight=q_norm_weight,
                k_norm_weight=k_norm_weight,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                beta=beta.contiguous(),
                decay=decay.contiguous(),
                F=T,
                S=S,
                k_scale=(head_dim**-0.5) * (S**-0.5),
                eps=self.eps,
            )
            return out.reshape(B, N, heads * head_dim)
        except Exception as exc:
            if self.gdn_backend == "triton":
                raise
            _SANA_WM_TRITON_GDN_DISABLED_REASON = str(exc)
            _log_sana_wm_triton_gdn_fallback(str(exc))
            return None

    # ------------------------------------------------------------------ #

    def _triton_cam_gdn_unavailable_reason(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        decay: torch.Tensor,
        HW: Tuple[int, int, int],
    ) -> Optional[str]:
        if self.gdn_backend == "torch":
            return "gdn_backend=torch"
        if _SANA_WM_TRITON_CAM_GDN_DISABLED_REASON is not None:
            return _SANA_WM_TRITON_CAM_GDN_DISABLED_REASON
        if self.training or torch.is_grad_enabled():
            return "requires eval/inference mode"
        if not q.is_cuda:
            return "requires CUDA tensor"
        if (
            q.dtype != torch.float32
            or k.dtype != torch.float32
            or v.dtype != torch.float32
        ):
            return f"requires fp32 q/k/v, got {q.dtype}/{k.dtype}/{v.dtype}"
        if not q.is_contiguous() or not k.is_contiguous() or not v.is_contiguous():
            return "q/k/v must be contiguous"
        if beta.ndim not in (3, 4):
            return f"requires beta rank 3 or 4, got {tuple(beta.shape)}"

        B, heads, head_dim, N = q.shape
        T, H_sp, W_sp = HW
        S = H_sp * W_sp
        if k.shape != q.shape or v.shape != q.shape:
            return f"q/k/v shape mismatch: {q.shape}/{k.shape}/{v.shape}"
        if N != T * S:
            return f"requires N=T*S, got N={N}, T*S={T * S}"
        if beta.ndim == 3 and beta.shape != (B, heads, T):
            return f"requires beta shape {(B, heads, T)}, got {tuple(beta.shape)}"
        if beta.ndim == 4 and beta.shape != (B, heads, T, S):
            return f"requires beta shape {(B, heads, T, S)}, got {tuple(beta.shape)}"
        if decay.shape != (B, heads, T):
            return f"requires decay shape {(B, heads, T)}, got {tuple(decay.shape)}"
        if head_dim > 128:
            return f"requires head_dim <= 128, got {head_dim}"
        return None

    def _maybe_cam_branch_triton_scan(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        decay: torch.Tensor,
        HW: Tuple[int, int, int],
    ) -> Optional[torch.Tensor]:
        global _SANA_WM_TRITON_CAM_GDN_DISABLED_REASON

        precheck_reason = None
        if self.gdn_backend == "torch":
            precheck_reason = "gdn_backend=torch"
        elif _SANA_WM_TRITON_CAM_GDN_DISABLED_REASON is not None:
            precheck_reason = _SANA_WM_TRITON_CAM_GDN_DISABLED_REASON
        elif self.training or torch.is_grad_enabled():
            precheck_reason = "requires eval/inference mode"
        elif not q.is_cuda:
            precheck_reason = "requires CUDA tensor"

        if precheck_reason is not None:
            if self.gdn_backend == "triton":
                raise RuntimeError(
                    f"SANA-WM Triton camera GDN backend unavailable: {precheck_reason}"
                )
            return None

        q = q.float().contiguous()
        k = k.float().contiguous()
        v = v.float().contiguous()
        reason = self._triton_cam_gdn_unavailable_reason(q, k, v, beta, decay, HW)
        if reason is not None:
            if self.gdn_backend == "triton":
                raise RuntimeError(
                    f"SANA-WM Triton camera GDN backend unavailable: {reason}"
                )
            return None

        try:
            from sglang.kernels.ops.diffusion import cam_scan_bidi_chunkwise

            B, heads, _, _ = q.shape
            T, H_sp, W_sp = HW
            S = H_sp * W_sp
            if beta.ndim == 3:
                beta_in = beta.unsqueeze(-1).expand(B, heads, T, S).contiguous()
            else:
                beta_in = beta.contiguous()
            out = cam_scan_bidi_chunkwise(
                q,
                k,
                v,
                beta_in.float(),
                decay.float().contiguous(),
            )
            return out
        except Exception as exc:
            if self.gdn_backend == "triton":
                raise
            _SANA_WM_TRITON_CAM_GDN_DISABLED_REASON = str(exc)
            _log_sana_wm_triton_cam_gdn_fallback(str(exc))
            return None

    # ------------------------------------------------------------------ #

    def _main_branch_gdn(
        self,
        x: torch.Tensor,
        HW: Tuple[int, int, int],
        rotary_emb: Optional[torch.Tensor],
        kv_cache: Optional[list] = None,
        save_kv_cache: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the ungated main output and the gates shared with the camera scan."""
        B, N, C = x.shape
        _, height, width = HW
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.dim).contiguous()
        q, k, v = qkv.unbind(2)
        if self.conv_k is not None:
            k = k.reshape(B, N, C)
            if kv_cache is None:
                k = self._dense_temporal_k(k, self.conv_k, HW)
                k = k.reshape(B, N, self.heads, self.dim)
                qkv = torch.stack((q, k, v), dim=2).contiguous()
                q, k, v = qkv.unbind(2)
            else:
                k, prefix = _temporal_short_conv_cached(
                    k,
                    self.conv_k,
                    HW,
                    prefix=kv_cache[_SLOT_SHORTCONV],
                    save_prefix=save_kv_cache,
                    bidirectional=True,
                )
                if save_kv_cache:
                    kv_cache[_SLOT_SHORTCONV] = prefix

        beta, decay = _compute_frame_gates(
            x, HW, self.heads, self.beta_proj, self.gate_proj, self.dt_bias, self.A_log
        )
        # The fused scan cannot consume or return recurrent state.
        if kv_cache is None:
            out = self._maybe_main_branch_triton_gdn(qkv, beta, decay, HW, rotary_emb)
            if out is not None:
                return out, beta, decay
        else:
            rotary_emb = _slice_rope_to_current_chunk(rotary_emb, N)

        q = self.q_norm(q.reshape(B, N, C)).reshape(B, N, self.heads, self.dim)
        k = self.k_norm(k.reshape(B, N, C)).reshape(B, N, self.heads, self.dim)
        q = F.relu(q)
        k = F.relu(k) * ((self.dim**-0.5) * ((height * width) ** -0.5))
        q = q.permute(0, 2, 3, 1)
        k = k.permute(0, 2, 3, 1)
        v = v.permute(0, 2, 3, 1)
        q_rot, k_rot = q, k
        if rotary_emb is not None:
            q_rot = _apply_rotary_emb_dn(q, rotary_emb)
            k_rot = _apply_rotary_emb_dn(k, rotary_emb)

        # FP32 scan for stability. Only committed chunks update the carry.
        if kv_cache is None:
            out = _gdn_scan_bidirectional(
                q.float(),
                k.float(),
                v.float(),
                q_rot.float(),
                k_rot.float(),
                beta.float(),
                decay.float(),
                HW=HW,
                chunk_size=self.chunk_gdn_chunk_size
                if self.update_rule == "torch_chunk"
                else None,
                eps=self.eps,
            )
        else:
            out, (state_kv, state_z) = _gdn_scan_cached(
                q.float(),
                k.float(),
                v.float(),
                q_rot.float(),
                k_rot.float(),
                beta.float(),
                decay.float(),
                init_state_kv=kv_cache[_SLOT_K],
                init_state_z=kv_cache[_SLOT_V],
                eps=self.eps,
            )
            if save_kv_cache:
                kv_cache[_SLOT_K] = state_kv.detach().clone()
                kv_cache[_SLOT_V] = state_z.detach().clone()
                kv_cache[_SLOT_TYPE_FLAG] = torch.tensor([_CACHE_TYPE_STATE])

        return out.to(q.dtype).permute(0, 3, 1, 2).reshape(B, N, C), beta, decay

    def _camera_inputs(
        self,
        x: torch.Tensor,
        HW: Tuple[int, int, int],
        apply_q: Callable,
        apply_kv: Callable,
        *,
        streaming: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project camera Q/K/V in (B,H,D,N) order and keep K before UCPE for GDN."""
        B, N, C = x.shape
        _, height, width = HW
        q, k, v = self._cam_qkv(x)
        # Camera K is always bidirectional within the chunk. Only main K carries a prefix.
        if self.conv_k_cam is not None:
            if streaming:
                k = self._temporal_short_conv(
                    k, self.conv_k_cam, HW, bidirectional=True
                )
            else:
                k = self._dense_temporal_k(k, self.conv_k_cam, HW)

        q = self.q_norm_cam(q).reshape(B, N, self.heads, self.dim)
        k = self.k_norm_cam(k).reshape(B, N, self.heads, self.dim)
        v = v.reshape(B, N, self.heads, self.dim)
        if not self.softmax_main:
            q = F.relu(q)
            k = F.relu(k) * ((self.dim**-0.5) * ((height * width) ** -0.5))

        # UCPE operates on (B,H,N,D). Limit the projected per-token RMS to
        # the pre-projection envelope before either softmax or the GDN scan.
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q_proj = apply_q(q)
        k_proj, v_proj = apply_kv(torch.cat([k, v], dim=1)).chunk(2, dim=1)
        k_pre = k.transpose(2, 3)
        return (
            _downscale_to_reference_rms(q.transpose(2, 3), q_proj.transpose(2, 3)),
            _downscale_to_reference_rms(k_pre, k_proj.transpose(2, 3)),
            _downscale_to_reference_rms(v.transpose(2, 3), v_proj.transpose(2, 3)),
            k_pre,
        )

    def _cam_branch(
        self,
        x: torch.Tensor,
        HW: Tuple[int, int, int],
        apply_q: Callable,
        apply_kv: Callable,
        apply_o: Callable,
        beta: torch.Tensor,
        decay: torch.Tensor,
        kv_cache: Optional[list] = None,
        save_kv_cache: bool = False,
    ) -> torch.Tensor:
        B, N, C = x.shape
        T, H_sp, W_sp = HW
        S = H_sp * W_sp
        q_dn, k_dn, v_dn, k_pre_dn = self._camera_inputs(
            x, HW, apply_q, apply_kv, streaming=kv_cache is not None
        )

        pre_ucpe_k_norm = torch.linalg.vector_norm(
            k_pre_dn.float(), dim=2, keepdim=True
        ).clamp_min(1e-6)
        post_ucpe_k_norm = torch.linalg.vector_norm(
            k_dn.float(), dim=2, keepdim=True
        ).clamp_min(1e-6)
        inflation_sq = (post_ucpe_k_norm / pre_ucpe_k_norm) ** 2
        frame_inflation_sq = inflation_sq.view(B, self.heads, T, S).mean(dim=-1)
        if beta.ndim == 3:
            beta = beta / frame_inflation_sq.clamp_min(1.0)
        elif beta.ndim == 4:
            beta = beta / frame_inflation_sq.unsqueeze(-1).clamp_min(1.0)

        if kv_cache is None:
            out = self._maybe_cam_branch_triton_scan(q_dn, k_dn, v_dn, beta, decay, HW)
            if out is None:
                out = _single_path_delta_scan_bidirectional(
                    q_dn.float(),
                    k_dn.float(),
                    v_dn.float(),
                    beta.float(),
                    decay.float(),
                    HW=HW,
                    chunk_size=self.chunk_gdn_chunk_size
                    if self.cam_update_rule == "torch_chunk"
                    else None,
                )
        else:
            out, state = _single_path_delta_scan_cached(
                q_dn.float(),
                k_dn.float(),
                v_dn.float(),
                beta.float(),
                decay.float(),
                init_state_kv=kv_cache[_SLOT_CAM_K],
            )
            if save_kv_cache:
                kv_cache[_SLOT_CAM_K] = state.detach().clone()

        out = apply_o(out.to(q_dn.dtype).transpose(2, 3))
        return out.transpose(1, 2).reshape(B, N, C)

    def _softmax(
        self,
        x: torch.Tensor,
        HW: Tuple[int, int, int],
        rotary_emb: Optional[torch.Tensor],
        prope_fns: Optional[Tuple[Callable, Callable, Callable]],
        *,
        chunk_size: Optional[int] = None,
        chunk_split_strategy: str = "uniform",
        chunk_index: Optional[List[int]] = None,
        kv_cache: Optional[list] = None,
        save_kv_cache: bool = False,
    ) -> torch.Tensor:
        """Main and camera softmax use the same attention policy but distinct K/V slots."""

        def attend(q, k, v, *, camera=False):
            if kv_cache is not None:
                k_slot, v_slot = (
                    (_SLOT_CAM_K, _SLOT_CAM_V) if camera else (_SLOT_K, _SLOT_V)
                )
                prev_k, prev_v = kv_cache[k_slot], kv_cache[v_slot]
                # Save only this chunk, not the concatenation with its predecessor.
                if save_kv_cache:
                    kv_cache[k_slot] = k.detach().clone()
                    kv_cache[v_slot] = v.detach().clone()
                    if not camera:
                        kv_cache[_SLOT_TYPE_FLAG] = torch.tensor([_CACHE_TYPE_CONCAT])
                if prev_k is not None:
                    k = torch.cat([prev_k.to(k.dtype), k], dim=1)
                    v = torch.cat([prev_v.to(v.dtype), v], dim=1)
                return _sana_wm_sdpa(
                    q, k, v, softmax_scale=_sana_wm_padded_scale(self.dim)
                )

            if self.use_chunked_softmax_attention:
                out = _sana_wm_chunked_attention(
                    q,
                    k,
                    v,
                    HW=HW,
                    chunk_size=chunk_size,
                    chunk_split_strategy=chunk_split_strategy,
                    chunk_index=chunk_index,
                    softmax_scale=self.softmax_attn.softmax_scale,
                )
                if out is not None:
                    return out
            return self.softmax_attn(q, k, v)

        # Softmax checkpoints have no K convolutions. Their GDN gate weights
        # are loaded for checkpoint compatibility but neither branch reads them.
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, self.dim).unbind(2)
        q = self.q_norm(q.reshape(B, N, C)).reshape(B, N, self.heads, self.dim)
        k = self.k_norm(k.reshape(B, N, C)).reshape(B, N, self.heads, self.dim)
        if kv_cache is not None:
            rotary_emb = _slice_rope_to_current_chunk(rotary_emb, N)
        if rotary_emb is not None:
            q = _apply_rotary_emb_bhnd(q.transpose(1, 2), rotary_emb).transpose(1, 2)
            k = _apply_rotary_emb_bhnd(k.transpose(1, 2), rotary_emb).transpose(1, 2)
        main = attend(q.contiguous(), k.contiguous(), v.contiguous()).reshape(B, N, C)
        if prope_fns is None:
            return main

        apply_q, apply_kv, apply_o = prope_fns
        q, k, v, _ = self._camera_inputs(
            x, HW, apply_q, apply_kv, streaming=kv_cache is not None
        )
        cam = attend(
            q.permute(0, 3, 1, 2).contiguous(),
            k.permute(0, 3, 1, 2).contiguous(),
            v.permute(0, 3, 1, 2).contiguous(),
            camera=True,
        )
        cam = apply_o(cam.transpose(1, 2).contiguous()).transpose(1, 2)
        return main + self.out_proj_cam(cam.reshape(B, N, C))

    def _gdn(self, x, HW, rotary_emb, prope_fns, kv_cache=None, save_kv_cache=False):
        main, beta, decay = self._main_branch_gdn(
            x, HW, rotary_emb, kv_cache, save_kv_cache
        )
        if prope_fns is None:
            return main
        cam = self._cam_branch(x, HW, *prope_fns, beta, decay, kv_cache, save_kv_cache)
        return main + self.out_proj_cam(cam)

    def _project_output(self, x: torch.Tensor, combined: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.output_gate(x).float())
        return self.proj((combined * gate).to(self.proj.weight.dtype))

    def forward(
        self,
        x: torch.Tensor,
        HW: Tuple[int, int, int],
        rotary_emb: Optional[torch.Tensor] = None,
        prope_fns: Optional[Tuple[Callable, Callable, Callable]] = None,
        chunk_size: Optional[int] = None,
        chunk_split_strategy: str = "uniform",
        chunk_index: Optional[List[int]] = None,
    ) -> torch.Tensor:
        if self.softmax_main:
            combined = self._softmax(
                x,
                HW,
                rotary_emb,
                prope_fns,
                chunk_size=chunk_size,
                chunk_split_strategy=chunk_split_strategy,
                chunk_index=chunk_index,
            )
        else:
            combined = self._gdn(x, HW, rotary_emb, prope_fns)
        return self._project_output(x, combined)

    def forward_long(
        self,
        x: torch.Tensor,
        HW: Tuple[int, int, int],
        rotary_emb: Optional[torch.Tensor] = None,
        prope_fns: Optional[Tuple[Callable, Callable, Callable]] = None,
        *,
        kv_cache: list,
        save_kv_cache: bool,
    ) -> Tuple[torch.Tensor, list]:
        """Read the previous chunk's state and commit only when requested."""
        run = self._softmax if self.softmax_main else self._gdn
        combined = run(
            x, HW, rotary_emb, prope_fns, kv_cache=kv_cache, save_kv_cache=save_kv_cache
        )
        return self._project_output(x, combined), kv_cache


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, qk_norm: bool = True) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_linear = nn.Linear(d_model, d_model, bias=True)
        self.kv_linear = nn.Linear(d_model, d_model * 2, bias=True)
        self.proj = nn.Linear(d_model, d_model, bias=True)
        if qk_norm:
            self.q_norm = _RMSNorm(d_model, eps=1e-6)
            self.k_norm = _RMSNorm(d_model, eps=1e-6)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
        # Padding-mask path falls back to SDPA internally; the unmasked path
        # can pick FA3 / FlashInfer / etc.
        self.attn = LocalAttention(
            num_heads=num_heads,
            head_size=self.head_dim,
            is_cross_attention=True,
            capture_dense_attention=True,
        )

    def forward(
        self,
        x: torch.Tensor,  # (B, N, D)
        cond: torch.Tensor,  # (B, L, D)
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, D = x.shape

        q = self.q_linear(x)
        kv = self.kv_linear(cond).view(B, -1, 2, D)
        k, v = kv.unbind(2)
        # LocalAttention takes (B, N, H, D).
        q = self.q_norm(q).view(B, N, self.num_heads, self.head_dim)
        k = self.k_norm(k).view(B, -1, self.num_heads, self.head_dim)
        v = v.view(B, -1, self.num_heads, self.head_dim)

        attn_mask = mask.bool() if mask is not None else None
        out = self.attn(q, k, v, attn_mask=attn_mask)  # (B, N, H, D)
        out = out.reshape(B, N, D)
        return self.proj(out)

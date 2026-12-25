"""Kimi K3 vision tower (MoonViT3d) and projector.

Faithful port of the checkpoint reference implementation
(modeling_kimi_k3.py). Dedicated to K3 — do not share with Kimi K2.5:
K3 uses qkv_hidden_size != hidden_size (head_dim = qkv_hidden_size //
num_heads), RMSNorm encoder norms, bias-free linears, and the
PatchMergerMLPV2 projector (no pre-norm, post RMSNorm), all of which
differ from the K2.5 vision code.

Weight names match the checkpoint exactly (wqkv/wo, mlp.fc0/fc1,
mm_projector.proj.0/proj.2, mm_projector.post_norm), so loading needs no
renames.
"""

import importlib.util
from dataclasses import dataclass, replace
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.attention.vision_rope import (
    apply_fused_qk_complex_rope,
    can_use_fused_qk_complex_rope,
    precompile_fused_qk_complex_rope,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.vision import (
    FLASHINFER_WORKSPACE_SIZE_BYTES,
    QKV_BACKEND_IMPL,
    STRIDED_QKV_BACKENDS,
    VisionAttentionMetadata,
    _default_backend,
    can_measure_vision_backends,
    prepare_flashinfer_cudnn_vision_attention_metadata,
    prepare_vision_attention_metadata,
)
from sglang.srt.layers.attention.vision_auto import VisionAutoAttention
from sglang.srt.models.kimi_vl_moonvit import tpool_patch_merger
from sglang.srt.multimodal.mm_utils import concat_or_single
from sglang.srt.runtime_context import get_context, get_exec, get_mm, get_platform
from sglang.srt.utils import (
    get_device_capability,
    is_cuda,
    is_hip,
    print_info_once,
)
from sglang.srt.utils.aiter import use_aiter

_is_hip = is_hip()
_use_aiter = use_aiter()

if _use_aiter:
    from aiter.ops.triton.conv.conv2d import conv2d as aiter_conv2d

GridTHW = Tuple[int, int, int]
SegmentBounds = Tuple[Tuple[int, int], ...]

# On B300/GB300 (SM103) eager ViT, FA4's per-layer Python dispatch overhead
# outweighs its GPU kernel win on small images, so keep Triton on small eager
# workloads while CUDA graph replay uses FA4 unconditionally.
_SM103_TRITON_MAX_SEQLEN = 1536
_SM103_FA4_MIN_ATTENTION_WORK = 3_000_000


def get_kimi_vit_token_block() -> int:
    """Return max patch tokens per MoonViT3d micro-batch / MLP block.

    Controlled by ``SGLANG_KIMI_VIT_TOKEN_BLOCK`` (default ``32768``).
    Values ``<= 0`` disable chunking and run all tokens at once.
    """
    return envs.SGLANG_KIMI_VIT_TOKEN_BLOCK.get()


def _run_in_token_blocks(fn, x: torch.Tensor, block: int) -> torch.Tensor:
    """Apply a strictly token-wise ``fn`` over blocks of dim ``-2`` and concat.

    Caps peak widened activations in the ViT MLP and multimodal projector when
    a single high-resolution image or large merged embedding batch exceeds
    ``block`` tokens.
    """
    n = x.shape[-2]
    if block <= 0 or n <= block:
        return fn(x)
    return torch.cat([fn(x[..., i : i + block, :]) for i in range(0, n, block)], dim=-2)


def partition_grid_thw_chunks(
    shapes: Sequence[GridTHW], max_patches: int
) -> List[Tuple[int, int, int, int]]:
    """Partition ``shapes`` into contiguous chunks along exact grid boundaries.

    Returns ``(grid_start, grid_end, patch_start, patch_end)`` tuples.
    Attention in ``MoonViT3dEncoder`` is strictly block-diagonal per ``(t, h, w)``
    grid, so splitting only at grid boundaries preserves exact mathematical
    equivalence while capping peak activation memory under large
    ``--max-prefill-tokens`` budgets. A single grid larger than ``max_patches``
    is kept intact in its own 1-grid chunk (never split mid-image/mid-window).
    """
    num_grids = len(shapes)
    if num_grids == 0:
        return []
    patch_counts = [t * h * w for t, h, w in shapes]
    total_patches = sum(patch_counts)
    if max_patches <= 0 or total_patches <= max_patches or num_grids == 1:
        return [(0, num_grids, 0, total_patches)]

    chunks: List[Tuple[int, int, int, int]] = []
    grid_start = 0
    patch_start = 0
    chunk_patches = 0
    for idx, count in enumerate(patch_counts):
        if chunk_patches > 0 and chunk_patches + count > max_patches:
            chunks.append((grid_start, idx, patch_start, patch_start + chunk_patches))
            grid_start = idx
            patch_start += chunk_patches
            chunk_patches = count
        else:
            chunk_patches += count
    chunks.append((grid_start, num_grids, patch_start, patch_start + chunk_patches))
    return chunks


def _resolve_grid_thw_list(
    grid_thws: torch.Tensor, grid_thw_list: Optional[Sequence[Sequence[int]]] = None
) -> Tuple[GridTHW, ...]:
    values = grid_thws.tolist() if grid_thw_list is None else grid_thw_list
    return tuple((int(t), int(h), int(w)) for t, h, w in values)


def _is_fa3_available() -> bool:
    if envs.SGLANG_USE_SGL_FA3_KERNEL.get():
        return importlib.util.find_spec("sgl_fa3") is not None
    try:
        from sglang.kernels.ops.attention.flash_attention_v3 import _load_fa3_kernels

        _load_fa3_kernels()
    except Exception:
        return False
    return True


def _is_fa4_available() -> bool:
    try:
        from sglang.kernels.ops.attention.flash_attention_v4 import (
            is_flash_attention_v4_available,
        )
    except ImportError:
        return False
    return is_flash_attention_v4_available()


def _is_deterministic_or_rl_on_policy() -> bool:
    if not get_context().is_config_namespace_published("exec"):
        return False
    deterministic = get_exec().deterministic
    return (
        deterministic.enable_deterministic_inference
        or deterministic.rl_on_policy_target is not None
    )


def _use_sm103_eager_triton() -> bool:
    return (
        is_cuda()
        and get_device_capability() == (10, 3)
        and not _is_deterministic_or_rl_on_policy()
    )


def _is_cuda_graph_capturing(x: torch.Tensor) -> bool:
    return x.is_cuda and torch.cuda.is_current_stream_capturing()


def _resolve_attention_backend(
    head_dim: int,
) -> Tuple[str, Optional[str], bool]:
    """Resolve Kimi-K3's vision attention backend using SRT's shared policy.

    Returns ``(backend, auto_incumbent, use_sm103_eager_triton)``:
    - ``backend == "auto"`` enables :class:`VisionAutoAttention` with
      ``auto_incumbent`` as its baseline.
    - ``use_sm103_eager_triton`` keeps Triton on small eager SM103 forwards
      (including ViT CUDA-graph eager misses) while FA4 handles large batches
      and CUDA-graph capture/replay, disabled under deterministic/RL-on-policy
      inference so graph history never changes the kernel.
    """
    override_backend = (
        get_mm().mm_attention_backend
        if get_context().is_config_namespace_published("mm")
        else None
    )
    if override_backend not in (None, "auto"):
        if override_backend not in QKV_BACKEND_IMPL:
            raise ValueError(
                f"Unsupported Kimi-K3 vision attention backend: {override_backend}"
            )
        if override_backend == "fa3" and get_platform().is_blackwell:
            raise ValueError("The 'fa3' backend is not supported on Blackwell GPUs")
        return override_backend, None, False

    incumbent = _default_backend(None, head_size=head_dim)
    if incumbent == "fa3" and is_cuda() and not _is_fa3_available():
        incumbent = "sdpa"
    elif incumbent == "fa4" and is_cuda() and not _is_fa4_available():
        incumbent = "sdpa"

    if override_backend is None:
        return incumbent, None, _use_sm103_eager_triton()
    # K3 always shards images across TP ranks via run_dp_sharded_vision_model_on_items
    # regardless of --mm-enable-dp-encoder, so gate auto on actual sharding.
    if can_measure_vision_backends(
        dp_warms_all_ranks=False,
        always_dp_sharded=True,
    ):
        return "auto", incumbent, False
    return incumbent, None, _use_sm103_eager_triton()


def apply_rope(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs_cis = freqs_cis.unsqueeze(-2)
    xq_ = torch.view_as_complex(xq.float().view(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().view(*xk.shape[:-1], -1, 2))
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(-2)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(-2)
    return xq_out.type_as(xq), xk_out.type_as(xk)


def sdpa_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    segment_bounds: Optional[SegmentBounds] = None,
) -> torch.Tensor:
    is_single_segment = (
        len(segment_bounds) == 1
        if segment_bounds is not None
        else cu_seqlens.numel() == 2
    )
    if is_single_segment:
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
        )
        return out.squeeze(0).transpose(0, 1).flatten(start_dim=-2)
    outputs = []
    if segment_bounds is None:
        bounds = cu_seqlens.tolist()
        segment_bounds = tuple(zip(bounds[:-1], bounds[1:]))
    for start, end in segment_bounds:
        seg_q = q[start:end].transpose(0, 1).unsqueeze(0)
        seg_k = k[start:end].transpose(0, 1).unsqueeze(0)
        seg_v = v[start:end].transpose(0, 1).unsqueeze(0)
        out = F.scaled_dot_product_attention(seg_q, seg_k, seg_v)
        outputs.append(out.squeeze(0).transpose(0, 1))
    return torch.cat(outputs).flatten(start_dim=-2)


def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega

    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)

    emb_sin = np.sin(out)
    emb_cos = np.cos(out)
    return np.concatenate([emb_sin, emb_cos], axis=1)


def get_1d_sincos_pos_embed(embed_dim: int, t_size: int) -> np.ndarray:
    grid_t = np.arange(t_size, dtype=np.float32)
    return get_1d_sincos_pos_embed_from_grid(embed_dim, grid_t)


def interpolate_pos_emb(
    weight: torch.Tensor, interpolation_mode: str, shape: Tuple[int, int]
) -> torch.Tensor:
    return (
        F.interpolate(
            weight.permute((2, 0, 1)).contiguous().unsqueeze(0),
            size=shape,
            mode=interpolation_mode,
        )
        .squeeze(0)
        .permute((1, 2, 0))
        .flatten(end_dim=1)
    )


class Learnable2DInterpPosEmbDividedFixed(nn.Module):
    def __init__(
        self,
        height: int,
        width: int,
        num_frames: int,
        dim: int,
        interpolation_mode: str = "bicubic",
    ) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.num_frames = num_frames
        self.dim = dim
        self.interpolation_mode = interpolation_mode
        self.weight = nn.Parameter(torch.empty(height, width, dim))
        self.register_buffer(
            "time_weight",
            torch.tensor(
                get_1d_sincos_pos_embed(dim, num_frames), dtype=torch.float32
            ).unsqueeze(1),
            persistent=False,
        )

    def position_embeddings(
        self,
        grid_thws: torch.Tensor,
        *,
        grid_thw_list: Optional[Sequence[Sequence[int]]] = None,
    ) -> torch.Tensor:
        pos_embs = []
        for t, h, w in _resolve_grid_thw_list(grid_thws, grid_thw_list):
            assert t <= self.num_frames, f"t:{t} > num_frames:{self.num_frames}"
            if (h, w) == self.weight.shape[:-1]:
                pos_emb_2d = self.weight.flatten(end_dim=1)
            else:
                pos_emb_2d = interpolate_pos_emb(
                    self.weight, self.interpolation_mode, (h, w)
                )

            if t == 1:
                pos_emb_3d = pos_emb_2d
            else:
                pos_emb_3d = pos_emb_2d.unsqueeze(0).repeat(t, 1, 1) + self.time_weight[
                    0:t
                ].to(pos_emb_2d.dtype)

            pos_embs.append(pos_emb_3d.reshape(-1, pos_emb_3d.shape[-1]))

        return torch.cat(pos_embs)

    def forward(
        self,
        x: torch.Tensor,
        grid_thws: torch.Tensor,
        *,
        grid_thw_list: Optional[Sequence[Sequence[int]]] = None,
        position_embeddings: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if position_embeddings is None:
            position_embeddings = self.position_embeddings(
                grid_thws, grid_thw_list=grid_thw_list
            )
        return x + position_embeddings


class MoonVision3dPatchEmbed(nn.Module):
    def __init__(
        self,
        out_dim: int,
        in_dim: int = 3,
        patch_size: Union[int, Tuple[int, int]] = (14, 14),
        pos_emb_height: int = 14,
        pos_emb_width: int = 14,
        pos_emb_time: int = 4,
        pos_emb_type: str = "divided_fixed",
        pos_emb_interpolation_mode: str = "bicubic",
        patch_embed_proj_bias: bool = True,
    ):
        super().__init__()
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        self.patch_size = patch_size

        self.proj = nn.Conv2d(
            in_dim,
            out_dim,
            kernel_size=patch_size,
            stride=patch_size,
            bias=patch_embed_proj_bias,
        )

        if pos_emb_type != "divided_fixed":
            raise NotImplementedError(f"Not support pos_emb_type: {pos_emb_type}")
        self.pos_emb = Learnable2DInterpPosEmbDividedFixed(
            height=pos_emb_height,
            width=pos_emb_width,
            num_frames=pos_emb_time,
            dim=out_dim,
            interpolation_mode=pos_emb_interpolation_mode,
        )

    def forward(
        self,
        x: torch.Tensor,
        grid_thws: torch.Tensor,
        *,
        grid_thw_list: Optional[Sequence[Sequence[int]]] = None,
        position_embeddings: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # MIOpen can overflow grid_size for some patch shapes. Prefer AITER's
        # Triton convolution on AMD, with an equivalent linear fallback.
        if _use_aiter:
            x = aiter_conv2d(
                x,
                self.proj.weight,
                self.proj.bias,
                stride=self.patch_size,
                padding=(0, 0),
                dilation=(1, 1),
            ).view(x.size(0), -1)
        elif _is_hip:
            x = F.linear(x.flatten(1), self.proj.weight.flatten(1), self.proj.bias)
        else:
            x = self.proj(x).view(x.size(0), -1)
        return self.pos_emb(
            x,
            grid_thws,
            grid_thw_list=grid_thw_list,
            position_embeddings=position_embeddings,
        )


class Rope2DPosEmbRepeated(nn.Module):
    def __init__(
        self, dim: int, max_height: int, max_width: int, theta_base: float = 10000
    ):
        super().__init__()
        assert dim % 4 == 0, "dim must be divisible by 4"
        self.dim = dim
        self.max_height = max_height
        self.max_width = max_width
        self.theta_base = theta_base

    def _precompute_freqs_cis(self, device: torch.device) -> torch.Tensor:
        N = self.max_height * self.max_width
        flat_pos = torch.arange(0, N).float().to(device)
        x_pos = flat_pos % self.max_width
        y_pos = flat_pos // self.max_width
        dim_range = torch.arange(0, self.dim, 4)[: (self.dim // 4)].float().to(device)
        freqs = 1.0 / (self.theta_base ** (dim_range / self.dim))
        x_freqs = torch.outer(x_pos, freqs).float()
        y_freqs = torch.outer(y_pos, freqs).float()
        x_cis = torch.polar(torch.ones_like(x_freqs), x_freqs)
        y_cis = torch.polar(torch.ones_like(y_freqs), y_freqs)
        freqs_cis = torch.cat(
            [x_cis.unsqueeze(dim=-1), y_cis.unsqueeze(dim=-1)], dim=-1
        )
        return freqs_cis.reshape(self.max_height, self.max_width, -1)

    def get_freqs_cis(
        self,
        grid_thws: torch.Tensor,
        device: torch.device,
        *,
        grid_thw_list: Optional[Sequence[Sequence[int]]] = None,
    ) -> torch.Tensor:
        if not hasattr(self, "freqs_cis"):
            self.register_buffer(
                "freqs_cis", self._precompute_freqs_cis(device), persistent=False
            )

        shapes = _resolve_grid_thw_list(grid_thws, grid_thw_list)
        assert all(
            1 <= h <= self.max_height and 1 <= w <= self.max_width for t, h, w in shapes
        ), (shapes, self.max_height, self.max_width)
        return torch.cat(
            [
                self.freqs_cis[:h, :w].reshape(-1, self.dim // 2).repeat(t, 1)
                for t, h, w in shapes
            ],
            dim=0,
        )


class MLP2(nn.Module):
    def __init__(self, dims: List[int], activation, bias: bool = True):
        super().__init__()
        assert len(dims) == 3
        self.fc0 = nn.Linear(dims[0], dims[1], bias=bias)
        self.fc1 = nn.Linear(dims[1], dims[2], bias=bias)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc1(self.activation(self.fc0(x)))


def _make_norm(norm_type: str, dim: int) -> nn.Module:
    if norm_type == "layernorm":
        return nn.LayerNorm(dim)
    if norm_type == "rmsnorm":
        return nn.RMSNorm(dim)
    raise NotImplementedError(f"Not support norm_type: {norm_type}")


class MoonViTEncoderLayer(nn.Module):
    def __init__(
        self,
        num_heads: int,
        hidden_dim: int,
        mlp_dim: int,
        qkv_hidden_size: Optional[int] = None,
        norm_type: str = "layernorm",
        *,
        activation=F.gelu,
        attn_bias: bool = False,
        linear_bias: bool = True,
        attention_backend: str = "sdpa",
        auto_incumbent: Optional[str] = None,
        use_sm103_eager_triton: bool = False,
        attention_workspace: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.qkv_hidden_size = (
            hidden_dim if qkv_hidden_size is None else qkv_hidden_size
        )
        self.hidden_size_per_attention_head = self.qkv_hidden_size // self.num_heads

        self.norm0 = _make_norm(norm_type, hidden_dim)
        self.norm1 = _make_norm(norm_type, hidden_dim)
        self.mlp = MLP2([hidden_dim, mlp_dim, hidden_dim], activation, bias=linear_bias)
        self.wqkv = nn.Linear(hidden_dim, self.qkv_hidden_size * 3, bias=attn_bias)
        self.wo = nn.Linear(self.qkv_hidden_size, hidden_dim, bias=attn_bias)
        self.attention_backend = attention_backend
        self._measures_backends = attention_backend == "auto"
        # VisionSdpaAttention's flatten_batch=True maskless path also reads strided
        # 3D QKV views directly, matching VisionAutoAttention without copying V.
        self._accepts_strided_qkv = (
            attention_backend in STRIDED_QKV_BACKENDS or attention_backend == "sdpa"
        )
        backend_kwargs = dict(
            head_dim=self.hidden_size_per_attention_head,
            num_heads=self.num_heads,
            num_kv_heads=self.num_heads,
            flatten_batch=True,
            use_data_parallel=True,
            workspace_buffer=attention_workspace,
        )
        if self._measures_backends:
            assert auto_incumbent is not None
            self.qkv_backend: nn.Module = VisionAutoAttention(
                incumbent=auto_incumbent,
                **backend_kwargs,
            )
        else:
            self.qkv_backend = QKV_BACKEND_IMPL[attention_backend](**backend_kwargs)
        self._small_qkv_backend: Optional[nn.Module] = (
            QKV_BACKEND_IMPL["triton_attn"](**backend_kwargs)
            if use_sm103_eager_triton
            else None
        )

    def _attention(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rope_freqs_cis: torch.Tensor,
        forward_metadata: VisionAttentionMetadata,
        use_fused_rope: bool,
        use_small_backend: bool = False,
    ) -> torch.Tensor:
        xqkv = self.wqkv(x)
        qkv_shape = xqkv.size()[:-1] + (
            3,
            self.num_heads,
            self.hidden_size_per_attention_head,
        )
        xqkv = xqkv.view(*qkv_shape)
        xq, xk, xv = torch.unbind(xqkv, dim=-3)

        if use_fused_rope:
            xq, xk = apply_fused_qk_complex_rope(xq, xk, rope_freqs_cis)
        else:
            xq, xk = apply_rope(xq, xk, rope_freqs_cis)

        if not self._accepts_strided_qkv:
            xv = xv.contiguous()
        backend = self.qkv_backend
        if use_small_backend and self._small_qkv_backend is not None:
            backend = self._small_qkv_backend
        elif self._measures_backends:
            # reuse the bucket decision resolved by earlier layers in this forward
            backend = backend.decided_for(forward_metadata, cu_seqlens, None) or backend
        attn_out = backend(
            xq,
            xk,
            xv,
            cu_seqlens=cu_seqlens,
            bsz=1,
            seq_len=xq.shape[0],
            forward_metadata=forward_metadata,
        ).flatten(start_dim=-2)
        return self.wo(attn_out)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rope_freqs_cis: torch.Tensor,
        forward_metadata: VisionAttentionMetadata,
        use_fused_rope: bool,
        use_small_backend: bool = False,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.norm0(hidden_states)
        hidden_states = self._attention(
            hidden_states,
            cu_seqlens,
            rope_freqs_cis,
            forward_metadata,
            use_fused_rope,
            use_small_backend=use_small_backend,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.norm1(hidden_states)
        hidden_states = _run_in_token_blocks(
            self.mlp, hidden_states, get_kimi_vit_token_block()
        )
        return residual + hidden_states


@dataclass(frozen=True)
class KimiK3VisionForwardMetadata:
    grid_thw_list: Tuple[GridTHW, ...]
    rope_freqs_cis: torch.Tensor
    attention: VisionAttentionMetadata
    use_fused_rope: bool
    position_embeddings: Optional[torch.Tensor] = None


class MoonViT3dEncoder(nn.Module):
    def __init__(self, hidden_dim: int, num_layers: int, block_cfg: dict) -> None:
        super().__init__()
        qkv_hidden_size = block_cfg.get("qkv_hidden_size") or block_cfg["hidden_dim"]
        head_dim = qkv_hidden_size // block_cfg["num_heads"]
        attention_backend, auto_incumbent, use_sm103_eager_triton = (
            _resolve_attention_backend(head_dim)
        )
        attention_workspace = None
        if attention_backend == "flashinfer_cudnn" and torch.cuda.is_available():
            attention_workspace = torch.empty(
                FLASHINFER_WORKSPACE_SIZE_BYTES,
                dtype=torch.uint8,
                device=torch.device("cuda", torch.cuda.current_device()),
            )
        self.attention_backend = attention_backend
        self._use_sm103_eager_triton = use_sm103_eager_triton
        if use_sm103_eager_triton:
            print_info_once(
                f"Using {attention_backend} with SM103 eager Triton fast path "
                "for small workloads as multimodal attention backend."
            )
        else:
            print_info_once(
                f"Using {attention_backend} as multimodal attention backend."
            )
        self.attention_width = qkv_hidden_size
        self.rope_2d = Rope2DPosEmbRepeated(head_dim, 512, 512)
        self.blocks = nn.ModuleList(
            [
                MoonViTEncoderLayer(
                    **block_cfg,
                    attention_backend=attention_backend,
                    auto_incumbent=auto_incumbent,
                    use_sm103_eager_triton=use_sm103_eager_triton,
                    attention_workspace=attention_workspace,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_layernorm = _make_norm(
            block_cfg.get("norm_type", "layernorm"), hidden_dim
        )

    def precompile_fused_rope(self, dtype: torch.dtype, device: torch.device) -> bool:
        if not self.blocks:
            return False
        return precompile_fused_qk_complex_rope(
            num_heads=self.blocks[0].num_heads,
            head_dim=self.blocks[0].hidden_size_per_attention_head,
            dtype=dtype,
            device=device,
        )

    def precompile_attention_backend(
        self, dtype: torch.dtype, device: torch.device
    ) -> bool:
        if self.attention_backend != "fa4" or not self.blocks or device.type != "cuda":
            return False

        block = self.blocks[0]
        num_tokens = 256
        packed_qkv = torch.zeros(
            (
                num_tokens,
                3,
                block.num_heads,
                block.hidden_size_per_attention_head,
            ),
            dtype=dtype,
            device=device,
        )
        q = packed_qkv[:, 0].contiguous()
        k = packed_qkv[:, 1].contiguous()
        v = packed_qkv[:, 2]
        cu_seqlens = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)
        metadata = prepare_vision_attention_metadata(
            cu_seqlens, device=device, actual_seq_lengths_cpu=[num_tokens]
        )
        with torch.inference_mode():
            block.qkv_backend(
                q,
                k,
                v,
                cu_seqlens=cu_seqlens,
                bsz=1,
                seq_len=num_tokens,
                forward_metadata=metadata,
            )
        torch.cuda.synchronize(device)
        return True

    def prepare_forward_metadata(
        self,
        *,
        grid_thws: torch.Tensor,
        total_tokens: int,
        dtype: torch.dtype,
        device: torch.device,
        grid_thw_list: Optional[Sequence[Sequence[int]]] = None,
    ) -> KimiK3VisionForwardMetadata:
        shapes = _resolve_grid_thw_list(grid_thws, grid_thw_list)
        rope_freqs_cis = self.rope_2d.get_freqs_cis(
            grid_thws=grid_thws,
            device=device,
            grid_thw_list=shapes,
        )
        cumulative_lengths = [0]
        for t, h, w in shapes:
            cumulative_lengths.append(cumulative_lengths[-1] + t * h * w)
        cu_seqlens = torch.tensor(cumulative_lengths, dtype=torch.int32, device=device)

        if self.attention_backend == "flashinfer_cudnn":
            attention = prepare_flashinfer_cudnn_vision_attention_metadata(
                cu_seqlens,
                device=device,
                elem_per_token=self.attention_width,
            )
        else:
            attention = prepare_vision_attention_metadata(
                cu_seqlens,
                device=device,
                actual_seq_lengths_cpu=cumulative_lengths[1:],
            )

        return KimiK3VisionForwardMetadata(
            grid_thw_list=shapes,
            rope_freqs_cis=rope_freqs_cis,
            attention=attention,
            use_fused_rope=can_use_fused_qk_complex_rope(
                dtype=dtype,
                device=device,
                freqs_cis=rope_freqs_cis,
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_thws: torch.Tensor,
        *,
        forward_metadata: Optional[KimiK3VisionForwardMetadata] = None,
        grid_thw_list: Optional[Sequence[Sequence[int]]] = None,
    ) -> torch.Tensor:
        if forward_metadata is None:
            forward_metadata = self.prepare_forward_metadata(
                grid_thws=grid_thws,
                total_tokens=hidden_states.shape[0],
                dtype=hidden_states.dtype,
                device=hidden_states.device,
                grid_thw_list=grid_thw_list,
            )
        attention = forward_metadata.attention
        cu_seqlens = attention.cu_seqlens
        rope_freqs_cis = forward_metadata.rope_freqs_cis
        use_small_backend = (
            self._use_sm103_eager_triton
            and attention.max_seqlen <= _SM103_TRITON_MAX_SEQLEN
            and hidden_states.shape[0] * attention.max_seqlen
            < _SM103_FA4_MIN_ATTENTION_WORK
            and not (
                envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.get()
                and _is_cuda_graph_capturing(hidden_states)
            )
        )

        for block in self.blocks:
            hidden_states = block(
                hidden_states,
                cu_seqlens,
                rope_freqs_cis,
                attention,
                forward_metadata.use_fused_rope,
                use_small_backend=use_small_backend,
            )

        return self.final_layernorm(hidden_states)


class KimiK3VisionTower(nn.Module):
    def __init__(self, vision_config, **kwargs):
        super().__init__()
        config = vision_config
        self.config = config
        self.merge_kernel_size = tuple(config.merge_kernel_size)
        self.patch_size = config.patch_size
        self.merge_type = config.merge_type
        if self.merge_type != "sd2_tpool":
            raise NotImplementedError(f"Not support merge_type: {self.merge_type}")

        hidden_size = getattr(config, "vt_hidden_size", None) or config.hidden_size
        num_heads = (
            getattr(config, "vt_num_attention_heads", None)
            or config.num_attention_heads
        )
        num_layers = (
            getattr(config, "vt_num_hidden_layers", None) or config.num_hidden_layers
        )
        intermediate_size = (
            getattr(config, "vt_intermediate_size", None) or config.intermediate_size
        )

        self.patch_embed = MoonVision3dPatchEmbed(
            out_dim=hidden_size,
            patch_size=config.patch_size,
            pos_emb_height=config.init_pos_emb_height,
            pos_emb_width=config.init_pos_emb_width,
            pos_emb_time=config.init_pos_emb_time,
            pos_emb_type=config.pos_emb_type,
            pos_emb_interpolation_mode=config.pos_emb_interpolation_mode,
            patch_embed_proj_bias=getattr(config, "patch_embed_proj_bias", True),
        )

        activation_func = getattr(config, "activation_func", "gelu_pytorch_tanh")
        if activation_func == "gelu_pytorch_tanh":
            activation = lambda x: F.gelu(x, approximate="tanh")
        elif activation_func == "gelu":
            activation = F.gelu
        else:
            raise NotImplementedError(f"Not support activation_func: {activation_func}")

        self.encoder = MoonViT3dEncoder(
            hidden_dim=hidden_size,
            num_layers=num_layers,
            block_cfg={
                "num_heads": num_heads,
                "hidden_dim": hidden_size,
                "qkv_hidden_size": getattr(config, "qkv_hidden_size", None),
                "mlp_dim": intermediate_size,
                "norm_type": getattr(config, "norm_type", "layernorm"),
                "activation": activation,
                "attn_bias": getattr(config, "attn_bias", True),
                "linear_bias": getattr(config, "linear_bias", True),
            },
        )
        self.cuda_graph_runner = None

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.proj.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.patch_embed.proj.weight.device

    def precompile_fused_rope(self) -> bool:
        return self.encoder.precompile_fused_rope(self.dtype, self.device)

    def precompile_attention_backend(self) -> bool:
        return self.encoder.precompile_attention_backend(self.dtype, self.device)

    def prepare_forward_metadata(
        self,
        grid_thws: torch.Tensor,
        *,
        grid_thw_list: Optional[Sequence[Sequence[int]]] = None,
        total_tokens: int,
        dtype: Optional[torch.dtype] = None,
    ) -> KimiK3VisionForwardMetadata:
        metadata = self.encoder.prepare_forward_metadata(
            grid_thws=grid_thws,
            total_tokens=total_tokens,
            dtype=self.dtype if dtype is None else dtype,
            device=self.device,
            grid_thw_list=grid_thw_list,
        )
        return replace(
            metadata,
            position_embeddings=self.patch_embed.pos_emb.position_embeddings(
                grid_thws, grid_thw_list=metadata.grid_thw_list
            ),
        )

    def _forward_single_chunk(
        self,
        pixel_values: torch.Tensor,
        grid_thws: torch.Tensor,
        *,
        grid_thw_list: Optional[Sequence[Sequence[int]]] = None,
        forward_metadata: Optional[KimiK3VisionForwardMetadata] = None,
        allow_cuda_graph: bool = True,
        clone_graph_outputs: bool = False,
    ) -> List[torch.Tensor]:
        if (
            allow_cuda_graph
            and forward_metadata is None
            and pixel_values.is_cuda
            and envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.get()
        ):
            shapes = _resolve_grid_thw_list(grid_thws, grid_thw_list)
            if self.cuda_graph_runner is None:
                from sglang.srt.multimodal.kimi_k3_vit_cuda_graph_runner import (
                    KimiK3ViTCudaGraphRunner,
                )

                self.cuda_graph_runner = KimiK3ViTCudaGraphRunner(
                    self,
                    capacity=(envs.SGLANG_KIMI_K3_VIT_CUDA_GRAPH_CACHE_CAPACITY.get()),
                    min_hits=envs.SGLANG_KIMI_K3_VIT_CUDA_GRAPH_MIN_HITS.get(),
                    max_seqlen=(envs.SGLANG_KIMI_K3_VIT_CUDA_GRAPH_MAX_SEQLEN.get()),
                )
            outputs = self.cuda_graph_runner.run(pixel_values, grid_thws, shapes)
            if clone_graph_outputs:
                # Replaying the same captured shape key for another chunk in the
                # same batch would overwrite static graph output buffers.
                return [out.clone() for out in outputs]
            return outputs
        return self._forward_eager(
            pixel_values,
            grid_thws,
            grid_thw_list=grid_thw_list,
            forward_metadata=forward_metadata,
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thws: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        *,
        grid_hw: Optional[torch.Tensor] = None,
        grid_thw_list: Optional[Sequence[Sequence[int]]] = None,
        forward_metadata: Optional[KimiK3VisionForwardMetadata] = None,
        allow_cuda_graph: bool = True,
    ) -> List[torch.Tensor]:
        # run_dp_sharded_mrope_vision_model calls rope_2d towers with
        # grid_hw=/max_seqlen= keywords (#30878); K3 grids are (t, h, w) and the
        # encoder derives its own varlen metadata, so max_seqlen is unused.
        if grid_thws is None:
            grid_thws = grid_hw
        assert grid_thws.ndim == 2 and grid_thws.size(1) == 3, grid_thws.shape
        if forward_metadata is None:
            token_block = get_kimi_vit_token_block()
            if token_block > 0 and pixel_values.shape[0] > token_block:
                shapes = _resolve_grid_thw_list(grid_thws, grid_thw_list)
                chunks = partition_grid_thw_chunks(shapes, token_block)
                if len(chunks) > 1:
                    outputs: List[torch.Tensor] = []
                    for g_start, g_end, p_start, p_end in chunks:
                        chunk_outputs = self._forward_single_chunk(
                            pixel_values[p_start:p_end],
                            grid_thws[g_start:g_end],
                            grid_thw_list=shapes[g_start:g_end],
                            allow_cuda_graph=allow_cuda_graph,
                            clone_graph_outputs=True,
                        )
                        outputs.extend(chunk_outputs)
                    return outputs
        return self._forward_single_chunk(
            pixel_values,
            grid_thws,
            grid_thw_list=grid_thw_list,
            forward_metadata=forward_metadata,
            allow_cuda_graph=allow_cuda_graph,
        )

    def _forward_eager(
        self,
        pixel_values: torch.Tensor,
        grid_thws: torch.Tensor,
        *,
        grid_thw_list: Optional[Sequence[Sequence[int]]] = None,
        forward_metadata: Optional[KimiK3VisionForwardMetadata] = None,
    ) -> List[torch.Tensor]:
        if forward_metadata is not None:
            grid_thw_list = forward_metadata.grid_thw_list
        hidden_states = self.patch_embed(
            pixel_values,
            grid_thws,
            grid_thw_list=grid_thw_list,
            position_embeddings=(
                None
                if forward_metadata is None
                else forward_metadata.position_embeddings
            ),
        )
        hidden_states = self.encoder(
            hidden_states,
            grid_thws,
            forward_metadata=forward_metadata,
            grid_thw_list=grid_thw_list,
        )
        return tpool_patch_merger(
            hidden_states,
            grid_thws,
            merge_kernel_size=self.merge_kernel_size,
            grid_thw_list=grid_thw_list,
        )


class KimiK3MultiModalProjector(nn.Module):
    """PatchMergerMLPV2: bias-free two-layer MLP over merged patches with a
    post RMSNorm; K3 has no pre-norm, unlike the K2.5 projector."""

    def __init__(self, vision_config):
        super().__init__()
        config = vision_config
        mm_hidden_size = (
            getattr(config, "mm_hidden_size", None) or config.vt_hidden_size
        )
        merge_h, merge_w = config.merge_kernel_size
        self.hidden_size = mm_hidden_size * merge_h * merge_w
        text_hidden_size = getattr(config, "text_hidden_size", None) or getattr(
            config, "hidden_size"
        )
        eps = config.projector_ln_eps

        self.proj = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size, bias=False),
            nn.GELU(),
            nn.Linear(self.hidden_size, text_hidden_size, bias=False),
        )
        self.post_norm = nn.RMSNorm(text_hidden_size, eps=eps)

    def forward(
        self, image_features: Union[torch.Tensor, List[torch.Tensor]]
    ) -> torch.Tensor:
        if isinstance(image_features, (list, tuple)):
            x = concat_or_single(
                [item.reshape(item.shape[0], -1) for item in image_features]
            )
        else:
            x = image_features.reshape(image_features.shape[0], -1)
        return _run_in_token_blocks(
            lambda chunk: self.post_norm(self.proj(chunk)),
            x,
            get_kimi_vit_token_block(),
        )

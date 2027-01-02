# SPDX-License-Identifier: Apache-2.0
"""Cosmos-Dreams causal transformer.

Cosmos-Dreams (Cosmos3-Interactive) reuses the Cosmos3 Omni weights but runs
the GEN pathway autoregressively over latent frames. Each frame is packed as
``[action tokens | vision patches]`` (vision patches only for control-video
checkpoints) and every GEN layer takes one softmax over
``[text K/V | committed clean history K/V | current chunk]``. The caller owns
that block per layer and hands every forward a slot in it: the forward writes
the chunk's post-norm, post-RoPE K/V into the slot and reads the block in place,
so the pipeline commits a clean refresh pass without copying anything.
Control-video clips are committed the same way, as clean vision frames sharing
the target frames' positions.
"""

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, NamedTuple

import msgspec
import torch

from sglang.kernels.ops.diffusion import (
    can_use_fused_inplace_qknorm_rope,
    cosmos_dreams_qknorm_rope_scatter_kv,
    cosmos_dreams_silu_and_mul,
    fused_qknorm_rope_pack_kv,
)
from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.models.dits.cosmos3video import Cosmos3VideoConfig
from sglang.multimodal_gen.configs.models.dits.cosmos_dreams import (
    ACTION_CONDITIONING_MODE,
    ATTENTION_MODE_THREE_WAY,
    TEXT_TOKENS_TRAINING_MAX,
    CosmosDreamsManifest,
    load_cosmos_dreams_manifest,
)
from sglang.multimodal_gen.runtime.distributed import get_sp_world_size
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from sglang.multimodal_gen.runtime.models.dits.cosmos3video import (
    Cosmos3CrossAttention,
    Cosmos3GenDecoderLayer,
    Cosmos3OmniTransformer,
    _apply_qwen3_qk_norm_rope,
    compute_mrope_position_ids_text,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.utils import is_device_stream_capturing

KVPair = tuple[torch.Tensor, torch.Tensor]
logger = init_logger(__name__)

# Request-scoped fast path (enabled for quality="lossless"/"high" on SM100/SM103;
# quality="exact" keeps the reference path bit-for-bit).
_sm100_fast_path_enabled: ContextVar[bool] = ContextVar(
    "cosmos_dreams_sm100_fast_path", default=False
)
_fa4_fwd_cache: Any = False


@contextmanager
def cosmos_dreams_sm100_fast_path(enabled: bool):
    token = _sm100_fast_path_enabled.set(enabled)
    try:
        yield
    finally:
        _sm100_fast_path_enabled.reset(token)


def _is_sm100_or_sm103(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) in ((10, 0), (10, 3))


def _get_fa4_fwd():
    global _fa4_fwd_cache
    if _fa4_fwd_cache is False:
        try:
            from sglang.kernels.ops.attention.flash_attn.cute.interface import (
                _flash_attn_fwd,
            )

            _fa4_fwd_cache = _flash_attn_fwd
        except Exception:
            _fa4_fwd_cache = None
    return _fa4_fwd_cache


def _can_use_sm100_fa4(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    return (
        _sm100_fast_path_enabled.get()
        and q.is_cuda
        and _is_sm100_or_sm103(q.device)
        and q.dtype in (torch.bfloat16, torch.float16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and q.ndim == 4
        and q.shape[0] == 1
        and q.shape[-1] == 128
        and k.shape[2] > 0
        and q.shape[2] % k.shape[2] == 0
        and _get_fa4_fwd() is not None
    )


_FA4_SHORT_KV_THRESHOLD = 4096


def _fa4_split_config(seq_q: int, kv_end: int) -> tuple[int, int, bool]:
    # Short history (<=4096) avoids the split-KV combine kernel via num_splits=1
    # + pack_gqa=True (~25% faster). Long history uses 2 splits for Sq>=384 and
    # 4 splits for Sq<384 on 148-SM Blackwell.
    if kv_end <= _FA4_SHORT_KV_THRESHOLD:
        return 0, 1, True
    return 1, (2 if seq_q >= 384 else 4), False


def _run_mlp_fast(mlp: torch.nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    gate_up_proj = getattr(mlp, "gate_up_proj", None)
    down_proj = getattr(mlp, "down_proj", None)
    act_fn = getattr(mlp, "act_fn", None)
    if (
        gate_up_proj is not None
        and down_proj is not None
        and act_fn is not None
        and type(act_fn).__name__ == "SiluAndMul"
        and hidden.is_cuda
        and hidden.dtype in (torch.bfloat16, torch.float16)
    ):
        gate_up, _ = gate_up_proj(hidden)
        act = cosmos_dreams_silu_and_mul(gate_up)
        out, _ = down_proj(act)
        return out
    return mlp(hidden)


@dataclass
class _DenoiseGraphEntry:
    hidden_in: torch.Tensor
    cos_sin_in: torch.Tensor
    rope_pos_in: torch.Tensor
    null_v_mask: torch.Tensor
    write_offset: torch.Tensor
    seqused_k: torch.Tensor
    q_scratch: torch.Tensor
    hidden_out: torch.Tensor | None = None
    graph: torch.cuda.CUDAGraph | None = None
    warmed: bool = False
    last_had_null: bool = False


@dataclass
class _CleanKVGraphEntry:
    hidden_in: torch.Tensor
    cos_sin_in: torch.Tensor
    rope_pos_in: torch.Tensor
    null_v_mask: torch.Tensor
    write_offset: torch.Tensor
    seqused_k_frames: list[torch.Tensor]
    q_scratch: torch.Tensor
    attn_out_scratch: torch.Tensor
    graph: torch.cuda.CUDAGraph | None = None
    warmed: bool = False
    last_had_null: bool = False


class CosmosDreamsKVSlot(NamedTuple):
    """One layer's K/V views for one forward.

    ``chunk_keys`` and ``chunk_values`` are the last tokens of ``keys`` and
    ``values``, and ``chunk_kv`` is the same chunk as one ``[2, 1, chunk, H_kv, D]``
    view, keys first.
    """

    keys: torch.Tensor
    values: torch.Tensor
    chunk_keys: torch.Tensor
    chunk_values: torch.Tensor
    chunk_kv: torch.Tensor


class CosmosDreamsForwardOutput(msgspec.Struct):
    """Velocity for the current chunk; its K/V are in the forward's slots."""

    video: torch.Tensor


def interleave_action_vision_tokens(
    action_tokens: torch.Tensor, vision_tokens: torch.Tensor
) -> torch.Tensor:
    """Pack ``[B, T, A, D]`` actions and ``[B, T, P, D]`` patches as ``[B, T*(A+P), D]``."""
    if action_tokens.ndim != 4 or vision_tokens.ndim != 4:
        raise ValueError(
            "Cosmos-Dreams interleaving expects action [B,T,A,D] and vision [B,T,P,D], "
            f"got {tuple(action_tokens.shape)} and {tuple(vision_tokens.shape)}"
        )
    if (
        action_tokens.shape[:2] != vision_tokens.shape[:2]
        or action_tokens.shape[-1] != vision_tokens.shape[-1]
    ):
        raise ValueError(
            "Cosmos-Dreams action/vision batch, frame, and hidden sizes must match; "
            f"got {tuple(action_tokens.shape)} and {tuple(vision_tokens.shape)}"
        )
    return torch.cat([action_tokens, vision_tokens], dim=2).flatten(1, 2)


def split_interleaved_action_vision_tokens(
    tokens: torch.Tensor,
    *,
    num_frames: int,
    action_tokens_per_frame: int,
    vision_tokens_per_frame: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of :func:`interleave_action_vision_tokens`."""
    tokens_per_frame = action_tokens_per_frame + vision_tokens_per_frame
    expected = num_frames * tokens_per_frame
    if tokens.ndim != 3 or tokens.shape[1] != expected:
        raise ValueError(
            f"Cosmos-Dreams packed tokens must have shape [B,{expected},D], "
            f"got {tuple(tokens.shape)}"
        )
    framed = tokens.view(
        tokens.shape[0], num_frames, tokens_per_frame, tokens.shape[-1]
    )
    return framed[:, :, :action_tokens_per_frame], framed[
        :, :, action_tokens_per_frame:
    ]


def null_action_token_slices(
    null_frame_indexes: Sequence[int],
    *,
    num_frames: int,
    tokens_per_frame: int,
    action_tokens_per_frame: int,
) -> list[slice]:
    """Flat token slices of the action slots of null-action frames.

    Slices, not a position list: indexing a device tensor with a list uploads the
    list with a blocking copy, and the slots are zeroed in every layer.
    """
    slices: list[slice] = []
    for frame in null_frame_indexes:
        if frame < 0 or frame >= num_frames:
            raise ValueError(
                f"Cosmos-Dreams null action frame {frame} is outside [0, {num_frames})"
            )
        start = frame * tokens_per_frame
        slices.append(slice(start, start + action_tokens_per_frame))
    return slices


def build_cosmos_dreams_position_ids(
    *,
    frame_start: int,
    num_frames: int,
    grid_h: int,
    grid_w: int,
    text_length: int,
    temporal_modality_margin: int,
    fps: float,
    base_fps: float,
    temporal_compression_factor: int,
    action_tokens_per_frame: int,
    null_action_frames: Sequence[int],
    device: torch.device,
) -> torch.Tensor:
    """mRoPE ``(t, h, w)`` ids, shape ``[3, T*(A+P)]``, in interleaved frame order.

    Vision tokens of latent frame ``f`` sit at ``t = f * base_fps / fps`` past the
    text/modality offset with spatial ids reset per frame. The ``A`` action
    tokens of frame ``f`` cover the pixel steps ending at that frame, so at
    ``fps == base_fps`` they sit at ``f - 0.75, f - 0.5, f - 0.25, f``. When the
    chunk's first frame carries a null action, its action tokens are co-located
    with the frame's vision time; later null frames keep the real-action ids.
    FPS modulation is applied even for a single frame, unlike the Cosmos3
    helper, because per-frame clean commits must match the chunk's positions.
    With ``action_tokens_per_frame == 0`` (control-video checkpoints) only the
    vision ids are returned, shape ``[3, T*P]``.
    """
    if frame_start < 0 or num_frames <= 0 or grid_h <= 0 or grid_w <= 0:
        raise ValueError(
            "Cosmos-Dreams mRoPE dimensions must be positive and frame_start non-negative; "
            f"got start={frame_start}, frames={num_frames}, grid={grid_h}x{grid_w}"
        )
    if fps <= 0 or base_fps <= 0:
        raise ValueError(
            f"Cosmos-Dreams FPS values must be positive, got fps={fps}, base_fps={base_fps}"
        )
    offset = float(text_length + temporal_modality_margin)
    patch_count = grid_h * grid_w
    action_count = action_tokens_per_frame

    frame_tps = fps / temporal_compression_factor
    base_tps = base_fps / temporal_compression_factor
    frames = torch.arange(num_frames, dtype=torch.float32, device=device) + frame_start
    vision_t = (frames / frame_tps * base_tps + offset).view(num_frames, 1)
    vision_h = torch.arange(grid_h, dtype=torch.float32, device=device).view(-1, 1)
    vision_w = torch.arange(grid_w, dtype=torch.float32, device=device).view(1, -1)
    vision_ids = torch.stack(
        [
            vision_t.expand(num_frames, patch_count),
            vision_h.expand(grid_h, grid_w)
            .reshape(1, patch_count)
            .expand(num_frames, -1),
            vision_w.expand(grid_h, grid_w)
            .reshape(1, patch_count)
            .expand(num_frames, -1),
        ],
        dim=0,
    )

    if action_count == 0:
        if null_action_frames:
            raise ValueError(
                "Cosmos-Dreams null action frames require action tokens per frame."
            )
        return vision_ids.flatten(1, 2)
    step_start = frame_start * action_count - action_count + 1
    steps = torch.arange(num_frames * action_count, dtype=torch.float32, device=device)
    action_t = (steps + step_start) / fps * base_tps + offset
    action_ids = torch.stack(
        [action_t, torch.zeros_like(action_t), torch.zeros_like(action_t)]
    )
    action_ids = action_ids.view(3, num_frames, action_count).clone()
    if 0 in set(null_action_frames):
        action_ids[0, 0] = vision_ids[0, 0, 0]
    return torch.cat([action_ids, vision_ids], dim=2).flatten(1, 2)


def _pack_kernel_applies(
    attention: Cosmos3CrossAttention,
    q: torch.Tensor,
    kv_slot: CosmosDreamsKVSlot,
    cos_sin_cache: torch.Tensor,
) -> bool:
    return (
        envs.SGLANG_ENABLE_FUSED_QKNORM_ROPE
        and q.device.type == "cuda"
        and q.dtype == kv_slot.chunk_kv.dtype
        and attention.norm_q.weight.dtype == q.dtype
        and attention.norm_k.weight.dtype == q.dtype
        and attention.norm_q.variance_epsilon == attention.norm_k.variance_epsilon
        and can_use_fused_inplace_qknorm_rope(
            attention.head_dim,
            cos_sin_cache.shape[-1],
            True,
            q.dtype,
            cos_sin_cache.dtype,
            pack_kv=True,
        )
    )


def _write_chunk_kv(
    attention: Cosmos3CrossAttention,
    qkv: torch.Tensor,
    *,
    kv_slot: CosmosDreamsKVSlot,
    cos_sin_cache: torch.Tensor,
    rope_positions: torch.Tensor,
    null_token_slices: list[slice],
) -> torch.Tensor:
    batch_size, seq_len = qkv.shape[:2]
    num_q_heads = attention.local_num_attention_heads
    num_kv_heads = attention.local_num_key_value_heads
    qkv = qkv.view(
        batch_size, seq_len, num_q_heads + 2 * num_kv_heads, attention.head_dim
    )
    q = qkv[:, :, :num_q_heads]
    k = qkv[:, :, num_q_heads : num_q_heads + num_kv_heads]
    v = qkv[:, :, num_q_heads + num_kv_heads :]
    if _pack_kernel_applies(attention, q, kv_slot, cos_sin_cache):
        # The slot holds the chunk alone, so the kernel packs no prefix.
        no_prefix = kv_slot.chunk_keys[:, :0]
        fused_qknorm_rope_pack_kv(
            q,
            k,
            v,
            no_prefix,
            no_prefix,
            kv_slot.chunk_kv,
            attention.norm_q.weight,
            attention.norm_k.weight,
            cos_sin_cache,
            rope_positions,
            is_neox=True,
            eps=attention.norm_q.variance_epsilon,
            head_dim=attention.head_dim,
            rope_dim=cos_sin_cache.shape[-1],
        )
    else:
        q, k = _apply_qwen3_qk_norm_rope(
            q,
            k,
            attention.norm_q,
            attention.norm_k,
            attention.head_dim,
            cos_sin_cache,
            rope_positions,
        )
        kv_slot.chunk_keys.copy_(k)
        kv_slot.chunk_values.copy_(v)
    for null_slice in null_token_slices:
        kv_slot.chunk_values[:, null_slice] = 0.0
    return q


def _joint_attention(
    attention: Cosmos3CrossAttention, hidden: torch.Tensor, **attention_kwargs: Any
) -> torch.Tensor:
    qkv, _ = attention.to_qkv(hidden)
    out, _ = attention.to_out(_attend_qkv(attention, qkv, **attention_kwargs))
    return out


def _attend_qkv(
    attention: Cosmos3CrossAttention,
    qkv: torch.Tensor,
    *,
    kv_slot: CosmosDreamsKVSlot,
    clean_frame_ranges: tuple[tuple[int, int, int], ...] | None = None,
    **write_kwargs: Any,
) -> torch.Tensor:
    batch_size, seq_len = qkv.shape[:2]
    q = _write_chunk_kv(attention, qkv, kv_slot=kv_slot, **write_kwargs)
    keys, values = kv_slot.keys, kv_slot.values
    use_fa4 = _can_use_sm100_fa4(q, keys, values)
    fa4_fwd = _get_fa4_fwd() if use_fa4 else None
    if clean_frame_ranges is None:
        if fa4_fwd is not None:
            q_c = q if q.is_contiguous() else q.contiguous()
            out = fa4_fwd(
                q_c,
                keys,
                values,
                causal=False,
                pack_gqa=False,
                num_splits=0,
            )[0]
        else:
            out = attention.attn(q, keys, values)
    else:
        # Batch the projections, but keep attention frame-causal. Each frame
        # reads text + sinks and its own sliding window, including itself.
        tokens = seq_len // len(clean_frame_ranges)
        outputs = []
        for frame, (sink_end, window_start, frame_end) in enumerate(clean_frame_ranges):
            if window_start <= sink_end:
                frame_k, frame_v = keys[:, :frame_end], values[:, :frame_end]
            else:
                frame_k = torch.cat(
                    [keys[:, :sink_end], keys[:, window_start:frame_end]], dim=1
                )
                frame_v = torch.cat(
                    [values[:, :sink_end], values[:, window_start:frame_end]], dim=1
                )
            q_frame = q[:, frame * tokens : (frame + 1) * tokens]
            if fa4_fwd is not None:
                q_fc = q_frame if q_frame.is_contiguous() else q_frame.contiguous()
                outputs.append(
                    fa4_fwd(
                        q_fc,
                        frame_k,
                        frame_v,
                        causal=False,
                        pack_gqa=False,
                        num_splits=0,
                    )[0]
                )
            else:
                outputs.append(attention.attn(q_frame, frame_k, frame_v))
        out = torch.cat(outputs, dim=1)
    return out.reshape(batch_size, seq_len, -1)


class CosmosDreamsCrossAttention(Cosmos3CrossAttention):
    def __init__(self, *args, **kwargs):
        # Backend selection still honors explicit overrides (``--attention-backend``,
        # component overrides) and falls back if the preferred backend is absent.
        super().__init__(
            *args,
            default_attention_backend=default_joint_attention_backend(),
            **kwargs,
        )


def default_joint_attention_backend() -> AttentionBackendEnum | None:
    """``None`` keeps the platform default."""
    if not current_platform.is_cuda():
        return None
    if current_platform.is_sm120():
        return AttentionBackendEnum.FLASHINFER_FA2
    return None


# Graph breaks read the KV history of the request currently replaying.
_denoise_attention: ContextVar[
    Callable[["CosmosDreamsGenDecoderLayer", torch.Tensor], torch.Tensor]
] = ContextVar("cosmos_denoise_attention")


class CosmosDreamsGenDecoderLayer(Cosmos3GenDecoderLayer):
    @eager_on_graph(
        output_factory=lambda self, qkv: qkv.new_empty(
            (
                *qkv.shape[:2],
                self.cross_attention.local_num_attention_heads
                * self.cross_attention.head_dim,
            )
        )
    )
    def live_attention(self, qkv: torch.Tensor) -> torch.Tensor:
        return _denoise_attention.get()(self, qkv)

    def after_attention(
        self, hidden: torch.Tensor, attention_output: torch.Tensor
    ) -> torch.Tensor:
        hidden = hidden + attention_output
        return hidden + self.mlp(self.post_attention_layernorm(hidden))

    def forward(self, hidden: torch.Tensor, **attention_kwargs: Any) -> torch.Tensor:
        attention_output = _joint_attention(
            self.cross_attention, self.input_layernorm(hidden), **attention_kwargs
        )
        return self.after_attention(hidden, attention_output)

    def write_kv(self, hidden: torch.Tensor, **write_kwargs: Any) -> None:
        qkv, _ = self.cross_attention.to_qkv(self.input_layernorm(hidden))
        _write_chunk_kv(self.cross_attention, qkv, **write_kwargs)


def project_actions(
    projection: Any,
    action_latents: torch.Tensor,
    action_domain_ids: torch.Tensor,
    *,
    hidden_size: int,
) -> torch.Tensor:
    """Domain-aware projection of ``[1, N, action_dim]`` tokens.

    One domain id applies to every token; ``N`` ids (``[N]`` or ``[1, N]``)
    route each token through its own domain's weights, which mixed robot and
    camera rows of unified checkpoints need.
    """
    domain_ids = action_domain_ids.reshape(-1)
    if domain_ids.numel() == 1:
        return projection(action_latents, domain_ids)
    tokens = action_latents.shape[1]
    if domain_ids.numel() != tokens:
        raise ValueError(
            f"Cosmos-Dreams per-token domain ids must have one entry per action token: "
            f"{domain_ids.numel()} ids for {tokens} tokens."
        )
    flat = action_latents.reshape(tokens, action_latents.shape[-1])
    return projection(flat, domain_ids).reshape(1, tokens, hidden_size)


class CosmosDreamsTransformer(Cosmos3OmniTransformer):
    """Cosmos3 Omni weights driven as a causal world model.

    Weight names, projections, and the UND text pathway are inherited unchanged;
    only the GEN forward differs (per-frame action/vision interleaving for
    action-conditioned checkpoints, joint attention with committed history, no
    time embedding on clean tokens). Control-video checkpoints carry no action
    tokens; their control clips enter as clean vision frames.
    """

    _gen_layer_cls = CosmosDreamsGenDecoderLayer
    _cross_attention_cls = CosmosDreamsCrossAttention

    def __init__(
        self,
        config: Cosmos3VideoConfig,
        hf_config: dict[str, Any],
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        if current_platform.is_cuda() and current_platform.is_sm120():
            self._supported_attention_backends = self._supported_attention_backends | {
                AttentionBackendEnum.FLASHINFER_FA2
            }
        super().__init__(config=config, hf_config=hf_config, quant_config=quant_config)
        self.manifest: CosmosDreamsManifest = load_cosmos_dreams_manifest(hf_config)
        self._validate_causal_arch(hf_config)
        self.action_tokens_per_frame = self.manifest.action_tokens_per_frame
        self.text_cache_max_len = self.manifest.text_cache_max_len
        self.denoise_runner = None
        self.can_capture_denoise = (
            quant_config is None
            and self.manifest.conditioning_mode == ACTION_CONDITIONING_MODE
        )
        self._quant_config = quant_config
        self._kv_pool: list[torch.Tensor] | None = None
        self._denoise_graphs: dict[
            tuple[tuple[int, ...], int, int], _DenoiseGraphEntry
        ] = {}
        self._clean_kv_graphs: dict[
            tuple[tuple[int, ...], int, int, int], _CleanKVGraphEntry
        ] = {}
        self._monolithic_graph_pool: Any = None
        self._monolithic_graph_failed = False

    def can_use_sm100_fast_path(self, device: torch.device) -> bool:
        return (
            self._quant_config is None
            and _is_sm100_or_sm103(device)
            and _get_fa4_fwd() is not None
        )

    def _clear_monolithic_graphs(self) -> None:
        if hasattr(self, "_denoise_graphs"):
            self._denoise_graphs.clear()
        if hasattr(self, "_clean_kv_graphs"):
            self._clean_kv_graphs.clear()
        if hasattr(self, "_monolithic_graph_pool"):
            self._monolithic_graph_pool = None

    def acquire_kv_pool(
        self, text_kv: Sequence[KVPair], capacity: int
    ) -> list[torch.Tensor]:
        """Return reusable per-layer ``[2, 1, cap, H_kv, D]`` KV buffers."""
        if not text_kv:
            return []
        key0 = text_kv[0][0]
        num_layers = len(text_kv)
        pool = self._kv_pool
        if (
            pool is not None
            and len(pool) == num_layers
            and pool[0].device == key0.device
            and pool[0].dtype == key0.dtype
            and tuple(pool[0].shape[3:]) == tuple(key0.shape[2:])
            and int(pool[0].shape[2]) >= capacity
        ):
            return pool
        self._clear_monolithic_graphs()
        with torch.inference_mode(False), torch.no_grad():
            self._kv_pool = [
                torch.empty(
                    (2, 1, capacity, *key.shape[2:]),
                    device=key.device,
                    dtype=key.dtype,
                )
                for key, _ in text_kv
            ]
        return self._kv_pool

    def release_cuda_graphs(self, reason: str = "weights released") -> None:
        if self.denoise_runner is not None:
            self.denoise_runner.reset(disabled_reason=reason)
            self.denoise_runner = None
        self._clear_monolithic_graphs()
        self._kv_pool = None

    def release_workspaces(self) -> None:
        self.release_cuda_graphs("workspaces released")

    def _validate_causal_arch(self, hf_config: dict[str, Any]) -> None:
        expected_flags = {
            "joint_attn_implementation": ATTENTION_MODE_THREE_WAY,
            "video_temporal_causal": True,
            "unified_3d_mrope_reset_spatial_ids": True,
        }
        for key, expected in expected_flags.items():
            if hf_config.get(key) != expected:
                raise ValueError(
                    f"Unsupported Cosmos-Dreams transformer config: {key}={hf_config.get(key)!r}; "
                    f"expected {expected!r}."
                )
        if self.sound_gen:
            raise ValueError("Cosmos-Dreams does not support joint sound generation.")
        manifest = self.manifest
        mismatches = {
            "temporal_compression_factor": (
                self.temporal_compression_factor,
                manifest.temporal_compression_factor,
            ),
            "latent_patch_size": (self.latent_patch_size, manifest.latent_patch_size),
            "temporal_modality_margin": (
                self.temporal_margin,
                manifest.temporal_modality_margin,
            ),
            "base_fps": (float(self.base_fps), float(manifest.base_fps)),
        }
        if manifest.conditioning_mode == ACTION_CONDITIONING_MODE:
            if not self.config.action_gen:
                raise ValueError(
                    "Action-conditioned Cosmos-Dreams checkpoints must enable action_gen."
                )
            mismatches["action_dim"] = (self.action_dim, manifest.max_action_dim)
            mismatches["num_embodiment_domains"] = (
                self.num_embodiment_domains,
                manifest.action_contract.num_embodiment_domains,
            )
        for name, (arch_value, manifest_value) in mismatches.items():
            if arch_value != manifest_value:
                raise ValueError(
                    f"Cosmos-Dreams {name} differs between transformer config and manifest: "
                    f"{arch_value} != {manifest_value}."
                )
        if get_sp_world_size() > 1:
            raise ValueError(
                "Cosmos-Dreams supports tensor parallelism but not sequence parallelism."
            )

    def encode_und_kv(
        self, text_ids: torch.Tensor, text_mask: torch.Tensor
    ) -> tuple[list[KVPair], int]:
        """Run the UND pathway once; return per-layer K/V trimmed to the real prompt."""
        if (
            text_ids.ndim != 2
            or text_ids.shape[0] != 1
            or text_ids.shape != text_mask.shape
        ):
            raise ValueError(
                "Cosmos-Dreams text ids/mask must be matching [1, S] tensors, got "
                f"{tuple(text_ids.shape)} and {tuple(text_mask.shape)}."
            )
        real_len = int(text_mask[0].sum().item())
        if real_len <= 0:
            raise ValueError(
                "Cosmos-Dreams prompts must contain at least one text token."
            )
        if not bool(text_mask[0, :real_len].all()):
            raise ValueError("Cosmos-Dreams text mask must be a prefix of ones.")
        # +2 for the EOS and vision-start tokens the packer appends after truncation.
        if real_len > TEXT_TOKENS_TRAINING_MAX + 2:
            raise ValueError(
                f"Cosmos-Dreams prompt has {real_len} tokens; training truncated text at "
                f"{TEXT_TOKENS_TRAINING_MAX} tokens."
            )
        if real_len > self.text_cache_max_len:
            logger.warning(
                "Cosmos-Dreams prompt has %d tokens, above the exported text_cache_max_len=%d; "
                "the dense history here handles it, the reference paged engine would not.",
                real_len,
                self.text_cache_max_len,
            )
        text_ids = text_ids[:, :real_len]
        text_mask = text_mask[:, :real_len]
        position_ids, _ = compute_mrope_position_ids_text(
            real_len, temporal_offset=0, device=text_ids.device
        )
        text_kv = self.language_model(text_ids, text_mask, position_ids.unsqueeze(1))
        return text_kv, real_len

    def denoise_blocks(self, hidden: torch.Tensor) -> torch.Tensor:
        for layer in self.gen_layers:
            attention = layer.cross_attention
            qkv, _ = attention.to_qkv(layer.input_layernorm(hidden))
            out, _ = attention.to_out(layer.live_attention(qkv))
            hidden = layer.after_attention(hidden, out)
        return hidden

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        *,
        text_length: int,
        kv_slots: Sequence[CosmosDreamsKVSlot],
        frame_start: int,
        fps: float,
        action_latents: torch.Tensor | None = None,
        action_domain_ids: torch.Tensor | None = None,
        denoise_runner=None,
        null_action_frame_indexes: Sequence[int] = (),
    ) -> CosmosDreamsForwardOutput:
        """Denoise one current chunk.

        ``hidden_states`` is ``[1, C, T, H, W]`` for latent frames
        ``[frame_start, frame_start + T)``; ``action_latents`` is
        ``[1, T * A, action_dim]`` (normalized, zero-padded) and must be omitted
        for control-video checkpoints. ``kv_slots`` holds one slot per layer whose
        block starts with the ``text_length`` prompt tokens.
        """
        if timestep.numel() != 1:
            raise ValueError(
                f"Cosmos-Dreams timestep must be a scalar, got {tuple(timestep.shape)}"
            )
        hidden, layer_kwargs = self._prepare_chunk(
            hidden_states,
            timestep,
            text_length=text_length,
            kv_slots=kv_slots,
            frame_start=frame_start,
            fps=fps,
            action_latents=action_latents,
            action_domain_ids=action_domain_ids,
            null_action_frame_indexes=null_action_frame_indexes,
        )
        normed_in_graph = False
        if denoise_runner is None:
            graph_out = (
                self._try_monolithic_denoise_graph(
                    hidden, kv_slots=kv_slots, **layer_kwargs
                )
                if _sm100_fast_path_enabled.get()
                and hasattr(self, "_try_monolithic_denoise_graph")
                else None
            )
            if graph_out is not None:
                hidden = graph_out
                normed_in_graph = True
            elif _sm100_fast_path_enabled.get():
                residual = hidden
                hidden = self.gen_layers[0].input_layernorm(hidden)
                last_idx = len(self.gen_layers) - 1
                for layer_idx, (layer, kv_slot) in enumerate(
                    zip(self.gen_layers, kv_slots, strict=True)
                ):
                    attn_out = _joint_attention(
                        layer.cross_attention, hidden, kv_slot=kv_slot, **layer_kwargs
                    )
                    hidden, residual = layer.post_attention_layernorm(
                        attn_out, residual
                    )
                    mlp_out = layer.mlp(hidden)
                    if layer_idx < last_idx:
                        hidden, residual = self.gen_layers[
                            layer_idx + 1
                        ].input_layernorm(mlp_out, residual)
                    else:
                        hidden, _ = self.norm_moe_gen(mlp_out, residual)
                normed_in_graph = True
            else:
                for layer, kv_slot in zip(self.gen_layers, kv_slots, strict=True):
                    hidden = layer(hidden, kv_slot=kv_slot, **layer_kwargs)
        else:

            def attend(layer, qkv):
                return _attend_qkv(
                    layer.cross_attention,
                    qkv,
                    kv_slot=kv_slots[layer.layer_idx],
                    **layer_kwargs,
                )

            token = _denoise_attention.set(attend)
            try:
                hidden = denoise_runner(hidden=hidden)
            finally:
                _denoise_attention.reset(token)

        _, _, num_frames, latent_h, latent_w = hidden_states.shape
        if not normed_in_graph:
            hidden = self.norm_moe_gen(hidden)
        _, vision_hidden = split_interleaved_action_vision_tokens(
            hidden,
            num_frames=num_frames,
            action_tokens_per_frame=self.action_tokens_per_frame,
            vision_tokens_per_frame=self._patch_count(latent_h, latent_w),
        )
        video, _ = self.proj_out(vision_hidden.flatten(1, 2))
        return CosmosDreamsForwardOutput(
            video=self.unpatchify(video, num_frames, latent_h, latent_w)
        )

    def write_clean_kv(
        self,
        hidden_states: torch.Tensor,
        *,
        text_length: int,
        kv_slots: Sequence[CosmosDreamsKVSlot],
        frame_start: int,
        fps: float,
        action_latents: torch.Tensor | None = None,
        action_domain_ids: torch.Tensor | None = None,
        null_action_frame_indexes: Sequence[int] = (),
        clean_frame_ranges: tuple[tuple[int, int, int], ...] | None = None,
    ) -> None:
        """Clean-refresh one chunk into ``kv_slots``, a control clip exactly like a clean frame.

        ``clean_frame_ranges`` makes the chunk's attention frame-causal, one
        ``(sink_end, window_start, frame_end)`` token range per frame in the slot block.
        """
        hidden, layer_kwargs = self._prepare_chunk(
            hidden_states,
            None,
            text_length=text_length,
            kv_slots=kv_slots,
            frame_start=frame_start,
            fps=fps,
            action_latents=action_latents,
            action_domain_ids=action_domain_ids,
            null_action_frame_indexes=null_action_frame_indexes,
        )
        if (
            _sm100_fast_path_enabled.get()
            and hasattr(self, "_try_monolithic_clean_kv_graph")
            and self._try_monolithic_clean_kv_graph(
                hidden,
                kv_slots=kv_slots,
                clean_frame_ranges=clean_frame_ranges,
                **layer_kwargs,
            )
        ):
            return
        last_layer_idx = len(kv_slots) - 1
        if _sm100_fast_path_enabled.get() and last_layer_idx > 0:
            residual = hidden
            hidden = self.gen_layers[0].input_layernorm(hidden)
            for layer_idx, (layer, kv_slot) in enumerate(
                zip(self.gen_layers, kv_slots, strict=True)
            ):
                if layer_idx == last_layer_idx:
                    qkv, _ = layer.cross_attention.to_qkv(hidden)
                    _write_chunk_kv(
                        layer.cross_attention, qkv, kv_slot=kv_slot, **layer_kwargs
                    )
                else:
                    attn_out = _joint_attention(
                        layer.cross_attention,
                        hidden,
                        kv_slot=kv_slot,
                        clean_frame_ranges=clean_frame_ranges,
                        **layer_kwargs,
                    )
                    hidden, residual = layer.post_attention_layernorm(
                        attn_out, residual
                    )
                    mlp_out = layer.mlp(hidden)
                    hidden, residual = self.gen_layers[layer_idx + 1].input_layernorm(
                        mlp_out, residual
                    )
            return
        for layer_idx, (layer, kv_slot) in enumerate(
            zip(self.gen_layers, kv_slots, strict=True)
        ):
            if layer_idx == last_layer_idx:
                layer.write_kv(hidden, kv_slot=kv_slot, **layer_kwargs)
            else:
                hidden = layer(
                    hidden,
                    kv_slot=kv_slot,
                    clean_frame_ranges=clean_frame_ranges,
                    **layer_kwargs,
                )

    def _can_use_monolithic_graph(
        self,
        hidden: torch.Tensor,
        kv_slots: Sequence[CosmosDreamsKVSlot],
        cos_sin_cache: torch.Tensor,
        rope_positions: torch.Tensor,
    ) -> tuple[tuple[int, ...], int, int] | None:
        if (
            self._monolithic_graph_failed
            or not _sm100_fast_path_enabled.get()
            or self._quant_config is not None
            or not hidden.is_cuda
            or not _is_sm100_or_sm103(hidden.device)
            or is_device_stream_capturing(hidden.device)
            or _get_fa4_fwd() is None
            or hidden.ndim != 3
            or hidden.shape[0] != 1
            or hidden.dtype not in (torch.bfloat16, torch.float16)
            or not hidden.is_contiguous()
            or self._kv_pool is None
            or len(self._kv_pool) != len(kv_slots)
            or len(self.gen_layers) != len(kv_slots)
            or len(self.gen_layers) == 0
        ):
            return None
        seq_len = int(hidden.shape[1])
        if (
            seq_len <= 0
            or cos_sin_cache.ndim != 2
            or int(cos_sin_cache.shape[0]) > seq_len
            or rope_positions.shape != (seq_len,)
        ):
            return None
        kv_end = int(kv_slots[0].keys.shape[1])
        chunk_start = kv_end - seq_len
        if chunk_start < 0:
            return None
        ptrs: list[int] = []
        for pool_buf, slot in zip(self._kv_pool, kv_slots, strict=True):
            # Ensure offset==0 and slots view our exact reusable pool buffers.
            if (
                slot.keys.data_ptr() != pool_buf[0].data_ptr()
                or slot.values.data_ptr() != pool_buf[1].data_ptr()
                or int(slot.keys.shape[1]) != kv_end
            ):
                return None
            ptrs.append(int(pool_buf.data_ptr()))
        attn0 = self.gen_layers[0].cross_attention
        if (
            attn0.head_dim != 128
            or int(cos_sin_cache.shape[1]) != 128
            or attn0.local_num_attention_heads % attn0.local_num_key_value_heads != 0
        ):
            return None
        return tuple(ptrs), chunk_start, kv_end

    @staticmethod
    def _update_null_mask(
        mask: torch.Tensor,
        null_token_slices: Sequence[slice],
        last_had_null: bool,
    ) -> bool:
        if not null_token_slices:
            if last_had_null:
                mask.zero_()
            return False
        mask.zero_()
        for sl in null_token_slices:
            mask[sl] = 1
        return True

    def _try_monolithic_denoise_graph(
        self,
        hidden: torch.Tensor,
        *,
        kv_slots: Sequence[CosmosDreamsKVSlot],
        cos_sin_cache: torch.Tensor,
        rope_positions: torch.Tensor,
        null_token_slices: list[slice],
    ) -> torch.Tensor | None:
        checked = self._can_use_monolithic_graph(
            hidden, kv_slots, cos_sin_cache, rope_positions
        )
        if checked is None:
            return None
        pool_key, chunk_start, kv_end = checked
        seq_len = int(hidden.shape[1])
        device = hidden.device
        dtype = hidden.dtype
        attn0 = self.gen_layers[0].cross_attention
        hq = attn0.local_num_attention_heads
        hkv = attn0.local_num_key_value_heads
        head_dim = attn0.head_dim
        fa4_fwd = _get_fa4_fwd()
        assert fa4_fwd is not None and self._kv_pool is not None
        kv_pool = self._kv_pool
        split_bucket, num_splits, pack_gqa = _fa4_split_config(seq_len, kv_end)

        key = (pool_key, seq_len, split_bucket)
        entry = self._denoise_graphs.get(key)
        if entry is None:
            with torch.inference_mode(False), torch.no_grad():
                entry = _DenoiseGraphEntry(
                    hidden_in=torch.empty(hidden.shape, device=device, dtype=dtype),
                    cos_sin_in=torch.zeros(
                        (seq_len, head_dim), device=device, dtype=cos_sin_cache.dtype
                    ),
                    rope_pos_in=torch.empty(
                        (seq_len,), device=device, dtype=rope_positions.dtype
                    ),
                    null_v_mask=torch.zeros(
                        (seq_len,), device=device, dtype=torch.uint8
                    ),
                    write_offset=torch.zeros((1,), device=device, dtype=torch.int32),
                    seqused_k=torch.zeros((1,), device=device, dtype=torch.int32),
                    q_scratch=torch.empty(
                        (1, seq_len, hq, head_dim), device=device, dtype=dtype
                    ),
                )
            self._denoise_graphs[key] = entry

        entry.hidden_in.copy_(hidden)
        entry.cos_sin_in[: cos_sin_cache.shape[0]].copy_(cos_sin_cache)
        entry.rope_pos_in.copy_(rope_positions)
        entry.last_had_null = self._update_null_mask(
            entry.null_v_mask, null_token_slices, entry.last_had_null
        )
        entry.write_offset.fill_(chunk_start)
        entry.seqused_k.fill_(kv_end)

        def _run_body() -> torch.Tensor:
            last_idx = len(self.gen_layers) - 1
            residual = entry.hidden_in
            h_cur = self.gen_layers[0].input_layernorm(entry.hidden_in)
            for layer_idx, layer in enumerate(self.gen_layers):
                attn = layer.cross_attention
                qkv, _ = attn.to_qkv(h_cur)
                q = cosmos_dreams_qknorm_rope_scatter_kv(
                    qkv,
                    attn.norm_q.weight,
                    attn.norm_k.weight,
                    entry.cos_sin_in,
                    entry.rope_pos_in,
                    kv_pool[layer_idx],
                    entry.write_offset,
                    entry.null_v_mask,
                    num_q_heads=hq,
                    num_kv_heads=hkv,
                    head_dim=head_dim,
                    eps=attn.norm_q.variance_epsilon,
                    q_out=entry.q_scratch,
                )
                attn_out = fa4_fwd(
                    q,
                    kv_pool[layer_idx][0],
                    kv_pool[layer_idx][1],
                    seqused_k=entry.seqused_k,
                    causal=False,
                    pack_gqa=pack_gqa,
                    num_splits=num_splits,
                )[0].reshape(1, seq_len, hq * head_dim)
                out, _ = attn.to_out(attn_out)
                h_cur, residual = layer.post_attention_layernorm(out, residual)
                mlp_out = _run_mlp_fast(layer.mlp, h_cur)
                if layer_idx < last_idx:
                    h_cur, residual = self.gen_layers[layer_idx + 1].input_layernorm(
                        mlp_out, residual
                    )
                else:
                    h_cur, _ = self.norm_moe_gen(mlp_out, residual)
            return h_cur

        try:
            if not entry.warmed:
                out = _run_body()
                entry.warmed = True
                return out
            if entry.graph is None:
                torch.cuda.current_stream(device).synchronize()
                graph = torch.cuda.CUDAGraph()
                if self._monolithic_graph_pool is None:
                    self._monolithic_graph_pool = torch.cuda.graph_pool_handle()
                with (
                    torch.inference_mode(False),
                    torch.no_grad(),
                    torch.cuda.graph(
                        graph,
                        pool=self._monolithic_graph_pool,
                        capture_error_mode="thread_local",
                    ),
                ):
                    entry.hidden_out = _run_body()
                entry.graph = graph
            entry.graph.replay()
            return entry.hidden_out
        except Exception as exc:
            self._monolithic_graph_failed = True
            self._clear_monolithic_graphs()
            logger.warning(
                "Disabling Cosmos-Dreams monolithic CUDA graph fast path: %s", exc
            )
            return None

    def _try_monolithic_clean_kv_graph(
        self,
        hidden: torch.Tensor,
        *,
        kv_slots: Sequence[CosmosDreamsKVSlot],
        cos_sin_cache: torch.Tensor,
        rope_positions: torch.Tensor,
        null_token_slices: list[slice],
        clean_frame_ranges: tuple[tuple[int, int, int], ...] | None = None,
    ) -> bool:
        checked = self._can_use_monolithic_graph(
            hidden, kv_slots, cos_sin_cache, rope_positions
        )
        if checked is None:
            return False
        pool_key, chunk_start, kv_end = checked
        seq_len = int(hidden.shape[1])
        if clean_frame_ranges is None:
            num_frames = 1
            frame_ends = [kv_end]
        else:
            num_frames = len(clean_frame_ranges)
            if num_frames <= 0 or seq_len % num_frames != 0:
                return False
            # Contiguous prefix only (no split sink+window gap).
            frame_ends = []
            for sink_end, window_start, frame_end in clean_frame_ranges:
                if window_start > sink_end:
                    return False
                frame_ends.append(int(frame_end))

        device = hidden.device
        dtype = hidden.dtype
        attn0 = self.gen_layers[0].cross_attention
        hq = attn0.local_num_attention_heads
        hkv = attn0.local_num_key_value_heads
        head_dim = attn0.head_dim
        fa4_fwd = _get_fa4_fwd()
        assert fa4_fwd is not None and self._kv_pool is not None
        kv_pool = self._kv_pool
        tokens_per_frame = seq_len // num_frames
        split_bucket, num_splits, pack_gqa = _fa4_split_config(
            tokens_per_frame, max(frame_ends)
        )

        key = (pool_key, seq_len, num_frames, split_bucket)
        entry = self._clean_kv_graphs.get(key)
        if entry is None:
            with torch.inference_mode(False), torch.no_grad():
                entry = _CleanKVGraphEntry(
                    hidden_in=torch.empty(hidden.shape, device=device, dtype=dtype),
                    cos_sin_in=torch.zeros(
                        (seq_len, head_dim), device=device, dtype=cos_sin_cache.dtype
                    ),
                    rope_pos_in=torch.empty(
                        (seq_len,), device=device, dtype=rope_positions.dtype
                    ),
                    null_v_mask=torch.zeros(
                        (seq_len,), device=device, dtype=torch.uint8
                    ),
                    write_offset=torch.zeros((1,), device=device, dtype=torch.int32),
                    seqused_k_frames=[
                        torch.zeros((1,), device=device, dtype=torch.int32)
                        for _ in range(num_frames)
                    ],
                    q_scratch=torch.empty(
                        (1, seq_len, hq, head_dim), device=device, dtype=dtype
                    ),
                    attn_out_scratch=torch.empty(
                        (1, seq_len, hq, head_dim), device=device, dtype=dtype
                    ),
                )
            self._clean_kv_graphs[key] = entry

        entry.hidden_in.copy_(hidden)
        entry.cos_sin_in[: cos_sin_cache.shape[0]].copy_(cos_sin_cache)
        entry.rope_pos_in.copy_(rope_positions)
        entry.last_had_null = self._update_null_mask(
            entry.null_v_mask, null_token_slices, entry.last_had_null
        )
        entry.write_offset.fill_(chunk_start)
        for seq_k_t, f_end in zip(entry.seqused_k_frames, frame_ends, strict=True):
            seq_k_t.fill_(f_end)

        def _run_body() -> None:
            last_idx = len(self.gen_layers) - 1
            residual = entry.hidden_in
            h_cur = self.gen_layers[0].input_layernorm(entry.hidden_in)
            for layer_idx, layer in enumerate(self.gen_layers):
                attn = layer.cross_attention
                qkv, _ = attn.to_qkv(h_cur)
                q = cosmos_dreams_qknorm_rope_scatter_kv(
                    qkv,
                    attn.norm_q.weight,
                    attn.norm_k.weight,
                    entry.cos_sin_in,
                    entry.rope_pos_in,
                    kv_pool[layer_idx],
                    entry.write_offset,
                    entry.null_v_mask,
                    num_q_heads=hq,
                    num_kv_heads=hkv,
                    head_dim=head_dim,
                    eps=attn.norm_q.variance_epsilon,
                    q_out=entry.q_scratch,
                )
                if layer_idx == last_idx:
                    return
                if num_frames == 1:
                    fa4_fwd(
                        q,
                        kv_pool[layer_idx][0],
                        kv_pool[layer_idx][1],
                        seqused_k=entry.seqused_k_frames[0],
                        causal=False,
                        pack_gqa=pack_gqa,
                        num_splits=num_splits,
                        out=entry.attn_out_scratch,
                    )
                else:
                    for f_idx in range(num_frames):
                        s0 = f_idx * tokens_per_frame
                        s1 = s0 + tokens_per_frame
                        fa4_fwd(
                            q[:, s0:s1],
                            kv_pool[layer_idx][0],
                            kv_pool[layer_idx][1],
                            seqused_k=entry.seqused_k_frames[f_idx],
                            causal=False,
                            pack_gqa=pack_gqa,
                            num_splits=num_splits,
                            out=entry.attn_out_scratch[:, s0:s1],
                        )
                out, _ = attn.to_out(
                    entry.attn_out_scratch.reshape(1, seq_len, hq * head_dim)
                )
                h_cur, residual = layer.post_attention_layernorm(out, residual)
                mlp_out = _run_mlp_fast(layer.mlp, h_cur)
                h_cur, residual = self.gen_layers[layer_idx + 1].input_layernorm(
                    mlp_out, residual
                )

        try:
            if not entry.warmed:
                _run_body()
                entry.warmed = True
                return True
            if entry.graph is None:
                torch.cuda.current_stream(device).synchronize()
                graph = torch.cuda.CUDAGraph()
                if self._monolithic_graph_pool is None:
                    self._monolithic_graph_pool = torch.cuda.graph_pool_handle()
                with (
                    torch.inference_mode(False),
                    torch.no_grad(),
                    torch.cuda.graph(
                        graph,
                        pool=self._monolithic_graph_pool,
                        capture_error_mode="thread_local",
                    ),
                ):
                    _run_body()
                entry.graph = graph
            entry.graph.replay()
            return True
        except Exception as exc:
            self._monolithic_graph_failed = True
            self._clear_monolithic_graphs()
            logger.warning(
                "Disabling Cosmos-Dreams monolithic clean-KV CUDA graph fast path: %s",
                exc,
            )
            return False

    def _patch_count(self, latent_h: int, latent_w: int) -> int:
        grid_h, grid_w, _, _ = self._pad_to_patch_size(latent_h, latent_w)
        return grid_h * grid_w

    def _prepare_chunk(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor | None,
        *,
        text_length: int,
        kv_slots: Sequence[CosmosDreamsKVSlot],
        frame_start: int,
        fps: float,
        action_latents: torch.Tensor | None,
        action_domain_ids: torch.Tensor | None,
        null_action_frame_indexes: Sequence[int],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        self._validate_chunk_inputs(hidden_states, kv_slots=kv_slots)
        self._validate_action_inputs(
            action_latents, action_domain_ids, null_action_frame_indexes
        )
        _, _, num_frames, latent_h, latent_w = hidden_states.shape
        grid_h, grid_w, _, _ = self._pad_to_patch_size(latent_h, latent_w)
        patch_count = grid_h * grid_w
        action_count = self.action_tokens_per_frame
        hidden = self._embed_chunk(
            hidden_states,
            timestep,
            action_latents=action_latents,
            action_domain_ids=action_domain_ids,
            patch_count=patch_count,
        )
        position_ids = build_cosmos_dreams_position_ids(
            frame_start=frame_start,
            num_frames=num_frames,
            grid_h=grid_h,
            grid_w=grid_w,
            text_length=text_length,
            temporal_modality_margin=self.temporal_margin,
            fps=fps,
            base_fps=self.base_fps,
            temporal_compression_factor=self.temporal_compression_factor,
            action_tokens_per_frame=action_count,
            null_action_frames=null_action_frame_indexes,
            device=hidden.device,
        )
        cos_sin_cache, rope_positions = (
            self.language_model.rotary_emb.build_rope_cache_inputs(
                position_ids.unsqueeze(1), cache_dtype=hidden.dtype
            )
        )
        null_slices = null_action_token_slices(
            null_action_frame_indexes,
            num_frames=num_frames,
            tokens_per_frame=action_count + patch_count,
            action_tokens_per_frame=action_count,
        )
        return hidden, {
            "cos_sin_cache": cos_sin_cache,
            "rope_positions": rope_positions,
            "null_token_slices": null_slices,
        }

    def _validate_chunk_inputs(
        self,
        hidden_states: torch.Tensor,
        *,
        kv_slots: Sequence[CosmosDreamsKVSlot],
    ) -> None:
        if hidden_states.ndim != 5 or hidden_states.shape[0] != 1:
            raise ValueError(
                f"Cosmos-Dreams hidden_states must have shape [1,C,T,H,W], got {tuple(hidden_states.shape)}"
            )
        if len(kv_slots) != self.num_hidden_layers:
            raise ValueError(
                f"Cosmos-Dreams expected {self.num_hidden_layers} K/V slots, got {len(kv_slots)}"
            )
        _, _, num_frames, latent_h, latent_w = hidden_states.shape
        chunk_tokens = num_frames * (
            self.action_tokens_per_frame + self._patch_count(latent_h, latent_w)
        )
        if kv_slots[0].chunk_keys.shape[1] != chunk_tokens:
            raise ValueError(
                f"Cosmos-Dreams K/V slots hold {kv_slots[0].chunk_keys.shape[1]} chunk "
                f"tokens but the chunk has {chunk_tokens}."
            )

    def _validate_action_inputs(
        self,
        action_latents: torch.Tensor | None,
        action_domain_ids: torch.Tensor | None,
        null_action_frame_indexes: Sequence[int],
    ) -> None:
        if self.action_tokens_per_frame > 0:
            if action_latents is None or action_domain_ids is None:
                raise ValueError(
                    "Action-conditioned Cosmos-Dreams checkpoints require action_latents "
                    "and action_domain_ids on every forward."
                )
            return
        if action_latents is not None or action_domain_ids is not None:
            raise ValueError(
                "Cosmos-Dreams control-video checkpoints take no action inputs."
            )
        if null_action_frame_indexes:
            raise ValueError(
                "Cosmos-Dreams control-video checkpoints have no null-action frames."
            )

    def _embed_chunk(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor | None,
        *,
        action_latents: torch.Tensor | None,
        action_domain_ids: torch.Tensor | None,
        patch_count: int,
    ) -> torch.Tensor:
        """Project vision patches and actions, then pack ``[action | vision]`` per frame."""
        _, _, num_frames, latent_h, latent_w = hidden_states.shape
        action_count = self.action_tokens_per_frame
        vision_tokens, _ = self.proj_in(
            self.patchify(hidden_states, num_frames, latent_h, latent_w)
        )
        vision_tokens = vision_tokens.view(1, num_frames, patch_count, self.hidden_size)
        if timestep is not None:
            time_embed = self.time_embedder(timestep.reshape(1).float())
            vision_tokens = vision_tokens + time_embed.to(vision_tokens.dtype).view(
                1, 1, 1, -1
            )
        if action_count == 0:
            return vision_tokens.flatten(1, 2)
        expected_action_shape = (1, num_frames * action_count, self.action_dim)
        if tuple(action_latents.shape) != expected_action_shape:
            raise ValueError(
                f"Cosmos-Dreams actions must have shape {expected_action_shape}, "
                f"got {tuple(action_latents.shape)}"
            )
        action_hidden = project_actions(
            self.action_proj_in,
            action_latents.to(vision_tokens.dtype),
            action_domain_ids,
            hidden_size=self.hidden_size,
        )
        action_hidden = action_hidden + self.action_modality_embed.to(
            action_hidden.dtype
        )
        return interleave_action_vision_tokens(
            action_hidden.view(1, num_frames, action_count, self.hidden_size),
            vision_tokens,
        )


EntryClass = CosmosDreamsTransformer

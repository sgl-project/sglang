# SPDX-License-Identifier: Apache-2.0
"""MAGI-2's εar-VAE: 64 latent channels, 1024 samples at 44.1 kHz per row."""

import types

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import remove_weight_norm, weight_norm

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.layers.attention.selector import get_attn_backend
from sglang.multimodal_gen.runtime.loader.skipped_component import (
    SKIP_VAE_DECODER_LOAD_UNSUPPORTED_REQUEST_ERROR,
    SkipLoadUnsupportedRequestError,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context_or_none,
)
from sglang.multimodal_gen.runtime.models.vaes.cosmos3_avae import (
    OobleckDecoder,
    OobleckResidualUnit,
    Snake1d,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    register_vae_fast_path_gate,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


def _gpu_ear_fast_enabled() -> bool:
    return _HAS_TRITON and torch.cuda.is_available() and envs.SGLANG_MAGI2_EAR_FAST


_rocm_ear_fast_enabled = _gpu_ear_fast_enabled


def _is_exact_ear_request(gate: VaeFastPathGate | None) -> bool:
    if gate is not None and not gate.enabled:
        return True
    ctx = get_forward_context_or_none()
    if ctx is not None and ctx.forward_batch is not None:
        params = getattr(ctx.forward_batch, "sampling_params", None)
        if getattr(params, "quality", None) == "exact":
            return True
    return False


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["L"])
    def _snake1d_kernel(
        x_ptr,
        alpha_exp_ptr,
        inv_beta_ptr,
        out_ptr,
        C,
        L,
        BLOCK_L: tl.constexpr,
    ):
        pid_l = tl.program_id(0).to(tl.int64)
        bc = tl.program_id(1).to(tl.int64)
        c_idx = bc % C
        l_i64 = tl.cast(L, tl.int64)
        offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
        mask = offs < l_i64
        base = bc * l_i64 + offs
        x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
        a = tl.load(alpha_exp_ptr + c_idx).to(tl.float32)
        ib = tl.load(inv_beta_ptr + c_idx).to(tl.float32)
        s = tl.sin(a * x)
        y = x + ib * (s * s)
        tl.store(out_ptr + base, y, mask=mask)


def fused_snake1d(
    x: torch.Tensor, alpha_exp: torch.Tensor, inv_beta: torch.Tensor
) -> torch.Tensor:
    """Single-pass FP32 Snake1d activation ``x + inv_beta * sin(alpha_exp * x)^2``."""
    b, c, length = x.shape
    x_c = x.contiguous()
    out = torch.empty_like(x_c)
    block_l = 512
    with torch.cuda.device(x_c.device):
        _snake1d_kernel[(triton.cdiv(length, block_l), b * c)](
            x_c, alpha_exp, inv_beta, out, c, length, BLOCK_L=block_l, num_warps=4
        )
    return out


def _rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return (x * cos + torch.cat((-b, a), dim=-1) * sin).half()


class _EarBlock(nn.Module):
    """Only attention runs in FP16. Both RoPE and the residual stream use FP32."""

    def __init__(self):
        super().__init__()
        self.pre_norm = nn.LayerNorm(64)
        self.to_qkv = nn.Linear(64, 192, bias=False)
        self.to_out = nn.Linear(64, 64, bias=False)
        self.ff_norm = nn.LayerNorm(64)
        self.up_gate = nn.Linear(64, 512)
        self.down = nn.Linear(256, 64)

    def forward(self, x, cos, sin, attention):
        q, k, v = self.to_qkv(self.pre_norm(x)).unflatten(-1, (3, 2, 32)).unbind(2)
        y = attention.forward(
            _rotate(q, cos, sin), _rotate(k, cos, sin), v.half(), attn_metadata=None
        )
        x = x + self.to_out(y.flatten(2).float())
        up, gate = self.up_gate(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.down(up * F.silu(gate))


def _ear_encoder() -> nn.Sequential:
    layers = [weight_norm(nn.Conv1d(2, 128, 7, padding=3))]
    channels = 128
    for width, stride in zip((128, 256, 512, 1024, 2048), (2, 4, 4, 4, 8), strict=True):
        layers.append(
            nn.Sequential(
                *(OobleckResidualUnit(channels, d) for d in (1, 3, 9)),
                Snake1d(channels),
                weight_norm(
                    nn.Conv1d(
                        channels, width, 2 * stride, stride=stride, padding=stride // 2
                    )
                ),
            )
        )
        channels = width
    layers.extend(
        [Snake1d(channels), weight_norm(nn.Conv1d(channels, 128, 3, padding=1))]
    )
    return nn.Sequential(*layers)


class Magi2EarVAE(nn.Module):
    sample_rate = 44100

    def __init__(self, *, load_decoder: bool = True):
        super().__init__()
        self.register_buffer("mean", torch.empty(64))
        self.register_buffer("std", torch.empty(64))
        self.encoder = _ear_encoder()
        if load_decoder:
            self.register_buffer("inv_freq", torch.empty(16))
            self.layers = nn.ModuleList([_EarBlock(), _EarBlock()])
            self.decoder = OobleckDecoder(
                channels=128,
                input_channels=64,
                audio_channels=2,
                upsampling_ratios=[8, 4, 4, 4, 2],
                channel_multiples=[1, 2, 4, 8, 16],
            )
        else:
            self.inv_freq = None
            self.register_module("layers", None)
            self.register_module("decoder", None)
        self._attn_impl_cache: dict[tuple[bool, bool], object] = {}
        self._rocm_warmed_lengths: set[int] = set()
        self._gpu_fast_gate = VaeFastPathGate()
        self._gpu_fast_gate.enabled = True
        self._gpu_fast_gate.high = True
        register_vae_fast_path_gate(self, self._gpu_fast_gate)

    def fold_weight_norm(self) -> int:
        """Fold weight_norm into plain Conv1d/ConvTranspose1d weights once after load.

        Eliminates 74 per-forward weight_norm recomputations and frees the duplicate
        weight storage (~564 MiB). Idempotent.
        """
        folded = 0
        for m in self.modules():
            if not hasattr(m, "weight_g"):
                continue
            if m.weight_g.is_meta or m.weight_v.is_meta:
                continue
            remove_weight_norm(m)
            folded += 1
        return folded

    def enable_gpu_fast_path(self) -> int:
        """Install fused Triton Snake1d kernels with precomputed exp(alpha)/inv_beta
        across both ``encoder`` and ``decoder``."""
        if not _gpu_ear_fast_enabled():
            return 0
        patched = 0
        for m in self.modules():
            if not isinstance(m, Snake1d) or hasattr(m, "_orig_snake_forward"):
                continue
            if m.alpha.is_meta or m.beta.is_meta:
                continue
            with torch.no_grad():
                a_exp = (
                    (torch.exp(m.alpha) if m.logscale else m.alpha)
                    .reshape(-1)
                    .contiguous()
                )
                inv_b = (
                    (torch.exp(m.beta) if m.logscale else m.beta)
                    .add(1e-9)
                    .reciprocal()
                    .reshape(-1)
                    .contiguous()
                )
            m.register_buffer("_rocm_a_exp", a_exp, persistent=False)
            m.register_buffer("_rocm_inv_b", inv_b, persistent=False)
            m._orig_snake_forward = m.forward
            gate = self._gpu_fast_gate

            def _fused_snake_forward(
                self_s, x: torch.Tensor, _gate: VaeFastPathGate = gate
            ) -> torch.Tensor:
                if (
                    x.is_cuda
                    and x.ndim == 3
                    and x.dtype == torch.float32
                    and not torch.is_grad_enabled()
                    and not torch.compiler.is_compiling()
                    and _gpu_ear_fast_enabled()
                    and not _is_exact_ear_request(_gate)
                    and self_s._rocm_a_exp.device == x.device
                ):
                    return fused_snake1d(x, self_s._rocm_a_exp, self_s._rocm_inv_b)
                return self_s._orig_snake_forward(x)

            m.forward = types.MethodType(_fused_snake_forward, m)
            patched += 1
        return patched

    enable_rocm_fast_path = enable_gpu_fast_path

    @torch.no_grad()
    def warmup_gpu(self, latent_lengths: tuple[int, ...] = (87, 431)) -> None:
        """Warm GPU 1D conv plans and Triton Snake1d kernels for 2s & 10s audio."""
        if self.decoder is None or not torch.cuda.is_available():
            return
        if not self.mean.is_cuda or self.mean.is_meta:
            return
        for length in latent_lengths:
            if length in self._rocm_warmed_lengths:
                continue
            dummy = torch.zeros(
                (length, 64), dtype=self.mean.dtype, device=self.mean.device
            )
            _ = self.decode(dummy)
            del dummy
            self._rocm_warmed_lengths.add(length)
        torch.cuda.synchronize(self.mean.device)

    warmup_rocm = warmup_gpu

    def _get_attention_impl(self, is_cuda: bool):
        key = (is_cuda, current_platform.is_rocm())
        impl = self._attn_impl_cache.get(key)
        if impl is None:
            backend = get_attn_backend(
                32,
                torch.float16,
                supported_attention_backends={
                    AttentionBackendEnum.FA,
                    AttentionBackendEnum.TORCH_SDPA,
                },
                selected_attention_backend=(
                    AttentionBackendEnum.FA
                    if is_cuda and not current_platform.is_rocm()
                    else AttentionBackendEnum.TORCH_SDPA
                ),
            )
            impl = backend.get_impl_cls()(
                num_heads=2,
                num_kv_heads=2,
                head_size=32,
                causal=False,
                softmax_scale=32**-0.5,
            )
            self._attn_impl_cache[key] = impl
        return impl

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """[2, S] stereo at 44.1 kHz -> [S // 1024, 64] normalized means."""
        x = waveform[None].to(self.mean)
        encoded = self.encoder(x)
        del x
        mu, _ = encoded.chunk(2, dim=1)
        out = ((mu[0] - self.mean[:, None]) / self.std[:, None]).T.contiguous()
        del encoded, mu
        return out

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """[A, 64] normalized rows -> [2, A * 1024] stereo samples."""
        if self.decoder is None or self.layers is None or self.inv_freq is None:
            raise SkipLoadUnsupportedRequestError(
                SKIP_VAE_DECODER_LOAD_UNSUPPORTED_REQUEST_ERROR
            )
        x = latents.to(self.mean) * self.std + self.mean
        positions = torch.arange(x.shape[0], device=x.device, dtype=torch.float32)
        phase = torch.outer(positions, self.inv_freq).repeat(1, 2).unsqueeze(1)
        cos, sin = phase.cos(), phase.sin()
        attention = self._get_attention_impl(x.is_cuda)
        x = x.unsqueeze(0)
        for layer in self.layers:
            x = layer(x, cos, sin, attention)
        return self.decoder(x.transpose(1, 2))[0]


EntryClass = Magi2EarVAE

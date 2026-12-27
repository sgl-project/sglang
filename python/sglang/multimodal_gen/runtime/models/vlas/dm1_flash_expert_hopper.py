# SPDX-License-Identifier: Apache-2.0
"""BF16 denoising loop of the DM1-Flash action expert on the Hopper kernels.

A layer takes seven launches. The attention kernel reads the prefix KV caches in
place and takes their length from a device tensor, so one captured graph serves
every request.
"""

from __future__ import annotations

from functools import partial

import msgspec
import torch

from sglang.kernels.jit.utils import parallel_compile
from sglang.kernels.ops.attention.hopper_prefix_attention import (
    build_hopper_prefix_attention,
    can_use_hopper_prefix_attention,
    hopper_prefix_attention,
)
from sglang.kernels.ops.diffusion import (
    build_residual_ada_rmsnorm,
    residual_ada_rmsnorm,
)
from sglang.kernels.ops.gemm.hopper_small_m_gemm import (
    MAX_ROWS,
    build_hopper_small_m_gemm,
    can_use_hopper_small_m_gemm,
    hopper_small_m_gemm,
    hopper_small_m_swiglu_gemm,
)
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_core import (
    DM1FlashCoreModel,
    StepModulations,
    _tp_all_reduce,
)


class _Modulation(msgspec.Struct, frozen=True):
    gain: torch.Tensor  # (1 + norm weight) * (1 + scale)
    shift: torch.Tensor
    gate: torch.Tensor


class _LayerWeights(msgspec.Struct, frozen=True):
    qkv: torch.Tensor
    out: torch.Tensor
    gate_up: torch.Tensor
    down: torch.Tensor
    q_gain: torch.Tensor
    k_gain: torch.Tensor


def _gemm_shapes(core: DM1FlashCoreModel) -> list[tuple[int, int, bool]]:
    # (N, K, SwiGLU) of every weight product in a layer.
    layer = core.action_expert.layers[0]
    attn, mlp = layer.self_attn, layer.mlp
    return [
        (*attn._packed_qkv.shape, False),
        (*attn.o_proj.weight.shape, False),
        (*mlp._packed_gate_up.shape, True),
        (*mlp.down_proj.weight.shape, False),
    ]


class HopperActionExpert:
    def __init__(
        self,
        core: DM1FlashCoreModel,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
        default_mods: StepModulations,
    ) -> None:
        self.core = core
        self.expert = core.action_expert
        self.eps = core.cfg.action_rms_norm_eps
        self.prefix = [(k[0], v[0]) for k, v in zip(k_caches, v_caches)]
        self.weights = [
            _LayerWeights(
                qkv=layer.self_attn._packed_qkv,
                out=layer.self_attn.o_proj.weight,
                gate_up=layer.mlp._packed_gate_up,
                down=layer.mlp.down_proj.weight,
                q_gain=1.0 + layer.self_attn.q_norm.weight.float(),
                k_gain=1.0 + layer.self_attn.k_norm.weight.float(),
            )
            for layer in self.expert.layers
        ]
        self.default_steps = self.fuse(default_mods)

    @staticmethod
    def supports(core: DM1FlashCoreModel) -> bool:
        attn = core.action_expert.layers[0].self_attn
        weight = attn.o_proj.weight
        if weight.device.type != "cuda" or weight.dtype != torch.bfloat16:
            return False
        return (
            core.cfg.chunk_size <= MAX_ROWS
            and can_use_hopper_prefix_attention(
                attn.num_heads, attn.num_kv_heads, attn.head_dim, attn.rotary_dim
            )
            and all(
                can_use_hopper_small_m_gemm(*shape, gated=gated)
                for *shape, gated in _gemm_shapes(core)
            )
        )

    @staticmethod
    def build_kernels(core: DM1FlashCoreModel) -> bool:
        """Compile every kernel of the loop, or return False when the model has no kernels.

        Raises when the JIT toolchain is unavailable.
        """
        if not HopperActionExpert.supports(core):
            return False
        attn = core.action_expert.layers[0].self_attn
        width = core.cfg.action_hidden_size
        parallel_compile(
            [
                *(partial(build_hopper_small_m_gemm, *s) for s in _gemm_shapes(core)),
                partial(
                    build_hopper_prefix_attention, attn.num_heads, attn.num_kv_heads
                ),
                partial(build_residual_ada_rmsnorm, width, torch.bfloat16),
                partial(build_residual_ada_rmsnorm, width, torch.float32),
            ]
        )
        return True

    def fuse(self, step_mods: StepModulations) -> list[list[_Modulation]]:
        """Per step: attention and MLP modulation of every layer in order, then the final norm."""
        norms = [
            norm.weight
            for layer in self.expert.layers
            for norm in (layer.input_layernorm, layer.post_attention_layernorm)
        ]
        norms.append(self.expert.norm.weight)
        steps = []
        for attn_mods, mlp_mods, final_mod in step_mods:
            mods = [m for pair in zip(attn_mods, mlp_mods) for m in pair]
            fused = []
            for weight, mod in zip(norms, [*mods, final_mod], strict=True):
                scale, shift, gate = mod[0].chunk(3)
                gain = (1.0 + weight.float()) * (1.0 + scale)
                fused.append(_Modulation(gain, shift.clone(), gate.clone()))
            steps.append(fused)
        return steps

    def denoise(
        self,
        noise: torch.Tensor,
        invalid_action: torch.Tensor,
        suffix_pos: torch.Tensor,
        prefix_len: torch.Tensor,
        steps: list[list[_Modulation]],
    ) -> torch.Tensor:
        """Euler integration from t=1 to 0. ``prefix_len`` is int32 ``[1]`` on the device."""
        out_proj = self.core.action_out_proj
        angles = (suffix_pos + self.expert.offsets).float()[:, None]
        angles = angles * self.expert.inv_freq
        cos, sin = angles.cos(), angles.sin()
        x = noise.float().masked_fill(invalid_action, 0.0)
        # The masked entries of x start at zero and a zero rate keeps them there.
        rate = torch.where(invalid_action, 0.0, -1.0 / len(steps))
        for mods in steps:
            hidden = self.core.action_in_proj(x)
            branch = gate = None
            for idx, w in enumerate(self.weights):
                attn_mod, mlp_mod = mods[2 * idx], mods[2 * idx + 1]
                normed = residual_ada_rmsnorm(
                    hidden, attn_mod.gain, attn_mod.shift, self.eps, branch, gate
                )
                attended = hopper_prefix_attention(
                    hopper_small_m_gemm(normed, w.qkv),
                    *self.prefix[idx],
                    prefix_len,
                    cos,
                    sin,
                    w.q_gain,
                    w.k_gain,
                    self.eps,
                )
                branch = self._reduce(hopper_small_m_gemm(attended, w.out))
                normed = residual_ada_rmsnorm(
                    hidden, mlp_mod.gain, mlp_mod.shift, self.eps, branch, attn_mod.gate
                )
                activated = hopper_small_m_swiglu_gemm(normed, w.gate_up)
                branch = self._reduce(hopper_small_m_gemm(activated, w.down))
                gate = mlp_mod.gate
            final = residual_ada_rmsnorm(
                hidden,
                mods[-1].gain,
                mods[-1].shift,
                self.eps,
                branch,
                gate,
                out_dtype=torch.float32,
            )
            # With 50 rows on H200, cuBLAS runs this orientation in half the time of `final @ weight.T`.
            velocity = torch.mm(out_proj.weight, final.t()).t() + out_proj.bias
            x = torch.addcmul(x, velocity, rate)
        return x

    def _reduce(self, x: torch.Tensor) -> torch.Tensor:
        return _tp_all_reduce(x, self.core.tp_size, self.core.tp_group)

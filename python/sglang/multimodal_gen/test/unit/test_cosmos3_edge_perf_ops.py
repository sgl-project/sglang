# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Cosmos3-Edge SM100 fused Linear+ReLU^2 and GEN CUDA Graph runner."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.cosmos3_edge_sm100_ops import (
    can_use_sm100_quack_relu_sq,
    quack_linear_relu_sq,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3_gen_graph import (
    Cosmos3GenGraphRunner,
)


def _batch(quality: str):
    return SimpleNamespace(sampling_params=SimpleNamespace(quality=quality))


def _is_sm100() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 10 and minor in (0, 3)


class _MockCosmos3Transformer(nn.Module):
    """Minimal Cosmos3-like transformer that consumes cached_kv and cached_gen_rope_inputs."""

    def __init__(self, channels: int = 8, num_layers: int = 2, head_dim: int = 8):
        super().__init__()
        self.latent_patch_size = 2
        self.sp_size = 1
        self.tp_size = 1
        self._gen_layers_torch_compiled = False
        self.step_precision_controller = None
        self.layerwise_offload_managers: list = []
        self.gen_layers = nn.ModuleList(
            [nn.Linear(channels, channels, bias=False) for _ in range(num_layers)]
        )
        self.head_dim = head_dim
        self.cached_kv: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self.cached_gen_rope_inputs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.eager_calls = 0

    def reset_cache(self) -> None:
        self.cached_kv = {}
        self.cached_gen_rope_inputs = {}

    def populate_cache(
        self,
        keys: tuple[str, ...],
        text_lens: dict[str, int],
        gen_tokens_per_batch: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        ragged_pair: tuple[str, str] | None = None,
    ) -> None:
        for key in keys:
            s_txt = text_lens[key]
            self.cached_kv[key] = [
                (
                    torch.randn(1, s_txt, 1, self.head_dim, device=device, dtype=dtype),
                    torch.randn(1, s_txt, 1, self.head_dim, device=device, dtype=dtype),
                )
                for _ in self.gen_layers
            ]
            cs = torch.randn(
                gen_tokens_per_batch, self.head_dim, device=device, dtype=dtype
            )
            pos = torch.arange(gen_tokens_per_batch, device=device, dtype=torch.int64)
            self.cached_gen_rope_inputs[key] = (cs, pos)
        if ragged_pair is not None:
            b0, b1 = ragged_pair
            cs0, _ = self.cached_gen_rope_inputs[b0]
            cs1, _ = self.cached_gen_rope_inputs[b1]
            cs_comb = torch.cat((cs0, cs1), dim=0)
            pos_comb = torch.arange(cs_comb.shape[0], device=device, dtype=torch.int64)
            self.cached_gen_rope_inputs[f"__ragged__:{b0}:{b1}"] = (cs_comb, pos_comb)

    def forward(
        self,
        *,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        cache_key: str = "default",
        noisy_frame_mask: torch.Tensor | None = None,
        action_latents: torch.Tensor | None = None,
        cfg_text_branches=None,
        **kwargs,
    ):
        self.eager_calls += 1
        x = hidden_states
        # Flatten spatial channels to last dim for simple layer math.
        b, c, t, h, w = x.shape
        x_flat = x.permute(0, 2, 3, 4, 1).contiguous()
        t_scale = (timestep.to(x.dtype) * 1e-3).view(b, 1, 1, 1, 1)
        x_flat = x_flat + t_scale
        if noisy_frame_mask is not None:
            x_flat = x_flat * noisy_frame_mask.permute(0, 2, 3, 4, 1).to(x.dtype)

        if cfg_text_branches is not None:
            b0_key, b1_key = cfg_text_branches[0][0], cfg_text_branches[1][0]
            rope_cs, _ = self.cached_gen_rope_inputs[f"__ragged__:{b0_key}:{b1_key}"]
            kv_b0 = self.cached_kv[b0_key]
            kv_b1 = self.cached_kv[b1_key]
            rope_bias = rope_cs.mean(dim=0).view(1, 1, 1, 1, c)
            for i, layer in enumerate(self.gen_layers):
                k0, v0 = kv_b0[i]
                k1, v1 = kv_b1[i]
                ctx0 = (k0.mean(dim=(1, 2)) + v0.mean(dim=(1, 2))).view(1, 1, 1, 1, c)
                ctx1 = (k1.mean(dim=(1, 2)) + v1.mean(dim=(1, 2))).view(1, 1, 1, 1, c)
                ctx = torch.cat((ctx0, ctx1), dim=0)
                x_flat = layer(x_flat) + 0.1 * ctx + 0.05 * rope_bias
        else:
            rope_cs, _ = self.cached_gen_rope_inputs[cache_key]
            kv = self.cached_kv[cache_key]
            rope_bias = rope_cs.mean(dim=0).view(1, 1, 1, 1, c)
            for i, layer in enumerate(self.gen_layers):
                ku, vu = kv[i]
                ctx = (ku.mean(dim=(1, 2)) + vu.mean(dim=(1, 2))).view(1, 1, 1, 1, c)
                x_flat = layer(x_flat) + 0.1 * ctx + 0.05 * rope_bias

        out_video = x_flat.permute(0, 4, 1, 2, 3).contiguous()
        if action_latents is not None:
            out_action = action_latents + t_scale.view(b, 1, 1) * 0.5
            return (out_video, out_action)
        return out_video


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 Blackwell GPU")
@pytest.mark.parametrize("m", [400, 800, 4096])
def test_sm100_quack_linear_relu_sq_fp64_oracle(m: int):
    torch.manual_seed(0)
    k, n = 2048, 9216
    device = torch.device("cuda")
    linear = nn.Linear(k, n, bias=False, device=device, dtype=torch.bfloat16)
    x = torch.randn(1, m, k, device=device, dtype=torch.bfloat16) * 0.25

    with (
        torch.inference_mode(),
        set_forward_context(
            current_timestep=0,
            attn_metadata=None,
            forward_batch=_batch("lossless"),
        ),
    ):
        assert can_use_sm100_quack_relu_sq(x, linear)
        fused = quack_linear_relu_sq(x, linear.weight)
        eager = F.relu(F.linear(x, linear.weight))
        eager = eager * eager

    oracle = F.relu(x.double() @ linear.weight.double().t()).square()
    fused_rms = (fused.double() - oracle).pow(2).mean().sqrt().item()
    eager_rms = (eager.double() - oracle).pow(2).mean().sqrt().item()
    assert fused.shape == (1, m, n)
    assert fused.dtype == torch.bfloat16
    # Single-round FP32 epilogue strictly improves accuracy over two BF16 rounds.
    assert fused_rms <= eager_rms


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 Blackwell GPU")
def test_sm100_quack_linear_relu_sq_quality_exact_and_guards():
    device = torch.device("cuda")
    linear = nn.Linear(2048, 9216, bias=False, device=device, dtype=torch.bfloat16)
    linear_bias = nn.Linear(2048, 9216, bias=True, device=device, dtype=torch.bfloat16)
    x = torch.randn(1, 64, 2048, device=device, dtype=torch.bfloat16)

    with torch.inference_mode():
        with set_forward_context(
            current_timestep=0,
            attn_metadata=None,
            forward_batch=_batch("exact"),
        ):
            assert not can_use_sm100_quack_relu_sq(x, linear)

        with set_forward_context(
            current_timestep=0,
            attn_metadata=None,
            forward_batch=_batch("lossless"),
        ):
            assert can_use_sm100_quack_relu_sq(x, linear)
            assert not can_use_sm100_quack_relu_sq(x, linear_bias)
            assert not can_use_sm100_quack_relu_sq(x[:, :8, :], linear)
            # Forward hook on linear must bypass the fast path.
            handle = linear.register_forward_hook(lambda m, i, o: o)
            try:
                assert not can_use_sm100_quack_relu_sq(x, linear)
            finally:
                handle.remove()


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 Blackwell GPU")
def test_sm100_quack_linear_relu_sq_cuda_graph_capture():
    torch.manual_seed(1)
    device = torch.device("cuda")
    linear = nn.Linear(2048, 9216, bias=False, device=device, dtype=torch.bfloat16)
    x_static = torch.randn(2, 400, 2048, device=device, dtype=torch.bfloat16) * 0.2

    with (
        torch.inference_mode(),
        set_forward_context(
            current_timestep=0,
            attn_metadata=None,
            forward_batch=_batch("lossless"),
        ),
    ):
        eager = quack_linear_relu_sq(x_static, linear.weight)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_static = quack_linear_relu_sq(x_static, linear.weight)
        g.replay()
        assert torch.equal(out_static, eager)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_cosmos3_gen_graph_runner_multi_request_and_cfg_switch_bit_exact():
    torch.manual_seed(7)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    transformer = _MockCosmos3Transformer().to(device=device, dtype=dtype)
    runner = Cosmos3GenGraphRunner(max_gen_tokens=4096, max_entries=4)

    def _run_step(
        req_gen: int,
        latents: torch.Tensor,
        ts: torch.Tensor,
        cache_key: str,
        cfg_text_branches=None,
        action_latents: torch.Tensor | None = None,
    ):
        def _call(**kw):
            return transformer(
                hidden_states=kw["hidden_states"],
                timestep=kw["timestep"],
                cache_key=cache_key,
                noisy_frame_mask=kw["noisy_frame_mask"],
                action_latents=kw["action_latents"],
                cfg_text_branches=cfg_text_branches,
            )

        out = runner.try_run(
            transformer=transformer,
            server_args=None,
            req_gen=req_gen,
            hidden_states=latents,
            timestep=ts,
            fps=24.0,
            cache_key=cache_key,
            noisy_frame_mask=None,
            sound_latents=None,
            action_latents=action_latents,
            action_domain_ids=None,
            action_noisy_mask=None,
            action_fps=None,
            action_start_frame_offset=1,
            control_latents=None,
            transfer_share_vision_temporal_positions=True,
            cfg_text_branches=cfg_text_branches,
            extra_kwargs={},
            call_transformer=_call,
        )
        if out is None:
            out = _call(
                hidden_states=latents,
                timestep=ts,
                noisy_frame_mask=None,
                sound_latents=None,
                action_latents=action_latents,
                action_domain_ids=None,
                action_noisy_mask=None,
            )
            runner.mark_warmed(
                hidden_states=latents,
                timestep=ts,
                noisy_frame_mask=None,
                sound_latents=None,
                action_latents=action_latents,
                action_domain_ids=None,
                action_noisy_mask=None,
                is_ragged_cfg=cfg_text_branches is not None,
                transfer_share_vision_temporal_positions=True,
            )
        return out

    branches = (("uncond", None, None, 12), ("cond", None, None, 24))

    with (
        torch.inference_mode(),
        set_forward_context(
            current_timestep=0,
            attn_metadata=None,
            forward_batch=_batch("lossless"),
        ),
    ):
        # Simulate 3 independent requests with cache resets and B=2 -> B=1 CFG cutoff.
        for req_gen, s_cond in ((1, 24), (2, 24), (3, 30)):
            transformer.reset_cache()
            transformer.populate_cache(
                keys=("uncond", "cond"),
                text_lens={"uncond": 12, "cond": s_cond},
                gen_tokens_per_batch=16,
                device=device,
                dtype=dtype,
                ragged_pair=("uncond", "cond"),
            )
            orig_kv_cond_id = id(transformer.cached_kv["cond"][0][0])
            orig_rope_id = id(
                transformer.cached_gen_rope_inputs["__ragged__:uncond:cond"][0]
            )

            # Steps 0..3: B=2 ragged CFG.
            for step in range(4):
                lat2 = torch.randn(2, 8, 1, 8, 8, device=device, dtype=dtype)
                ts2 = torch.full((2,), 1000.0 - 50.0 * step, device=device)
                ref2 = transformer(
                    hidden_states=lat2,
                    timestep=ts2,
                    cache_key="cfg_batched_ragged",
                    cfg_text_branches=branches,
                )
                got2 = _run_step(
                    req_gen, lat2, ts2, "cfg_batched_ragged", cfg_text_branches=branches
                )
                assert torch.equal(got2, ref2)

            # Steps 4..6: B=1 post-CFG conditional.
            for step in range(4, 7):
                lat1 = torch.randn(1, 8, 1, 8, 8, device=device, dtype=dtype)
                ts1 = torch.full((1,), 1000.0 - 50.0 * step, device=device)
                ref1 = transformer(
                    hidden_states=lat1,
                    timestep=ts1,
                    cache_key="cond",
                )
                got1 = _run_step(req_gen, lat1, ts1, "cond")
                assert torch.equal(got1, ref1)

            # Original cache dicts must never be left pointing to static graph buffers.
            assert id(transformer.cached_kv["cond"][0][0]) == orig_kv_cond_id
            assert (
                id(transformer.cached_gen_rope_inputs["__ragged__:uncond:cond"][0])
                == orig_rope_id
            )

        # Verify tuple output (video + action) capture and replay.
        act = torch.randn(1, 4, 8, device=device, dtype=dtype)
        lat1 = torch.randn(1, 8, 1, 8, 8, device=device, dtype=dtype)
        ts1 = torch.full((1,), 500.0, device=device)
        for _ in range(3):
            ref_tuple = transformer(
                hidden_states=lat1,
                timestep=ts1,
                cache_key="cond",
                action_latents=act,
            )
            got_tuple = _run_step(4, lat1, ts1, "cond", action_latents=act)
            assert isinstance(got_tuple, tuple) and len(got_tuple) == 2
            assert torch.equal(got_tuple[0], ref_tuple[0])
            assert torch.equal(got_tuple[1], ref_tuple[1])

        # At least 3 distinct graph keys were captured (B=2 s=24, B=1 s=24, B=2 s=30, B=1 s=30, tuple)
        # and LRU kept the cache bounded at max_entries.
        assert len(runner._entries) == runner.max_entries
        # Verify replay does NOT invoke transformer.forward eagerly.
        calls_before = transformer.eager_calls
        got_replay = _run_step(4, lat1, ts1, "cond", action_latents=act)
        assert transformer.eager_calls == calls_before
        assert isinstance(got_replay, tuple) and torch.equal(
            got_replay[0], ref_tuple[0]
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_cosmos3_gen_graph_runner_exact_and_token_limit_bypass():
    device = torch.device("cuda")
    dtype = torch.bfloat16
    transformer = _MockCosmos3Transformer().to(device=device, dtype=dtype)
    transformer.populate_cache(
        keys=("cond",),
        text_lens={"cond": 10},
        gen_tokens_per_batch=16,
        device=device,
        dtype=dtype,
    )
    runner = Cosmos3GenGraphRunner(max_gen_tokens=8, max_entries=2)
    lat = torch.randn(1, 8, 1, 8, 8, device=device, dtype=dtype)  # 16 tokens > 8
    ts = torch.full((1,), 500.0, device=device)

    with torch.inference_mode():
        # Bypass when gen_tokens > max_gen_tokens.
        with set_forward_context(
            current_timestep=0,
            attn_metadata=None,
            forward_batch=_batch("lossless"),
        ):
            runner.mark_warmed(
                hidden_states=lat,
                timestep=ts,
                noisy_frame_mask=None,
                sound_latents=None,
                action_latents=None,
                action_domain_ids=None,
                action_noisy_mask=None,
                is_ragged_cfg=False,
                transfer_share_vision_temporal_positions=True,
            )
            out = runner.try_run(
                transformer=transformer,
                server_args=None,
                req_gen=1,
                hidden_states=lat,
                timestep=ts,
                fps=24.0,
                cache_key="cond",
                noisy_frame_mask=None,
                sound_latents=None,
                action_latents=None,
                action_domain_ids=None,
                action_noisy_mask=None,
                action_fps=None,
                action_start_frame_offset=1,
                control_latents=None,
                transfer_share_vision_temporal_positions=True,
                cfg_text_branches=None,
                extra_kwargs={},
                call_transformer=lambda **kw: transformer(
                    hidden_states=kw["hidden_states"],
                    timestep=kw["timestep"],
                    cache_key="cond",
                ),
            )
            assert out is None
            assert len(runner._entries) == 0

        # Bypass when forward_batch=_batch("exact").
        runner_big = Cosmos3GenGraphRunner(max_gen_tokens=4096, max_entries=2)
        with set_forward_context(
            current_timestep=0,
            attn_metadata=None,
            forward_batch=_batch("exact"),
        ):
            out_exact = runner_big.try_run(
                transformer=transformer,
                server_args=None,
                req_gen=1,
                hidden_states=lat,
                timestep=ts,
                fps=24.0,
                cache_key="cond",
                noisy_frame_mask=None,
                sound_latents=None,
                action_latents=None,
                action_domain_ids=None,
                action_noisy_mask=None,
                action_fps=None,
                action_start_frame_offset=1,
                control_latents=None,
                transfer_share_vision_temporal_positions=True,
                cfg_text_branches=None,
                extra_kwargs={},
                call_transformer=lambda **kw: transformer(
                    hidden_states=kw["hidden_states"],
                    timestep=kw["timestep"],
                    cache_key="cond",
                ),
            )
            assert out_exact is None
            assert len(runner_big._entries) == 0

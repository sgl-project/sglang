import unittest
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.dllm.algorithm.sigma import SigmaDiffusion
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.models.nemotron_labs_sigma import NemotronLabsSigmaModel, SigmaLayer
from sglang.srt.models.sigma_optimizations import SigmaGraphSnapshot
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=25, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@dataclass
class Metadata:
    kv_indptr: torch.Tensor
    kv_indices: torch.Tensor
    qo_indptr: torch.Tensor
    max_extend_len: int = 32
    custom_mask: object = None
    block_boundaries: torch.Tensor | None = None
    windows: dict = field(default_factory=dict)


def fixture(prefix, slot, device="cpu", batch_size=1, width=32):
    def t(x):
        return torch.tensor(x, device=device, dtype=torch.long)

    prefixes = [prefix] * batch_size
    positions = torch.cat(
        [torch.arange(width, device=device) + value for value in prefixes]
    )
    kv_indptr = t([index * prefix for index in range(batch_size + 1)])
    qo_indptr = t([index * width for index in range(batch_size + 1)])
    batch = SimpleNamespace(
        batch_size=batch_size,
        forward_mode="dllm",
        out_cache_loc_is_physical=True,
        mha_one_shot=False,
        attn_attend_prefix_cache=False,
        extend_seq_lens_cpu=[width] * batch_size,
        extend_prefix_lens_cpu=prefixes,
        input_ids=t([0] * (width * batch_size)),
        positions=positions,
        seq_lens=t([prefix + width] * batch_size),
        req_pool_indices=t([slot + i for i in range(batch_size)]),
        out_cache_loc=torch.arange(width * batch_size, device=device) + slot,
        iteration_ids=None,
        iteration_cols=None,
        input_embeds=None,
    )
    backend = SimpleNamespace(
        forward_metadata=Metadata(
            kv_indptr,
            torch.arange(prefix * batch_size, device=device) + slot,
            qo_indptr,
            max_extend_len=width,
            block_boundaries=(
                t([[p + 1, p + width] for p in prefixes]) if width == 33 else None
            ),
        ),
        dcp_size=1,
        enable_deterministic=False,
        dllm_attention=None,
    )
    return backend, batch, batch.positions


def make_graph_model(algorithm):
    # These tests supply their own graph callable, so no backbone layers are needed.
    config = SimpleNamespace(
        vocab_size=7,
        embed_dim=2,
        hidden_size=8,
        num_hidden_layers=0,
        rms_norm_eps=1e-5,
        head_dim=4,
        max_position_embeddings=128,
        rope_parameters=dict(
            original_max_position_embeddings=128,
            rope_theta=10000.0,
            beta_fast=32.0,
            beta_slow=1.0,
        ),
    )
    runtime = SimpleNamespace(dllm=SimpleNamespace(dllm_algorithm=algorithm))
    with patch("sglang.srt.runtime_context.get_exec", return_value=runtime):
        model = NemotronLabsSigmaModel(config)
    model._sigma_cache_limit = 1
    return model


class TestSigmaPersistentGraphs(CustomTestCase):
    def test_self_spec_snapshot_refreshes_fused_mask_and_slot_mapping(self):
        old, batch, positions = fixture(5, 10, batch_size=4, width=33)
        new, next_batch, next_positions = fixture(7, 80, batch_size=4, width=33)
        verify = fixture(7, 80, batch_size=4, width=32)
        self.assertFalse(SigmaGraphSnapshot.eligible(old, batch))
        self.assertTrue(SigmaGraphSnapshot.eligible(old, batch, max_batch_size=4))
        self.assertEqual(
            SigmaGraphSnapshot.key(old, batch, positions),
            SigmaGraphSnapshot.key(new, next_batch, next_positions),
        )
        self.assertNotEqual(
            SigmaGraphSnapshot.key(old, batch, positions),
            SigmaGraphSnapshot.key(*verify),
        )
        snapshot = SigmaGraphSnapshot(old, batch, positions)
        mask_ptr = snapshot.metadata.block_boundaries.data_ptr()
        snapshot.update(new, next_batch, next_positions)
        self.assertEqual(snapshot.metadata.block_boundaries.data_ptr(), mask_ptr)
        torch.testing.assert_close(
            snapshot.metadata.block_boundaries, new.forward_metadata.block_boundaries
        )
        torch.testing.assert_close(
            snapshot.metadata.kv_indptr, new.forward_metadata.kv_indptr
        )
        torch.testing.assert_close(
            snapshot.metadata.qo_indptr, new.forward_metadata.qo_indptr
        )
        torch.testing.assert_close(
            snapshot.batch.out_cache_loc, next_batch.out_cache_loc
        )
        torch.testing.assert_close(snapshot.positions, next_positions)

    def test_full_self_spec_cache_keeps_existing_graph_replayable(self):
        model = make_graph_model("SigmaSelfSpec")
        backend, batch, positions = fixture(5, 10, batch_size=4)

        def run(kind):
            model.begin_sigma_block(False)
            return model.persistent_sigma_graph(
                kind,
                (positions,),
                positions,
                batch,
                lambda snapshot: snapshot,
                self_spec=True,
            )

        with (
            patch(
                "sglang.srt.model_executor.forward_context.get_attn_backend",
                return_value=backend,
            ),
            patch(
                "sglang.srt.models.sigma_optimizations.SigmaTensorGraph",
                return_value=lambda x: x,
            ) as capture,
        ):
            self.assertIs(run("draft"), positions)
            self.assertIsNone(run("verify"))
            self.assertIs(run("draft"), positions)
        self.assertEqual(capture.call_count, 1)
        self.assertEqual(
            model.sigma_self_spec_graphs["draft"],
            {"captures": 1, "cache_hits": 1, "eager_fallbacks": 0},
        )
        self.assertEqual(model.sigma_self_spec_graphs["verify"]["eager_fallbacks"], 1)

    def test_graph_eligibility_respects_batch_size_restriction(self):
        for batch_size in range(1, 9):
            with self.subTest(batch_size=batch_size):
                backend, batch, _ = fixture(5, 10, batch_size=batch_size)
                self.assertEqual(
                    SigmaGraphSnapshot.eligible(backend, batch),
                    batch_size <= 2,
                )

    def test_snapshot_bucket_refresh_and_overflow(self):
        backend, batch, pos = fixture(5, 10)
        state = SigmaGraphSnapshot(backend, batch, pos)
        ptrs = (
            state.metadata.kv_indices.data_ptr(),
            state.positions.data_ptr(),
            state.batch.out_cache_loc.data_ptr(),
        )
        newer, new_batch, new_pos = fixture(7, 80)
        self.assertEqual(
            SigmaGraphSnapshot.key(backend, batch, pos),
            SigmaGraphSnapshot.key(newer, new_batch, new_pos),
        )
        state.update(newer, new_batch, new_pos)
        self.assertEqual(
            ptrs,
            (
                state.metadata.kv_indices.data_ptr(),
                state.positions.data_ptr(),
                state.batch.out_cache_loc.data_ptr(),
            ),
        )
        torch.testing.assert_close(
            state.metadata.kv_indices[:7], newer.forward_metadata.kv_indices
        )
        torch.testing.assert_close(
            state.batch.req_pool_indices, new_batch.req_pool_indices
        )
        torch.testing.assert_close(state.batch.out_cache_loc, new_batch.out_cache_loc)
        self.assertEqual(state.metadata.kv_indices[-1], 0)
        larger, lb, lp = fixture(9, 90)
        self.assertNotEqual(
            SigmaGraphSnapshot.key(newer, new_batch, new_pos),
            SigmaGraphSnapshot.key(larger, lb, lp),
        )
        with self.assertRaises(ValueError):
            state.update(larger, lb, lp)
        backend.forward_metadata.custom_mask = torch.ones(1)
        self.assertFalse(SigmaGraphSnapshot.eligible(backend, batch))

    def test_step_math_ddim_ddpm_and_final(self):
        torch.manual_seed(7)
        for sampler in ("ddim", "ddpm"):
            z = torch.randn(1, 32, 2, dtype=torch.float64)
            prev = torch.randn(1, 32, 2)
            gamma, ng = (
                torch.tensor(1.0, dtype=torch.float64),
                torch.tensor(-1.0, dtype=torch.float64),
            )
            noise = torch.randn_like(z)
            fake = SimpleNamespace(_sigma_step_settings=(3.0, 0.3, sampler, False))
            fake.prepare_latents = lambda z, g, p: (z.float() + p, z.float())
            fake.encode = lambda x, p, b, c: x
            fake.readout = lambda h, z, g, output_mode, fused=False: (
                (h, None) if output_mode == "logits" else (None, h.tanh())
            )
            out = NemotronLabsSigmaModel.compute_sigma_step(
                fake, z, gamma, prev, ng, noise, torch.arange(32), None, False
            )
            c = (z.float() + prev).tanh()
            u = z.float().tanh()
            estimate = (u + 3 * (c - u)).double()
            a = (-gamma).sigmoid().sqrt()
            s = gamma.sigmoid().sqrt()
            eps = (z - a * estimate) / s / 0.3
            estimate = (z - s * eps) / a
            an = (-ng).sigmoid().sqrt()
            sn = ng.sigmoid().sqrt()
            if sampler == "ddim":
                expected = an * estimate + sn * eps
            else:
                weight = -(ng - gamma).expm1()
                expected = (
                    (1 - weight) * an / a * z
                    + weight * an * estimate
                    + weight.sqrt() * sn * noise
                )
            torch.testing.assert_close(out[2], expected, rtol=0, atol=0)
            torch.testing.assert_close(out[3], c, rtol=0, atol=0)
            final = NemotronLabsSigmaModel.compute_sigma_step(
                fake, z, gamma, prev, ng, noise, torch.arange(32), None, True
            )
            torch.testing.assert_close(final[1], z.float() + prev)
            torch.testing.assert_close(final[2], z)

    def test_residual_stream_matches_layer_math_fp32(self):
        torch.manual_seed(7)
        config = SimpleNamespace(
            sigma_native_fusions=True,
            hidden_size=8,
            head_dim=4,
            num_attention_heads=2,
            num_key_value_heads=2,
            intermediate_size=12,
            rms_norm_eps=1e-6,
        )
        with patch(
            "sglang.srt.layers.linear.get_parallel",
            return_value=SimpleNamespace(tp_group=None, tp_size=1),
        ):
            layer = SigmaLayer(config, layer_id=0)

        class Attention(nn.Linear):
            def forward(self, x, *args):
                return super().forward(x)

        layer.self_attn = Attention(8, 8, bias=False)
        layer.mlp = nn.Linear(8, 8, bias=False)
        x = torch.randn(4, 8)
        reference = layer(x, None, None, None)
        h, res = layer.forward_stream(x, None, None, None, None)
        torch.testing.assert_close(h + res, reference)
        reference2 = layer(reference, None, None, None)
        h, res = layer.forward_stream(h, res, None, None, None)
        torch.testing.assert_close(h + res, reference2)

    def test_zero_bootstrap_matches_no_self_conditioning(self):
        from sglang.srt.models.nemotron_labs_sigma import SigmaLatentInputProjection

        model = SimpleNamespace(
            replaid_input_linear=SigmaLatentInputProjection(2, 8),
            replaid_selfcond_linear=nn.Linear(2, 8, bias=False),
            replaid_gamma_linear=nn.Linear(64, 8, bias=False),
            time_freq=torch.linspace(-5, 5, 32).exp(),
            embed_tokens=nn.Embedding(7, 8, dtype=torch.bfloat16),
            config=SimpleNamespace(embed_dim=2),
        )
        z = torch.randn(1, 32, 2, dtype=torch.float64)
        g = torch.tensor(0.3)
        with torch.no_grad():
            a = NemotronLabsSigmaModel.prepare_latents(model, z, g, None)
            b = NemotronLabsSigmaModel.prepare_latents(
                model, z, g, torch.zeros_like(z, dtype=torch.float32)
            )
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_invalid_step_graph_configuration(self):
        for options in (
            dict(persistent_graphs=True),
            dict(cuda_graphs=True, step_graphs=True),
            dict(
                cuda_graphs=True,
                persistent_graphs=True,
                step_graphs=True,
                batch_cfg=False,
            ),
        ):
            with self.assertRaises(ValueError):
                SigmaDiffusion(DllmConfig("SigmaDiffusion", options, 32, -1, 1))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_persistent_reuse_changed_prefix_slots_and_lru(self):
        model = make_graph_model("SigmaDiffusion")
        x = torch.ones(2, device="cuda")
        cache = torch.arange(1024, device="cuda", dtype=torch.float32)

        def factory(state):
            def fn(inputs):
                mask = (
                    torch.arange(state.capacity, device="cuda")
                    < state.metadata.kv_indptr[1]
                )
                return (
                    inputs
                    + (cache[state.metadata.kv_indices] * mask).sum()
                    + state.positions.sum()
                    + state.batch.out_cache_loc.sum()
                )

            return fn

        with torch.no_grad():
            for i, (prefix, slot) in enumerate(((5, 10), (7, 80), (9, 90), (5, 10))):
                backend, batch, pos = fixture(prefix, slot, "cuda")
                model.begin_sigma_block(True, True)
                with patch(
                    "sglang.srt.model_executor.forward_context.get_attn_backend",
                    return_value=backend,
                ):
                    actual = model.persistent_sigma_graph(
                        ("test",), (x,), pos, batch, factory
                    )
                expected = (
                    x
                    + cache[backend.forward_metadata.kv_indices].sum()
                    + pos.sum()
                    + batch.out_cache_loc.sum()
                )
                torch.testing.assert_close(actual, expected)
                self.assertLessEqual(len(model._sigma_graph_cache), 1)
            self.assertEqual(model.sigma_graph_captures, 3)
            self.assertEqual(model.sigma_graph_hits, 1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_native_fused_rope_packed_strides(self):
        from sglang.kernels.ops.attention.rope import (
            apply_rope_with_cos_sin_cache_inplace,
        )

        qkv = torch.randn(6, 1024, device="cuda", dtype=torch.bfloat16) * 0.1
        q, k, v = qkv.split((512, 256, 256), dim=-1)
        q, k, v = q.view(6, 4, 128), k.view(6, 2, 128), v.view(6, 2, 128)
        old_q, old_k, old_v = q.clone(), k.clone(), v.clone()
        positions = torch.tensor([0, 3, 7, 11, 128, 2047], device="cuda")
        freq = 1000000.0 ** (-torch.arange(0, 128, 2, device="cuda").float() / 128)
        angles = torch.arange(2048, device="cuda")[:, None] * freq
        cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
        c, s = cache[positions].chunk(2, dim=-1)
        c = torch.cat((c, c), -1)[:, None]
        s = torch.cat((s, s), -1)[:, None]

        def reference(t):
            a, b = t.float().chunk(2, -1)
            return (t.float() * c + torch.cat((-b, a), -1) * s).bfloat16()

        apply_rope_with_cos_sin_cache_inplace(q, k, cache, positions, is_neox=True)
        torch.testing.assert_close(q, reference(old_q), atol=2e-3, rtol=1e-2)
        torch.testing.assert_close(k, reference(old_k), atol=2e-3, rtol=1e-2)
        torch.testing.assert_close(v, old_v, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()

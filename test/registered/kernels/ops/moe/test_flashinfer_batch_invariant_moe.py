# SPDX-License-Identifier: Apache-2.0
"""Tests for the FlashInfer batch-invariant BF16 MoE runner on SM100/103/107.

Covers:
1. Exact round-trip of in-place ``[gate; up] <-> 8-row interleaved`` W13 layout
   against ``BatchInvariantBf16Config.prepare_weights``.
2. Numerical accuracy across gated ``silu`` (with and without clamp), ungated
   ``relu2``, ``routed_scaling_factor != 1``, ``apply_router_weight_on_input``,
   ``-1`` dropped routes, and empty batches.
3. Bitwise batch invariance across prefix lengths and random row permutations.
4. Real ``FusedMoE`` CUDA-graph capture + partial single-expert / single-half
   weight refit (verifying untouched experts are not double-interleaved and
   ``load_format='direct'`` is guarded), plus per-layer ``auto`` fallback vs
   explicit rejection.
"""

import os
import unittest

import torch
import torch.nn.functional as F

from sglang.srt.batch_invariant_ops.flashinfer_support import flashinfer_bi_supported
from sglang.srt.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
    model_parallel_is_initialized,
)
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.flashinfer_batch_invariant import (
    DIRECT_WEIGHT_UPDATE_ERROR,
    FlashInferBatchInvariantMoeQuantInfo,
    FlashInferBatchInvariantRunnerCore,
    _initial_tune_max_tokens,
    interleave_w13_gate_up_inplace,
    restore_w13_gate_up_inplace,
)
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopK
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.runtime_context import get_flags
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, publish_build_topology

register_cuda_ci(est_time=25, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


def _moe_bi_supported() -> bool:
    return torch.cuda.is_available() and flashinfer_bi_supported(
        torch.cuda.current_device(), "moe_bf16"
    )


def _reference_moe(
    x: torch.Tensor,
    w13_gate_up: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    is_gated: bool = True,
    activation: str = "silu",
    gemm1_clamp_limit: float | None = None,
    swiglu_limit: float | None = None,
    routed_scaling_factor: float | None = None,
    apply_router_weight_on_input: bool = False,
) -> torch.Tensor:
    num_tokens, hidden = x.shape
    if num_tokens == 0:
        return torch.empty_like(x)
    topk = topk_ids.shape[1]
    wts = topk_weights.float()
    if routed_scaling_factor is not None and routed_scaling_factor != 1.0:
        wts = wts * routed_scaling_factor
    if apply_router_weight_on_input:
        assert topk == 1
        x = x * wts.to(x.dtype)
        wts = torch.ones_like(wts, dtype=torch.float32)

    x_rep = (
        x.unsqueeze(1)
        .expand(num_tokens, topk, hidden)
        .reshape(num_tokens * topk, hidden)
    )
    flat_ids = topk_ids.reshape(-1)
    out = torch.zeros(num_tokens * topk, hidden, dtype=torch.float32, device=x.device)
    inter = w2.shape[2]
    for e in range(w13_gate_up.shape[0]):
        mask = flat_ids == e
        if not mask.any():
            continue
        g1 = x_rep[mask].float() @ w13_gate_up[e].float().T
        if is_gated and activation == "silu":
            gate, up = g1[:, :inter], g1[:, inter:]
            if gemm1_clamp_limit is not None:
                # Step-style post-SiLU clamp (_swiglu_silu_clamp_mul).
                gate = F.silu(gate).clamp(max=gemm1_clamp_limit)
                up = up.clamp(min=-gemm1_clamp_limit, max=gemm1_clamp_limit)
                h = (gate * up).to(x.dtype)
            else:
                if swiglu_limit is not None:
                    gate = gate.clamp(max=swiglu_limit)
                    up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
                h = (F.silu(gate) * up).to(x.dtype)
        elif not is_gated and activation == "relu2":
            h = F.relu(g1).square().to(x.dtype)
        else:
            raise ValueError(f"Unsupported reference activation: {activation}")
        out[mask] = h.float() @ w2[e].float().T
    valid = (topk_ids >= 0).to(torch.float32)
    return (
        (out.view(num_tokens, topk, hidden) * (wts * valid).unsqueeze(-1)).sum(dim=1)
    ).to(x.dtype)


@unittest.skipUnless(
    _moe_bi_supported(), "Requires SM100/103/107 with FlashInfer BI MoE"
)
class TestFlashInferBatchInvariantMoE(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        set_global_server_args_for_scheduler(
            ServerArgs(model_path="dummy", enable_deterministic_inference=True)
        )
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29647")
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("WORLD_SIZE", "1")
        os.environ.setdefault("LOCAL_RANK", "0")
        if not torch.distributed.is_initialized():
            init_distributed_environment(
                world_size=1, rank=0, local_rank=0, backend="gloo"
            )
        if not model_parallel_is_initialized():
            publish_build_topology(tp_size=1, ep_size=1, pp_size=1)
            initialize_model_parallel(backend="gloo")

    def test_interleave_matches_flashinfer_and_restores_bitwise(self):
        from flashinfer.fused_moe import BatchInvariantBf16Config, SwiGLU

        torch.manual_seed(0)
        e, inter, hidden = 8, 128, 256
        w13_orig = (
            torch.randn(e, 2 * inter, hidden, device="cuda", dtype=torch.bfloat16) / 15
        )
        w2 = torch.randn(e, hidden, inter, device="cuda", dtype=torch.bfloat16) / 15

        w31 = torch.cat([w13_orig[:, inter:], w13_orig[:, :inter]], dim=1)
        expected_w1i = BatchInvariantBf16Config.prepare_weights(
            w31, w2, activation=SwiGLU()
        )["w1i"]

        w13 = w13_orig.clone()
        orig_ptr = w13.data_ptr()
        interleave_w13_gate_up_inplace(w13)
        self.assertEqual(w13.data_ptr(), orig_ptr)
        self.assertTrue(torch.equal(w13, expected_w1i))

        restore_w13_gate_up_inplace(w13)
        self.assertEqual(w13.data_ptr(), orig_ptr)
        self.assertTrue(torch.equal(w13, w13_orig))

    def test_numerics_and_contract_variants(self):
        torch.manual_seed(7)
        # Use 0.15 with larger inputs on clamped cases so pre-SiLU clamp
        # (swiglu_limit: silu(min(g, 0.15)) <= 0.0806) and post-SiLU clamp
        # (gemm1_clamp_limit: min(silu(g), 0.15) == 0.15) clearly diverge.
        cases = [
            # (m, inter, hidden, e, topk, is_gated, act, gemm1_limit, swiglu_limit, scale, on_input, drop_slot)
            (0, 128, 256, 8, 2, True, "silu", None, None, None, False, False),
            (3, 768, 2048, 128, 8, True, "silu", None, None, None, False, False),
            (64, 128, 512, 8, 2, True, "silu", None, 0.15, None, False, False),
            (64, 128, 512, 8, 2, True, "silu", 0.15, None, None, False, False),
            (32, 128, 512, 8, 2, False, "relu2", None, None, None, False, False),
            (19, 128, 512, 8, 2, True, "silu", None, None, 2.5, False, True),
            (17, 128, 512, 8, 1, True, "silu", None, None, 2.5, True, False),
        ]
        for (
            m,
            inter,
            hidden,
            e,
            topk,
            is_gated,
            act,
            gemm1_limit,
            swiglu_limit,
            scale,
            on_input,
            drop_slot,
        ) in cases:
            with self.subTest(
                m=m,
                act=act,
                gemm1_limit=gemm1_limit,
                swiglu_limit=swiglu_limit,
                scale=scale,
                on_input=on_input,
                drop=drop_slot,
            ):
                x_scale = 0.5 if (gemm1_limit or swiglu_limit) else 0.1
                x = (
                    torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16)
                    * x_scale
                )
                w13_rows = 2 * inter if is_gated else inter
                w13_orig = (
                    torch.randn(
                        e, w13_rows, hidden, device="cuda", dtype=torch.bfloat16
                    )
                    / 15
                )
                w2 = (
                    torch.randn(e, hidden, inter, device="cuda", dtype=torch.bfloat16)
                    / 15
                )
                logits = torch.randn(max(m, 1), e, device="cuda", dtype=torch.float32)[
                    :m
                ]
                topk_weights, topk_ids = torch.topk(logits, topk, dim=-1)
                topk_weights = torch.softmax(topk_weights, dim=-1).to(torch.bfloat16)
                topk_ids = topk_ids.to(torch.int32)
                if drop_slot and m > 0:
                    topk_ids[::2, -1] = -1

                ref = _reference_moe(
                    x,
                    w13_orig,
                    w2,
                    topk_weights,
                    topk_ids,
                    is_gated=is_gated,
                    activation=act,
                    gemm1_clamp_limit=gemm1_limit,
                    swiglu_limit=swiglu_limit,
                    routed_scaling_factor=scale,
                    apply_router_weight_on_input=on_input,
                )

                if scale is not None:
                    # Exercise the serving path where TopK fuses routed_scaling_factor
                    # into topk_weights via FusedMoE.should_fuse_routed_scaling_factor_in_topk.
                    with get_flags().moe.override(
                        runner_backend=MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT,
                        runner_backend_explicit=True,
                    ):
                        moe = FusedMoE(
                            num_experts=e,
                            top_k=topk,
                            hidden_size=hidden,
                            intermediate_size=inter,
                            layer_id=0,
                            params_dtype=torch.bfloat16,
                            activation=act,
                            is_gated=is_gated,
                            routed_scaling_factor=scale,
                            apply_router_weight_on_input=on_input,
                        ).cuda()
                    self.assertTrue(moe.should_fuse_routed_scaling_factor_in_topk)
                    moe.w13_weight.data.copy_(w13_orig)
                    moe.w2_weight.data.copy_(w2)
                    moe.quant_method.process_weights_after_loading(moe)
                    router = TopK(
                        top_k=topk,
                        layer_id=0,
                        renormalize=True,
                        routed_scaling_factor=scale,
                        apply_routed_scaling_factor_on_output=(
                            moe.should_fuse_routed_scaling_factor_in_topk
                        ),
                    )
                    router.bind_runner_backend(moe.runner_backend)
                    topk_out = router(x, logits)
                    if drop_slot and m > 0:
                        topk_out.topk_ids[::2, -1] = -1
                    ref_scaled = _reference_moe(
                        x,
                        w13_orig,
                        w2,
                        topk_out.topk_weights / scale,
                        topk_out.topk_ids,
                        is_gated=is_gated,
                        activation=act,
                        routed_scaling_factor=scale,
                        apply_router_weight_on_input=on_input,
                    )
                    out = moe(x, topk_out)
                    torch.testing.assert_close(out, ref_scaled, rtol=2e-2, atol=2e-2)
                    continue

                w13 = w13_orig.clone()
                if is_gated:
                    interleave_w13_gate_up_inplace(w13)
                cfg = MoeRunnerConfig(
                    num_experts=e,
                    num_local_experts=e,
                    hidden_size=hidden,
                    intermediate_size_per_partition=inter,
                    top_k=topk,
                    params_dtype=torch.bfloat16,
                    activation=act,
                    is_gated=is_gated,
                    gemm1_clamp_limit=gemm1_limit,
                    swiglu_limit=swiglu_limit,
                    routed_scaling_factor=scale,
                    apply_router_weight_on_input=on_input,
                )
                core = FlashInferBatchInvariantRunnerCore(cfg)
                qinfo = FlashInferBatchInvariantMoeQuantInfo(
                    w13_weight=w13,
                    w2_weight=w2,
                )
                out = core.run_from_dispatch(
                    StandardDispatchOutput(
                        x, None, StandardTopKOutput(topk_weights, topk_ids, None)
                    ),
                    qinfo,
                    cfg,
                ).hidden_states
                torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

    def test_bitwise_batch_invariance_prefixes_and_permutations(self):
        torch.manual_seed(42)
        m, inter, hidden, e, topk = 512, 256, 1024, 32, 4
        x = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16) / 10
        w13 = (
            torch.randn(e, 2 * inter, hidden, device="cuda", dtype=torch.bfloat16) / 15
        )
        w2 = torch.randn(e, hidden, inter, device="cuda", dtype=torch.bfloat16) / 15
        interleave_w13_gate_up_inplace(w13)

        # Skewed routing: experts 0..3 stay completely empty, expert 4 is hot.
        topk_ids = torch.randint(4, e, (m, topk), device="cuda", dtype=torch.int32)
        topk_ids[:, 0] = 4
        topk_weights = torch.softmax(torch.randn(m, topk, device="cuda"), dim=-1)

        cfg = MoeRunnerConfig(
            num_experts=e,
            num_local_experts=e,
            hidden_size=hidden,
            intermediate_size_per_partition=inter,
            top_k=topk,
            params_dtype=torch.bfloat16,
            activation="silu",
            is_gated=True,
        )
        core = FlashInferBatchInvariantRunnerCore(cfg)
        qinfo = FlashInferBatchInvariantMoeQuantInfo(w13_weight=w13, w2_weight=w2)

        def run(hs, wts, ids):
            return core.run_from_dispatch(
                StandardDispatchOutput(hs, None, StandardTopKOutput(wts, ids, None)),
                qinfo,
                cfg,
            ).hidden_states

        full = run(x, topk_weights, topk_ids)
        for prefix in (1, 7, 16, 64, 65, 128, 257):
            with self.subTest(prefix=prefix):
                sub = run(x[:prefix], topk_weights[:prefix], topk_ids[:prefix])
                self.assertTrue(torch.equal(sub, full[:prefix]))

        perm = torch.randperm(m, device="cuda")
        permuted = run(x[perm], topk_weights[perm], topk_ids[perm])
        self.assertTrue(torch.equal(permuted, full[perm]))

    def test_fused_moe_cuda_graph_and_partial_expert_refit(self):
        torch.manual_seed(123)
        e, inter, hidden, topk, m = 8, 128, 256, 2, 16
        w1_src = torch.randn(e, inter, hidden, device="cuda", dtype=torch.bfloat16) / 15
        w3_src = torch.randn(e, inter, hidden, device="cuda", dtype=torch.bfloat16) / 15
        w2_src = torch.randn(e, hidden, inter, device="cuda", dtype=torch.bfloat16) / 15

        def build_loaded_layer(w1_t, w3_t, w2_t) -> FusedMoE:
            with get_flags().moe.override(
                runner_backend=MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT,
                runner_backend_explicit=True,
            ):
                layer = FusedMoE(
                    num_experts=e,
                    top_k=topk,
                    hidden_size=hidden,
                    intermediate_size=inter,
                    layer_id=0,
                    params_dtype=torch.bfloat16,
                    routed_scaling_factor=2.5,
                ).cuda()
            for eid in range(e):
                layer.weight_loader(
                    layer.w13_weight, w1_t[eid], f"experts.{eid}.w1.weight", "w1", eid
                )
                layer.weight_loader(
                    layer.w13_weight, w3_t[eid], f"experts.{eid}.w3.weight", "w3", eid
                )
                layer.weight_loader(
                    layer.w2_weight, w2_t[eid], f"experts.{eid}.w2.weight", "w2", eid
                )
            layer.quant_method.process_weights_after_loading(layer)
            return layer

        layer = build_loaded_layer(w1_src, w3_src, w2_src)
        self.assertEqual(
            layer.runner_backend, MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT
        )
        self.assertTrue(layer.should_fuse_routed_scaling_factor_in_topk)
        self.assertEqual(layer._direct_weight_update_error, DIRECT_WEIGHT_UPDATE_ERROR)
        w13_ptr = layer.w13_weight.data_ptr()
        w2_ptr = layer.w2_weight.data_ptr()

        x = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16) / 10
        topk_ids = torch.randint(0, e, (m, topk), device="cuda", dtype=torch.int32)
        # Ensure both expert 0 (will be refit) and other experts are routed.
        topk_ids[0, 0] = 0
        topk_ids[1, 0] = 3
        topk_weights = torch.softmax(torch.randn(m, topk, device="cuda"), dim=-1) * 2.5
        topk_out = StandardTopKOutput(topk_weights, topk_ids, None)

        eager_before = layer(x, topk_out)
        # Capture CUDA graph over FusedMoE forward.
        static_x = x.clone()
        static_out = torch.empty_like(eager_before)
        # Warmup before capture
        _ = layer(static_x, topk_out)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static_out.copy_(layer(static_x, topk_out))
        g.replay()
        self.assertTrue(torch.equal(static_out, eager_before))

        # Partial refit #1 (standard begin_weight_update -> partial write -> end_weight_update):
        # Update ONLY expert 0's w1 (gate) half; leave w3 and experts 1..7 untouched.
        new_w1_e0 = torch.randn(inter, hidden, device="cuda", dtype=torch.bfloat16) / 10
        w1_ref = w1_src.clone()
        w1_ref[0] = new_w1_e0

        layer.quant_method.restore_weights_before_loading(layer)
        layer.weight_loader(layer.w13_weight, new_w1_e0, "experts.0.w1.weight", "w1", 0)
        layer.quant_method.process_weights_after_loading(layer)

        self.assertEqual(layer.w13_weight.data_ptr(), w13_ptr)
        self.assertEqual(layer.w2_weight.data_ptr(), w2_ptr)

        fresh_layer = build_loaded_layer(w1_ref, w3_src, w2_src)
        expected_after = fresh_layer(x, topk_out)
        self.assertFalse(torch.equal(expected_after, eager_before))
        self.assertTrue(torch.equal(layer(x, topk_out), expected_after))
        g.replay()
        self.assertTrue(torch.equal(static_out, expected_after))

        # Partial refit #2: raw weight_loader call WITHOUT restore_weights_before_loading
        # (exercises maybe_restore_flashinfer_bi_w13_for_load entry hook, and
        # verifies forward refuses canonical W13 until post-load runs).
        new_w3_e2 = torch.randn(inter, hidden, device="cuda", dtype=torch.bfloat16) / 10
        w3_ref = w3_src.clone()
        w3_ref[2] = new_w3_e2
        layer.weight_loader(layer.w13_weight, new_w3_e2, "experts.2.w3.weight", "w3", 2)
        with self.assertRaisesRegex(RuntimeError, "process_weights_after_loading"):
            layer(x, topk_out)
        layer.quant_method.process_weights_after_loading(layer)
        fresh_layer_2 = build_loaded_layer(w1_ref, w3_ref, w2_src)
        expected_after_2 = fresh_layer_2(x, topk_out)
        self.assertTrue(torch.equal(layer(x, topk_out), expected_after_2))
        g.replay()
        self.assertTrue(torch.equal(static_out, expected_after_2))

        # torch.compile (patch_model) at both bs=1 and bs>1 must keep the
        # batch-invariant CUDA runner rather than swapping in fused_moe_forward_native.
        from sglang.srt.compilation.torch_compile_decoration import patch_model
        from sglang.srt.runtime_context import get_parallel

        for bs in (1, 4):
            sub_x = x[:bs].contiguous()
            sub_topk = StandardTopKOutput(
                topk_weights[:bs].contiguous(), topk_ids[:bs].contiguous(), None
            )
            eager_sub = layer(sub_x, sub_topk)
            with patch_model(
                layer,
                enable_compile=True,
                num_tokens=bs,
                tp_group=get_parallel().tp_group,
            ) as compiled_fn:
                compiled_sub = compiled_fn(sub_x, sub_topk)
            self.assertTrue(torch.equal(compiled_sub, eager_sub))

    def test_per_layer_auto_fallback_vs_explicit_error(self):
        # Unsupported layer (with_bias=True): auto-selected backend falls back to TRITON,
        # while explicit --moe-runner-backend flashinfer_batch_invariant raises ValueError.
        with get_flags().moe.override(
            runner_backend=MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT,
            runner_backend_explicit=False,
        ):
            layer = FusedMoE(
                num_experts=8,
                top_k=2,
                hidden_size=256,
                intermediate_size=128,
                layer_id=0,
                params_dtype=torch.bfloat16,
                with_bias=True,
            ).cuda()
            self.assertEqual(layer.runner_backend, MoeRunnerBackend.TRITON)

            # Non-positive clamp limit or both clamp limits set also fall back cleanly.
            bad_limit = FusedMoE(
                num_experts=8,
                top_k=2,
                hidden_size=256,
                intermediate_size=128,
                layer_id=0,
                params_dtype=torch.bfloat16,
                swiglu_limit=0.0,
            ).cuda()
            self.assertEqual(bad_limit.runner_backend, MoeRunnerBackend.TRITON)

            both_limits = FusedMoE(
                num_experts=8,
                top_k=2,
                hidden_size=256,
                intermediate_size=128,
                layer_id=0,
                params_dtype=torch.bfloat16,
                gemm1_clamp_limit=0.5,
                swiglu_limit=0.5,
            ).cuda()
            self.assertEqual(both_limits.runner_backend, MoeRunnerBackend.TRITON)

        with (
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT,
                runner_backend_explicit=True,
            ),
            self.assertRaisesRegex(ValueError, "expert biases are not supported"),
        ):
            FusedMoE(
                num_experts=8,
                top_k=2,
                hidden_size=256,
                intermediate_size=128,
                layer_id=0,
                params_dtype=torch.bfloat16,
                with_bias=True,
            ).cuda()

        # _initial_tune_max_tokens scales by num_dp_ranks (covering --attn-dp-size),
        # and exceeding _tune_max_tokens (e.g. --chunked-prefill-size -1) rebuilds.
        base_ceiling = _initial_tune_max_tokens()
        with unittest.mock.patch(
            "sglang.srt.layers.moe.moe_runner.flashinfer_batch_invariant.get_parallel"
        ) as mock_par:
            mock_par.return_value.num_dp_ranks = 4
            self.assertEqual(_initial_tune_max_tokens(), base_ceiling * 4)

        cfg = MoeRunnerConfig(
            num_experts=8,
            num_local_experts=8,
            hidden_size=256,
            intermediate_size_per_partition=128,
            top_k=2,
            params_dtype=torch.bfloat16,
        )
        core = FlashInferBatchInvariantRunnerCore(cfg)
        core._tune_max_tokens = 16
        w13 = torch.zeros(8, 256, 256, device="cuda", dtype=torch.bfloat16)
        w2 = torch.zeros(8, 256, 128, device="cuda", dtype=torch.bfloat16)
        x = torch.zeros(17, 256, device="cuda", dtype=torch.bfloat16)
        ids = torch.zeros(17, 2, device="cuda", dtype=torch.int32)
        wts = torch.ones(17, 2, device="cuda", dtype=torch.float32) / 2
        out = core.run_from_dispatch(
            StandardDispatchOutput(x, None, StandardTopKOutput(wts, ids, None)),
            FlashInferBatchInvariantMoeQuantInfo(w13_weight=w13, w2_weight=w2),
            cfg,
        ).hidden_states
        self.assertEqual(tuple(out.shape), (17, 256))
        self.assertGreaterEqual(core._tune_max_tokens, 32)


if __name__ == "__main__":
    unittest.main(verbosity=3)

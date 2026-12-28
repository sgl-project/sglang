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
    FlashInferBiLayerState,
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

        # _initial_tune_max_tokens scales by num_dp_ranks, and exceeding
        # _tune_max_tokens rebuilds cleanly.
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

    def test_quantized_modes_situ_cuda_graph_and_refit(self):
        from flashinfer.batch_invariant.quantization.layout import unswizzle_sf
        from flashinfer.fused_moe import (
            BatchInvariantFp4Config,
            BatchInvariantFp8BlockConfig,
            BatchInvariantFp8PerTensorConfig,
            QuantConfig,
            QuantFormat,
        )

        from sglang.srt.layers.moe.moe_runner.flashinfer_batch_invariant import (
            flashinfer_bi_activation,
        )
        from sglang.srt.layers.quantization.fp8 import Fp8Config
        from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config

        torch.manual_seed(77)
        e, inter, hidden, topk, m = 8, 256, 512, 2, 65
        x = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16) / 10
        w13_bf16 = (
            torch.randn(e, 2 * inter, hidden, device="cuda", dtype=torch.bfloat16) / 15
        )
        w2_bf16 = (
            torch.randn(e, hidden, inter, device="cuda", dtype=torch.bfloat16) / 15
        )
        topk_ids = torch.randint(0, e, (m, topk), device="cuda", dtype=torch.int32)
        topk_weights = torch.softmax(torch.randn(m, topk, device="cuda"), dim=-1)

        def deinterleave(t: torch.Tensor) -> torch.Tensor:
            v = t.view(e, inter // 8, 2, 8, -1)
            return torch.cat(
                [v[:, :, 1].reshape(e, inter, -1), v[:, :, 0].reshape(e, inter, -1)],
                dim=1,
            ).contiguous()

        def unswiz(flat: torch.Tensor, rows: int, k_dim: int, blk: int) -> torch.Tensor:
            return torch.stack(
                [
                    unswizzle_sf(flat[i].reshape(-1).cpu(), rows, k_dim, blk, "128x4")
                    for i in range(e)
                ]
            ).to("cuda")

        w13_up_gate = torch.cat(
            [w13_bf16[:, inter:], w13_bf16[:, :inter]], dim=1
        ).contiguous()

        # 1. Verify all 0.7.8 quantized modes + SiTU through FlashInferBiLayerState & RunnerCore.
        for mode, act_name, rtol, atol in (
            ("fp8_per_tensor", "silu", 8e-2, 8e-2),
            ("deepseek_fp8", "silu", 8e-2, 8e-2),
            ("mxfp8", "silu", 8e-2, 8e-2),
            ("nvfp4_static", "silu", 2e-1, 2e-1),
            ("nvfp4_per_token", "silu", 2e-1, 2e-1),
            ("mxfp4_mxfp8", "silu", 2e-1, 2e-1),
            ("mxfp4_mxfp8", "situ", 2e-1, 2e-1),
            ("mxfp4", "silu", 2.5e-1, 2.5e-1),
        ):
            with self.subTest(mode=mode, act=act_name):
                cfg = MoeRunnerConfig(
                    num_experts=e,
                    num_local_experts=e,
                    hidden_size=hidden,
                    intermediate_size_per_partition=inter,
                    top_k=topk,
                    params_dtype=torch.bfloat16,
                    activation=act_name,
                    is_gated=True,
                    gemm1_alpha=1.8 if act_name == "situ" else None,
                    gemm1_clamp_limit=2.5 if act_name == "situ" else None,
                )
                fi_act = flashinfer_bi_activation(cfg)
                holder = torch.nn.Module()
                holder.moe_ep_rank = 0

                if mode == "fp8_per_tensor":
                    rv = BatchInvariantFp8PerTensorConfig.prepare_weights(
                        w13_up_gate,
                        w2_bf16,
                        hidden_states_scale_global=8.0,
                        intermediate_scale_global=8.0,
                        activation=fi_act,
                    )
                    holder.register_parameter(
                        "w13_weight",
                        torch.nn.Parameter(
                            deinterleave(rv["w1q"].view(torch.uint8)).view(
                                torch.float8_e4m3fn
                            ),
                            False,
                        ),
                    )
                    holder.register_parameter(
                        "w2_weight", torch.nn.Parameter(rv["w2q"].clone(), False)
                    )
                    holder.register_parameter(
                        "w13_weight_scale",
                        torch.nn.Parameter(rv["s_w1"].clone(), False),
                    )
                    holder.register_parameter(
                        "w2_weight_scale",
                        torch.nn.Parameter(rv["s_w2"].clone(), False),
                    )
                    holder.register_parameter(
                        "w13_input_scale", torch.nn.Parameter(rv["s_x"].clone(), False)
                    )
                    holder.register_parameter(
                        "w2_input_scale",
                        torch.nn.Parameter(rv["s_inter"].clone(), False),
                    )
                elif mode in ("deepseek_fp8", "mxfp8"):
                    q = (
                        QuantConfig(
                            weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8
                        )
                        if mode == "mxfp8"
                        else QuantConfig(
                            weight=QuantFormat.DeepSeekFp8,
                            activation=QuantFormat.DeepSeekFp8,
                        )
                    )
                    rv = BatchInvariantFp8BlockConfig.prepare_weights(
                        w13_up_gate, w2_bf16, quant=q, activation=fi_act
                    )
                    s1 = (
                        deinterleave(unswiz(rv["w1_sf"], 2 * inter, hidden, 32))
                        if mode == "mxfp8"
                        else torch.cat(
                            [
                                rv["w1_sf"][:, rv["w1_sf"].shape[1] // 2 :],
                                rv["w1_sf"][:, : rv["w1_sf"].shape[1] // 2],
                            ],
                            dim=1,
                        ).contiguous()
                    )
                    s2 = (
                        unswiz(rv["w2_sf"], hidden, inter, 32)
                        if mode == "mxfp8"
                        else rv["w2_sf"].clone()
                    )
                    holder.register_parameter(
                        "w13_weight",
                        torch.nn.Parameter(
                            deinterleave(rv["w1"].view(torch.uint8)).view(
                                torch.float8_e4m3fn
                            ),
                            False,
                        ),
                    )
                    holder.register_parameter(
                        "w2_weight", torch.nn.Parameter(rv["w2"].clone(), False)
                    )
                    holder.register_parameter(
                        "w13_weight_scale_inv", torch.nn.Parameter(s1, False)
                    )
                    holder.register_parameter(
                        "w2_weight_scale_inv", torch.nn.Parameter(s2, False)
                    )
                elif mode in ("nvfp4_static", "nvfp4_per_token"):
                    rv = BatchInvariantFp4Config.prepare_weights(
                        w13_up_gate,
                        w2_bf16,
                        quant=QuantConfig(
                            weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4
                        ),
                        activation=fi_act,
                    )
                    s1 = deinterleave(
                        unswiz(rv["gemm1_weights_scale"], 2 * inter, hidden, 16)
                    ).view(torch.float8_e4m3fn)
                    s2 = unswiz(rv["gemm2_weights_scale"], hidden, inter, 16).view(
                        torch.float8_e4m3fn
                    )
                    holder.register_parameter(
                        "w13_weight",
                        torch.nn.Parameter(deinterleave(rv["gemm1_weights"]), False),
                    )
                    holder.register_parameter(
                        "w2_weight",
                        torch.nn.Parameter(rv["gemm2_weights"].clone(), False),
                    )
                    holder.register_parameter(
                        "w13_weight_scale", torch.nn.Parameter(s1, False)
                    )
                    holder.register_parameter(
                        "w2_weight_scale", torch.nn.Parameter(s2, False)
                    )
                    holder.register_parameter(
                        "w13_weight_scale_2",
                        torch.nn.Parameter(rv["gemm1_alpha"].clone(), False),
                    )
                    holder.register_parameter(
                        "w2_weight_scale_2",
                        torch.nn.Parameter(rv["gemm2_alpha"].clone(), False),
                    )
                    holder.register_parameter(
                        "w2_input_scale",
                        torch.nn.Parameter(
                            torch.full((e,), 1e-3, device="cuda", dtype=torch.float32),
                            False,
                        ),
                    )
                else:
                    rv = BatchInvariantFp4Config.prepare_weights(
                        w13_up_gate,
                        w2_bf16,
                        quant=QuantConfig(
                            weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP4
                        ),
                        activation=fi_act,
                    )
                    s1 = deinterleave(
                        unswiz(rv["gemm1_weights_scale"], 2 * inter, hidden, 32)
                    )
                    s2 = unswiz(rv["gemm2_weights_scale"], hidden, inter, 32)
                    holder.register_parameter(
                        "w13_weight",
                        torch.nn.Parameter(deinterleave(rv["gemm1_weights"]), False),
                    )
                    holder.register_parameter(
                        "w2_weight",
                        torch.nn.Parameter(rv["gemm2_weights"].clone(), False),
                    )
                    holder.register_parameter(
                        "w13_weight_scale", torch.nn.Parameter(s1, False)
                    )
                    holder.register_parameter(
                        "w2_weight_scale", torch.nn.Parameter(s2, False)
                    )

                state = FlashInferBiLayerState(mode)
                state.prepare_after_loading(holder, cfg)
                buf_ptrs = {k: b.data_ptr() for k, b in holder.named_buffers()}
                self.assertTrue(buf_ptrs)

                core = FlashInferBatchInvariantRunnerCore(cfg)
                qinfo = state.build_quant_info(holder)
                full = core.run_from_dispatch(
                    StandardDispatchOutput(
                        x, None, StandardTopKOutput(topk_weights, topk_ids, None)
                    ),
                    qinfo,
                    cfg,
                ).hidden_states
                sub = core.run_from_dispatch(
                    StandardDispatchOutput(
                        x[:7],
                        None,
                        StandardTopKOutput(topk_weights[:7], topk_ids[:7], None),
                    ),
                    qinfo,
                    cfg,
                ).hidden_states
                self.assertTrue(torch.equal(sub, full[:7]))

                # Verify restore -> re-prepare preserves every buffer address
                # (required by CUDA graph replay and sglang_memory_saver).
                state.restore_before_loading(holder, cfg)
                state.prepare_after_loading(holder, cfg)
                self.assertEqual(
                    {k: b.data_ptr() for k, b in holder.named_buffers()}, buf_ptrs
                )
                after = core.run_from_dispatch(
                    StandardDispatchOutput(
                        x, None, StandardTopKOutput(topk_weights, topk_ids, None)
                    ),
                    state.build_quant_info(holder),
                    cfg,
                ).hidden_states
                self.assertTrue(torch.equal(after, full))

                # Compare against BF16 BI MoE on same weights & activation.
                bf16_core = FlashInferBatchInvariantRunnerCore(cfg)
                w13_i = w13_bf16.clone()
                interleave_w13_gate_up_inplace(w13_i)
                bf16_ref = bf16_core.run_from_dispatch(
                    StandardDispatchOutput(
                        x, None, StandardTopKOutput(topk_weights, topk_ids, None)
                    ),
                    FlashInferBatchInvariantMoeQuantInfo(
                        w13_weight=w13_i, w2_weight=w2_bf16
                    ),
                    cfg,
                ).hidden_states
                torch.testing.assert_close(full, bf16_ref, rtol=rtol, atol=atol)

        # 2. Real FusedMoE integration check on Fp8MoEMethod (128x128 block) and Mxfp4MoEMethod.
        with get_flags().moe.override(
            runner_backend=MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT,
            runner_backend_explicit=True,
        ):
            fp8_layer = FusedMoE(
                num_experts=e,
                top_k=topk,
                hidden_size=hidden,
                intermediate_size=inter,
                layer_id=0,
                params_dtype=torch.bfloat16,
                quant_config=Fp8Config(
                    is_checkpoint_fp8_serialized=True,
                    activation_scheme="dynamic",
                    weight_block_size=[128, 128],
                ),
            ).cuda()
            self.assertEqual(
                fp8_layer.runner_backend, MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT
            )
            mxfp4_layer = FusedMoE(
                num_experts=e,
                top_k=topk,
                hidden_size=hidden,
                intermediate_size=inter,
                layer_id=0,
                params_dtype=torch.bfloat16,
                quant_config=Mxfp4Config(),
                with_bias=False,
            ).cuda()
            self.assertEqual(
                mxfp4_layer.runner_backend, MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT
            )
            self.assertFalse(mxfp4_layer.quant_method._mxfp4_gate_up_interleaved())
            mxfp4_gptoss = FusedMoE(
                num_experts=e,
                top_k=topk,
                hidden_size=hidden,
                intermediate_size=inter,
                layer_id=0,
                params_dtype=torch.bfloat16,
                quant_config=Mxfp4Config(),
                with_bias=False,
                gemm1_alpha=1.702,
                gemm1_clamp_limit=7.0,
                gate_up_interleaved=True,
            ).cuda()
            self.assertTrue(mxfp4_gptoss.quant_method._mxfp4_gate_up_interleaved())
            # Online dynamic FP8 (is_checkpoint_fp8_serialized=False) has no static
            # input scales and must be rejected explicitly rather than crashing later.
            with self.assertRaisesRegex(ValueError, "serialized FP8 checkpoint"):
                FusedMoE(
                    num_experts=e,
                    top_k=topk,
                    hidden_size=hidden,
                    intermediate_size=inter,
                    layer_id=0,
                    params_dtype=torch.bfloat16,
                    quant_config=Fp8Config(
                        is_checkpoint_fp8_serialized=False,
                        activation_scheme="dynamic",
                    ),
                ).cuda()
            # Quantized BI MoE also requires bfloat16 activations/output.
            with self.assertRaisesRegex(ValueError, "requires bfloat16"):
                FusedMoE(
                    num_experts=e,
                    top_k=topk,
                    hidden_size=hidden,
                    intermediate_size=inter,
                    layer_id=0,
                    params_dtype=torch.float16,
                    quant_config=Mxfp4Config(),
                    with_bias=False,
                ).cuda()

        # 3. Auto-selected fallbacks & contract checks:
        #    - online dynamic FP8 raises ValueError (Triton dynamic per-tensor FP8 is
        #      not batch-invariant);
        #    - biased MXFP4 with intermediate_size % 64 != 0 resolves fallback in
        #      create_weights so Triton's 64-element intermediate padding is applied;
        #    - MXFP8 accepts 32-aligned intermediate_size=192 (% 128 != 0) and raises
        #      on unsupported bias/unaligned shapes;
        #    - _check_static_shape accepts all modes across SM100/103/107
        #      (including SM107 mxfp4w8a_k64);
        #    - W4A16_NVFP4 (`is_w4a16=True`) selects `nvfp4_per_token`.
        from sglang.srt.layers.moe.moe_runner.flashinfer_batch_invariant import (
            SUPPORTED_BI_MOE_MODES,
            _check_static_shape,
        )
        from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config

        for arch in (100, 103, 107):
            for bi_m in SUPPORTED_BI_MOE_MODES:
                _check_static_shape(bi_m, arch, e, topk, hidden, inter, True)

        from sglang.srt.layers.quantization.fp8 import _tp_refined_moe_block_sizes

        with get_flags().moe.override(
            runner_backend=MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT,
            runner_backend_explicit=False,
        ):
            self.assertEqual(
                _tp_refined_moe_block_sizes(
                    weight_block_size=[128, 128],
                    intermediate_size_per_partition=192,
                    moe_tp_size=8,
                    hidden_size=2048,
                    runner_backend=MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT,
                    activation="silu",
                ),
                ([64, 128], [128, 64]),
            )
            with self.assertRaisesRegex(
                ValueError, "no other batch-invariant MoE runner"
            ):
                FusedMoE(
                    num_experts=e,
                    top_k=topk,
                    hidden_size=hidden,
                    intermediate_size=inter,
                    layer_id=0,
                    params_dtype=torch.bfloat16,
                    quant_config=Fp8Config(
                        is_checkpoint_fp8_serialized=False,
                        activation_scheme="dynamic",
                    ),
                ).cuda()

            biased_mxfp4 = FusedMoE(
                num_experts=e,
                top_k=topk,
                hidden_size=hidden,
                intermediate_size=96,
                layer_id=0,
                params_dtype=torch.bfloat16,
                quant_config=Mxfp4Config(),
                with_bias=True,
            ).cuda()
            self.assertEqual(biased_mxfp4.runner_backend, MoeRunnerBackend.TRITON)
            # 96 rounded up to Triton's 64-alignment -> 128, so 2 * 128 = 256 rows.
            self.assertEqual(biased_mxfp4.w13_weight.shape[1], 256)

            mxfp8_192 = FusedMoE(
                num_experts=e,
                top_k=topk,
                hidden_size=hidden,
                intermediate_size=192,
                layer_id=0,
                params_dtype=torch.bfloat16,
                quant_config=Fp8Config(
                    is_checkpoint_fp8_serialized=True,
                    activation_scheme="dynamic",
                    use_mxfp8=True,
                ),
            ).cuda()
            self.assertEqual(
                mxfp8_192.runner_backend, MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT
            )

            with self.assertRaisesRegex(
                ValueError, "no other batch-invariant MoE runner"
            ):
                FusedMoE(
                    num_experts=e,
                    top_k=topk,
                    hidden_size=hidden,
                    intermediate_size=80,
                    layer_id=0,
                    params_dtype=torch.bfloat16,
                    quant_config=Fp8Config(
                        is_checkpoint_fp8_serialized=True,
                        activation_scheme="dynamic",
                        use_mxfp8=True,
                    ),
                ).cuda()

            nvfp4a16_cfg = ModelOptFp4Config(
                is_checkpoint_nvfp4_serialized=True,
                kv_cache_quant_algo=None,
                group_size=16,
                use_per_token_activation=False,
            )
            nvfp4a16_cfg.is_w4a16 = True
            nvfp4a16_layer = FusedMoE(
                num_experts=e,
                top_k=topk,
                hidden_size=hidden,
                intermediate_size=inter,
                layer_id=0,
                params_dtype=torch.bfloat16,
                quant_config=nvfp4a16_cfg,
            ).cuda()
            self.assertEqual(
                nvfp4a16_layer.quant_method._bi_state.mode, "nvfp4_per_token"
            )

        # 4. NVFP4 with untied [gate, up] global scales (g1_gate != g1_up) must not
        #    mutate w13_weight_scale in-place across partial w13_weight-only reloads.
        cfg_nv = MoeRunnerConfig(
            num_experts=e,
            num_local_experts=e,
            hidden_size=hidden,
            intermediate_size_per_partition=inter,
            top_k=topk,
            params_dtype=torch.bfloat16,
            activation="silu",
            is_gated=True,
        )
        rv_nv = BatchInvariantFp4Config.prepare_weights(
            w13_up_gate,
            w2_bf16,
            quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            activation=flashinfer_bi_activation(cfg_nv),
        )
        s1_nv = deinterleave(
            unswiz(rv_nv["gemm1_weights_scale"], 2 * inter, hidden, 16)
        ).view(torch.float8_e4m3fn)
        s2_nv = unswiz(rv_nv["gemm2_weights_scale"], hidden, inter, 16).view(
            torch.float8_e4m3fn
        )
        untied_s2 = torch.stack(
            [rv_nv["gemm1_alpha"] * 0.5, rv_nv["gemm1_alpha"]], dim=1
        ).contiguous()
        nv_holder = torch.nn.Module()
        nv_holder.moe_ep_rank = 0
        w13_canon = deinterleave(rv_nv["gemm1_weights"])
        nv_holder.register_parameter(
            "w13_weight", torch.nn.Parameter(w13_canon.clone(), False)
        )
        nv_holder.register_parameter(
            "w2_weight", torch.nn.Parameter(rv_nv["gemm2_weights"].clone(), False)
        )
        nv_holder.register_parameter(
            "w13_weight_scale", torch.nn.Parameter(s1_nv.clone(), False)
        )
        nv_holder.register_parameter(
            "w2_weight_scale", torch.nn.Parameter(s2_nv.clone(), False)
        )
        nv_holder.register_parameter(
            "w13_weight_scale_2", torch.nn.Parameter(untied_s2, False)
        )
        nv_holder.register_parameter(
            "w2_weight_scale_2", torch.nn.Parameter(rv_nv["gemm2_alpha"].clone(), False)
        )
        nv_state = FlashInferBiLayerState("nvfp4_per_token")
        nv_state.prepare_after_loading(nv_holder, cfg_nv)
        self.assertTrue(
            torch.equal(
                nv_holder.w13_weight_scale.view(torch.uint8), s1_nv.view(torch.uint8)
            )
        )
        nv_core = FlashInferBatchInvariantRunnerCore(cfg_nv)
        out_first = nv_core.run_from_dispatch(
            StandardDispatchOutput(
                x, None, StandardTopKOutput(topk_weights, topk_ids, None)
            ),
            nv_state.build_quant_info(nv_holder),
            cfg_nv,
        ).hidden_states
        # Partial reload updating only w13_weight (leaving w13_weight_scale untouched):
        nv_state.maybe_restore_for_param_load(nv_holder, nv_holder.w13_weight, cfg_nv)
        nv_holder.w13_weight.data.copy_(w13_canon)
        nv_state.prepare_after_loading(nv_holder, cfg_nv)
        out_second = nv_core.run_from_dispatch(
            StandardDispatchOutput(
                x, None, StandardTopKOutput(topk_weights, topk_ids, None)
            ),
            nv_state.build_quant_info(nv_holder),
            cfg_nv,
        ).hidden_states
        self.assertTrue(torch.equal(out_first, out_second))

        # Non-w13_weight parameters (w2_weight, w13_weight_scale) must use identity
        # comparison (`is`, never `Tensor == Tensor`), mark `_pending_post_load`
        # without de-interleaving `w13_weight`, and refresh swizzled scales on prepare.
        w13_interleaved_snap = nv_holder.w13_weight.clone()
        for non_w13 in (nv_holder.w2_weight, nv_holder.w13_weight_scale):
            nv_state.maybe_restore_for_param_load(nv_holder, non_w13, cfg_nv)
            self.assertTrue(torch.equal(nv_holder.w13_weight, w13_interleaved_snap))
            with self.assertRaisesRegex(RuntimeError, "process_weights_after_loading"):
                nv_state.build_quant_info(nv_holder)
            nv_state.prepare_after_loading(nv_holder, cfg_nv)
            self.assertTrue(
                torch.equal(
                    nv_core.run_from_dispatch(
                        StandardDispatchOutput(
                            x, None, StandardTopKOutput(topk_weights, topk_ids, None)
                        ),
                        nv_state.build_quant_info(nv_holder),
                        cfg_nv,
                    ).hidden_states,
                    out_first,
                )
            )


if __name__ == "__main__":
    unittest.main(verbosity=3)

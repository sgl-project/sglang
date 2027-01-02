"""CPU unit tests for MegaMoE NVFP4 fused route_and_stage gating and dispatch."""

import os
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.moe import megamoe_route_stage
from sglang.srt.environ import envs
from sglang.srt.layers.moe import mega_moe
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

EXPERTS = 256
TOP_K = 8
HIDDEN = 6144
BUF_ROWS = 256
SM_COUNT = 148


def _make_buf(rows=BUF_ROWS, hidden=HIDDEN, top_k=TOP_K):
    return SimpleNamespace(
        x=torch.zeros((rows, hidden // 2), dtype=torch.uint8),
        x_sf=torch.zeros((rows, hidden // 16), dtype=torch.uint8),
        x_scales=torch.zeros((rows,), dtype=torch.float32),
        topk_idx=torch.full((rows, top_k), -9, dtype=torch.int64),
        topk_weights=torch.zeros((rows, top_k), dtype=torch.float32),
    )


def _make_moe(
    *,
    top_k: int = TOP_K,
    aot_gate_numerics: bool = True,
    use_grouped_topk: bool = True,
    num_expert_group: int = 1,
    topk_group: int = 1,
    scoring_func: str = "sigmoid",
    torch_native: bool = False,
    fused_gate_packed_ids: bool = False,
    sigmoid_pad_mask_eligible: bool = False,
    routed_scaling_factor: float = 2.5,
    apply_routed_scaling_factor_on_output: bool = True,
    routed_scaling_factor_fused_in_topk: bool = True,
    num_fused_shared_experts: int = 0,
    mega_shared_l1_weights=None,
    is_hash: bool = False,
    correction_bias=None,
    num_token_non_padded=None,
    dispatch_info=None,
    allow_routed_experts_capture: bool = True,
    include_aot_attr: bool = True,
):
    if correction_bias is None:
        correction_bias = torch.linspace(-0.1, 0.1, EXPERTS, dtype=torch.float32)
    cfg_kwargs = {
        "top_k": top_k,
        "use_grouped_topk": use_grouped_topk,
        "num_expert_group": num_expert_group,
        "topk_group": topk_group,
        "renormalize": True,
        "scoring_func": scoring_func,
        "num_shared_topk_slots": 0,
        "custom_routing_function": None,
        "torch_native": torch_native,
        "fused_gate_packed_ids": fused_gate_packed_ids,
        "_sigmoid_pad_mask_eligible": sigmoid_pad_mask_eligible,
        "correction_bias": correction_bias,
        "routed_scaling_factor": routed_scaling_factor,
        "apply_routed_scaling_factor_on_output": apply_routed_scaling_factor_on_output,
        "allow_routed_experts_capture": allow_routed_experts_capture,
    }
    if include_aot_attr:
        cfg_kwargs["aot_gate_numerics"] = aot_gate_numerics
    topk_config = SimpleNamespace(**cfg_kwargs)
    topk_calls = []

    def _topk(hidden_states, router_logits, **_kwargs):
        topk_calls.append(hidden_states.shape[0])
        t = hidden_states.shape[0]
        return SimpleNamespace(
            topk_ids=torch.zeros((t, TOP_K), dtype=torch.int32),
            topk_weights=torch.ones((t, TOP_K), dtype=torch.float32),
        )

    class _CallableTopK:
        def __init__(self):
            self.topk_config = topk_config
            self.enable_waterfill = False
            self.waterfill_balancer = None
            self.is_torch_compile = False
            self.calls = topk_calls

        def routing_inputs(self):
            return (num_token_non_padded, dispatch_info)

        def __call__(self, hidden_states, router_logits, **kwargs):
            return _topk(hidden_states, router_logits, **kwargs)

    experts = SimpleNamespace(
        num_experts=EXPERTS,
        moe_runner_config=SimpleNamespace(swiglu_limit=None),
    )
    gate_calls = []

    def _gate(hidden_states, forward_batch=None):
        gate_calls.append(hidden_states.shape[0])
        return torch.zeros((hidden_states.shape[0], EXPERTS), dtype=torch.float32)

    return SimpleNamespace(
        config=SimpleNamespace(
            hidden_size=HIDDEN,
            moe_intermediate_size=1536,
            num_experts_per_tok=TOP_K,
        ),
        experts=experts,
        topk=_CallableTopK(),
        gate=_gate,
        gate_calls=gate_calls,
        is_hash=is_hash,
        num_fused_shared_experts=num_fused_shared_experts,
        mega_shared_l1_weights=mega_shared_l1_weights,
        mega_shared_l2_weights=None,
        n_shared_experts=1,
        routed_scaling_factor=routed_scaling_factor,
        routed_scaling_factor_fused_in_topk=routed_scaling_factor_fused_in_topk,
    )


class TestMegaMoENvfp4RouteStage(CustomTestCase):
    def _patch_env(
        self,
        *,
        sm_count=SM_COUNT,
        recorder_mode=None,
        capturer=None,
        fused_backend=None,
        sim=False,
        dp_real_rows=None,
    ):
        arch = SimpleNamespace(is_sm_at_least=lambda major: major <= 10)
        exec_cfg = SimpleNamespace(
            moe=SimpleNamespace(expert_distribution_recorder_mode=recorder_mode)
        )
        return (
            mock.patch.object(mega_moe, "_is_hip", False),
            mock.patch.object(mega_moe, "_device_sm", 100),
            mock.patch.object(
                mega_moe, "_mega_moe_mma_type", return_value="nvfp4xnvfp4"
            ),
            mock.patch.object(mega_moe, "_device_sm_count", return_value=sm_count),
            mock.patch.object(megamoe_route_stage, "current_arch", return_value=arch),
            mock.patch(
                "sglang.kernels.fused_op.get_fused_op_backend",
                return_value=fused_backend,
            ),
            mock.patch(
                "sglang.srt.layers.moe.topk.routing_simulation_enabled",
                return_value=sim,
            ),
            mock.patch(
                "sglang.srt.layers.moe.topk._resolve_dp_real_rows",
                return_value=dp_real_rows,
            ),
            mock.patch("sglang.srt.runtime_context.get_exec", return_value=exec_cfg),
            mock.patch(
                "sglang.srt.state_capturer.routed_experts.get_global_experts_capturer",
                return_value=capturer,
            ),
        )

    def test_covered_validates_ranks_alignment_and_zero_hidden(self):
        arch = SimpleNamespace(is_sm_at_least=lambda major: major <= 10)
        logits = torch.zeros((16, EXPERTS), dtype=torch.float32)
        bias = torch.zeros((EXPERTS,), dtype=torch.float32)
        hidden = torch.zeros((16, HIDDEN), dtype=torch.bfloat16)
        with mock.patch.object(megamoe_route_stage, "current_arch", return_value=arch):
            self.assertTrue(megamoe_route_stage.covered(logits, bias, hidden, TOP_K))
            self.assertFalse(
                megamoe_route_stage.covered(
                    logits,
                    torch.zeros((EXPERTS - 32,), dtype=torch.float32),
                    hidden,
                    TOP_K,
                )
            )
            self.assertFalse(
                megamoe_route_stage.covered(
                    logits,
                    torch.zeros((1, EXPERTS), dtype=torch.float32),
                    hidden,
                    TOP_K,
                )
            )
            self.assertFalse(
                megamoe_route_stage.covered(logits.unsqueeze(0), bias, hidden, TOP_K)
            )
            self.assertFalse(
                megamoe_route_stage.covered(logits, bias, hidden.unsqueeze(0), TOP_K)
            )
            self.assertFalse(
                megamoe_route_stage.covered(
                    logits, bias, torch.zeros((16, 0), dtype=torch.bfloat16), TOP_K
                )
            )
            # Odd row stride (257) fails 32B route_warp alignment, passes scalar AOT.
            odd_logits = torch.zeros((16, EXPERTS + 1), dtype=torch.float32)[
                :, :EXPERTS
            ]
            self.assertFalse(
                megamoe_route_stage.covered(
                    odd_logits, bias, hidden, TOP_K, aot_gate_numerics=False
                )
            )
            self.assertTrue(
                megamoe_route_stage.covered(
                    odd_logits, bias, hidden, TOP_K, aot_gate_numerics=True
                )
            )
            # 16B-offset bias fails 32B route_warp alignment (E=256), passes AOT.
            offset_bias = torch.zeros((EXPERTS + 4,), dtype=torch.float32)[4:]
            self.assertEqual(offset_bias.data_ptr() % 32, 16)
            self.assertFalse(
                megamoe_route_stage.covered(
                    logits, offset_bias, hidden, TOP_K, aot_gate_numerics=False
                )
            )
            self.assertTrue(
                megamoe_route_stage.covered(
                    logits, offset_bias, hidden, TOP_K, aot_gate_numerics=True
                )
            )
            # E=160 (4B offset) and E=192 (8B offset) preserve 16B bias alignment
            # for non-AOT route_warp parity while scalar AOT still admits them.
            for exp_n, elem_off in ((160, 1), (192, 2)):
                l_e = torch.zeros((16, exp_n), dtype=torch.float32)
                b_e = torch.zeros((exp_n + elem_off,), dtype=torch.float32)[elem_off:]
                self.assertNotEqual(b_e.data_ptr() % 16, 0)
                self.assertFalse(
                    megamoe_route_stage.covered(
                        l_e, b_e, hidden, TOP_K, aot_gate_numerics=False
                    )
                )
                self.assertTrue(
                    megamoe_route_stage.covered(
                        l_e, b_e, hidden, TOP_K, aot_gate_numerics=True
                    )
                )

    def test_route_and_stage_nvfp4_forwards_aot_flag(self):
        recorded = []

        def _fake_jit(num_experts, top_k, hidden, aot_gate_numerics=False):
            def _run(*args):
                recorded.append(
                    (num_experts, top_k, hidden, aot_gate_numerics, len(args))
                )

            return SimpleNamespace(run=_run)

        logits = torch.zeros((8, EXPERTS), dtype=torch.float32)
        bias = torch.zeros((EXPERTS,), dtype=torch.float32)
        hidden = torch.zeros((8, HIDDEN), dtype=torch.bfloat16)
        buf = _make_buf(rows=32)
        with mock.patch.object(
            megamoe_route_stage, "_jit_module", side_effect=_fake_jit
        ):
            megamoe_route_stage.route_and_stage_nvfp4(
                logits,
                bias,
                hidden,
                buf,
                TOP_K,
                renormalize=True,
                routed_scaling_factor=2.5,
                apply_routed_scaling_factor_on_output=True,
            )
            megamoe_route_stage.route_and_stage_nvfp4(
                logits,
                bias,
                hidden,
                buf,
                TOP_K,
                renormalize=True,
                routed_scaling_factor=2.5,
                apply_routed_scaling_factor_on_output=True,
                aot_gate_numerics=True,
            )
        self.assertEqual(
            recorded,
            [(EXPERTS, TOP_K, HIDDEN, False, 13), (EXPERTS, TOP_K, HIDDEN, True, 13)],
        )

    def test_unset_env_default_and_full_grid_single_wave_guard(self):
        staged_calls = []

        def _fake_stage(logits, bias, hidden, buf, top_k, **kwargs):
            staged_calls.append((hidden.shape[0], kwargs["aot_gate_numerics"], bias))
            buf.topk_idx[: hidden.shape[0]] = 1

        patches = self._patch_env(sm_count=SM_COUNT)
        for p in patches:
            p.start()
        try:
            with mock.patch.object(
                megamoe_route_stage, "route_and_stage_nvfp4", side_effect=_fake_stage
            ):
                moe = _make_moe(aot_gate_numerics=True)
                buf = _make_buf(rows=BUF_ROWS)
                # Verify real unset environment default is False.
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("SGLANG_OPT_MEGAMOE_NVFP4_ROUTE_STAGE", None)
                    self.assertFalse(envs.SGLANG_OPT_MEGAMOE_NVFP4_ROUTE_STAGE.get())
                    ok_unset = mega_moe._fused_route_stage_nvfp4(
                        moe,
                        torch.zeros((32, HIDDEN), dtype=torch.bfloat16),
                        torch.zeros((32, EXPERTS), dtype=torch.float32),
                        buf,
                    )
                self.assertFalse(ok_unset)
                self.assertEqual(len(staged_calls), 0)
                self.assertTrue(torch.all(buf.topk_idx == -9))

                with envs.SGLANG_OPT_MEGAMOE_NVFP4_ROUTE_STAGE.override(True):
                    # Full launch grid includes tail-pad CTAs:
                    # H=6144 -> 800 threads; buf_rows=256, K=8:
                    #   T=146 -> pad_ctas=ceil(110*8/800)=2 -> 148 <= 148 (PASS)
                    #   T=147 -> pad_ctas=ceil(109*8/800)=2 -> 149 > 148 (FALLBACK)
                    #   T=148 -> pad_ctas=ceil(108*8/800)=2 -> 150 > 148 (FALLBACK)
                    self.assertEqual(
                        megamoe_route_stage.launch_blocks(146, 256, TOP_K, HIDDEN), 148
                    )
                    self.assertEqual(
                        megamoe_route_stage.launch_blocks(147, 256, TOP_K, HIDDEN), 149
                    )
                    self.assertTrue(
                        mega_moe._fused_route_stage_nvfp4(
                            moe,
                            torch.zeros((146, HIDDEN), dtype=torch.bfloat16),
                            torch.zeros((146, EXPERTS), dtype=torch.float32),
                            buf,
                        )
                    )
                    self.assertEqual(staged_calls[-1][0], 146)
                    self.assertTrue(torch.all(buf.topk_idx[:146] == 1))

                    buf_over = _make_buf(rows=BUF_ROWS)
                    for over_t in (147, 148, 192):
                        ok_over = mega_moe._fused_route_stage_nvfp4(
                            moe,
                            torch.zeros((over_t, HIDDEN), dtype=torch.bfloat16),
                            torch.zeros((over_t, EXPERTS), dtype=torch.float32),
                            buf_over,
                        )
                        self.assertFalse(ok_over)
                        self.assertTrue(torch.all(buf_over.topk_idx == -9))

                    # Large buf_rows=8192: T=128 adds 81 pad CTAs -> 209 > 148.
                    large_buf = _make_buf(rows=8192)
                    self.assertFalse(
                        mega_moe._fused_route_stage_nvfp4(
                            moe,
                            torch.zeros((128, HIDDEN), dtype=torch.bfloat16),
                            torch.zeros((128, EXPERTS), dtype=torch.float32),
                            large_buf,
                        )
                    )
                    # Decode buf_rows=1024: T=128 has 9 pad CTAs -> 137 <= 148 (PASS).
                    decode_buf = _make_buf(rows=1024)
                    self.assertTrue(
                        mega_moe._fused_route_stage_nvfp4(
                            moe,
                            torch.zeros((128, HIDDEN), dtype=torch.bfloat16),
                            torch.zeros((128, EXPERTS), dtype=torch.float32),
                            decode_buf,
                        )
                    )
                    # Zero tokens or > buf rows cleanly fall back.
                    self.assertFalse(
                        mega_moe._fused_route_stage_nvfp4(
                            moe,
                            torch.zeros((0, HIDDEN), dtype=torch.bfloat16),
                            torch.zeros((0, EXPERTS), dtype=torch.float32),
                            buf_over,
                        )
                    )
                    small_buf = _make_buf(rows=16)
                    self.assertFalse(
                        mega_moe._fused_route_stage_nvfp4(
                            moe,
                            torch.zeros((32, HIDDEN), dtype=torch.bfloat16),
                            torch.zeros((32, EXPERTS), dtype=torch.float32),
                            small_buf,
                        )
                    )
        finally:
            for p in reversed(patches):
                p.stop()

    def test_mutable_runtime_state_not_stale_cached(self):
        patches = self._patch_env(sm_count=SM_COUNT)
        for p in patches:
            p.start()
        try:
            with (
                envs.SGLANG_OPT_MEGAMOE_NVFP4_ROUTE_STAGE.override(True),
                mock.patch.object(megamoe_route_stage, "route_and_stage_nvfp4"),
            ):
                moe = _make_moe(aot_gate_numerics=True)
                buf = _make_buf(rows=BUF_ROWS)
                h = torch.zeros((16, HIDDEN), dtype=torch.bfloat16)
                r = torch.zeros((16, EXPERTS), dtype=torch.float32)

                self.assertTrue(mega_moe._fused_route_stage_nvfp4(moe, h, r, buf))
                moe.topk.is_torch_compile = True
                self.assertFalse(mega_moe._fused_route_stage_nvfp4(moe, h, r, buf))
                moe.topk.is_torch_compile = False
                self.assertTrue(mega_moe._fused_route_stage_nvfp4(moe, h, r, buf))
                moe.topk.topk_config.torch_native = True
                self.assertFalse(mega_moe._fused_route_stage_nvfp4(moe, h, r, buf))
                moe.topk.topk_config.torch_native = False
                self.assertTrue(mega_moe._fused_route_stage_nvfp4(moe, h, r, buf))
        finally:
            for p in reversed(patches):
                p.stop()

    def test_dynamic_correction_bias_and_aot_attr_fallback(self):
        seen_biases = []
        seen_aot = []

        def _fake_stage(logits, bias, hidden, buf, top_k, **kwargs):
            seen_biases.append(bias)
            seen_aot.append(kwargs["aot_gate_numerics"])

        patches = self._patch_env(sm_count=SM_COUNT)
        for p in patches:
            p.start()
        try:
            with (
                envs.SGLANG_OPT_MEGAMOE_NVFP4_ROUTE_STAGE.override(True),
                mock.patch.object(
                    megamoe_route_stage,
                    "route_and_stage_nvfp4",
                    side_effect=_fake_stage,
                ),
            ):
                bias_a = torch.full((EXPERTS,), 0.25, dtype=torch.float32)
                bias_b = torch.full((EXPERTS,), -0.5, dtype=torch.float32)
                moe = _make_moe(correction_bias=bias_a, include_aot_attr=False)
                buf = _make_buf(rows=BUF_ROWS)
                h = torch.zeros((16, HIDDEN), dtype=torch.bfloat16)
                r = torch.zeros((16, EXPERTS), dtype=torch.float32)

                self.assertTrue(mega_moe._fused_route_stage_nvfp4(moe, h, r, buf))
                moe.topk.topk_config.correction_bias = bias_b
                self.assertTrue(mega_moe._fused_route_stage_nvfp4(moe, h, r, buf))
                self.assertIs(seen_biases[0], bias_a)
                self.assertIs(seen_biases[1], bias_b)
                self.assertEqual(seen_aot, [False, False])

                moe.topk.topk_config.correction_bias = None
                self.assertFalse(mega_moe._fused_route_stage_nvfp4(moe, h, r, buf))
                moe.topk.topk_config.correction_bias = bias_b.to(torch.bfloat16)
                self.assertFalse(mega_moe._fused_route_stage_nvfp4(moe, h, r, buf))
        finally:
            for p in reversed(patches):
                p.stop()

    def test_eligibility_and_runtime_backend_exclusions(self):
        buf = _make_buf(rows=BUF_ROWS)
        h = torch.zeros((16, HIDDEN), dtype=torch.bfloat16)
        r = torch.zeros((16, EXPERTS), dtype=torch.float32)
        config_cases = [
            {"num_expert_group": 8, "topk_group": 4},
            {"scoring_func": "softmax"},
            {"torch_native": True},
            {"fused_gate_packed_ids": True},
            {"sigmoid_pad_mask_eligible": True},
            {"use_grouped_topk": False, "aot_gate_numerics": True},
            {"use_grouped_topk": True, "aot_gate_numerics": False, "top_k": 1},
            {"num_token_non_padded": torch.tensor([8], dtype=torch.int64)},
            {"num_token_non_padded": torch.tensor([8, 8], dtype=torch.int32)},
            {"routed_scaling_factor_fused_in_topk": False},
            {"num_fused_shared_experts": 1},
            {"mega_shared_l1_weights": (torch.zeros(1), torch.zeros(1))},
            {"is_hash": True},
            {"dispatch_info": SimpleNamespace(tag="eplb")},
        ]
        patches = self._patch_env(sm_count=SM_COUNT)
        for p in patches:
            p.start()
        try:
            with (
                envs.SGLANG_OPT_MEGAMOE_NVFP4_ROUTE_STAGE.override(True),
                mock.patch.object(megamoe_route_stage, "route_and_stage_nvfp4"),
            ):
                for kw in config_cases:
                    with self.subTest(kw=kw):
                        moe = _make_moe(**kw)
                        self.assertFalse(
                            mega_moe._fused_route_stage_nvfp4(moe, h, r, buf)
                        )
        finally:
            for p in reversed(patches):
                p.stop()

        runtime_cases = [
            {"recorder_mode": "stat"},
            {"capturer": object()},
            {"sim": True},
            {"fused_backend": "torch"},
            {"dp_real_rows": torch.tensor([8, 8], dtype=torch.int32)},
        ]
        for env_kw in runtime_cases:
            with self.subTest(env_kw=env_kw):
                rt_patches = self._patch_env(sm_count=SM_COUNT, **env_kw)
                for p in rt_patches:
                    p.start()
                try:
                    with (
                        envs.SGLANG_OPT_MEGAMOE_NVFP4_ROUTE_STAGE.override(True),
                        mock.patch.object(megamoe_route_stage, "route_and_stage_nvfp4"),
                    ):
                        moe = _make_moe(aot_gate_numerics=True)
                        self.assertFalse(
                            mega_moe._fused_route_stage_nvfp4(moe, h, r, buf)
                        )
                finally:
                    for p in reversed(rt_patches):
                        p.stop()

    def test_run_mega_routed_single_gate_and_inputs_staged_handoff(self):
        captured = []

        def _fake_run_experts(*args, **kwargs):
            captured.append(
                (
                    args[2],
                    args[3],
                    kwargs["inputs_staged"],
                    kwargs["routed_scaling_factor"],
                )
            )
            return torch.zeros((kwargs["num_tokens"], HIDDEN), dtype=torch.bfloat16)

        patches = self._patch_env(sm_count=SM_COUNT)
        for p in patches:
            p.start()
        try:
            buf = _make_buf(rows=BUF_ROWS)
            with (
                envs.SGLANG_OPT_MEGAMOE_NVFP4_ROUTE_STAGE.override(True),
                mock.patch.object(mega_moe, "_mega_moe_buffer", return_value=buf),
                mock.patch.object(mega_moe, "should_use_mega_gate", return_value=False),
                mock.patch.object(
                    mega_moe, "run_mega_routed_experts", side_effect=_fake_run_experts
                ),
                mock.patch.object(megamoe_route_stage, "route_and_stage_nvfp4"),
            ):
                # Single-wave T=48: inputs_staged=True, moe.topk skipped, 1 gate call.
                moe_ok = _make_moe(aot_gate_numerics=True)
                out_ok = mega_moe._run_mega_routed(
                    moe_ok,
                    torch.zeros((48, HIDDEN), dtype=torch.bfloat16),
                    None,
                    None,
                    48,
                )
                self.assertEqual(tuple(out_ok.shape), (48, HIDDEN))
                self.assertEqual(moe_ok.gate_calls, [48])
                self.assertEqual(moe_ok.topk.calls, [])
                self.assertEqual(captured[-1], (None, None, True, 1.0))

                # Wave-2 T=192: fallback to moe.topk, inputs_staged=False, 1 gate call.
                moe_w2 = _make_moe(aot_gate_numerics=True)
                out_w2 = mega_moe._run_mega_routed(
                    moe_w2,
                    torch.zeros((192, HIDDEN), dtype=torch.bfloat16),
                    None,
                    None,
                    192,
                )
                self.assertEqual(tuple(out_w2.shape), (192, HIDDEN))
                self.assertEqual(moe_w2.gate_calls, [192])
                self.assertEqual(moe_w2.topk.calls, [192])
                self.assertIsNotNone(captured[-1][0])
                self.assertIsNotNone(captured[-1][1])
                self.assertFalse(captured[-1][2])
        finally:
            for p in reversed(patches):
                p.stop()


if __name__ == "__main__":
    import unittest

    unittest.main()

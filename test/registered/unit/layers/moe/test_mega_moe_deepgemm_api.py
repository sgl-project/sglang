"""Unit tests for the DeepGEMM MegaMoE interface."""

import sys
import unittest
from contextlib import ExitStack, contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, call, patch

import torch

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.moe import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.moe import mega_gate as mega_gate_runtime
from sglang.srt.layers.moe import mega_moe, mega_moe_sm90
from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.layers.moe.fused_moe_triton import layer as fused_moe_layer_module
from sglang.srt.layers.moe.topk import TopK
from sglang.srt.layers.moe.utils import (
    is_w4a4_mxfp4_megamoe_enabled,
)
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_flags,
    get_model,
    get_parallel,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _draft_build():
    """Build as the speculative draft: select the draft role's MoE choices."""
    from sglang.srt.configs.model_execution import ModelRole, build_moe_backends
    from sglang.srt.runtime_context import get_model

    return get_model().override(moe_backends=build_moe_backends(ModelRole.DRAFT))


class TestDeepGemmMegaMoeApi(CustomTestCase):
    def setUp(self):
        super().setUp()
        mega_moe._MEGA_MOE_SYMM_BUFFER.clear()
        self.deep_gemm = ModuleType("deep_gemm")
        self.deep_gemm.num_sms = 132
        self.deep_gemm.get_num_sms = MagicMock(
            side_effect=lambda: self.deep_gemm.num_sms
        )
        self.deep_gemm.set_num_sms = MagicMock(
            side_effect=lambda num_sms: setattr(self.deep_gemm, "num_sms", num_sms)
        )
        self.deep_gemm.destroy_localizer = MagicMock()
        self._max_num_sms_patcher = patch.object(
            mega_moe, "_mega_moe_max_num_sms", return_value=130
        )
        self.max_num_sms = self._max_num_sms_patcher.start()
        self.addCleanup(self._max_num_sms_patcher.stop)

    def tearDown(self):
        mega_moe_sm90.clear_sm90_migration_states()
        mega_moe._MEGA_MOE_SYMM_BUFFER.clear()
        super().tearDown()

    def test_sm90_migration_compatibility(self):
        from sglang.srt.arg_groups import mega_moe_hook

        cfg = SimpleNamespace(
            moe_a2a_backend="megamoe",
            enable_two_batch_overlap=False,
            enable_single_batch_overlap=False,
            nnodes=1,
            tp_size=8,
            ep_size=1,  # Adjusted to TP by the subsequent A2A resolution.
            enable_eplb=False,
            init_expert_location="static.json",
        )
        platform = SimpleNamespace(is_cuda=True, is_sm90=True)
        with patch.object(mega_moe_hook, "get_platform", return_value=platform):
            for slots, minimum, error in (
                (-1, 512, "SLOTS"),
                (1, 512, "SLOTS"),
                (3, 512, "SLOTS"),
                (4, -1, "MIN_TOKENS"),
            ):
                with (
                    envs.SGLANG_OPT_DEEPGEMM_SM90_MIGRATION_SLOTS.override(slots),
                    envs.SGLANG_OPT_DEEPGEMM_SM90_MIGRATION_MIN_TOKENS.override(
                        minimum
                    ),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    mega_moe_hook.check_mega_moe_compat(cfg)
            with envs.SGLANG_OPT_DEEPGEMM_SM90_MIGRATION_SLOTS.override(2):
                for size in (2, 4, 8):
                    with patch.object(cfg, "tp_size", size):
                        mega_moe_hook.check_mega_moe_compat(cfg)
                for obj, name, val, error in (
                    (platform, "is_cuda", False, "CUDA SM90"),
                    (platform, "is_sm90", False, "CUDA SM90"),
                    (cfg, "tp_size", 1, "EP"),
                    (cfg, "tp_size", 16, "EP"),
                    (cfg, "nnodes", 2, "single-node"),
                    (cfg, "enable_eplb", True, "enable-eplb"),
                ):
                    with (
                        patch.object(obj, name, val),
                        self.assertRaisesRegex(ValueError, error),
                    ):
                        mega_moe_hook.check_mega_moe_compat(cfg)
                with patch.object(cfg, "moe_a2a_backend", "none"):
                    mega_moe_hook.check_mega_moe_compat(cfg)

    def test_sm90_migration_buffer_key_and_legacy_wheel(self):
        dg = self.deep_gemm
        dg.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=lambda *a, **kw: object()
        )
        dg.get_symm_buffer_for_sm90_mega_moe = MagicMock(
            side_effect=lambda *a, **kw: object()
        )
        group = object()
        with (
            patch.dict(sys.modules, {"deep_gemm": dg}),
            patch.object(mega_moe, "_device_sm", 90),
        ):
            for mma in ("fp8xfp4", "fp8xfp8"):
                buffers = {}
                for slots in (0, 2, 4, 0, 2, 4):
                    with envs.SGLANG_OPT_DEEPGEMM_SM90_MIGRATION_SLOTS.override(slots):
                        buf = mega_moe._get_mega_moe_symm_buffer(
                            group, 384, 8192, 6, 5120, 2304, mma_type=mma
                        )
                        self.assertIs(buf, buffers.setdefault(slots, buf))
                self.assertEqual(len(set(buffers.values())), 3)
        dg.get_symm_buffer_for_mega_moe.assert_called_once_with(
            group,
            384,
            8192,
            6,
            5120,
            2304,
            num_shared_experts=0,
            mma_type="fp8xfp8",
            activation="swiglu",
        )
        self.assertEqual(
            dg.get_symm_buffer_for_sm90_mega_moe.call_args_list,
            [
                call(
                    group,
                    384,
                    8192,
                    6,
                    5120,
                    2304,
                    use_fp8_fp4=True,
                    activation="swiglu",
                    **({"num_borrowed_slots": q} if q else {}),
                )
                for q in (0, 2, 4, 2, 4)
            ],
        )

    def test_sm90_migration_collectives_and_bounds(self):
        for mx in (False, True):
            for slots in (0, 2, 4):
                with self.subTest(mx=mx, slots=slots):
                    self._check_sm90_migration(mx, slots)

    def _check_sm90_migration(self, mx, slots):
        dg = self.deep_gemm
        dg.mega_moe_pre_dispatch_sm90 = MagicMock()
        dg.fp8_mega_moe = MagicMock()
        dg.fp8_mxfp4_mega_moe = MagicMock()
        kernel = dg.fp8_mxfp4_mega_moe if mx else dg.fp8_mega_moe
        dg.SM90DynamicMigrationState = MagicMock()
        state = dg.SM90DynamicMigrationState.return_value
        state.storage.nbytes = 16
        state.planner.storage.nbytes = 64
        buf = SimpleNamespace(
            group=SimpleNamespace(size=lambda: 8),
            num_max_tokens_per_rank=8192,
            buffer=torch.empty(1),
            x=None,
            x_sf=None,
            topk_idx=None,
            topk_weights=None,
        )
        if slots:
            buf.num_borrowed_slots = slots
            buf.buffer = torch.empty(36, dtype=torch.uint8)
            buf.native_buffer_bytes = 4
            buf.migration_extra_bytes = 32

        def layer():
            w = torch.empty(1, dtype=torch.uint8 if mx else torch.float8_e4m3fn)
            experts = SimpleNamespace(
                w13_weight=w,
                _mega_moe_nvfp4=False,
                _mega_moe_w4a4=False,
                _mega_moe_weights_built=True,
                _mega_moe_sm90_mxfp4=mx,
                _mega_moe_sm90_fp8_weights=not mx,
                mega_l1_weights=(w, torch.ones(1)) + ((torch.ones(1),) if mx else ()),
                mega_l2_weights=(w, torch.ones(1)) + ((torch.ones(1),) if mx else ()),
            )
            return SimpleNamespace(experts=experts, mega_moe_buffer=lambda: buf)

        layers = [layer(), layer()]
        if slots and not mx:
            del layers[1].mega_moe_buffer
            layers[1]._use_mega_moe = True
            layers[1]._mega_hidden_size = 8
            layers[1]._mega_intermediate_size = 16
            layers[1]._mega_top_k = 2
        model = SimpleNamespace(modules=lambda: iter(layers))
        experts = layers[0].experts
        counts = [0, 256, 2048, 0, 0, 0, 0, 0]
        with (
            patch.object(mega_moe, "_device_sm", 90),
            patch.object(mega_moe_sm90, "_device_sm", 90),
            patch.dict(sys.modules, {"deep_gemm": dg}),
            get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
            envs.SGLANG_OPT_DEEPGEMM_SM90_MIGRATION_SLOTS.override(slots),
            envs.SGLANG_OPT_DEEPGEMM_SM90_MIGRATION_MIN_TOKENS.override(512),
            patch.object(mega_moe, "get_is_capture_mode") as capture,
            patch.object(mega_moe, "get_dp_global_num_tokens") as global_counts,
            patch.object(mega_moe, "is_dsa_enable_prefill_cp") as cp,
            patch.object(mega_moe, "mega_moe_symm_buffer", return_value=buf) as lazy,
            patch.object(mega_moe.logger, "info") as log_info,
        ):
            mega_moe.allocate_mega_moe_buffers(model)
            # Both layers share one buffer and one migration state.
            total = 116 if slots else 4
            self.assertIn(f"({total} bytes)", log_info.call_args.args[0])
            if slots:
                self.assertEqual(log_info.call_args_list[-2].args[1:], (4, 32, 80))
            if slots and not mx:
                lazy.assert_called_once_with(
                    layers[1].experts, hidden_size=8, intermediate_size=16, top_k=2
                )
            else:
                lazy.assert_not_called()
            mega_moe.allocate_mega_moe_buffers(model)
            if slots:
                dg.SM90DynamicMigrationState.assert_called_once_with(
                    buf.group,
                    buf,
                    experts.mega_l1_weights,
                    experts.mega_l2_weights,
                    num_borrowed_slots=slots,
                    min_tokens=512,
                )
                for mod in layers:
                    self.assertIs(
                        mega_moe_sm90.get_sm90_migration_state(mod.experts, buf), state
                    )
            else:
                dg.SM90DynamicMigrationState.assert_not_called()
            gathers = [
                call(mod.experts.mega_l1_weights[2], mod.experts.mega_l2_weights[2])
                for mod in layers
                if slots and mx
            ]
            self.assertEqual(state.gather_secondary_scales.call_args_list, gathers)
            for graph, m, dp, use_cp, expected in (
                (True, 0, None, False, 1),
                (True, 1, None, False, 1),
                (True, 64, counts, False, 64),
                (True, 512, None, True, 512),
                (False, 0, counts, False, 2048),
                (False, 256, counts, False, 2048),
                (False, 2048, counts, False, 2048),
                (False, 0, [0] * 8, False, 1),
                (False, 8, [9000] * 8, False, 8192),
                (False, 0, counts, True, None),
                (False, 8, [32] * 2, False, None),
                (False, 8, None, False, None),
            ):
                capture.return_value = graph
                global_counts.return_value = dp
                cp.return_value = use_cp
                kernel.reset_mock()
                dg.mega_moe_pre_dispatch_sm90.reset_mock()
                out = mega_moe.run_mega_routed_experts(
                    experts,
                    torch.empty(m, 8),
                    torch.zeros(m, 2),
                    torch.ones(m, 2),
                    hidden_size=8,
                    intermediate_size=16,
                    top_k=2,
                    num_tokens=m,
                    buf=buf,
                )
                self.assertEqual(out.shape, (m, 8))
                self.assertEqual(kernel.call_args.args[0].shape, (max(1, m), 8))
                for op in (dg.mega_moe_pre_dispatch_sm90, kernel):
                    op.assert_called_once()
                    kwargs = op.call_args.kwargs
                    if slots:
                        self.assertIs(kwargs["migration"], state)
                        self.assertEqual(kwargs["num_tokens_bound"], expected)
                    else:
                        self.assertNotIn("migration", kwargs)
                        self.assertNotIn("num_tokens_bound", kwargs)
            self.assertEqual(state.gather_secondary_scales.call_args_list, gathers)
            mega_moe_sm90.clear_sm90_migration_states()
            if slots:
                with self.assertRaisesRegex(RuntimeError, "allocate_mega_moe_buffers"):
                    mega_moe_sm90.get_sm90_migration_state(experts, buf)

    def test_buffer_allocation_failure_restores_sm_budget(self):
        deep_gemm = self.deep_gemm
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=RuntimeError("allocation failed")
        )

        with (
            patch.object(mega_moe, "_device_sm", 100),
            self.assertRaisesRegex(RuntimeError, "allocation failed"),
        ):
            self._get_test_buffer(object())

        self.assertEqual(deep_gemm.get_num_sms(), 132)
        self.assertEqual(deep_gemm.set_num_sms.call_args_list, [call(130), call(132)])
        self.assertEqual(mega_moe._MEGA_MOE_SYMM_BUFFER, {})

    def test_hopper_mxfp4_uses_matching_buffer_and_relocatable_scales(self):
        with get_context().override_server_args(model_path="dummy"):
            experts = self._build_fused_moe()
        experts.w13_weight.data = torch.empty(2, 256, 256, dtype=torch.uint8)
        for name in ("w13_weight_scale_inv", "w2_weight", "w2_weight_scale_inv"):
            setattr(
                experts, name, torch.nn.Parameter(torch.empty(0), requires_grad=False)
            )

        # Each packed expert carries a per-block scale and a secondary scale.
        def weights():
            return (
                torch.zeros(2, 1, 1, 8, dtype=torch.uint8),
                torch.zeros(2, 1, 1, dtype=torch.uint8),
                torch.ones(2),
            )

        dg = self.deep_gemm
        dg.get_symm_buffer_for_sm90_mega_moe = MagicMock()
        with (
            patch.object(mega_moe, "_device_sm", 90),
            patch.dict(sys.modules, {"deep_gemm": dg}),
            get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
        ):
            with self.assertRaisesRegex(RuntimeError, "sgl-deep-gemm"):
                mega_moe.build_mega_moe_experts_weights(experts)
            dg.transform_weights_for_fp8_mxfp4_mega_moe_sm90 = MagicMock(
                return_value=(weights(), weights())
            )
            mega_moe.build_mega_moe_experts_weights(experts)
            self.assertTrue(mega_moe.is_mega_moe_experts_ready(experts))
            self._get_test_buffer(object())
            self.assertTrue(
                dg.get_symm_buffer_for_sm90_mega_moe.call_args.kwargs["use_fp8_fp4"]
            )

        # The views used by the kernel must follow in-place EPLB updates.
        with torch.no_grad():
            for param in experts.parameters():
                param[1].fill_(2)
        for layer in (experts.mega_l1_weights, experts.mega_l2_weights):
            for tensor in layer:
                self.assertTrue((tensor[1] == 2).all())

    def test_configure_num_sms_honors_min_reserved_num_sms(self):
        deep_gemm = self.deep_gemm
        deep_gemm.set_num_sms(148)
        self._max_num_sms_patcher.stop()
        mega_moe._mega_moe_max_num_sms.cache_clear()
        try:
            with (
                patch.object(mega_moe, "_device_sm", 103),
                patch.object(
                    mega_moe.envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS,
                    "get",
                    return_value=2,
                ),
                patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=SimpleNamespace(multi_processor_count=148),
                ),
            ):
                with mega_moe._configure_mega_moe_deep_gemm_num_sms(
                    deep_gemm, min_reserved_num_sms=16
                ):
                    self.assertEqual(deep_gemm.get_num_sms(), 132)
                self.assertEqual(deep_gemm.get_num_sms(), 148)
                # Caller-lowered cap is never raised above current_num_sms.
                deep_gemm.set_num_sms(120)
                with mega_moe._configure_mega_moe_deep_gemm_num_sms(
                    deep_gemm, min_reserved_num_sms=16
                ):
                    self.assertEqual(deep_gemm.get_num_sms(), 120)
                self.assertEqual(deep_gemm.get_num_sms(), 120)
        finally:
            mega_moe._mega_moe_max_num_sms.cache_clear()
            self._max_num_sms_patcher.start()

    def test_v41_megamoe_selects_image_bias_on_local_rows(self):
        """Image rows must retain their router bias after attention-TP sharding.

        Equal logits make the two biases select disjoint experts. A numerical
        expert boundary exposes accidentally routing image rows as text, and
        padded rows must contribute nothing.
        """
        config = get_context().override_server_args(
            model_path="dummy",
            enable_waterfill=False,
            ep_dispatch_algorithm=None,
            enable_eplb=False,
        )
        config.install()
        self.addCleanup(config.restore)
        for fused_shared in (0, 1):
            for scale_in_topk in (False, True):
                with self.subTest(
                    fused_shared=fused_shared, scale_in_topk=scale_in_topk
                ):
                    moe = self._v41_moe(fused_shared, scale_in_topk)
                    ids = torch.tensor([7, 99, 99])
                    hidden = torch.ones((3, 4))
                    batch = SimpleNamespace(
                        moe_num_token_non_padded=lambda: torch.tensor(
                            2, dtype=torch.int32
                        ),
                        moe_dp_real_rows=lambda: None,
                    )

                    def run_experts(_experts, x, topk_ids, weights, **kwargs):
                        # Routed experts multiply x by their physical ID + 1;
                        # the rank-1 shared slot (ID 5) is an identity expert.
                        factors = (topk_ids + 1).float()
                        factors[topk_ids == 5] = 1.0
                        self.assertTrue((topk_ids[2] == -1).all())
                        return x * (
                            (factors * weights).sum(-1, keepdim=True)
                            * kwargs["routed_scaling_factor"]
                        )

                    with (
                        get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
                        get_parallel().override(
                            tp_size=2,
                            tp_rank=1,
                            attn_tp_size=2,
                            attn_tp_rank=1,
                            moe_ep_size=2,
                            moe_ep_rank=1,
                            moe_tp_size=1,
                            moe_tp_rank=0,
                        ),
                        forward_context(ForwardContext(None), forward_batch=batch),
                        patch.object(mega_moe, "run_mega_routed_experts", run_experts),
                        patch.object(mega_moe, "_mega_moe_buffer"),
                        # The fused padded-row fill requires Triton/GPU.
                        patch(
                            "sglang.srt.multimodal.dsv41.vl_routing.is_cuda",
                            return_value=False,
                        ),
                        patch.object(topk_module, "_is_cuda", False),
                        patch.object(
                            topk_module, "_can_fuse_padded_region", return_value=False
                        ),
                    ):
                        out = mega_moe._run_mega_routed(
                            moe, hidden, batch, ids, num_tokens=3
                        )
                        text_out = mega_moe._run_mega_routed(
                            moe, hidden, batch, None, num_tokens=3
                        )
                    # Text selects logical 0/1; image selects logical 2/3. With
                    # a shared slot, rank-1 routed IDs shift by one (2/3 -> 3/4).
                    expected = torch.tensor(
                        [3.0 + fused_shared, 7.0 + 3.0 * fused_shared, 0.0]
                    )[:, None].expand_as(hidden)
                    torch.testing.assert_close(out, expected)
                    text_expected = torch.tensor(
                        [3.0 + fused_shared, 3.0 + fused_shared, 0.0]
                    )[:, None].expand_as(hidden)
                    torch.testing.assert_close(text_out, text_expected)

    def test_v41_megamoe_empty_rank_still_participates(self):
        """An idle DP rank must reach A2A combine without running its router."""
        moe = self._v41_moe(0, False)
        hidden = torch.empty((0, 4))

        def run_experts(_experts, x, ids, weights, **kwargs):
            self.assertIsNone(ids)
            self.assertIsNone(weights)
            # The collective boundary owns the result even on an idle rank.
            return x.new_empty((0, kwargs["hidden_size"]))

        with (
            patch.object(mega_moe, "run_mega_routed_experts", run_experts),
            patch.object(mega_moe, "_mega_moe_buffer"),
        ):
            out = mega_moe._run_mega_routed(
                moe, hidden, None, torch.empty(0, dtype=torch.long), num_tokens=0
            )
        self.assertEqual(out.shape, (0, 4))
        moe.gate.assert_not_called()

    @staticmethod
    def _mega_gate_reference(x, weight, top_k, **kwargs):
        unmasked = x if kwargs["mask"] is None else x[kwargs["mask"]]
        if not torch.isfinite(unmasked).all():
            raise ValueError("MegaGate rejects nonfinite scores on unmasked rows")
        scores = torch.log1p(torch.exp(x.float() @ weight.float().T)).sqrt()
        if kwargs["unmapped_topk_idx"] is not None:
            ids = kwargs["unmapped_topk_idx"]
        else:
            bias = kwargs["bias"]
            if kwargs["image_bias"] is not None:
                bias = torch.where(
                    kwargs["image_token_mask"][:, None], kwargs["image_bias"], bias
                )
            ids = (scores + bias).topk(top_k, dim=-1).indices
        weights = scores.gather(1, ids)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        weights = weights * kwargs["routed_scaling_factor"]
        if kwargs["to_physical_map"] is not None:
            physical_map, count = kwargs["to_physical_map"], kwargs["logical_count"]
            assert physical_map.dtype == count.dtype == torch.int32
            token = torch.arange(ids.shape[0])[:, None]
            replica = (kwargs["ep_rank"] + token * 23333) % count[ids]
            ids = physical_map[ids, replica]
        if kwargs["mask"] is not None:
            weights = weights.masked_fill(~kwargs["mask"][:, None], 0)
            ids = ids.masked_fill(~kwargs["mask"][:, None], -1)
        kwargs["out"][0].copy_(ids)
        kwargs["out"][1].copy_(weights)

    def _mega_gate_moe(self, scale_in_topk=False, hash_routing=False):
        moe = self._v41_moe(0, scale_in_topk)
        moe.config.model_type = "deepseek_v41"
        moe.config.hidden_size = 256
        moe.gate.weight = torch.zeros((8, 256), dtype=torch.bfloat16)
        moe.gate.e_score_correction_bias = torch.tensor(
            [4.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        )
        moe.gate.e_score_correction_bias_vl = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0]
        )
        moe.topk.topk_config.sqrtsoftplus_log1p = True
        moe.topk.enable_waterfill = False
        moe.mega_gate_supported = True
        if hash_routing:
            moe.is_hash = True
            moe.gate.e_score_correction_bias = None
            moe.topk = SimpleNamespace(
                enable_waterfill=False,
                topk=2,
                num_shared_topk_slots=0,
                routed_scaling_factor=2.0,
                apply_routed_scaling_factor_on_output=scale_in_topk,
                score_func="sqrtsoftplus",
                tid2eid=torch.tensor([[6, 7]] * 100, dtype=torch.int32),
            )
        return moe

    @contextmanager
    def _mega_gate_env(self):
        deep_gemm = ModuleType("deep_gemm")
        deep_gemm.bf16_mega_gate = self._mega_gate_reference
        with ExitStack() as stack:
            stack.enter_context(
                get_context().override_server_args(
                    model_path="dummy", enable_deterministic_inference=False
                )
            )
            stack.enter_context(get_parallel().override(moe_ep_rank=0))
            stack.enter_context(patch.dict(sys.modules, {"deep_gemm": deep_gemm}))
            stack.enter_context(patch.object(topk_module, "_is_cuda", True))
            stack.enter_context(
                patch.object(topk_module, "_can_fuse_padded_region", return_value=False)
            )
            yield

    def test_mega_gate_routes_vision_hash_and_padding(self):
        for is_hash in (False, True):
            for scale_in_topk in (False, True):
                for in_buffer in (False, True):
                    with self.subTest(
                        is_hash=is_hash,
                        scale_in_topk=scale_in_topk,
                        in_buffer=in_buffer,
                    ):
                        moe = self._mega_gate_moe(scale_in_topk, is_hash)
                        hidden = torch.ones((4, 256), dtype=torch.bfloat16)
                        hidden[3:] = float("nan")
                        input_ids = torch.tensor([7, 99, 7, 1000])
                        buf = SimpleNamespace(
                            topk_idx=torch.full((8, 2), 5, dtype=torch.int64),
                            topk_weights=torch.full((8, 2), 9.0),
                        )
                        with (
                            self._mega_gate_env(),
                            patch.object(
                                moe.topk,
                                "routing_inputs",
                                return_value=(torch.tensor([3]), None),
                                create=True,
                            ),
                        ):
                            routing = mega_gate_runtime.run_mega_gate(
                                moe, hidden, input_ids, buf if in_buffer else None
                            )
                        self.assertEqual(routing.in_buffer, in_buffer)
                        if in_buffer:
                            ids, weights = buf.topk_idx[:4], buf.topk_weights[:4]
                            self.assertEqual(routing.routed_scaling_factor, 1.0)
                            self.assertTrue((buf.topk_idx[4:] == 5).all())
                            scale = 2.0
                        else:
                            ids, weights = routing.topk_ids, routing.topk_weights
                            self.assertEqual(
                                routing.routed_scaling_factor,
                                1.0 if scale_in_topk else 2.0,
                            )
                            scale = 2.0 if scale_in_topk else 1.0
                        image = [6, 7] if is_hash else [7, 6]
                        text = [6, 7] if is_hash else [0, 1]
                        torch.testing.assert_close(
                            ids,
                            torch.tensor([text, image, text, [-1, -1]]),
                        )
                        torch.testing.assert_close(
                            weights,
                            torch.tensor([[0.5 * scale] * 2] * 3 + [[0.0, 0.0]]),
                        )

    def test_mega_gate_row_masks_rebuilt_inside_graph_capture(self):
        # The decoder replay tail captures after eager warm-ups in the same forward.
        bound = torch.tensor([3], dtype=torch.int32)
        forward_batch = SimpleNamespace()

        def masks(capturing):
            with patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=capturing
            ):
                return mega_gate_runtime._gate_row_masks(
                    None, 4, bound, None, "cpu", forward_batch
                )[0]

        with (
            envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(True),
            mega_gate_runtime.mega_gate_forward_scope(forward_batch),
        ):
            eager = masks(False)
            self.assertIs(masks(False), eager)
            captured = masks(True)
            self.assertIsNot(captured, eager)
            self.assertIs(masks(True), captured)
        torch.testing.assert_close(captured, torch.tensor([True, True, True, False]))

    def test_mega_gate_maps_eplb_in_kernel_and_records_from_buffer(self):
        moe = self._mega_gate_moe()
        hidden = torch.ones((4, 256), dtype=torch.bfloat16)
        hidden[2:] = float("nan")
        dispatch_info = ExpertLocationDispatchInfo(
            ep_dispatch_algorithm="static",
            partial_logical_to_rank_dispatch_physical_map=torch.tensor(
                [9, 8, 7, 6, 5, 4, 3, 2]
            ),
            partial_logical_to_all_physical_map=None,
            partial_logical_to_all_physical_map_num_valid=None,
            num_physical_experts=10,
        )
        recorded = []
        recorder = SimpleNamespace(
            on_select_experts=lambda **kw: recorded.append(kw["topk_ids"].clone())
        )
        buf = SimpleNamespace(
            topk_idx=torch.zeros((8, 2), dtype=torch.int64),
            topk_weights=torch.zeros((8, 2)),
        )
        with (
            self._mega_gate_env(),
            patch.object(
                mega_gate_runtime,
                "get_global_expert_distribution_recorder",
                return_value=recorder,
            ),
            patch.object(
                moe.topk,
                "routing_inputs",
                return_value=(torch.tensor([2]), dispatch_info),
            ),
        ):
            routing = mega_gate_runtime.run_mega_gate(
                moe, hidden, torch.tensor([7, 99, 1000, 1000]), buf
            )
        self.assertTrue(routing.in_buffer)
        torch.testing.assert_close(
            buf.topk_idx[:4],
            torch.tensor([[9, 8], [2, 3], [-1, -1], [-1, -1]]),
        )
        self.assertTrue((buf.topk_weights[2:4] == 0).all())
        self.assertEqual(len(recorded), 1)
        torch.testing.assert_close(recorded[0], buf.topk_idx[:4])
        for algorithm in ("lp", "fake"):
            with patch.object(
                moe.topk,
                "routing_inputs",
                return_value=(None, SimpleNamespace(ep_dispatch_algorithm=algorithm)),
            ):
                self.assertIsNone(
                    mega_gate_runtime.run_mega_gate(moe, hidden, None, buf)
                )

    @staticmethod
    def _v41_moe(fused_shared, scale_in_topk):
        with (
            get_context().override_server_args(),
            get_model().override(
                shared_experts=SharedExpertsConfig(
                    num_fused_shared_experts=fused_shared
                )
            ),
        ):
            return SimpleNamespace(
                config=SimpleNamespace(
                    hidden_size=4,
                    num_experts_per_tok=2,
                    moe_intermediate_size=8,
                    image_token_id=99,
                ),
                experts=SimpleNamespace(
                    should_fuse_routed_scaling_factor_in_topk=scale_in_topk,
                    moe_runner_config=SimpleNamespace(swiglu_limit=None),
                ),
                gate=MagicMock(
                    return_value=torch.zeros((3, 4)),
                    e_score_correction_bias=torch.tensor([4.0, 3.0, 0.0, 0.0]),
                    e_score_correction_bias_vl=torch.tensor([0.0, 0.0, 3.0, 4.0]),
                ),
                topk=TopK(
                    top_k=2,
                    layer_id=0,
                    scoring_func="sqrtsoftplus",
                    renormalize=True,
                    routed_scaling_factor=2.0,
                    apply_routed_scaling_factor_on_output=scale_in_topk,
                ),
                is_hash=False,
                num_fused_shared_experts=fused_shared,
                layer_id=0,
                routed_scaling_factor=2.0,
                routed_scaling_factor_fused_in_topk=scale_in_topk,
                mega_shared_l1_weights=None,
                mega_shared_l2_weights=None,
            )

    def test_mxf4_l1_uses_packed_gate_up_interleave(self):
        source = torch.arange(32).reshape(1, 32)
        expected = torch.tensor(
            [
                0,
                2,
                4,
                6,
                8,
                10,
                12,
                14,
                16,
                18,
                20,
                22,
                24,
                26,
                28,
                30,
                1,
                3,
                5,
                7,
                9,
                11,
                13,
                15,
                17,
                19,
                21,
                23,
                25,
                27,
                29,
                31,
            ]
        ).reshape(1, 32)

        actual = mega_moe._interleave_mega_moe_gate_up(source, gran=16)

        torch.testing.assert_close(actual, expected)

    def test_draft_layers_keep_their_own_w4a4_choice(self):
        """Draft MegaMoE layers must not follow the target's MMA type once built.

        The draft forward runs outside the draft build, so a layer that
        re-read the global flag would pair draft weights with the wrong kernel.
        """
        for target_flag, draft_flag, expected_target, expected_draft in (
            (True, False, "mxf4xmxf4", "fp8xfp4"),
            (True, None, "mxf4xmxf4", "mxf4xmxf4"),
            (False, True, "fp8xfp4", "mxf4xmxf4"),
            (False, None, "fp8xfp4", "fp8xfp4"),
        ):
            with self.subTest(
                enable_w4a4_mxfp4_megamoe=target_flag,
                speculative_enable_w4a4_mxfp4_megamoe=draft_flag,
            ):
                with get_context().override_server_args(
                    model_path="dummy",
                    enable_w4a4_mxfp4_megamoe=target_flag,
                    speculative_enable_w4a4_mxfp4_megamoe=draft_flag,
                ):
                    target = self._build_fused_moe()
                    with _draft_build():
                        draft = self._build_fused_moe()

                    self.assertEqual(
                        get_exec().moe.enable_w4a4_mxfp4_megamoe, target_flag
                    )
                    self.assertEqual(
                        mega_moe._mega_moe_mma_type(target), expected_target
                    )
                    self.assertEqual(mega_moe._mega_moe_mma_type(draft), expected_draft)

    def test_draft_build_scope_restores_w4a4_on_exception(self):
        """A failed draft build must not leave the target on the draft's MMA type."""
        with get_context().override_server_args(
            model_path="dummy",
            enable_w4a4_mxfp4_megamoe=False,
            speculative_enable_w4a4_mxfp4_megamoe=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "draft build failed"):
                with _draft_build():
                    self.assertTrue(is_w4a4_mxfp4_megamoe_enabled())
                    raise RuntimeError("draft build failed")

            self.assertFalse(is_w4a4_mxfp4_megamoe_enabled())
            # The operator's value is never rewritten.
            self.assertFalse(get_exec().moe.enable_w4a4_mxfp4_megamoe)
            target = self._build_fused_moe()
            self.assertEqual(mega_moe._mega_moe_mma_type(target), "fp8xfp4")

    def _build_fused_moe(self):
        method = UnquantizedFusedMoEMethod()
        with (
            patch.object(method, "create_weights"),
            patch.object(method, "create_moe_runner"),
            patch.object(
                fused_moe_layer_module,
                "create_moe_dispatcher",
                return_value=SimpleNamespace(),
            ),
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.AUTO,
                a2a_backend=MoeA2ABackend.MEGAMOE,
            ),
            get_parallel().override(
                moe_ep_size=1,
                moe_ep_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                tp_size=1,
                tp_rank=0,
            ),
        ):
            experts = fused_moe_layer_module.FusedMoE(
                num_experts=2,
                hidden_size=4,
                intermediate_size=8,
                layer_id=0,
                quant_method=method,
            )

        experts.w13_weight = torch.nn.Parameter(
            torch.zeros(0, dtype=torch.uint8), requires_grad=False
        )
        return experts

    def _make_nvfp4_mega_fixture(self):
        self.deep_gemm.mega_moe_pre_dispatch = MagicMock()
        self.deep_gemm.fp8_fp4_mega_moe = MagicMock()
        buf = SimpleNamespace(
            group=SimpleNamespace(size=lambda: 1),
            num_experts=4,
            num_max_tokens_per_rank=64,
            num_topk=2,
            mma_type="nvfp4xnvfp4",
            x=None,
            x_sf=None,
            x_scales=None,
            topk_idx=None,
            topk_weights=None,
        )
        experts = SimpleNamespace(
            num_experts=4,
            _mega_moe_nvfp4=True,
            _mega_moe_w4a4=False,
            _mega_moe_trtllm_layout=False,
            mega_l1_weights=(None, None),
            mega_l2_weights=(None, None),
            mega_l1_alphas=None,
            mega_l2_alphas=None,
            mega_l2_act_scales=None,
        )
        return buf, experts

    def test_run_mega_routed_experts_combine_epilogue_and_zero_tokens(self):
        buf, experts = self._make_nvfp4_mega_fixture()
        epilogue_mxfp8 = SimpleNamespace(
            y_sf=torch.zeros((1, 1, 32, 4), dtype=torch.int32)
        )
        epilogue_bf16 = SimpleNamespace(y_sf=None)
        with (
            patch.dict(sys.modules, {"deep_gemm": self.deep_gemm}),
            patch.object(mega_moe, "_device_sm", 100),
            patch.object(mega_moe, "_mega_moe_global_tokens_hint", return_value=None),
        ):
            y = mega_moe.run_mega_routed_experts(
                experts,
                torch.zeros((4, 128), dtype=torch.bfloat16),
                torch.zeros((4, 2), dtype=torch.int32),
                torch.ones((4, 2), dtype=torch.float32),
                hidden_size=128,
                intermediate_size=256,
                top_k=2,
                num_tokens=4,
                buf=buf,
                combine_epilogue=epilogue_mxfp8,
            )
            self.assertEqual((y.shape, y.dtype), ((4, 128), torch.float8_e4m3fn))
            self.assertIs(
                self.deep_gemm.fp8_fp4_mega_moe.call_args.kwargs.get(
                    "combine_epilogue"
                ),
                epilogue_mxfp8,
            )

            y_bf16 = mega_moe.run_mega_routed_experts(
                experts,
                torch.zeros((4, 128), dtype=torch.bfloat16),
                torch.zeros((4, 2), dtype=torch.int32),
                torch.ones((4, 2), dtype=torch.float32),
                hidden_size=128,
                intermediate_size=256,
                top_k=2,
                num_tokens=4,
                buf=buf,
                combine_epilogue=epilogue_bf16,
            )
            self.assertEqual((y_bf16.shape, y_bf16.dtype), ((4, 128), torch.bfloat16))

            y_empty = mega_moe.run_mega_routed_experts(
                experts,
                torch.zeros((0, 128), dtype=torch.bfloat16),
                None,
                None,
                hidden_size=128,
                intermediate_size=256,
                top_k=2,
                num_tokens=0,
                buf=buf,
                combine_epilogue=epilogue_mxfp8,
            )
            self.assertEqual((y_empty.shape, y_empty.dtype), ((0, 128), torch.bfloat16))
            self.assertNotIn(
                "combine_epilogue", self.deep_gemm.fp8_fp4_mega_moe.call_args.kwargs
            )

    def test_mega_moe_uses_fp8_combine_env_parsing(self):
        for val, expected in (("0", False), ("", False), ("1", True)):
            mega_moe.mega_moe_uses_fp8_combine.cache_clear()
            with patch.dict("os.environ", {"DG_USE_FP8_COMBINE": val}):
                self.assertEqual(mega_moe.mega_moe_uses_fp8_combine(), expected)
        mega_moe.mega_moe_uses_fp8_combine.cache_clear()

    def _get_test_buffer(self, group):
        with patch.dict(sys.modules, {"deep_gemm": self.deep_gemm}):
            return mega_moe._get_mega_moe_symm_buffer(
                group,
                num_experts=8,
                num_max_tokens_per_rank=64,
                num_topk=2,
                hidden=128,
                intermediate_hidden=256,
                mma_type="fp8xfp4",
            )


if __name__ == "__main__":
    unittest.main()

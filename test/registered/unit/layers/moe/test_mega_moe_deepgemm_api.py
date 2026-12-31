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
from sglang.srt.layers.moe import mega_moe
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
    get_resources,
    reserve_side_stream_sms,
    reset_context,
    restore_context,
    snapshot_context,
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
        mega_moe._MEGA_MOE_SYMM_BUFFER.clear()
        super().tearDown()

    def test_mma_type_follows_layer_w4a4_mode(self):
        experts = SimpleNamespace(
            _mega_moe_nvfp4=False,
            _mega_moe_w4a4=False,
            w13_weight=torch.empty(0, dtype=torch.uint8),
        )
        self.assertEqual(mega_moe._mega_moe_mma_type(experts), "fp8xfp4")
        experts._mega_moe_w4a4 = True
        self.assertEqual(mega_moe._mega_moe_mma_type(experts), "mxf4xmxf4")

    def test_mma_type_ignores_platform_specific_override(self):
        experts = SimpleNamespace(
            _mega_moe_nvfp4=False,
            _mega_moe_w4a4=False,
            _mega_moe_mma_type="mxf4xmxf4",
            w13_weight=torch.empty(0, dtype=torch.uint8),
        )
        self.assertEqual(mega_moe._mega_moe_mma_type(experts), "fp8xfp4")
        experts._mega_moe_mma_type = "fp8xmxfp4"
        self.assertEqual(mega_moe._mega_moe_mma_type(experts), "fp8xfp4")

    def test_target_num_sms_preserves_outer_budget(self):
        for current, maximum, expected in ((131, 130, 130), (129, 130, 128)):
            with self.subTest(current=current, maximum=maximum):
                self.max_num_sms.return_value = maximum
                self.assertEqual(mega_moe._mega_moe_target_num_sms(current), expected)
        self.max_num_sms.return_value = None
        self.assertEqual(mega_moe._mega_moe_target_num_sms(131), 131)

    def test_buffer_collection_keeps_generic_allocation_entry(self):
        buffer = object()
        allocator = SimpleNamespace(
            allocate_mega_moe_buffer=MagicMock(return_value=buffer)
        )
        empty_allocator = SimpleNamespace(
            allocate_mega_moe_buffer=MagicMock(return_value=None)
        )
        model = SimpleNamespace(modules=lambda: (allocator, empty_allocator, allocator))
        self.assertEqual(
            mega_moe._collect_mega_moe_buffers(model), {id(buffer): buffer}
        )
        self.assertEqual(allocator.allocate_mega_moe_buffer.call_count, 2)
        empty_allocator.allocate_mega_moe_buffer.assert_called_once_with()

    def test_shape_check_uses_pinned_fp8_fp4_alignment(self):
        # Packed SF groups need 128 elements, not a 16-byte token SF row.
        mega_moe.check_mega_moe_shapes(2048, 768, "fp8xfp4")
        mega_moe.check_mega_moe_shapes(5120, 2304, "fp8xfp4")
        mega_moe.check_mega_moe_shapes(512, 128, "fp8xfp4")
        with self.assertRaisesRegex(ValueError, "intermediate_size.*multiple of 128"):
            mega_moe.check_mega_moe_shapes(2048, 736, "fp8xfp4")
        with self.assertRaisesRegex(ValueError, "hidden_size.*multiple of 512"):
            mega_moe.check_mega_moe_shapes(2016, 768, "fp8xfp4")
        with self.assertRaisesRegex(ValueError, "hidden_size.*multiple of 512"):
            mega_moe.check_mega_moe_shapes(256, 128, "fp8xfp4")
        mega_moe.check_mega_moe_shapes(4096, 1536, "fp8xfp4")
        mega_moe.check_mega_moe_shapes(4096, 1024, "mxf4xmxf4")
        # 768 is a multiple of 256, so the NVFP4 (g16) rule accepts it.
        mega_moe.check_mega_moe_shapes(2048, 768, "nvfp4xnvfp4")
        with self.assertRaisesRegex(ValueError, "intermediate_size.*multiple of 256"):
            mega_moe.check_mega_moe_shapes(2048, 384, "nvfp4xnvfp4")

    def test_shape_check_preserves_relu2_contract(self):
        mega_moe.check_mega_moe_shapes(512, 256, "fp8xfp8", relu2=True)
        with self.assertRaisesRegex(ValueError, "intermediate_size.*multiple of 256"):
            mega_moe.check_mega_moe_shapes(512, 128, "fp8xfp8", relu2=True)

    def test_shape_check_mxf4_takes_intermediate_multiples_of_128(self):
        # The MXFP4 intermediate SFs are MN-major like fp8xfp4's, so DeepSeek-V4.1-Flash's
        # 2304 (not a multiple of 512) is accepted; the input SF rows still need hidden % 512.
        mega_moe.check_mega_moe_shapes(5120, 2304, "mxf4xmxf4")
        mega_moe.check_mega_moe_shapes(512, 128, "mxf4xmxf4")
        with self.assertRaisesRegex(ValueError, "intermediate_size.*multiple of 128"):
            mega_moe.check_mega_moe_shapes(5120, 2240, "mxf4xmxf4")
        with self.assertRaisesRegex(ValueError, "hidden_size.*multiple of 512"):
            mega_moe.check_mega_moe_shapes(4864, 2304, "mxf4xmxf4")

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
        saved = snapshot_context()
        reset_context()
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
            restore_context(saved)
            self._max_num_sms_patcher.start()

    def test_configure_num_sms_subtracts_side_stream_reservations(self):
        deep_gemm = self.deep_gemm
        deep_gemm.set_num_sms(148)
        self._max_num_sms_patcher.stop()
        saved = snapshot_context()
        env_field = mega_moe.envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS
        props = SimpleNamespace(multi_processor_count=148)
        try:
            with (
                patch.object(mega_moe, "_device_sm", 100),
                patch.object(mega_moe, "is_sm100_supported", return_value=False),
                patch.object(torch.cuda, "get_device_properties", return_value=props),
            ):
                # 1) Buffer allocation uses the full SM budget without freezing
                # the registry and reuses the same buffer after registration.
                reset_context()
                mega_moe._mega_moe_max_num_sms.cache_clear()
                deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
                    return_value=object()
                )
                group = object()
                with patch.object(env_field, "get", return_value=2):
                    buf1 = self._get_test_buffer(group)
                    self.assertIsNone(get_resources().side_stream_sm_total)
                    self.assertEqual(
                        deep_gemm.set_num_sms.call_args_list[-2:],
                        [call(146), call(148)],
                    )

                    reserve_side_stream_sms("l2_transfer", 8)
                    with mega_moe._configure_mega_moe_deep_gemm_num_sms(deep_gemm):
                        self.assertEqual(deep_gemm.get_num_sms(), 138)
                    self.assertEqual(deep_gemm.get_num_sms(), 148)
                    self.assertEqual(get_resources().side_stream_sm_total, 8)
                    with self.assertRaises(RuntimeError):
                        reserve_side_stream_sms("too_late", 4)

                    buf2 = self._get_test_buffer(group)
                    self.assertIs(buf1, buf2)
                    self.assertEqual(
                        deep_gemm.get_symm_buffer_for_mega_moe.call_count, 1
                    )

                # 2) Additive env margin, single-stream reservation, and floor.
                for env_margin, side_sms, min_res, expected_sms in (
                    (2, 0, 0, 146),
                    (2, 4, 0, 142),
                    (2, 8, 0, 138),
                    (0, 8, 0, 140),
                    (4, 8, 0, 136),
                    (-2, 4, 0, 144),
                    (2, 8, 16, 132),
                ):
                    with (
                        self.subTest(
                            env_margin=env_margin,
                            side_sms=side_sms,
                            min_res=min_res,
                        ),
                        patch.object(env_field, "get", return_value=env_margin),
                    ):
                        reset_context()
                        mega_moe._mega_moe_max_num_sms.cache_clear()
                        if side_sms:
                            reserve_side_stream_sms("io", side_sms)
                        with mega_moe._configure_mega_moe_deep_gemm_num_sms(
                            deep_gemm, min_reserved_num_sms=min_res
                        ):
                            self.assertEqual(deep_gemm.get_num_sms(), expected_sms)
                        self.assertEqual(deep_gemm.get_num_sms(), 148)

                # 3) Repeated eager-forward calls hit the LRU cache and query
                # the budget once per launch without re-summing the registry.
                reset_context()
                mega_moe._mega_moe_max_num_sms.cache_clear()
                reserve_side_stream_sms("io", 4)
                with (
                    patch.object(env_field, "get", return_value=2) as mock_get,
                    patch.object(
                        torch.cuda, "get_device_properties", return_value=props
                    ) as mock_props,
                    patch.object(
                        mega_moe,
                        "_mega_moe_max_num_sms",
                        wraps=mega_moe._mega_moe_max_num_sms,
                    ) as mock_max_sms,
                ):
                    for _ in range(10):
                        with mega_moe._configure_mega_moe_deep_gemm_num_sms(deep_gemm):
                            self.assertEqual(deep_gemm.get_num_sms(), 142)
                    self.assertEqual(mock_get.call_count, 1)
                    self.assertEqual(mock_props.call_count, 1)
                    self.assertEqual(mock_max_sms.call_count, 10)

                # 4) Ergo buffer allocation also avoids freezing the registry.
                from sglang.srt.layers.moe import ergo_mega_moe

                reset_context()
                mega_moe._mega_moe_max_num_sms.cache_clear()
                fake_symm_buf = SimpleNamespace(
                    num_max_tokens_per_rank=1920,
                    buffer=SimpleNamespace(nbytes=1 << 20),
                )
                fake_ergo_module = SimpleNamespace(
                    experts=SimpleNamespace(
                        num_experts=64,
                        top_k=4,
                        hidden_size=4096,
                        intermediate_size_per_partition=1024,
                        w13_weight=SimpleNamespace(dtype=torch.uint8),
                        _mega_moe_nvfp4=False,
                        _mega_moe_w4a4=False,
                    )
                )
                fake_mega_mod = ModuleType("deep_gemm.mega")
                fake_mega_mod.SymmBuffer = MagicMock(return_value=fake_symm_buf)
                with (
                    patch.object(env_field, "get", return_value=2),
                    patch.dict(
                        sys.modules,
                        {"deep_gemm": deep_gemm, "deep_gemm.mega": fake_mega_mod},
                    ),
                    patch.object(
                        ergo_mega_moe,
                        "_ep_group",
                        return_value=SimpleNamespace(size=lambda: 1, rank=lambda: 0),
                    ),
                    patch.object(
                        torch.cuda, "is_current_stream_capturing", return_value=False
                    ),
                    patch.object(ergo_mega_moe, "_destroy_mega_moe_localizer"),
                    patch.object(ergo_mega_moe, "_warm_up_kernels"),
                ):
                    ergo_mega_moe.get_ergo_mega_moe_buffer(fake_ergo_module)
                    self.assertIsNone(get_resources().side_stream_sm_total)

            # 5) SM90 returns None and leaves the side-stream registry unfrozen.
            reset_context()
            mega_moe._mega_moe_max_num_sms.cache_clear()
            reserve_side_stream_sms("io", 8)
            with patch.object(mega_moe, "_device_sm", 90):
                self.assertIsNone(mega_moe._mega_moe_max_num_sms())
                self.assertIsNone(get_resources().side_stream_sm_total)
        finally:
            mega_moe._mega_moe_max_num_sms.cache_clear()
            restore_context(saved)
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
                return_value=SimpleNamespace(
                    quant_config={}, set_quant_config=MagicMock()
                ),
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

    def test_sm103_tuning_expected_m_tile_boundaries_and_simt_pull(self):
        import os

        def make_buf(
            world: int, num_experts: int, num_topk: int, mma_type: str = "fp8xfp4"
        ):
            return SimpleNamespace(
                group=SimpleNamespace(size=lambda: world),
                num_experts=num_experts,
                num_max_tokens_per_rank=1024,
                num_topk=num_topk,
                mma_type=mma_type,
                x=torch.empty((1024, 5120), dtype=torch.float8_e4m3fn),
                x_sf=torch.empty((1024, 40), dtype=torch.int32),
                topk_idx=torch.empty((1024, num_topk), dtype=torch.int32),
                topk_weights=torch.empty((1024, num_topk), dtype=torch.float32),
                shared_l1_acts_sf=torch.empty((1024, 40), dtype=torch.int32),
            )

        # (world, num_experts, top_k, num_tokens, global_num_tokens, expected_tiles, mock_bm, expected_simt)
        cases = [
            # DEP4 target (E=384, k=6): M=288 (exp=18) -> default BM=64 + SIMT=1
            (4, 384, 6, 288, None, None, 64, "1"),
            # DEP4 target just below lower bound exp=23.0 (M=368) -> stays default BM=64
            (4, 384, 6, 368, None, None, 64, "1"),
            # DEP4 target lower boundary exp=24.0 (M=384) -> inclusive [24.0, 56.5] -> BM=96 + SIMT=1
            (4, 384, 6, 384, None, "2,96,16,16,128,2", 96, "1"),
            # DEP32 c1200 bs=8 (E=384, k=6, M=48, exp=24.0) -> BM=96 + SIMT=1
            (32, 384, 6, 48, None, "2,96,16,16,128,2", 96, "1"),
            # DEP4 target M=768 (exp=48.0) -> BM=96 + SIMT=1
            (4, 384, 6, 768, None, "2,96,16,16,128,2", 96, "1"),
            # DEP4 target M=960 (exp=60.0) -> default BM=128 + SIMT=1
            (4, 384, 6, 960, None, None, 128, "1"),
            # DEP4 draft (E=128, k=3): M=288 (exp=27.0) -> BM=96 + SIMT=1
            (4, 128, 3, 288, None, "2,96,16,16,128,2", 96, "1"),
            # DEP16 (E=384, k=6): M=192 (exp=48.0) -> BM=96 + SIMT=1
            (16, 384, 6, 192, None, "2,96,16,16,128,2", 96, "1"),
            # DEP16 M=768 (exp=192.0) -> default BM=240, SIMT not set
            (16, 384, 6, 768, None, None, 240, None),
            # DEP32 (E=384, k=6): M=96 (exp=48.0) -> BM=96 + SIMT=1
            (32, 384, 6, 96, None, "2,96,16,16,128,2", 96, "1"),
            # Collective global_num_tokens on idle rank (num_tokens=0, global=3072 -> exp=48)
            (4, 384, 6, 0, 3072, "2,96,16,16,128,2", 96, "1"),
        ]

        experts = SimpleNamespace(
            _mega_moe_nvfp4=False,
            _mega_moe_w4a4=False,
            w13_weight=torch.empty((1,), dtype=torch.int8),
            mega_l1_weights=(torch.empty(1), torch.empty(1)),
            mega_l2_weights=(torch.empty(1), torch.empty(1)),
        )

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("DG_MEGA_MOE_TILES", "DG_MEGA_MOE_SIMT_PULL")
        }
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(sys.modules, {"deep_gemm": self.deep_gemm}),
            patch.object(mega_moe, "_device_sm", 103),
            patch.object(
                mega_moe.envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_SM103_TUNING,
                "get",
                return_value=True,
            ),
            patch.object(mega_moe, "mega_moe_pre_dispatch", MagicMock()),
        ):
            for (
                world,
                num_e,
                topk,
                num_tok,
                global_tok,
                exp_tiles,
                mock_bm,
                exp_simt,
            ) in cases:
                buf = make_buf(world, num_e, topk)
                seen_bm_tiles = []
                seen_call_env = []

                def fake_get_bm(**kwargs):
                    seen_bm_tiles.append(os.environ.get("DG_MEGA_MOE_TILES"))
                    return mock_bm

                def fake_mega_moe(*args, **kwargs):
                    seen_call_env.append(
                        (
                            os.environ.get("DG_MEGA_MOE_TILES"),
                            os.environ.get("DG_MEGA_MOE_SIMT_PULL"),
                        )
                    )

                self.deep_gemm.get_block_m_for_mega_moe = MagicMock(
                    side_effect=fake_get_bm
                )
                self.deep_gemm.fp8_fp4_mega_moe = MagicMock(side_effect=fake_mega_moe)

                with patch.object(
                    mega_moe, "_mega_moe_global_tokens_hint", return_value=global_tok
                ):
                    mega_moe.run_mega_routed_experts(
                        experts,
                        torch.zeros((num_tok, 5120), dtype=torch.bfloat16),
                        torch.zeros((num_tok, topk), dtype=torch.int32)
                        if num_tok > 0
                        else None,
                        torch.ones((num_tok, topk), dtype=torch.float32)
                        if num_tok > 0
                        else None,
                        hidden_size=5120,
                        intermediate_size=2304,
                        top_k=topk,
                        num_tokens=num_tok,
                        num_shared_experts=1,
                        shared_l1_weights=(torch.empty(1), torch.empty(1)),
                        shared_l2_weights=(torch.empty(1), torch.empty(1)),
                        buf=buf,
                    )

                self.assertEqual(seen_bm_tiles, [exp_tiles])
                self.assertEqual(seen_call_env, [(exp_tiles, exp_simt)])
                self.assertNotIn("DG_MEGA_MOE_TILES", os.environ)
                self.assertNotIn("DG_MEGA_MOE_SIMT_PULL", os.environ)

    def test_sm103_tuning_respects_overrides_guards_and_exception_cleanup(self):
        import os

        buf = SimpleNamespace(
            group=SimpleNamespace(size=lambda: 4),
            num_experts=384,
            num_max_tokens_per_rank=1024,
            num_topk=6,
            mma_type="fp8xfp4",
        )
        # Explicit user env vars always win.
        with (
            patch.dict(
                os.environ,
                {
                    "DG_MEGA_MOE_TILES": "2,128,32,32,128,2",
                    "DG_MEGA_MOE_SIMT_PULL": "0",
                },
                clear=False,
            ),
            patch.object(mega_moe, "_device_sm", 103),
            patch.object(
                mega_moe.envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_SM103_TUNING,
                "get",
                return_value=True,
            ),
        ):
            with (
                mega_moe._mega_moe_sm103_tiles_scope(buf, 768, None),
                mega_moe._mega_moe_sm103_simt_pull_scope(buf, 5120, 96),
            ):
                self.assertEqual(
                    os.environ.get("DG_MEGA_MOE_TILES"), "2,128,32,32,128,2"
                )
                self.assertEqual(os.environ.get("DG_MEGA_MOE_SIMT_PULL"), "0")

        # Non-SM103, disabled env var, non-fp8xfp4, and invalid hidden stay untouched.
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("DG_MEGA_MOE_TILES", "DG_MEGA_MOE_SIMT_PULL")
        }
        with patch.dict(os.environ, clean_env, clear=True):
            with patch.object(mega_moe, "_device_sm", 100):
                with (
                    mega_moe._mega_moe_sm103_tiles_scope(buf, 768, None),
                    mega_moe._mega_moe_sm103_simt_pull_scope(buf, 5120, 96),
                ):
                    self.assertNotIn("DG_MEGA_MOE_TILES", os.environ)
                    self.assertNotIn("DG_MEGA_MOE_SIMT_PULL", os.environ)

            with (
                patch.object(mega_moe, "_device_sm", 103),
                patch.object(
                    mega_moe.envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_SM103_TUNING,
                    "get",
                    return_value=False,
                ),
            ):
                with (
                    mega_moe._mega_moe_sm103_tiles_scope(buf, 768, None),
                    mega_moe._mega_moe_sm103_simt_pull_scope(buf, 5120, 96),
                ):
                    self.assertNotIn("DG_MEGA_MOE_TILES", os.environ)
                    self.assertNotIn("DG_MEGA_MOE_SIMT_PULL", os.environ)

            nvfp4_buf = SimpleNamespace(
                group=SimpleNamespace(size=lambda: 4),
                num_experts=384,
                num_max_tokens_per_rank=1024,
                num_topk=6,
                mma_type="nvfp4xnvfp4",
            )
            with (
                patch.object(mega_moe, "_device_sm", 103),
                patch.object(
                    mega_moe.envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_SM103_TUNING,
                    "get",
                    return_value=True,
                ),
            ):
                with (
                    mega_moe._mega_moe_sm103_tiles_scope(nvfp4_buf, 768, None),
                    mega_moe._mega_moe_sm103_simt_pull_scope(nvfp4_buf, 5120, 96),
                ):
                    self.assertNotIn("DG_MEGA_MOE_TILES", os.environ)
                    self.assertNotIn("DG_MEGA_MOE_SIMT_PULL", os.environ)

                # Invalid hidden size (>8192 or not %512) skips SIMT pull.
                with mega_moe._mega_moe_sm103_simt_pull_scope(buf, 128, 64):
                    self.assertNotIn("DG_MEGA_MOE_SIMT_PULL", os.environ)
                with mega_moe._mega_moe_sm103_simt_pull_scope(buf, 8704, 64):
                    self.assertNotIn("DG_MEGA_MOE_SIMT_PULL", os.environ)

                # Exception restores os.environ cleanly.
                with self.assertRaises(RuntimeError):
                    with (
                        mega_moe._mega_moe_sm103_tiles_scope(buf, 768, None),
                        mega_moe._mega_moe_sm103_simt_pull_scope(buf, 5120, 96),
                    ):
                        self.assertEqual(
                            os.environ.get("DG_MEGA_MOE_TILES"), "2,96,16,16,128,2"
                        )
                        self.assertEqual(os.environ.get("DG_MEGA_MOE_SIMT_PULL"), "1")
                        raise RuntimeError("boom")
                self.assertNotIn("DG_MEGA_MOE_TILES", os.environ)
                self.assertNotIn("DG_MEGA_MOE_SIMT_PULL", os.environ)

    def test_mega_moe_auto_size_decode_buffer(self):
        import os

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in (
                "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK",
                "SGLANG_OPT_DEEPGEMM_MEGA_MOE_AUTO_SIZE_DECODE_BUFFER",
            )
        }

        def eval_cap(
            *,
            sm: int = 103,
            mode: str = "decode",
            max_running_requests=2432,
            dp_size: int = 32,
            attn_tp_size: int = 1,
            attn_cp_size: int = 1,
            spec_alg="EAGLE",
            draft_tokens: int = 6,
            eagle_topk: int = 1,
            auto_size: bool = True,
            explicit_cap=None,
        ) -> int:
            env = dict(clean_env)
            if not auto_size:
                env["SGLANG_OPT_DEEPGEMM_MEGA_MOE_AUTO_SIZE_DECODE_BUFFER"] = "0"
            if explicit_cap is not None:
                env["SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK"] = str(
                    explicit_cap
                )
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(mega_moe, "_device_sm", sm),
                patch.object(mega_moe, "_mega_moe_token_alignment", return_value=1920),
                patch.object(
                    mega_moe,
                    "get_disagg",
                    return_value=SimpleNamespace(disaggregation_mode=mode),
                ),
                patch.object(
                    mega_moe,
                    "get_schedule",
                    return_value=SimpleNamespace(
                        max_running_requests=max_running_requests
                    ),
                ),
                patch.object(
                    mega_moe,
                    "get_parallel",
                    return_value=SimpleNamespace(
                        attn_dp_size=dp_size,
                        attn_tp_size=attn_tp_size,
                        attn_cp_size=attn_cp_size,
                    ),
                ),
                patch.object(
                    mega_moe,
                    "get_spec",
                    return_value=SimpleNamespace(
                        speculative_algorithm=spec_alg,
                        speculative_num_draft_tokens=draft_tokens,
                        speculative_eagle_topk=eagle_topk,
                    ),
                ),
            ):
                return mega_moe.mega_moe_num_max_tokens_per_rank()

        # DEP32 decode with 76 reqs/rank * 6 draft tokens = 456 -> aligned 1920.
        self.assertEqual(eval_cap(), 1920)
        # Larger DEP32 decode (384 reqs/rank * 6 = 2304) -> aligned 3840.
        self.assertEqual(eval_cap(max_running_requests=12288), 3840)
        # Huge decode stays capped at default 8192.
        self.assertEqual(eval_cap(max_running_requests=65536), 8192)
        # Explicit env var always wins over auto-sizing.
        self.assertEqual(eval_cap(explicit_cap=2048), 2048)
        self.assertEqual(eval_cap(explicit_cap=16384), 16384)
        # Rollback toggle restores default 8192.
        self.assertEqual(eval_cap(auto_size=False), 8192)
        # Guards: non-decode, unbounded requests, CP, hybrid DP*TP, and SM90 keep 8192.
        self.assertEqual(eval_cap(mode="prefill"), 8192)
        self.assertEqual(eval_cap(mode="null"), 8192)
        self.assertEqual(eval_cap(max_running_requests=None), 8192)
        self.assertEqual(eval_cap(attn_cp_size=2), 8192)
        self.assertEqual(eval_cap(dp_size=4, attn_tp_size=2), 8192)
        self.assertEqual(eval_cap(sm=90), 8192)
        # Unpublished RuntimeContext (ValueError) falls back cleanly to default 8192.
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.object(mega_moe, "_device_sm", 103),
            patch.object(
                mega_moe,
                "get_disagg",
                side_effect=ValueError("config namespace 'disagg' not published"),
            ),
        ):
            self.assertEqual(mega_moe.mega_moe_num_max_tokens_per_rank(), 8192)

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

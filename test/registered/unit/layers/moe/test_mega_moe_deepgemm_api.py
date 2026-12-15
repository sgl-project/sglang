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

    def test_buffer_allocation_failure_restores_sm_budget(self):
        deep_gemm = self.deep_gemm
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=RuntimeError("allocation failed")
        )

        with self.assertRaisesRegex(RuntimeError, "allocation failed"):
            self._get_test_buffer(object())

        self.assertEqual(deep_gemm.get_num_sms(), 132)
        self.assertEqual(deep_gemm.set_num_sms.call_args_list, [call(130), call(132)])
        self.assertEqual(mega_moe._MEGA_MOE_SYMM_BUFFER, {})

    def test_minimax_m3_reserves_shared_sms_on_idle_ranks_in_decode_graphs(self):
        """Every EP rank must pass the same SM budget to the collective MegaMoE
        kernel, an idle rank included; breakable prefill graphs reserve none."""
        from sglang.srt.models import minimax_m3

        moe = SimpleNamespace(
            alt_stream=object(),
            shared_experts=object(),
            experts=SimpleNamespace(_minimax_activation="silu"),
            config=SimpleNamespace(
                hidden_size=4,
                intermediate_size=8,
                num_experts_per_tok=2,
                swiglu_limit=None,
            ),
            trtllm_decode_with_mega_moe=False,
            _add_shared=lambda output, shared, fork_shared: output,
        )
        for capture, breakable, reserved in (
            (True, False, minimax_m3._SHARED_OVERLAP_RESERVED_SMS),
            (True, True, 0),
            (False, False, 0),
        ):
            run_experts = MagicMock(return_value=torch.empty((0, 4)))
            with (
                patch.object(mega_moe, "is_mega_moe_experts_ready", return_value=True),
                patch.object(mega_moe, "run_mega_routed_experts", run_experts),
                patch.object(minimax_m3, "get_is_capture_mode", return_value=capture),
                patch.object(
                    minimax_m3, "is_in_breakable_cuda_graph", return_value=breakable
                ),
            ):
                minimax_m3.MiniMaxM3MoE.forward_mega_moe(
                    moe, torch.empty((0, 4)), SimpleNamespace()
                )
            self.assertEqual(
                run_experts.call_args.kwargs["min_reserved_num_sms"], reserved
            )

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

    def test_configure_num_sms_reserves_sms_for_concurrent_io(self):
        deep_gemm = self.deep_gemm
        deep_gemm.set_num_sms(148)
        self._max_num_sms_patcher.stop()
        mega_moe.configure_mega_moe_hisparse_prefetch(False)
        env_field = mega_moe.envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS
        try:
            with (
                patch.object(mega_moe, "_device_sm", 100),
                patch.object(env_field, "is_set", return_value=False),
                patch.object(env_field, "get", return_value=2),
                patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=SimpleNamespace(multi_processor_count=148),
                ),
            ):
                cases = [
                    # Plain serving keeps the legacy 2-SM margin.
                    ({}, False, 146),
                    # HiCache direct backend uses DMA copy engines, not SMs.
                    (
                        {
                            "enable_hierarchical_cache": True,
                            "hicache_io_backend": "direct",
                        },
                        False,
                        146,
                    ),
                    # HiCache kernel backend (4-CTA TMA load + backup) reserves 8 SMs,
                    # including on PD prefill.
                    (
                        {
                            "enable_hierarchical_cache": True,
                            "hicache_io_backend": "kernel",
                        },
                        False,
                        140,
                    ),
                    (
                        {
                            "enable_hierarchical_cache": True,
                            "hicache_io_backend": "kernel",
                            "disaggregation_mode": "prefill",
                        },
                        False,
                        140,
                    ),
                    # PD decode async KV offload without hierarchical cache runs one
                    # unfenced D2H stream on HiCacheController -> 4 SMs for kernel IO,
                    # 2-SM margin for direct DMA.
                    (
                        {
                            "disaggregation_mode": "decode",
                            "disaggregation_decode_enable_offload_kvcache": True,
                            "hicache_io_backend": "kernel",
                        },
                        False,
                        144,
                    ),
                    (
                        {
                            "disaggregation_mode": "decode",
                            "disaggregation_decode_enable_offload_kvcache": True,
                            "hicache_io_backend": "direct",
                        },
                        False,
                        146,
                    ),
                    # DeepSeek-V4 / non-shared-index PD decode HiSparse: no prefetch,
                    # direct-to-host skips staging, ModelRunner waits for backup ->
                    # keep the legacy 2-SM margin.
                    (
                        {
                            "enable_hisparse": True,
                            "disaggregation_mode": "decode",
                            "hicache_io_backend": "direct",
                        },
                        False,
                        146,
                    ),
                    # PD prefill HiSparse skips both staging and decode/verify
                    # swap-in prefetch, keeping the 2-SM margin even with shared
                    # indices unless runtime PD role switching is enabled.
                    (
                        {
                            "enable_hisparse": True,
                            "disaggregation_mode": "prefill",
                        },
                        False,
                        146,
                    ),
                    (
                        {
                            "enable_hisparse": True,
                            "disaggregation_mode": "prefill",
                        },
                        True,
                        146,
                    ),
                    # Defensive policy for hypothetical MegaMoE + PD role switch:
                    # keep the 4-SM shared-index prefetch reservation across a flip.
                    (
                        {
                            "enable_hisparse": True,
                            "disaggregation_mode": "prefill",
                            "enable_pd_role_switch": True,
                        },
                        True,
                        144,
                    ),
                    # Shared-index PD decode HiSparse overlaps 4-CTA prefetch_stream -> 4 SMs.
                    (
                        {
                            "enable_hisparse": True,
                            "disaggregation_mode": "decode",
                        },
                        True,
                        144,
                    ),
                    # Non-PD HiSparse without shared-index prefetch overlaps 4-CTA
                    # write_staging_stream -> 4 SMs.
                    (
                        {
                            "enable_hisparse": True,
                            "disaggregation_mode": "null",
                        },
                        False,
                        144,
                    ),
                    # Non-PD HiSparse with shared-index prefetch overlaps both
                    # prefetch_stream and write_staging_stream -> 8 SMs.
                    (
                        {
                            "enable_hisparse": True,
                            "disaggregation_mode": "null",
                        },
                        True,
                        140,
                    ),
                ]
                for overrides, has_prefetch, expected_sms in cases:
                    with (
                        self.subTest(overrides=overrides, has_prefetch=has_prefetch),
                        get_context().override_server_args(
                            model_path="dummy", **overrides
                        ),
                    ):
                        mega_moe.configure_mega_moe_hisparse_prefetch(has_prefetch)
                        with mega_moe._configure_mega_moe_deep_gemm_num_sms(deep_gemm):
                            self.assertEqual(deep_gemm.get_num_sms(), expected_sms)
                        self.assertEqual(deep_gemm.get_num_sms(), 148)

                # Explicit caller min_reserved_num_sms still raises the reservation above 8.
                with get_context().override_server_args(
                    model_path="dummy",
                    enable_hierarchical_cache=True,
                    hicache_io_backend="kernel",
                ):
                    mega_moe.configure_mega_moe_hisparse_prefetch(False)
                    with mega_moe._configure_mega_moe_deep_gemm_num_sms(
                        deep_gemm, min_reserved_num_sms=16
                    ):
                        self.assertEqual(deep_gemm.get_num_sms(), 132)

            # Cached resolution: repeated eager-forward calls do not re-read env
            # or RuntimeContext memory config once resolved for a serving config.
            with (
                get_context().override_server_args(model_path="dummy"),
                patch.object(mega_moe, "_device_sm", 100),
                patch.object(env_field, "is_set", return_value=False) as mock_is_set,
                patch.object(env_field, "get", return_value=2) as mock_get,
                patch.object(
                    mega_moe,
                    "get_memory",
                    wraps=mega_moe.get_memory,
                ) as mock_get_memory,
                patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=SimpleNamespace(multi_processor_count=148),
                ),
            ):
                mega_moe.configure_mega_moe_hisparse_prefetch(False)
                for _ in range(10):
                    with mega_moe._configure_mega_moe_deep_gemm_num_sms(deep_gemm):
                        self.assertEqual(deep_gemm.get_num_sms(), 146)
                self.assertEqual(mock_get.call_count, 1)
                self.assertEqual(mock_is_set.call_count, 1)
                self.assertEqual(mock_get_memory.call_count, 1)

            # allocate_mega_moe_buffers resolves target shared-index prefetch with
            # the HiSparse KV pool layer-count check and does not let a subsequent
            # draft worker clobber the target setting.
            from sglang.srt.configs.glm5_next import Glm5NextConfig
            from sglang.srt.model_executor.model_runner_components.layer_setup import (
                ModelLayerInfo,
            )

            def _make_model_config(
                hf_cfg,
                *,
                num_hidden_layers: int,
                num_attention_layers: int | None = None,
                is_hybrid_swa: bool = False,
                full_attention_layer_ids=None,
            ):
                hf_text_cfg = (
                    hf_cfg.get_text_config()
                    if hasattr(hf_cfg, "get_text_config")
                    else hf_cfg
                )
                return SimpleNamespace(
                    hf_config=hf_cfg,
                    hf_text_config=hf_text_cfg,
                    is_draft_model=False,
                    is_hybrid_swa=is_hybrid_swa,
                    full_attention_layer_ids=full_attention_layer_ids,
                    num_hidden_layers=num_hidden_layers,
                    num_attention_layers=(
                        num_hidden_layers
                        if num_attention_layers is None
                        else num_attention_layers
                    ),
                    linear_attn_registry_result=None,
                )

            def _plain_hf_cfg(**kwargs):
                cfg = SimpleNamespace(**kwargs)
                cfg.get_text_config = lambda: cfg
                return cfg

            dense_shared_index_mc = _make_model_config(
                _plain_hf_cfg(
                    architectures=["GlmMoeDsaForCausalLM"],
                    index_topk=2048,
                    index_topk_freq=2,
                    num_hidden_layers=4,
                ),
                num_hidden_layers=4,
            )
            dense_layer_info = ModelLayerInfo(
                start_layer=0, end_layer=4, num_effective_layers=4
            )
            glm5_next_mc = _make_model_config(
                Glm5NextConfig(
                    architectures=["Glm5NextForConditionalGeneration"],
                    num_hidden_layers=8,
                    index_topk=2048,
                    index_topk_freq=2,
                ),
                num_hidden_layers=8,
            )
            glm5_next_layer_info = ModelLayerInfo(
                start_layer=0, end_layer=8, num_effective_layers=8
            )
            longcat_mc = _make_model_config(
                _plain_hf_cfg(
                    architectures=["LongcatFlashForCausalLM"],
                    index_topk=2048,
                    index_topk_freq=2,
                    num_hidden_layers=4,
                ),
                num_hidden_layers=4,
                num_attention_layers=8,
            )
            longcat_layer_info = ModelLayerInfo(
                start_layer=0, end_layer=8, num_effective_layers=8
            )
            dsv4_mc = _make_model_config(
                _plain_hf_cfg(
                    architectures=["DeepseekV4ForCausalLM"],
                    index_topk=512,
                    num_hidden_layers=4,
                ),
                num_hidden_layers=4,
            )
            empty_model = torch.nn.Module()
            with (
                patch.object(mega_moe, "_device_sm", 100),
                patch.object(env_field, "is_set", return_value=False),
                patch.object(env_field, "get", return_value=2),
                patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=SimpleNamespace(multi_processor_count=148),
                ),
                patch.object(
                    mega_moe,
                    "get_moe_a2a_backend",
                    return_value=MoeA2ABackend.NONE,
                ),
                patch.object(
                    envs.SGLANG_DISABLE_HISPARSE_PREFETCH,
                    "get",
                    return_value=False,
                ),
                get_context().override_server_args(
                    model_path="dummy",
                    enable_hisparse=True,
                    disaggregation_mode="decode",
                ),
            ):
                # Dense DSA with shared indices: pattern len (4) == pool layer_num (4) -> 144.
                mega_moe.allocate_mega_moe_buffers(
                    empty_model,
                    model_config=dense_shared_index_mc,
                    layer_info=dense_layer_info,
                    is_draft_worker=False,
                )
                self.assertEqual(mega_moe._mega_moe_max_num_sms(), 144)
                # Draft worker without shared-index config must not reset target cap.
                mega_moe.allocate_mega_moe_buffers(
                    empty_model,
                    model_config=dsv4_mc,
                    layer_info=dense_layer_info,
                    is_draft_worker=True,
                )
                self.assertEqual(mega_moe._mega_moe_max_num_sms(), 144)
                # layer_info.num_effective_layers takes precedence over model_config
                # counts (e.g. looped models whose effective pool depth exceeds hidden layers).
                mega_moe.allocate_mega_moe_buffers(
                    empty_model,
                    model_config=dense_shared_index_mc,
                    layer_info=ModelLayerInfo(
                        start_layer=0, end_layer=4, num_effective_layers=8
                    ),
                    is_draft_worker=False,
                )
                self.assertEqual(mega_moe._mega_moe_max_num_sms(), 146)
                # Kill switch disables shared-index prefetch and restores the 2-SM margin.
                with patch.object(
                    envs.SGLANG_DISABLE_HISPARSE_PREFETCH,
                    "get",
                    return_value=True,
                ):
                    mega_moe.allocate_mega_moe_buffers(
                        empty_model,
                        model_config=dense_shared_index_mc,
                        layer_info=dense_layer_info,
                        is_draft_worker=False,
                    )
                    self.assertEqual(mega_moe._mega_moe_max_num_sms(), 146)
                # Hybrid GLM-5 Next: pattern covers all 8 hidden layers, but the
                # HiSparse pool holds only the 2 full-attention layers -> prefetch
                # is dropped and PD decode keeps the 2-SM margin (146).
                mega_moe.allocate_mega_moe_buffers(
                    empty_model,
                    model_config=glm5_next_mc,
                    layer_info=glm5_next_layer_info,
                    is_draft_worker=False,
                )
                self.assertEqual(mega_moe._mega_moe_max_num_sms(), 146)
                # Doubled-attention DSA (Longcat): pattern len (4) != pool layer_num (8) -> 146.
                mega_moe.allocate_mega_moe_buffers(
                    empty_model,
                    model_config=longcat_mc,
                    layer_info=longcat_layer_info,
                    is_draft_worker=False,
                )
                self.assertEqual(mega_moe._mega_moe_max_num_sms(), 146)
                # Target without shared-index prefetch (DeepSeek-V4 PD decode) -> 146.
                mega_moe.allocate_mega_moe_buffers(
                    empty_model,
                    model_config=dsv4_mc,
                    layer_info=dense_layer_info,
                    is_draft_worker=False,
                )
                self.assertEqual(mega_moe._mega_moe_max_num_sms(), 146)

            # Explicit SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS overrides auto-IO reservation.
            with (
                patch.object(mega_moe, "_device_sm", 100),
                patch.object(env_field, "is_set", return_value=True),
                patch.object(env_field, "get", return_value=0),
                patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=SimpleNamespace(multi_processor_count=148),
                ),
                get_context().override_server_args(
                    model_path="dummy",
                    enable_hierarchical_cache=True,
                    hicache_io_backend="kernel",
                    enable_hisparse=True,
                ),
            ):
                mega_moe.configure_mega_moe_hisparse_prefetch(True)
                with mega_moe._configure_mega_moe_deep_gemm_num_sms(deep_gemm):
                    self.assertEqual(deep_gemm.get_num_sms(), 148)
                # Explicit per-caller min_reserved_num_sms still applies.
                with mega_moe._configure_mega_moe_deep_gemm_num_sms(
                    deep_gemm, min_reserved_num_sms=16
                ):
                    self.assertEqual(deep_gemm.get_num_sms(), 132)

            # SM90 stays unaffected (returns None).
            with (
                patch.object(mega_moe, "_device_sm", 90),
                get_context().override_server_args(
                    model_path="dummy",
                    enable_hierarchical_cache=True,
                    hicache_io_backend="kernel",
                ),
            ):
                mega_moe.configure_mega_moe_hisparse_prefetch(False)
                self.assertIsNone(mega_moe._mega_moe_max_num_sms())
        finally:
            mega_moe.configure_mega_moe_hisparse_prefetch(False)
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

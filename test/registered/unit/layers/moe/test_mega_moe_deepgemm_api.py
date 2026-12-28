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

    def test_selector_uses_largest_sp_moe_shard(self):
        cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
        with (
            get_context().override_server_args(
                tp_size=16,
                attn_dp_size=2,
                ep_size=16,
                _model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=[])
                ),
            ),
            get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
            cap.override(1024),
            patch.multiple(
                mega_moe,
                _is_hip=False,
                is_mega_moe_experts_ready=lambda _: True,
            ),
        ):
            moe = SimpleNamespace(
                experts=SimpleNamespace(_mega_moe_sm90_mxfp4=False),
                moe_a2a_backend=MoeA2ABackend.MEGAMOE,
            )
            local = torch.empty((512, 1))
            for dp_rows, selected in (
                ([4096, 8192], True),
                ([4096, 8200], False),
                ([4096], False),
            ):
                with patch.object(
                    mega_moe, "get_dp_global_num_tokens", return_value=dp_rows
                ):
                    self.assertEqual(mega_moe.should_use_mega_moe(moe, local), selected)

            localized_moe = SimpleNamespace(
                experts=SimpleNamespace(
                    _mega_moe_weights_localized=True, _mega_moe_sm90_mxfp4=False
                ),
                moe_a2a_backend=MoeA2ABackend.MEGAMOE,
            )
            with patch.object(
                mega_moe, "get_dp_global_num_tokens", return_value=[4096, 8192]
            ):
                self.assertTrue(mega_moe.should_use_mega_moe(localized_moe, local))
            with (
                patch.object(
                    mega_moe, "get_dp_global_num_tokens", return_value=[4096, 8200]
                ),
                self.assertRaisesRegex(AssertionError, "1025 tokens per rank"),
            ):
                mega_moe.should_use_mega_moe(localized_moe, local)

            with (
                get_parallel().override(attn_cp_size=2, attn_tp_size=4),
                patch.object(
                    mega_moe, "get_dp_global_num_tokens", return_value=[4096, 8192]
                ),
            ):
                self.assertFalse(mega_moe.should_use_mega_moe(moe, local))

            # With attn_dp_size == 1 (e.g. TP4/EP4), use local FFN input rows
            # even when get_dp_global_num_tokens() publishes the pre-slice count.
            with (
                get_context().override_server_args(
                    tp_size=4,
                    attn_dp_size=1,
                    ep_size=4,
                    _model_config=SimpleNamespace(
                        hf_config=SimpleNamespace(architectures=[])
                    ),
                ),
                cap.override(256),
                patch.object(mega_moe, "get_dp_global_num_tokens", return_value=[512]),
            ):
                self.assertTrue(
                    mega_moe.should_use_mega_moe(localized_moe, torch.empty((128, 1)))
                )
                self.assertFalse(
                    mega_moe.should_use_mega_moe(moe, torch.empty((257, 1)))
                )
                with self.assertRaisesRegex(AssertionError, "257 tokens per rank"):
                    mega_moe.should_use_mega_moe(localized_moe, torch.empty((257, 1)))

    def test_selector_singleton_dp_counts_stay_rank_consistent(self):
        from sglang.srt.layers.dp_attention import (
            get_dp_max_num_tokens,
            require_gathered_buffer,
            require_mlp_tp_gather,
            set_dp_buffer_len,
        )
        from sglang.srt.managers.scheduler_components.dp_attn import (
            _update_gather_batch,
        )
        from sglang.srt.model_executor.cuda_graph_config import (
            CudaGraphConfig,
            PhaseConfig,
        )

        # Verify scheduler retains full DP counts for cross-DP max even when
        # require_mlp_tp_gather=False publishes a singleton global_num_tokens.
        batch = SimpleNamespace(
            global_num_tokens=None,
            global_num_tokens_for_logprob=None,
            all_dp_global_num_tokens=None,
            is_extend_in_batch=False,
            tbo_split_seq_index=None,
            global_forward_mode=None,
            can_run_decode_cuda_graph=False,
            can_run_dp_draft_cuda_graph=False,
            can_run_dp_prefill_cuda_graph=False,
            dp_prefill_cuda_graph_max_prefix_len=0,
        )
        mlp_sync_info = SimpleNamespace(
            num_tokens=8192,
            num_tokens_for_logprob=1,
            global_num_tokens=[8192, 512],
            global_num_tokens_for_logprob=[1, 1],
            is_extend_in_batch=True,
            tbo_split_seq_index=None,
            global_forward_mode=None,
            can_run_decode_cuda_graph=False,
            can_run_draft_cuda_graph=False,
            can_run_prefill_cuda_graph=False,
            prefill_cuda_graph_max_prefix_len=0,
        )
        _update_gather_batch(batch, mlp_sync_info, require_mlp_tp_gather=False)
        self.assertEqual(batch.global_num_tokens, [8192])
        self.assertEqual(batch.all_dp_global_num_tokens, [8192, 512])

        # Normal multi-DP gather leaves all_dp_global_num_tokens unset.
        _update_gather_batch(batch, mlp_sync_info, require_mlp_tp_gather=True)
        self.assertEqual(batch.global_num_tokens, [8192, 512])
        self.assertIsNone(batch.all_dp_global_num_tokens)

        # ForwardBatch.init_mlp_sync_metadata keeps all_dp_global_num_tokens_cpu
        # strictly on the singleton MegaMoE path (never on DeepEP or multi-DP).
        from sglang.srt.model_executor import forward_batch_info
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.speculative.dp_spec_prefill_coordination import (
            DPSpecPrefillCoordinationPlan,
        )

        coord_batch = SimpleNamespace(
            global_num_tokens=[256],
            global_num_tokens_for_logprob=[1],
            all_dp_global_num_tokens=[256, 96],
            draft_global_num_tokens=None,
            dp_spec_prefill_coordination_applied=False,
            is_extend_in_batch=False,
            can_run_decode_cuda_graph=True,
            can_run_dp_draft_cuda_graph=True,
            can_run_dp_prefill_cuda_graph=True,
        )
        plan = DPSpecPrefillCoordinationPlan(
            counts=[256, 96],
            logprob_counts=[1, 96],
            prefills=torch.tensor([1, 0]),
            draft_width=1,
            verify_width=4,
        )
        plan.apply(coord_batch, "target", rank=0, local_only=True)
        self.assertEqual(coord_batch.global_num_tokens, [256])
        self.assertEqual(coord_batch.all_dp_global_num_tokens, [256, 384])

        for backend, expected_all_dp in (
            (MoeA2ABackend.DEEPEP, None),
            (MoeA2ABackend.MEGAMOE, [256, 384]),
        ):
            with get_flags().moe.override(a2a_backend=backend):
                fb = ForwardBatch(
                    forward_mode=None,
                    batch_size=1,
                    input_ids=torch.empty(0),
                    req_pool_indices=torch.empty(0),
                    seq_lens=torch.empty(0),
                    out_cache_loc=torch.empty(0),
                    seq_lens_sum=0,
                )
                fb.init_mlp_sync_metadata(coord_batch, device="cpu")
                self.assertEqual(fb.all_dp_global_num_tokens_cpu, expected_all_dp)

        cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
        with (
            get_context().override_server_args(
                tp_size=8,
                attn_dp_size=2,
                ep_size=8,
                moe_dense_tp_size=1,
                enable_dp_lm_head=True,
                cuda_graph_config=CudaGraphConfig(prefill=PhaseConfig(bs=[4096, 8192])),
                _model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=[])
                ),
            ),
            get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
            cap.override(2048),
            patch.multiple(
                mega_moe,
                _is_hip=False,
                is_mega_moe_experts_ready=lambda _: True,
            ),
            patch.object(forward_batch_info, "_is_cpu", True),
        ):
            self.assertFalse(require_mlp_tp_gather())
            self.assertTrue(require_gathered_buffer())

            moe = SimpleNamespace(
                experts=SimpleNamespace(_mega_moe_sm90_mxfp4=False),
                moe_a2a_backend=MoeA2ABackend.MEGAMOE,
            )
            localized_moe = SimpleNamespace(
                experts=SimpleNamespace(
                    _mega_moe_weights_localized=True, _mega_moe_sm90_mxfp4=False
                ),
                moe_a2a_backend=MoeA2ABackend.MEGAMOE,
            )
            local = torch.empty((2048, 1))
            from sglang.srt.model_executor.forward_mode import ForwardMode

            runner = SimpleNamespace(
                attn_tp_sequence_sharded=lambda _n: True,
                model_config=SimpleNamespace(hf_config=SimpleNamespace()),
                is_draft_worker=False,
                prefill_cuda_graph_runner=SimpleNamespace(
                    can_replay_dp_padding=lambda _rows, _bucket: True
                ),
            )

            def run_prepare_mlp_sync(
                local_tokens,
                all_dp_tokens,
                *,
                dp_rank=0,
                can_run_prefill_cg=False,
            ):
                dp_batch = SimpleNamespace(
                    global_num_tokens=None,
                    global_num_tokens_for_logprob=None,
                    all_dp_global_num_tokens=None,
                    draft_global_num_tokens=None,
                    dp_spec_prefill_coordination_applied=False,
                    is_extend_in_batch=False,
                    tbo_split_seq_index=None,
                    global_forward_mode=None,
                    can_run_decode_cuda_graph=False,
                    can_run_dp_draft_cuda_graph=False,
                    can_run_dp_prefill_cuda_graph=False,
                    dp_prefill_cuda_graph_max_prefix_len=0,
                )
                sync_info = SimpleNamespace(
                    num_tokens=local_tokens,
                    num_tokens_for_logprob=1,
                    global_num_tokens=all_dp_tokens,
                    global_num_tokens_for_logprob=[1] * len(all_dp_tokens),
                    is_extend_in_batch=True,
                    tbo_split_seq_index=None,
                    global_forward_mode=None,
                    can_run_decode_cuda_graph=False,
                    can_run_draft_cuda_graph=False,
                    can_run_prefill_cuda_graph=can_run_prefill_cg,
                    prefill_cuda_graph_max_prefix_len=0,
                )
                _update_gather_batch(dp_batch, sync_info, require_mlp_tp_gather=False)
                fb = ForwardBatch(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=1,
                    input_ids=torch.empty(0),
                    req_pool_indices=torch.empty(0),
                    seq_lens=torch.empty(0),
                    out_cache_loc=torch.empty(0),
                    seq_lens_sum=0,
                    is_extend_in_batch=True,
                    can_run_dp_prefill_cuda_graph=dp_batch.can_run_dp_prefill_cuda_graph,
                )
                fb.init_mlp_sync_metadata(dp_batch, device="cpu")
                with (
                    get_parallel().override(attn_dp_rank=dp_rank),
                    patch.object(fb, "_pad_inputs_to_size"),
                ):
                    fb.prepare_mlp_sync_batch(runner)
                return fb

            try:
                buf = SimpleNamespace(
                    group=SimpleNamespace(size=lambda: 8),
                    num_max_tokens_per_rank=2048,
                )

                # Both DP ranks run prepare_mlp_sync_batch and publish the same
                # cross-DP max (8192 -> 2048/rank) and rank-invariant hint.
                for dp_rank, local_dp_tokens in enumerate((8192, 512)):
                    fb = run_prepare_mlp_sync(
                        local_dp_tokens, [8192, 512], dp_rank=dp_rank
                    )
                    self.assertEqual(fb.global_num_tokens_padded_cpu, [local_dp_tokens])
                    self.assertEqual(get_dp_max_num_tokens(), 8192)
                    self.assertEqual(mega_moe._mega_moe_global_tokens_hint(buf), 16384)
                    self.assertTrue(mega_moe.should_use_mega_moe(moe, local))
                    self.assertTrue(mega_moe.should_use_mega_moe(localized_moe, local))

                # Unequal loads below the buffer cap also share one hint across
                # ranks (2048 * 2 = 4096, never rank-local 2048 vs 512).
                for dp_rank, local_dp_tokens in enumerate((2048, 512)):
                    run_prepare_mlp_sync(local_dp_tokens, [2048, 512], dp_rank=dp_rank)
                    self.assertEqual(mega_moe._mega_moe_global_tokens_hint(buf), 4096)

                # When prefill graphs force MAX_LEN bucketing, both ranks round
                # to the same shared bucket and emit the same hint.
                with get_flags().dp.override(prefill_graph_has_dp_gather=True):
                    for dp_rank, local_dp_tokens in enumerate((5000, 512)):
                        fb = run_prepare_mlp_sync(
                            local_dp_tokens,
                            [5000, 512],
                            dp_rank=dp_rank,
                            can_run_prefill_cg=True,
                        )
                        self.assertEqual(fb.global_num_tokens_padded_cpu, [8192])
                        self.assertEqual(get_dp_max_num_tokens(), 8192)
                        self.assertEqual(
                            mega_moe._mega_moe_global_tokens_hint(buf), 16384
                        )
                        self.assertTrue(mega_moe.should_use_mega_moe(moe, local))

                    for dp_rank, local_dp_tokens in enumerate((2048, 512)):
                        fb = run_prepare_mlp_sync(
                            local_dp_tokens,
                            [2048, 512],
                            dp_rank=dp_rank,
                            can_run_prefill_cg=True,
                        )
                        self.assertEqual(fb.global_num_tokens_padded_cpu, [4096])
                        self.assertEqual(get_dp_max_num_tokens(), 4096)
                        self.assertEqual(
                            mega_moe._mega_moe_global_tokens_hint(buf), 8192
                        )

                # DSpark block alignment (lcm(attn_tp=4, width=3) = 12) must
                # apply to dp_max_num_tokens_cpu as well (1 req -> 12 tokens ->
                # 3 rows/rank, not ceil_align(3, 4) = 4 -> 1 row/rank).
                from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

                dspark_runner = SimpleNamespace(
                    attn_tp_sequence_sharded=lambda _n: True,
                    model_config=SimpleNamespace(
                        hf_config=SimpleNamespace(
                            architectures=None,
                            get_text_config=lambda: SimpleNamespace(),
                        ),
                        linear_attn_registry_result=None,
                    ),
                    is_draft_worker=False,
                    decode_num_tokens_per_req=lambda: 3,
                )
                dspark_spec = SimpleNamespace(
                    num_tokens_per_req=3,
                    num_tokens_for_logprob_per_req=3,
                    is_draft_input=lambda: False,
                )
                for dp_rank, local_reqs in enumerate((1, 0)):
                    dp_batch = SimpleNamespace(
                        global_num_tokens=None,
                        global_num_tokens_for_logprob=None,
                        all_dp_global_num_tokens=None,
                        draft_global_num_tokens=None,
                        dp_spec_prefill_coordination_applied=False,
                        is_extend_in_batch=False,
                        tbo_split_seq_index=None,
                        global_forward_mode=None,
                        can_run_decode_cuda_graph=False,
                        can_run_dp_draft_cuda_graph=False,
                        can_run_dp_prefill_cuda_graph=False,
                        dp_prefill_cuda_graph_max_prefix_len=0,
                    )
                    sync_info = SimpleNamespace(
                        num_tokens=local_reqs,
                        num_tokens_for_logprob=local_reqs,
                        global_num_tokens=[1, 0],
                        global_num_tokens_for_logprob=[1, 0],
                        is_extend_in_batch=False,
                        tbo_split_seq_index=None,
                        global_forward_mode=None,
                        can_run_decode_cuda_graph=False,
                        can_run_draft_cuda_graph=False,
                        can_run_prefill_cuda_graph=False,
                        prefill_cuda_graph_max_prefix_len=0,
                    )
                    _update_gather_batch(
                        dp_batch, sync_info, require_mlp_tp_gather=False
                    )
                    fb = ForwardBatch(
                        forward_mode=ForwardMode.TARGET_VERIFY,
                        batch_size=local_reqs,
                        input_ids=torch.empty(0),
                        req_pool_indices=torch.empty(0),
                        seq_lens=torch.empty(0),
                        out_cache_loc=torch.empty(0),
                        seq_lens_sum=0,
                        is_extend_in_batch=False,
                        spec_algorithm=SpeculativeAlgorithm.DSPARK,
                        spec_info=dspark_spec,
                    )
                    fb.init_mlp_sync_metadata(dp_batch, device="cpu")
                    with (
                        get_parallel().override(attn_dp_rank=dp_rank),
                        patch.object(fb, "_pad_inputs_to_size"),
                    ):
                        fb.prepare_mlp_sync_batch(dspark_runner)
                    self.assertEqual(
                        fb.global_num_tokens_padded_cpu, [12 if local_reqs else 0]
                    )
                    self.assertEqual(get_dp_max_num_tokens(), 12)
                    self.assertEqual(mega_moe._mega_moe_global_tokens_hint(buf), 24)
                    with cap.override(2):
                        self.assertFalse(mega_moe.should_use_mega_moe(moe, local))
                        with self.assertRaisesRegex(
                            AssertionError, "3 tokens per rank"
                        ):
                            mega_moe.should_use_mega_moe(localized_moe, local)
                    with cap.override(3):
                        self.assertTrue(mega_moe.should_use_mega_moe(moe, local))
                        self.assertTrue(
                            mega_moe.should_use_mega_moe(localized_moe, local)
                        )

                # Singleton DP without dp_max_num_tokens must not leak a
                # rank-local hint.
                set_dp_buffer_len(512, 512, False, [512], None, dp_max_num_tokens=None)
                self.assertIsNone(mega_moe._mega_moe_global_tokens_hint(buf))

                # When DP0 exceeds cap (8200 -> 2050/rank), DP1 ([512]) must
                # also fall back so all EP ranks stay on the same dispatch path.
                for dp_rank, local_dp_tokens in enumerate((8200, 512)):
                    fb = run_prepare_mlp_sync(
                        local_dp_tokens, [8200, 512], dp_rank=dp_rank
                    )
                    self.assertEqual(fb.global_num_tokens_padded_cpu, [local_dp_tokens])
                    self.assertEqual(get_dp_max_num_tokens(), 8200)
                    self.assertFalse(mega_moe.should_use_mega_moe(moe, local))
                    with self.assertRaisesRegex(AssertionError, "2050 tokens per rank"):
                        mega_moe.should_use_mega_moe(localized_moe, local)

                # Under attention DP, layer_boundary sparse FFN still slices
                # across attn_tp even with --disable-attn-tp-gather.
                with get_parallel().override(disable_attn_tp_gather=True):
                    self.assertFalse(require_gathered_buffer())
                    run_prepare_mlp_sync(8192, [8192, 512], dp_rank=0)
                    self.assertTrue(mega_moe.should_use_mega_moe(moe, local))
            finally:
                set_dp_buffer_len(0, 0, False, None, None, dp_max_num_tokens=None)

    def test_selector_coordinated_dspark_preserves_all_dp_prefill_mask(self):
        """With local_only=True, DSpark coordination keeps the full prefill mask
        so prefill slots stay attn_tp-aligned instead of rounding up to verify width."""
        from sglang.srt.layers.dp_attention import (
            get_dp_max_num_tokens,
            set_dp_buffer_len,
        )
        from sglang.srt.model_executor import forward_batch_info
        from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.speculative.dp_spec_prefill_coordination import (
            DPSpecPrefillCoordinationPlan,
        )
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
        plan = DPSpecPrefillCoordinationPlan.for_dspark(
            counts=[4096, 1, 1, 1],
            logprob_counts=[1, 1, 1, 1],
            prefills=torch.tensor([1, 0, 0, 0]),
            draft_width=5,
            verify_width=6,
        )
        dspark_runner = SimpleNamespace(
            attn_tp_sequence_sharded=lambda _n: False,
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    architectures=None,
                    get_text_config=lambda: SimpleNamespace(),
                ),
                linear_attn_registry_result=None,
            ),
            is_draft_worker=False,
            decode_num_tokens_per_req=lambda: 6,
        )
        dspark_spec = SimpleNamespace(
            num_tokens_per_req=6,
            num_tokens_for_logprob_per_req=6,
            is_draft_input=lambda: False,
        )
        localized_moe = SimpleNamespace(
            experts=SimpleNamespace(
                _mega_moe_weights_localized=True, _mega_moe_sm90_mxfp4=False
            ),
            moe_a2a_backend=MoeA2ABackend.MEGAMOE,
        )
        with (
            get_context().override_server_args(
                tp_size=4,
                attn_dp_size=4,
                ep_size=4,
                moe_dense_tp_size=1,
                enable_dp_lm_head=True,
                cuda_graph_config=CudaGraphConfig(),
                _model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=[])
                ),
            ),
            get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
            cap.override(4096),
            patch.multiple(
                mega_moe,
                _is_hip=False,
                is_mega_moe_experts_ready=lambda _: True,
            ),
            patch.object(forward_batch_info, "_is_cpu", True),
        ):
            try:
                for dp_rank in range(4):
                    dp_batch = SimpleNamespace(
                        draft_global_num_tokens=None,
                        can_run_decode_cuda_graph=False,
                        can_run_dp_draft_cuda_graph=False,
                        can_run_dp_prefill_cuda_graph=False,
                    )
                    plan.apply(dp_batch, "target", rank=dp_rank, local_only=True)
                    self.assertEqual(dp_batch.all_dp_global_num_tokens, [4096, 6, 6, 6])
                    self.assertEqual(
                        dp_batch.all_dp_spec_prefill_coordination_prefills,
                        [True, False, False, False],
                    )
                    is_prefill = dp_rank == 0
                    fb = ForwardBatch(
                        forward_mode=(
                            ForwardMode.EXTEND
                            if is_prefill
                            else ForwardMode.TARGET_VERIFY
                        ),
                        batch_size=1,
                        input_ids=torch.empty(0),
                        req_pool_indices=torch.empty(0),
                        seq_lens=torch.empty(0),
                        out_cache_loc=torch.empty(0),
                        seq_lens_sum=0,
                        is_extend_in_batch=True,
                        spec_algorithm=SpeculativeAlgorithm.DSPARK,
                        spec_info=None if is_prefill else dspark_spec,
                    )
                    fb.init_mlp_sync_metadata(dp_batch, device="cpu")
                    with (
                        get_parallel().override(attn_dp_rank=dp_rank),
                        patch.object(fb, "_pad_inputs_to_size"),
                    ):
                        fb.prepare_mlp_sync_batch(dspark_runner)
                    self.assertEqual(
                        fb.global_num_tokens_padded_cpu, [4096 if is_prefill else 6]
                    )
                    self.assertEqual(get_dp_max_num_tokens(), 4096)
                    local = torch.empty((4096 if is_prefill else 6, 1))
                    self.assertTrue(mega_moe.should_use_mega_moe(localized_moe, local))
            finally:
                set_dp_buffer_len(0, 0, False, None, None, dp_max_num_tokens=None)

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

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.srt.configs.draft_parallel import (
    DraftParallelSpec,
    DraftTPExecution,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_v4_dspark import DSparkAttention
from sglang.srt.runtime_context import get_parallel, override_platform
from sglang.srt.speculative.dp_spec_prefill_coordination import (
    DPSpecPrefillCoordinationPlan,
)
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockProposer
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
    DSparkWorkerV2,
    _draft_requires_dp_sync,
    _validate_dp_deepep_draft,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MODULE = "sglang.srt.speculative.dspark_components.dspark_worker_v2"


class TestDSparkDPSpecPrefillCoordination(CustomTestCase):
    def test_prefill_releases_multimodal_embeddings(self):
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            is_extend_in_batch=False,
            seq_lens=torch.tensor([3]),
        )
        for hosts_draft in (False, True):
            with self.subTest(hosts_draft=hosts_draft):
                worker = object.__new__(DSparkWorkerV2)
                worker._hosts_draft = hosts_draft
                worker._target_hidden_projection_enabled = False
                worker._verify_planner = MagicMock()
                worker._observers = MagicMock()
                worker._draft_context = MagicMock()
                injector = worker._kv_injector = MagicMock()
                injector.place_prefill.return_value.positions = torch.arange(3)
                injector.draft_model_runner.token_to_kv_pool = SimpleNamespace()
                worker._tp_sync = MagicMock()
                hidden = torch.empty(3, 4)
                logits = SimpleNamespace(
                    hidden_states=hidden,
                    hidden_states_token_indices=None,
                    mm_input_embeds=torch.empty(3, 4),
                )
                worker._target_worker = MagicMock()
                output = SimpleNamespace(
                    logits_output=logits, next_token_ids=torch.tensor([4])
                )
                worker.target_worker.forward_batch_generation.return_value = output

                result = worker.forward_batch_generation(batch)
                if hosts_draft:
                    call = injector.inject_prefill.call_args
                    self.assertIs(call.kwargs["target_hidden"], hidden)
                self.assertIsNone(result.logits_output.mm_input_embeds)

    def test_v4_idle_draft_attention_returns_empty_rows_without_kv_work(self):
        """Idle ranks must skip projection of empty, arbitrarily strided HC rows."""
        attention = object.__new__(DSparkAttention)
        hidden = torch.empty_strided((0, 5120), (1, 1), dtype=torch.bfloat16)
        output = attention.forward(
            torch.empty(0, dtype=torch.int64),
            hidden,
            SimpleNamespace(forward_mode=ForwardMode.IDLE),
        )
        self.assertEqual(output.shape, hidden.shape)
        self.assertEqual(output.dtype, hidden.dtype)
        self.assertEqual(output.device, hidden.device)

    def test_draft_counts_are_not_scaled_twice(self):
        for width in (6, 7):
            for rank, local_tokens in ((0, 0), (1, 3 * width), (2, 0)):
                with self.subTest(width=width, rank=rank):
                    plan = DPSpecPrefillCoordinationPlan.for_dspark(
                        [8192, 3, 0], [1, 3, 0], torch.tensor([1, 0, 0]), width, 7
                    )
                    batch = SimpleNamespace()
                    plan.apply(batch, "draft", rank, local_only=False)
                    proposer = object.__new__(DraftBlockProposer)
                    proposer._dp_moe_sync = True
                    proposer._num_token_non_padded = None
                    proposer._dp_meta_host = None
                    proposer._dp_meta_device = None
                    proposer._dp_meta_copied = []
                    proposer._dp_meta_slot = 0
                    proposer.draft_model_runner = SimpleNamespace(device="cpu")
                    proposer._draft_block_spec_info = SimpleNamespace(
                        num_tokens_per_req=width, num_tokens_for_logprob_per_req=1
                    )
                    forward = SimpleNamespace(input_ids=torch.arange(local_tokens))
                    with patch(
                        "sglang.srt.speculative.dspark_components.dspark_draft.enable_num_token_non_padded",
                        return_value=True,
                    ):
                        proposer._fill_dp_moe_sync_metadata(forward, batch)
                    self.assertEqual(forward.global_num_tokens_cpu, [0, 3 * width, 0])
                    self.assertEqual(
                        forward.global_num_tokens_for_logprob_cpu, [0, 3 * width, 0]
                    )
                    self.assertEqual(
                        forward.global_num_tokens_gpu.tolist(), [0, 3 * width, 0]
                    )
                    self.assertEqual(
                        forward.global_num_tokens_for_logprob_gpu.tolist(),
                        [0, 3 * width, 0],
                    )
                    self.assertTrue(forward.dp_spec_prefill_coordination_applied)
                    self.assertTrue(forward.is_extend_in_batch)
                    self.assertFalse(forward.can_run_decode_cuda_graph)
                    plan.apply(batch, "target", rank, local_only=False)
                    self.assertEqual(batch.global_num_tokens, [8192, 21, 0])
                    self.assertEqual(batch.global_num_tokens_for_logprob, [1, 21, 0])


_TARGET_LAYOUT = DraftParallelSpec(tp_execution=DraftTPExecution.TARGET_LAYOUT)
_SINGLE_GROUP = DraftParallelSpec(tp_execution=DraftTPExecution.SINGLE_GROUP)


class TestDSparkDPDraftContracts(CustomTestCase):
    def test_native_draft_rejects_pp2_on_every_stage(self):
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            DSparkWorkerV2,
        )

        runner = SimpleNamespace(
            spec_aux_config=SimpleNamespace(
                draft_model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(
                        architectures=["LingV3ForCausalLMDSparkMLA"],
                        target_layer_ids=[1, 11, 23, 29, 35],
                    )
                )
            )
        )
        for last in (False, True):
            with (
                self.subTest(last=last),
                get_parallel().override(
                    pp_group=SimpleNamespace(world_size=2, is_last_rank=last)
                ),
                patch(
                    f"{MODULE}.get_schedule", return_value=SimpleNamespace(page_size=1)
                ),
                self.assertRaisesRegex(
                    ValueError, "Native Ling DSpark requires --pp-size 1"
                ),
            ):
                DSparkWorkerV2(
                    SimpleNamespace(),
                    0,
                    0,
                    SimpleNamespace(model_runner=runner, device="cpu"),
                )

    def test_draft_dp_sync_requires_attention_dp(self):
        """Gathered-buffer layouts without attention DP keep unsynced drafts."""
        with patch(
            "sglang.srt.layers.dp_attention.require_gathered_buffer", return_value=True
        ):
            with get_parallel().override(attn_dp_enabled=False):
                self.assertFalse(_draft_requires_dp_sync(_TARGET_LAYOUT))
            with get_parallel().override(attn_dp_enabled=True):
                self.assertTrue(_draft_requires_dp_sync(_TARGET_LAYOUT))
                self.assertFalse(_draft_requires_dp_sync(_SINGLE_GROUP))

    def test_dp_deepep_requires_a_declaring_draft(self):
        """DeepEP under attention DP admits only drafts that declare it."""
        from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark
        from sglang.srt.models.ling_v3_dspark import LingV3ForCausalLMDSparkMLA

        deepep = SimpleNamespace(is_deepep=lambda: True)
        with patch(f"{MODULE}.get_moe_a2a_backend", return_value=deepep):
            with get_parallel().override(attn_dp_enabled=True):
                _validate_dp_deepep_draft(
                    LingV3ForCausalLMDSparkMLA.draft_parallel_spec
                )
                for spec in (
                    DeepseekV4ForCausalLMDSpark.draft_parallel_spec,
                    _TARGET_LAYOUT,
                    _SINGLE_GROUP,
                ):
                    with self.subTest(spec=spec):
                        with self.assertRaisesRegex(ValueError, "DeepEP"):
                            _validate_dp_deepep_draft(spec)
            with get_parallel().override(attn_dp_enabled=False):
                _validate_dp_deepep_draft(_SINGLE_GROUP)
            with (
                get_parallel().override(attn_dp_enabled=True),
                override_platform(is_sail=True),
            ):
                _validate_dp_deepep_draft(_SINGLE_GROUP)


class TestCoordinationMasks(CustomTestCase):
    def test_eagle_does_not_materialize_dspark_masks(self):
        plan = DPSpecPrefillCoordinationPlan(
            [11, 2, 0], [1, 2, 0], torch.tensor([1, 0, 0]), 3, 4
        )
        self.assertIsNone(plan.dspark_prefill_mask)
        self.assertIsNone(plan.dspark_draft_mask)
        for phase in ("draft", "target", "draft_extend"):
            for local_only in (False, True):
                batch = SimpleNamespace()
                plan.apply(batch, phase, 1, local_only=local_only)
                self.assertIsNone(batch.dp_spec_prefill_coordination_prefills)

    def test_uniform_dspark_steps_do_not_materialize_masks(self):
        for counts, prefills in (
            ([11, 2], [1, 1]),
            ([11, 0], [1, 0]),
            ([2, 3], [0, 0]),
        ):
            with (
                self.subTest(counts=counts, prefills=prefills),
                patch.object(
                    torch.Tensor,
                    "tolist",
                    side_effect=AssertionError("mask materialized"),
                ),
            ):
                plan = DPSpecPrefillCoordinationPlan.for_dspark(
                    counts, counts, torch.tensor(prefills), 3, 4
                )
                self.assertFalse(plan.heterogeneous)
                self.assertIsNone(plan.dspark_prefill_mask)
                self.assertIsNone(plan.dspark_draft_mask)

    def test_dspark_reuses_phase_masks(self):
        plan = DPSpecPrefillCoordinationPlan.for_dspark(
            [11, 2, 0], [1, 2, 0], torch.tensor([1, 0, 0]), 3, 4
        )
        batch = SimpleNamespace()
        for phase in ("target", "draft_extend", "target"):
            plan.apply(batch, phase, 1, local_only=False)
            self.assertIs(
                batch.dp_spec_prefill_coordination_prefills, plan.dspark_prefill_mask
            )
            self.assertEqual(
                batch.dp_spec_prefill_coordination_prefills, [True, False, False]
            )
        plan.apply(batch, "draft", 1, local_only=False)
        self.assertIs(
            batch.dp_spec_prefill_coordination_prefills, plan.dspark_draft_mask
        )
        self.assertEqual(batch.dp_spec_prefill_coordination_prefills, [False] * 3)
        plan.apply(batch, "target", 0, local_only=True)
        self.assertEqual(batch.dp_spec_prefill_coordination_prefills, [True])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

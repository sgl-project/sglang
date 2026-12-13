import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import (
    _handle_dspark,
    _resolve_speculative_algorithm_alias,
    handle_speculative_decoding,
)
from sglang.srt.configs.draft_parallel import (
    DraftParallelLayout,
    DraftParallelSpec,
    DraftTPExecution,
)
from sglang.srt.configs.ernie55 import ERNIE5_5_MOE_ARCH
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.model_executor import forward_batch_info as fbi
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_v4_dspark import DSparkAttention
from sglang.srt.models.ernie55_dspark import Ernie5_5_MoeForCausalLMDSpark
from sglang.srt.runtime_context import get_parallel, override_platform, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dp_spec_prefill_coordination import (
    DPSpecPrefillCoordinationPlan,
)
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockProposer
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
    _draft_requires_dp_sync,
    _validate_dp_deepep_draft,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MODULE = "sglang.srt.speculative.dspark_components.dspark_worker_v2"


class TestDSparkDPSpecPrefillCoordination(CustomTestCase):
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

    @staticmethod
    def _run_dspark_mlp_sync(
        *,
        rank: int,
        mode: ForwardMode,
        counts: list[int],
        attn_tp_size: int,
        block_width: int,
        is_extend_in_batch: bool,
        coordinated: bool,
        prefills: list[bool] | None,
        is_draft_worker: bool = False,
        spec_info=None,
        ragged_mode: str = "static",
    ) -> ForwardBatch:
        local_tokens = counts[rank]
        if mode.is_idle():
            bs = 0
        elif mode.is_extend() and not mode.is_target_verify():
            bs = 1
        else:
            bs = local_tokens // block_width
        batch = ForwardBatch(
            forward_mode=mode,
            batch_size=bs,
            input_ids=torch.arange(local_tokens),
            req_pool_indices=torch.arange(bs),
            seq_lens=torch.full((bs,), 5),
            out_cache_loc=torch.arange(local_tokens),
            seq_lens_sum=5 * bs,
            positions=torch.arange(local_tokens),
            spec_algorithm=SpeculativeAlgorithm.DSPARK,
            spec_info=spec_info,
            is_extend_in_batch=is_extend_in_batch,
            dp_spec_prefill_coordination_applied=coordinated,
            dp_spec_prefill_coordination_prefills=prefills,
            global_num_tokens_cpu=list(counts),
            global_num_tokens_for_logprob_cpu=list(counts),
            global_num_tokens_gpu=torch.tensor(counts, dtype=torch.int64),
        )
        runner = MagicMock(
            enable_elastic_ep=False,
            is_draft_worker=is_draft_worker,
        )
        runner.decode_num_tokens_per_req.return_value = block_width
        runner.attn_tp_sequence_sharded.return_value = False
        runner.attn_backend.late_layer_num_tokens.return_value = None
        no_prefill_graph = SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_config=SimpleNamespace(prefill=SimpleNamespace(bs=[]))
            )
        )
        with (
            envs.SGLANG_RAGGED_VERIFY_MODE.override(ragged_mode),
            patch.multiple(
                fbi,
                get_parallel=lambda: SimpleNamespace(attn_tp_size=attn_tp_size),
                get_exec=lambda: no_prefill_graph,
                dp_slot_in=lambda per_rank: rank,
                set_dp_buffer_len_from_batch=lambda *args: None,
                set_is_extend_in_batch=lambda *args: None,
                mambaish_config=lambda model_config: None,
                _is_cpu=True,
            ),
            patch.object(
                DpPaddingMode,
                "get_dp_padding_mode",
                return_value=(
                    DpPaddingMode.SUM_LEN
                    if is_extend_in_batch
                    else DpPaddingMode.MAX_LEN
                ),
            ),
            patch.object(ForwardBatch, "_pad_inputs_to_size"),
            patch(
                "sglang.srt.batch_overlap.two_batch_overlap.TboForwardBatchPreparer.prepare"
            ),
        ):
            batch.prepare_mlp_sync_batch(runner)
        return batch

    def test_prepare_mlp_sync_batch_dspark_rank_agreement(self):
        """Every DP rank computes identical global_num_tokens across coordinated
        EXTEND/TARGET_VERIFY/IDLE steps, pure fixed-width verify, and compact mode."""
        # 1. Coordinated mixed target step: attn_tp=1 (regression for extra CI deadlock)
        #    and attn_tp=4 (must still preserve complete verify blocks on verify rank).
        cases = [
            (1, 8, [1, 1, 0], [1, 8, 0], 1),
            (4, 7, [13, 1, 0], [16, 28, 0], 4),
        ]
        for attn_tp_size, width, req_counts, expected, expected_verify_bs in cases:
            with self.subTest(
                case="coordinated_target", attn_tp_size=attn_tp_size, width=width
            ):
                plan = DPSpecPrefillCoordinationPlan.for_dspark(
                    req_counts,
                    req_counts,
                    torch.tensor([1, 0, 0]),
                    draft_width=width - 1,
                    verify_width=width,
                )
                modes = (
                    ForwardMode.EXTEND,
                    ForwardMode.TARGET_VERIFY,
                    ForwardMode.IDLE,
                )
                for rank, mode in enumerate(modes):
                    sched = SimpleNamespace()
                    plan.apply(sched, "target", rank, local_only=False)
                    spec_info = (
                        None
                        if mode.is_extend() and not mode.is_target_verify()
                        else SimpleNamespace(
                            num_tokens_per_req=width, is_draft_input=lambda: False
                        )
                    )
                    fb = self._run_dspark_mlp_sync(
                        rank=rank,
                        mode=mode,
                        counts=sched.global_num_tokens,
                        attn_tp_size=attn_tp_size,
                        block_width=width,
                        is_extend_in_batch=sched.is_extend_in_batch,
                        coordinated=sched.dp_spec_prefill_coordination_applied,
                        prefills=sched.dp_spec_prefill_coordination_prefills,
                        spec_info=spec_info,
                    )
                    self.assertEqual(fb.dp_padding_mode, DpPaddingMode.SUM_LEN)
                    self.assertEqual(fb.global_num_tokens_padded_cpu, expected)
                    if mode.is_target_verify():
                        self.assertEqual(fb.batch_size, expected_verify_bs)

        # 2. Coordinated draft step with attn_tp=4, draft_width=6 -> lcm(4, 6) = 12.
        draft_plan = DPSpecPrefillCoordinationPlan.for_dspark(
            [13, 1, 0],
            [13, 1, 0],
            torch.tensor([1, 0, 0]),
            draft_width=6,
            verify_width=7,
        )
        for rank, mode in enumerate(
            (ForwardMode.IDLE, ForwardMode.TARGET_VERIFY, ForwardMode.IDLE)
        ):
            sched = SimpleNamespace()
            draft_plan.apply(sched, "draft", rank, local_only=False)
            fb = self._run_dspark_mlp_sync(
                rank=rank,
                mode=mode,
                counts=sched.global_num_tokens,
                attn_tp_size=4,
                block_width=6,
                is_extend_in_batch=sched.is_extend_in_batch,
                coordinated=sched.dp_spec_prefill_coordination_applied,
                prefills=sched.dp_spec_prefill_coordination_prefills,
                is_draft_worker=True,
                spec_info=SimpleNamespace(
                    num_tokens_per_req=6, is_draft_input=lambda: False
                ),
            )
            self.assertEqual(fb.global_num_tokens_padded_cpu, [0, 12, 0])
            if mode.is_target_verify():
                self.assertEqual(fb.batch_size, 2)

        # 3. Pure fixed-width verify preserves lcm(attn_tp_size, width) on active + idle.
        for rank, mode in enumerate((ForwardMode.TARGET_VERIFY, ForwardMode.IDLE)):
            fb = self._run_dspark_mlp_sync(
                rank=rank,
                mode=mode,
                counts=[7, 0],
                attn_tp_size=4,
                block_width=7,
                is_extend_in_batch=False,
                coordinated=False,
                prefills=None,
                spec_info=SimpleNamespace(
                    num_tokens_per_req=7, is_draft_input=lambda: False
                ),
            )
            self.assertEqual(fb.global_num_tokens_padded_cpu, [28, 28])
            self.assertEqual(fb.batch_size, 4)

        # 4. Compact ragged verify and non-coordinated prefill both use attn_tp_size.
        for rank, layout in enumerate((object(), None)):
            fb = self._run_dspark_mlp_sync(
                rank=rank,
                mode=ForwardMode.TARGET_VERIFY,
                counts=[7, 14],
                attn_tp_size=4,
                block_width=7,
                is_extend_in_batch=False,
                coordinated=False,
                prefills=None,
                spec_info=SimpleNamespace(
                    num_tokens_per_req=7,
                    ragged_verify_layout=layout,
                    is_draft_input=lambda: False,
                ),
                ragged_mode="compact",
            )
            self.assertEqual(fb.global_num_tokens_padded_cpu, [16, 16])

        for rank, mode in enumerate((ForwardMode.EXTEND, ForwardMode.IDLE)):
            fb = self._run_dspark_mlp_sync(
                rank=rank,
                mode=mode,
                counts=[13, 0],
                attn_tp_size=4,
                block_width=7,
                is_extend_in_batch=True,
                coordinated=False,
                prefills=None,
                spec_info=None,
            )
            self.assertEqual(fb.global_num_tokens_padded_cpu, [16, 0])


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

    def test_draft_sampler_markov_block_runs_without_published_parallel_context(self):
        from contextlib import contextmanager

        from sglang.srt.speculative.dspark_components import (
            dspark_draft_sampler as sampler_mod,
        )

        reset_context()
        expected = torch.tensor([[3, 4]], dtype=torch.int64)
        sampler = sampler_mod.DsparkDraftSampler.__new__(sampler_mod.DsparkDraftSampler)
        sampler.model = SimpleNamespace(
            compute_base_logits=lambda hidden: (torch.zeros(2, 5), hidden)
        )
        sampler.gamma = 2
        sampler._markov_walker = None
        sampler.markov_head = None
        sampler.params = SimpleNamespace(step_temperatures=torch.zeros(1))
        sampler._noise = None
        sampler._tp_sync = None
        sampler.greedy_draft = True
        sampler.sharded_accept = False
        sampler.out = torch.zeros(2, dtype=torch.int64)
        sampler._base_logits_layout = None

        hidden = torch.zeros(2, 4)
        sample_hidden = torch.zeros(1, 2, 4)
        anchor = torch.zeros(1, dtype=torch.int64)
        with patch.object(
            sampler_mod, "draft_markov_block", return_value=(expected, None)
        ):
            tokens, _ = sampler._markov_block(hidden, sample_hidden, anchor, 1)
        self.assertTrue(torch.equal(tokens, expected))
        self.assertTrue(torch.equal(sampler.out, expected.reshape(-1)))

        entered = []
        layout = DraftParallelLayout(tp_group=object(), attn_tp_size=2)
        sampler._base_logits_layout = layout

        @contextmanager
        def _record_context(arg):
            entered.append(arg)
            yield

        with (
            patch.object(sampler_mod, "draft_tp_context", side_effect=_record_context),
            patch.object(
                sampler_mod, "draft_markov_block", return_value=(expected, None)
            ),
        ):
            sampler._markov_block(hidden, sample_hidden, anchor, 1)
        self.assertEqual(entered, [layout])


@pytest.mark.parametrize("sidecar", [False, True])
def test_dspark_alias_uses_pinned_draft_revision(tmp_path, sidecar):
    metadata = tmp_path / "dspark_config.json"
    metadata.write_text(
        json.dumps(
            {
                "dspark_bundle_format": "namespaced_safetensors",
                "dspark_bundle_version": 1,
                "dspark_config": {"architectures": ["LingV3ForCausalLMDSparkMLA"]},
            }
        )
    )
    seen = []

    def cached_file(path, filename, *, revision):
        assert (path, filename, revision) == (
            "test/draft",
            "dspark_config.json",
            "release",
        )
        seen.append("sidecar")
        return str(metadata) if sidecar else None

    def get_config(path, *, revision, **kwargs):
        assert (path, revision) == (
            ("test/target", "target-release") if sidecar else ("test/draft", "release")
        )
        seen.append("config")
        return SimpleNamespace(architectures=["BailingMoeV3ForCausalLM"])

    with (
        patch("transformers.utils.cached_file", side_effect=cached_file),
        patch("sglang.srt.hf_transformers.get_config", side_effect=get_config),
    ):
        assert (
            _resolve_speculative_algorithm_alias(
                "DSPARK",
                "test/draft",
                speculative_draft_model_revision="release",
                target_model_path="test/target",
                target_revision="target-release",
            )
            == "DSPARK"
        )
    assert seen == ["sidecar", "config"]


def test_handler_threads_draft_revision_to_alias_resolution():
    args = ServerArgs(
        model_path="dummy",
        speculative_algorithm="DSPARK",
        speculative_draft_model_path="test/draft",
        speculative_draft_model_revision="release",
    )

    class RevisionResolved(Exception):
        pass

    def resolve(*args, speculative_draft_model_revision, **kwargs):
        assert speculative_draft_model_revision == "release"
        raise RevisionResolved

    with patch(
        "sglang.srt.arg_groups.speculative_hook._resolve_speculative_algorithm_alias",
        side_effect=resolve,
    ):
        with pytest.raises(RevisionResolved):
            handle_speculative_decoding(args)


@pytest.mark.parametrize("sm90", [True, False])
@pytest.mark.parametrize(
    "architecture", [ERNIE5_5_MOE_ARCH, "BailingMoeV3VLForConditionalGeneration"]
)
def test_dspark_deepep_launcher_and_worker(sm90, architecture):
    args = ServerArgs(
        model_path="dummy",
        device="cuda",
        tp_size=4,
        attn_dp_size=4,
        ep_size=4,
        moe_a2a_backend="deepep",
        enable_dp_lm_head=True,
        speculative_algorithm="DSPARK",
        speculative_draft_model_path="test/draft",
        speculative_dspark_block_size=3,
        quantization="fp8",
    )
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[architecture])
    )
    with (
        override_platform(is_sm90=sm90, is_sm100=not sm90, is_sail=False),
        envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
        envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.override(False),
        patch(
            "sglang.srt.arg_groups.speculative_hook.model_config_of",
            return_value=model_config,
        ),
        patch(
            "sglang.srt.speculative.dspark_components.dspark_config.read_draft_checkpoint_config",
            return_value=None,
        ),
    ):
        if architecture != ERNIE5_5_MOE_ARCH and not sm90:
            with pytest.raises(ValueError, match="Hopper"):
                _handle_dspark(args)
            return
        _handle_dspark(args)
        assert resolution_result(args, "speculative_num_draft_tokens") == 4
        assert resolution_result(args, "moe_a2a_backend") == "deepep"
        if architecture == ERNIE5_5_MOE_ARCH:
            with (
                get_parallel().override(attn_dp_enabled=True),
                patch(
                    "sglang.srt.speculative.dspark_components.dspark_worker_v2.get_moe_a2a_backend",
                    return_value=SimpleNamespace(is_deepep=lambda: True),
                ),
            ):
                _validate_dp_deepep_draft(
                    Ernie5_5_MoeForCausalLMDSpark.draft_parallel_spec
                )


class TestCoordinationMasks(CustomTestCase):
    def test_worker_scans_heterogeneity_once_per_step(self):
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            DSparkWorkerV2,
        )

        for prefills, heterogeneous in (([1, 1], False), ([1, 0], True)):
            with self.subTest(prefills=prefills):
                worker = MagicMock(
                    _hosts_draft=True, enable_dp_spec_prefill_coordination=True
                )
                worker._proposer.query_token_num = 3
                worker.verify_num_draft_tokens = 4
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    is_extend_in_batch=True,
                    dp_spec_prefill_coordination_metadata=(
                        [11, 2],
                        [1, 2],
                        torch.tensor(prefills),
                    ),
                )
                scan = MagicMock(wraps=DPSpecPrefillCoordinationPlan.heterogeneous.fget)
                with patch.object(
                    DPSpecPrefillCoordinationPlan, "heterogeneous", property(scan)
                ):
                    DSparkWorkerV2.forward_batch_generation(worker, batch)
                scan.assert_called_once()
                self.assertEqual(
                    worker._forward_dp_spec_prefill_coordination.call_count,
                    int(heterogeneous),
                )
                self.assertEqual(
                    worker._forward_prefill.call_count, int(not heterogeneous)
                )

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

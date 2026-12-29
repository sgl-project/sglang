"""DSV4.1 candidate graph variants agree across attention-DP ranks (issue #51275)."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.graph_variants import (  # noqa: E402
    DSV41_CANDIDATE_FILTERED,
    Dsv41CandidateGraphVariants,
)
from sglang.srt.managers.scheduler_components import dp_attn  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_LIMITS = (
    ("candidate_all", 128),
    ("candidate_c2_all", 256),
    ("candidate_unfiltered", 2048),
)
_LABELS = tuple(label for label, _ in _LIMITS) + (DSV41_CANDIDATE_FILTERED,)
_VERIFY_WIDTH = 6


def _decode_variants():
    return Dsv41CandidateGraphVariants(
        graph_limits=_LIMITS, capture_labels=_LABELS, verify_extra_tokens=0
    )


def _verify_variants():
    return Dsv41CandidateGraphVariants(
        graph_limits=(("candidate_unfiltered", 2048),),
        capture_labels=("candidate_unfiltered", DSV41_CANDIDATE_FILTERED),
        verify_extra_tokens=_VERIFY_WIDTH,
    )


def _fb(lengths, mode, bound=None, spec_info=None):
    return SimpleNamespace(
        seq_lens_cpu=None
        if lengths is None
        else torch.tensor(lengths, dtype=torch.int64),
        forward_mode=mode,
        dp_decode_graph_max_seq_len=bound,
        spec_info=spec_info,
    )


def _info(**kwargs):
    fields = dict(
        num_dp_ranks=2,
        tp_size=1,
        cp_size=1,
        num_tokens=1,
        num_tokens_for_logprob=1,
        can_run_decode_cuda_graph=True,
        can_run_draft_cuda_graph=True,
        can_run_prefill_cuda_graph=False,
        is_extend_in_batch=False,
        local_can_run_tbo=True,
        local_forward_mode=ForwardMode.DECODE.value,
    )
    fields.update(kwargs)
    return dp_attn.MLPSyncBatchInfo(**fields)


def _batch(mode, lengths, bs=1, reqs=None):
    return SimpleNamespace(
        forward_mode=mode,
        seq_lens_cpu=None
        if lengths is None
        else torch.tensor(lengths, dtype=torch.int64),
        batch_size=lambda: bs,
        reqs=reqs or [],
    )


class TestLocalDivergenceWithoutSync(CustomTestCase):
    def test_busy_and_idle_or_uneven_ranks_pick_different_variants(self):
        """Without the gathered bound, per-rank lengths pick different variants."""
        variants = _decode_variants()
        busy = variants.select(_fb([500], ForwardMode.DECODE))
        idle = variants.select(_fb([], ForwardMode.IDLE))
        short = variants.select(_fb([100], ForwardMode.DECODE))
        long = variants.select(_fb([5000], ForwardMode.DECODE))
        self.assertEqual(busy, "candidate_unfiltered")
        self.assertEqual(idle, DSV41_CANDIDATE_FILTERED)
        self.assertNotEqual(busy, idle)
        self.assertNotEqual(busy, short)
        self.assertNotEqual(busy, long)

        verify = _verify_variants()
        busy_verify = verify.select(_fb([3000], ForwardMode.TARGET_VERIFY))
        # Ragged idle verify runs TARGET_VERIFY with all-ones dummy lengths.
        idle_verify = verify.select(_fb([1, 1], ForwardMode.TARGET_VERIFY))
        self.assertEqual(busy_verify, DSV41_CANDIDATE_FILTERED)
        self.assertEqual(idle_verify, "candidate_unfiltered")
        self.assertNotEqual(busy_verify, idle_verify)


class TestSharedBoundSelection(CustomTestCase):
    def test_decode_idle_and_verify_ranks_agree_on_the_shared_bound(self):
        variants = _decode_variants()
        ranks = [
            _fb([500], ForwardMode.DECODE, bound=500),
            _fb([], ForwardMode.IDLE, bound=500),
            _fb([100], ForwardMode.DECODE, bound=500),
            _fb(None, ForwardMode.IDLE, bound=500),
        ]
        self.assertEqual(
            {variants.select(rank) for rank in ranks}, {"candidate_unfiltered"}
        )

        verify = _verify_variants()
        ranks = [
            _fb([500 + _VERIFY_WIDTH], ForwardMode.TARGET_VERIFY, bound=506),
            _fb([1, 1], ForwardMode.TARGET_VERIFY, bound=506),
            _fb(None, ForwardMode.IDLE, bound=506),
        ]
        self.assertEqual(
            {verify.select(rank) for rank in ranks}, {"candidate_unfiltered"}
        )

    def test_shared_bound_respects_thresholds(self):
        variants = _decode_variants()
        for bound, expected in (
            (0, "candidate_all"),
            (128, "candidate_all"),
            (129, "candidate_c2_all"),
            (256, "candidate_c2_all"),
            (257, "candidate_unfiltered"),
            (2048, "candidate_unfiltered"),
            (2049, DSV41_CANDIDATE_FILTERED),
        ):
            with self.subTest(bound=bound):
                picks = {
                    variants.select(_fb(lens, mode, bound=bound))
                    for lens, mode in (
                        ([3], ForwardMode.DECODE),
                        ([], ForwardMode.IDLE),
                    )
                }
                self.assertEqual(picks, {expected})

    def test_verify_adds_the_verify_width_to_the_shared_bound(self):
        verify = _verify_variants()
        self.assertEqual(
            verify.select(
                _fb([1], ForwardMode.TARGET_VERIFY, bound=2048 - _VERIFY_WIDTH)
            ),
            "candidate_unfiltered",
        )
        self.assertEqual(
            verify.select(
                _fb([1], ForwardMode.TARGET_VERIFY, bound=2048 - _VERIFY_WIDTH + 1)
            ),
            DSV41_CANDIDATE_FILTERED,
        )

    def test_sentinel_bound_falls_back_to_filtered_on_every_rank(self):
        sentinel = dp_attn._UNBOUNDED_DECODE_SEQ_LEN
        for variants in (_decode_variants(), _verify_variants()):
            picks = {
                variants.select(_fb(lens, mode, bound=sentinel))
                for lens, mode in (
                    ([3], ForwardMode.DECODE),
                    ([], ForwardMode.IDLE),
                    ([1], ForwardMode.TARGET_VERIFY),
                )
            }
            self.assertEqual(picks, {DSV41_CANDIDATE_FILTERED})

    def test_without_a_shared_bound_or_outside_decode_selection_is_unchanged(self):
        variants = _decode_variants()
        self.assertEqual(
            variants.select(_fb([500], ForwardMode.DECODE)), "candidate_unfiltered"
        )
        self.assertEqual(
            variants.select(_fb([100], ForwardMode.DECODE)), "candidate_all"
        )
        self.assertEqual(
            variants.select(_fb([], ForwardMode.IDLE)), DSV41_CANDIDATE_FILTERED
        )
        # A bound left on a batch that is neither decode, idle nor verify is ignored.
        self.assertEqual(
            variants.select(_fb([100], ForwardMode.EXTEND, bound=5000)), "candidate_all"
        )
        # Missing lengths on verify still use the request-lifetime bound.
        verify = _verify_variants()
        spec_info = SimpleNamespace(candidate_max_seq_len_upper_bound=1000)
        self.assertEqual(
            verify.select(_fb(None, ForwardMode.TARGET_VERIFY, spec_info=spec_info)),
            "candidate_unfiltered",
        )


class TestLocalBound(CustomTestCase):
    def test_idle_absent_and_prebuilt_ranks_send_zero(self):
        none = SpeculativeAlgorithm.NONE
        self.assertEqual(dp_attn._local_decode_graph_max_seq_len(None, none), 0)
        self.assertEqual(
            dp_attn._local_decode_graph_max_seq_len(
                _batch(ForwardMode.IDLE, [], bs=0), none
            ),
            0,
        )
        self.assertEqual(
            dp_attn._local_decode_graph_max_seq_len(
                _batch(ForwardMode.PREBUILT, [9]), none
            ),
            0,
        )
        self.assertEqual(
            dp_attn._local_decode_graph_max_seq_len(
                _batch(ForwardMode.EXTEND, [9]), none
            ),
            0,
        )

    def test_decode_rank_sends_its_longest_host_length(self):
        self.assertEqual(
            dp_attn._local_decode_graph_max_seq_len(
                _batch(ForwardMode.DECODE, [100, 500, 7]), SpeculativeAlgorithm.NONE
            ),
            500,
        )

    def test_dspark_rank_covers_the_verify_lengths_added_on_compact_verify(self):
        with patch.object(
            dp_attn,
            "get_spec",
            return_value=SimpleNamespace(speculative_num_draft_tokens=_VERIFY_WIDTH),
        ):
            bound = dp_attn._local_decode_graph_max_seq_len(
                _batch(ForwardMode.DECODE, [500]), SpeculativeAlgorithm.DSPARK
            )
        self.assertEqual(bound, 500 + _VERIFY_WIDTH)
        # The compact path passes committed + verify_len (<= width) to the selector.
        verify = _verify_variants()
        local = verify.select(_fb([500 + _VERIFY_WIDTH], ForwardMode.TARGET_VERIFY))
        shared = verify.select(_fb([1], ForwardMode.TARGET_VERIFY, bound=bound))
        self.assertEqual(shared, local)

    def test_dspark_rank_without_host_lengths_uses_the_request_bound(self):
        from sglang.srt.speculative.dspark_components.dspark_verify import (
            candidate_request_length_bound,
        )

        reqs = [
            SimpleNamespace(
                origin_input_ids=[0] * 300,
                sampling_params=SimpleNamespace(max_new_tokens=50),
            ),
            SimpleNamespace(
                origin_input_ids=[0] * 100,
                sampling_params=SimpleNamespace(max_new_tokens=10),
            ),
        ]
        with patch.object(
            dp_attn,
            "get_spec",
            return_value=SimpleNamespace(speculative_num_draft_tokens=_VERIFY_WIDTH),
        ):
            bound = dp_attn._local_decode_graph_max_seq_len(
                _batch(ForwardMode.DECODE, None, bs=2, reqs=reqs),
                SpeculativeAlgorithm.DSPARK,
            )
        self.assertEqual(bound, candidate_request_length_bound(reqs, _VERIFY_WIDTH))
        self.assertEqual(bound, 350 + _VERIFY_WIDTH)

    def test_busy_rank_without_any_bound_sends_the_sentinel(self):
        sentinel = dp_attn._UNBOUNDED_DECODE_SEQ_LEN
        self.assertEqual(
            dp_attn._local_decode_graph_max_seq_len(
                _batch(ForwardMode.DECODE, None), SpeculativeAlgorithm.NONE
            ),
            sentinel,
        )
        unbounded_req = SimpleNamespace(
            origin_input_ids=[0] * 10,
            sampling_params=SimpleNamespace(max_new_tokens=None),
        )
        with patch.object(
            dp_attn,
            "get_spec",
            return_value=SimpleNamespace(speculative_num_draft_tokens=_VERIFY_WIDTH),
        ):
            self.assertEqual(
                dp_attn._local_decode_graph_max_seq_len(
                    _batch(ForwardMode.DECODE, None, reqs=[unbounded_req]),
                    SpeculativeAlgorithm.DSPARK,
                ),
                sentinel,
            )
        # The sentinel survives the int64 MLP-sync tensor exactly.
        row = _info(decode_graph_max_seq_len=sentinel)._get_local_tensor("cpu")
        self.assertEqual(row.dtype, torch.int64)
        self.assertEqual(int(row[17]), sentinel)


class TestGatheredBound(CustomTestCase):
    def _gather(self, infos, rows):
        with (
            dp_attn.get_parallel().override(
                tp_group=SimpleNamespace(
                    active_ranks_cpu=torch.ones(len(rows), dtype=torch.int64)
                )
            ),
            patch.object(
                dp_attn,
                "exchange_sync_rows",
                side_effect=lambda output, local, group: output.copy_(rows.flatten()),
            ),
        ):
            for info in infos:
                info.all_gather(device="cpu", group=object())

    def test_column_sits_before_departure_pending_and_reduces_by_max(self):
        infos = [
            _info(decode_graph_max_seq_len=500),
            _info(decode_graph_max_seq_len=120),
        ]
        rows = torch.stack([info._get_local_tensor("cpu") for info in infos])
        self.assertEqual(rows.shape[1], _info()._get_fallback_tensor("cpu").numel())
        self.assertEqual(rows[:, 17].tolist(), [500, 120])
        self._gather(infos, rows)
        for info in infos:
            self.assertEqual(info.global_decode_graph_max_seq_len, 500)
            # departure_pending stays the last column.
            self.assertEqual(info.tp0_info_cpu.shape[1], 19)

    def test_sentinel_from_one_rank_reaches_every_rank(self):
        sentinel = dp_attn._UNBOUNDED_DECODE_SEQ_LEN
        infos = [
            _info(decode_graph_max_seq_len=sentinel),
            _info(decode_graph_max_seq_len=7),
        ]
        rows = torch.stack([info._get_local_tensor("cpu") for info in infos])
        self._gather(infos, rows)
        for info in infos:
            self.assertEqual(info.global_decode_graph_max_seq_len, sentinel)

    def test_sole_rank_publishes_no_shared_bound(self):
        info = _info(num_dp_ranks=1, decode_graph_max_seq_len=500)
        info.finalize_local()
        self.assertIsNone(info.global_decode_graph_max_seq_len)


class TestPropagation(CustomTestCase):
    def _prepare(self, *, num_dp_ranks, skip, peer_bound):
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=lambda: 1,
            spec_info=None,
            reqs=[SimpleNamespace(rid="r", seqlen=100)],
            seq_lens_cpu=torch.tensor([100], dtype=torch.int64),
            dp_balance_stats=None,
        )
        tbo = Mock()
        tbo.prepare_all_gather.return_value = (True, ForwardMode.DECODE.value)
        tbo.compute_output.return_value = (None, ForwardMode.DECODE)

        def fake_exchange(output, local, group, **_):
            peer = local.clone()
            peer[17] = peer_bound
            output.copy_(torch.stack([local, peer]).flatten())

        with (
            dp_attn.envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.override(skip),
            patch.object(dp_attn, "TboDPAttentionPreparer", return_value=tbo),
            patch.object(dp_attn, "world_dp_gather_enabled", return_value=False),
            patch.object(dp_attn, "dp_gather_slot", return_value=0),
            patch.object(dp_attn, "check_cuda_graph_backend", return_value=False),
            patch.object(
                dp_attn,
                "get_parallel",
                return_value=SimpleNamespace(
                    num_dp_ranks=num_dp_ranks,
                    attn_dp_rank=0,
                    pp_size=1,
                    attn_tp_size=1,
                    attn_cp_size=1,
                    tp_group=SimpleNamespace(
                        device_group=object(),
                        device="cpu",
                        cpu_group=object(),
                        active_ranks_cpu=torch.ones(num_dp_ranks, dtype=torch.int64),
                    ),
                ),
            ),
            patch.object(
                dp_attn,
                "get_schedule",
                return_value=SimpleNamespace(
                    runs_ahead_of_forwards=False, disable_overlap_schedule=True
                ),
            ),
            patch.object(dp_attn, "exchange_sync_rows", side_effect=fake_exchange),
        ):
            return dp_attn.prepare_mlp_sync_batch_raw(
                batch,
                model_runner=SimpleNamespace(
                    live_scale=None,
                    prefill_cuda_graph_runner=None,
                    spec_algorithm=SpeculativeAlgorithm.NONE,
                    model_config=object(),
                ),
                get_idle_batch=Mock(side_effect=AssertionError("no idle batch")),
                disable_cuda_graph=False,
                require_mlp_tp_gather=True,
                offload_tags=set(),
            )

    def test_gathered_max_lands_on_the_schedule_batch(self):
        batch = self._prepare(num_dp_ranks=2, skip=False, peer_bound=900)
        self.assertEqual(batch.dp_decode_graph_max_seq_len, 900)

    def test_no_bound_without_a_gather_across_ranks(self):
        self.assertIsNone(
            self._prepare(
                num_dp_ranks=1, skip=False, peer_bound=0
            ).dp_decode_graph_max_seq_len
        )
        self.assertIsNone(
            self._prepare(
                num_dp_ranks=2, skip=True, peer_bound=900
            ).dp_decode_graph_max_seq_len
        )

    def test_schedule_batch_copy_and_forward_batch_carry_the_bound(self):
        from array import array
        from unittest.mock import MagicMock

        from sglang.srt.managers.req import Req
        from sglang.srt.managers.schedule_batch import ScheduleBatch
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
        from sglang.srt.runtime_context import get_context
        from sglang.srt.sampling.sampling_params import SamplingParams

        req = Req("r", "", array("q", range(8)), SamplingParams(max_new_tokens=4))
        req.output_ids.append(1)
        seq_lens = torch.tensor([9])
        batch = ScheduleBatch(
            reqs=[req],
            device="cpu",
            model_config=SimpleNamespace(is_encoder_decoder=False, is_matryoshka=False),
            spec_algorithm=SpeculativeAlgorithm.NONE,
            forward_mode=ForwardMode.DECODE,
            input_ids=torch.zeros(1, dtype=torch.int64),
            req_pool_indices=torch.arange(1),
            req_pool_indices_cpu=torch.arange(1),
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens,
            seq_lens_sum=9,
            orig_seq_lens=seq_lens.clone(),
            out_cache_loc=torch.arange(1),
        )
        self.assertIsNone(batch.dp_decode_graph_max_seq_len)
        batch.dp_decode_graph_max_seq_len = 900
        self.assertEqual(batch.copy().dp_decode_graph_max_seq_len, 900)
        runner = SimpleNamespace(
            device="cpu",
            is_draft_worker=False,
            model_config=SimpleNamespace(
                requires_mm_token_modalities=False, model_is_mrope=False
            ),
            runner_ids=MagicMock(),
            prefill_attention_backend_str="torch_native",
            ngram_embedding_manager=SimpleNamespace(enabled=False),
            lora_manager=None,
            attn_backend=MagicMock(),
            attn_tp_sequence_sharded=lambda _: False,
        )
        with get_context().override_server_args(device="cpu"):
            forward = ForwardBatch.init_new(
                batch,
                runner,
                capture_hidden_mode=CaptureHiddenMode.NULL,
                return_hidden_states_before_norm=False,
            )
        self.assertEqual(forward.dp_decode_graph_max_seq_len, 900)
        self.assertEqual(_decode_variants().select(forward), "candidate_unfiltered")


if __name__ == "__main__":
    unittest.main()

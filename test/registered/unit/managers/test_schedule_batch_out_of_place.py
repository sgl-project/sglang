import dataclasses
import types
import unittest
from array import array
from itertools import product
from unittest.mock import MagicMock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.overlap_utils import (  # noqa: E402
    FutureMap,
    RelayPayload,
    resolve_forward_inputs,
)
from sglang.srt.managers.req import Req  # noqa: E402
from sglang.srt.managers.schedule_batch import (  # noqa: E402
    ScheduleBatch,
    split_cached_prefix_by_tier,
)
from sglang.srt.managers.scheduler_components.batch_result_processor import (  # noqa: E402
    SchedulerBatchResultProcessor,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import (  # noqa: E402
    get_context,
    publish,
    reset_context,
)
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402
from sglang.srt.speculative.eagle_info import EagleDraftInput  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

AUTO_FILL_EXCLUDED_FIELDS = ["reqs"]


class TestCachedPrefixTierAttribution(unittest.TestCase):
    def test_split_cached_prefix_by_tier(self):
        cases = [
            (
                {"prefix_len": 100, "host_hit_len": 70, "storage_hit_len": 20},
                (30, 50, 20),
            ),
            (
                {
                    "prefix_len": 80,
                    "host_hit_len": 50,
                    "storage_hit_len": 20,
                    "storage_hit_start": 80,
                },
                (30, 50, 0),
            ),
            (
                {
                    "prefix_len": 90,
                    "host_hit_len": 60,
                    "storage_hit_len": 20,
                    "storage_hit_start": 80,
                },
                (30, 50, 10),
            ),
            (
                {
                    "prefix_len": 100,
                    "host_hit_len": 70,
                    "storage_hit_len": 70,
                    "host_hit_is_storage": True,
                },
                (30, 0, 70),
            ),
            (
                {
                    "prefix_len": 100,
                    "host_hit_len": 0,
                    "storage_hit_len": 20,
                    "storage_hit_start": 80,
                },
                (80, 0, 20),
            ),
            (
                {
                    "prefix_len": 100,
                    "host_hit_len": 0,
                    "storage_hit_len": 20,
                    "storage_hit_start": 80,
                    "host_hit_is_storage": True,
                },
                (80, 0, 20),
            ),
        ]
        for kwargs, expected in cases:
            with self.subTest(**kwargs):
                self.assertEqual(split_cached_prefix_by_tier(**kwargs), expected)


def make_schedule_batch(bs: int, **overrides) -> ScheduleBatch:
    batch = ScheduleBatch(reqs=overrides.pop("reqs"))
    # init_new always sets a SpeculativeAlgorithm enum, never None.
    batch.spec_algorithm = SpeculativeAlgorithm.NONE
    for field in dataclasses.fields(ScheduleBatch):
        name = field.name
        if name in overrides or name in AUTO_FILL_EXCLUDED_FIELDS:
            continue
        annotation = str(field.type)
        if "List" in annotation or "list[" in annotation:
            setattr(batch, name, [f"{name}-{i}" for i in range(bs)])
        elif "Tensor" in annotation:
            setattr(batch, name, torch.arange(bs, dtype=torch.int64))
    for name, value in overrides.items():
        setattr(batch, name, value)
    return batch


def _snapshot_mutable_fields(batch):
    snapshot = []
    for field in dataclasses.fields(batch):
        value = getattr(batch, field.name, None)
        if isinstance(value, MagicMock):
            continue
        if isinstance(value, list):
            snapshot.append((field.name, value, list(value)))
        elif isinstance(value, torch.Tensor):
            snapshot.append((field.name, value, value.clone()))
    return snapshot


def _assert_snapshot_not_mutated(test_case, snapshot):
    for name, obj, value_copy in snapshot:
        if isinstance(obj, list):
            test_case.assertEqual(obj, value_copy, f"field {name} was mutated in place")
        else:
            test_case.assertTrue(
                torch.equal(obj, value_copy), f"field {name} was mutated in place"
            )


class _FakeReq:
    def __init__(self, rid, origin_len, output_len):
        self.rid = rid
        self.origin_input_ids = list(range(origin_len))
        self.output_ids = list(range(output_len))
        self.full_untruncated_fill_ids = list(range(origin_len + output_len))
        self.extend_end = None

    def refresh_fill_ids(self):
        self.full_untruncated_fill_ids = self.origin_input_ids + self.output_ids

    @property
    def seqlen(self):
        return len(self.origin_input_ids) + len(self.output_ids)


class TestForwardBatchPrefillCompletion(unittest.TestCase):
    def test_first_commit_or_zero_token_completion_keeps_gate_open(self):
        runner = types.SimpleNamespace(
            device="cpu",
            is_draft_worker=False,
            model_config=types.SimpleNamespace(
                requires_mm_token_modalities=False, model_is_mrope=False
            ),
            runner_ids=MagicMock(),
            prefill_attention_backend_str="torch_native",
            ngram_embedding_manager=types.SimpleNamespace(enabled=False),
            lora_manager=None,
            attn_backend=MagicMock(),
            attn_tp_sequence_sharded=lambda _: False,
        )
        for algorithm, (output_len, end, mixed, zero_tokens, completing) in product(
            (
                SpeculativeAlgorithm.NONE,
                SpeculativeAlgorithm.EAGLE,
                SpeculativeAlgorithm.EAGLE3,
            ),
            (
                (0, 4, False, False, False),
                (0, 8, False, False, True),
                (0, 4, True, False, False),
                (0, 8, True, False, True),
                (2, 8, False, False, False),
                (2, 10, False, False, True),
                (0, 4, False, True, False),
                (0, 8, False, True, True),
                (0, 4, True, True, False),
                (0, 8, True, True, True),
            ),
        ):
            with self.subTest(
                algorithm=algorithm,
                output_len=output_len,
                end=end,
                mixed=mixed,
                zero_tokens=zero_tokens,
            ):
                incoming = Req(
                    "incoming",
                    "",
                    array("q", range(8)),
                    SamplingParams(max_new_tokens=0 if zero_tokens else 16),
                )
                incoming.sampling_params.normalize(None)
                incoming.output_ids.extend(range(output_len))
                incoming.refresh_fill_ids()
                incoming.extend_end = end
                running = Req("running", "", array("q", range(8)), SamplingParams())
                running.output_ids.extend([0, 1])
                running.refresh_fill_ids()
                running.extend_end = 10
                reqs = [incoming, running] if mixed else [incoming]
                prefix = [2, 9][: len(reqs)]
                lengths = [req.extend_end - start for req, start in zip(reqs, prefix)]
                seq_lens = torch.tensor([req.extend_end for req in reqs])
                batch = ScheduleBatch(
                    reqs=reqs,
                    decoding_reqs=[running] if mixed else None,
                    device="cpu",
                    model_config=types.SimpleNamespace(
                        is_encoder_decoder=False, is_matryoshka=False
                    ),
                    spec_algorithm=algorithm,
                    forward_mode=ForwardMode.MIXED if mixed else ForwardMode.EXTEND,
                    input_ids=torch.zeros(sum(lengths), dtype=torch.int64),
                    req_pool_indices=torch.arange(len(reqs)),
                    req_pool_indices_cpu=torch.arange(len(reqs)),
                    seq_lens=seq_lens,
                    seq_lens_cpu=seq_lens,
                    seq_lens_sum=int(seq_lens.sum()),
                    orig_seq_lens=torch.tensor(
                        [len(req.full_untruncated_fill_ids) for req in reqs]
                    ),
                    out_cache_loc=torch.arange(sum(lengths)),
                    prefix_lens=prefix,
                    extend_lens=lengths,
                    extend_num_tokens=sum(lengths),
                    extend_logprob_start_lens=[0] * len(reqs),
                )
                with get_context().override_server_args(device="cpu"):
                    forward = ForwardBatch.init_new(
                        batch,
                        runner,
                        capture_hidden_mode=CaptureHiddenMode.NULL,
                        return_hidden_states_before_norm=False,
                    )
                output_starts = [len(req.output_ids) for req in reqs]
                if completing:
                    incoming.output_ids.append(100)
                    incoming.update_finish_state()
                if mixed:
                    running.output_ids.append(101)
                commits = SchedulerBatchResultProcessor._build_auxiliary_commits(
                    batch, output_starts
                )
                if completing and zero_tokens:
                    self.assertTrue(incoming.finished())
                    self.assertEqual(incoming.finished_len, 0)
                    self.assertIsNone(commits[0])
                required_rows = [
                    i
                    for i, (req, commit) in enumerate(zip(reqs, commits, strict=True))
                    if (commit is not None and commit.output_index == 0)
                    or (req.finished() and req.finished_len == 0)
                ]
                self.assertEqual(bool(required_rows), completing and output_len == 0)
                for i in required_rows:
                    self.assertTrue(forward.contains_last_prefill_chunk)
                    self.assertEqual(
                        int(forward.extend_prefix_lens[i] + forward.extend_seq_lens[i]),
                        int(forward.orig_seq_lens[i]),
                    )
                self.assertEqual(forward.contains_last_prefill_chunk, completing)
                final_extends = [completing, True] if mixed else [completing]
                self.assertEqual(forward.extend_is_final_cpu, final_extends)
                incoming.extend_end = 4 if completing else 8 + output_len
                self.assertEqual(forward.contains_last_prefill_chunk, completing)
                self.assertEqual(forward.extend_is_final_cpu, final_extends)
                self.assertEqual(
                    dataclasses.replace(forward).contains_last_prefill_chunk, completing
                )
                self.assertEqual(
                    dataclasses.replace(forward).extend_is_final_cpu, final_extends
                )


class TestMergeBatchOutOfPlace(unittest.TestCase):
    def test_merge_batch_rebinds_lists_without_mutating_either_side(self):
        """merge_batch must build new list objects; no field of either side may be mutated in place."""
        self_batch = make_schedule_batch(
            2,
            reqs=[types.SimpleNamespace(rid="a"), types.SimpleNamespace(rid="b")],
            model_config=types.SimpleNamespace(is_encoder_decoder=False),
            sampling_info=MagicMock(),
            return_logprob=True,
            top_logprobs_nums=[1, 2],
            token_ids_logprobs=[[10], [20]],
        )
        other_batch = make_schedule_batch(
            1,
            reqs=[types.SimpleNamespace(rid="c")],
            model_config=types.SimpleNamespace(is_encoder_decoder=False),
            sampling_info=MagicMock(),
            return_logprob=True,
            top_logprobs_nums=[3],
            token_ids_logprobs=[[30]],
        )

        self_reqs_before = self_batch.reqs
        self_top_before = self_batch.top_logprobs_nums
        self_snapshot = _snapshot_mutable_fields(self_batch)
        other_snapshot = _snapshot_mutable_fields(other_batch)

        self_batch.merge_batch(other_batch)

        self.assertEqual([r.rid for r in self_batch.reqs], ["a", "b", "c"])
        self.assertEqual(self_batch.top_logprobs_nums, [1, 2, 3])
        self.assertEqual(self_batch.token_ids_logprobs, [[10], [20], [30]])
        self.assertIsNot(self_batch.reqs, self_reqs_before)
        self.assertIsNot(self_batch.top_logprobs_nums, self_top_before)
        _assert_snapshot_not_mutated(self, self_snapshot)
        _assert_snapshot_not_mutated(self, other_snapshot)


def _decode_req(rid, prompt_len, output_len):
    req = Req(rid, "", array("q", range(prompt_len)), SamplingParams())
    req.output_ids.extend(range(output_len))
    return req


def _decode_batch(reqs, pool, *, with_seq_lens_cpu=True):
    pool = torch.tensor(pool, dtype=torch.int64)
    seq_lens = torch.tensor([req.seqlen for req in reqs], dtype=torch.int64)
    return ScheduleBatch(
        reqs=reqs,
        device="cpu",
        model_config=types.SimpleNamespace(is_encoder_decoder=False),
        spec_algorithm=SpeculativeAlgorithm.EAGLE,
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=pool,
        req_pool_indices_cpu=pool.clone(),
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens.clone() if with_seq_lens_cpu else None,
        orig_seq_lens=seq_lens.to(torch.int32),
        input_ids=pool * 10,
    )


class TestSortLongestKvFirst(unittest.TestCase):
    # b, c and e have the same length: they keep their merged order on every rank.
    RUNNING = [("a", 8, 2), ("b", 20, 10)]
    INCOMING = [("c", 30, 0), ("d", 48, 2), ("e", 29, 1)]
    EXPECTED = ["d", "b", "c", "e", "a"]

    def _merged(self, **kwargs):
        running = [_decode_req(*args) for args in self.RUNNING]
        incoming = [_decode_req(*args) for args in self.INCOMING]
        batch = _decode_batch(running, [3, 5], **kwargs)
        batch.merge_batch(_decode_batch(incoming, [7, 8, 9], **kwargs))
        return batch

    def test_reorder_keeps_every_row_with_its_request(self):
        for with_seq_lens_cpu in (True, False):
            with self.subTest(with_seq_lens_cpu=with_seq_lens_cpu):
                batch = self._merged(with_seq_lens_cpu=with_seq_lens_cpu)
                inflight = batch.copy()
                inflight_snapshot = _snapshot_mutable_fields(inflight)

                batch.sort_longest_kv_first()

                self.assertEqual([req.rid for req in batch.reqs], self.EXPECTED)
                pool = batch.req_pool_indices
                lens = torch.tensor([req.seqlen for req in batch.reqs])
                self.assertEqual(pool.tolist(), [8, 5, 7, 9, 3])
                self.assertTrue(torch.equal(batch.req_pool_indices_cpu, pool))
                self.assertTrue(torch.equal(batch.seq_lens, lens))
                self.assertTrue(torch.equal(batch.orig_seq_lens, lens.to(torch.int32)))
                self.assertTrue(torch.equal(batch.input_ids, pool * 10))
                if with_seq_lens_cpu:
                    self.assertTrue(torch.equal(batch.seq_lens_cpu, lens))
                else:
                    self.assertIsNone(batch.seq_lens_cpu)
                self.assertEqual(
                    [req.rid for req in inflight.reqs], ["a", "b", "c", "d", "e"]
                )
                _assert_snapshot_not_mutated(self, inflight_snapshot)

    def test_overlap_relay_follows_the_reordered_rows(self):
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)
        for overlap in (True, False):
            for deferred in (False, True):
                with (
                    self.subTest(overlap=overlap, deferred=deferred),
                    get_context().override_server_args(
                        disable_overlap_schedule=not overlap
                    ),
                ):
                    future_map = FutureMap(
                        device="cpu",
                        spec_algo=SpeculativeAlgorithm.EAGLE,
                        req_to_token_pool=types.SimpleNamespace(
                            req_to_token=torch.zeros(16, 4)
                        ),
                    )
                    batch = self._merged()
                    last_round = batch.req_pool_indices
                    draft = EagleDraftInput(
                        topk_p=last_round[:, None].float(),
                        topk_index=last_round[:, None],
                        hidden_states=last_round[:, None].float().repeat(1, 4),
                        bonus_tokens=last_round * 10 + 1,
                    )
                    payload = RelayPayload.from_draft_input(draft)
                    if deferred:
                        future_map.defer_relay(
                            last_round,
                            payload,
                            draft,
                            indices_cpu=batch.req_pool_indices_cpu,
                        )
                    else:
                        future_map.stash(
                            last_round,
                            payload,
                            indices_cpu=batch.req_pool_indices_cpu,
                        )

                    batch.sort_longest_kv_first()
                    resolve_forward_inputs(batch, future_map)

                    pool = batch.req_pool_indices
                    self.assertEqual([req.rid for req in batch.reqs], self.EXPECTED)
                    self.assertTrue(
                        torch.equal(batch.spec_info.bonus_tokens, pool * 10 + 1)
                    )
                    self.assertTrue(torch.equal(batch.spec_info.topk_index[:, 0], pool))
                    self.assertTrue(
                        torch.equal(batch.spec_info.topk_p[:, 0], pool.float())
                    )
                    self.assertTrue(
                        torch.equal(batch.spec_info.hidden_states[:, 3], pool.float())
                    )


class TestMixWithRunningOutOfPlace(unittest.TestCase):
    def test_mix_with_running_rebinds_extend_fields_without_mutating_either_side(self):
        """mix_with_running must append via rebound lists; no field of either side may be mutated in place."""
        extend_batch = make_schedule_batch(
            2,
            reqs=[types.SimpleNamespace(rid="e1"), types.SimpleNamespace(rid="e2")],
            model_config=types.SimpleNamespace(is_encoder_decoder=False),
            sampling_info=MagicMock(),
            return_logprob=False,
            forward_mode=ForwardMode.EXTEND,
            is_prefill_only=True,
            out_cache_loc=torch.arange(6, dtype=torch.int64),
            prefix_lens=[0, 0],
            extend_lens=[3, 3],
            extend_num_tokens=6,
            extend_logprob_start_lens=[0, 0],
        )
        running_batch = make_schedule_batch(
            1,
            reqs=[_FakeReq("r1", origin_len=4, output_len=2)],
            model_config=types.SimpleNamespace(is_encoder_decoder=False),
            sampling_info=MagicMock(),
            return_logprob=False,
            forward_mode=ForwardMode.DECODE,
            out_cache_loc=torch.arange(6, 7, dtype=torch.int64),
            # prepare_for_decode ran: the row already counts this step's token.
            seq_lens_cpu=torch.tensor([6], dtype=torch.int64),
        )

        extend_prefix_before = extend_batch.prefix_lens
        extend_lens_before = extend_batch.extend_lens
        extend_snapshot = _snapshot_mutable_fields(extend_batch)
        running_snapshot = _snapshot_mutable_fields(running_batch)

        extend_batch.mix_with_running(running_batch)

        self.assertEqual(extend_batch.forward_mode, ForwardMode.MIXED)
        self.assertIs(extend_batch.mix_running_indices, running_batch.req_pool_indices)
        self.assertEqual([r.rid for r in extend_batch.reqs], ["e1", "e2", "r1"])
        self.assertTrue(
            torch.equal(extend_batch.out_cache_loc, torch.arange(7, dtype=torch.int64))
        )
        # The decode tail's prefix is its row length minus this step's token.
        self.assertEqual(extend_batch.prefix_lens, [0, 0, 5])
        self.assertEqual(extend_batch.extend_lens, [3, 3, 1])
        self.assertEqual(extend_batch.extend_num_tokens, 7)
        # The decode tail returns no input logprobs: it starts at its extend length.
        self.assertEqual(extend_batch.extend_logprob_start_lens, [0, 0, 1])
        self.assertFalse(extend_batch.is_prefill_only)
        self.assertIsNot(extend_batch.prefix_lens, extend_prefix_before)
        self.assertIsNot(extend_batch.extend_lens, extend_lens_before)
        _assert_snapshot_not_mutated(self, extend_snapshot)
        _assert_snapshot_not_mutated(self, running_snapshot)


class TestPrepareEncoderInfoExtendOutOfPlace(unittest.TestCase):
    def test_prepare_encoder_info_extend_rebinds_lens_without_mutating_old_lists(self):
        """prepare_encoder_info_extend must strip encoder tokens via rebound lists; old list objects stay intact."""
        req_with_image = types.SimpleNamespace(
            rid="img",
            multimodal_inputs=types.SimpleNamespace(num_image_tokens=2),
            prefix_len=0,
            extend_len=5,
            logprob_start_len=0,
        )
        req_text_only = types.SimpleNamespace(
            rid="txt",
            multimodal_inputs=None,
            prefix_len=0,
            extend_len=4,
            logprob_start_len=0,
        )
        batch = make_schedule_batch(
            2,
            reqs=[req_with_image, req_text_only],
            device="cpu",
            forward_mode=ForwardMode.EXTEND,
            out_cache_loc=torch.arange(9, dtype=torch.int64),
            prefix_lens=[0, 0],
            extend_lens=[5, 4],
            extend_num_tokens=9,
            extend_logprob_start_lens=[0, 0],
            extend_input_logprob_token_ids=torch.arange(9, dtype=torch.int64),
        )

        prefix_before = batch.prefix_lens
        extend_before = batch.extend_lens
        logprob_start_before = batch.extend_logprob_start_lens
        snapshot = _snapshot_mutable_fields(batch)

        batch.prepare_encoder_info_extend(
            input_ids=[array("q", range(5)), array("q", range(4))],
            seq_lens=[5, 4],
        )

        self.assertEqual(batch.encoder_lens_cpu, [2, 0])
        self.assertEqual(batch.encoder_cached, [False, True])
        self.assertEqual(batch.extend_lens, [3, 4])
        self.assertEqual(batch.prefix_lens, [0, 0])
        self.assertEqual(batch.extend_num_tokens, 7)
        self.assertTrue(
            torch.equal(batch.out_cache_loc, torch.arange(2, 9, dtype=torch.int64))
        )
        self.assertTrue(
            torch.equal(batch.encoder_out_cache_loc, torch.arange(2, dtype=torch.int64))
        )
        self.assertTrue(
            torch.equal(batch.seq_lens_cpu, torch.tensor([3, 4], dtype=torch.int64))
        )
        self.assertTrue(
            torch.equal(
                batch.extend_input_logprob_token_ids,
                torch.arange(2, 9, dtype=torch.int64),
            )
        )
        self.assertEqual(batch.extend_logprob_start_lens, [0, 0])
        self.assertIsNot(batch.prefix_lens, prefix_before)
        self.assertIsNot(batch.extend_lens, extend_before)
        self.assertIsNot(batch.extend_logprob_start_lens, logprob_start_before)
        _assert_snapshot_not_mutated(self, snapshot)


class _BeamTestRunner(types.SimpleNamespace):
    __hash__ = object.__hash__


class TestForwardBatchBeamTailLoRAIds(unittest.TestCase):
    """Decode batches carrying a beam tail must align lora_ids with batch_size
    so LoRA batch preparation covers the appended member rows."""

    def _build_decode_forward(self, reqs, seq_lens, num_rows):
        from sglang.srt.beam_search.batch_tail import append_beam_tail

        batch = ScheduleBatch(
            reqs=reqs,
            device="cpu",
            model_config=types.SimpleNamespace(
                is_encoder_decoder=False, is_matryoshka=False
            ),
            spec_algorithm=SpeculativeAlgorithm.NONE,
            forward_mode=ForwardMode.DECODE,
            input_ids=torch.zeros(num_rows, dtype=torch.int64),
            req_pool_indices=torch.arange(len(reqs), dtype=torch.int64),
            req_pool_indices_cpu=torch.arange(len(reqs), dtype=torch.int64),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int64),
            seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
            orig_seq_lens=torch.tensor(seq_lens, dtype=torch.int64),
            out_cache_loc=torch.arange(num_rows, dtype=torch.int64),
        )
        append_beam_tail(batch)

        runner = _BeamTestRunner(
            device="cpu",
            is_draft_worker=False,
            beam_trie_compact_enabled=False,
            model_config=types.SimpleNamespace(
                is_encoder_decoder=False,
                is_matryoshka=False,
                requires_mm_token_modalities=False,
                model_is_mrope=False,
                beam_trie_config=None,
                attention_arch=None,
            ),
            prefill_aware_swa=False,
            runner_ids=MagicMock(),
            decode_attention_backend_str="torch_native",
            prefill_attention_backend_str="torch_native",
            ngram_embedding_manager=types.SimpleNamespace(enabled=False),
            lora_manager=None,
            attn_backend=MagicMock(),
            attn_tp_sequence_sharded=lambda _: False,
            req_to_token_pool=types.SimpleNamespace(
                req_to_token=torch.zeros((16, 16), dtype=torch.int32)
            ),
            sliding_window_size=None,
            kv_cache_dtype=torch.float32,
            model=torch.nn.Sequential(),
        )
        with get_context().override_server_args(device="cpu"):
            return ForwardBatch.init_new(
                batch,
                runner,
                capture_hidden_mode=CaptureHiddenMode.NULL,
                return_hidden_states_before_norm=False,
            )

    def _make_beam_req(self, rid: str, beam_width: int, member_start: int) -> Req:
        from sglang.srt.beam_search.beam_group import BeamGroup

        group = BeamGroup(
            beam_width=beam_width, max_new_tokens=4, device="cpu", device_history=False
        )
        group.prompt_len = 5
        group.num_generated = 1
        group.member_rows_cpu = torch.arange(
            member_start, member_start + beam_width - 1, dtype=torch.int64
        )
        group.member_rows = group.member_rows_cpu
        req = Req(rid, "", array("q", range(5)), SamplingParams(max_new_tokens=4))
        req.beam_group = group
        req.lora_id = None
        return req

    def test_beam_tail_pads_lora_ids_for_chunked_sgmv_permutation(self):
        from sglang.srt.lora.backend.chunked_backend import ChunkedSgmvLoRABackend

        beam_req = self._make_beam_req("beam0", beam_width=8, member_start=1)
        fb = self._build_decode_forward([beam_req], seq_lens=[6], num_rows=8)

        self.assertEqual(fb.batch_size, 8)
        self.assertEqual(fb.lora_ids, [None] * 8)
        perm, weights_reordered = ChunkedSgmvLoRABackend._get_permutation(
            seq_weight_indices=[0] * len(fb.lora_ids), forward_batch=fb
        )
        self.assertEqual(perm.tolist(), list(range(8)))
        self.assertEqual(weights_reordered.tolist(), [0] * 8)

    def test_mixed_lora_and_beam_batch_keeps_adapter_on_non_beam_row_only(self):
        from sglang.srt.lora.backend.chunked_backend import ChunkedSgmvLoRABackend

        lora_req = Req("lora0", "", array("q", range(5)), SamplingParams())
        lora_req.lora_id = "adapter-a"
        beam_req = self._make_beam_req("beam0", beam_width=4, member_start=2)

        fb = self._build_decode_forward(
            [lora_req, beam_req], seq_lens=[6, 6], num_rows=5
        )

        self.assertEqual(fb.batch_size, 5)
        self.assertEqual(fb.lora_ids, ["adapter-a", None, None, None, None])
        weight_indices = [1 if uid == "adapter-a" else 0 for uid in fb.lora_ids]
        perm, weights_reordered = ChunkedSgmvLoRABackend._get_permutation(
            seq_weight_indices=weight_indices, forward_batch=fb
        )
        self.assertEqual(perm.tolist(), [1, 2, 3, 4, 0])
        self.assertEqual(weights_reordered.tolist(), [0, 0, 0, 0, 1])


if __name__ == "__main__":
    unittest.main()

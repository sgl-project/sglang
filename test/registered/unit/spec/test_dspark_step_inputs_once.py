import os
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")

_TRITON_OK = torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1"


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _bind(receiver, *methods):
    """Bind ``methods`` to ``receiver``, a namespace holding only the state they read,
    for a class whose constructor needs a server."""
    for method in methods:
        setattr(receiver, method.__name__, types.MethodType(method, receiver))
    return receiver


@unittest.skipUnless(_TRITON_OK, "needs CUDA or TRITON_INTERPRET=1")
class TestUniformVerifyWindowExtras(unittest.TestCase):
    """The one-launch verify window matches the separate positions add,
    cache-loc gather and anchor copy bit for bit."""

    def _run(self, *, bs, width, page_size, extras, relay=False):
        from sglang.kernels.ops.speculative.cache_locs import (
            assign_extend_cache_locs_uniform,
        )

        dev = _device()
        g = torch.Generator().manual_seed(bs * 100 + width)
        pool_len, num_pages = 256, 64
        req_to_token = torch.randint(
            0, num_pages * page_size, (bs + 3, pool_len), generator=g
        ).to(dev)
        req_pool_indices = torch.randperm(bs + 3, generator=g)[:bs].to(dev)
        seq_lens = torch.randint(0, pool_len - width, (bs,), generator=g).to(dev)
        full_v2p = torch.randperm(num_pages, generator=g).to(dev)
        swa_v2p = torch.randperm(num_pages, generator=g).to(dev)
        out = torch.empty(bs * width, dtype=torch.int64, device=dev)
        full_out = torch.empty_like(out)
        swa_out = torch.empty_like(out)
        positions = torch.full((bs, width), -7, dtype=torch.int64, device=dev)
        anchor = torch.full((bs, width + 2), -9, dtype=torch.int64, device=dev)
        bonus = torch.randint(0, 1000, (bs,), generator=g).to(dev)
        kw = (
            dict(
                positions_out=positions,
                anchor_src=bonus,
                anchor_out=anchor,
                anchor_stride=anchor.stride(0),
            )
            if extras
            else {}
        )
        if relay:
            # The verify relay holds this step's lengths and anchors at the requests'
            # pool slots; the launch fills seq_lens / bonus (poisoned here) from it.
            relay_seq_lens = torch.full((bs + 3,), -3, dtype=torch.int64, device=dev)
            relay_tokens = torch.full((bs + 3,), -4, dtype=torch.int64, device=dev)
            relay_seq_lens[req_pool_indices] = seq_lens
            relay_tokens[req_pool_indices] = bonus
            seq_lens = torch.full_like(seq_lens, -5)
            bonus = torch.full_like(bonus, -6)
            kw.update(
                anchor_src=bonus,
                relay_index=req_pool_indices,
                relay_seq_lens=relay_seq_lens,
                relay_output_tokens=relay_tokens,
            )
        assign_extend_cache_locs_uniform[(bs,)](
            req_pool_indices,
            req_to_token,
            seq_lens,
            out,
            pool_len,
            width,
            full_v2p=full_v2p,
            swa_v2p=swa_v2p,
            full_out=full_out,
            swa_out=swa_out,
            PAGE_SIZE=page_size,
            num_v_pages=num_pages,
            num_swa_pages=num_pages,
            **kw,
        )
        return dict(
            out=out,
            full_out=full_out,
            swa_out=swa_out,
            positions=positions,
            anchor=anchor,
            bonus=bonus,
            seq_lens=seq_lens,
            req_pool_indices=req_pool_indices,
            req_to_token=req_to_token,
        )

    def test_matches_separate_ops(self):
        for bs, width in ((1, 6), (5, 7), (64, 9)):
            for page_size in (1, 64):
                with self.subTest(bs=bs, width=width, page_size=page_size):
                    base = self._run(
                        bs=bs, width=width, page_size=page_size, extras=False
                    )
                    got = self._run(
                        bs=bs, width=width, page_size=page_size, extras=True
                    )
                    for k in ("out", "full_out", "swa_out"):
                        self.assertTrue(torch.equal(base[k], got[k]), k)
                    cols = torch.arange(width, device=got["seq_lens"].device)
                    ref_pos = got["seq_lens"].to(torch.int64).unsqueeze(1) + cols
                    self.assertTrue(torch.equal(got["positions"], ref_pos))
                    ref_loc = got["req_to_token"][
                        got["req_pool_indices"].unsqueeze(1), ref_pos
                    ].reshape(-1)
                    self.assertTrue(torch.equal(got["out"], ref_loc))
                    self.assertTrue(torch.equal(got["anchor"][:, 0], got["bonus"]))
                    self.assertTrue(bool((got["anchor"][:, 1:] == -9).all()))

    def test_relay_inputs_match_gathered_inputs(self):
        """Reading the lengths and anchors from the relay gives what the FutureMap's
        gathers would have, and writes those gathers' outputs."""
        for bs, width in ((1, 6), (5, 7), (64, 9)):
            for page_size in (1, 64):
                with self.subTest(bs=bs, width=width, page_size=page_size):
                    base = self._run(
                        bs=bs, width=width, page_size=page_size, extras=True
                    )
                    got = self._run(
                        bs=bs,
                        width=width,
                        page_size=page_size,
                        extras=True,
                        relay=True,
                    )
                    for k in (
                        "out",
                        "full_out",
                        "swa_out",
                        "positions",
                        "anchor",
                        "seq_lens",
                        "bonus",
                    ):
                        self.assertTrue(torch.equal(base[k], got[k]), k)


class TestDraftSamplerVerifyIds(unittest.TestCase):
    """The folded draft tail writes [anchor | draft tokens], as the eager concat."""

    def _run_tail(self, strategy_writes_ids):
        from sglang.srt.speculative.dspark_components.dspark_draft import DraftParams
        from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
            DsparkDraftSampler,
        )

        bs, gamma, max_bs, hidden = 3, 4, 5, 8
        s = DsparkDraftSampler.__new__(DsparkDraftSampler)
        s.gamma, s.max_bs = gamma, max_bs
        s.sample_from_anchor, s.query_token_num = True, gamma
        s.out = torch.zeros(max_bs * gamma, dtype=torch.int64)
        s.verify_ids = torch.full((max_bs, gamma + 1), -1, dtype=torch.int64)
        s.confidence_out = None
        s.acceptance_estimator = None
        s.sampling_params_table = SimpleNamespace(
            values=torch.zeros(0),  # a CPU table keeps the eager resolve path
            temperatures=lambda slots: torch.ones(slots.shape[0]),
            top_ks=lambda slots: torch.ones(slots.shape[0], dtype=torch.int32),
        )
        s._force_greedy = SimpleNamespace(flag=torch.zeros(1, dtype=torch.bool))
        s.params = DraftParams(
            temperatures=torch.ones(max_bs),
            greedy_mask=torch.ones(max_bs, dtype=torch.bool),
            step_temperatures=torch.zeros(max_bs),
        )
        draft = torch.arange(bs * gamma, dtype=torch.int64).view(bs, gamma) + 100

        def step(model_hidden, anchor):
            s.out[: bs * gamma].copy_(draft.reshape(-1))
            return draft, None

        s._draft_strategy = SimpleNamespace(
            run=lambda **kw: step(kw["model_hidden"], kw["anchor_tokens"]),
            writes_verify_ids=lambda batch_size: strategy_writes_ids,
        )
        input_ids = torch.arange(bs * gamma, dtype=torch.int64) * 3
        s(
            torch.zeros(bs * gamma, hidden),
            input_ids,
            torch.zeros(bs, dtype=torch.int64),
        )
        return s, input_ids.view(bs, gamma)[:, :1], draft

    def test_tail_writes_verify_ids(self):
        """The strategy leaves the ids to the tail, which concats them."""
        s, anchor, draft = self._run_tail(strategy_writes_ids=False)
        bs = anchor.shape[0]
        self.assertTrue(
            torch.equal(s.verify_ids[:bs], torch.cat([anchor, draft], dim=1))
        )
        self.assertTrue(bool((s.verify_ids[bs:] == -1).all()))

    def test_tail_skips_ids_the_strategy_writes(self):
        """A megakernel step writes the ids itself: the tail leaves the buffer."""
        s, _, _ = self._run_tail(strategy_writes_ids=True)
        self.assertTrue(bool((s.verify_ids == -1).all()))


class _Written:
    def __init__(self):
        self.records = 0

    def record(self):
        self.records += 1


class _Stream:
    def __init__(self):
        self.waited = []

    def wait_event(self, event):
        self.waited.append(event)


@unittest.skipUnless(_TRITON_OK, "needs CUDA or TRITON_INTERPRET=1")
class TestDraftSlots(unittest.TestCase):
    """The draft graph input slots the step-input launch writes hold what the draft
    replay's copy would have put there:
    the anchor rows, the window's first draft_len positions and write ids, the pool
    indices and the lengths (from the relay too), bit for bit, in the slots' dtypes."""

    def _run(self, *, bs, width, draft_len, relay, loc_dtype, seq_dtype):
        from sglang.kernels.ops.speculative.cache_locs import (
            DraftSlots,
            assign_extend_cache_locs_uniform_func,
        )

        dev = _device()
        g = torch.Generator().manual_seed(bs * 1000 + width * 10 + draft_len)
        pool_len = 512
        req_to_token = torch.randint(
            0, 1 << 20, (bs + 3, pool_len), generator=g, dtype=torch.int32
        ).to(dev)
        req_pool_indices = torch.randperm(bs + 3, generator=g)[:bs].to(dev)
        seq_lens = torch.randint(0, pool_len - width, (bs,), generator=g).to(dev)
        bonus = torch.randint(0, 1000, (bs,), generator=g).to(dev)
        mask_id = 77
        anchor = torch.full((bs, draft_len), mask_id, dtype=torch.int64, device=dev)
        positions = torch.empty((bs, width), dtype=torch.int64, device=dev)
        # Larger than the rows (the graph's max-bs buffers), poisoned past them.
        n = bs * draft_len
        slots = DraftSlots(
            input_ids=torch.full((n + 5,), -1, dtype=torch.int64, device=dev)[:n],
            positions=torch.full((n + 5,), -1, dtype=torch.int64, device=dev)[:n],
            out_cache_loc=torch.full((n + 5,), -1, dtype=loc_dtype, device=dev)[:n],
            req_pool_indices=torch.full((bs + 2,), -1, dtype=torch.int64, device=dev)[
                :bs
            ],
            seq_lens=torch.full((bs + 2,), -1, dtype=seq_dtype, device=dev)[:bs],
        )
        kw = {}
        start = seq_lens.clone()
        anchor_src = bonus.clone()
        if relay:
            relay_seq_lens = torch.full((bs + 3,), -3, dtype=torch.int64, device=dev)
            relay_tokens = torch.full((bs + 3,), -4, dtype=torch.int64, device=dev)
            relay_seq_lens[req_pool_indices] = seq_lens
            relay_tokens[req_pool_indices] = bonus
            start = torch.full_like(seq_lens, -5)
            anchor_src = torch.full_like(bonus, -6)
            kw = dict(
                relay_index=req_pool_indices,
                relay_seq_lens=relay_seq_lens,
                relay_output_tokens=relay_tokens,
            )
        out = assign_extend_cache_locs_uniform_func(
            req_pool_indices=req_pool_indices,
            req_to_token=req_to_token,
            start_offset=start,
            batch_size=bs,
            draft_token_num=width,
            device=dev,
            positions_out=positions,
            anchor_src=anchor_src,
            anchor_out=anchor,
            draft_slots=slots,
            **kw,
        )
        return out, positions, anchor, start, req_pool_indices, slots

    def test_slots_equal_the_replay_copy(self):
        for bs, width, draft_len in ((1, 6, 6), (3, 7, 6), (8, 7, 7), (64, 9, 4)):
            for relay in (False, True):
                for loc_dtype, seq_dtype in (
                    (torch.int64, torch.int64),
                    (torch.int32, torch.int32),
                ):
                    with self.subTest(
                        bs=bs, width=width, q=draft_len, relay=relay, loc=loc_dtype
                    ):
                        out, positions, anchor, seq, req, slots = self._run(
                            bs=bs,
                            width=width,
                            draft_len=draft_len,
                            relay=relay,
                            loc_dtype=loc_dtype,
                            seq_dtype=seq_dtype,
                        )
                        # The draft batch's tensors as the eager path builds them,
                        # copied into the slots' dtypes as the replay's fill does.
                        ref = dict(
                            input_ids=anchor.flatten(),
                            positions=positions[:, :draft_len].reshape(-1),
                            out_cache_loc=out.view(bs, width)[:, :draft_len]
                            .reshape(-1)
                            .to(loc_dtype),
                            req_pool_indices=req,
                            seq_lens=seq.to(seq_dtype),
                        )
                        fields = slots._asdict()
                        for name, want in ref.items():
                            got = fields[name]
                            self.assertEqual(got.dtype, want.dtype, name)
                            self.assertTrue(torch.equal(got, want), name)
                        self.assertTrue(bool((anchor[:, 1:] == 77).all()))


class TestFusedStepInputsRelay(unittest.TestCase):
    """With an adopted verify relay, an eligible decode step's resolve leaves
    seq_lens and the bonus to the step-input launch,
    every other step gathers them; a step that does not run the launch gathers them
    from the same relay rows (worker) or, never consumed, after the launch (fence)."""

    def setUp(self):
        from unittest import mock

        from sglang.srt.managers import overlap_utils

        # CI turns on the debug consume check and AMD runners are HIP, both of which
        # keep the gathers; patched off here (the HIP case patches it back on).
        for name in ("_DEBUG_ASSERT", "_is_hip"):
            patcher = mock.patch.object(overlap_utils, name, False)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _future_map(self, **overrides):
        from sglang.srt.managers import overlap_utils
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        pool_size = 10
        fm = overlap_utils.FutureMap(
            device=torch.device("cpu"),
            spec_algo=SpeculativeAlgorithm.DSPARK,
            req_to_token_pool=SimpleNamespace(req_to_token=torch.zeros(pool_size, 1)),
            needs_cpu_seq_lens=False,
        )
        fm.new_seq_lens_buf = torch.arange(pool_size, dtype=torch.int64) + 100
        fm.output_tokens_buf = torch.arange(pool_size, dtype=torch.int64) + 500
        fm._relay = object()  # an adopted verify relay
        fm.fused_step_inputs = True
        fm._seq_lens_written = _Written()
        for k, v in overrides.items():
            setattr(fm, k, v)
        return fm

    def _batch(self, *, mode=None, extend_in_batch=False):
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2

        draft_input = DFlashDraftInputV2.create_idle_input(device=torch.device("cpu"))
        draft_input.future_indices = torch.tensor([7, 2, 5])
        return SimpleNamespace(
            spec_info=draft_input,
            forward_mode=ForwardMode.DECODE if mode is None else mode,
            is_extend_in_batch=extend_in_batch,
            seq_lens=None,
            seq_lens_cpu=torch.tensor([1, 1, 1]),
            seq_lens_sum=3,
        )

    def test_eligible_decode_defers_both_gathers(self):
        fm = self._future_map()
        batch = self._batch()
        draft_input = batch.spec_info
        fm.resolve_seq_lens_cpu(batch)
        fm._resolve_spec_extras(batch)
        relay = draft_input.seq_lens_relay
        self.assertIsNotNone(relay)
        self.assertIs(batch.seq_lens, relay.out)
        self.assertIs(relay.source, fm.new_seq_lens_buf)
        self.assertIsNone(batch.seq_lens_cpu)
        self.assertIsNone(batch.seq_lens_sum)
        self.assertIs(draft_input.bonus_relay, fm.output_tokens_buf)
        self.assertEqual(draft_input.bonus_tokens.shape, (3,))

        # What the launch (or the worker's eager gather) writes: the map's gathers.
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            DSparkWorkerV2,
        )

        DSparkWorkerV2._gather_step_inputs_now(
            SimpleNamespace(num_eager_step_input_gathers=0), batch
        )
        self.assertEqual(batch.seq_lens.tolist(), [107, 102, 105])
        self.assertEqual(draft_input.bonus_tokens.tolist(), [507, 502, 505])
        self.assertIsNone(draft_input.seq_lens_relay)
        self.assertIsNone(draft_input.bonus_relay)
        self.assertEqual(fm._seq_lens_written.records, 1)

        stream = _Stream()
        fm.fence_seq_lens(stream)
        self.assertEqual(stream.waited, [fm._seq_lens_written])
        # Once per deferred step.
        fm.fence_seq_lens(stream)
        self.assertEqual(len(stream.waited), 1)

    def test_unconsumed_seq_lens_are_gathered_at_the_fence(self):
        fm = self._future_map()
        batch = self._batch()
        fm.resolve_seq_lens_cpu(batch)
        stream = _Stream()
        fm.fence_seq_lens(stream)
        self.assertEqual(batch.seq_lens.tolist(), [107, 102, 105])
        self.assertIsNone(batch.spec_info.seq_lens_relay)
        self.assertEqual(stream.waited, [fm._seq_lens_written])

    def test_ineligible_steps_gather(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        cases = {
            "prepare_once_off": (dict(fused_step_inputs=False), {}, False),
            "no_relay": (dict(_relay=None), {}, False),
            "host_mirror": (dict(needs_cpu_seq_lens=True), {}, True),
            "confidence_relay": (dict(needs_confidence_relay=True), {}, True),
            "topk_relay": (dict(need_topk=True), {}, None),
            "extend_in_batch": ({}, dict(extend_in_batch=True), True),
            "not_decode": ({}, dict(mode=ForwardMode.EXTEND), False),
        }
        from unittest import mock

        from sglang.srt.managers import overlap_utils

        cases["hip"] = ({}, {}, True)
        for name, (fm_kw, batch_kw, bonus_deferred) in cases.items():
            with (
                self.subTest(name),
                mock.patch.object(overlap_utils, "_is_hip", name == "hip"),
            ):
                fm = self._future_map(**fm_kw)
                batch = self._batch(**batch_kw)
                if name == "host_mirror":
                    # The host mirror path pulls through the private D2H stream.
                    fm.fwd_prepare_d2h_stream = None
                fm.resolve_seq_lens_cpu(batch)
                self.assertIsNone(batch.spec_info.seq_lens_relay)
                self.assertEqual(batch.seq_lens.tolist(), [107, 102, 105])
                self.assertIsNone(fm._pending_seq_lens)
                if bonus_deferred is None:
                    continue
                fm._resolve_spec_extras(batch)
                if bonus_deferred:
                    self.assertIs(batch.spec_info.bonus_relay, fm.output_tokens_buf)
                else:
                    self.assertIsNone(batch.spec_info.bonus_relay)
                    self.assertEqual(
                        batch.spec_info.bonus_tokens.tolist(), [507, 502, 505]
                    )


class TestRelayStepInputConsumers(unittest.TestCase):
    """Who consumes the deferred step inputs: a round takes the relay for its
    step-input launch or has them gathered (_take_step_input_relay), the launch notes
    the relay it read (_note_relay_step_inputs), and a round handed to a bound DSpark
    runtime that does not take them gets them gathered first, since it reads
    batch.seq_lens and the bonus as given."""

    @staticmethod
    def _deferred(*, seq_lens=True, bonus=True):
        from sglang.srt.managers import overlap_utils
        from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2

        draft_input = DFlashDraftInputV2.create_idle_input(device=torch.device("cpu"))
        draft_input.future_indices = torch.tensor([7, 2, 5])
        draft_input.bonus_tokens = torch.zeros(3, dtype=torch.int64)
        out = torch.zeros(3, dtype=torch.int64)
        written = _Written()
        if seq_lens:
            draft_input.seq_lens_relay = overlap_utils.SeqLensRelay(
                source=torch.arange(10, dtype=torch.int64) + 100,
                index=draft_input.future_indices,
                out=out,
                written=written,
            )
        if bonus:
            draft_input.bonus_relay = torch.arange(10, dtype=torch.int64) + 500
        return draft_input, out, written

    def _take(self, draft_input, seq_lens, *, launches):
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            DSparkWorkerV2,
        )

        worker = _bind(
            SimpleNamespace(num_eager_step_input_gathers=0),
            DSparkWorkerV2._gather_step_inputs_now,
        )
        batch = SimpleNamespace(spec_info=draft_input, seq_lens=seq_lens)
        relay = DSparkWorkerV2._take_step_input_relay(worker, batch, launches=launches)
        self.assertIsNone(draft_input.seq_lens_relay)
        self.assertIsNone(draft_input.bonus_relay)
        return relay, worker.num_eager_step_input_gathers

    def test_a_round_that_launches_takes_the_relay(self):
        for seq_lens, bonus in ((True, True), (True, False), (False, True)):
            with self.subTest(seq_lens=seq_lens, bonus=bonus):
                draft_input, out, written = self._deferred(
                    seq_lens=seq_lens, bonus=bonus
                )
                seq_lens_relay = draft_input.seq_lens_relay
                bonus_relay = draft_input.bonus_relay
                relay, gathers = self._take(draft_input, out, launches=True)
                self.assertIs(relay.index, draft_input.future_indices)
                self.assertIs(relay.seq_lens, seq_lens_relay)
                self.assertIs(relay.bonus, bonus_relay)
                # nothing gathered: the launch reads the relay rows
                self.assertEqual(gathers, 0)
                self.assertEqual(out.tolist(), [0, 0, 0])
                self.assertEqual(draft_input.bonus_tokens.tolist(), [0, 0, 0])
                self.assertEqual(written.records, 0)

    def test_other_rounds_get_the_inputs_gathered(self):
        # no step-input launch; or batch.seq_lens not the relay's output
        for launches, own_out in ((False, True), (True, False)):
            with self.subTest(launches=launches, own_out=own_out):
                draft_input, out, written = self._deferred()
                seq_lens = out if own_out else torch.zeros(3, dtype=torch.int64)
                relay, gathers = self._take(draft_input, seq_lens, launches=launches)
                self.assertIsNone(relay)
                self.assertEqual(gathers, 1)
                self.assertEqual(out.tolist(), [107, 102, 105])
                self.assertEqual(draft_input.bonus_tokens.tolist(), [507, 502, 505])
                self.assertEqual(written.records, 1)

    def test_nothing_deferred_takes_nothing(self):
        for launches in (True, False):
            with self.subTest(launches=launches):
                draft_input, out, _ = self._deferred(seq_lens=False, bonus=False)
                self.assertEqual(
                    self._take(draft_input, out, launches=launches), (None, 0)
                )

    def test_a_runtime_round_gets_the_inputs_gathered_first(self):
        from sglang.srt.managers import overlap_utils
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            DSparkWorkerV2,
        )

        draft_input = DFlashDraftInputV2.create_idle_input(device=torch.device("cpu"))
        draft_input.future_indices = torch.tensor([7, 2, 5])
        draft_input.bonus_tokens = torch.zeros(3, dtype=torch.int64)
        out = torch.zeros(3, dtype=torch.int64)
        written = _Written()
        draft_input.seq_lens_relay = overlap_utils.SeqLensRelay(
            source=torch.arange(10, dtype=torch.int64) + 100,
            index=draft_input.future_indices,
            out=out,
            written=written,
        )
        draft_input.bonus_relay = torch.arange(10, dtype=torch.int64) + 500
        batch = SimpleNamespace(
            spec_info=draft_input,
            forward_mode=ForwardMode.DECODE,
            is_extend_in_batch=False,
            seq_lens=out,
        )
        seen = []

        class _Runtime:
            def decode_round(self, batch, *, on_publish):
                seen.append(
                    (batch.seq_lens.tolist(), draft_input.bonus_tokens.tolist())
                )
                return "result"

        worker = _bind(
            SimpleNamespace(
                _hosts_draft=True,
                _runtime=_Runtime(),
                _runtime_gathers_step_inputs=False,
                _runtime_waits_for_readback=False,
                _result_readback=None,
                num_eager_step_input_gathers=0,
            ),
            DSparkWorkerV2._gather_step_inputs_now,
            DSparkWorkerV2._wait_result_readback,
        )
        self.assertEqual(
            DSparkWorkerV2.forward_batch_generation(worker, batch), "result"
        )
        self.assertEqual(seen, [([107, 102, 105], [507, 502, 505])])
        self.assertIsNone(draft_input.seq_lens_relay)
        self.assertIsNone(draft_input.bonus_relay)
        self.assertEqual(written.records, 1)

    def test_note_records_the_seq_lens_written_event(self):
        from sglang.srt.speculative.dspark_components.dspark_planner import (
            StepInputRelay,
        )
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            DSparkWorkerV2,
        )

        worker = SimpleNamespace(num_relay_bonus_steps=0, num_relay_seq_lens_steps=0)
        written = _Written()
        index = torch.tensor([1])
        DSparkWorkerV2._note_relay_step_inputs(
            worker,
            StepInputRelay(
                index=index, seq_lens=SimpleNamespace(written=written), bonus=object()
            ),
        )
        self.assertEqual(written.records, 1)
        self.assertEqual(worker.num_relay_seq_lens_steps, 1)
        self.assertEqual(worker.num_relay_bonus_steps, 1)
        DSparkWorkerV2._note_relay_step_inputs(
            worker, StepInputRelay(index=index, seq_lens=None, bonus=object())
        )
        self.assertEqual(written.records, 1)
        self.assertEqual(worker.num_relay_bonus_steps, 2)


class TestStockRoundTakesTheDraftSlots(unittest.TestCase):
    """The stock round asks the proposer for the draft graph's input slots and hands
    them to its step-input launch (prepare-once, no DP coordination plan), and the
    replay's load then copies nothing into a slot its source already is."""

    class _Stop(Exception):
        pass

    def _alloc_kwargs(self, *, prepare_once=True, plan=None):
        from unittest import mock

        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
        from sglang.srt.speculative.dspark_components import dspark_worker_v2
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            DSparkWorkerV2,
        )

        seen, asked = [], []
        slots = object()

        def alloc(**kw):
            seen.append(kw)
            raise self._Stop

        stream = SimpleNamespace(wait_event=lambda e: None)
        for target, name, value in (
            (dspark_worker_v2, "alloc_verify_window", alloc),
            (
                dspark_worker_v2,
                "get_parallel",
                lambda: SimpleNamespace(attn_dp_enabled=True, attn_dp_rank=0),
            ),
            (
                torch,
                "get_device_module",
                mock.Mock(return_value=SimpleNamespace(current_stream=lambda: stream)),
            ),
            (torch.Tensor, "record_stream", lambda *a: None),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        worker = _bind(
            SimpleNamespace(
                device="cpu",
                _prepare_inputs_once=prepare_once,
                _draft_is_moe=False,
                _compact_attention_dp=False,
                verify_num_draft_tokens=3,
                _block_pos_offsets=torch.arange(3),
                model_runner=SimpleNamespace(),
                _observers=SimpleNamespace(begin_step=lambda: None),
                target_worker=SimpleNamespace(
                    model_runner=SimpleNamespace(model=object())
                ),
                draft_parallel_layout=SimpleNamespace(local_dp=False),
                _proposer=SimpleNamespace(
                    draft_block_ids_view=lambda bs, device: torch.zeros(
                        bs, 3, dtype=torch.long
                    ),
                    fused_input_slots=lambda **kw: asked.append(kw) or slots,
                ),
                num_eager_step_input_gathers=0,
            ),
            DSparkWorkerV2._gather_step_inputs_now,
            DSparkWorkerV2._take_step_input_relay,
        )
        lens = torch.tensor([5, 7])
        batch = SimpleNamespace(
            spec_info=DFlashDraftInputV2.create_idle_input(device="cpu"),
            forward_mode=ForwardMode.DECODE,
            is_extend_in_batch=False,
            seq_lens=lens,
            seq_lens_cpu=lens,
            req_pool_indices=torch.tensor([1, 2]),
            global_num_tokens=[2, 2],
        )
        batch.spec_info.bonus_tokens = torch.tensor([3, 4])
        with self.assertRaises(self._Stop):
            DSparkWorkerV2._forward_decode(
                worker, batch, on_publish=None, coordination_plan=plan
            )
        (kw,) = seen
        return kw, asked, slots, batch

    def test_an_eligible_round_hands_its_launch_the_slots(self):
        kw, asked, slots, batch = self._alloc_kwargs()
        self.assertIs(kw["draft_slots"], slots)
        self.assertIsNotNone(kw["anchor_ids"])
        (ask,) = asked
        self.assertEqual(ask["bs"], 2)
        self.assertIs(ask["req_pool_indices"], batch.req_pool_indices)
        self.assertIs(ask["seq_lens"], batch.seq_lens)

    def test_other_rounds_keep_the_copies(self):
        plan = SimpleNamespace(apply=lambda *a, **kw: None)
        for name, kwargs in (
            ("prepare_once_off", dict(prepare_once=False)),
            ("coordination_plan", dict(plan=plan)),
        ):
            with self.subTest(name):
                kw, asked, _, _ = self._alloc_kwargs(**kwargs)
                self.assertIsNone(kw["draft_slots"])
                self.assertEqual(asked, [])

    def test_the_load_copies_nothing_into_a_slot_its_source_is(self):
        from unittest import mock

        from sglang.srt.model_executor.cuda_graph_buffer_registry import (
            build_decode_registry,
        )
        from sglang.srt.runtime_context import get_parallel
        from sglang.srt.speculative.dspark_components.dspark_draft import (
            FUSED_INPUT_SLOTS,
        )

        self.enterContext(get_parallel().override(max_ep_size=None, num_dp_ranks=1))
        bs, width = 3, 4
        registry = build_decode_registry(
            device=torch.device("cpu"),
            max_bs=8,
            max_num_token=8 * width,
            seq_len_fill_value=1,
            cache_loc_dtype=torch.int64,
            share_pool=False,
        )
        rows = {"req_pool_indices": bs, "seq_lens": bs}
        views = {
            name: registry.get_slot(name).buffer[: rows.get(name, bs * width)]
            for name in FUSED_INPUT_SLOTS
        }
        for name in FUSED_INPUT_SLOTS:
            self.assertTrue(registry.has_slot(name), name)

        def load(fields):
            copied = []
            real_copy = torch.Tensor.copy_
            depth = [0]

            def copy_(dst, src, *a, **kw):
                # count the load's own copies: a copy_ that re-enters Tensor.copy_
                # (a wrapped implementation) is still one copy
                if not depth[0]:
                    copied.append(dst.data_ptr())
                depth[0] += 1
                try:
                    return real_copy(dst, src, *a, **kw)
                finally:
                    depth[0] -= 1

            fb = SimpleNamespace(**fields)
            with mock.patch.object(torch.Tensor, "copy_", copy_):
                registry.fill_from(
                    fb,
                    raw_bs=bs,
                    padded_bs=bs,
                    raw_num_tokens=bs * width,
                    padded_num_tokens=bs * width,
                )
            ptrs = {v.data_ptr() for v in views.values()}
            return [p for p in copied if p in ptrs]

        # Fresh tensors are copied in; the slots' own views are not.
        fresh = {name: torch.ones_like(v) for name, v in views.items()}
        self.assertEqual(len(load(fresh)), len(FUSED_INPUT_SLOTS))
        self.assertEqual(load(views), [])


class TestFusedInputSlotsRunner(unittest.TestCase):
    """DraftBlockProposer.fused_input_slots asks the draft's decode runner for slots
    only when that runner is a decode graph runner."""

    Q = 4

    def _ask(self, graph_runner, bs):
        from sglang.srt.speculative.dspark_components.dspark_draft import (
            DraftBlockProposer,
        )

        proposer = SimpleNamespace(
            query_token_num=self.Q,
            draft_model_runner=SimpleNamespace(
                decode_cuda_graph_runner=graph_runner,
                runner_ids=SimpleNamespace(
                    space=lambda kind: SimpleNamespace(write=None)
                ),
            ),
        )
        return DraftBlockProposer.fused_input_slots(
            proposer,
            bs=bs,
            req_pool_indices=torch.zeros(bs, dtype=torch.int64),
            seq_lens=torch.zeros(bs, dtype=torch.int64),
        )

    def test_the_eager_runner_of_a_server_without_decode_graphs_gives_none(self):
        # --disable-cuda-graph / --disable-decode-cuda-graph: SGLang installs its
        # EagerRunner as the decode runner; it has no captured sizes or slots.
        from unittest import mock

        from sglang.srt.model_executor.runner.eager_runner import EagerRunner

        self.assertIsNone(self._ask(mock.NonCallableMock(spec=EagerRunner), bs=2))
        self.assertIsNone(self._ask(None, bs=2))

    def test_a_decode_graph_runner_gives_its_slots_at_a_captured_size(self):
        from unittest import mock

        from sglang.srt.model_executor.runner import DecodeCudaGraphRunner

        max_bs = 8
        rows = {"input_ids", "positions", "out_cache_loc"}
        buffers = {
            name: torch.zeros(
                max_bs * (self.Q if name in rows else 1), dtype=torch.int64
            )
            for name in (
                "input_ids",
                "positions",
                "out_cache_loc",
                "req_pool_indices",
                "seq_lens",
            )
        }
        # a decode graph runner by type, with the captured state the ask reads
        graph_runner = mock.NonCallableMock(
            spec=DecodeCudaGraphRunner,
            capture_bs=[1, 2, 4, 8],
            require_mlp_tp_gather=False,
            enable_two_batch_overlap=False,
            ragged_verify_mode=False,
            captured_req_width=self.Q,
            buffer_registry=SimpleNamespace(
                has_slot=lambda name: name in buffers,
                get_slot=lambda name: SimpleNamespace(buffer=buffers[name]),
            ),
        )

        slots = self._ask(graph_runner, bs=2)
        self.assertIsNotNone(slots)
        for name, view in slots._asdict().items():
            if name in ("req_pool_indices", "seq_lens"):
                self.assertEqual(view.numel(), 2, name)
            else:
                self.assertEqual(view.data_ptr(), buffers[name].data_ptr(), name)
                self.assertEqual(view.numel(), 2 * self.Q, name)
        self.assertIsNone(self._ask(graph_runner, bs=3))


class TestFusedRelayBonusGather(unittest.TestCase):
    """_bonus_before_publish and _take_bonus_tokens gate when the bonus gather can
    fuse into the schedule-stream seq_lens gather behind publish_ready."""

    def test_bonus_before_publish_and_take_bonus_tokens(self):
        from sglang.srt.managers import overlap_utils
        from sglang.srt.runtime_context import get_context
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        device = torch.device(_device())
        pool = SimpleNamespace(req_to_token=torch.zeros(10, 1, device=device))
        relay = overlap_utils.FutureRelayBuffers(req_pool_size=10, device=device)
        with patch.object(overlap_utils, "_offered_relay", relay):
            fm = overlap_utils.FutureMap(
                device=device,
                spec_algo=SpeculativeAlgorithm.NONE,
                req_to_token_pool=pool,
            )
        fm.publish_ready = object()
        batch = SimpleNamespace(prefill_input_ids_cpu=None)
        idx = torch.tensor([3, 7], device=device)
        marked_bonus = torch.tensor([-1, -1], device=device)

        relay.published_bonus = marked_bonus
        fm.stash(idx, overlap_utils.RelayPayload(bonus_tokens=marked_bonus))
        self.assertTrue(fm._bonus_before_publish)
        with get_context().override_server_args(disable_overlap_schedule=False):
            self.assertTrue(fm._gathers_bonus_with_seq_lens(batch))
        with get_context().override_server_args(disable_overlap_schedule=True):
            self.assertFalse(fm._gathers_bonus_with_seq_lens(batch))

        eager_bonus = torch.tensor([501, 601], device=device)
        fm.stash(idx, overlap_utils.RelayPayload(bonus_tokens=eager_bonus))
        self.assertFalse(fm._bonus_before_publish)

        relay.published_bonus = marked_bonus
        fm.stash(idx, overlap_utils.RelayPayload(bonus_tokens=marked_bonus))
        self.assertTrue(fm._bonus_before_publish)
        fm.stash_bonus_tokens(idx, torch.tensor([502, 602], device=device))
        self.assertFalse(fm._bonus_before_publish)

        pregathered = torch.tensor([999, 888], device=device)
        fm._pregathered_bonus = (idx, pregathered)
        self.assertIs(fm._take_bonus_tokens(idx), pregathered)
        self.assertIsNone(fm._pregathered_bonus)

        fm._pregathered_bonus = (idx, pregathered)
        taken = fm._take_bonus_tokens(idx.clone())
        self.assertIsNot(taken, pregathered)
        self.assertEqual(taken.tolist(), [502, 602])
        self.assertIsNone(fm._pregathered_bonus)


if __name__ == "__main__":
    unittest.main()

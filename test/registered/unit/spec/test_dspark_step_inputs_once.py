import os
import unittest
from types import SimpleNamespace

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

    def test_tail_writes_verify_ids(self):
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
            run=lambda **kw: step(kw["model_hidden"], kw["anchor_tokens"])
        )
        input_ids = torch.arange(bs * gamma, dtype=torch.int64) * 3
        s(
            torch.zeros(bs * gamma, hidden),
            input_ids,
            torch.zeros(bs, dtype=torch.int64),
        )
        anchor = input_ids.view(bs, gamma)[:, :1]
        self.assertTrue(
            torch.equal(s.verify_ids[:bs], torch.cat([anchor, draft], dim=1))
        )
        self.assertTrue(bool((s.verify_ids[bs:] == -1).all()))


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

        pool_size = 10
        fm = overlap_utils.FutureMap.__new__(overlap_utils.FutureMap)
        fm.device = torch.device("cpu")
        fm.spec_algo = SimpleNamespace(is_ngram=lambda: False)
        fm.new_seq_lens_buf = torch.arange(pool_size, dtype=torch.int64) + 100
        fm.output_tokens_buf = torch.arange(pool_size, dtype=torch.int64) + 500
        fm._relay = object()
        fm._deferred_relay = None
        fm.fused_step_inputs = True
        fm.needs_cpu_seq_lens = fm.needs_confidence_relay = False
        fm.need_topk = fm.need_hidden_states = False
        fm.draft_probs_buf = fm.dsa_topk_indices_buf = None
        fm.publish_ready = None
        fm._publish_fresh = False
        fm._seq_lens_written = _Written()
        fm._pending_seq_lens = None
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

        worker = DSparkWorkerV2.__new__(DSparkWorkerV2)
        worker._gather_step_inputs_now(batch)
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
    """Who consumes the deferred step inputs: the step-input launch notes the relay
    it read (_note_relay_step_inputs), and a round handed to a bound DSpark runtime
    gets them gathered first, since it reads batch.seq_lens and the bonus as given."""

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

        worker = DSparkWorkerV2.__new__(DSparkWorkerV2)
        worker._hosts_draft = True
        worker._runtime = _Runtime()
        self.assertEqual(worker.forward_batch_generation(batch), "result")
        self.assertEqual(seen, [([107, 102, 105], [507, 502, 505])])
        self.assertIsNone(draft_input.seq_lens_relay)
        self.assertIsNone(draft_input.bonus_relay)
        self.assertEqual(written.records, 1)

    def test_note_records_the_seq_lens_written_event(self):
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            DSparkWorkerV2,
        )

        worker = DSparkWorkerV2.__new__(DSparkWorkerV2)
        written = _Written()
        worker._note_relay_step_inputs(
            seq_lens_relay=SimpleNamespace(written=written), bonus_relay=object()
        )
        self.assertEqual(written.records, 1)
        self.assertEqual(worker.num_relay_seq_lens_steps, 1)
        self.assertEqual(worker.num_relay_bonus_steps, 1)
        worker._note_relay_step_inputs(seq_lens_relay=None, bonus_relay=object())
        self.assertEqual(written.records, 1)
        self.assertEqual(worker.num_relay_bonus_steps, 2)


if __name__ == "__main__":
    unittest.main()

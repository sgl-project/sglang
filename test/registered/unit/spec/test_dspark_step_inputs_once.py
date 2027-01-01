import os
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


@unittest.skipUnless(_TRITON_OK, "needs CUDA or TRITON_INTERPRET=1")
class TestUniformVerifyWindowExtras(unittest.TestCase):
    """The one-launch verify window matches the separate positions add,
    cache-loc gather and anchor copy bit for bit."""

    def _run(self, *, bs, width, page_size, extras):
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

        pregathered = torch.tensor([999, 888], device=device)
        fm._pregathered_bonus = (idx, pregathered)
        self.assertIs(fm._take_bonus_tokens(idx), pregathered)
        self.assertIsNone(fm._pregathered_bonus)

        fm._pregathered_bonus = (idx, pregathered)
        taken = fm._take_bonus_tokens(idx.clone())
        self.assertIsNot(taken, pregathered)
        self.assertEqual(taken.tolist(), [501, 601])
        self.assertIsNone(fm._pregathered_bonus)


class TestPregatheredRelayRows(unittest.TestCase):
    """A stream-ordered resolve takes the fresh new seq lens and bonus tensors the last
    step published for the same req_pool_indices, and gathers in every other case."""

    def _map(self):
        from sglang.srt.managers import overlap_utils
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
        fm.publish_ready = SimpleNamespace(
            record=lambda: None, synchronize=lambda: None, wait=lambda: None
        )
        fm.needs_cpu_seq_lens = False
        return fm, relay, device

    def _publish(self, fm, idx, seq):
        """A speculative forward's publish, which arms the event a resolve consumes."""
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        with patch.object(fm, "spec_algo", SpeculativeAlgorithm.DSPARK):
            fm.publish(idx, seq)

    def _step(self, fm, relay, idx, seq, bonus, static=False):
        """A step that wrote its rows of the relay buffers and published them."""
        from sglang.srt.managers import overlap_utils

        relay.published_seq_lens = seq
        relay.published_static = static
        self._publish(fm, idx, seq)
        relay.published_bonus = bonus
        fm.stash(idx, overlap_utils.RelayPayload(bonus_tokens=bonus))

    def _resolve(self, fm, idx, stream_ordered=True):
        from sglang.srt.managers import overlap_utils
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.runtime_context import get_context
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        gathered = (torch.tensor([-5]), torch.tensor([-6]))
        batch = SimpleNamespace(
            prefill_input_ids_cpu=None,
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=idx,
            seq_lens=None,
        )
        with (
            get_context().override_server_args(disable_overlap_schedule=False),
            # only for the resolve: the stash would read the spec config, absent here
            patch.object(fm, "spec_algo", SpeculativeAlgorithm.DSPARK),
            patch.object(
                overlap_utils, "gather_seq_lens_and_bonus", lambda *a: gathered
            ),
        ):
            fm.resolve_seq_lens_cpu(batch, stream_ordered=stream_ordered)
        return batch, batch.seq_lens is gathered[0]

    def test_the_published_rows_are_taken(self):
        fm, relay, device = self._map()
        idx = torch.tensor([3], device=device)
        seq = torch.tensor([41], device=device)
        bonus = torch.tensor([77], device=device)
        self._step(fm, relay, idx, seq, bonus)
        batch, gathered = self._resolve(fm, idx)
        self.assertFalse(gathered)
        self.assertIs(batch.seq_lens, seq)
        self.assertIsNone(batch.seq_lens_cpu)
        self.assertIs(fm._take_bonus_tokens(idx), bonus)
        # taken once: a second resolve without a step gathers
        self.assertTrue(self._resolve(fm, idx)[1])

    def test_every_other_case_gathers(self):
        from sglang.srt.managers import overlap_utils

        for case in ("static", "other_rows", "scatter", "host_sync", "eager"):
            fm, relay, device = self._map()
            idx = torch.tensor([3], device=device)
            seq = torch.tensor([41], device=device)
            bonus = torch.tensor([77], device=device)
            self._step(fm, relay, idx, seq, bonus, static=case == "static")
            if case == "scatter":  # another publish of the same rows, scattered
                self._publish(fm, idx, torch.tensor([42], device=device))
            if case == "eager":  # a bonus stashed by the host after the step
                eager = torch.tensor([78], device=device)
                fm.stash(idx, overlap_utils.RelayPayload(bonus_tokens=eager))
            rows = idx.clone() if case == "other_rows" else idx
            batch, gathered = self._resolve(
                fm, rows, stream_ordered=case != "host_sync"
            )
            if case == "eager":  # the stash also turns the fused gather off
                self.assertFalse(gathered, case)
                self.assertIsNot(batch.seq_lens, seq, case)
            else:
                self.assertTrue(gathered, case)
            if case != "host_sync":  # only a stream-ordered resolve takes them
                self.assertIsNone(fm._held_seq_lens, case)
                self.assertIsNone(fm._held_bonus, case)


if __name__ == "__main__":
    unittest.main()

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

    def test_verify_ids_buffer_selection(self):
        from sglang.srt.speculative.dspark_components import (
            dspark_draft_sampler as sampler,
        )

        slot = torch.empty((2, 4), dtype=torch.int64)
        for mid_fold, ring, supplied in (
            (False, False, None),
            (False, True, None),
            (True, False, slot),
            (True, True, slot),
            (True, True, None),
        ):
            with (
                self.subTest(
                    mid_fold=mid_fold, ring=ring, private=supplied is not None
                ),
                patch.object(
                    sampler.envs.SGLANG_OPT_DSV41_DSPARK_MID_FOLD,
                    "get",
                    return_value=mid_fold,
                ),
                patch.object(sampler, "bind_dspark_draft_strategy"),
            ):
                draft = sampler.DsparkDraftSampler(
                    model=SimpleNamespace(
                        markov_head=None, sample_from_anchor=True, confidence_head=None
                    ),
                    gamma=3,
                    max_bs=2,
                    device="cpu",
                    noise=None,
                    tp_sync=None,
                    greedy_draft=True,
                    sampling_params_table=None,
                    fold_verify_ids=ring,
                    verify_ids_out=supplied,
                )
                if supplied is not None:
                    self.assertIs(draft.verify_ids, slot)
                elif ring or mid_fold:
                    self.assertEqual(draft.verify_ids.shape, slot.shape)
                    self.assertEqual(draft.verify_ids.dtype, slot.dtype)
                else:
                    self.assertIsNone(draft.verify_ids)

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

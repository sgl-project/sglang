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

    def _run(
        self,
        *,
        bs,
        width,
        page_size,
        extras,
        draft_q_len=0,
        draft_mask_token_id=-1,
        use_v2p=True,
    ):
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
        full_v2p = torch.randperm(num_pages, generator=g).to(dev) if use_v2p else None
        swa_v2p = torch.randperm(num_pages, generator=g).to(dev) if use_v2p else None
        out = torch.empty(bs * width, dtype=torch.int64, device=dev)
        full_out = torch.empty_like(out) if use_v2p else None
        swa_out = torch.empty_like(out) if use_v2p else None
        positions = torch.full((bs, width), -7, dtype=torch.int64, device=dev)
        anchor = torch.full((bs, width + 2), -9, dtype=torch.int64, device=dev)
        bonus = torch.randint(0, 1000, (bs,), generator=g).to(dev)
        tail = 7
        draft_positions = None
        draft_cache_loc = None
        draft_seq_lens = None
        draft_req_pool = None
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
        if draft_q_len > 0:
            draft_nt = bs * draft_q_len
            draft_positions = torch.full(
                (draft_nt + tail,), -11, dtype=torch.int64, device=dev
            )
            draft_cache_loc = torch.full(
                (draft_nt + tail,), -11, dtype=torch.int64, device=dev
            )
            draft_seq_lens = torch.full(
                (bs + tail,), -11, dtype=seq_lens.dtype, device=dev
            )
            draft_req_pool = torch.full(
                (bs + tail,), -11, dtype=req_pool_indices.dtype, device=dev
            )
            kw.update(
                draft_q_len=draft_q_len,
                draft_positions_out=draft_positions,
                draft_cache_loc_out=draft_cache_loc,
                draft_seq_lens_out=draft_seq_lens,
                draft_req_pool_out=draft_req_pool,
                draft_mask_token_id=draft_mask_token_id,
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
            num_v_pages=num_pages if use_v2p else 0,
            num_swa_pages=num_pages if use_v2p else 0,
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
            draft_positions=draft_positions,
            draft_cache_loc=draft_cache_loc,
            draft_seq_lens=draft_seq_lens,
            draft_req_pool=draft_req_pool,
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

    def test_direct_draft_outputs(self):
        mask_id = 4242
        for bs, width, q_len in ((1, 6, 5), (5, 7, 5), (3, 70, 5), (3, 70, 67)):
            for use_v2p in (True, False):
                for page_size in (1, 64):
                    with self.subTest(
                        bs=bs,
                        width=width,
                        q_len=q_len,
                        use_v2p=use_v2p,
                        page_size=page_size,
                    ):
                        got = self._run(
                            bs=bs,
                            width=width,
                            page_size=page_size,
                            extras=True,
                            draft_q_len=q_len,
                            draft_mask_token_id=mask_id,
                            use_v2p=use_v2p,
                        )
                        draft_nt = bs * q_len
                        self.assertTrue(
                            torch.equal(
                                got["draft_positions"][:draft_nt],
                                got["positions"][:, :q_len].reshape(-1),
                            )
                        )
                        self.assertTrue(
                            bool((got["draft_positions"][draft_nt:] == -11).all())
                        )
                        src_loc = got["full_out"] if use_v2p else got["out"]
                        self.assertTrue(
                            torch.equal(
                                got["draft_cache_loc"][:draft_nt],
                                src_loc.view(bs, width)[:, :q_len].reshape(-1),
                            )
                        )
                        self.assertTrue(
                            bool((got["draft_cache_loc"][draft_nt:] == -11).all())
                        )
                        self.assertTrue(torch.equal(got["anchor"][:, 0], got["bonus"]))
                        self.assertTrue(
                            bool((got["anchor"][:, 1:q_len] == mask_id).all())
                        )
                        self.assertTrue(bool((got["anchor"][:, q_len:] == -9).all()))
                        self.assertTrue(
                            torch.equal(got["draft_seq_lens"][:bs], got["seq_lens"])
                        )
                        self.assertTrue(bool((got["draft_seq_lens"][bs:] == -11).all()))
                        self.assertTrue(
                            torch.equal(
                                got["draft_req_pool"][:bs], got["req_pool_indices"]
                            )
                        )
                        self.assertTrue(bool((got["draft_req_pool"][bs:] == -11).all()))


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


class TestInGraphBlockAcceptLens(unittest.TestCase):
    """The in-graph accept's block_accept_lens equals the worker's eager
    commit_lens + cap_trim_lens."""

    def test_matches_eager_sum(self):
        from sglang.srt.sampling.verify_accept import BlockAccept
        from sglang.srt.speculative.dspark_components.dspark_verify import (
            build_block_accept,
        )
        from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

        bs, gamma = 4, 5
        tp_sync = type("S", (), {"sync": lambda self, site, t: None})()
        kw = dict(
            correct_len=torch.tensor([0, 2, 5, 3]),
            bonus=torch.tensor([7, 8, 9, 10]),
            cap_trim_lens=torch.tensor([0, 1, 0, 2], dtype=torch.int32),
            prefix_lens=torch.tensor([10, 20, 30, 40]),
            draft_tokens=torch.arange(bs * gamma).view(bs, gamma),
            gamma=gamma,
            verify_num_draft_tokens=gamma + 1,
            tp_sync=tp_sync,
            sync_site=list(SpecTpSyncSite)[0],
        )
        eager = build_block_accept(**kw)
        out = BlockAccept(
            num_correct_drafts=torch.zeros(bs, dtype=torch.int64),
            bonus_tokens=torch.zeros(bs, dtype=torch.int64),
            cap_trim_lens=torch.zeros(bs, dtype=torch.int32),
            accept_lens=torch.zeros(bs, dtype=torch.int32),
            new_seq_lens=torch.zeros(bs, dtype=torch.int64),
            tokens=torch.zeros(bs, gamma + 1, dtype=torch.int64),
        )
        block = torch.full((bs,), -1, dtype=torch.int32)
        build_block_accept(**kw, out=out, block_accept_lens_out=block)
        expected = eager.accept_lens + eager.cap_trim_lens
        self.assertTrue(torch.equal(block, expected.to(torch.int32)))


class TestIterationIdsBindSlots(unittest.TestCase):
    """`IterationIds.bind_slots` mirrors `bind` while keeping caller-staged slots."""

    def test_bind_slots_matches_bind_without_regather(self):
        from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
        from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds

        full_space = IdSpace(key=("full", None), write=None)
        reader = SimpleNamespace(
            space=lambda kind: full_space if kind == IdSpaceKind.FULL else None,
            is_translating=False,
        )
        plan = IterationIds(
            source=reader,
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens=torch.tensor([4, 6]),
            seq_lens_cpu=torch.tensor([4, 6]),
            write_virtual=torch.arange(12, dtype=torch.int64),
        )
        cols = slice(0, 5)
        staged = plan.write_virtual.view(2, 6)[:, cols].reshape(-1).clone()

        ref_batch = SimpleNamespace()
        plan.bind(ref_batch, reader, cols=cols)

        got_batch = SimpleNamespace()
        plan.bind_slots(got_batch, reader, cols=cols, slots=staged)

        self.assertIs(got_batch.iteration_ids, ref_batch.iteration_ids)
        self.assertEqual(got_batch.iteration_cols, ref_batch.iteration_cols)
        self.assertIs(got_batch.out_cache_loc, staged)
        self.assertTrue(torch.equal(got_batch.out_cache_loc, ref_batch.out_cache_loc))
        self.assertIsNone(got_batch.out_cache_loc_virtual)
        self.assertEqual(
            got_batch.out_cache_loc_is_physical, ref_batch.out_cache_loc_is_physical
        )

    def test_bind_slots_preserves_virtual_ids_when_translated(self):
        from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
        from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds

        full_space = IdSpace(key=("full", "unified"), write=lambda ids: ids + 100)
        reader = SimpleNamespace(
            space=lambda kind: full_space if kind == IdSpaceKind.FULL else None,
            is_translating=True,
        )
        plan = IterationIds(
            source=reader,
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens=torch.tensor([4, 6]),
            seq_lens_cpu=torch.tensor([4, 6]),
            write_virtual=torch.arange(12, dtype=torch.int64),
        )
        cols = slice(0, 5)
        staged = plan.write_ids(reader, cols=cols).clone()

        ref_batch = SimpleNamespace()
        plan.bind(ref_batch, reader, cols=cols)

        got_batch = SimpleNamespace()
        plan.bind_slots(got_batch, reader, cols=cols, slots=staged)

        self.assertIs(got_batch.out_cache_loc, staged)
        self.assertTrue(
            torch.equal(
                got_batch.out_cache_loc_virtual, ref_batch.out_cache_loc_virtual
            )
        )
        self.assertTrue(got_batch.out_cache_loc_is_physical)


if __name__ == "__main__":
    unittest.main()

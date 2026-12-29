"""Check fused draft metadata against PyTorch and replay changing padded batches."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")

try:
    import torch_npu  # noqa: F401
except ImportError:
    _HAS_NPU = False
else:
    _HAS_NPU = torch.npu.is_available()


if _HAS_NPU:
    from sglang.kernels.ops.speculative.dspark.draft_metadata_glue import (
        DraftMetadataPlan,
        build_draft_metadata,
    )


_BS, _BLOCK = 4, 4
_TOKENS = _BS * _BLOCK
_RING, _PAGE_SIZE = 64, 16
_PAGES = _RING // _PAGE_SIZE
_WINDOW = 8
_SPARSE_WIDTH = 128  # The backend rounds window + block up to a multiple of 128.


def _inputs(*, seq_lens, req_pool, valid_from, num_reqs):
    seq_lens = torch.tensor(seq_lens, dtype=torch.int32, device="npu")
    positions = seq_lens[:, None] + torch.arange(
        _BLOCK, dtype=torch.int64, device="npu"
    )
    return dict(
        positions=positions.flatten(),
        seq_lens=seq_lens,
        final_lens=seq_lens + _BLOCK,
        req_pool=torch.tensor(req_pool, dtype=torch.int64, device="npu"),
        valid_from=torch.tensor(valid_from, dtype=torch.int32, device="npu"),
        num_reqs=num_reqs,
    )


def _zeros(*shape, dtype=torch.int32):
    return torch.zeros(shape, dtype=dtype, device="npu")


def _plan(*, sparse_width=_SPARSE_WIDTH, **optional):
    return DraftMetadataPlan(
        start_pos=_zeros(_BS),
        seqused=_zeros(_BS),
        actual_kv=_zeros(_BS),
        sparse_indices=_zeros(_TOKENS, 1, sparse_width),
        sparse_lengths=_zeros(_TOKENS, 1),
        swa_loc=_zeros(_TOKENS, dtype=torch.int64),
        page_table=_zeros(_BS, _PAGES),
        window=_WINDOW,
        draft_width=_BLOCK,
        index_topk=16,
        ring=_RING,
        page_size=_PAGE_SIZE,
        **optional,
    )


def _check_swa(
    plan, *, positions, seq_lens, final_lens, req_pool, valid_from, num_reqs
):
    seq, final, slots = seq_lens.cpu(), final_lens.cpu(), req_pool.cpu()
    live = final > _BLOCK
    torch.testing.assert_close(plan.start_pos.cpu(), seq)
    torch.testing.assert_close(plan.seqused.cpu(), live.int() * _BLOCK)
    torch.testing.assert_close(
        plan.actual_kv.cpu(), torch.where(live, final, seq).clamp_min(1)
    )
    swa_loc = slots.repeat_interleave(_BLOCK) * _RING + positions.cpu() % _RING
    torch.testing.assert_close(plan.swa_loc.cpu(), swa_loc)

    pages = torch.zeros((_BS, _PAGES), dtype=torch.int32)
    pages[:num_reqs] = slots[:num_reqs, None] * _PAGES + torch.arange(_PAGES)
    torch.testing.assert_close(plan.page_table.cpu(), pages)

    sparse = torch.full((_BS, plan.sparse_indices.size(-1)), -1, dtype=torch.int32)
    lengths = torch.zeros((_BS, 1), dtype=torch.int32)
    valid_from = valid_from.cpu()[slots].tolist()
    for req, prefix in enumerate(seq.tolist()):
        if req >= num_reqs or prefix == 0:
            sparse[req, 0] = 0  # Padded rows still need a legal first column.
            continue
        start = min(prefix, max(prefix - _WINDOW, valid_from[req]))
        indices = torch.arange(start, prefix + _BLOCK) % _RING
        sparse[req, : indices.numel()] = indices
        lengths[req] = indices.numel()
    torch.testing.assert_close(
        plan.sparse_indices.cpu(), sparse.repeat_interleave(_BLOCK, 0)[:, None]
    )
    torch.testing.assert_close(
        plan.sparse_lengths.cpu(), lengths.repeat_interleave(_BLOCK, 0)
    )


@unittest.skipUnless(_HAS_NPU, "NPU required")
class TestDraftMetadataGlueNpu(CustomTestCase):
    def test_matches_torch_reference_full(self):
        inputs = _inputs(
            seq_lens=[12, 70, 5, 0],
            req_pool=[3, 1, 0, 2],
            valid_from=[2, 66, 0, 6],
            num_reqs=3,
        )
        floor = torch.tensor([0, 68, 3, 0], dtype=torch.int32).repeat_interleave(_BLOCK)
        raw_loc = torch.tensor([16, 17, 18, 19, 32, 33, 34, 35, 0, 21, 22, 23])
        ratios = (1, 2)
        ratio_rows = []
        for ratio in ratios:
            size = min(_TOKENS, _TOKENS // ratio + _BS)
            ratio_rows.append(
                (ratio, _zeros(size, dtype=torch.int64), _zeros(size), ratio > 1)
            )

        plan = _plan(
            sparse_width=_WINDOW + _BLOCK,
            cycle_state=_zeros(_BS),
            live_mask=_zeros(_TOKENS, dtype=torch.bool),
            win_indices=_zeros(_TOKENS, 1, _WINDOW),
            win_lengths=_zeros(_TOKENS, 1),
            cmp_lengths=tuple(_zeros(_TOKENS, 1) for _ in ratios),
            ratios=ratios,
            ratio_rows=tuple(ratio_rows),
        )
        build_draft_metadata(
            plan=plan, **inputs, floor=floor.to("npu"), raw_out_loc=raw_loc.to("npu")
        )
        _check_swa(plan, **inputs)

        pos = inputs["positions"].cpu()
        live = (inputs["final_lens"].cpu() > _BLOCK).repeat_interleave(_BLOCK)
        torch.testing.assert_close(plan.live_mask.cpu(), live)
        torch.testing.assert_close(
            plan.cycle_state.cpu(), inputs["req_pool"].cpu().int()
        )
        start = torch.maximum(pos + 1 - _WINDOW, floor)
        window = start[:, None] + torch.arange(_WINDOW)
        valid = live[:, None] & (window <= pos[:, None])
        torch.testing.assert_close(
            plan.win_indices.cpu(), window.masked_fill(~valid, -1).int()[:, None]
        )
        torch.testing.assert_close(
            plan.win_lengths.cpu(), valid.sum(1, keepdim=True).int()
        )

        loc = torch.full_like(pos, -1)
        loc[: raw_loc.numel()] = raw_loc
        for (ratio, pos_dst, loc_dst, _), lengths in zip(ratio_rows, plan.cmp_lengths):
            count = ((pos + 1) // ratio).clamp_max(plan.index_topk)
            torch.testing.assert_close(lengths.cpu(), (count * live).int()[:, None])
            keep = live & (loc >= _PAGE_SIZE)
            if ratio == 1:
                expected_pos = pos.masked_fill(~keep, 0)
                expected_loc = loc.masked_fill(~keep, -1)
            else:
                # C2 packs completed pairs in token order and fills the unused tail.
                keep &= (pos + 1) % ratio == 0
                expected_pos = torch.zeros_like(pos_dst, device="cpu")
                expected_loc = torch.full_like(loc_dst, -1, device="cpu")
                n = int(keep.sum())
                expected_pos[:n] = pos[keep] // ratio * ratio
                expected_loc[:n] = loc[keep] // ratio
            torch.testing.assert_close(pos_dst.cpu(), expected_pos)
            torch.testing.assert_close(loc_dst.cpu(), expected_loc.int())

    def test_matches_torch_reference_swa_only_and_npu_graph_replay(self):
        inputs = _inputs(
            seq_lens=[10, 68, 3, 0],
            req_pool=[1, 2, 3, 0],
            valid_from=[0, 4, 65, 0, 65],
            num_reqs=_BS,
        )
        plan = _plan()
        glue = MetadataGlueGraph("npu:0", strict=True)
        fb = SimpleNamespace(forward_mode=None)

        def prepare(_fb):
            build_draft_metadata(plan=plan, **inputs)
            backend.forward_metadata = plan

        backend = SimpleNamespace(
            attn_backend_list=None,
            requires_eager_metadata_for=lambda mode: False,
            init_forward_metadata_out_graph=prepare,
        )
        for _ in range(glue.NUM_WARMUP):
            glue.run(backend, fb, key=_BS)

        # Warmup leaves correct outputs behind, which can hide a missing first replay.
        for buf in (
            plan.start_pos,
            plan.seqused,
            plan.actual_kv,
            plan.sparse_indices,
            plan.sparse_lengths,
            plan.swa_loc,
            plan.page_table,
        ):
            buf.fill_(-2)
        torch.npu.synchronize()
        glue.run(backend, fb, key=_BS)
        self.assertTrue(glue.is_captured(_BS))
        _check_swa(plan, **inputs)

        # A single captured bucket must handle a slot becoming live and padded again.
        for prefix, slot in ((20, 4), (0, 0)):
            inputs["seq_lens"][-1] = prefix
            inputs["final_lens"][-1] = prefix + _BLOCK
            inputs["positions"][-_BLOCK:] = torch.arange(
                prefix, prefix + _BLOCK, device="npu"
            )
            inputs["req_pool"][-1] = slot
            backend.forward_metadata = None
            glue.run(backend, fb, key=_BS)
            self.assertIs(backend.forward_metadata, plan)
            _check_swa(plan, **inputs)
        self.assertEqual(glue.replays, 2)


if __name__ == "__main__":
    unittest.main()

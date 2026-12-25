"""Unit and NPU parity tests for DSpark draft metadata glue and NPUGraph capture.

Covers:
- ``MetadataGlueGraph`` NPU capture/replay dispatch (leaving CUDA/CPU intact).
- ``DeepseekV4AscendAttnBackend.glue_draft_metadata()`` gating and capture-safe
  mirrorless refresh invariants.
- Fused Triton ``build_draft_metadata`` parity against the eager PyTorch
  formulas (both full low-ratio + window layout and SWA-only draft layout) and
  dynamic padded ``NPUGraph`` capture/replay.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")

try:  # pragma: no cover - import guard for CPU-only hosts
    import torch_npu  # noqa: F401

    _HAS_NPU = torch.npu.is_available()
except Exception:  # pragma: no cover
    _HAS_NPU = False


def _reference(
    *,
    positions,
    seq_lens,
    final_lens,
    req_pool,
    valid_from,
    floor,
    block,
    window,
    topk,
    index_topk,
    ratios,
    ring,
    ring_pages,
    page_size,
    page_cols,
    raw_bs,
    raw_out_loc=None,
    out_loc_count=0,
    cycle_state=None,
    with_window=True,
):
    t = int(positions.numel())
    bs = int(seq_lens.numel())
    device = positions.device
    live = final_lens > block
    live_mask = live.repeat_interleave(block)

    win_idx = (
        torch.full((t, 1, topk), -1, dtype=torch.int32, device=device)
        if with_window
        else None
    )
    win_len = (
        torch.zeros((t, 1), dtype=torch.int32, device=device) if with_window else None
    )
    cmp_len = {
        ratio: torch.zeros((t, 1), dtype=torch.int32, device=device)
        for ratio in ratios
    }

    sparse = torch.full((t, 1, window + block), -1, dtype=torch.int32, device=device)
    sparse_len = torch.zeros((t, 1), dtype=torch.int32, device=device)
    swa_loc = torch.zeros(t, dtype=torch.int64, device=device)
    start_pos = torch.zeros(bs, dtype=torch.int32, device=device)
    seqused = torch.zeros(bs, dtype=torch.int32, device=device)
    actual_kv = torch.zeros(bs, dtype=torch.int32, device=device)
    seq_lens_dev = torch.zeros(bs, dtype=torch.int32, device=device)
    page_table = torch.zeros((bs, page_cols), dtype=torch.int32, device=device)

    offs = torch.arange(topk, device=device) if with_window else None
    for row in range(t):
        req = row // block
        pos = int(positions[row])
        is_live = bool(live[req])
        if with_window:
            valid_len = min(pos + 1, topk)
            window_start = pos - valid_len + 1
            if floor is not None:
                window_start = max(window_start, int(floor[row]))
                valid_len = max(pos - window_start + 1, 0)
            if not is_live:
                valid_len = 0
            ids = torch.where(offs < valid_len, window_start + offs, -1)
            win_idx[row, 0] = ids.to(torch.int32)
            win_len[row, 0] = valid_len
        for ratio in ratios:
            lens = min((pos + 1) // ratio, index_topk)
            cmp_len[ratio][row, 0] = lens if is_live else 0
        swa_loc[row] = int(req_pool[req]) * ring + pos % ring

    for req in range(bs):
        start_pos[req] = seq_lens[req]
        seqused[req] = block if live[req] else 0
        attn = int(final_lens[req]) if live[req] else int(seq_lens[req])
        seq_lens_dev[req] = attn
        actual_kv[req] = max(attn, 1)
        if cycle_state is not None:
            cycle_state[req] = req_pool[req]
        if req < raw_bs:
            q = torch.arange(page_cols, device=device)
            page_table[req] = (int(req_pool[req]) * ring_pages + q % ring_pages).to(
                torch.int32
            )

    for req in range(bs):
        if req < raw_bs:
            prefix = int(seq_lens[req])
            start = max(prefix - window, 0)
            if valid_from is not None:
                start = max(start, int(valid_from[int(req_pool[req])]))
            window_len = max(prefix - start, 0)
            length = window_len + block if prefix > 0 else 0
        else:
            prefix = 0
            start = 0
            window_len = 0
            length = 0
        row = torch.full((window + block,), -1, dtype=torch.int32, device=device)
        if length == 0:
            row[0] = 0
        else:
            for col in range(length):
                val = start + col if col < window_len else prefix + col - window_len
                row[col] = val % ring
        for j in range(block):
            sparse[req * block + j, 0] = row
            sparse_len[req * block + j, 0] = length

    ratio_rows = {}
    if raw_out_loc is not None:
        padded_loc = torch.zeros(t, dtype=torch.int64, device=device)
        m = min(out_loc_count, t)
        if m > 0:
            padded_loc[:m] = raw_out_loc[:m]
        row_live = (seq_lens > 0).repeat_interleave(block)
        for ratio in ratios:
            dst = min(t, t // ratio + bs)
            pos_dst = torch.zeros(dst, dtype=torch.int64, device=device)
            loc_dst = torch.full((dst,), -1, dtype=torch.int32, device=device)
            if ratio == 1:
                keep = (padded_loc >= page_size) & row_live
                pos_dst.copy_(torch.where(keep, positions, torch.zeros_like(positions)))
                loc_dst.copy_(
                    torch.where(
                        keep, padded_loc, torch.full_like(padded_loc, -1)
                    ).to(torch.int32)
                )
            else:
                keep = (
                    ((positions % ratio) == (ratio - 1))
                    & (padded_loc >= page_size)
                    & row_live
                )
                values = (positions // ratio) * ratio
                slots = padded_loc // ratio
                kept = min(int(keep.sum()), dst)
                pos_dst[:kept] = values[keep][:kept]
                loc_dst[:kept] = slots[keep][:kept].to(torch.int32)
            ratio_rows[ratio] = (pos_dst, loc_dst)

    return {
        "live_mask": live_mask,
        "win_idx": win_idx,
        "win_len": win_len,
        "cmp_len": cmp_len,
        "sparse": sparse,
        "sparse_len": sparse_len,
        "swa_loc": swa_loc,
        "start_pos": start_pos,
        "seqused": seqused,
        "actual_kv": actual_kv,
        "seq_lens_dev": seq_lens_dev,
        "page_table": page_table,
        "ratio_rows": ratio_rows,
    }


class TestMetadataGlueGraphNpuDispatch(CustomTestCase):
    def test_npu_device_uses_npu_graph_and_reinstalls_metadata(self):
        glue = MetadataGlueGraph("npu:0")
        captured_meta = SimpleNamespace(tag="captured")
        backend = mock.Mock(
            attn_backend_list=None,
            requires_eager_metadata=False,
            forward_metadata=None,
        )
        backend.requires_eager_metadata_for.return_value = False

        def init_meta(_fb_view):
            backend.forward_metadata = captured_meta

        backend.init_forward_metadata_out_graph.side_effect = init_meta

        fake_graph = mock.Mock()
        fake_npu = SimpleNamespace(
            Stream=mock.Mock(return_value="npu-stream"),
            NPUGraph=mock.Mock(return_value=fake_graph),
            graph=mock.MagicMock(),
        )
        fb_view = SimpleNamespace(forward_mode=None)

        with mock.patch.object(torch, "npu", fake_npu, create=True):
            for _ in range(glue.NUM_WARMUP + 1):
                glue.run(backend, fb_view=fb_view, key=4)
            self.assertTrue(glue.is_captured(4))
            fake_npu.Stream.assert_called_once_with()
            fake_npu.NPUGraph.assert_called_once_with()
            fake_npu.graph.assert_called_once_with(fake_graph, stream="npu-stream")
            self.assertEqual(fake_graph.replay.call_count, 1)

            backend.forward_metadata = None
            glue.run(backend, fb_view=fb_view, key=4)
            self.assertIs(backend.forward_metadata, captured_meta)
            self.assertEqual(fake_graph.replay.call_count, 2)
            self.assertEqual(glue.replays, 1)


class TestDraftMetadataGlueFlag(CustomTestCase):
    def test_fused_draft_metadata_glue_flag_defaults_false(self):
        self.assertFalse(envs.SGLANG_NPU_DSV41_DRAFT_META_GLUE_FUSED.default)


@unittest.skipUnless(_HAS_NPU, "NPU required")
class TestDraftMetadataGlueNpu(CustomTestCase):
    def test_matches_torch_reference_full(self):
        from sglang.kernels.ops.speculative.dspark.draft_metadata_glue import (
            build_draft_metadata,
        )

        device = "npu"
        bs, raw_bs, block, window, topk, index_topk = 4, 3, 4, 8, 8, 16
        ratios = [1, 2]
        ring, page_size = 64, 16
        ring_pages = ring // page_size
        t = bs * block

        seq_lens = torch.tensor([12, 70, 5, 0], dtype=torch.int32, device=device)
        final_lens = torch.tensor([16, 74, 9, 4], dtype=torch.int32, device=device)
        positions = torch.tensor(
            [12, 13, 14, 15, 70, 71, 72, 73, 5, 6, 7, 8, 0, 1, 2, 3],
            dtype=torch.int64,
            device=device,
        )
        req_pool = torch.tensor([3, 1, 0, 2], dtype=torch.int64, device=device)
        valid_from = torch.tensor([2, 66, 0, 6], dtype=torch.int32, device=device)
        floor = torch.tensor(
            [0, 0, 0, 0, 68, 68, 68, 68, 3, 3, 3, 3, 0, 0, 0, 0],
            dtype=torch.int32,
            device=device,
        )
        raw_out_loc = torch.tensor(
            [16, 17, 18, 19, 32, 33, 34, 35, 0, 21, 22, 23],
            dtype=torch.int64,
            device=device,
        )
        out_loc_count = int(raw_out_loc.numel())

        cycle_state = torch.zeros(bs, dtype=torch.int32, device=device)
        start_pos = torch.zeros(bs, dtype=torch.int32, device=device)
        seqused = torch.zeros(bs, dtype=torch.int32, device=device)
        actual_kv = torch.zeros(bs, dtype=torch.int32, device=device)
        seq_lens_dev = torch.zeros(bs, dtype=torch.int32, device=device)
        live_mask = torch.zeros(t, dtype=torch.bool, device=device)
        win_idx = torch.zeros((t, 1, topk), dtype=torch.int32, device=device)
        win_len = torch.zeros((t, 1), dtype=torch.int32, device=device)
        cmp_bufs = [torch.zeros((t, 1), dtype=torch.int32, device=device) for _ in ratios]
        sparse = torch.zeros((t, 1, window + block), dtype=torch.int32, device=device)
        sparse_len = torch.zeros((t, 1), dtype=torch.int32, device=device)
        swa_loc = torch.zeros(t, dtype=torch.int64, device=device)
        page_table = torch.zeros((bs, ring_pages), dtype=torch.int32, device=device)
        ratio_dsts = [
            (
                ratio,
                torch.zeros(min(t, t // ratio + bs), dtype=torch.int64, device=device),
                torch.zeros(min(t, t // ratio + bs), dtype=torch.int32, device=device),
                ratio > 1,
            )
            for ratio in ratios
        ]

        build_draft_metadata(
            positions=positions,
            seq_lens=seq_lens,
            final_lens=final_lens,
            req_pool=req_pool,
            valid_from=valid_from,
            floor=floor,
            cycle_state=cycle_state,
            start_pos=start_pos,
            seqused=seqused,
            actual_kv=actual_kv,
            live_mask=live_mask,
            win_indices=win_idx,
            win_lengths=win_len,
            cmp_lengths=cmp_bufs,
            ratios=ratios,
            sparse_indices=sparse,
            sparse_lengths=sparse_len,
            swa_loc=swa_loc,
            page_table=page_table,
            raw_rows=raw_bs * block,
            raw_req=raw_bs,
            window=window,
            draft_width=block,
            index_topk=index_topk,
            ring=ring,
            ring_pages=ring_pages,
            page_size=page_size,
            raw_out_loc=raw_out_loc,
            out_loc_count=out_loc_count,
            ratio_rows=ratio_dsts,
            seq_lens_dev=seq_lens_dev,
        )

        ref_cycle = torch.zeros(bs, dtype=torch.int32, device=device)
        ref = _reference(
            positions=positions,
            seq_lens=seq_lens,
            final_lens=final_lens,
            req_pool=req_pool,
            valid_from=valid_from,
            floor=floor,
            block=block,
            window=window,
            topk=topk,
            index_topk=index_topk,
            ratios=ratios,
            ring=ring,
            ring_pages=ring_pages,
            page_size=page_size,
            page_cols=ring_pages,
            raw_bs=raw_bs,
            raw_out_loc=raw_out_loc,
            out_loc_count=out_loc_count,
            cycle_state=ref_cycle,
            with_window=True,
        )

        torch.testing.assert_close(live_mask, ref["live_mask"])
        torch.testing.assert_close(win_idx, ref["win_idx"])
        torch.testing.assert_close(win_len, ref["win_len"])
        for ratio, buf in zip(ratios, cmp_bufs):
            torch.testing.assert_close(buf, ref["cmp_len"][ratio])
        torch.testing.assert_close(sparse, ref["sparse"])
        torch.testing.assert_close(sparse_len, ref["sparse_len"])
        torch.testing.assert_close(swa_loc, ref["swa_loc"])
        torch.testing.assert_close(start_pos, ref["start_pos"])
        torch.testing.assert_close(seqused, ref["seqused"])
        torch.testing.assert_close(actual_kv, ref["actual_kv"])
        torch.testing.assert_close(seq_lens_dev, ref["seq_lens_dev"])
        torch.testing.assert_close(cycle_state, ref_cycle)
        torch.testing.assert_close(page_table, ref["page_table"])
        for ratio, pos_dst, loc_dst, _ in ratio_dsts:
            torch.testing.assert_close(pos_dst, ref["ratio_rows"][ratio][0])
            torch.testing.assert_close(loc_dst, ref["ratio_rows"][ratio][1])

    def test_matches_torch_reference_swa_only_and_npu_graph_replay(self):
        from sglang.kernels.ops.speculative.dspark.draft_metadata_glue import (
            build_draft_metadata,
        )

        device = "npu"
        bs, block, window, index_topk = 4, 4, 8, 16
        ring, page_size = 64, 16
        ring_pages = ring // page_size
        t = bs * block

        # Capture with full padded bs (raw_req=bs): slot 3 starts padded (seq_len=0).
        seq_lens = torch.tensor([10, 68, 3, 0], dtype=torch.int32, device=device)
        final_lens = torch.tensor([14, 72, 7, 4], dtype=torch.int32, device=device)
        positions = torch.tensor(
            [10, 11, 12, 13, 68, 69, 70, 71, 3, 4, 5, 6, 0, 1, 2, 3],
            dtype=torch.int64,
            device=device,
        )
        req_pool = torch.tensor([1, 2, 3, 0], dtype=torch.int64, device=device)
        valid_from = torch.tensor([0, 4, 65, 0], dtype=torch.int32, device=device)

        start_pos = torch.zeros(bs, dtype=torch.int32, device=device)
        seqused = torch.zeros(bs, dtype=torch.int32, device=device)
        actual_kv = torch.zeros(bs, dtype=torch.int32, device=device)
        sparse = torch.zeros((t, 1, window + block), dtype=torch.int32, device=device)
        sparse_len = torch.zeros((t, 1), dtype=torch.int32, device=device)
        swa_loc = torch.zeros(t, dtype=torch.int64, device=device)
        page_table = torch.zeros((bs, ring_pages), dtype=torch.int32, device=device)

        def run():
            build_draft_metadata(
                positions=positions,
                seq_lens=seq_lens,
                final_lens=final_lens,
                req_pool=req_pool,
                valid_from=valid_from,
                floor=None,
                cycle_state=None,
                start_pos=start_pos,
                seqused=seqused,
                actual_kv=actual_kv,
                sparse_indices=sparse,
                sparse_lengths=sparse_len,
                swa_loc=swa_loc,
                page_table=page_table,
                raw_rows=t,
                raw_req=bs,
                window=window,
                draft_width=block,
                index_topk=index_topk,
                ring=ring,
                ring_pages=ring_pages,
                page_size=page_size,
            )

        run()
        run()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        stream = torch.npu.Stream()
        with torch.npu.graph(graph, stream=stream):
            run()
        torch.npu.synchronize()

        # Scrub outputs, replay, and verify padded row 3 stays zero-length with legal col 0.
        for buf in (
            start_pos,
            seqused,
            actual_kv,
            sparse,
            sparse_len,
            swa_loc,
            page_table,
        ):
            buf.zero_()
        graph.replay()
        torch.npu.synchronize()

        ref = _reference(
            positions=positions,
            seq_lens=seq_lens,
            final_lens=final_lens,
            req_pool=req_pool,
            valid_from=valid_from,
            floor=None,
            block=block,
            window=window,
            topk=1,
            index_topk=index_topk,
            ratios=[],
            ring=ring,
            ring_pages=ring_pages,
            page_size=page_size,
            page_cols=ring_pages,
            raw_bs=bs,
            with_window=False,
        )
        torch.testing.assert_close(sparse, ref["sparse"])
        torch.testing.assert_close(sparse_len, ref["sparse_len"])
        torch.testing.assert_close(swa_loc, ref["swa_loc"])
        torch.testing.assert_close(start_pos, ref["start_pos"])
        torch.testing.assert_close(seqused, ref["seqused"])
        torch.testing.assert_close(actual_kv, ref["actual_kv"])
        torch.testing.assert_close(page_table, ref["page_table"])

        # Now activate previously padded slot 3 in place and replay the SAME graph.
        seq_lens[3] = 20
        final_lens[3] = 24
        positions[12:16] = torch.tensor([20, 21, 22, 23], dtype=torch.int64, device=device)
        req_pool[3] = 2
        graph.replay()
        torch.npu.synchronize()

        ref2 = _reference(
            positions=positions,
            seq_lens=seq_lens,
            final_lens=final_lens,
            req_pool=req_pool,
            valid_from=valid_from,
            floor=None,
            block=block,
            window=window,
            topk=1,
            index_topk=index_topk,
            ratios=[],
            ring=ring,
            ring_pages=ring_pages,
            page_size=page_size,
            page_cols=ring_pages,
            raw_bs=bs,
            with_window=False,
        )
        torch.testing.assert_close(sparse, ref2["sparse"])
        torch.testing.assert_close(sparse_len, ref2["sparse_len"])
        torch.testing.assert_close(swa_loc, ref2["swa_loc"])
        torch.testing.assert_close(actual_kv, ref2["actual_kv"])
        torch.testing.assert_close(page_table, ref2["page_table"])


if __name__ == "__main__":
    unittest.main()

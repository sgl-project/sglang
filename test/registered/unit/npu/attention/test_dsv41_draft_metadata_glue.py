"""Check fused draft metadata against PyTorch and replay changing padded batches."""

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.speculative.dspark.draft_metadata_glue import (
    DraftMetadataPlan,
    build_draft_metadata,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode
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
    from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
        DeepseekV4AscendAttnBackend,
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


def _plan(*, sparse_width=_SPARSE_WIDTH):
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
        ring=_RING,
        page_size=_PAGE_SIZE,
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


class TestDraftMetadataGlueDelegation(CustomTestCase):
    def _cpu_plan(self):
        return DraftMetadataPlan(
            start_pos=torch.zeros(_BS, dtype=torch.int32),
            seqused=torch.zeros(_BS, dtype=torch.int32),
            actual_kv=torch.zeros(_BS, dtype=torch.int32),
            sparse_indices=torch.zeros((_TOKENS, 1, _SPARSE_WIDTH), dtype=torch.int32),
            sparse_lengths=torch.zeros((_TOKENS, 1), dtype=torch.int32),
            swa_loc=torch.zeros(_TOKENS, dtype=torch.int64),
            page_table=torch.zeros((_BS, _PAGES), dtype=torch.int32),
            window=_WINDOW,
            draft_width=_BLOCK,
            ring=_RING,
            page_size=_PAGE_SIZE,
        )

    def test_delegates_plan_fields_to_sgl_kernel_npu(self):
        plan = self._cpu_plan()
        positions = torch.arange(_TOKENS, dtype=torch.int64)
        seq_lens = torch.tensor([10, 68, 3, 0], dtype=torch.int32)
        final_lens = seq_lens + _BLOCK
        req_pool = torch.tensor([1, 2, 3, 0], dtype=torch.int64)
        valid_from = torch.tensor([0, 4, 65, 0], dtype=torch.int32)

        calls = []

        def fake_npu_op(**kwargs):
            calls.append(kwargs)
            kwargs["start_pos"].copy_(kwargs["seq_lens"])

        fake_pkg = SimpleNamespace(build_dspark_draft_metadata=fake_npu_op)
        with mock.patch.dict(
            sys.modules, {"sgl_kernel_npu.operators.speculative": fake_pkg}
        ):
            build_draft_metadata(
                plan=plan,
                positions=torch.empty(0, dtype=torch.int64),
                seq_lens=seq_lens,
                final_lens=final_lens,
                req_pool=req_pool,
                num_reqs=0,
                valid_from=valid_from,
            )
            self.assertEqual(calls, [])

            build_draft_metadata(
                plan=plan,
                positions=positions,
                seq_lens=seq_lens,
                final_lens=final_lens,
                req_pool=req_pool,
                num_reqs=3,
                valid_from=valid_from,
            )
        torch.testing.assert_close(plan.start_pos, seq_lens)
        self.assertEqual(len(calls), 1)
        expected = dict(
            positions=positions,
            seq_lens=seq_lens,
            final_lens=final_lens,
            req_pool=req_pool,
            start_pos=plan.start_pos,
            seqused=plan.seqused,
            actual_kv=plan.actual_kv,
            sparse_indices=plan.sparse_indices,
            sparse_lengths=plan.sparse_lengths,
            swa_loc=plan.swa_loc,
            page_table=plan.page_table,
            num_reqs=3,
            window=_WINDOW,
            draft_width=_BLOCK,
            ring=_RING,
            page_size=_PAGE_SIZE,
            valid_from=valid_from,
        )
        self.assertEqual(calls[0].keys(), expected.keys())
        for k, v in expected.items():
            if isinstance(v, torch.Tensor):
                self.assertIs(calls[0][k], v, k)
            else:
                self.assertEqual(calls[0][k], v, k)

    def test_missing_npu_operator_raises_actionable_import_error(self):
        plan = self._cpu_plan()
        with mock.patch.dict(
            sys.modules, {"sgl_kernel_npu.operators.speculative": SimpleNamespace()}
        ):
            with self.assertRaises(ImportError) as ctx:
                build_draft_metadata(
                    plan=plan,
                    positions=torch.arange(_TOKENS, dtype=torch.int64),
                    seq_lens=torch.zeros(_BS, dtype=torch.int32),
                    final_lens=torch.zeros(_BS, dtype=torch.int32),
                    req_pool=torch.zeros(_BS, dtype=torch.int64),
                    num_reqs=1,
                )
        self.assertIn("build_dspark_draft_metadata", str(ctx.exception))
        self.assertIn("SGLANG_NPU_DSV41_DRAFT_META_GLUE_FUSED=0", str(ctx.exception))


@unittest.skipUnless(_HAS_NPU, "NPU required")
class TestDraftMetadataGlueNpu(CustomTestCase):
    def test_swa_partial_batch_unaligned_width(self):
        inputs = _inputs(
            seq_lens=[12, 70, 5, 0],
            req_pool=[3, 1, 0, 2],
            valid_from=[2, 66, 0, 6],
            num_reqs=3,
        )
        plan = _plan(sparse_width=_WINDOW + _BLOCK)
        build_draft_metadata(plan=plan, **inputs)
        _check_swa(plan, **inputs)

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

    def test_backend_parity_across_raw_bs_3_4_3(self):
        valid_from = torch.tensor([0, 4, 65, 0, 65], dtype=torch.int32, device="npu")
        fused_backend = _DraftGlueParityBackend(valid_from=valid_from)
        ref_backend = _DraftGlueParityBackend(valid_from=valid_from)
        glue = MetadataGlueGraph("npu:0", strict=True)

        fb = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=_BS,
            num_padding=1,
            seq_lens=_zeros(_BS),
            seq_lens_cpu=None,
            positions=_zeros(_TOKENS, dtype=torch.int64),
            req_pool_indices=_zeros(_BS, dtype=torch.int64),
            ragged_verify_layout=None,
            spec_info=None,
        )

        def _load_step(*, seq_lens, req_pool, raw_bs):
            seq = torch.tensor(seq_lens, dtype=torch.int32, device="npu")
            pos = (
                seq[:, None] + torch.arange(_BLOCK, dtype=torch.int64, device="npu")
            ).flatten()
            fb.seq_lens.copy_(seq)
            fb.positions.copy_(pos)
            fb.req_pool_indices.copy_(
                torch.tensor(req_pool, dtype=torch.int64, device="npu")
            )
            fb.num_padding = _BS - raw_bs

        def _assert_parity(raw_bs):
            fused_fm = fused_backend.forward_metadata
            ref_fm = ref_backend.forward_metadata
            torch.testing.assert_close(
                fused_fm.actual_seq_lengths_kv.cpu(),
                ref_fm.actual_seq_lengths_kv.cpu(),
            )
            torch.testing.assert_close(fused_fm.swa_loc.cpu(), ref_fm.swa_loc.cpu())
            torch.testing.assert_close(
                fused_fm.swa_page_table[:raw_bs].cpu(),
                ref_fm.swa_page_table[:raw_bs].cpu(),
            )
            torch.testing.assert_close(
                fused_fm.ori_topk_length.cpu(), ref_fm.ori_topk_length.cpu()
            )
            fused_idx = fused_fm.ori_sparse_indices.cpu()
            ref_idx = ref_fm.ori_sparse_indices.cpu()
            lengths = fused_fm.ori_topk_length.cpu().squeeze(-1).tolist()
            for r, length in enumerate(lengths):
                if length > 0:
                    torch.testing.assert_close(
                        fused_idx[r, :, :length], ref_idx[r, :, :length]
                    )
                else:
                    self.assertEqual(int(fused_idx[r, 0, 0]), 0)
                    self.assertTrue(bool((fused_idx[r, 0, 1:] == -1).all()))

        steps = (
            (3, [10, 68, 3, 0], [1, 2, 3, 0]),
            (4, [10, 68, 3, 20], [1, 2, 3, 4]),
            (3, [12, 70, 5, 0], [1, 2, 3, 0]),
        )
        _load_step(seq_lens=steps[0][1], req_pool=steps[0][2], raw_bs=steps[0][0])

        with (
            envs.SGLANG_NPU_DSV41_DRAFT_META_GLUE_FUSED.override(True),
            mock.patch(
                "sglang.kernels.ops.speculative.dspark.draft_metadata_glue."
                "build_draft_metadata",
                wraps=build_draft_metadata,
            ) as spy,
        ):
            for _ in range(glue.NUM_WARMUP + 1):
                glue.run(fused_backend, fb, key=_BS)
            self.assertTrue(glue.is_captured(_BS))
            self.assertFalse(fused_backend._draft_glue_failed)
            self.assertEqual(spy.call_count, glue.NUM_WARMUP + 1)

        for raw_bs, seq_lens, req_pool in steps:
            _load_step(seq_lens=seq_lens, req_pool=req_pool, raw_bs=raw_bs)
            with envs.SGLANG_NPU_DSV41_DRAFT_META_GLUE_FUSED.override(True):
                glue.run(fused_backend, fb, key=_BS)
            with envs.SGLANG_NPU_DSV41_DRAFT_META_GLUE_FUSED.override(False):
                ref_backend.init_forward_metadata_out_graph(fb)
            torch.npu.synchronize()
            self.assertFalse(fused_backend._draft_glue_failed)
            _assert_parity(raw_bs)

    def test_warmup_fusion_error_raises_in_ci(self):
        valid_from = torch.tensor([0, 4, 65, 0], dtype=torch.int32, device="npu")
        backend = _DraftGlueParityBackend(valid_from=valid_from)
        glue = MetadataGlueGraph("npu:0", strict=True)
        fb = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=_BS,
            num_padding=1,
            seq_lens=torch.tensor([10, 68, 3, 0], dtype=torch.int32, device="npu"),
            seq_lens_cpu=None,
            positions=_zeros(_TOKENS, dtype=torch.int64),
            req_pool_indices=torch.tensor(
                [1, 2, 3, 0], dtype=torch.int64, device="npu"
            ),
            ragged_verify_layout=None,
            spec_info=None,
        )
        with (
            envs.SGLANG_IS_IN_CI.override(True),
            envs.SGLANG_NPU_DSV41_DRAFT_META_GLUE_FUSED.override(True),
            mock.patch(
                "sglang.kernels.ops.speculative.dspark.draft_metadata_glue."
                "build_draft_metadata",
                side_effect=RuntimeError("fused boom"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "fused boom"):
                glue.run(backend, fb, key=_BS)
        self.assertFalse(backend._draft_glue_failed)
        self.assertFalse(glue.is_captured(_BS))


if _HAS_NPU:

    class _DraftGlueParityBackend(DeepseekV4AscendAttnBackend):
        """Minimal real-method backend fixture for NPU draft-glue parity tests."""

        def __init__(self, *, valid_from):
            self.device = torch.device("npu")
            self.page_size = _PAGE_SIZE
            self._dsv4_sliding_window_size = _WINDOW
            self._dsv4_is_v41_model = True
            self._dsv4_has_low_ratio = False
            self._dsv4_has_c4 = False
            self._dsv4_has_c128 = False
            self._dsv4_compress_ratios = ()
            self._dsv4_unique_compress_ratios = []
            self._dsv4_graph_tokens_per_req = _BLOCK
            self._dsv41_device_seq_lens = True
            self._is_dspark_algorithm = True
            self._is_dspark_draft_worker = True
            self._is_dsv41_a3_dspark_draft = False
            self.is_draft_worker = True
            self.needs_cpu_seq_lens = False
            self.request_window = None
            self.request_window_controller = None
            self.is_hybrid_swa = False
            self.full_to_swa_index_mapping = None
            self.token_to_kv_pool = SimpleNamespace(
                swa_req_ring_size=_RING,
                swa_valid_from=valid_from,
            )
            self._graph_table_high_water = {}
            self._draft_glue_failed = False
            self._draft_glue_skip_logged = False
            self.attn_backend_list = None

            swa_pages = _RING // _PAGE_SIZE
            self.graph_metadata = {
                "block_tables": torch.zeros(
                    (_BS, swa_pages), dtype=torch.int32, device="npu"
                ),
                "swa_page_table": torch.full(
                    (_BS, swa_pages), -1, dtype=torch.int32, device="npu"
                ),
                "ori_sparse_indices": torch.full(
                    (_TOKENS, 1, _SPARSE_WIDTH), -1, dtype=torch.int32, device="npu"
                ),
                "ori_topk_length": torch.zeros(
                    (_TOKENS, 1), dtype=torch.int32, device="npu"
                ),
            }
            fm = SimpleNamespace(
                start_pos=_zeros(_BS),
                seqused=_zeros(_BS),
                actual_seq_lengths_kv=_zeros(_BS),
                actual_seq_lengths_q_pa=torch.arange(
                    0, _TOKENS + 1, _BLOCK, dtype=torch.int32, device="npu"
                ),
                swa_loc=_zeros(_TOKENS, dtype=torch.int64),
                swa_page_table=self.graph_metadata["swa_page_table"],
                ori_sparse_indices=self.graph_metadata["ori_sparse_indices"],
                ori_topk_length=self.graph_metadata["ori_topk_length"],
                dsv4_cycle_state_block_table=None,
                dsv4_explicit_state_block_tables={},
                seq_lens_cpu_int=None,
                request_window_layout=None,
            )
            fm.draft_metadata_plan = DraftMetadataPlan(
                start_pos=fm.start_pos,
                seqused=fm.seqused,
                actual_kv=fm.actual_seq_lengths_kv,
                sparse_indices=fm.ori_sparse_indices,
                sparse_lengths=fm.ori_topk_length,
                swa_loc=fm.swa_loc,
                page_table=self.graph_metadata["swa_page_table"],
                window=_WINDOW,
                draft_width=_BLOCK,
                ring=_RING,
                page_size=_PAGE_SIZE,
            )
            self.graph_metadata[_BS] = fm
            self.forward_metadata = fm

        requires_eager_metadata = False

        def glue_draft_metadata(self) -> str:
            return ""

        def requires_eager_metadata_for(self, _mode) -> bool:
            return False

        def _refresh_graph_kernel_metadata(self, _ctx) -> None:
            pass


if __name__ == "__main__":
    unittest.main()

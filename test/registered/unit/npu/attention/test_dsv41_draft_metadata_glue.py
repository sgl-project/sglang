"""Delegation, CI fail-fast, and backend NPUGraph parity tests for draft metadata glue."""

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
_WINDOW, _SPARSE_WIDTH = 8, 128


def _plan(device="cpu"):
    z = lambda *s, dtype=torch.int32: torch.zeros(s, dtype=dtype, device=device)
    return DraftMetadataPlan(
        start_pos=z(_BS),
        seqused=z(_BS),
        actual_kv=z(_BS),
        sparse_indices=z(_TOKENS, 1, _SPARSE_WIDTH),
        sparse_lengths=z(_TOKENS, 1),
        swa_loc=z(_TOKENS, dtype=torch.int64),
        page_table=z(_BS, _PAGES),
        window=_WINDOW,
        draft_width=_BLOCK,
        ring=_RING,
        page_size=_PAGE_SIZE,
    )


def _make_fb():
    return SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=_BS,
        num_padding=1,
        seq_lens=torch.tensor([10, 68, 3, 0], dtype=torch.int32, device="npu"),
        seq_lens_cpu=None,
        positions=torch.zeros(_TOKENS, dtype=torch.int64, device="npu"),
        req_pool_indices=torch.tensor([1, 2, 3, 0], dtype=torch.int64, device="npu"),
        ragged_verify_layout=None,
        spec_info=None,
    )


class TestDraftMetadataGlueDelegation(CustomTestCase):
    def test_delegates_plan_fields_to_sgl_kernel_npu(self):
        plan = _plan("cpu")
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
        got = calls[0]
        for k, v in (
            ("positions", positions),
            ("seq_lens", seq_lens),
            ("final_lens", final_lens),
            ("req_pool", req_pool),
            ("start_pos", plan.start_pos),
            ("seqused", plan.seqused),
            ("actual_kv", plan.actual_kv),
            ("sparse_indices", plan.sparse_indices),
            ("sparse_lengths", plan.sparse_lengths),
            ("swa_loc", plan.swa_loc),
            ("page_table", plan.page_table),
            ("valid_from", valid_from),
        ):
            self.assertIs(got[k], v, k)
        self.assertEqual(
            (
                got["num_reqs"],
                got["window"],
                got["draft_width"],
                got["ring"],
                got["page_size"],
            ),
            (3, _WINDOW, _BLOCK, _RING, _PAGE_SIZE),
        )

    def test_missing_npu_operator_raises_actionable_import_error(self):
        with mock.patch.dict(
            sys.modules, {"sgl_kernel_npu.operators.speculative": SimpleNamespace()}
        ):
            with self.assertRaises(ImportError) as ctx:
                build_draft_metadata(
                    plan=_plan("cpu"),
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
    def test_backend_parity_across_raw_bs_3_4_3(self):
        valid_from = torch.tensor([0, 4, 65, 0, 65], dtype=torch.int32, device="npu")
        fused_backend = _DraftGlueParityBackend(valid_from=valid_from)
        ref_backend = _DraftGlueParityBackend(valid_from=valid_from)
        self.assertTrue(
            fused_backend.supports_padded_metadata_preparation_under_graph()
        )
        glue = MetadataGlueGraph("npu:0", strict=True)
        fb = _make_fb()

        def _load_step(raw_bs, seq_lens, req_pool):
            seq = torch.tensor(seq_lens, dtype=torch.int32, device="npu")
            pos = seq[:, None] + torch.arange(_BLOCK, dtype=torch.int64, device="npu")
            fb.seq_lens.copy_(seq)
            fb.positions.copy_(pos.flatten())
            fb.req_pool_indices.copy_(
                torch.tensor(req_pool, dtype=torch.int64, device="npu")
            )
            fb.num_padding = _BS - raw_bs

        steps = (
            (3, [10, 68, 3, 0], [1, 2, 3, 0]),
            (4, [10, 68, 3, 20], [1, 2, 3, 4]),
            (3, [12, 70, 5, 0], [1, 2, 3, 0]),
        )
        _load_step(*steps[0])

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
            _load_step(raw_bs, seq_lens, req_pool)
            with envs.SGLANG_NPU_DSV41_DRAFT_META_GLUE_FUSED.override(True):
                glue.run(fused_backend, fb, key=_BS)
            with envs.SGLANG_NPU_DSV41_DRAFT_META_GLUE_FUSED.override(False):
                ref_backend.init_forward_metadata_out_graph(fb)
            torch.npu.synchronize()
            fused_fm, ref_fm = (
                fused_backend.forward_metadata,
                ref_backend.forward_metadata,
            )
            torch.testing.assert_close(
                fused_fm.actual_seq_lengths_kv.cpu(), ref_fm.actual_seq_lengths_kv.cpu()
            )
            torch.testing.assert_close(fused_fm.swa_loc.cpu(), ref_fm.swa_loc.cpu())
            torch.testing.assert_close(
                fused_fm.swa_page_table[:raw_bs].cpu(),
                ref_fm.swa_page_table[:raw_bs].cpu(),
            )
            torch.testing.assert_close(
                fused_fm.ori_topk_length.cpu(), ref_fm.ori_topk_length.cpu()
            )
            fused_idx, ref_idx = (
                fused_fm.ori_sparse_indices.cpu(),
                ref_fm.ori_sparse_indices.cpu(),
            )
            for r, length in enumerate(
                fused_fm.ori_topk_length.cpu().squeeze(-1).tolist()
            ):
                if length > 0:
                    torch.testing.assert_close(
                        fused_idx[r, :, :length], ref_idx[r, :, :length]
                    )
                else:
                    self.assertEqual(int(fused_idx[r, 0, 0]), 0)
                    self.assertTrue(bool((fused_idx[r, 0, 1:] == -1).all()))

    def test_warmup_fusion_error_raises_in_ci(self):
        backend = _DraftGlueParityBackend(
            valid_from=torch.tensor([0, 4, 65, 0], dtype=torch.int32, device="npu")
        )
        glue = MetadataGlueGraph("npu:0", strict=True)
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
                glue.run(backend, _make_fb(), key=_BS)
        self.assertFalse(backend._draft_glue_failed)
        self.assertFalse(glue.is_captured(_BS))


if _HAS_NPU:

    class _DraftGlueParityBackend(DeepseekV4AscendAttnBackend):
        """Minimal real-method backend fixture for NPU draft-glue parity tests."""

        requires_eager_metadata = False

        def __init__(self, *, valid_from):
            self.device = torch.device("npu")
            self.page_size = _PAGE_SIZE
            self._dsv4_sliding_window_size = _WINDOW
            self._dsv4_is_v41_model = True
            self._dsv4_has_low_ratio = self._dsv4_has_c4 = self._dsv4_has_c128 = False
            self._dsv4_compress_ratios = ()
            self._dsv4_unique_compress_ratios = []
            self._dsv4_graph_tokens_per_req = _BLOCK
            self._dsv41_device_seq_lens = True
            self._is_dspark_algorithm = self._is_dspark_draft_worker = True
            self.is_draft_worker = True
            self.needs_cpu_seq_lens = self.is_hybrid_swa = False
            self.request_window = self.request_window_controller = None
            self.full_to_swa_index_mapping = self.attn_backend_list = None
            self._graph_table_high_water = {}
            self.token_to_kv_pool = SimpleNamespace(
                swa_req_ring_size=_RING, swa_valid_from=valid_from
            )

            plan = _plan("npu")
            plan.page_table.fill_(-1)
            plan.sparse_indices.fill_(-1)
            self.graph_metadata = {
                "block_tables": torch.zeros(
                    (_BS, _PAGES), dtype=torch.int32, device="npu"
                ),
                "swa_page_table": plan.page_table,
                "ori_sparse_indices": plan.sparse_indices,
                "ori_topk_length": plan.sparse_lengths,
            }
            fm = SimpleNamespace(
                start_pos=plan.start_pos,
                seqused=plan.seqused,
                actual_seq_lengths_kv=plan.actual_kv,
                actual_seq_lengths_q_pa=torch.arange(
                    0, _TOKENS + 1, _BLOCK, dtype=torch.int32, device="npu"
                ),
                swa_loc=plan.swa_loc,
                swa_page_table=plan.page_table,
                ori_sparse_indices=plan.sparse_indices,
                ori_topk_length=plan.sparse_lengths,
                draft_metadata_plan=plan,
                dsv4_cycle_state_block_table=None,
                dsv4_explicit_state_block_tables={},
                seq_lens_cpu_int=None,
                request_window_layout=None,
            )
            self.graph_metadata[_BS] = self.forward_metadata = fm

        def glue_draft_metadata(self) -> str:
            return ""

        def requires_eager_metadata_for(self, _mode) -> bool:
            return False

        def _refresh_graph_kernel_metadata(self, _ctx) -> None:
            pass


if __name__ == "__main__":
    unittest.main()

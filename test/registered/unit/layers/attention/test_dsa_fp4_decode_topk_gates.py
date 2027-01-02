"""CPU unit tests for the gates of the gfx950 FP4 DSA indexer's decode / verify top-k."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=10, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


def _workspace():
    return object()


def _lanes(workspace, scored=False):
    """Fp4TopkLanes whose current stream has ``workspace`` (None: capturing on a
    stream that has none yet)."""
    return SimpleNamespace(max_cols=512, scored=scored, workspace=lambda: workspace)


class TestFp4DecodeTopkGate(CustomTestCase):
    def test_fp4_topk_lanes_only_for_fp4_index_k_on_one_dcp_rank(self):
        """fp4_decode_topk serves only the FP4 indexer's DCP1 decode / verify, so its
        workspaces, allocated before the pools are sized, are not built elsewhere."""
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip
        from sglang.srt.runtime_context import get_parallel

        config = SimpleNamespace(max_position_embeddings=4096, context_len=131072)
        for fp4_index_k, dcp_size, reaches_hardware_check in (
            (True, 1, True),
            (True, 2, False),
            (False, 1, False),
        ):
            indexer = SimpleNamespace(fp4_index_k=fp4_index_k, index_topk=2048)
            with (
                get_parallel().override(attn_dcp_size=dcp_size),
                patch(
                    "sglang.srt.layers.attention.dsa.gfx950_fused_indexer.supported_hardware",
                    return_value=False,
                ) as hardware,
            ):
                self.assertIsNone(dsa_indexer_hip.fp4_topk_lanes(indexer, config))
            self.assertEqual(hardware.called, reaches_hardware_check)

    def test_fp4_decode_topk_runs_only_in_place_of_the_legacy_fused_kernel(self):
        """The gfx950 top-k reads page_table_1 row r for logits row r and
        returns transformed slots: what the legacy fused PAGED transform returns
        for decode and verify, whose cu_seqlens_q is an arange, and nothing else
        (draft-extend rows, unfused or v2 top-k, oversized batches)."""
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
            DSATopKBackend,
            TopkTransformMethod,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        rows, width = 8, 256
        workspace = dsa_indexer_hip.Fp4TopkWorkspace(
            ghist=torch.zeros(16, 1, dtype=torch.int32),
            cursor=torch.zeros(16, 32, dtype=torch.int32),
            cand_idx=torch.zeros(16, 512, dtype=torch.int32),
            cand_val=torch.zeros(16, 512),
        )
        indexer = SimpleNamespace(_fp4_topk=_lanes(workspace))
        logits = torch.zeros(rows, width)
        row_ends = torch.full((rows,), width, dtype=torch.int32)
        page_table_1 = torch.zeros(rows, width, dtype=torch.int32)

        def meta(**changes):
            fields = dict(
                force_unfused_topk=False,
                topk_transform_method=TopkTransformMethod.PAGED,
                topk_backend=DSATopKBackend.SGL_KERNEL,
                get_page_table_1=lambda: page_table_1,
            )
            fields.update(changes)
            return SimpleNamespace(**fields)

        def batch(mode):
            return SimpleNamespace(forward_mode=mode)

        calls = []

        def fake_topk(*args):
            calls.append(args)
            return "slots"

        decode = batch(ForwardMode.DECODE)
        with (
            envs.SGLANG_OPT_USE_TOPK_V2.override(False),
            patch.object(dsa_indexer_hip, "_FP4_TOPK_MIN_COLS", width),
            patch(
                "sglang.kernels.ops.attention.dsa.hip_gfx950.topk.topk_from_logits",
                side_effect=fake_topk,
            ),
        ):
            for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
                self.assertEqual(
                    dsa_indexer_hip.fp4_decode_topk(
                        indexer, batch(mode), meta(), logits, row_ends
                    ),
                    "slots",
                )
            # slots through page_table_1, keys only below the lengths the scorer wrote
            self.assertIs(calls[0][2], page_table_1)
            self.assertIs(calls[0][1], row_ends)
            declined = [
                (batch(ForwardMode.DRAFT_EXTEND_V2), meta(), logits),
                (batch(ForwardMode.EXTEND), meta(), logits),
                (decode, meta(force_unfused_topk=True), logits),
                (
                    decode,
                    meta(topk_transform_method=TopkTransformMethod.RAGGED),
                    logits,
                ),
                (decode, meta(topk_backend=DSATopKBackend.FLASHINFER), logits),
                (decode, meta(get_page_table_1=lambda: None), logits),
                (decode, meta(get_page_table_1=lambda: page_table_1[:4]), logits),
                (decode, meta(), torch.zeros(17, width)),
                (decode, meta(), torch.zeros(rows, 1024)),
            ]
            for fb, md, lg in declined:
                self.assertIsNone(
                    dsa_indexer_hip.fp4_decode_topk(indexer, fb, md, lg, row_ends)
                )
            with envs.SGLANG_DSA_FUSE_TOPK.override(False):
                self.assertIsNone(
                    dsa_indexer_hip.fp4_decode_topk(
                        indexer, decode, meta(), logits, row_ends
                    )
                )
            with envs.SGLANG_OPT_USE_TOPK_V2.override(True):
                self.assertIsNone(
                    dsa_indexer_hip.fp4_decode_topk(
                        indexer, decode, meta(), logits, row_ends
                    )
                )
            for lanes in (None, _lanes(None)):
                self.assertIsNone(
                    dsa_indexer_hip.fp4_decode_topk(
                        SimpleNamespace(_fp4_topk=lanes),
                        decode,
                        meta(),
                        logits,
                        row_ends,
                    )
                )
        self.assertEqual(len(calls), 2)

    def test_fp4_decode_topk_row_and_width_limits(self):
        """fp4_decode_topk takes 1.._FP4_TOPK_MAX_ROWS rows (decode batches and
        1, 2 or 4 verify requests of 8 rows) of logits and page tables at least
        _FP4_TOPK_MIN_COLS wide, the widths it was measured faster on."""
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
            DSATopKBackend,
            TopkTransformMethod,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        max_rows = dsa_indexer_hip._FP4_TOPK_MAX_ROWS
        min_cols = dsa_indexer_hip._FP4_TOPK_MIN_COLS
        self.assertEqual((max_rows, min_cols), (32, 65536))
        scratch = torch.zeros(1, 1, dtype=torch.int32)
        workspace = dsa_indexer_hip.Fp4TopkWorkspace(
            ghist=scratch, cursor=scratch, cand_idx=scratch, cand_val=scratch
        )
        lanes = SimpleNamespace(
            max_cols=2 * min_cols, scored=False, workspace=lambda: workspace
        )
        indexer = SimpleNamespace(_fp4_topk=lanes)
        # one element a row: the gate reads shapes only
        table = torch.zeros(1, 1, dtype=torch.int32)

        def run(rows, width, table_width=None, mode=ForwardMode.DECODE):
            page_table_1 = table.expand(max_rows + 1, table_width or width)
            metadata = SimpleNamespace(
                force_unfused_topk=False,
                topk_transform_method=TopkTransformMethod.PAGED,
                topk_backend=DSATopKBackend.SGL_KERNEL,
                get_page_table_1=lambda: page_table_1,
            )
            return dsa_indexer_hip.fp4_decode_topk(
                indexer,
                SimpleNamespace(forward_mode=mode),
                metadata,
                torch.zeros(1, 1).expand(rows, width),
                torch.zeros(rows, dtype=torch.int32),
            )

        verify = ForwardMode.TARGET_VERIFY
        with (
            envs.SGLANG_OPT_USE_TOPK_V2.override(False),
            patch(
                "sglang.kernels.ops.attention.dsa.hip_gfx950.topk.topk_from_logits",
                return_value="slots",
            ) as topk,
        ):
            for rows in (1, 2, 4, 16, max_rows):
                self.assertEqual(run(rows, min_cols), "slots", rows)
            for rows in (8, 16, max_rows):
                self.assertEqual(run(rows, min_cols, mode=verify), "slots", rows)
            self.assertEqual(run(8, 2 * min_cols), "slots")
            self.assertEqual(topk.call_count, 9)
            self.assertIsNone(run(max_rows + 1, min_cols))
            self.assertIsNone(run(8, min_cols - 64))
            self.assertIsNone(run(8, min_cols, table_width=min_cols - 64))
            self.assertIsNone(run(8, 2 * min_cols + 64))
            self.assertEqual(topk.call_count, 9)

    def test_fp4_decode_scored_topk_takes_only_one_request(self):
        """The gfx950 FP4 scorer stands in for FlyDSL's logits and the gfx950
        top-k for one request's decode row of 32 heads on fp32 weights, where
        nothing rewrites the logits after scoring (its histogram counts them as
        scored)."""
        from sglang.kernels.ops.attention.dsa import fp4_index_hip
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
            DSATopKBackend,
            TopkTransformMethod,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        width = 256
        workspace = dsa_indexer_hip.Fp4TopkWorkspace(
            ghist=torch.zeros(16, 1, dtype=torch.int32),
            cursor=torch.zeros(16, 32, dtype=torch.int32),
            cand_idx=torch.zeros(16, 512, dtype=torch.int32),
            cand_val=torch.zeros(16, 512),
            scored_ghist=torch.zeros(16, 1, dtype=torch.int32),
        )
        page_table_1 = torch.zeros(32, width, dtype=torch.int32)
        buffers = (torch.zeros(1), torch.zeros(1))

        def indexer(**changes):
            fields = dict(
                _fp4_topk=_lanes(workspace, scored=True),
                num_init_tokens=0,
                num_local_tokens=0,
            )
            fields.update(changes)
            return SimpleNamespace(**fields)

        def meta(**changes):
            fields = dict(
                force_unfused_topk=False,
                topk_transform_method=TopkTransformMethod.PAGED,
                topk_backend=DSATopKBackend.SGL_KERNEL,
                get_page_table_1=lambda: page_table_1,
            )
            fields.update(changes)
            return SimpleNamespace(**fields)

        def run(
            idx,
            mode,
            seqs,
            rows_per_seq=1,
            md=None,
            dtype=torch.float32,
            heads=32,
            weight_heads=None,
        ):
            rows = seqs * rows_per_seq
            query = fp4_index_hip.Fp4IndexQuery(
                payload=torch.zeros(rows, heads, 64, dtype=torch.uint8),
                scale=torch.zeros(rows, 1, 4, 16, 4, dtype=torch.uint8),
            )
            return dsa_indexer_hip.fp4_decode_scored_topk(
                idx,
                SimpleNamespace(forward_mode=mode),
                md if md is not None else meta(),
                query,
                torch.zeros(rows, weight_heads or heads, dtype=dtype),
                buffers,
                # a request's first row of the per-row table, as fp4_topk_paged passes it
                torch.zeros(rows, 4, dtype=torch.int32)[::rows_per_seq],
                torch.arange(0, rows + 1, rows_per_seq, dtype=torch.int32),
                torch.full((rows,), width, dtype=torch.int32),
                width,
            )

        calls = []

        def fake_topk(*args):
            calls.append(args)
            return "slots"

        decode, verify = ForwardMode.DECODE, ForwardMode.TARGET_VERIFY
        bare = dsa_indexer_hip.Fp4TopkWorkspace(
            ghist=workspace.ghist,
            cursor=workspace.cursor,
            cand_idx=workspace.cand_idx,
            cand_val=workspace.cand_val,
        )
        with (
            envs.SGLANG_OPT_USE_TOPK_V2.override(False),
            patch.object(dsa_indexer_hip, "_FP4_TOPK_MIN_COLS", width),
            patch(
                "sglang.kernels.ops.attention.dsa.hip_gfx950.fp4_logits.fp4_paged_mqa_topk",
                side_effect=fake_topk,
            ),
        ):
            self.assertEqual(run(indexer(), decode, 1), "slots")
            # FlyDSL's scorer inputs, then the top-k's page_table_1 and scratch
            args = calls[-1]
            self.assertIs(args[2], buffers[0])
            self.assertIs(args[3], buffers[1])
            self.assertEqual(args[7], width)
            self.assertIs(args[8], page_table_1)
            self.assertIs(args[9], workspace.scored_ghist)
            self.assertIs(args[10], workspace.cursor)
            declined = [
                dict(idx=indexer(_fp4_topk=None), mode=decode, seqs=1),
                dict(idx=indexer(_fp4_topk=_lanes(bare)), mode=decode, seqs=1),
                # capturing on a stream with no workspace yet
                dict(
                    idx=indexer(_fp4_topk=_lanes(None, scored=True)),
                    mode=decode,
                    seqs=1,
                ),
                dict(idx=indexer(num_init_tokens=1), mode=decode, seqs=1),
                dict(idx=indexer(num_local_tokens=1), mode=decode, seqs=1),
                # more than one request: uneven contexts lose to FlyDSL's logits
                dict(idx=indexer(), mode=decode, seqs=2),
                dict(idx=indexer(), mode=decode, seqs=4),
                dict(idx=indexer(), mode=verify, seqs=2, rows_per_seq=8),
                # one request's verify rows are no faster than FlyDSL's logits + k_hist
                dict(idx=indexer(), mode=verify, seqs=1, rows_per_seq=8),
                dict(idx=indexer(), mode=verify, seqs=1, rows_per_seq=4),
                dict(idx=indexer(), mode=decode, seqs=1, dtype=torch.bfloat16),
                # head counts the 32-head scorer rejects go to FlyDSL
                dict(idx=indexer(), mode=decode, seqs=1, heads=16),
                dict(idx=indexer(), mode=decode, seqs=1, heads=48),
                dict(idx=indexer(), mode=decode, seqs=1, heads=64),
                dict(idx=indexer(), mode=decode, seqs=1, weight_heads=64),
                dict(idx=indexer(), mode=ForwardMode.DRAFT_EXTEND_V2, seqs=1),
                dict(
                    idx=indexer(), mode=decode, seqs=1, md=meta(force_unfused_topk=True)
                ),
            ]
            for case in declined:
                self.assertIsNone(run(**case), case)
        self.assertEqual(len(calls), 1)

    def test_gfx950_topk_entry_points_refuse_other_devices(self):
        """The kernel registry lists them as HIP, all it can say, so each entry
        point refuses another device before it builds or launches anything."""
        from sglang.kernels.ops.attention.dsa.hip_gfx950 import (
            fp4_logits,
            loader,
            topk,
        )

        x = torch.zeros(8, 4)
        for hip in (None, SimpleNamespace(gcn_arch="gfx942")):
            with (
                patch.object(
                    loader, "current_arch", return_value=SimpleNamespace(hip=hip)
                ),
                patch.object(loader, "topk_select_module") as topk_module,
                patch.object(loader, "fp4_logits_module") as fp4_logits_module,
            ):
                with self.assertRaisesRegex(RuntimeError, "gfx950-only"):
                    topk.topk_from_logits(x, x, x, x, x, x, x, 64)
                with self.assertRaisesRegex(RuntimeError, "gfx950-only"):
                    fp4_logits.fp4_paged_mqa_topk(
                        SimpleNamespace(shape=(8,)), x, x, x, x, x, x, 4, x, x, x, x, x
                    )
            topk_module.assert_not_called()
            fp4_logits_module.assert_not_called()

    def test_fp4_topk_lanes_give_each_stream_its_own_workspace(self):
        """No two streams share a workspace: the reserved ones go to the first
        two streams to launch (capturing or not), a third gets its own, and a
        stream capturing without one gets none, so it takes the legacy top-k."""
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip

        eager, graphs, made = _workspace(), _workspace(), []

        def new_workspace(device, max_cols, scored):
            made.append((device, max_cols, scored))
            return _workspace()

        lanes = dsa_indexer_hip.Fp4TopkLanes(
            device=3, max_cols=512, scored=True, reserved=[eager, graphs]
        )
        current = [(1, False)]
        with (
            patch.object(
                dsa_indexer_hip, "_current_stream", side_effect=lambda d: current[0]
            ),
            patch.object(
                dsa_indexer_hip, "_new_fp4_topk_workspace", side_effect=new_workspace
            ),
        ):
            self.assertIs(lanes.workspace(), eager)
            current[0] = (2, True)
            self.assertIs(lanes.workspace(), graphs)
            # every graph captured on a stream launches with its workspace
            self.assertIs(lanes.workspace(), graphs)
            # a zero fill captured now would only run at replay
            current[0] = (3, True)
            self.assertIsNone(lanes.workspace())
            self.assertEqual(made, [])
            current[0] = (3, False)
            third = lanes.workspace()
            self.assertEqual(made, [(3, 512, True)])
            current[0] = (3, True)
            self.assertIs(lanes.workspace(), third)
            current[0] = (1, False)
            self.assertIs(lanes.workspace(), eager)
        self.assertEqual(len({id(eager), id(graphs), id(third)}), 3)
        self.assertEqual(len(made), 1)

    def test_fp4_topk_paged_dcp1_dispatches_scored_then_fused_and_keeps_sharded(self):
        """On DCP=1, fp4_topk_paged tries fp4_decode_scored_topk before FlyDSL and
        fp4_decode_topk after masking; on sharded DCP>1 it keeps dcp_local_topk."""
        from sglang.kernels.ops.attention.dsa import fp4_index_hip
        from sglang.srt.layers.attention.dsa import dsa_dcp_sharded, dsa_indexer_hip
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.runtime_context import get_parallel

        # 12 query rows with 8 real rows tests padding restoration to (12, 4) across all DCP=1 paths.
        q = fp4_index_hip.Fp4IndexQuery(
            payload=torch.zeros(12, 32, 64, dtype=torch.uint8),
            scale=torch.zeros(12, 4, 64, dtype=torch.uint8),
        )
        weights = torch.ones(12, 32, 1, dtype=torch.float32)
        tables = torch.arange(1, 33, dtype=torch.int32).view(8, 4)
        seqlens = torch.full((8,), 128, dtype=torch.int32)
        req_lens = torch.full((1,), 128, dtype=torch.int32)
        pool = SimpleNamespace(
            index_page_size=64,
            get_index_k_fp4_buffers=lambda lid: (torch.zeros(1), torch.zeros(1)),
        )
        fb = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY, input_ids=torch.arange(8)
        )
        scored_res = torch.full((8, 4), 11, dtype=torch.int32)
        fused_res = torch.full((8, 4), 22, dtype=torch.int32)
        legacy_res = torch.full((8, 4), 33, dtype=torch.int32)
        sharded_res = torch.full((8, 4), 44, dtype=torch.int32)
        meta = SimpleNamespace(
            get_page_table_64=lambda: tables,
            get_seqlens_expanded=lambda: seqlens,
            get_seqlens_int32=lambda: req_lens,
            get_dsa_extend_len_cpu=lambda: [8],
            paged_mqa_ctx_lens_2d=seqlens.view(1, 8),
            attn_metadata=SimpleNamespace(topk_v2_plan=None, dcp_topk_length=None),
            topk_transform=lambda logits, k: legacy_res,
        )
        indexer = SimpleNamespace(
            index_topk=4,
            _mask_init_and_local_tokens=lambda logits, lens: logits,
        )
        with (
            forward_context(
                ForwardContext(attn_backend=SimpleNamespace(token_to_kv_pool=pool))
            ),
            get_parallel().override(attn_dcp_size=1),
            patch.object(
                fp4_index_hip,
                "fp4_paged_mqa_logits",
                return_value=torch.zeros(8, 256),
            ) as flydsl_spy,
            patch.object(
                dsa_indexer_hip, "fp4_decode_scored_topk", return_value=scored_res
            ),
            patch.object(dsa_indexer_hip, "fp4_decode_topk", return_value=fused_res),
        ):
            out_s = dsa_indexer_hip.fp4_topk_paged(indexer, fb, 0, q, weights, meta)
            self.assertEqual(tuple(out_s.shape), (12, 4))
            self.assertTrue(torch.equal(out_s[:8], scored_res))
            self.assertTrue(torch.all(out_s[8:] == -1))
            flydsl_spy.assert_not_called()

        with (
            forward_context(
                ForwardContext(attn_backend=SimpleNamespace(token_to_kv_pool=pool))
            ),
            get_parallel().override(attn_dcp_size=1),
            patch.object(
                fp4_index_hip,
                "fp4_paged_mqa_logits",
                return_value=torch.zeros(8, 256),
            ) as flydsl_spy,
            patch.object(
                dsa_indexer_hip, "fp4_decode_scored_topk", return_value=None
            ) as scored_spy,
            patch.object(dsa_indexer_hip, "fp4_decode_topk", return_value=fused_res),
        ):
            fb = SimpleNamespace(
                forward_mode=fb.forward_mode, input_ids=fb.input_ids.clone()
            )
            out_f = dsa_indexer_hip.fp4_topk_paged(indexer, fb, 0, q, weights, meta)
            self.assertEqual(tuple(out_f.shape), (12, 4))
            self.assertTrue(torch.equal(out_f[:8], fused_res))
            self.assertTrue(torch.all(out_f[8:] == -1))
            flydsl_spy.assert_called_once()
            query_starts = scored_spy.call_args.args[7]
            self.assertIs(flydsl_spy.call_args.args[5], query_starts)
            dsa_indexer_hip.fp4_topk_paged(indexer, fb, 1, q, weights, meta)
            self.assertIs(flydsl_spy.call_args.args[5], query_starts)

        with (
            forward_context(
                ForwardContext(attn_backend=SimpleNamespace(token_to_kv_pool=pool))
            ),
            get_parallel().override(attn_dcp_size=1),
            patch.object(
                fp4_index_hip,
                "fp4_paged_mqa_logits",
                return_value=torch.zeros(8, 256),
            ) as flydsl_spy,
            patch.object(dsa_indexer_hip, "fp4_decode_scored_topk", return_value=None),
            patch.object(dsa_indexer_hip, "fp4_decode_topk", return_value=None),
        ):
            out_l = dsa_indexer_hip.fp4_topk_paged(indexer, fb, 0, q, weights, meta)
            self.assertEqual(tuple(out_l.shape), (12, 4))
            self.assertTrue(torch.equal(out_l[:8], legacy_res))
            self.assertTrue(torch.all(out_l[8:] == -1))
            flydsl_spy.assert_called_once()

        with (
            forward_context(
                ForwardContext(attn_backend=SimpleNamespace(token_to_kv_pool=pool))
            ),
            get_parallel().override(attn_dcp_size=8),
            patch.object(
                fp4_index_hip,
                "fp4_paged_mqa_logits",
                return_value=torch.zeros(8, 256),
            ),
            patch.object(
                dsa_dcp_sharded, "dcp_local_topk", return_value=sharded_res
            ) as dcp_spy,
        ):
            self.assertIs(
                dsa_indexer_hip.fp4_topk_paged(indexer, fb, 0, q, weights, meta),
                sharded_res,
            )
            dcp_spy.assert_called_once()

    def test_fp4_topk_lanes_keyed_in_runtime_resources(self):
        """FP4 top-k workspaces live in get_resources().buffers keyed by (device, max_cols, scored)."""
        from sglang.kernels.ops.attention.dsa.hip_gfx950 import fp4_logits, loader, topk
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip
        from sglang.srt.runtime_context import get_parallel, get_resources

        get_resources().buffers.pop(dsa_indexer_hip._FP4_TOPK_LANES_BUFFER, None)
        indexer = SimpleNamespace(
            fp4_index_k=True, index_topk=topk.TOPK, n_heads=fp4_logits.HEADS
        )
        with (
            get_parallel().override(attn_dcp_size=1),
            patch(
                "sglang.srt.layers.attention.dsa.gfx950_fused_indexer.supported_hardware",
                return_value=True,
            ),
            patch.object(loader, "topk_select_module_or_none", return_value=object()),
            patch.object(loader, "fp4_logits_modules_or_none", return_value=object()),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(
                dsa_indexer_hip, "_fp4_topk_selector_reachable", return_value=True
            ),
            patch(
                "sglang.srt.mem_cache.allocation_sizing.get_req_to_token_row_width",
                side_effect=lambda pos: pos,
            ),
            patch.object(
                dsa_indexer_hip,
                "_new_fp4_topk_workspace",
                side_effect=lambda d, mc, sc: (d, mc, sc),
            ),
        ):
            lanes_a = dsa_indexer_hip.fp4_topk_lanes(
                indexer,
                SimpleNamespace(context_len=70000),
            )
            lanes_b = dsa_indexer_hip.fp4_topk_lanes(
                indexer,
                SimpleNamespace(max_position_embeddings=1 << 20, context_len=131072),
            )
        self.assertGreaterEqual(lanes_a.max_cols, 70000)
        self.assertLess(lanes_a.max_cols, lanes_b.max_cols)
        self.assertIsNot(lanes_a, lanes_b)
        self.assertIn(dsa_indexer_hip._FP4_TOPK_LANES_BUFFER, get_resources().buffers)
        get_resources().buffers.pop(dsa_indexer_hip._FP4_TOPK_LANES_BUFFER, None)

    def test_fp4_topk_lanes_follow_the_served_context_and_skip_narrow_servers(self):
        """Kimi-K3.1 builds its language model from text_config, so ModelConfig must
        publish the served context_len there; the reservation follows it, and a
        server whose req_to_token rows stay below the selector's minimum (slack
        excluded) builds and reserves nothing."""
        from tempfile import TemporaryDirectory

        from sglang.kernels.ops.attention.dsa.hip_gfx950 import fp4_logits, loader, topk
        from sglang.srt.configs.kimi_k3 import KimiK3Config
        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip
        from sglang.srt.runtime_context import get_parallel

        indexer = SimpleNamespace(
            fp4_index_k=True, index_topk=topk.TOPK, n_heads=fp4_logits.HEADS
        )
        for served, reserved in (
            (32768, False),
            (65280, False),
            (65535, False),
            (65536, True),
            (None, True),
        ):
            with TemporaryDirectory() as checkpoint:
                KimiK3Config(
                    architectures=["KimiK3ForConditionalGeneration"],
                    text_config={
                        "max_position_embeddings": 1 << 20,
                        "qk_nope_head_dim": 128,
                        "qk_rope_head_dim": 64,
                        "kv_lora_rank": 512,
                        "v_head_dim": 128,
                    },
                ).save_pretrained(checkpoint)
                model_config = ModelConfig(model_path=checkpoint, context_length=served)
            text_config = model_config.hf_config.text_config
            self.assertEqual(text_config.context_len, served or 1 << 20)
            with (
                get_parallel().override(attn_dcp_size=1),
                patch.object(
                    dsa_indexer_hip.envs.SGLANG_DSA_FUSE_TOPK, "get", return_value=True
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.gfx950_fused_indexer.supported_hardware",
                    return_value=True,
                ),
                patch.object(
                    dsa_indexer_hip, "_fp4_topk_selector_reachable", return_value=True
                ),
                patch.object(
                    loader, "topk_select_module_or_none", return_value=object()
                ) as build,
                patch.object(loader, "fp4_logits_modules_or_none", return_value=None),
                patch.object(torch.cuda, "current_device", return_value=0),
                patch(
                    "sglang.srt.mem_cache.allocation_sizing.get_req_to_token_row_width",
                    side_effect=lambda ctx: ctx,
                ),
                patch.object(
                    dsa_indexer_hip, "_new_fp4_topk_workspace", return_value=object()
                ),
                patch(
                    "sglang.srt.runtime_context.get_resources",
                    return_value=SimpleNamespace(buffers={}),
                ),
            ):
                lanes = dsa_indexer_hip.fp4_topk_lanes(indexer, text_config)
            if reserved:
                width = served or 1 << 20
                self.assertGreaterEqual(lanes.max_cols, width)
                self.assertLess(lanes.max_cols, width + 5 * 64)
            else:
                self.assertIsNone(lanes, served)
                build.assert_not_called()

    def test_fp4_topk_lanes_reserved_only_where_a_backend_takes_the_selector(self):
        """The workspaces are sized before the pools, so they are reserved only when the
        target or draft top-k backend can take the fused selector at run time."""
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip
        from sglang.srt.runtime_context import get_parallel

        config = SimpleNamespace(context_len=131072)
        indexer = SimpleNamespace(fp4_index_k=True, index_topk=2048, n_heads=32)
        for target, draft, algorithm, v2, reserved in (
            ("sgl-kernel", "torch", None, False, True),
            ("torch", "torch", None, False, False),
            ("torch", "sgl-kernel", "EAGLE", False, True),
            ("torch", "sgl-kernel", None, False, False),
            ("sgl-kernel", "sgl-kernel", "EAGLE", True, False),
        ):
            with (
                get_parallel().override(attn_dcp_size=1),
                envs.SGLANG_DSA_FUSE_TOPK.override(True),
                envs.SGLANG_OPT_USE_TOPK_V2.override(v2),
                patch(
                    "sglang.srt.runtime_context.get_exec",
                    return_value=SimpleNamespace(
                        kernel=SimpleNamespace(dsa_topk_backend=target)
                    ),
                ),
                patch(
                    "sglang.srt.runtime_context.get_spec",
                    return_value=SimpleNamespace(
                        speculative_algorithm=algorithm,
                        speculative_dsa_topk_backend=draft,
                    ),
                ),
                patch(
                    "sglang.srt.runtime_context.get_resources",
                    return_value=SimpleNamespace(buffers={}),
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.gfx950_fused_indexer.supported_hardware",
                    return_value=True,
                ),
                patch(
                    "sglang.kernels.ops.attention.dsa.hip_gfx950.loader.topk_select_module_or_none",
                    return_value=object(),
                ),
                patch(
                    "sglang.kernels.ops.attention.dsa.hip_gfx950.loader.fp4_logits_modules_or_none",
                    return_value=None,
                ),
                patch("torch.cuda.current_device", return_value=0),
                patch(
                    "sglang.srt.mem_cache.allocation_sizing.get_req_to_token_row_width",
                    side_effect=lambda pos: pos,
                ),
                patch.object(
                    dsa_indexer_hip,
                    "_new_fp4_topk_workspace",
                    return_value=object(),
                ) as new_workspace,
            ):
                lanes = dsa_indexer_hip.fp4_topk_lanes(indexer, config)
            case = (target, draft, algorithm, v2)
            self.assertEqual(lanes is not None, reserved, case)
            self.assertEqual(new_workspace.called, reserved, case)

    def test_fp4_paged_mqa_topk_refuses_more_rows_than_the_selector_before_scoring(
        self,
    ):
        """65536 rows (8192 requests x 8) would score and then fail in the selector, leaving ghist dirty."""
        from sglang.kernels.ops.attention.dsa.hip_gfx950 import fp4_logits, loader

        with (
            patch.object(loader, "require_gfx950", lambda: None),
            patch.object(loader, "fp4_logits_module") as scorer_module,
            self.assertRaisesRegex(ValueError, "selector's 65535-row limit"),
        ):
            fp4_logits.fp4_paged_mqa_topk(
                SimpleNamespace(shape=(65536,)),
                None,
                None,
                None,
                None,
                None,
                None,
                4096,
                None,
                None,
                None,
                None,
                None,
            )
        scorer_module.assert_not_called()

    def test_fp4_paged_mqa_topk_validates_scratch_before_scoring(self):
        """Malformed cursor/candidate scratch must fail before fp4_logits_hist writes ghist."""
        from unittest.mock import MagicMock

        from sglang.kernels.ops.attention.dsa.hip_gfx950 import fp4_logits, loader

        scorer = MagicMock()
        q = SimpleNamespace(
            shape=(8,),
            payload=torch.zeros(8, 32, 64, dtype=torch.uint8),
            scale=torch.zeros(8, 4, 64, dtype=torch.uint8),
        )
        w = torch.zeros(8, 32, dtype=torch.float32)
        payload = torch.zeros(1, 4096, dtype=torch.uint8)
        scale = torch.zeros(1, 256, dtype=torch.uint8)
        tables = torch.zeros(1, 64, dtype=torch.int32)
        qstarts = torch.tensor([0, 8], dtype=torch.int32)
        row_ends = torch.full((8,), 64, dtype=torch.int32)
        pt1 = torch.zeros(8, 4096, dtype=torch.int32)
        ghist = torch.zeros(8, 64, dtype=torch.int32)
        bad_cursor = torch.zeros(8, 16, dtype=torch.int32)
        cand_idx = torch.zeros(8, 4096, dtype=torch.int32)
        cand_val = torch.zeros(8, 4096, dtype=torch.float32)
        good_cursor = torch.zeros(8, 32, dtype=torch.int32)
        bad_pt1 = torch.zeros(8, 4096, dtype=torch.int64)
        for label, use_pt1, use_cursor in (
            ("bad_cursor", pt1, bad_cursor),
            ("int64_pt1", bad_pt1, good_cursor),
        ):
            with (
                self.subTest(case=label),
                patch.object(loader, "require_gfx950", lambda: None),
                patch.object(loader, "fp4_logits_module", return_value=scorer),
                self.assertRaisesRegex(ValueError, "selection scratch"),
            ):
                fp4_logits.fp4_paged_mqa_topk(
                    q,
                    w,
                    payload,
                    scale,
                    tables,
                    qstarts,
                    row_ends,
                    4096,
                    use_pt1,
                    ghist,
                    use_cursor,
                    cand_idx,
                    cand_val,
                )
        scorer.fp4_logits_hist.assert_not_called()
        self.assertTrue(torch.all(ghist == 0))

    def test_fp4_paged_mqa_topk_rejects_capacity_overflow_before_scoring(self):
        """A selector capacity overflow must not leave the scorer's histogram dirty."""
        from unittest.mock import MagicMock

        from sglang.kernels.ops.attention.dsa.hip_gfx950 import fp4_logits, loader

        scorer, selector = MagicMock(), MagicMock()
        with (
            torch.device("meta"),
            patch.object(loader, "require_gfx950", lambda: None),
            patch.object(loader, "fp4_logits_module", return_value=scorer),
            patch.object(loader, "topk_select_module", return_value=selector),
        ):
            query = SimpleNamespace(
                shape=(1,),
                payload=torch.empty(1, 32, 64, dtype=torch.uint8),
                scale=torch.empty(1, 4, 64, dtype=torch.uint8),
            )
            with self.assertRaisesRegex(ValueError, "selection scratch"):
                fp4_logits.fp4_paged_mqa_topk(
                    query,
                    torch.empty(1, 32),
                    torch.empty(1, 4096, dtype=torch.uint8),
                    torch.empty(1, 256, dtype=torch.uint8),
                    torch.empty(1, 64, dtype=torch.int32),
                    torch.empty(2, dtype=torch.int32),
                    torch.empty(1, dtype=torch.int32),
                    4096,
                    torch.empty(1, 4096, dtype=torch.int32),
                    torch.zeros(1, 64, dtype=torch.int32),
                    torch.zeros(1, 32, dtype=torch.int32),
                    torch.empty(1, 1 << 32, dtype=torch.int32),
                    torch.empty(1, 1 << 32),
                )
        scorer.fp4_logits_hist.assert_not_called()
        selector.topk_transform.assert_not_called()


if __name__ == "__main__":
    unittest.main()

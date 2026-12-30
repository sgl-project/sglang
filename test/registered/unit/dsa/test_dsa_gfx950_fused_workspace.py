"""Workspace bookkeeping: the buffers are scratch, so one per (device, fp8
dtype) serves every layer, and it is only ever allocated up front.  A counting
double stands in for _Workspace, so only the bookkeeping is under test."""

import unittest
from unittest import mock

from sglang.srt.layers.attention.dsa import gfx950_fused_indexer as fd
from sglang.test.ci.ci_register import register_amd_ci

# GLM-5.2: 78 target layers + 1 draft layer, each with its own Indexer.
NUM_LAYERS = 79


register_amd_ci(est_time=0, suite="base-b-test-1-gpu-small-amd-mi35x")


_REAL_WORKSPACE = fd._Workspace


class CountingWorkspace:
    made = 0

    def __init__(self, *, device, max_cols, fp8_dtype):
        CountingWorkspace.made += 1
        self.max_cols = max_cols
        self.page_table = None


class TestFusedIndexerWorkspace(unittest.TestCase):
    def setUp(self):
        CountingWorkspace.made = 0
        fd._WORKSPACES.clear()
        fd._WARNED_TOO_NARROW = False
        fd._WARNED_NO_WORKSPACE = False
        patch = mock.patch.object(fd, "_Workspace", CountingWorkspace)
        patch.start()
        self.addCleanup(patch.stop)

    def _state(self):
        state = fd.Gfx950FusedIndexer.__new__(fd.Gfx950FusedIndexer)
        state.workspace = None
        return state

    def test_one_allocation_serves_every_layer(self):
        layers = [self._state() for _ in range(NUM_LAYERS)]
        for state in layers:
            fd.prealloc_workspace(device=0, max_cols=4096, fp8_dtype="f8")
            self.assertTrue(
                state.ensure_workspace(device=0, max_cols=4096, fp8_dtype="f8")
            )
        self.assertEqual(CountingWorkspace.made, 1)
        self.assertIs(layers[0].workspace, layers[-1].workspace)

    def test_devices_do_not_share(self):
        fd.prealloc_workspace(device=0, max_cols=4096, fp8_dtype="f8")
        fd.prealloc_workspace(device=1, max_cols=4096, fp8_dtype="f8")
        self.assertEqual(CountingWorkspace.made, 2)

    def test_decode_never_allocates(self):
        """A buffer allocated during graph capture would live in that graph's
        private pool, so the per-call path only binds what prealloc made, and
        says so rather than turning the path off silently."""
        with self.assertLogs(fd.logger, level="WARNING") as cm:
            ok = self._state().ensure_workspace(device=0, max_cols=4096, fp8_dtype="f8")
        self.assertFalse(ok)
        self.assertIn("no workspace was preallocated", "".join(cm.output))
        self.assertEqual(CountingWorkspace.made, 0)

    def test_narrow_workspace_refuses_and_warns(self):
        """The refusal disables the feature for the rest of the run while every
        other log line still reports it as enabled, so it must say so."""
        fd.prealloc_workspace(device=0, max_cols=131072, fp8_dtype="f8")
        with self.assertLogs(fd.logger, level="WARNING") as cm:
            ok = self._state().ensure_workspace(
                device=0, max_cols=1048576, fp8_dtype="f8"
            )
        self.assertFalse(ok)
        self.assertIn("131072", "".join(cm.output))
        self.assertIn("1048576", "".join(cm.output))
        self.assertEqual(CountingWorkspace.made, 1)

    def test_workspace_row_cap_covers_64_not_65(self):
        """Real _Workspace buffers must accommodate 64 verify rows (B16 EAGLE
        3/1/4) and remain bounded below 65 rows."""
        import torch

        class _FakeTopk:
            @staticmethod
            def hist_stride():
                return 4160

        max_cols = 4096
        with mock.patch.object(
            fd.loader, "modules", return_value=(None, None, None, _FakeTopk())
        ):
            ws = _REAL_WORKSPACE(
                device=torch.device("cpu"),
                max_cols=max_cols,
                fp8_dtype=torch.float8_e4m3fn,
            )

        for tensor in (
            ws.logits,
            ws.q_fp8,
            ws.head_gate,
            ws.q_proj,
            ws.kw,
            ws.ghist,
            ws.cursor,
            ws.cand_idx,
            ws.cand_val,
        ):
            self.assertEqual(tensor.shape[0], 64)
        self.assertEqual(ws.page_table.numel(), 64 * (max_cols // fd.PAGE_SIZE))

    def test_row_guard_accepts_64_and_rejects_65(self):
        """hist_topk_paged enforces MAX_ROWS before launching kernels: 65 rows
        must return None while 64 rows passes the row-count guard."""
        from types import SimpleNamespace

        import torch

        from sglang.srt.layers.attention.dsa import dsa_indexer_hip

        class _DummyPool:
            index_page_size = fd.PAGE_SIZE

        def _call(rows: int):
            q_fp8 = torch.zeros(
                rows, fd.N_HEADS, fd.HEAD_DIM, dtype=torch.float8_e4m3fn
            )
            weights = torch.zeros(rows, fd.N_HEADS, dtype=torch.float32)
            seqlens = torch.full((rows,), fd.PAGE_SIZE, dtype=torch.int32)
            mode = SimpleNamespace(
                is_decode_or_idle=lambda: True, is_target_verify=lambda: False
            )
            fb = SimpleNamespace(forward_mode=mode)
            meta = SimpleNamespace(
                force_unfused_topk=False,
                get_page_table_64=lambda: torch.zeros(rows, 1, dtype=torch.int32),
            )
            indexer = SimpleNamespace(n_heads=fd.N_HEADS, head_dim=fd.HEAD_DIM)
            ws = SimpleNamespace(
                max_cols=fd.PAGE_SIZE,
                page_table=torch.zeros(64, dtype=torch.int32),
            )
            with (
                mock.patch(
                    "sglang.srt.model_executor.forward_context.get_token_to_kv_pool",
                    return_value=_DummyPool(),
                ),
                mock.patch.object(
                    fd.loader, "modules", side_effect=RuntimeError("reached_launch")
                ),
            ):
                return dsa_indexer_hip.hist_topk_paged(
                    indexer, ws, fb, 0, q_fp8, weights, seqlens, meta
                )

        with self.assertRaisesRegex(RuntimeError, "reached_launch"):
            _call(64)
        self.assertIsNone(_call(65))


if __name__ == "__main__":
    unittest.main()

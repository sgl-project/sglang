import os
import unittest
from unittest.mock import patch

import torch
from triton.runtime.interpreter import InterpretedFunction

from sglang.kernels.ops.moe import eplb_cute, eplb_map_record
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestEplbMapRecord(CustomTestCase):
    def test_triton_fallback(self):
        ids = torch.arange(16, dtype=torch.int32).view(2, 8)
        dispatch = torch.arange(255, -1, -1)
        limit = torch.tensor(1, dtype=torch.int32)

        def check(routes=ids, mapping=dispatch):
            load = torch.zeros(256, dtype=torch.int32)
            out = eplb_map_record.eplb_map_and_record(routes, mapping, load, limit)
            torch.testing.assert_close(out, 255 - routes)
            torch.testing.assert_close(
                load, torch.bincount(out[0].long(), minlength=256).int()
            )

        kernel = eplb_map_record._eplb_map_record_hist_kernel
        with patch.object(
            eplb_map_record,
            "_eplb_map_record_hist_kernel",
            InterpretedFunction(kernel.fn),
        ):
            with patch.object(eplb_cute, "_has_cutedsl", side_effect=AssertionError):
                check()
                with (
                    patch.object(torch.Tensor, "is_cuda", True),
                    patch.object(torch.version, "cuda", "13.0"),
                ):
                    check(ids.long())
                    check(mapping=dispatch[:, None])
                    with patch.object(
                        torch.compiler, "is_compiling", return_value=True
                    ):
                        check()
            with (
                patch.object(torch.Tensor, "is_cuda", True),
                patch.object(torch.version, "cuda", "13.0"),
                patch.object(eplb_cute, "_has_cutedsl", return_value=False),
            ):
                check()

    def test_cute_launch(self):
        ids = torch.tensor(
            [[0, 1, 1, -2, 384, 5], [1, 1, 2, 2, 2, -1]], dtype=torch.int32
        )
        limit = torch.tensor(1, dtype=torch.int32)

        def compile_kernel(e, mapped, wide, write):
            def run(counts, logical, mapping, out, ptr, n, k):
                valid = (logical >= 0) & (logical < e)
                physical = logical.clone()
                if mapped:
                    self.assertEqual(
                        mapping.dtype, torch.int64 if wide else torch.int32
                    )
                    physical[valid] = mapping[logical[valid]].int()
                if write:
                    out.copy_(physical)
                rows = limit.item() if ptr == limit.data_ptr() else n
                counts.add_(
                    torch.bincount(
                        physical[valid & (torch.arange(n * k) < rows * k)], minlength=e
                    )
                )

            return run

        with (
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(torch.version, "cuda", "13.0"),
            patch.object(eplb_cute, "_has_cutedsl", return_value=True),
            patch.object(eplb_cute, "_compile_cute_map_record", compile_kernel),
        ):
            for dtype in (torch.int32, torch.int64):
                load = torch.ones(384, dtype=torch.int32)
                dispatch = torch.arange(383, -1, -1, dtype=dtype)
                out = eplb_map_record.eplb_map_and_record(ids, dispatch, load, limit)
                self.assertEqual(
                    out.tolist(),
                    [[383, 382, 382, -2, 384, 378], [382, 382, 381, 381, 381, -1]],
                )
                self.assertEqual(load[-6:].tolist(), [2, 1, 1, 1, 3, 2])
                self.assertEqual(load.sum().item(), 388)
            load.zero_()
            eplb_map_record.record_physical_counts(ids, load)
            self.assertEqual(load[:6].tolist(), [1, 4, 3, 0, 0, 1])
            self.assertEqual(load.sum().item(), 9)

    @unittest.skipUnless(
        os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        and torch.version.cuda
        and torch.cuda.is_available(),
        "requires CUDA",
    )
    def test_cute_matches_triton(self):
        if not eplb_cute._has_cutedsl():
            self.skipTest("CuTe DSL unavailable")
        for e in (256, 384):
            for k in (6, 8):
                ids = (
                    torch.arange(517 * k, device="cuda", dtype=torch.int32).view(-1, k)
                    % e
                )
                ids[:8] = 1
                ids[0, :3] = torch.tensor([-1, e, -2], device="cuda")
                reverse = torch.arange(e - 1, -1, -1, device="cuda")
                for dispatch in (reverse, reverse.int(), None):
                    for rows in (None, -1, 93, 600):
                        limit = (
                            None
                            if rows is None
                            else torch.tensor(rows, device="cuda", dtype=torch.int32)
                        )
                        load = torch.ones(e, device="cuda", dtype=torch.int32)
                        expected_load = load.clone()
                        with patch.object(
                            eplb_cute, "_has_cutedsl", return_value=False
                        ):
                            expected = eplb_map_record.eplb_map_and_record(
                                ids, dispatch, expected_load, limit
                            )
                        out = eplb_map_record.eplb_map_and_record(
                            ids, dispatch, load, limit
                        )
                        torch.testing.assert_close(out, expected)
                        torch.testing.assert_close(load, expected_load)
                load = torch.zeros(e, device="cuda", dtype=torch.int32)
                expected_load = torch.zeros_like(load)
                with patch.object(eplb_cute, "_has_cutedsl", return_value=False):
                    eplb_map_record.record_physical_counts(ids, expected_load)
                eplb_map_record.record_physical_counts(ids, load)
                torch.testing.assert_close(load, expected_load)


if __name__ == "__main__":
    unittest.main()

import os
import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.moe import eplb_cute, eplb_map_record
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestEplbMapRecord(CustomTestCase):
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

        # Unsupported expert count falls back cleanly to Triton on CUDA.
        ids = torch.arange(32, device="cuda", dtype=torch.int32).view(4, 8) % 128
        dispatch = torch.arange(127, -1, -1, device="cuda")
        load = torch.zeros(128, device="cuda", dtype=torch.int32)
        out = eplb_map_record.eplb_map_and_record(ids, dispatch, load, None)
        torch.testing.assert_close(out, 127 - ids)
        torch.testing.assert_close(
            load, torch.bincount(out.flatten().long(), minlength=128).int()
        )


if __name__ == "__main__":
    unittest.main()

"""CPU regressions for the DSV4 verify-position fill row selection.

The two eager reference helpers select packed verify rows that complete a
compressed block with direct arithmetic instead of a mask + nonzero. The
expected indices are recomputed here with the original mask + nonzero
reference, so any drift between the two formulations fails the test.
Vendor modules are stubbed: only tensor arithmetic runs, no NPU kernels.
"""

import importlib
import unittest
from types import ModuleType
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _auto_stub(name: str) -> ModuleType:
    mod = ModuleType(name)
    mod.__file__ = None
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)

    def _getattr(attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        return Mock(side_effect=AssertionError(f"Unexpected vendor op: {name}.{attr}"))

    mod.__getattr__ = _getattr
    return mod


def _import_backend():
    names = ["torch_npu", "sgl_kernel_npu", "sgl_kernel_npu.operators"] + [
        f"sgl_kernel_npu.operators.{op}"
        for op in ("attention", "data_move", "indexer", "mem_cache", "norm", "quant")
    ]
    modules = {name: _auto_stub(name) for name in names}
    with patch.dict("sys.modules", modules):
        return importlib.import_module(
            "sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend"
        )


def _ragged_reference_rows(
    ratio: int, final_seq_lens: torch.Tensor, verify_lens: torch.Tensor
) -> torch.Tensor:
    indices = []
    row_offset = 0
    for final_len, verify_len in zip(final_seq_lens.tolist(), verify_lens.tolist()):
        verify_len = int(verify_len)
        if verify_len <= 0:
            continue
        first_seq_number = int(final_len) - verify_len + 1
        seq_numbers = torch.arange(
            first_seq_number, first_seq_number + verify_len, dtype=torch.int64
        )
        local = torch.nonzero(seq_numbers % ratio == 0, as_tuple=False).flatten()
        if local.numel() > 0:
            indices.append(local + row_offset)
        row_offset += verify_len
    return torch.cat(indices) if indices else torch.empty(0, dtype=torch.int64)


def _padding_one_reference_rows(
    ratio: int, seq_lens_cpu: torch.Tensor, n_draft: int
) -> torch.Tensor:
    request_num = seq_lens_cpu.shape[0]
    seq_lens = seq_lens_cpu[:request_num]
    start_positions = seq_lens - n_draft + 1
    abs_positions = start_positions.view(-1, 1) + torch.arange(
        n_draft, dtype=start_positions.dtype
    ).view(1, -1)
    boundary_mask = (abs_positions % ratio == 0) & (seq_lens.view(-1, 1) > 0)
    return torch.nonzero(boundary_mask.flatten(), as_tuple=False).flatten()


class TestDsv4VerifyPositionsCpu(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.backend_module = _import_backend()
        cls.backend = cls.backend_module.DeepseekV4AscendAttnBackend.__new__(
            cls.backend_module.DeepseekV4AscendAttnBackend
        )
        cls.backend._dsv4_compress_ratios = {2, 4, 8}

    def test_ragged_matches_reference(self):
        """Arithmetic row selection equals the mask + nonzero reference."""
        generator = torch.Generator().manual_seed(7)
        for ratio in (2, 4, 8):
            for _ in range(20):
                req_num = int(torch.randint(1, 9, (1,), generator=generator))
                final_lens = torch.randint(3, 200, (req_num,), generator=generator)
                verify_lens = torch.randint(1, 12, (req_num,), generator=generator)
                total_rows = int(verify_lens.sum())
                positions = torch.arange(total_rows, dtype=torch.int64)
                dst = torch.full((total_rows + 5,), -7, dtype=torch.int64)

                self.backend._fill_ragged_verify_positions_cmp_padding_one(
                    positions=positions,
                    dst=dst,
                    ratio=ratio,
                    final_seq_lens_cpu=final_lens,
                    verify_lens_cpu=verify_lens,
                )

                rows = _ragged_reference_rows(ratio, final_lens, verify_lens)
                expected = torch.zeros_like(dst)
                gather = rows[: dst.numel()]
                expected[: gather.numel()] = torch.gather(positions, 0, gather)
                self.assertTrue(
                    torch.equal(dst, expected),
                    f"ratio={ratio} final={final_lens.tolist()} "
                    f"verify={verify_lens.tolist()}",
                )

    def test_ragged_edges(self):
        """Skipped requests, ratios wider than the verify length, and the
        first_seq_number % ratio == 0 start all match the reference."""
        ratio = 8
        final_lens = torch.tensor([8, 0, 15])
        verify_lens = torch.tensor([8, 4, 0])
        positions = torch.arange(12, dtype=torch.int64)
        dst = torch.empty(12, dtype=torch.int64)
        self.backend._fill_ragged_verify_positions_cmp_padding_one(
            positions=positions,
            dst=dst,
            ratio=ratio,
            final_seq_lens_cpu=final_lens,
            verify_lens_cpu=verify_lens,
        )
        rows = _ragged_reference_rows(ratio, final_lens, verify_lens)
        expected = torch.zeros_like(dst)
        expected[: rows.numel()] = torch.gather(positions, 0, rows)
        self.assertTrue(torch.equal(dst, expected))
        # Request 0 starts at seq number 1: its first complete block is row 7.
        # Request 1 spans seq numbers -3..0, completing at 0 (row 3, global 11).
        # Request 2 is skipped (verify_len == 0).
        self.assertEqual(rows.tolist(), [7, 11])

        # A ratio wider than any verify window selects nothing when no seq
        # number in either request is divisible by it; the buffer stays zeroed.
        dst = torch.empty(6, dtype=torch.int64)
        self.backend._fill_ragged_verify_positions_cmp_padding_one(
            positions=positions[:6],
            dst=dst,
            ratio=16,
            final_seq_lens_cpu=torch.tensor([5, 9]),
            verify_lens_cpu=torch.tensor([4, 3]),
        )
        self.assertTrue(torch.equal(dst, torch.zeros(6, dtype=torch.int64)))

    def test_ragged_truncates_to_dst(self):
        """Rows beyond dst.numel() are dropped, matching the reference."""
        ratio = 2
        verify_lens = torch.tensor([10, 10])
        final_lens = torch.tensor([10, 20])
        positions = torch.arange(20, dtype=torch.int64)
        for dst_numel in (3, 7):
            dst = torch.empty(dst_numel, dtype=torch.int64)
            self.backend._fill_ragged_verify_positions_cmp_padding_one(
                positions=positions,
                dst=dst,
                ratio=ratio,
                final_seq_lens_cpu=final_lens,
                verify_lens_cpu=verify_lens,
            )
            rows = _ragged_reference_rows(ratio, final_lens, verify_lens)
            expected = torch.gather(positions, 0, rows[:dst_numel])
            self.assertTrue(torch.equal(dst, expected))

    def test_padding_one_matches_reference(self):
        """Uniform-layout boundary selection equals the mask + nonzero
        reference, including dead rows (seq_len <= 0) and truncation."""
        generator = torch.Generator().manual_seed(11)
        for ratio in (2, 4, 8):
            for n_draft in (1, 3, 8):
                for _ in range(20):
                    request_num = int(torch.randint(1, 7, (1,), generator=generator))
                    seq_lens = torch.randint(
                        -2, 40, (request_num,), generator=generator
                    )
                    total_rows = request_num * n_draft
                    positions = torch.arange(total_rows, dtype=torch.int64)
                    for dst_numel in (total_rows, max(total_rows - 3, 1)):
                        dst = torch.full((dst_numel,), -7, dtype=torch.int64)
                        self.backend._fill_verify_positions_cmp_padding_one(
                            positions=positions,
                            dst=dst,
                            ratio=ratio,
                            seq_lens_cpu=seq_lens,
                            n_draft=n_draft,
                        )
                        rows = _padding_one_reference_rows(ratio, seq_lens, n_draft)[
                            :dst_numel
                        ]
                        expected = torch.zeros_like(dst)
                        if rows.numel():
                            expected[: rows.numel()] = torch.gather(
                                positions, 0, rows
                            ) + (1 - ratio)
                        self.assertTrue(
                            torch.equal(dst, expected),
                            f"ratio={ratio} n_draft={n_draft} "
                            f"seq_lens={seq_lens.tolist()}",
                        )


if __name__ == "__main__":
    unittest.main()

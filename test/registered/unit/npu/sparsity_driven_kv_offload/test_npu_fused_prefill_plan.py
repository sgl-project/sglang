import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")

PATH = (
    Path(__file__).resolve().parents[5]
    / "python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/prefill_kv_plan.py"
)
spec = importlib.util.spec_from_file_location("prefill_test_kv_plan", PATH)
module = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = module
spec.loader.exec_module(module)


class PrefillReferenceTest(CustomTestCase):
    def setUp(self):
        # Exercise framework planning on CPU; device kernel parity is tested by
        # test_sparse_kv_row_metadata.py and the companion NPU kernel tests.
        adapter = ModuleType("sgl_kernel_npu.operators.mem_cache.prefill_plan")

        def prefill_plan(
            request_ids,
            seq_lens,
            request_map,
            total,
            max_seq_len,
            request_rows,
            context_len,
            *,
            current_metadata=None,
            current_valid=None,
            max_current_width=0,
        ):
            if (current_metadata is None) != (current_valid is None):
                raise ValueError("current metadata and validity must be paired")
            rows, positions = [], []
            for req, length in zip(request_ids, seq_lens):
                if req >= 0 and length > 0:
                    rows.extend([int(req)] * int(length))
                    positions.extend(range(int(length)))
            source = request_map[torch.tensor(rows), torch.tensor(positions)]
            current_mapping = None
            if current_metadata is not None and current_valid is not None:
                n = request_ids.numel()
                starts, prefixes, extends, widths = current_metadata.split(n)
                dst = torch.zeros(current_valid.numel(), dtype=torch.long)
                eligible = torch.zeros_like(current_valid, dtype=torch.bool)
                for i, (req, start, prefix, extend, width) in enumerate(
                    zip(
                        request_ids.tolist(),
                        starts.tolist(),
                        prefixes.tolist(),
                        extends.tolist(),
                        widths.tolist(),
                    )
                ):
                    for col in range(extend):
                        row = start + col
                        if req > 0:
                            dst[row] = sum(int(x) for x in seq_lens[:i]) + prefix + col
                            eligible[row] = True
                mask = eligible & current_valid.bool()
                host_mask = torch.ones(total, dtype=torch.bool)
                host_mask[dst[mask]] = False
                current_mapping = (
                    torch.arange(current_valid.numel()),
                    dst,
                    mask,
                    host_mask,
                )
            return (
                source,
                torch.arange(total),
                torch.ones(total, dtype=torch.bool),
                current_mapping,
            )

        adapter.prefill_plan = prefill_plan
        self.enterContext(patch.dict(sys.modules, {adapter.__name__: adapter}))


class TestLogicalPrefillPlan(PrefillReferenceTest):
    def check_case(
        self,
        request_map,
        req,
        lengths,
        prefixes,
        extends,
        locations,
        values,
        valid,
        dtype,
    ):
        manager = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(req_to_token=request_map),
            actual_request_rows=request_map.shape[0],
            logical_max_context_len=request_map.shape[1],
        )

        batch = SimpleNamespace(
            req_pool_indices=torch.tensor(req),
            req_pool_indices_cpu=torch.tensor(req),
            seq_lens=torch.tensor(lengths),
            seq_lens_cpu=torch.tensor(lengths),
            extend_seq_lens_cpu=extends,
            extend_prefix_lens_cpu=prefixes,
            out_cache_loc=torch.tensor(locations),
        )
        host = torch.arange(32, dtype=torch.float32).to(dtype)
        payload = torch.tensor(values, dtype=dtype)
        # Independently assemble request KV in logical order. Current payload
        # row IDs are allocator slots; prefix/current placement follows only
        # prefix and extend lengths, never physical ID equality.
        reference = torch.cat(
            [host[request_map[r, :length]] for r, length in zip(req, lengths)]
        )
        current_row = 0
        output_offset = 0
        slots = (
            extends
            if sum(extends) == len(valid)
            else [len(valid) // len(req)] * len(req)
        )
        for request, length, prefix, extend, width in zip(
            req, lengths, prefixes, extends, slots
        ):
            for col in range(width):
                if col < extend and request > 0 and valid[current_row + col]:
                    reference[output_offset + prefix + col] = payload[current_row + col]
            current_row += width
            output_offset += length
        plan = module.make_fused_prefill_plan(
            batch, manager, current_valid=torch.tensor(valid)
        )
        mapping = plan.current_mapping
        if mapping is None:
            result = host[plan.source].clone()
        else:
            src, dst, mask, host_mask = mapping
            result = torch.empty_like(reference)
            result[host_mask] = host[plan.source[host_mask]]
            result[dst[mask]] = payload[src[mask]]
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
        return mapping

    def test_ragged_and_padded_current_rows(self):
        table = torch.zeros((8, 8), dtype=torch.long)
        table[1, :4] = torch.tensor([4, 7, 10, 11])
        table[2, :4] = torch.tensor([4, 9, 11, 13])
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                # Prefix physical rows may alias; current rows remain unique.
                mapping = self.check_case(
                    table,
                    [1, 2],
                    [4, 4],
                    [2, 2],
                    [2, 2],
                    [14, 15, 16, 17],
                    [100, 101, 102, 103],
                    [True] * 4,
                    dtype,
                )
                self.assertEqual(mapping[2].tolist(), [True, True, True, True])
                # Invalid current rows retain the Host value at that logical slot.
                mapping = self.check_case(
                    table, [1], [4], [2], [2], [18, 19], [120, 0], [True, False], dtype
                )
                self.assertEqual(mapping[2].tolist(), [True, False])
                # Padded current rows use fixed shape without a dynamic boolean index.
                mapping = self.check_case(
                    table,
                    [1, 2],
                    [3, 4],
                    [2, 2],
                    [1, 2],
                    [20, 21, 22, 23],
                    [11, 0, 12, 13],
                    [True, False, True, True],
                    dtype,
                )
                self.assertEqual(mapping[2].tolist(), [True, False, True, True])

    def test_zero_prefix_full_current_skips_all_host_rows(self):
        table = torch.zeros((8, 8), dtype=torch.long)
        table[1, :2] = torch.tensor([7, 3])
        table[2, :2] = torch.tensor([11, 5])
        mapping = self.check_case(
            table,
            [1, 2],
            [2, 2],
            [0, 0],
            [2, 2],
            [7, 3, 11, 5],
            [13, 17, 19, 23],
            [True] * 4,
            torch.bfloat16,
        )
        self.assertEqual(int(mapping[2].sum()), 4)
        self.assertEqual(int(mapping[3].sum()), 0)
        print(
            "zero-prefix: D2D valid rows=4; Host valid copy rows=0; Host kernel still submitted"
        )

    def test_request_zero_current_stays_on_host(self):
        table = torch.zeros((8, 8), dtype=torch.long)
        table[0, :2] = torch.tensor([2, 3])
        table[2, :2] = torch.tensor([5, 7])
        mapping = self.check_case(
            table,
            [0, 2],
            [2, 2],
            [1, 1],
            [1, 1],
            [20, 21],
            [31, 37],
            [True, True],
            torch.float32,
        )
        self.assertEqual(mapping[2].tolist(), [False, True])


if __name__ == "__main__":
    unittest.main()

"""Exercise the fixed eager cache on a single A3, with real H2D, D2D and BF16 reads."""

import unittest
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401 - registers torch.npu

from sglang.srt.layers.moe.paged_experts.residency import LRUPolicy, plan_waves
from sglang.srt.layers.moe.paged_experts.store import HostExpertStore
from sglang.srt.layers.moe.paged_experts.transfer import EagerTransfer
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3", nightly=True)


class _PinnedStore(HostExpertStore):
    def _alloc(self, shape, dtype):
        return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)


class TestNPUPagedTransfer(unittest.TestCase):
    def test_bf16_rows_survive_promotions_and_reuse(self):
        device = torch.device("npu", torch.npu.current_device())
        experts, active, staging = 8, 2, 2
        width = 1024
        dtype = torch.bfloat16
        store = _PinnedStore({"a": ((width,), dtype), "b": ((width,), dtype)}, experts)
        for e in range(experts):
            store.host["a"][e].fill_(e + 1)
            store.host["b"][e].copy_((torch.arange(width) % 7 + e).to(dtype))
        layer = SimpleNamespace(
            **{
                name: host[: active + staging].to(device)
                for name, host in store.host.items()
            }
        )
        policy = LRUPolicy(active)
        transfer = EagerTransfer.for_layer(store, policy, layer, experts, staging)
        self.addCleanup(transfer.close)
        readers = [torch.npu.current_stream(device), torch.npu.Stream(device=device)]
        self.assertNotEqual(transfer.copies.demand, transfer.copies.speculative)
        self.assertTrue(
            all(
                s != transfer.copies.demand and s != transfer.copies.speculative
                for s in readers
            )
        )
        self.assertEqual(transfer.prefetch([6, 6, 7]), 2)
        outputs = []
        # 6 is correctly predicted. 7 occupies a staging slot until close.
        # 3/4/5 repeatedly overwrite active slots while alternating readers.
        for i, ids in enumerate(([6, 0, 3, 4], [5, 1], [4, 3, 0], [1, 5, 6])):
            with torch.npu.stream(readers[i % 2]), transfer.demand():
                for wave in plan_waves(policy.fork(), list(ids)):
                    with transfer.wave(wave):
                        for expert, slot in zip(wave.experts, wave.slots):
                            outputs.append((expert, layer.a[slot] + layer.b[slot]))
        transfer.close()
        for e, output in outputs:
            self.assertEqual(output.dtype, dtype)
            self.assertTrue(
                torch.equal(output.cpu(), store.host["a"][e] + store.host["b"][e])
            )
        stats = transfer.snapshot()
        page = 2 * width * 2
        self.assertEqual(stats["prefetch_submitted"], 2)
        self.assertEqual(stats["prefetch_used"], 1)
        self.assertEqual(stats["prefetch_unused"], 1)
        self.assertEqual(stats["prefetch_h2d_bytes"], 2 * page)
        self.assertEqual(stats["d2d_bytes"], page)
        self.assertGreater(stats["demand_h2d_bytes"], 0)
        self.assertEqual(stats["budget_bytes"], (active + staging) * page)
        self.assertEqual(stats["inflight_bytes"], 0)
        self.assertEqual(stats["prefetch_pending"], 0)
        print(f"{device} BF16 checked {len(outputs)} expert outputs: {stats}")


if __name__ == "__main__":
    unittest.main()

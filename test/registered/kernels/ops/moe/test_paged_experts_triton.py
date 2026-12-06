"""The Triton paged-experts kernels (the only ones on XPU) against the Python references of the
CUDA kernels' contract (``test_paged_experts_kernels``), through the dispatching wrappers: the
decide's plan and residency step by step, the gather byte for byte from the pinned store, the
pre-copy plan in a replayed device graph; and the store's XPU memory: its exact-size pinned
allocation, the expert cache's reads into it, and pooled slot tables."""

import math
import os
import unittest

import test_paged_experts_kernels as reference
import torch

from sglang.kernels.ops.moe.paged_experts import (
    paged_experts_decide,
    paged_experts_precopy_plan,
)
from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=60, suite="extra-test-1-gpu-xpu")

DEVICE = "xpu"


class _State:
    """Residency state on the device, slots starting with experts 0..K-1."""

    def __init__(self, num_experts, num_slots):
        self.num_experts, self.num_slots = num_experts, num_slots
        i32 = dict(dtype=torch.int32, device=DEVICE)
        self.step = torch.zeros(1, **i32)
        self.slot_expert = torch.arange(num_slots, **i32)
        self.expert_slot = torch.full((num_experts,), -1, **i32)
        self.expert_slot[:num_slots] = self.slot_expert
        self.slot_lastuse = torch.zeros(num_slots, **i32)
        self.src = torch.zeros(num_slots, **i32)
        self.dst = torch.zeros(num_slots, **i32)
        self.count = torch.zeros(1, **i32)

    def decide(self, topk, weights):
        run_ids, run_w = torch.empty_like(topk), torch.empty_like(weights)
        paged_experts_decide(
            topk,
            weights,
            self.step,
            self.slot_expert,
            self.expert_slot,
            self.slot_lastuse,
            self.src,
            self.dst,
            self.count,
            run_ids,
            run_w,
        )
        return run_ids, run_w


def _store_with_tables(rows, num_experts, num_slots):
    """A host store of ``rows`` (name: (row shape, dtype)) bound to device tables of K rows."""
    from types import SimpleNamespace

    from sglang.srt.layers.moe.paged_experts.store import HostExpertStore

    store = HostExpertStore(rows, num_experts)
    generator = torch.Generator().manual_seed(0)
    for host in store.host.values():
        bits = torch.randint(
            0, 256, (host.numel() * host.element_size(),), generator=generator
        )
        host.view(-1).view(torch.uint8).copy_(bits.to(torch.uint8))
    layer = SimpleNamespace(
        **{
            name: torch.zeros((num_slots, *shape), dtype=dtype, device=DEVICE)
            for name, (shape, dtype) in rows.items()
        }
    )
    store.bind_device_gather(layer)
    return store, layer


@unittest.skipUnless(is_xpu(), "the Triton paged-experts kernels serve XPU")
class TestDecide(CustomTestCase):
    def _run(self, num_experts, num_slots, num_entries, steps, seed, base=0):
        generator = torch.Generator().manual_seed(seed)
        state = _State(num_experts, num_slots)
        ref = reference._Reference(num_slots)
        if base:  # last uses `base` steps back and more, with ties
            lastuse = torch.randperm(base, generator=generator)[:num_slots]
            lastuse[: num_slots // 3] //= 1000
            lastuse[num_slots // 3 : num_slots // 2] = 7
            state.slot_lastuse.copy_(lastuse)
            state.step.fill_(base)
            ref.slot_lastuse, ref.step = lastuse.tolist(), base
        for t in range(steps):
            topk = reference._random_topk(generator, num_entries, num_experts)
            if num_entries and t % 7 == 3:
                topk[0] = num_experts + 5  # outside the experts: padding as well
            weights = torch.rand(num_entries, generator=generator)
            ids = [e if 0 <= e < num_experts else -1 for e in topk.tolist()]
            plan = ref.decide(ids)
            run_ids, run_w = state.decide(topk.to(DEVICE), weights.to(DEVICE))
            n = state.count.item()
            got = list(zip(state.src[:n].tolist(), state.dst[:n].tolist()))
            self.assertEqual(got, plan, (t, num_experts, num_slots))
            self.assertEqual(state.slot_expert.tolist(), ref.slot_expert)
            self.assertEqual(state.slot_lastuse.tolist(), ref.slot_lastuse)
            self.assertEqual(state.step.item(), ref.step)
            expert_slot = [-1] * num_experts
            for s, e in enumerate(ref.slot_expert):
                expert_slot[e] = s
            self.assertEqual(state.expert_slot.tolist(), expert_slot)
            slots = [ref.slot_expert.index(e) if e >= 0 else 0 for e in ids]
            self.assertEqual(run_ids.tolist(), slots)
            kept = [w if e >= 0 else 0.0 for e, w in zip(ids, weights.tolist())]
            self.assertEqual(run_w.cpu().tolist(), kept)

    def test_matches_the_serial_lru_plan(self):
        """The phased decide makes the CUDA kernel's serial plan: page-ins in entry order take
        the victims in (last use, slot) order; padding gets slot 0 and weight 0."""
        for num_experts, num_slots, num_entries in (
            (64, 16, 16),
            (64, 16, 1),
            (64, 16, 0),
            (8, 8, 8),
            (128, 48, 40),
            (512, 400, 80),
            (1024, 1000, 1000),
        ):
            with self.subTest(e=num_experts, k=num_slots, t=num_entries):
                self._run(num_experts, num_slots, num_entries, steps=30, seed=1)

    def test_last_uses_millions_of_steps_apart(self):
        """Last uses farther apart than the sort key holds (2**21 steps) take the exact
        pick-the-oldest path; closer ones the sort."""
        for num_experts, num_slots, num_entries, base in (
            (64, 16, 8, 50_000_000),
            (512, 400, 80, 50_000_000),
            (128, 64, 8, 1_000_000),
        ):
            with self.subTest(e=num_experts, k=num_slots, base=base):
                self._run(num_experts, num_slots, num_entries, 20, seed=2, base=base)

    def test_rejects_more_entries_than_slots(self):
        state = _State(64, 16)
        topk = torch.zeros(17, dtype=torch.int32, device=DEVICE)
        with self.assertRaises(ValueError):
            state.decide(topk, torch.ones(17, device=DEVICE))


@unittest.skipUnless(is_xpu(), "the Triton paged-experts kernels serve XPU")
class TestGather(CustomTestCase):
    # Row sizes in each unit the kernel copies with: 8, 4 and 2 bytes.
    ROWS = {
        "w13": ((96, 64), torch.bfloat16),
        "scale": ((5,), torch.float32),
        "packed": ((33, 130), torch.uint8),
    }

    def test_copies_the_plan_byte_for_byte(self):
        """Through the store's address table: XPU device addresses sit above 2**63."""
        store, layer = _store_with_tables(self.ROWS, num_experts=20, num_slots=8)
        before = {name: getattr(layer, name).clone() for name in self.ROWS}
        plan = [(4, 0), (19, 7), (2, 3)]
        i32 = dict(dtype=torch.int32, device=DEVICE)
        src = torch.tensor([e for e, _ in plan] + [0] * 5, **i32)
        dst = torch.tensor([s for _, s in plan] + [0] * 5, **i32)
        store.gather(
            src=src, dst=dst, count=torch.tensor([len(plan)], **i32), blocks=32
        )
        into = dict((s, e) for e, s in plan)
        for name, host in store.host.items():
            gpu = getattr(layer, name).cpu()
            for slot in range(8):
                want = host[into[slot]] if slot in into else before[name][slot].cpu()
                self.assertTrue(
                    torch.equal(gpu[slot].view(torch.uint8), want.view(torch.uint8)),
                    (name, slot),
                )

    def test_an_empty_plan_touches_nothing(self):
        store, layer = _store_with_tables(self.ROWS, num_experts=20, num_slots=8)
        before = {name: getattr(layer, name).clone() for name in self.ROWS}
        i32 = dict(dtype=torch.int32, device=DEVICE)
        src = torch.arange(8, **i32)
        store.gather(src=src, dst=src, count=torch.zeros(1, **i32))
        for name in self.ROWS:
            self.assertTrue(torch.equal(getattr(layer, name), before[name]), name)


@unittest.skipUnless(is_xpu(), "the Triton paged-experts kernels serve XPU")
class TestPrecopyPlanReplayed(CustomTestCase):
    """The pre-copy plan, its gather, the decide and its gather in one replayed XPU graph, over
    chained random states, against the reference: plan, residency, counters and slot rows."""

    def _run(self, margin, max_copies, steps=30):
        E, K, top_k = reference.E, reference.K, 4
        store, layer = _store_with_tables(
            {"w": ((64,), torch.float32)}, num_experts=E, num_slots=K
        )
        layer.w.copy_(store.host["w"][:K])
        state, ref = _State(E, K), reference._Reference(K)
        i32 = dict(dtype=torch.int32, device=DEVICE)
        logits = torch.zeros(E, dtype=torch.bfloat16, device=DEVICE)
        src, dst, count = (
            torch.zeros(K, **i32),
            torch.zeros(K, **i32),
            torch.zeros(1, **i32),
        )
        last, stamp, counts = (
            torch.full((K,), -1, **i32),
            torch.zeros(1, **i32),
            torch.zeros(4, **i32),
        )
        topk = torch.zeros(top_k, **i32)
        ones = torch.ones(top_k, device=DEVICE)
        tally = {"last": [], "stamp": 0, "counts": [0, 0, 0, 0]}

        def step():
            paged_experts_precopy_plan(
                logits,
                top_k,
                margin,
                max_copies,
                state.step,
                state.slot_expert,
                state.expert_slot,
                state.slot_lastuse,
                src,
                dst,
                count,
                last,
                stamp,
                counts,
            )
            store.gather(src=src, dst=dst, count=count, blocks=32)
            state.decide(topk, ones)
            store.gather(src=state.src, dst=state.dst, count=state.count)

        step()  # compile outside the capture, then start over
        torch.xpu.synchronize()
        fresh = _State(E, K)
        for name in vars(fresh):
            if isinstance(getattr(fresh, name), torch.Tensor):
                getattr(state, name).copy_(getattr(fresh, name))
        layer.w.copy_(store.host["w"][:K])
        last.fill_(-1), stamp.zero_(), counts.zero_()
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph):
            step()
        generator = torch.Generator().manual_seed(2)
        for t in range(steps):
            vals = (torch.randperm(4 * E, generator=generator)[:E].float() / 16 - 8).to(
                torch.bfloat16
            )
            logits.copy_(vals)
            lv = vals.float().tolist()
            predicted = sorted(range(E), key=lambda i: (-lv[i], i))[:top_k]
            routing = (
                predicted
                if t % 2 == 0
                else torch.randperm(E, generator=generator)[:top_k].tolist()
            )
            topk.copy_(torch.tensor(routing, dtype=torch.int32))
            plan, _ = reference._precopy_ref(ref, lv, top_k, margin, max_copies, tally)
            ref.decide(routing)
            graph.replay()
            torch.xpu.synchronize()
            got = list(zip(src[: len(plan)].tolist(), dst[: len(plan)].tolist()))
            self.assertEqual(got, plan, t)
            self.assertEqual(state.slot_expert.tolist(), ref.slot_expert, t)
            self.assertEqual(state.slot_lastuse.tolist(), ref.slot_lastuse, t)
            self.assertEqual(counts.tolist(), tally["counts"], t)
            rows = layer.w.cpu().view(torch.uint8)  # random bits: some rows hold NaN
            host = store.host["w"].view(torch.uint8)
            for s, e in enumerate(ref.slot_expert):
                self.assertTrue(torch.equal(rows[s], host[e]), (t, s, e))
        return tally["counts"]

    def test_margin_zero_two_copies(self):
        planned, used, wasted, _ = self._run(0.0, 2)
        self.assertGreater(used, 0)
        self.assertGreater(wasted, 0)

    def test_a_margin_skips_and_four_copies(self):
        planned, _, _, skipped = self._run(0.02, 4)
        self.assertGreater(planned, 0)
        self.assertGreater(skipped, 0)


def _mapped_bytes(address: int) -> int:
    """The size of the mapping that holds ``address`` (a USM host block is one mapping)."""
    with open("/proc/self/maps") as maps:
        for line in maps:
            start, end = (int(x, 16) for x in line.split()[0].split("-"))
            if start <= address < end:
                return end - start
    raise AssertionError(f"no mapping holds {address:#x}")


@unittest.skipUnless(is_xpu(), "torch's XPU host allocator rounds pinned blocks")
class TestExactPinnedStore(CustomTestCase):
    NBYTES = 300 * 2**20 + 4096  # rounds up to 512 MiB in torch's host allocator

    def test_store_rows_take_their_size_not_the_next_power_of_two(self):
        from sglang.srt.layers.moe.paged_experts.store import pinned_host

        rounded = torch.empty(self.NBYTES, dtype=torch.uint8, pin_memory=True)
        self.assertGreaterEqual(
            _mapped_bytes(rounded.data_ptr()), 512 * 2**20
        )  # control
        exact = pinned_host((self.NBYTES,), torch.uint8)
        self.assertTrue(exact.is_pinned())
        # The driver maps in 2 MiB pages.
        self.assertLessEqual(_mapped_bytes(exact.data_ptr()), self.NBYTES + 2 * 2**20)

    def test_the_allocator_setting_is_restored(self):
        from sglang.srt.layers.moe.paged_experts.store import pinned_host

        set_settings = torch._C._accelerator_setAllocatorSettings
        set_settings("pinned_max_round_threshold_mb:4096")
        try:
            pinned_host((4096,), torch.uint8)
            self.assertIn(
                "pinned_max_round_threshold_mb:4096",
                torch._C._accelerator_getAllocatorSettings(),
            )
            after = torch.empty(self.NBYTES, dtype=torch.uint8, pin_memory=True)
            self.assertGreaterEqual(_mapped_bytes(after.data_ptr()), 512 * 2**20)
        finally:
            set_settings(f"pinned_max_round_threshold_mb:{(2**64 - 1) >> 20}")


@unittest.skipUnless(is_xpu(), "XPU's pinned host memory")
class TestExpertCacheReadsIntoPinnedStore(CustomTestCase):
    def test_a_direct_read_fills_the_pinned_store(self):
        """Direct I/O cannot read into XPU's pinned memory (EFAULT on a disk filesystem, not on
        tmpfs): the cache file's experts must still reach the store, byte for byte."""
        import tempfile

        from sglang.srt.layers.moe.paged_experts.expert_cache import (
            ObjectLayout,
            _open_direct,
            _read_header,
            cache_root,
            read_experts,
            write_experts,
        )
        from sglang.srt.layers.moe.paged_experts.store import HostExpertStore

        # Rows of whole 4 KiB blocks, which a read takes straight, and one it bounces.
        rows = {"w13": ((64, 64), torch.bfloat16), "scale": ((16,), torch.float32)}
        generator = torch.Generator().manual_seed(0)
        source = {
            name: torch.randint(
                0,
                256,
                (12 * math.prod(shape) * dtype.itemsize,),
                dtype=torch.uint8,
                generator=generator,
            )
            .view(dtype)
            .view(12, *shape)
            for name, (shape, dtype) in rows.items()
        }
        layout = ObjectLayout.of_host(source)
        os.makedirs(cache_root(), exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache_root()) as directory:
            path = os.path.join(directory, "layer.experts")
            fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
            try:
                write_experts(fd, layout, source)
            finally:
                os.close(fd)
            fd, direct, _ = _open_direct(path, os.O_RDONLY, _read_header)
            try:
                if not direct:
                    self.skipTest("the filesystem refuses O_DIRECT")
                store = HostExpertStore(rows, 12)
                read_experts(fd, layout, store.host)
            finally:
                os.close(fd)
        for name in rows:
            self.assertTrue(
                torch.equal(
                    store.host[name].view(torch.uint8), source[name].view(torch.uint8)
                ),
                name,
            )


@unittest.skipUnless(is_xpu(), "XPU memory pools")
class TestPooledSlotTablesXpu(CustomTestCase):
    def test_a_pooled_table_returns_its_memory_once_dropped(self):
        from sglang.srt.layers.moe.paged_experts.method import pooled_empty

        torch.xpu.empty_cache()
        before = torch.xpu.memory_reserved()
        table, pool = pooled_empty(256 * 2**20, torch.device(DEVICE))
        self.assertIsNotNone(pool)
        self.assertGreaterEqual(torch.xpu.memory_reserved() - before, 256 * 2**20)
        del table, pool
        torch.xpu.empty_cache()
        self.assertLess(torch.xpu.memory_reserved() - before, 2**20)


if __name__ == "__main__":
    os.environ.setdefault("SGLANG_IS_IN_CI", "false")
    unittest.main()

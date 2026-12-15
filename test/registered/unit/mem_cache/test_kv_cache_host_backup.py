"""The host buffer behind the KV cache CPU backup, without a device.

``save`` refuses a pool whose buffers it does not fully cover, because
nothing else backs the KV cache tag up once the torch_memory_saver backup is
off: an allocation it misses would be released without a copy.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.kv_cache_host_backup import (
    KVCacheHostBackup,
    kv_cache_host_backup_tensors,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class Pool:
    """A pool that names its buffers the way the real ones do."""

    def __init__(self, mem_usage=0.0, **buffers):
        self.mem_usage = mem_usage
        for name, value in buffers.items():
            setattr(self, name, value)
        self._buffers = buffers

    def kv_backup_tensors(self):
        tensors = []
        for value in self._buffers.values():
            tensors.extend([value] if torch.is_tensor(value) else list(value))
        return tensors


def used(*tensors) -> float:
    """The ``mem_usage`` of a pool holding exactly these tensors, in GiB."""
    return sum(tensor.nbytes for tensor in tensors) / 1024**3


class TestKVCacheHostBackup(CustomTestCase):
    def test_a_fused_pool_is_copied_once(self):
        # The real pool returns its fused tensors and leaves the views out.
        fused = [torch.zeros(2, 8, 4) for _ in range(3)]
        pool = Pool(kv_buffer=fused)

        self.assertEqual(kv_cache_host_backup_tensors(pool), fused)

    def test_plain_pool_takes_k_v_and_scales(self):
        k = [torch.zeros(8, 4) for _ in range(2)]
        v = [torch.zeros(8, 4) for _ in range(2)]
        scales = [torch.zeros(8) for _ in range(2)]
        pool = Pool(k_buffer=k, v_buffer=v, k_scale_buffer=scales)

        tensors = kv_cache_host_backup_tensors(pool)

        self.assertEqual(len(tensors), 6)
        self.assertEqual(sum(t.nbytes for t in tensors), 2 * (128 + 128 + 32))

    def test_native_scales_and_dq_buffers_are_taken_too(self):
        k = [torch.zeros(8, 4)]
        v = [torch.zeros(8, 4)]
        native_k = [torch.zeros(8)]
        native_v = [torch.zeros(8)]
        dq_k = torch.zeros(8, 4)
        dq_v = torch.zeros(8, 4)
        pool = Pool(
            used(k[0], v[0], native_k[0], native_v[0], dq_k, dq_v),
            k_buffer=k,
            v_buffer=v,
            native_k_scale_buffer=native_k,
            native_v_scale_buffer=native_v,
            dq_k_buffer=dq_k,
            dq_v_buffer=dq_v,
        )

        tensors = kv_cache_host_backup_tensors(pool)

        self.assertEqual(len(tensors), 6)
        self.assertEqual(
            sum(t.nbytes for t in tensors),
            float(pool.mem_usage) * 1024**3,
        )

    def test_a_pool_that_names_no_buffer_is_not_backed_up(self):
        class Unnamed:
            k_buffer = [torch.zeros(8)]

        pool = Unnamed()

        self.assertEqual(kv_cache_host_backup_tensors(pool), [])
        self.assertFalse(KVCacheHostBackup().save(pool))

    def test_a_pool_with_buffers_it_does_not_know_is_refused(self):
        # 1 GiB is reported, but the two buffers cover 32 bytes.
        pool = Pool(1.0, k_buffer=[torch.zeros(8)], v_buffer=[torch.zeros(8)])

        self.assertFalse(KVCacheHostBackup().save(pool))

    def test_a_pool_covered_all_but_one_percent_is_refused(self):
        # The pool rounds its accounting up, but a whole missing buffer is not
        # rounding: it would be released without a copy.
        k = [torch.zeros(8, 1024)]
        v = [torch.zeros(8, 1024)]
        pool = Pool(used(k[0], v[0]) * 1.01, k_buffer=k, v_buffer=v)

        self.assertFalse(KVCacheHostBackup().save(pool))

    def test_an_mla_pool_takes_its_single_scale_buffer(self):
        # MLA keeps one buffer and one scale for both K and V; a copy that
        # took k_scale_buffer and v_scale_buffer instead would lose it.
        kv = [torch.zeros(8, 4)]
        scale = [torch.zeros(8)]
        pool = Pool(used(kv[0]), kv_buffer=kv, kv_scale_buffer=scale)

        tensors = kv_cache_host_backup_tensors(pool)

        self.assertEqual(sum(t.nbytes for t in tensors), kv[0].nbytes + scale[0].nbytes)
        self.assertTrue(KVCacheHostBackup().save(pool))

    def test_a_buffer_listed_twice_is_copied_once(self):
        k = [torch.zeros(8, 4)]
        pool = Pool(used(k[0]), k_buffer=k, kv_buffer=k)

        self.assertEqual(len(kv_cache_host_backup_tensors(pool)), 1)

    def test_release_frees_the_buffer_for_the_next_pause(self):
        k = [torch.zeros(8, 4)]
        pool = Pool(used(k[0]), k_buffer=k)
        backup = KVCacheHostBackup()
        backup._prepared = [(torch.zeros(8, 4), k[0])]
        backup._slices = [(torch.zeros(8, 4), k[0])]
        backup._buffer = torch.zeros(8, 4)

        backup.release()

        self.assertIsNone(backup._buffer)
        self.assertEqual(backup._prepared, [])
        self.assertEqual(backup._slices, [])

    def test_a_discarded_copy_is_not_restored(self):
        backup = KVCacheHostBackup()
        backup._slices = [(torch.zeros(1), torch.zeros(1))]
        backup.discard()

        backup.restore()

        self.assertEqual(backup._slices, [])

    def test_a_restored_copy_is_forgotten(self):
        """The copy is spent once put back: a later resume must not repeat it
        into tensors the pool may have reallocated since."""
        host = torch.ones(8, 4)
        device = torch.zeros(8, 4)
        backup = KVCacheHostBackup()
        backup._slices = [(host, device)]

        backup.restore()

        self.assertTrue(torch.equal(device, host))
        self.assertEqual(backup._slices, [])
        device.zero_()
        backup.restore()
        self.assertFalse(device.any())

    def test_a_reshaped_pool_frees_the_old_buffer_before_pinning_a_new_one(self):
        """The host never holds the old and the new pinned buffer at once."""
        k = [torch.zeros(1024)]
        pool = Pool(used(k[0]), k_buffer=k)
        backup = KVCacheHostBackup()
        backup._buffer = torch.zeros(8)
        held = []
        new_buffer = torch.zeros(k[0].numel())

        def pin(*args, **kwargs):
            held.append(backup._buffer)
            return new_buffer

        with patch(
            "sglang.srt.mem_cache.kv_cache_host_backup.torch.empty", side_effect=pin
        ):
            self.assertTrue(backup.reserve(pool))

        self.assertEqual(held, [None])
        self.assertIs(backup._buffer, new_buffer)

    def test_a_saved_copy_drops_the_preparation(self):
        """The probe is over once the copy is made: the list held the pool's
        tensors, which the backup must not keep alive across the sleep."""
        k = [torch.zeros(1024)]
        pool = Pool(used(k[0]), k_buffer=k)
        backup = KVCacheHostBackup()
        backup._prepared = [(torch.zeros(1024), k[0])]

        self.assertTrue(backup.save(pool))

        self.assertEqual(backup._prepared, [])
        self.assertEqual(len(backup._slices), 1)

    def test_a_discarded_copy_drops_the_preparation(self):
        backup = KVCacheHostBackup()
        backup._prepared = [(torch.zeros(1), torch.zeros(1))]

        backup.discard()

        self.assertEqual(backup._prepared, [])

    def test_a_reserve_that_fails_drops_the_earlier_preparation(self):
        """A pool whose buffers cannot even be listed leaves nothing for the
        probe to copy from the pool before it."""

        class Broken:
            def kv_backup_tensors(self):
                raise RuntimeError("the pool was freed")

        backup = KVCacheHostBackup()
        backup._prepared = [(torch.zeros(1), torch.zeros(1))]

        with self.assertRaises(RuntimeError):
            backup.reserve(Broken())

        self.assertEqual(backup._prepared, [])

    def test_reserve_refuses_a_pool_it_does_not_cover(self):
        pool = Pool(1.0, k_buffer=[torch.zeros(8)])

        self.assertFalse(KVCacheHostBackup().reserve(pool))

    @unittest.skipIf(not torch.cuda.is_available(), "needs pinned host memory")
    def test_reserve_pins_without_copying(self):
        k = [torch.zeros(1024)]
        v = [torch.zeros(1024)]
        pool = Pool(used(k[0], v[0]), k_buffer=k, v_buffer=v)
        backup = KVCacheHostBackup()

        self.assertTrue(backup.reserve(pool))
        self.assertIsNotNone(backup._buffer)
        self.assertEqual(backup._slices, [])
        self.assertTrue(backup.save(pool))
        self.assertEqual(len(backup._slices), 2)

    @unittest.skipIf(not torch.cuda.is_available(), "needs pinned host memory")
    def test_a_pool_it_covers_is_accepted(self):
        k = [torch.zeros(1024)]
        v = [torch.zeros(1024)]
        pool = Pool(used(k[0], v[0]), k_buffer=k, v_buffer=v)

        self.assertTrue(KVCacheHostBackup().save(pool))


if __name__ == "__main__":
    unittest.main()

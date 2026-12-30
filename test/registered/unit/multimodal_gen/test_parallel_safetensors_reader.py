"""parallel_safetensors must yield exactly the bytes safetensors stores, however it stages them."""

import errno
import fcntl
import os
import tempfile
import threading
import unittest
from contextlib import contextmanager
from unittest import mock

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from sglang.multimodal_gen.runtime.loader import weight_readers
from sglang.multimodal_gen.runtime.loader.weight_load_plan import WeightLoadPlan
from sglang.multimodal_gen.runtime.loader.weight_readers import (
    ParallelSafetensorsReader,
    parallel_safetensors,
    select_weight_reader,
)
from sglang.multimodal_gen.runtime.loader.weight_readers.parallel_safetensors import (
    DIRECT_IO_ALIGN,
    READ_CHUNK_BYTES,
    plan_rank_reads,
    stage_safetensors_on_gpu,
)
from sglang.multimodal_gen.runtime.loader.weight_utils import (
    safetensors_weights_iterator,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(
    est_time=15, stage="base-b-diffusion-unit", runner_config="1-gpu-large"
)
# backend-specific: the O_DIRECT + pinned H2D path targets ROCm's MI35x cold starts
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")


class TestPlanRankReads(CustomTestCase):
    def test_rank_slabs_tile_the_file_on_aligned_boundaries(self):
        """A gap or overlap between rank slabs silently corrupts the gathered file."""
        for file_size in (1, DIRECT_IO_ALIGN - 1, 3 * READ_CHUNK_BYTES + 12345):
            for world_size in (1, 2, 3, 8):
                for num_threads in (1, 16):
                    covered = []
                    for rank in range(world_size):
                        slab_bytes, reads = plan_rank_reads(
                            file_size, world_size, rank, num_threads
                        )
                        self.assertEqual(slab_bytes % DIRECT_IO_ALIGN, 0)
                        self.assertGreaterEqual(slab_bytes * world_size, file_size)
                        for offset, length in reads:
                            self.assertEqual(offset % DIRECT_IO_ALIGN, 0)
                            self.assertGreaterEqual(offset, rank * slab_bytes)
                            self.assertLessEqual(
                                offset + length, (rank + 1) * slab_bytes
                            )
                        covered += reads
                    covered.sort()
                    end = 0
                    for offset, length in covered:
                        self.assertEqual(offset, end)
                        end = offset + length
                    self.assertEqual(end, file_size)


class TestReaderSetup(CustomTestCase):
    def test_staging_budget_reserves_retained_weights(self):
        gib = 1 << 30
        with mock.patch.object(
            torch.cuda, "mem_get_info", return_value=(22 * gib, 32 * gib)
        ):
            for retained, expected in [(18, 0), (15, 1), (12, 2)]:
                with self.subTest(retained=retained):
                    self.assertEqual(
                        parallel_safetensors.agree_on_buffer_count(
                            3 * gib, retained * gib, torch.device("cuda"), None
                        ),
                        expected,
                    )

    def test_worker_setup_error_reaches_caller(self):
        with mock.patch.object(
            torch.cuda, "set_device", side_effect=RuntimeError("worker setup")
        ):
            with self.assertRaisesRegex(RuntimeError, "worker setup"):
                parallel_safetensors.ShardReader(torch.device("cuda"), 2)


class TestSelection(CustomTestCase):
    def test_the_environment_switch_picks_it_with_or_without_a_key_filter(self):
        with (
            mock.patch.object(
                ParallelSafetensorsReader,
                "is_available",
                classmethod(lambda cls: True),
            ),
            mock.patch.object(
                weight_readers.envs, "SGLANG_DIFFUSION_PARALLEL_SAFETENSORS", True
            ),
        ):
            self.assertEqual(select_weight_reader().name, "parallel_safetensors")
            self.assertEqual(
                select_weight_reader(needs_key_filter=True).name,
                "parallel_safetensors",
            )


class ThreadRanks:
    """Stands in for a process group: each rank is a thread, and a collective
    completes only once every rank has entered it (a missing rank times it out)."""

    def __init__(self, world_size: int):
        self.world_size = world_size
        self.local = threading.local()
        self.barrier = threading.Barrier(world_size, timeout=20)
        self.inputs = [None] * world_size

    def exchange(self, value):
        self.inputs[self.local.rank] = value
        self.barrier.wait()
        inputs = list(self.inputs)
        self.barrier.wait()
        return inputs

    def all_reduce(self, tensor, op, group):
        tensor.copy_(torch.stack(self.exchange(tensor.clone())).amin(dim=0))

    def all_gather_into_tensor(self, gathered, rank_slab, group):
        slabs = self.exchange(rank_slab)
        for rank, slab in enumerate(slabs):
            if rank != self.local.rank:
                gathered[rank * slab.numel() : (rank + 1) * slab.numel()] = slab
        self.barrier.wait()

    def run(self, target) -> list:
        """Run target() on every rank; return what each returned or raised."""
        results = [None] * self.world_size

        def rank_main(rank: int) -> None:
            self.local.rank = rank
            try:
                results[rank] = target()
            except BaseException as error:
                results[rank] = error

        threads = [
            threading.Thread(target=rank_main, args=(rank,))
            for rank in range(self.world_size)
        ]
        dist = parallel_safetensors.dist
        with (
            mock.patch.object(dist, "get_world_size", lambda group: self.world_size),
            mock.patch.object(dist, "get_rank", lambda group: self.local.rank),
            mock.patch.object(dist, "all_reduce", self.all_reduce),
            mock.patch.object(
                dist, "all_gather_into_tensor", self.all_gather_into_tensor
            ),
        ):
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        return results


@unittest.skipUnless(torch.cuda.is_available(), "requires a GPU")
class TestParallelSafetensorsParity(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        generator = torch.Generator().manual_seed(0)
        cls.files = []
        for file_index in range(4):
            # an odd-length F16 tensor leaves the F32 after it 2-byte aligned
            tensors = {
                f"f{file_index}.a": torch.randn(7, generator=generator).half(),
                f"f{file_index}.b": torch.randn(1031, 517, generator=generator).float(),
                f"f{file_index}.c": torch.randint(
                    0, 255, (300_001,), generator=generator, dtype=torch.uint8
                ),
            }
            path = f"{cls.tmp.name}/model-{file_index}.safetensors"
            save_file(tensors, path)
            cls.files.append(path)
        cls.expected = {}
        for path in cls.files:
            with safe_open(path, framework="pt") as reader:
                for name in reader.keys():
                    cls.expected[name] = reader.get_tensor(name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def assert_matches_safetensors(
        self, loaded: dict[str, torch.Tensor], keep=lambda name: True
    ) -> None:
        self.assertEqual(set(loaded), {name for name in self.expected if keep(name)})
        for name, tensor in loaded.items():
            self.assertTrue(torch.equal(tensor.cpu(), self.expected[name]), name)

    @staticmethod
    def keep(name: str) -> bool:
        """Leaves a gap inside f0 and f3, f1's kept bytes off the O_DIRECT block
        grid, and nothing of f2."""
        return not name.endswith(".a") and name != "f1.b" and not name.startswith("f2.")

    def kept_bytes(self, keep) -> int:
        return sum(
            tensor.nbytes for name, tensor in self.expected.items() if keep(name)
        )

    @contextmanager
    def count_read_bytes(self):
        """Yield a list the reader's preadv results land in; the mapping reader adds
        none. A read of an O_DIRECT descriptor must stay on the block grid."""
        real_preadv = os.preadv
        read_bytes = []

        def counting_preadv(fd, buffers, offset):
            if fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT:
                self.assertEqual(offset % DIRECT_IO_ALIGN, 0)
                self.assertEqual(len(buffers[0]) % DIRECT_IO_ALIGN, 0)
            read_bytes.append(real_preadv(fd, buffers, offset))
            return read_bytes[-1]

        with mock.patch.object(parallel_safetensors.os, "preadv", counting_preadv):
            yield read_bytes

    def test_retained_tensors_match_safetensors(self):
        """A caller that keeps every yielded tensor must not see a staging buffer
        refilled under it, with one or two buffers and either read path."""
        for buffer_count in (0, 1, 2):
            for direct_io in ("always", "never"):
                with self.subTest(buffer_count=buffer_count, direct_io=direct_io):
                    with mock.patch.object(
                        parallel_safetensors,
                        "agree_on_buffer_count",
                        return_value=buffer_count,
                    ):
                        retained = dict(
                            stage_safetensors_on_gpu(
                                self.files, None, direct_io=direct_io
                            )
                        )
                    self.assert_matches_safetensors(retained)

    def test_key_filter_reads_only_the_kept_tensors(self):
        """A filtered load must yield exactly the kept tensors and read no byte of
        the rest, with one or two buffers, either read path, and the fallback."""
        for buffer_count in (0, 1, 2):
            for direct_io in ("always", "never"):
                with self.subTest(buffer_count=buffer_count, direct_io=direct_io):
                    with (
                        mock.patch.object(
                            parallel_safetensors,
                            "agree_on_buffer_count",
                            return_value=buffer_count,
                        ),
                        self.count_read_bytes() as read_bytes,
                    ):
                        loaded = dict(
                            stage_safetensors_on_gpu(
                                self.files,
                                None,
                                key_filter=self.keep,
                                direct_io=direct_io,
                            )
                        )
                    self.assert_matches_safetensors(loaded, self.keep)
                    # O_DIRECT reads whole blocks around the kept bytes
                    if buffer_count and direct_io == "never":
                        self.assertEqual(sum(read_bytes), self.kept_bytes(self.keep))

    def test_ranks_split_a_filtered_read(self):
        """Ranks must cut their slabs from the same kept bytes, each reading its share
        once; ranks whose filters differ cannot share slabs and read their own."""

        def keep_on_rank_1(name: str) -> bool:
            return name.endswith(".a")

        for filters in ((self.keep, self.keep), (self.keep, keep_on_rank_1)):
            with self.subTest(same_filter=filters[0] is filters[1]):
                ranks = ThreadRanks(world_size=2)
                with (
                    mock.patch.object(
                        parallel_safetensors, "agree_on_buffer_count", return_value=2
                    ),
                    self.count_read_bytes() as read_bytes,
                ):
                    loaded_per_rank = ranks.run(
                        lambda: dict(
                            stage_safetensors_on_gpu(
                                self.files,
                                ranks,
                                key_filter=filters[ranks.local.rank],
                                num_threads=2,
                                direct_io="never",
                            )
                        )
                    )
                for keep, loaded in zip(filters, loaded_per_rank):
                    self.assertIsInstance(loaded, dict, loaded)
                    self.assert_matches_safetensors(loaded, keep)
                self.assertEqual(
                    sum(read_bytes),
                    self.kept_bytes(filters[0])
                    if filters[0] is filters[1]
                    else sum(self.kept_bytes(keep) for keep in filters),
                )

    def test_every_rank_takes_part_in_the_plan_check(self):
        """A rank without a filter, or without files, must join the check that its peers
        run, or they wait for it; ranks with other files cannot share slabs even when
        the byte ranges agree."""
        cases = {
            "no filter": (
                (self.files, self.keep, self.keep),
                (self.files, None, lambda name: True),
            ),
            "no files": (
                (self.files, None, lambda name: True),
                ([], None, lambda name: False),
            ),
            "other files": (
                (self.files[:1], None, lambda name: name.startswith("f0.")),
                (self.files[1:2], None, lambda name: name.startswith("f1.")),
            ),
        }
        for case, rank_loads in cases.items():
            with self.subTest(case=case):
                ranks = ThreadRanks(world_size=2)

                def load():
                    files, key_filter, _ = rank_loads[ranks.local.rank]
                    return dict(
                        stage_safetensors_on_gpu(
                            files, ranks, key_filter=key_filter, num_threads=2
                        )
                    )

                with mock.patch.object(
                    parallel_safetensors, "agree_on_buffer_count", return_value=2
                ):
                    loaded_per_rank = ranks.run(load)
                for (_, _, expected), loaded in zip(rank_loads, loaded_per_rank):
                    self.assertIsInstance(loaded, dict, loaded)
                    self.assert_matches_safetensors(loaded, expected)

    def test_one_file_stages_through_one_buffer_and_exact_pinned_chunks(self):
        """The second buffer only prefetches a next file, and a pinned chunk one byte
        over a power of two takes twice its size. The loop holds up to two tensors."""
        path = self.files[0]
        torch.cuda.empty_cache()
        torch.accelerator.empty_host_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.reset_peak_host_memory_stats()
        device_before = torch.cuda.memory_allocated()
        pinned_before = torch.cuda.host_memory_stats()["allocated_bytes.current"]

        for _ in stage_safetensors_on_gpu([path], None, num_threads=2):
            pass

        device_peak = torch.cuda.max_memory_allocated() - device_before
        pinned_peak = torch.cuda.host_memory_stats()["allocated_bytes.peak"]
        self.assertEqual(pinned_peak - pinned_before, 2 * READ_CHUNK_BYTES)
        largest = max(
            tensor.nbytes for name, tensor in self.expected.items() if name[1] == "0"
        )
        self.assertLess(device_peak, os.path.getsize(path) + 2 * largest)

    def test_yielded_tensors_own_aligned_storage(self):
        """A view into the staging buffer pins the whole buffer for the life of the
        model, and its safetensors offset breaks kernels that need 16-byte alignment."""
        for name, tensor in stage_safetensors_on_gpu(self.files, None):
            self.assertEqual(tensor.untyped_storage().nbytes(), tensor.nbytes, name)
            self.assertEqual(tensor.data_ptr() % 16, 0, name)

    def test_read_error_on_one_rank_fails_every_rank(self):
        """A rank that raised alone would leave its peers hung in the all-gather."""
        real_preadv = os.preadv

        def failing_slab_read(fd, buffers, offset):
            if offset > 0:  # rank 1's slab; rank 0 reads from byte 0
                raise OSError(errno.EIO, "simulated read error")
            return real_preadv(fd, buffers, offset)

        def failing_open(path, use_direct_io):
            raise OSError(errno.EIO, "simulated open error")

        real_open = parallel_safetensors.open_for_read
        real_header = parallel_safetensors.read_safetensors_header
        for failure in ("read", "open", "header"):
            with self.subTest(failure=failure):
                ranks = ThreadRanks(world_size=2)

                def header_for_rank(path):
                    if failure == "header" and ranks.local.rank == 1:
                        raise OSError(errno.EIO, "simulated header error")
                    return real_header(path)

                def open_for_rank(path, use_direct_io):
                    opener = (
                        failing_open
                        if failure == "open" and ranks.local.rank == 1
                        else real_open
                    )
                    return opener(path, use_direct_io)

                with (
                    mock.patch.object(
                        parallel_safetensors, "agree_on_buffer_count", return_value=2
                    ),
                    mock.patch.object(
                        parallel_safetensors, "read_safetensors_header", header_for_rank
                    ),
                    mock.patch.object(
                        parallel_safetensors, "open_for_read", open_for_rank
                    ),
                    mock.patch.object(
                        parallel_safetensors.os,
                        "preadv",
                        failing_slab_read if failure == "read" else real_preadv,
                    ),
                ):
                    rank0_error, rank1_error = ranks.run(
                        lambda: dict(
                            stage_safetensors_on_gpu(
                                self.files, ranks, num_threads=2, direct_io="never"
                            )
                        )
                    )
                self.assertIsInstance(rank1_error, OSError)
                self.assertIn(f"simulated {failure} error", str(rank1_error))
                self.assertIsInstance(rank0_error, RuntimeError)
                self.assertIn("rank 1 failed to read", str(rank0_error))

    def test_iterator_header_scan_failure_reaches_all_ranks(self):
        ranks = ThreadRanks(world_size=2)

        def open_for_rank(path, **kwargs):
            if ranks.local.rank == 1 and path == self.files[0]:
                raise OSError(errno.EIO, "simulated checkpoint scan failure")
            return safe_open(path, **kwargs)

        with (
            mock.patch.object(
                weight_readers.envs, "SGLANG_DIFFUSION_PARALLEL_SAFETENSORS", True
            ),
            mock.patch(
                "sglang.multimodal_gen.runtime.loader.weight_utils.safe_open",
                side_effect=open_for_rank,
            ),
        ):
            plan = WeightLoadPlan(checkpoint_load_device=torch.device("cuda"))
            peer, local = ranks.run(
                lambda: dict(
                    safetensors_weights_iterator(
                        self.files, weight_load_plan=plan, load_group=ranks
                    )
                )
            )
        self.assertIsInstance(peer, RuntimeError)
        self.assertIn("rank 1 failed to read", str(peer))
        self.assertIsInstance(local, RuntimeError)
        self.assertIn(os.path.basename(self.files[0]), str(local))

    def test_device_bound_load_reaches_the_reader(self):
        """The environment switch must take effect through the loader's iterator,
        and a loader that filters keys must not fall back to the mapping reader."""
        plan = WeightLoadPlan(checkpoint_load_device=torch.device("cuda"))
        for key_filter in (None, self.keep):
            with self.subTest(filtered=key_filter is not None):
                with (
                    mock.patch.object(
                        weight_readers.envs,
                        "SGLANG_DIFFUSION_PARALLEL_SAFETENSORS",
                        True,
                    ),
                    self.count_read_bytes() as read_bytes,
                ):
                    loaded = dict(
                        safetensors_weights_iterator(
                            self.files, weight_load_plan=plan, key_filter=key_filter
                        )
                    )
                self.assertTrue(all(tensor.is_cuda for tensor in loaded.values()))
                self.assert_matches_safetensors(loaded, key_filter or (lambda _: True))
                self.assertGreaterEqual(
                    sum(read_bytes), self.kept_bytes(key_filter or (lambda _: True))
                )


if __name__ == "__main__":
    unittest.main()

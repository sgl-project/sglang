"""parallel_safetensors must yield exactly the bytes safetensors stores, however it stages them."""

import errno
import fcntl
import gc
import itertools
import json
import mmap
import os
import queue
import shutil
import struct
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from unittest import mock

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from sglang.multimodal_gen.runtime.loader import fsdp_load, weight_readers
from sglang.multimodal_gen.runtime.loader.weight_destinations import plan_load
from sglang.multimodal_gen.runtime.loader.weight_load_plan import WeightLoadPlan
from sglang.multimodal_gen.runtime.loader.weight_readers import (
    ParallelSafetensorsReader,
    parallel_safetensors,
    select_weight_reader,
)
from sglang.multimodal_gen.runtime.loader.weight_readers.parallel_safetensors import (
    DIRECT_IO_ALIGN,
    FileRange,
    StreamTensor,
    WeightPart,
    plan_reads,
    plan_stream,
    plan_window,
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


@contextmanager
def tiny_sizes(chunk_blocks: int = 4, num_threads: int = 3):
    """Shrink the chunks and the windows so that small files cross every boundary."""
    chunk_bytes = chunk_blocks * DIRECT_IO_ALIGN
    with mock.patch.multiple(
        parallel_safetensors,
        MIN_THREADS=num_threads,
        MAX_THREADS=num_threads,
        MIN_CHUNK_BYTES=chunk_bytes,
        MAX_CHUNK_BYTES=chunk_bytes,
        REQUEST_BYTES=3 * chunk_bytes,
        ALLOCATE_AHEAD_BYTES=20 * chunk_bytes,
        WINDOW_BYTES=25 * chunk_bytes,
    ):
        yield parallel_safetensors.WINDOW_COUNT * 25 * chunk_bytes


def gpu_delay():
    """Return a function that keeps the current stream busy for a few milliseconds."""
    operand = torch.ones(4096, 4096, device="cuda")
    product = torch.empty_like(operand)

    def delay_current_stream():
        for _ in range(3):
            torch.mm(operand, operand, out=product)

    return delay_current_stream


class TestPlanReads(CustomTestCase):
    def test_only_uniform_neighbors_share_a_range(self):
        """Tensors next to each other in a file cannot be read as one range when the
        stream pads between them or only one of them is cast."""
        header = {
            "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            "b": {"dtype": "F32", "shape": [3], "data_offsets": [16, 28]},
            "c": {"dtype": "F16", "shape": [4], "data_offsets": [28, 36]},
            "d": {"dtype": "U8", "shape": [8], "data_offsets": [36, 44]},
            "e": {"dtype": "U8", "shape": [3], "data_offsets": [44, 47]},
            "f": {"dtype": "U8", "shape": [2], "data_offsets": [47, 49]},
        }
        tensors, ranges = plan_stream([(100, header)], None, lambda _: torch.bfloat16)
        self.assertEqual(
            [(tensor.begin, tensor.end) for tensor in tensors],
            [(0, 8), (8, 14), (16, 24), (24, 32), (32, 35), (40, 42)],
        )
        self.assertEqual(
            ranges,
            [
                FileRange(0, 100, 0, 14, torch.float32, torch.bfloat16),
                FileRange(0, 128, 16, 24, torch.float16, torch.bfloat16),
                FileRange(0, 136, 24, 35),
                FileRange(0, 147, 40, 42),
            ],
        )

    def test_rank_shares_tile_the_stream(self):
        """A gap or overlap between ranks silently corrupts the gathered window, and a
        read longer than its pinned buffer cannot start on an O_DIRECT block."""
        ranges = [
            FileRange(0, 137, 0, 5_000_003),
            FileRange(0, 6_000_000, 5_000_003, 5_000_016),
            FileRange(1, 8194, 5_000_016, 9_000_016, torch.float32, torch.bfloat16),
            FileRange(1, 8_008_194, 9_000_016, 9_000_021),
        ]
        stream_bytes = ranges[-1].end
        with tiny_sizes():
            chunk_bytes = parallel_safetensors.MIN_CHUNK_BYTES
            window_bytes = parallel_safetensors.WINDOW_BYTES
            for world_size in (1, 2, 3, 8):
                covered = 0
                for index in range(-(-stream_bytes // window_bytes)):
                    begin, end, share = plan_window(stream_bytes, index, world_size)
                    self.assertEqual(begin, covered)
                    self.assertGreaterEqual(share * world_size, end - begin)
                    for rank in range(world_size):
                        share_begin = min(begin + rank * share, end)
                        share_end = min(share_begin + share, end)
                        for read in plan_reads(
                            ranges, share_begin, share_end, chunk_bytes
                        ):
                            self.assertEqual(read.begin, covered)
                            covered = read.end
                            source = next(
                                item
                                for item in ranges
                                if item.begin <= read.begin < item.end
                            )
                            self.assertEqual(read.file_index, source.file_index)
                            self.assertEqual(
                                read.file_offset - source.file_offset,
                                (read.begin - source.begin)
                                * source.file_dtype.itemsize
                                // source.dtype.itemsize,
                            )
                            lead_bytes = read.file_offset % DIRECT_IO_ALIGN
                            self.assertLessEqual(lead_bytes + read.length, chunk_bytes)
                self.assertEqual(covered, stream_bytes)


class TestReaderSetup(CustomTestCase):
    def test_pinned_memory_stays_below_what_a_mapping_needs(self):
        """The default reader needs page tables for the files it keeps mapped and host
        memory for a tensor that it converts, unless a load group converts on the GPU.
        This reader may not need more. A load of parts has one file mapped at a time."""
        gb = 10**9
        for in_parts, ranks, is_cast in (
            *itertools.product((False,), (1, 2), (True, False)),
            *itertools.product((True,), (1,), (True, False)),
        ):
            for file_gb in (4, 5, 10, 60):
                ranges = [
                    FileRange(
                        index, 0, index * file_gb * gb, (index + 1) * file_gb * gb
                    )
                    for index in range(3)
                ]
                tensor = StreamTensor("a", torch.bfloat16, [], 0, gb // 50, is_cast)
                kept, converted = torch.empty(
                    2, 1, file_gb * gb // 2, dtype=torch.bfloat16, device="meta"
                )
                parts = [
                    WeightPart(index, 0, torch.bfloat16, kept.shape[1], kept)
                    for index in range(3)
                ]
                if is_cast:
                    converted = converted[:, : gb // 100]
                    parts.append(WeightPart(3, 0, torch.float32, gb // 100, converted))
                pool = parallel_safetensors.plan_pinned_pool(
                    parallel_safetensors.pinned_bytes_for_parts({"a": parts})
                    if in_parts
                    else parallel_safetensors.pinned_bytes_to_spare(
                        [tensor], ranges, ranks
                    )
                )
                mapped_bytes = file_gb * gb * (1 if in_parts else 3) // ranks
                default_bytes = mapped_bytes // mmap.PAGESIZE * 8
                default_bytes += gb // 50 if is_cast and ranks == 1 else 0
                with self.subTest(pool=pool, mapped=mapped_bytes, is_cast=is_cast):
                    if pool.num_threads > parallel_safetensors.MIN_THREADS:
                        self.assertLess(
                            pool.num_threads * pool.chunk_bytes, default_bytes
                        )
                    self.assertEqual(pool.chunk_bytes.bit_count(), 1)

    def test_a_load_that_would_cost_memory_keeps_the_default_reader(self):
        gib = 1 << 30
        header = {"a": {"dtype": "F32", "shape": [gib], "data_offsets": [0, 4 * gib]}}
        scale = {
            "dtype": "F8_E4M3",
            "shape": [8],
            "data_offsets": [4 * gib, 4 * gib + 8],
        }
        empty = {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]}
        many_tensors = {f"t{index}": empty for index in range(4000)}
        quantized = {
            "header": header | {"b": scale},
            "model_bytes": 4 * gib + 8,
            "is_quantized": True,
        }
        for change, reason in (
            ({}, None),
            ({"ranks": 2}, None),
            ({"ranks": 2, "header": header | many_tensors}, "too small"),
            ({"ranks": 8}, "too small"),
            ({"key_filter": lambda name: False}, "no safetensors weights"),
            ({"model_bytes": 2 * gib}, "more bytes than the model"),
            (
                {"model_bytes": 2 * gib, "target_dtype": lambda name: torch.bfloat16},
                None,
            ),
            (quantized, None),
            (
                quantized | {"header": header | {"b": scale | {"dtype": "U8"}}},
                "quantized to integers",
            ),
            ({"header": header | {"b": scale | {"dtype": "C64"}}}, "type C64"),
        ):
            load = {
                "header": header,
                "key_filter": None,
                "target_dtype": None,
                "ranks": 1,
                "model_bytes": 4 * gib,
            } | change
            with (
                self.subTest(reason=reason, change=list(change)),
                mock.patch.object(
                    parallel_safetensors,
                    "read_safetensors_header",
                    return_value=(0, load.pop("header")),
                ),
            ):
                answer = parallel_safetensors.reason_for_default_reader(["f"], **load)
                self.assertRegex(str(answer), reason or "^None$")

    def test_windows_leave_room_for_the_loaded_tensors(self):
        gib = 1 << 30
        with (
            mock.patch.multiple(
                torch.cuda,
                mem_get_info=mock.Mock(return_value=(20 * gib, 32 * gib)),
                memory_reserved=mock.Mock(return_value=5 * gib),
                memory_allocated=mock.Mock(return_value=3 * gib),
            ),
            mock.patch.object(parallel_safetensors.dist, "all_reduce"),
        ):
            for retained, expected in [(18, False), (16, False), (15, True)]:
                with self.subTest(retained=retained):
                    self.assertEqual(
                        parallel_safetensors.ranks_can_stage(
                            3 * gib, retained * gib, torch.device("cpu"), None
                        ),
                        expected,
                    )
        # Every small tensor takes 512 bytes, so two of these take 1024.
        small = [
            StreamTensor("a", torch.uint8, [1], 8 * i, 8 * i + 1) for i in range(3)
        ]
        self.assertEqual(parallel_safetensors.count_shared(small, 1024), 1)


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
        self.inputs[self.local.rank] = None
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
            tensors = {
                f"f{file_index}.a": torch.randn(7, generator=generator).half(),
                f"f{file_index}.b": torch.randn(1031, 517, generator=generator).float(),
                f"f{file_index}.c": torch.randint(
                    0, 255, (300_001,), generator=generator, dtype=torch.uint8
                ),
            }
            if file_index == 3:
                tensors["f3.d"] = torch.empty(0)
            path = f"{cls.tmp.name}/model-{file_index}.safetensors"
            save_file(tensors, path)
            if file_index == 0:
                cls.shift_data(path)
            cls.files.append(path)
        cls.expected = {}
        for path in cls.files:
            with safe_open(path, framework="pt") as reader:
                for name in reader.keys():
                    cls.expected[name] = reader.get_tensor(name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def shift_data(path: str) -> None:
        """Move the tensors off the alignment that save_file gives them."""
        data_start, header = parallel_safetensors.read_safetensors_header(path)
        with open(path, "rb") as file:
            data = file.read()[data_start:]
        for entry in header.values():
            entry["data_offsets"] = [offset + 1 for offset in entry["data_offsets"]]
        header["f0.shift"] = {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}
        text = json.dumps(header).encode()
        with open(path, "wb") as file:
            file.write(struct.pack("<Q", len(text)) + text + b"\0" + data)

    def assert_matches_safetensors(
        self,
        loaded: dict[str, torch.Tensor],
        keep=lambda name: True,
        float_dtype: torch.dtype | None = None,
    ) -> None:
        self.assertEqual(set(loaded), {name for name in self.expected if keep(name)})
        for name, tensor in loaded.items():
            expected = self.expected[name]
            if float_dtype is not None and expected.is_floating_point():
                expected = expected.to(float_dtype)
            self.assertEqual(tensor.dtype, expected.dtype, name)
            self.assertTrue(torch.equal(tensor.cpu(), expected), name)

    @staticmethod
    def as_bfloat16(name: str) -> torch.dtype:
        return torch.bfloat16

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

    def assert_shared(self, read_bytes: list[int], kept: int, world_size: int) -> None:
        """Every byte is read once, except for the last tensors, which take over the
        memory of the windows and which every rank reads."""
        last = self.expected["f3.b"].nbytes + self.expected["f3.c"].nbytes
        self.assertEqual(sum(read_bytes), kept + (world_size - 1) * last)

    def test_tensors_match_safetensors_across_every_boundary(self):
        """Tensors that straddle chunks and windows, filtered or converted, must keep
        the values and the order of the default reader. A filtered load reads no byte
        of the rest."""

        def keep_all(name: str) -> bool:
            return True

        for key_filter, target_dtype, direct_io, world_size in itertools.product(
            (None, self.keep), (None, self.as_bfloat16), ("always", "never"), (1, 2, 3)
        ):
            with self.subTest(
                filtered=key_filter is not None,
                converted=target_dtype is not None,
                direct_io=direct_io,
                world_size=world_size,
            ):
                ranks = ThreadRanks(world_size)
                with (
                    tiny_sizes(),
                    self.count_read_bytes() as read_bytes,
                ):
                    loaded_per_rank = ranks.run(
                        lambda: list(
                            stage_safetensors_on_gpu(
                                self.files,
                                ranks if world_size > 1 else None,
                                key_filter=key_filter,
                                target_dtype=target_dtype,
                                direct_io=direct_io,
                            )
                        )
                    )
                keep = key_filter or keep_all
                for loaded in loaded_per_rank:
                    self.assertIsInstance(loaded, list, loaded)
                    self.assertEqual(
                        [name for name, _ in loaded],
                        [name for name in self.expected if keep(name)],
                    )
                    self.assert_matches_safetensors(
                        dict(loaded),
                        keep,
                        torch.bfloat16 if target_dtype is not None else None,
                    )
                # O_DIRECT reads whole blocks around the kept bytes
                if direct_io == "never":
                    self.assert_shared(read_bytes, self.kept_bytes(keep), world_size)

    def test_a_rank_reads_only_its_parts(self):
        """A split parameter takes a cut of a tensor along any dimension. The rows of
        the last tensor are longer than a pinned chunk."""

        def middle_thirds(tensor: torch.Tensor) -> list[torch.Tensor]:
            return [
                tensor.narrow(dim, size // 3, size // 3)
                for dim, size in enumerate(tensor.shape)
                if size > 2
            ]

        wide = torch.arange(3 * 9000, dtype=torch.float32).view(3, 9000)
        wide_file = os.path.join(self.tmp.name, "wide.safetensors")
        save_file({"wide": wide}, wide_file)
        self.addCleanup(os.remove, wide_file)
        files = [*self.files, wide_file]
        expected = self.expected | {"wide": wide}
        for direct_io, float_dtype in itertools.product(
            ("always", "never"), (None, torch.bfloat16)
        ):
            with self.subTest(direct_io=direct_io, float_dtype=float_dtype):
                cuts = {
                    name: [
                        (
                            part.to(float_dtype or part.dtype)
                            if tensor.is_floating_point()
                            else part
                        )
                        for part in (tensor, *middle_thirds(tensor))
                    ]
                    for name, tensor in expected.items()
                    if tensor.numel() > 1
                }
                params = {
                    name: [torch.zeros_like(part, device="cuda") for part in parts]
                    for name, parts in cuts.items()
                }

                def load_weights(weights):
                    for name, weight in weights:
                        parts = (weight, *middle_thirds(weight))
                        for param, part in zip(params[name], parts, strict=True):
                            param.copy_(part)

                load = plan_load(load_weights, files, params.__contains__, torch.half)
                self.assertEqual(load.parts.keys(), params.keys())
                with tiny_sizes(), self.count_read_bytes() as read_bytes:
                    parallel_safetensors.read_parts(files, load.parts, None, direct_io)
                for name, parts in cuts.items():
                    for param, part in zip(params[name], parts):
                        self.assertTrue(torch.equal(param.cpu(), part), name)
                if direct_io == "never":
                    # a cut across the rows may read whole rows
                    self.assertLessEqual(
                        sum(read_bytes),
                        sum(
                            tensor.nbytes * tensor.dim()
                            + (tensor.shape[0] // 3) * tensor[0].nbytes
                            for name, tensor in expected.items()
                            if name in params
                        ),
                    )

    def test_ranks_split_a_filtered_read(self):
        """Ranks must cut their shares from the same kept bytes. Ranks whose filters
        differ cannot share and read their own."""

        def keep_on_rank_1(name: str) -> bool:
            return name.endswith(".a")

        for filters in ((self.keep, self.keep), (self.keep, keep_on_rank_1)):
            with self.subTest(same_filter=filters[0] is filters[1]):
                ranks = ThreadRanks(world_size=2)
                with (
                    tiny_sizes(),
                    self.count_read_bytes() as read_bytes,
                ):
                    loaded_per_rank = ranks.run(
                        lambda: dict(
                            stage_safetensors_on_gpu(
                                self.files,
                                ranks,
                                key_filter=filters[ranks.local.rank],
                                direct_io="never",
                            )
                        )
                    )
                for keep, loaded in zip(filters, loaded_per_rank):
                    self.assertIsInstance(loaded, dict, loaded)
                    self.assert_matches_safetensors(loaded, keep)
                if filters[0] is filters[1]:
                    kept = self.kept_bytes(filters[0])
                    self.assert_shared(read_bytes, kept, 2)
                else:
                    self.assertEqual(
                        sum(read_bytes), sum(self.kept_bytes(keep) for keep in filters)
                    )

    def test_every_rank_takes_part_in_the_plan_check(self):
        """A rank without a filter, or without files, must join the check that its peers
        run, or they wait for it; ranks with other files cannot share slabs even when
        the byte ranges agree. Ranks that then read alone pin no more memory than in
        the group, where the default reader splits its mapping."""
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
                        stage_safetensors_on_gpu(files, ranks, key_filter=key_filter)
                    )

                with mock.patch.object(
                    parallel_safetensors,
                    "pinned_bytes_to_spare",
                    wraps=parallel_safetensors.pinned_bytes_to_spare,
                ) as spare:
                    loaded_per_rank = ranks.run(load)
                self.assertEqual({call.args[2] for call in spare.call_args_list}, {2})
                for (_, _, expected), loaded in zip(rank_loads, loaded_per_rank):
                    self.assertIsInstance(loaded, dict, loaded)
                    self.assert_matches_safetensors(loaded, expected)

    def test_staging_memory_is_bounded(self):
        """One GPU needs no staging buffer, and neither do ranks without room for the
        windows. A conversion needs none, and no tensor exists in its file dtype. A
        pinned chunk one byte over a power of two would take twice its size."""
        for world_size, target_dtype, fits in (
            (1, None, True),
            (2, None, True),
            (2, None, False),
            (1, self.as_bfloat16, True),
            (2, self.as_bfloat16, True),
        ):
            converted = target_dtype is not None
            with (
                self.subTest(world_size=world_size, converted=converted, fits=fits),
                tiny_sizes(),
                mock.patch.object(
                    parallel_safetensors, "ranks_can_stage", return_value=fits
                ),
            ):
                ranks = ThreadRanks(world_size)
                gc.collect()
                torch.cuda.empty_cache()
                parallel_safetensors.empty_host_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.reset_peak_host_memory_stats()
                # Requested bytes leave out how the allocator rounds its blocks.
                device_before = torch.cuda.memory_stats()["requested_bytes.all.current"]
                pinned_before = torch.cuda.host_memory_stats()[
                    "allocated_bytes.current"
                ]
                loaded_per_rank = ranks.run(
                    lambda: dict(
                        stage_safetensors_on_gpu(
                            self.files,
                            ranks if world_size > 1 else None,
                            target_dtype=target_dtype,
                        )
                    )
                )
                device_peak = (
                    torch.cuda.memory_stats()["requested_bytes.all.peak"]
                    - device_before
                )
                pinned = torch.cuda.host_memory_stats()
                self.assertIsInstance(loaded_per_rank[0], dict, loaded_per_rank)
                self.assertLess(
                    pinned["allocated_bytes.peak"] - pinned_before,
                    world_size * 4 * parallel_safetensors.MIN_CHUNK_BYTES,
                )
                self.assertLessEqual(pinned["allocated_bytes.current"], pinned_before)
                kept = sum(tensor.nbytes for tensor in loaded_per_rank[0].values())
                self.assertLess(device_peak, world_size * (kept + 4 * DIRECT_IO_ALIGN))
                del loaded_per_rank

    def test_a_shared_load_stays_in_the_memory_of_the_model(self):
        """The last tensor is larger than the windows, which are freed before it."""
        mib = 1 << 20
        path = f"{self.tmp.name}/large.safetensors"
        save_file(
            {name: torch.zeros(16 * mib, dtype=torch.uint8) for name in "abc"}, path
        )
        ranks = ThreadRanks(world_size=1)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        reserved = torch.cuda.memory_reserved()
        with mock.patch.object(parallel_safetensors, "WINDOW_BYTES", 6 * mib):
            (loaded,) = ranks.run(lambda: dict(stage_safetensors_on_gpu([path], ranks)))
        self.assertEqual(list(loaded), ["a", "b", "c"])
        # The rest is the segment of the small tensors.
        self.assertLessEqual(
            torch.cuda.max_memory_reserved(), reserved + (48 + 2) * mib
        )

    def test_late_gpu_work_does_not_corrupt_weights(self):
        """Copies into a tensor may still be queued when it is yielded, and work on it
        may still be queued when its memory or its window is filled again."""
        delay_current_stream = gpu_delay()
        real_read = parallel_safetensors.StreamReader._read
        calls = itertools.count()

        def delayed_read(reader, source, staging_view):
            if next(calls) % 2:
                delay_current_stream()
            return real_read(reader, source, staging_view)

        def load(group, target_dtype, late_side):
            loaded = {}
            for name, tensor in stage_safetensors_on_gpu(
                self.files, group, target_dtype=target_dtype
            ):
                if late_side == "consumer":
                    delay_current_stream()
                loaded[name] = tensor.clone()
            return loaded

        # Delaying both sides at once would hide a missing wait.
        for late_side, (world_size, target_dtype) in itertools.product(
            ("reader", "consumer"),
            ((1, None), (1, self.as_bfloat16), (2, None), (2, self.as_bfloat16)),
        ):
            converted = target_dtype is not None
            with (
                self.subTest(
                    late_side=late_side, world_size=world_size, converted=converted
                ),
                tiny_sizes(chunk_blocks=16),
                mock.patch.object(
                    parallel_safetensors.StreamReader,
                    "_read",
                    delayed_read if late_side == "reader" else real_read,
                ),
            ):
                ranks = ThreadRanks(world_size)
                group = ranks if world_size > 1 else None
                for loaded in ranks.run(lambda: load(group, target_dtype, late_side)):
                    self.assertIsInstance(loaded, dict, loaded)
                    self.assert_matches_safetensors(
                        loaded, float_dtype=torch.bfloat16 if converted else None
                    )

    def test_stopped_load_leaves_no_work_behind(self):
        """The tensors of a stopped load are freed, so nothing may still fill them, and
        a thread that waits for a tensor which is never allocated must end."""
        delay_current_stream = gpu_delay()
        real_read = parallel_safetensors.StreamReader._read

        def delayed_read(reader, source, staging_view):
            delay_current_stream()
            return real_read(reader, source, staging_view)

        finished = []

        # Freeing pinned memory can wait for the GPU, so the stream is checked first.
        def check_stream():
            finished.append(torch.cuda.current_stream().query())

        with (
            tiny_sizes(num_threads=32),
            mock.patch.object(parallel_safetensors, "empty_host_cache", check_stream),
            mock.patch.object(parallel_safetensors.StreamReader, "_read", delayed_read),
        ):
            # more threads than the allocated tensors have chunks
            weights = stage_safetensors_on_gpu(
                self.files,
                None,
                key_filter=lambda name: not name.endswith(".b"),
            )
            next(weights)
            weights.close()
        self.assertEqual(finished, [True])

    def test_worker_setup_error_reaches_caller(self):
        with mock.patch.object(
            torch.cuda, "set_device", side_effect=RuntimeError("worker setup")
        ):
            with self.assertRaisesRegex(RuntimeError, "worker setup"):
                dict(stage_safetensors_on_gpu(self.files, None))

    def test_truncated_file_is_reported(self):
        """The error may live on, but not the pinned memory of its thread."""
        path = f"{self.tmp.name}/truncated.safetensors"
        shutil.copyfile(self.files[0], path)
        os.truncate(path, os.path.getsize(path) - 100_001)
        for direct_io in ("always", "never"):
            with self.subTest(direct_io=direct_io):
                gc.collect()
                parallel_safetensors.empty_host_cache()
                pinned = torch.cuda.host_memory_stats()["allocated_bytes.current"]
                gc.disable()
                try:
                    dict(stage_safetensors_on_gpu([path], None, direct_io=direct_io))
                except OSError as error:
                    self.assertRegex(str(error), "short read")
                    left = torch.cuda.host_memory_stats()["allocated_bytes.current"]
                    self.assertEqual(left, pinned)
                else:
                    self.fail("the truncated file was not reported")
                finally:
                    gc.enable()

    def test_yielded_tensors_own_aligned_storage(self):
        """A view into a staging window pins the window for the life of the model, and
        a safetensors offset breaks kernels that need 16-byte alignment."""
        for name, tensor in stage_safetensors_on_gpu(self.files, None):
            self.assertEqual(tensor.untyped_storage().nbytes(), tensor.nbytes, name)
            self.assertEqual(tensor.data_ptr() % 16, 0, name)

    def test_read_error_on_one_rank_fails_every_rank(self):
        """A rank that raised alone would leave its peers hung in the all-gather."""
        real_preadv = os.preadv

        def failing_share_read(fd, buffers, offset):
            # after the first window, once rank 0's threads wait for a free window, or
            # in f3.c, which every rank reads itself
            if fd in rank_1_descriptors and offset > first_failure:
                time.sleep(0.2)
                raise OSError(errno.EIO, "simulated read error")
            return real_preadv(fd, buffers, offset)

        def failing_open(path, use_direct_io):
            raise OSError(errno.EIO, "simulated open error")

        real_open = parallel_safetensors.open_for_read
        real_header = parallel_safetensors.read_safetensors_header
        for failure, failing_files, first_failure in (
            ("read", self.files, 500_000),
            ("read", self.files[-1:], 2_133_000),
            ("open", [], 0),
            ("header", [], 0),
        ):
            with self.subTest(failure=failure, first_failure=first_failure):
                rank_1_descriptors = set()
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
                    opened = opener(path, use_direct_io)
                    if ranks.local.rank == 1 and path in failing_files:
                        rank_1_descriptors.add(opened[0])
                    return opened

                with (
                    tiny_sizes(),
                    mock.patch.object(
                        parallel_safetensors, "read_safetensors_header", header_for_rank
                    ),
                    mock.patch.object(
                        parallel_safetensors, "open_for_read", open_for_rank
                    ),
                    mock.patch.object(
                        parallel_safetensors.os,
                        "preadv",
                        failing_share_read if failure == "read" else real_preadv,
                    ),
                ):
                    rank0_error, rank1_error = ranks.run(
                        lambda: dict(
                            stage_safetensors_on_gpu(
                                self.files, ranks, direct_io="never"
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

    def test_a_failed_choice_of_the_reader_reaches_all_ranks(self):
        """A rank that raised alone would leave its peers waiting in the shared read."""
        ranks = ThreadRanks(world_size=2)
        real_header = parallel_safetensors.read_safetensors_header

        def header_for_rank(path):
            if ranks.local.rank == 1:
                raise OSError(errno.EIO, "simulated header error")
            return real_header(path)

        with mock.patch.object(
            parallel_safetensors, "read_safetensors_header", header_for_rank
        ):
            peer, local = ranks.run(
                lambda: fsdp_load._reason_for_default_reader(
                    torch.nn.Linear(1, 1),
                    self.files,
                    None,
                    None,
                    torch.device("cuda"),
                    ranks,
                )
            )
        self.assertIsInstance(peer, RuntimeError)
        self.assertIn("rank 1 failed to read", str(peer))
        self.assertIsInstance(local, OSError)

    def test_the_first_group_operation_does_not_hold_up_the_disk(self):
        """It creates the communicator. Meanwhile the ranks ask for every kept byte
        once."""
        ranks = ThreadRanks(world_size=2)
        kept = self.kept_bytes(self.keep)
        requests = set()
        all_requested = threading.Event()

        def advise(fd, offset, length, advice):
            requests.add((os.readlink(f"/proc/self/fd/{fd}"), offset, length))
            if sum(length for _, _, length in requests) >= kept:
                all_requested.set()

        def slow_all_reduce(*args, **kwargs):
            self.assertTrue(all_requested.wait(timeout=5))
            ThreadRanks.all_reduce(ranks, *args, **kwargs)

        ranks.all_reduce = slow_all_reduce
        with (
            tiny_sizes(),
            mock.patch.object(os, "posix_fadvise", advise),
            mock.patch.object(parallel_safetensors, "page_cache_is_hot", lambda _: 0),
        ):
            results = ranks.run(
                lambda: fsdp_load._reason_for_default_reader(
                    torch.nn.Linear(1, 1),
                    self.files,
                    self.keep,
                    None,
                    torch.device("cuda"),
                    ranks,
                )
            )
        for result in results:
            self.assertIsInstance(result, str, result)
        self.assertEqual(sum(length for _, _, length in requests), kept)

    def test_the_next_files_are_filled_while_one_is_read(self):
        """A fast disk needs several files at once, but help with the file that is being
        read slows its readers down. Files further ahead have to wait, or a host with
        little memory drops their pages before they are read."""
        requested = set()
        next_requested = threading.Event()
        requested_at_first_read = []
        real_preadv = os.preadv

        def advise(fd, offset, length, advice):
            requested.add(self.files.index(os.readlink(f"/proc/self/fd/{fd}")))
            if 1 in requested:
                next_requested.set()

        def preadv(*args):
            self.assertTrue(next_requested.wait(timeout=5))
            requested_at_first_read.append(set(requested))
            return real_preadv(*args)

        with (
            tiny_sizes(num_threads=1),
            mock.patch.object(parallel_safetensors, "FILES_FILLED_AT_ONCE", 1),
            mock.patch.object(parallel_safetensors, "page_cache_is_hot", lambda _: 0),
            mock.patch.object(os, "posix_fadvise", advise),
            mock.patch.object(os, "preadv", preadv),
        ):
            loaded = dict(
                parallel_safetensors.stage_safetensors_on_gpu(
                    self.files, None, direct_io="never"
                )
            )
        self.assertEqual(requested_at_first_read[0], {1})
        self.assertEqual(requested, {1, 2, 3})
        self.assert_matches_safetensors(loaded)

    def test_ranks_fill_their_own_sections_of_a_single_file(self):
        section = parallel_safetensors.READ_AHEAD_BYTES
        plan = [parallel_safetensors.FileRange(0, 0, 0, 4 * section)]
        group_info = mock.Mock(**{"get_world_size.return_value": 4})
        for rank in range(4):
            group_info.get_rank.return_value = rank
            requested = queue.Queue()
            with (
                mock.patch.object(parallel_safetensors, "dist", group_info),
                mock.patch.object(
                    parallel_safetensors, "page_cache_is_hot", lambda _: False
                ),
                mock.patch.object(
                    os, "posix_fadvise", lambda *args: requested.put(args)
                ),
                parallel_safetensors.filling_page_cache(
                    self.files[:1], lambda: plan, mock.sentinel.group
                ),
            ):
                _, *advised = requested.get(timeout=5)
            self.assertEqual(advised[:2], [rank * section, section])
            self.assertTrue(requested.empty())

    def test_device_bound_load_reaches_the_reader(self):
        """The environment switch, or the choice of the load, must take effect through
        the loader's iterator, and a loader that filters keys must not fall back to the
        mapping reader. Only the switch lets the reader bypass the page cache."""
        plan = WeightLoadPlan(checkpoint_load_device=torch.device("cuda"))
        for switch, key_filter in itertools.product((True, None), (None, self.keep)):
            with self.subTest(switch=switch, filtered=key_filter is not None):
                with (
                    mock.patch.object(
                        weight_readers.envs,
                        "SGLANG_DIFFUSION_PARALLEL_SAFETENSORS",
                        switch,
                    ),
                    mock.patch.object(
                        parallel_safetensors, "page_cache_is_hot", return_value=False
                    ),
                    mock.patch.object(
                        parallel_safetensors,
                        "open_for_read",
                        wraps=parallel_safetensors.open_for_read,
                    ) as opened,
                    self.count_read_bytes() as read_bytes,
                ):
                    loaded = dict(
                        safetensors_weights_iterator(
                            self.files,
                            weight_load_plan=(
                                plan if switch else plan.reading_in_parallel(0)
                            ),
                            key_filter=key_filter,
                        )
                    )
                self.assertEqual(
                    {call.args[1] for call in opened.call_args_list}, {bool(switch)}
                )
                self.assertTrue(all(tensor.is_cuda for tensor in loaded.values()))
                self.assert_matches_safetensors(loaded, key_filter or (lambda _: True))
                self.assertGreaterEqual(
                    sum(read_bytes), self.kept_bytes(key_filter or (lambda _: True))
                )


if __name__ == "__main__":
    unittest.main()

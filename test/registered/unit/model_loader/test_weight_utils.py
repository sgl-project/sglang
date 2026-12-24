"""Unit tests for weight loading, shard indexes, and GGUF tensor decoding."""

import concurrent.futures
import io
import json
import os
import pickle
import struct
import tarfile
import tempfile
import threading
import unittest
from unittest.mock import patch

import httpx
import safetensors.torch
import torch
from huggingface_hub.errors import GatedRepoError

import sglang.srt.model_loader.weight_utils as weight_utils
from sglang.srt.model_loader.weight_utils import (
    _load_pt_file,
    download_safetensors_index_file_from_hf,
    filter_duplicate_safetensors_files,
    gguf_quant_weights_iterator,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

INDEX_NAME = "model.safetensors.index.json"


def _write_index(folder, weight_map):
    with open(os.path.join(folder, INDEX_NAME), "w") as f:
        json.dump({"weight_map": weight_map}, f)


def _touch(folder, name):
    path = os.path.join(folder, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()
    return path


class TestFilterSafetensorsFilesByWeightName(CustomTestCase):
    def test_keeps_mixed_shards_and_preserves_order_and_values(self):
        with tempfile.TemporaryDirectory() as folder:
            files = []
            contents = [
                {"main.weight": torch.tensor([1.0])},
                {"draft.weight": torch.tensor([2.0])},
                {
                    "main.bias": torch.tensor([3.0]),
                    "draft.bias": torch.tensor([4.0]),
                },
            ]
            for i, tensors in enumerate(contents):
                path = os.path.join(folder, f"part-{i}.safetensors")
                safetensors.torch.save_file(tensors, path)
                files.append(path)

            for role, expected_files in (
                ("main", [files[0], files[2]]),
                ("draft", [files[1], files[2]]),
            ):
                with self.subTest(role=role):
                    selected = weight_utils.filter_safetensors_files_by_weight_name(
                        files, lambda name: not name.startswith(role + ".")
                    )
                    self.assertEqual(selected, expected_files)
                    loaded = {
                        name: tensor
                        for path in selected
                        for name, tensor in safetensors.torch.load_file(path).items()
                        if name.startswith(role + ".")
                    }
                    expected = {
                        name: tensor
                        for tensors in contents
                        for name, tensor in tensors.items()
                        if name.startswith(role + ".")
                    }
                    self.assertEqual(loaded.keys(), expected.keys())
                    for name in loaded:
                        torch.testing.assert_close(loaded[name], expected[name])

    def test_empty_selection_keeps_files_for_model_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.safetensors")
            safetensors.torch.save_file({"weight": torch.ones(1)}, path)
            files = [path]
            self.assertEqual(
                weight_utils.filter_safetensors_files_by_weight_name(
                    files, lambda _: True
                ),
                files,
            )


class TestFilterDuplicateSafetensorsFiles(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def _write_two_shard_index(self):
        _write_index(
            self.folder,
            {
                "w1": "model-00001-of-00002.safetensors",
                "w2": "model-00002-of-00002.safetensors",
            },
        )

    def _filter_transformer(self, files, folder):
        return filter_duplicate_safetensors_files(
            hf_weights_files=files,
            hf_folder=folder,
            index_file=os.path.join(self.folder, INDEX_NAME),
            allow_patterns=["transformer/*.safetensors"],
        )

    def test_missing_shard_raises(self):
        # Index lists two shards, only one on disk (interrupted download).
        self._write_two_shard_index()
        present = _touch(self.folder, "model-00001-of-00002.safetensors")

        with self.assertRaises(RuntimeError) as cm:
            filter_duplicate_safetensors_files(
                hf_weights_files=[present],
                hf_folder=self.folder,
                index_file=INDEX_NAME,
            )
        self.assertIn("model-00002-of-00002.safetensors", str(cm.exception))

    def test_complete_checkpoint_filters_non_indexed(self):
        # All indexed shards present; a non-indexed duplicate is still filtered out.
        self._write_two_shard_index()
        shard1 = _touch(self.folder, "model-00001-of-00002.safetensors")
        shard2 = _touch(self.folder, "model-00002-of-00002.safetensors")
        extra = _touch(self.folder, "consolidated.safetensors")

        result = filter_duplicate_safetensors_files(
            hf_weights_files=[shard1, shard2, extra],
            hf_folder=self.folder,
            index_file=INDEX_NAME,
        )
        self.assertEqual(sorted(result), sorted([shard1, shard2]))

    def test_missing_shard_outside_allow_patterns_is_ignored(self):
        # Cosmos3-style checkpoints use one root index for multiple subfolder
        # weight sources. Loading the transformer source should not require the
        # vision encoder shard to already be present; the secondary source
        # downloads and loads it separately.
        _write_index(
            self.folder,
            {
                "llm": "transformer/diffusion_pytorch_model.safetensors",
                "vit": "vision_encoder/model.safetensors",
            },
        )
        shard = "transformer/diffusion_pytorch_model.safetensors"
        _touch(self.folder, shard)

        for folder in (self.folder, "s3://bucket/model"):
            with self.subTest(folder=folder):
                transformer = os.path.join(folder, shard)
                result = self._filter_transformer([transformer], folder)
                self.assertEqual(result, [transformer])

    def test_missing_shard_inside_allow_patterns_raises(self):
        _write_index(
            self.folder,
            {
                "llm1": "transformer/model-00001-of-00002.safetensors",
                "llm2": "transformer/model-00002-of-00002.safetensors",
                "vit": "vision_encoder/model.safetensors",
            },
        )
        shard = "transformer/model-00001-of-00002.safetensors"
        _touch(self.folder, shard)

        for folder in (self.folder, "s3://bucket/model"):
            with (
                self.subTest(folder=folder),
                self.assertRaisesRegex(
                    RuntimeError, r"model-00002-of-00002\.safetensors"
                ),
            ):
                self._filter_transformer([os.path.join(folder, shard)], folder)

    def test_local_index_allows_subset_of_existing_shards(self):
        _write_index(
            self.folder,
            {"w1": "first.safetensors", "w2": "second.safetensors"},
        )
        first = _touch(self.folder, "first.safetensors")
        _touch(self.folder, "second.safetensors")

        result = filter_duplicate_safetensors_files([first], self.folder, INDEX_NAME)

        self.assertEqual(result, [first])


class TestDownloadSafetensorsIndexFile(CustomTestCase):
    def test_gated_repo_without_token_is_skipped(self):
        response = httpx.Response(
            401, request=httpx.Request("GET", "https://huggingface.co/x")
        )
        err = GatedRepoError("401 Client Error", response=response)
        with (
            tempfile.TemporaryDirectory() as cache_dir,
            patch.object(weight_utils, "hf_hub_download", side_effect=err),
        ):
            download_safetensors_index_file_from_hf(
                "meta-llama/Llama-3.2-1B", INDEX_NAME, cache_dir
            )

    def test_other_hub_errors_still_raise(self):
        with (
            tempfile.TemporaryDirectory() as cache_dir,
            patch.object(
                weight_utils, "hf_hub_download", side_effect=RuntimeError("boom")
            ),
        ):
            with self.assertRaises(RuntimeError):
                download_safetensors_index_file_from_hf(
                    "meta-llama/Llama-3.2-1B", INDEX_NAME, cache_dir
                )


class _OpenOnUnpickle:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


def _write_legacy_tar_checkpoint(path, payload):
    members = {
        "storages": pickle.dumps(0) + pickle.dumps([]),
        "tensors": pickle.dumps(0),
        "pickle": pickle.dumps(payload),
    }
    with tarfile.open(path, "w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def _write_raw_safetensors(path, header, *, data):
    encoded = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(encoded)) + encoded + data)


class TestCooperativeLoadSafetensors(CustomTestCase):
    """--weight-loader-cooperative parses shards itself instead of through safetensors."""

    TENSORS = {
        "a.bias": torch.arange(3, dtype=torch.uint8),
        "b.weight": torch.randn(5, 7, dtype=torch.float32),
        "c.weight": torch.randn(37, 129, dtype=torch.bfloat16),
        "d.weight": torch.randn(64, 48).to(torch.float8_e4m3fn),
        "e.scale": torch.randint(0, 255, (64, 2), dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        ),
        "f.ids": torch.arange(11, dtype=torch.int64),
        "g.scalar": torch.tensor(3.5),
        "h.empty": torch.empty(0, 4, dtype=torch.bfloat16),
        "i.fp4": torch.randint(0, 255, (6, 4), dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        ),
        "j.fnuz": torch.randn(3, 5).to(torch.float8_e4m3fnuz),
        "k.complex": torch.randn(4, dtype=torch.complex64),
    }

    def _assert_same(self, got, ref):
        self.assertEqual(got.keys(), ref.keys())
        for name, expected in ref.items():
            with self.subTest(name=name):
                self.assertEqual(got[name].dtype, expected.dtype)
                self.assertEqual(got[name].shape, expected.shape)
                self.assertTrue(
                    torch.equal(
                        got[name].reshape(-1).view(torch.uint8),
                        expected.reshape(-1).view(torch.uint8),
                    )
                )

    def test_matches_safetensors_for_every_dtype_and_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x.safetensors")
            safetensors.torch.save_file(self.TENSORS, path)
            header, base = weight_utils._read_safetensors_header(path)
            buffer = weight_utils._read_file_into_buffer(path, pin_memory=False)
            self._assert_same(
                weight_utils._safetensors_views(buffer, header=header, base=base),
                safetensors.torch.load_file(path),
            )

    def test_cooperative_load_reads_each_shard_once_and_every_rank_gets_all(self):
        """--weight-loader-cooperative: each shard is read by one rank of the group
        and broadcast, and every rank still yields every tensor of every shard,
        even when the ranks list the shards in different orders."""
        world_size = 2
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i in range(5):
                paths.append(os.path.join(tmp, f"model-{i}.safetensors"))
                # Distinct contents per shard: a rank handed another shard's
                # bytes must not pass for the right ones.
                shard = {f"{k}.{i}": v for k, v in self.TENSORS.items()}
                shard[f"id.{i}"] = torch.full((3,), i, dtype=torch.int32)
                safetensors.torch.save_file(shard, paths[-1])
            expected = {}
            for path in paths:
                expected.update(safetensors.torch.load_file(path))

            barrier = threading.Barrier(world_size)
            slot = {}

            def broadcast(tensor, src, rank):
                if rank == src:
                    slot["buffer"] = tensor
                barrier.wait()
                if rank != src:
                    tensor.copy_(slot["buffer"])
                barrier.wait()

            reads = []
            real_read = weight_utils._read_file_into_buffer

            def counting_read(path, pin_memory):
                reads.append(path)
                return real_read(path, pin_memory)

            results = [None] * world_size

            def run_rank(rank):
                results[rank] = dict(
                    weight_utils.cooperative_safetensors_weights_iterator(
                        paths if rank == 0 else paths[::-1],
                        max_workers=2,
                        rank=rank,
                        world_size=world_size,
                        device=torch.device("cpu"),
                        broadcast=lambda t, src: broadcast(t, src, rank),
                    )
                )

            with patch.object(weight_utils, "_read_file_into_buffer", counting_read):
                threads = [
                    threading.Thread(target=run_rank, args=(r,))
                    for r in range(world_size)
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=60)

            self.assertEqual(sorted(reads), sorted(paths))
            for rank in range(world_size):
                with self.subTest(rank=rank):
                    self._assert_same(results[rank], expected)
                    # Loaders copy marked tensors they keep across yields; a kept
                    # unmarked view would pin its whole GPU shard copy.
                    for name, tensor in results[rank].items():
                        self.assertTrue(
                            getattr(
                                tensor, weight_utils.RUNAI_STREAMER_TENSOR_ATTR, False
                            ),
                            name,
                        )

    def test_rejects_shards_safetensors_rejects(self):
        """Tensors are cut out of the shard by header offsets alone, so a header whose
        tensors share bytes or whose sizes do not match shape and dtype must fail."""
        cases = {
            "overlap": (
                {
                    "a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
                    "b": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
                },
                bytes(4),
            ),
            "size": (
                {"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}},
                bytes(4),
            ),
            "negative_dim": (
                {"a": {"dtype": "U8", "shape": [-1, 0], "data_offsets": [0, 0]}},
                b"",
            ),
            "reversed_offsets": (
                {"a": {"dtype": "U8", "shape": [0], "data_offsets": [4, 0]}},
                bytes(4),
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for case, (header, data) in cases.items():
                path = os.path.join(tmp, f"{case}.safetensors")
                _write_raw_safetensors(path, header, data=data)
                with self.subTest(case=case):
                    with self.assertRaises(ValueError):
                        weight_utils._read_safetensors_header(path)
                    with self.assertRaises(Exception):
                        safetensors.safe_open(path, framework="pt")
            odd_fp4 = os.path.join(tmp, "odd_fp4.safetensors")
            _write_raw_safetensors(
                odd_fp4,
                {"a": {"dtype": "F4", "shape": [0, 3], "data_offsets": [0, 0]}},
                data=b"",
            )
            with self.assertRaises(ValueError):
                weight_utils._read_safetensors_header(odd_fp4)
            truncated = os.path.join(tmp, "truncated.safetensors")
            with open(truncated, "wb") as f:
                f.write(struct.pack("<Q", 1 << 30))
            with self.assertRaises(ValueError):
                weight_utils._read_safetensors_header(truncated)

    def test_unparsed_dtype_sends_the_load_to_the_default_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = os.path.join(tmp, "good.safetensors")
            safetensors.torch.save_file(self.TENSORS, good)
            odd = os.path.join(tmp, "odd.safetensors")
            _write_raw_safetensors(
                odd,
                {"a": {"dtype": "F6_E2M3", "shape": [4], "data_offsets": [0, 3]}},
                data=bytes(3),
            )
            self.assertIsNone(weight_utils.cooperative_load_unsupported_reason([good]))
            self.assertIn(
                "F6_E2M3",
                weight_utils.cooperative_load_unsupported_reason([good, odd]),
            )

    def test_cooperative_read_ahead_stays_within_the_byte_budget(self):
        """Read-ahead pins whole shards: it must stop at max_inflight_bytes (but
        keep one read going when a single shard is larger than the budget)."""
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i in range(6):
                paths.append(os.path.join(tmp, f"model-{i}.safetensors"))
                safetensors.torch.save_file(
                    {f"w.{i}": torch.zeros(4096, dtype=torch.uint8)}, paths[-1]
                )
            shard = os.path.getsize(paths[0])
            submitted = []

            class InlineExecutor(concurrent.futures.Executor):
                def __init__(self, max_workers):
                    pass

                def submit(self, fn, *args):
                    submitted.append(args[0])
                    future = concurrent.futures.Future()
                    future.set_result(fn(*args))
                    return future

            # Shards submitted beyond the one being consumed: two fit in 2.5 shards,
            # and a budget below one shard still keeps one read going.
            for budget, ahead in ((int(2.5 * shard), 2), (shard // 2, 1)):
                submitted.clear()
                with (
                    self.subTest(budget=budget),
                    patch.object(
                        concurrent.futures, "ThreadPoolExecutor", InlineExecutor
                    ),
                ):
                    weights = weight_utils.cooperative_safetensors_weights_iterator(
                        paths,
                        max_workers=8,
                        rank=0,
                        world_size=1,
                        device=torch.device("cpu"),
                        broadcast=lambda tensor, src: None,
                        max_inflight_bytes=budget,
                    )
                    for name, _ in weights:
                        consumed = int(name.split(".")[1]) + 1
                        self.assertLessEqual(len(submitted), consumed + ahead)
                    self.assertEqual(submitted, paths)

    def test_cooperative_chunked_read_splits_large_shard_across_independent_fds(self):
        """Large shards are split into aligned contiguous chunks, each read through
        its own open() fd, and reassembled into byte-identical tensors."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "large.safetensors")
            tensors = {
                "a.weight": torch.randn(64, 64, dtype=torch.float32),
                "b.weight": torch.arange(3001, dtype=torch.int16),
                "c.bias": torch.randn(17, dtype=torch.bfloat16),
            }
            safetensors.torch.save_file(tensors, path)
            expected = safetensors.torch.load_file(path)

            chunk_ranges = []
            real_read_range = weight_utils._read_range_into_view

            def recording_read_range(p, view, start, end):
                chunk_ranges.append((start, end))
                return real_read_range(p, view, start, end)

            with (
                patch.object(weight_utils, "_COOPERATIVE_MIN_CHUNK_BYTES", 4096),
                patch.object(
                    weight_utils, "_read_range_into_view", recording_read_range
                ),
            ):
                got = dict(
                    weight_utils.cooperative_safetensors_weights_iterator(
                        [path],
                        max_workers=4,
                        rank=0,
                        world_size=1,
                        device=torch.device("cpu"),
                        broadcast=lambda tensor, src: None,
                    )
                )

            self.assertGreater(len(chunk_ranges), 1)
            # Chunks must partition [0, file_size) without gaps or overlap.
            file_size = os.path.getsize(path)
            sorted_ranges = sorted(chunk_ranges)
            self.assertEqual(sorted_ranges[0][0], 0)
            self.assertEqual(sorted_ranges[-1][1], file_size)
            for (_, end), (next_start, _) in zip(sorted_ranges, sorted_ranges[1:]):
                self.assertEqual(end, next_start)
            self._assert_same(got, expected)


class TestLoadPtFile(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_legacy_tar_pickle_payload_is_not_executed(self):
        marker = os.path.join(self.folder, "pwned")
        path = os.path.join(self.folder, "pytorch_model.bin")
        _write_legacy_tar_checkpoint(path, _OpenOnUnpickle(marker))
        with self.assertRaises(RuntimeError):
            _load_pt_file(path)
        self.assertFalse(os.path.exists(marker))


class TestGGUFTensors(CustomTestCase):
    def test_unquantized_gguf_tensors_preserve_values_and_logical_shape(self):
        import gguf

        for dtype, quant_type in (
            (torch.bfloat16, gguf.GGMLQuantizationType.BF16),
            (torch.float16, gguf.GGMLQuantizationType.F16),
            (torch.float32, gguf.GGMLQuantizationType.F32),
        ):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as directory:
                expected = torch.tensor([[1.5, -2.0], [0.25, 4.0]], dtype=dtype)
                data = (
                    expected.view(torch.uint8).numpy()
                    if dtype == torch.bfloat16
                    else expected.numpy()
                )
                path = os.path.join(directory, "weights.gguf")
                writer = gguf.GGUFWriter(path, "llama")
                writer.add_tensor("blk.0.ffn_down.weight", data, raw_dtype=quant_type)
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
                writer.close()
                weights = dict(
                    gguf_quant_weights_iterator(
                        path, {"blk.0.ffn_down.weight": "model.proj.weight"}
                    )
                )
                name = (
                    "model.proj.weight"
                    if dtype == torch.float32
                    else "model.proj.qweight"
                )
                torch.testing.assert_close(weights[name], expected, rtol=0, atol=0)

                from sglang.srt.layers.quantization.gguf import (
                    apply_gguf_embedding,
                    fused_mul_mat_gguf,
                )

                inputs = torch.tensor([[2.0, -1.0]], dtype=dtype)
                output = fused_mul_mat_gguf(inputs, weights[name], quant_type)
                torch.testing.assert_close(
                    output, torch.tensor([[5.0, -3.5]], dtype=dtype), rtol=0, atol=0
                )
                token_ids = torch.tensor([1, 0, 1])
                embeddings = apply_gguf_embedding(
                    token_ids, weights[name], quant_type, hidden_size=2
                )
                torch.testing.assert_close(
                    embeddings, expected[token_ids], rtol=0, atol=0
                )


if __name__ == "__main__":
    unittest.main()

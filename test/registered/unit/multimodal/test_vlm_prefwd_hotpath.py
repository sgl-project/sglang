"""Unit tests for VLM pre-forward hotpath optimizations.

Covers:
1. Skipping redundant BLAKE3 content hashing when all caches are disabled, and
   batching GPU BLAKE3 digests into a single host sync when hashing is active.
2. Fast token-id image placeholder expansion across the Qwen-VL model family
   (without re-tokenizing repeated <|image_pad|> strings or raw-byte snapshots).
3. Lock-free DMA lease recycling in StreamOrderedMmFeaturePool / CudaVmmMemoryPool
   and fast-path HF wrapper caching in exact_gpu_image_preprocess.
"""

from __future__ import annotations

import asyncio
import io
import threading
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2VLImageProcessor,
    Qwen2VLProcessor,
    Qwen2VLVideoProcessor,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)
from transformers.models.glm4v.image_processing_glm4v import Glm4vImageProcessor
from transformers.models.glm5_next.image_processing_glm5_next import (
    Glm5NextImageProcessor,
)
from transformers.models.glm46v.image_processing_glm46v import Glm46VImageProcessor

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.req_types import (
    MM_PAD_SHIFT_VALUE,
    MultimodalDataItem,
    set_mm_item_pad_values,
)
from sglang.srt.multimodal import exact_gpu_image_preprocess as exact_mod
from sglang.srt.multimodal.cache import digest as digest_mod
from sglang.srt.multimodal.cache import identity as identity_mod
from sglang.srt.multimodal.cache.identity import (
    resolve_multimodal_item_identities,
    should_skip_mm_content_hash,
)
from sglang.srt.multimodal.exact_gpu_image_preprocess import (
    with_exact_gpu_image_preprocess,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
from sglang.srt.multimodal.transport import cuda_vmm, memory_pool
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

_START = 10
_IMAGE = 11
_END = 12
_VIDEO = 13


def _make_qwen_hf_processor(processor_cls, patch_size: int):
    vocab = {
        "[UNK]": 0,
        "camera": 1,
        "left": 2,
        "right": 3,
        "front": 4,
        "describe": 5,
        "the": 6,
        "scene": 7,
        "<|vision_start|>": _START,
        "<|image_pad|>": _IMAGE,
        "<|vision_end|>": _END,
        "<|video_pad|>": _VIDEO,
    }
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        additional_special_tokens=[
            "<|vision_start|>",
            "<|image_pad|>",
            "<|vision_end|>",
            "<|video_pad|>",
        ],
    )
    image_processor = Qwen2VLImageProcessor(
        size={"shortest_edge": 256, "longest_edge": 16384},
        patch_size=patch_size,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )
    video_processor = (
        Qwen3VLVideoProcessor(patch_size=patch_size, merge_size=2)
        if processor_cls is Qwen3VLProcessor
        else Qwen2VLVideoProcessor(patch_size=patch_size, merge_size=2)
    )
    return processor_cls(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=video_processor,
    )


def _make_qwen_config(model_type: str, patch_size: int):
    return SimpleNamespace(
        model_type=model_type,
        architectures=["Qwen3_5ForConditionalGeneration"],
        vision_start_token_id=_START,
        vision_end_token_id=_END,
        image_token_id=_IMAGE,
        video_token_id=_VIDEO,
        vision_config=SimpleNamespace(
            spatial_merge_size=2,
            patch_size=patch_size,
            tokens_per_second=2,
        ),
        to_dict=lambda: {"model_type": model_type},
    )


def _jpeg_bytes(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class TestSkipAndBatchMmContentHash(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def _publish_uncached(self, **overrides):
        kwargs = dict(
            model_path="dummy",
            disable_radix_cache=True,
            mm_preprocess_cache_size_mb=0,
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_processor_worker_num=1,
            mm_io_worker_num=2,
        )
        kwargs.update(overrides)
        server_args = ServerArgs(**kwargs)
        publish(server_args, role="test")
        return server_args

    def test_should_skip_mm_content_hash_exact_conditions(self):
        # unpublished context stays conservative and hashes
        with envs.SGLANG_VLM_CACHE_SIZE_MB.override(0):
            self.assertFalse(should_skip_mm_content_hash())

        self._publish_uncached()
        with (
            envs.SGLANG_VLM_CACHE_SIZE_MB.override(0),
            envs.SGLANG_VLM_HOST_CACHE_SIZE_MB.override(0),
        ):
            self.assertTrue(should_skip_mm_content_hash())
            self.assertTrue(should_skip_mm_content_hash(preprocess_cache_enabled=False))
            self.assertFalse(should_skip_mm_content_hash(preprocess_cache_enabled=True))

            with envs.SGLANG_MM_SKIP_COMPUTE_HASH.override(False):
                self.assertFalse(should_skip_mm_content_hash())

        with (
            envs.SGLANG_VLM_CACHE_SIZE_MB.override(16),
            envs.SGLANG_VLM_HOST_CACHE_SIZE_MB.override(0),
        ):
            self.assertFalse(should_skip_mm_content_hash())

        with (
            envs.SGLANG_VLM_CACHE_SIZE_MB.override(0),
            envs.SGLANG_VLM_HOST_CACHE_SIZE_MB.override(16),
        ):
            self.assertFalse(should_skip_mm_content_hash())

        # any active cache or disaggregation mode keeps content hashing enabled
        for label, overrides in (
            ("radix_enabled", {"disable_radix_cache": False}),
            ("preprocess_cache_on", {"mm_preprocess_cache_size_mb": 64}),
            ("preprocess_cache_auto_unset", {"mm_preprocess_cache_size_mb": None}),
            ("disagg_prefill", {"disaggregation_mode": "prefill"}),
            ("disagg_decode", {"disaggregation_mode": "decode"}),
            ("kv_events", {"kv_events_config": '{"publisher":"null"}'}),
        ):
            with self.subTest(case=label):
                reset_context()
                self._publish_uncached(**overrides)
                with (
                    envs.SGLANG_VLM_CACHE_SIZE_MB.override(0),
                    envs.SGLANG_VLM_HOST_CACHE_SIZE_MB.override(0),
                ):
                    self.assertFalse(should_skip_mm_content_hash())
                    if label == "preprocess_cache_auto_unset":
                        self.assertTrue(
                            should_skip_mm_content_hash(preprocess_cache_enabled=False)
                        )

        with envs.SGLANG_MM_SKIP_COMPUTE_HASH.override(True):
            self.assertTrue(should_skip_mm_content_hash())

    def test_uncached_identities_are_unique_and_skip_hashing(self):
        self._publish_uncached()
        feature = torch.ones((4, 8), dtype=torch.float32)
        items = [
            MultimodalDataItem(modality=Modality.IMAGE, feature=feature)
            for _ in range(3)
        ]
        with (
            envs.SGLANG_VLM_CACHE_SIZE_MB.override(0),
            envs.SGLANG_VLM_HOST_CACHE_SIZE_MB.override(0),
            patch.object(
                digest_mod, "structured_digests", side_effect=AssertionError("hashed")
            ),
        ):
            set_mm_item_pad_values(items)

        identities = [item.identity for item in items]
        self.assertEqual(len(set(identities)), 3)
        for item in items:
            self.assertEqual(len(item.identity), 32)
            self.assertGreaterEqual(item.pad_value, MM_PAD_SHIFT_VALUE)
            self.assertEqual(len(item.pad_values), 4)

    def test_structured_digests_batches_gpu_leaves_into_one_kernel_call(self):
        class _FakeCudaTensor(torch.Tensor):
            @property
            def device(self):
                return torch.device("cuda:0")

        tensors = [
            torch.full((4, 4), float(i)).as_subclass(_FakeCudaTensor) for i in range(3)
        ]
        calls = []

        def fake_blake3(batch):
            calls.append(len(batch))
            return [bytes([idx + 1]) * 32 for idx in range(len(batch))]

        with patch.object(digest_mod, "get_kernel", return_value=fake_blake3):
            batched = digest_mod.structured_digests(
                [("item", i, t) for i, t in enumerate(tensors)]
            )
            single = [
                digest_mod.structured_digest(("item", i, t))
                for i, t in enumerate(tensors)
            ]

        self.assertEqual(calls[0], 3)
        self.assertEqual(calls[1:], [1, 1, 1])
        self.assertEqual(len(batched), 3)
        # single-call fake returns bytes([1])*32 for every single tensor, so check batch shape & uniqueness
        self.assertEqual(len(set(batched)), 3)
        self.assertEqual(batched[0], single[0])

    def test_resolve_identities_matches_single_item_digests_when_caching_on(self):
        self._publish_uncached(disable_radix_cache=False)
        specs = [
            {
                "feature": torch.arange(16, dtype=torch.float32) + i,
                "modality": "IMAGE",
                "input_format": "NORMAL",
                "metadata": {"image_grid_thw": torch.tensor([[1, 2, 2]])},
            }
            for i in range(3)
        ]
        batched = resolve_multimodal_item_identities(specs)
        singles = [
            identity_mod.resolve_multimodal_item_identity(**spec) for spec in specs
        ]
        self.assertEqual(batched, singles)


class TestQwenFastImageTokenExpansion(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def test_qwen_models_match_hf_processor_without_calling_hf_retokenize(self):
        images = [
            _jpeg_bytes(96, 64, (200, 30, 30)),
            _jpeg_bytes(64, 64, (30, 200, 30)),
            _jpeg_bytes(64, 96, (30, 30, 200)),
        ]
        pil_images = [Image.open(io.BytesIO(b)).convert("RGB") for b in images]
        prompt = (
            "camera front <|vision_start|><|image_pad|><|vision_end|> "
            "camera left <|vision_start|><|image_pad|><|vision_end|> "
            "camera right <|vision_start|><|image_pad|><|vision_end|> "
            "describe the scene"
        )

        for model_type, processor_cls, patch_size in (
            ("qwen2_vl", Qwen2VLProcessor, 14),
            ("qwen2_5_vl", Qwen2VLProcessor, 14),
            ("qwen3_vl", Qwen3VLProcessor, 16),
            ("qwen3_vl_moe", Qwen3VLProcessor, 16),
            ("qwen3_5", Qwen3VLProcessor, 16),
            ("qwen3_5_moe", Qwen3VLProcessor, 16),
        ):
            with self.subTest(model_type=model_type):
                reset_context()
                server_args = ServerArgs(
                    model_path="dummy",
                    disable_radix_cache=True,
                    mm_preprocess_cache_size_mb=0,
                    mm_process_config={},
                    mm_feature_transport="cpu",
                    mm_processor_worker_num=1,
                    mm_io_worker_num=2,
                )
                publish(server_args, role="test")
                hf_proc = _make_qwen_hf_processor(processor_cls, patch_size)
                ref = hf_proc(
                    text=[prompt],
                    images=pil_images,
                    return_tensors="pt",
                )
                processor = QwenVLImageProcessor(
                    _make_qwen_config(model_type, patch_size),
                    server_args,
                    hf_proc,
                    None,
                    skip_mm_pool=True,
                )
                self.addCleanup(processor.shutdown)
                self.assertTrue(processor.uses_media_artifacts_without_cache)

                with (
                    envs.SGLANG_VLM_CACHE_SIZE_MB.override(0),
                    envs.SGLANG_VLM_HOST_CACHE_SIZE_MB.override(0),
                    patch.object(
                        processor_cls,
                        "__call__",
                        side_effect=AssertionError("HF full processor called"),
                    ),
                    patch(
                        "sglang.srt.multimodal.media_artifacts.base.snapshot_media",
                        side_effect=AssertionError("snapshot_media called"),
                    ),
                    patch.object(
                        digest_mod,
                        "structured_digests",
                        side_effect=AssertionError("content hash computed"),
                    ),
                ):
                    out = asyncio.run(
                        processor.process_mm_data_async(
                            image_data=images,
                            input_text=prompt,
                            request_obj=GenerateReqInput(),
                        )
                    )
                    processor.finalize_cache_identities(out)

                    # pre-tokenized list[int] prompt also expands bit-identically
                    prompt_ids = hf_proc.tokenizer.encode(prompt)
                    out_ids = asyncio.run(
                        processor.process_mm_data_async(
                            image_data=images,
                            input_text=prompt_ids,
                            request_obj=GenerateReqInput(),
                        )
                    )
                    processor.finalize_cache_identities(out_ids)

                self.assertEqual(out.input_ids, ref["input_ids"][0].tolist())
                self.assertEqual(out_ids.input_ids, ref["input_ids"][0].tolist())
                self.assertEqual(
                    [item.offsets for item in out.mm_items],
                    [item.offsets for item in out_ids.mm_items],
                )
                self.assertEqual(len(out.mm_items), 3)
                merged_pixels = torch.cat([item.feature for item in out.mm_items])
                merged_grids = torch.cat(
                    [
                        item.model_specific_data["image_grid_thw"]
                        for item in out.mm_items
                    ]
                )
                self.assertTrue(torch.equal(merged_pixels, ref["pixel_values"]))
                self.assertTrue(torch.equal(merged_grids, ref["image_grid_thw"]))
                self.assertEqual(out.mrope_positions.shape, (3, len(out.input_ids)))
                # identities already bound on frontend with valid sentinels
                self.assertIsNotNone(out.padded_input_ids)
                for item in out.mm_items:
                    self.assertEqual(len(item.identity), 32)
                    self.assertIsNotNone(item.processor_fingerprint)

    def test_expand_image_prompt_ids_handles_edge_cases_without_crashing(self):
        server_args = ServerArgs(
            model_path="dummy",
            disable_radix_cache=True,
            mm_preprocess_cache_size_mb=0,
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_processor_worker_num=1,
            mm_io_worker_num=2,
        )
        publish(server_args, role="test")
        processor = QwenVLImageProcessor(
            _make_qwen_config("qwen3_5", 16),
            server_args,
            _make_qwen_hf_processor(Qwen3VLProcessor, 16),
            None,
            skip_mm_pool=True,
        )
        self.addCleanup(processor.shutdown)

        # extra placeholder raises ValueError (triggers fallback) instead of IndexError
        with self.assertRaisesRegex(ValueError, "prompt placeholders"):
            processor._expand_image_prompt_ids(
                [_START, _IMAGE, _END, _START, _IMAGE, _END],
                ((1, 4, 4),),
            )
        # adjacent duplicate image token without vision_start raises ValueError instead of AssertionError
        with self.assertRaisesRegex(ValueError, "prompt placeholders"):
            processor._expand_image_prompt_ids(
                [_START, _IMAGE, _IMAGE, _END],
                ((1, 4, 4), (1, 4, 4)),
            )
        # image token at index 0 without vision_start raises ValueError
        with self.assertRaisesRegex(ValueError, "prompt placeholders"):
            processor._expand_image_prompt_ids([_IMAGE, _END], ((1, 4, 4),))

    def test_radix_on_uncached_pil_skips_raw_snapshot_and_matches_jpeg_identity(self):
        server_args = ServerArgs(
            model_path="dummy",
            disable_radix_cache=False,
            mm_preprocess_cache_size_mb=0,
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_processor_worker_num=1,
            mm_io_worker_num=2,
        )
        publish(server_args, role="test")
        processor = QwenVLImageProcessor(
            _make_qwen_config("qwen3_5", 16),
            server_args,
            _make_qwen_hf_processor(Qwen3VLProcessor, 16),
            None,
            skip_mm_pool=True,
        )
        self.addCleanup(processor.shutdown)

        jpg_a = _jpeg_bytes(64, 64, (200, 30, 30))
        pil_a = Image.open(io.BytesIO(jpg_a)).convert("RGB")
        jpg_b = _jpeg_bytes(64, 64, (30, 30, 200))
        prompt = "camera <|vision_start|><|image_pad|><|vision_end|>"

        with patch(
            "sglang.srt.multimodal.media_artifacts.base.snapshot_media",
            side_effect=AssertionError("snapshot_media called"),
        ):
            out_jpg = asyncio.run(
                processor.process_mm_data_async(
                    image_data=[jpg_a],
                    input_text=prompt,
                    request_obj=GenerateReqInput(),
                )
            )
            processor.finalize_cache_identities(out_jpg)
            out_pil = asyncio.run(
                processor.process_mm_data_async(
                    image_data=[pil_a],
                    input_text=prompt,
                    request_obj=GenerateReqInput(),
                )
            )
            processor.finalize_cache_identities(out_pil)
            out_other = asyncio.run(
                processor.process_mm_data_async(
                    image_data=[jpg_b],
                    input_text=prompt,
                    request_obj=GenerateReqInput(),
                )
            )
            processor.finalize_cache_identities(out_other)

        self.assertEqual(out_jpg.mm_items[0].identity, out_pil.mm_items[0].identity)
        self.assertNotEqual(
            out_jpg.mm_items[0].identity, out_other.mm_items[0].identity
        )

    def test_in_memory_gpu_jpegs_decode_and_preprocess_on_one_worker(self):
        server_args = ServerArgs(
            model_path="dummy",
            disable_radix_cache=True,
            mm_preprocess_cache_size_mb=0,
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_processor_worker_num=1,
            mm_io_worker_num=2,
        )
        publish(server_args, role="test")
        processor = QwenVLImageProcessor(
            _make_qwen_config("qwen3_5", 16),
            server_args,
            _make_qwen_hf_processor(Qwen3VLProcessor, 16),
            None,
            skip_mm_pool=True,
        )
        self.addCleanup(processor.shutdown)

        images = [
            _jpeg_bytes(64, 64, (200, 30, 30)),
            _jpeg_bytes(64, 64, (30, 200, 30)),
        ]
        decode_threads = []
        orig_decode = processor._decode_media_without_snapshot

        def tracked_decode(source, modality):
            decode_threads.append(threading.get_ident())
            return orig_decode(source, modality)

        with (
            patch(
                "sglang.srt.multimodal.media_artifacts.base.is_jpeg_with_cuda",
                return_value=True,
            ),
            patch.object(
                processor, "_decode_media_without_snapshot", side_effect=tracked_decode
            ),
            patch.object(
                processor.io_executor,
                "submit",
                side_effect=AssertionError("io_executor fan-out used for GPU JPEGs"),
            ),
        ):
            artifacts = asyncio.run(
                processor.prepare_media_artifacts_without_cache(images)
            )

        self.assertEqual(len(artifacts), 2)
        self.assertEqual(len(set(decode_threads)), 1)


class _FakeCuda0Tensor(torch.Tensor):
    @property
    def is_cuda(self):
        return True

    @property
    def device(self):
        return torch.device("cuda:0")


def _make_stream_ordered_pool(
    *,
    memory_size: int = 4096,
    max_inflight_slices: int = 16,
    consumer_count: int = 1,
    fake_stream=None,
) -> memory_pool.StreamOrderedMmFeaturePool:
    backing = torch.zeros(memory_size, dtype=torch.uint8)
    byte_tensor = backing.as_subclass(_FakeCuda0Tensor)
    original_empty = torch.empty

    def unpinned_empty(shape, *, dtype=None, pin_memory=False):
        return original_empty(shape, dtype=dtype)

    stream = fake_stream or SimpleNamespace(synchronize=lambda: None)
    with (
        patch.object(torch.cuda, "synchronize"),
        patch.object(torch.cuda, "Stream", return_value=stream),
        patch.object(memory_pool.torch, "empty", side_effect=unpinned_empty),
        patch.object(threading.Thread, "start"),
    ):
        return memory_pool.StreamOrderedMmFeaturePool(
            byte_tensor=byte_tensor,
            base_address=backing.data_ptr(),
            memory_size=memory_size,
            recycle_interval=60.0,
            device_id=0,
            consumer_count=consumer_count,
            max_inflight_slices=max_inflight_slices,
            transport_name="CUDA IPC",
        )


class TestPoolRecycleAndExactGpuWrapper(CustomTestCase):
    def test_stream_ordered_pool_recycles_via_dma_without_holding_allocator_lock(self):
        lock_was_free_during_sync = []
        pool_ref: list[memory_pool.StreamOrderedMmFeaturePool] = []

        class _FakeStream:
            def synchronize(self):
                pool = pool_ref[0]
                acquired = pool._lock.acquire(blocking=False)
                lock_was_free_during_sync.append(acquired)
                if acquired:
                    pool._lock.release()

        pool = _make_stream_ordered_pool(
            memory_size=4096, max_inflight_slices=16, fake_stream=_FakeStream()
        )
        pool_ref.append(pool)
        lease0 = pool._allocate_locked(512)
        lease1 = pool._allocate_locked(512)
        # only lease0 has both ready and ack at its generation
        pool._control_words[lease0.slot, :] = lease0.generation
        pool._control_words[lease1.slot, 0] = lease1.generation

        with (
            patch.object(torch.cuda, "device", side_effect=lambda *_: nullcontext()),
            patch.object(torch.cuda, "stream", side_effect=lambda *_: nullcontext()),
        ):
            pool._recycle_ready_leases()

        self.assertEqual(lock_was_free_during_sync, [True])
        self.assertEqual(pool.active_lease_count, 1)
        self.assertIn(lease1.slot, pool._occupied)
        self.assertNotIn(lease0.slot, pool._occupied)

    def test_stream_ordered_pool_ignores_reused_slot_after_concurrent_release(self):
        pool_ref: list[memory_pool.StreamOrderedMmFeaturePool] = []
        lease_v1_ref: list[memory_pool.PoolLease] = []
        reused = []

        class _RacingStream:
            def synchronize(self):
                # simulate concurrent rollback + reallocation to generation 2
                pool = pool_ref[0]
                with pool._lock:
                    pool._release_locked(lease_v1_ref[0])
                    pool._merge_ranges_locked()
                    reused.append(pool._allocate_locked(512))

        pool = _make_stream_ordered_pool(
            memory_size=4096, max_inflight_slices=1, fake_stream=_RacingStream()
        )
        pool_ref.append(pool)
        lease_v1 = pool._allocate_locked(512)
        lease_v1_ref.append(lease_v1)
        pool._control_words[lease_v1.slot, :] = lease_v1.generation

        with (
            patch.object(torch.cuda, "device", side_effect=lambda *_: nullcontext()),
            patch.object(torch.cuda, "stream", side_effect=lambda *_: nullcontext()),
        ):
            pool._recycle_ready_leases()

        self.assertEqual(pool.active_lease_count, 1)
        self.assertEqual(pool._occupied[lease_v1.slot], reused[0])
        self.assertEqual(reused[0].generation, 2)

    def test_copy_tensor_reclaims_acked_slice_on_demand_and_preserves_backpressure(
        self,
    ):
        # 256 bytes control header + 512 bytes data = room for one 512-byte slice
        pool = _make_stream_ordered_pool(memory_size=768, max_inflight_slices=4)
        src = torch.arange(512, dtype=torch.uint8).as_subclass(_FakeCuda0Tensor)
        with (
            patch.object(torch.cuda, "device", side_effect=lambda *_: nullcontext()),
            patch.object(torch.cuda, "stream", side_effect=lambda *_: nullcontext()),
            patch.object(memory_pool, "stream_write_value32"),
        ):
            first, _ = pool.copy_tensor(src)
            self.assertIsNotNone(first)
            # unacked slice still enforces hard pool bound (backpressure)
            second, _ = pool.copy_tensor(src)
            self.assertIsNone(second)
            # once acknowledged, copy_tensor reclaims on demand instead of spilling
            pool._control_words[first.slot, :] = first.generation
            third, _ = pool.copy_tensor(src)
            self.assertIsNotNone(third)
            self.assertEqual(pool.active_lease_count, 1)

    def test_vmm_pool_uses_dma_host_buffer_for_small_active_chunk_sets(self):
        class _FakeCudaPool(torch.Tensor):
            @property
            def is_cuda(self):
                return True

        backing = torch.zeros(1024, dtype=torch.uint8)
        backing[:8].view(torch.int32).fill_(1)
        syncs = []
        fake_stream = SimpleNamespace(synchronize=lambda: syncs.append(1))
        fake_drv = SimpleNamespace(
            CUmemAllocationHandleType=SimpleNamespace(
                CU_MEM_HANDLE_TYPE_FABRIC=1,
                CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR=2,
            )
        )
        original_empty = torch.empty

        def unpinned_empty(shape, *, dtype=None, pin_memory=False):
            return original_empty(shape, dtype=dtype)

        def fake_allocate(self_pool, memory_size: int) -> None:
            self_pool.allocation_size = memory_size
            self_pool.memory_pool = backing.as_subclass(_FakeCudaPool)

        with (
            patch.object(cuda_vmm, "_get_cuda_driver", return_value=fake_drv),
            patch.object(cuda_vmm, "get_device_allocation_handle_type", return_value=1),
            patch.object(cuda_vmm.CudaVmmMemoryPool, "_allocate", fake_allocate),
            patch.object(torch.cuda, "Stream", return_value=fake_stream),
            patch.object(cuda_vmm.torch, "empty", side_effect=unpinned_empty),
            patch.object(threading.Thread, "start"),
        ):
            pool = cuda_vmm.CudaVmmMemoryPool(
                memory_size=1024,
                recycle_interval=60.0,
                base_gpu_id=0,
                consumer_count=2,
            )

        pool.available_chunks = []
        pool.occupied_chunks = [cuda_vmm._CudaVmmMemoryChunk(0, 1024)]

        with (
            patch.object(torch.cuda, "device", side_effect=lambda *_: nullcontext()),
            patch.object(torch.cuda, "stream", side_effect=lambda *_: nullcontext()),
            patch.object(
                torch, "stack", side_effect=AssertionError("GPU stack kernel called")
            ),
            patch.object(
                torch,
                "count_nonzero",
                side_effect=AssertionError("GPU count_nonzero kernel called"),
            ),
        ):
            pool._recycle_chunks()

        self.assertEqual(syncs, [1])
        self.assertEqual(pool.occupied_chunks, [])
        self.assertEqual(pool.available_chunks, [cuda_vmm._CudaVmmMemoryChunk(0, 1024)])

    def test_exact_gpu_wrapper_caches_lut_and_fast_path_invalidates_on_config_change(
        self,
    ):
        exact_mod._LUT_CACHE.clear()
        for cls in (
            Qwen2VLImageProcessor,
            Glm4vImageProcessor,
            Glm46VImageProcessor,
            Glm5NextImageProcessor,
        ):
            with self.subTest(cls=cls.__name__):
                shared = SimpleNamespace(image_processor=cls())
                ip = with_exact_gpu_image_preprocess(shared).image_processor
                orig_rescale = ip.rescale_and_normalize
                rescale_calls = []

                def counted_rescale(*a, **kw):
                    rescale_calls.append(1)
                    return orig_rescale(*a, **kw)

                class _FakeCudaU8(torch.Tensor):
                    @property
                    def is_cuda(self):
                        return True

                    @property
                    def device(self):
                        return torch.device("cuda:0")

                fake_images = [
                    torch.zeros((3, 64, 64), dtype=torch.uint8).as_subclass(_FakeCudaU8)
                ]
                resize_calls = []

                def fake_resize(
                    img,
                    h,
                    w,
                    *,
                    filter,
                    reference,
                    pad,
                    lut,
                    patches,
                    out,
                ):
                    resize_calls.append((h, w, filter, pad, lut is not None, patches))
                    out.zero_()
                    return out

                original_empty = torch.empty

                def cpu_empty(shape, *, dtype=None, device=None):
                    return original_empty(shape, dtype=dtype, device="cpu")

                with (
                    patch.object(
                        ip, "rescale_and_normalize", side_effect=counted_rescale
                    ),
                    patch.object(exact_mod, "get_kernel", return_value=fake_resize),
                    patch.object(exact_mod.torch, "empty", side_effect=cpu_empty),
                    patch.object(
                        cls,
                        "preprocess",
                        side_effect=AssertionError("slow HF preprocess called"),
                    ),
                ):
                    out1 = ip(fake_images, return_tensors="pt", device="cuda:0")
                    out2 = ip(fake_images, return_tensors="pt", device="cuda:0")

                self.assertEqual(len(resize_calls), 2)
                self.assertEqual(len(rescale_calls), 1)
                self.assertTrue(
                    torch.equal(out1["image_grid_thw"], out2["image_grid_thw"])
                )
                # mutating config invalidates the cached resolved kwargs
                old_cache = ip._exact_fast_cache
                ip.image_mean = (0.25, 0.25, 0.25)
                with (
                    patch.object(exact_mod, "get_kernel", return_value=fake_resize),
                    patch.object(exact_mod.torch, "empty", side_effect=cpu_empty),
                ):
                    ip(fake_images, return_tensors="pt", device="cuda:0")
                self.assertIsNot(ip._exact_fast_cache, old_cache)


if __name__ == "__main__":
    unittest.main()

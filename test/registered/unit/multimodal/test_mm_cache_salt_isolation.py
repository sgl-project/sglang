"""Unit tests for cache_salt tenant isolation across all multimodal cache layers."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import tempfile
import threading
import unittest
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.disaggregation.encoder import receiver as enc_receiver
from sglang.srt.disaggregation.encoder import runtime as enc_runtime
from sglang.srt.disaggregation.encoder import server as enc_server
from sglang.srt.entrypoints.anthropic.protocol import AnthropicMessagesRequest
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    CompletionRequest,
    ResponsesRequest,
)
from sglang.srt.managers import io_struct, mm_schedule, mm_utils
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.multimodal_cache import EmbeddingResult, MultiModalStaticCache
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.model_executor.forward_batch_info import _mm_prefill_cache_salts
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.unlimited_ocr_v2_support.document_prefetch import EarlyEmbeddings
from sglang.srt.multimodal.cache import (
    MultimodalPreprocessCache,
    build_artifact_key,
    snapshot_media,
)
from sglang.srt.multimodal.cache.identity import _canonical_json, _digest_bytes
from sglang.srt.multimodal.cache.preprocess_cache import ADMIT_ALL, ADMIT_ON_REUSE
from sglang.srt.multimodal.media_artifacts.base import (
    MediaArtifactCacheMixin,
    MediaArtifactInput,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor
from sglang.srt.multimodal.processors.kimi_k3 import KimiK3ImageProcessor
from sglang.srt.multimodal.processors.muse_spark_omni import (
    MuseSpark1xOmniMultimodalProcessor,
)
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
from sglang.srt.multimodal.token_space_mm_process._image_cache import _ImageCache
from sglang.srt.multimodal.token_space_mm_process.processor import TokenSpaceProcessor
from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
    TokenSpaceSGLangProcessor,
)
from sglang.srt.multimodal.transport import paired_shm_cache as psc
from sglang.srt.multimodal.transport.cuda_ipc import (
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
)
from sglang.srt.multimodal.transport.paired_shm_cache import (
    FIELD_FEATURE,
    ShmFeatureReceiverCache,
    ShmFeatureSenderCache,
    make_feature_cache_key,
)
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()
register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@dataclasses.dataclass(frozen=True)
class _FakeArtifact:
    content_digest: str
    artifact_key: str
    feature_hash: int
    feature: torch.Tensor

    @property
    def has_feature(self) -> bool:
        return self.feature is not None

    def cache_value(self) -> _FakeArtifact:
        return self

    def cache_size_items(self):
        return (self.feature,)


class _FakeArtifactProcessor(MediaArtifactCacheMixin):
    artifact_modality = Modality.IMAGE

    def __init__(
        self,
        *,
        max_size_bytes: int = 1 << 20,
        max_entries: int = 8192,
        admission: str = ADMIT_ALL,
        trust_mm_content_hashes: bool = False,
        on_prepare=None,
    ):
        self.processor_fingerprint = "sha256:" + "a" * 64
        self.mm_preprocess_cache = MultimodalPreprocessCache(
            max_size_bytes=max_size_bytes,
            max_entries=max_entries,
            admission=admission,
        )
        self.trust_mm_content_hashes = trust_mm_content_hashes
        self.io_executor = ThreadPoolExecutor(max_workers=4)
        self.mm_processor_executor = None
        self.gpu_image_decode = False
        self.prepare_calls: list[list[MediaArtifactInput]] = []
        self._on_prepare = on_prepare

    def close(self) -> None:
        self.io_executor.shutdown(wait=True)

    def decode_media_snapshot(self, snapshot, modality: Modality):
        return snapshot.data

    def prepare_artifact_batch(self, entries):
        self.prepare_calls.append(list(entries))
        if self._on_prepare is not None:
            self._on_prepare(entries)
        out = []
        for entry in entries:
            payload = entry.media if isinstance(entry.media, bytes) else b""
            val = float(sum(payload) % 251 + 1)
            feat = torch.full((16, 8), val, dtype=torch.float32)
            fh = int.from_bytes(
                hashlib.sha256(entry.artifact_key.encode() + payload).digest(), "big"
            )
            out.append(
                _FakeArtifact(
                    content_digest=entry.content_digest,
                    artifact_key=entry.artifact_key,
                    feature_hash=fh,
                    feature=feat,
                )
            )
        return out


class _StopAfterCapture(Exception):
    pass


def _make_item(
    *,
    identity: bytes,
    value: float,
    start: int = 0,
    tokens: int = 4,
    modality: Modality = Modality.IMAGE,
) -> MultimodalDataItem:
    item = MultimodalDataItem(
        modality=modality,
        feature=torch.full((tokens, 4), value, dtype=torch.float32),
        offsets=[(start, start + tokens - 1)],
    )
    item.set_identity(identity)
    return item


def _make_tokenized_gen_req(
    items: list[MultimodalDataItem],
    *,
    rid: str,
    cache_salt: str | None = None,
) -> io_struct.TokenizedGenerateReqInput:
    return io_struct.TokenizedGenerateReqInput(
        rid=rid,
        input_text="",
        input_ids=array("q", [1, 2, 3, 4]),
        input_embeds=None,
        mm_inputs=MultimodalProcessorOutput(mm_items=items),
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=1),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
        cache_salt=cache_salt,
        time_stats=APIServerReqTimeStats(),
    )


@contextmanager
def _shm_env(receiver: ShmFeatureReceiverCache):
    st = SimpleNamespace(
        f_frsize=4096, f_blocks=(64 << 20) >> 12, f_bavail=(64 << 20) >> 12
    )
    srv = SimpleNamespace(skip_tokenizer_init=False)
    with (
        patch.object(psc.os, "statvfs", return_value=st),
        patch.object(mm_utils, "_get_is_default_transport", return_value=False),
        patch.object(mm_utils, "get_serving", return_value=srv),
        patch.object(mm_utils, "get_mm_shm_receiver_cache", return_value=receiver),
    ):
        yield


class TestLayer1PreprocessCacheSaltIsolation(unittest.IsolatedAsyncioTestCase):
    def test_build_artifact_key_parity_and_isolation(self):
        digest = snapshot_media(b"same-image-bytes").content_digest
        kwargs = dict(
            modality="image",
            processor_fingerprint="fp-1",
            preprocess_kwargs={"detail": "high"},
        )
        unsalted = build_artifact_key(digest, **kwargs)
        expected_legacy = _digest_bytes(
            _canonical_json({"content_digest": digest, **kwargs})
        )
        # None and empty string must match the exact pre-existing unsalted digest
        self.assertEqual(unsalted, expected_legacy)
        self.assertEqual(
            unsalted, build_artifact_key(digest, **kwargs, cache_salt=None)
        )
        self.assertEqual(unsalted, build_artifact_key(digest, **kwargs, cache_salt=""))
        key_a = build_artifact_key(digest, **kwargs, cache_salt="tenant-a")
        key_b = build_artifact_key(digest, **kwargs, cache_salt="tenant-b")
        self.assertEqual(len({unsalted, key_a, key_b}), 3)

    async def test_trust_mm_content_hashes_isolated_across_tenants(self):
        proc = _FakeArtifactProcessor(admission=ADMIT_ALL, trust_mm_content_hashes=True)
        self.addCleanup(proc.close)

        secret_bytes = b"tenant-a-confidential-document"
        secret_hash = snapshot_media(secret_bytes).content_digest

        # tenant-a warms its own preprocess cache entry and gets a trusted fast-path hit
        (art_a1,) = await proc.prepare_media_artifacts(
            [secret_bytes], content_hashes=[secret_hash], cache_salt="tenant-a"
        )
        self.assertEqual(len(proc.prepare_calls), 1)
        with patch(
            "sglang.srt.multimodal.media_io.get_image_bytes",
            side_effect=AssertionError("trusted hit for same tenant must skip fetch"),
        ):
            (art_a2,) = await proc.prepare_media_artifacts(
                ["https://never-fetched.invalid/secret.png"],
                content_hashes=[secret_hash],
                cache_salt="tenant-a",
            )
        self.assertIs(art_a2, art_a1)
        self.assertEqual(len(proc.prepare_calls), 1)

        # other tenants and unsalted callers cannot probe tenant-a's trusted entry
        for other_salt in ("tenant-b", None):
            with self.subTest(other_salt=other_salt):
                with self.assertRaisesRegex(ValueError, "content hash mismatch"):
                    await proc.prepare_media_artifacts(
                        [b"attacker-forged-bytes"],
                        content_hashes=[secret_hash],
                        cache_salt=other_salt,
                    )
                with patch(
                    "sglang.srt.multimodal.media_io.get_image_bytes",
                    side_effect=ValueError("network fetch attempted"),
                ):
                    with self.assertRaisesRegex(ValueError, "network fetch attempted"):
                        await proc.prepare_media_artifacts(
                            ["https://never-fetched.invalid/secret.png"],
                            content_hashes=[secret_hash],
                            cache_salt=other_salt,
                        )

        (art_b,) = await proc.prepare_media_artifacts(
            [secret_bytes], content_hashes=[secret_hash], cache_salt="tenant-b"
        )
        self.assertEqual(len(proc.prepare_calls), 2)
        self.assertNotEqual(art_b.artifact_key, art_a1.artifact_key)

    async def test_singleflight_and_reuse_admission_isolated_by_cache_salt(self):
        entered_a = threading.Event()
        release_a = threading.Event()
        calls_by_salt_key: list[str] = []

        def on_prepare(entries):
            calls_by_salt_key.extend(entry.artifact_key for entry in entries)
            if len(calls_by_salt_key) == 1:
                entered_a.set()
                release_a.wait(timeout=5.0)

        proc = _FakeArtifactProcessor(admission=ADMIT_ON_REUSE, on_prepare=on_prepare)
        self.addCleanup(proc.close)
        payload = b"shared-inflight-image"

        # concurrent miss for tenant-b must not join tenant-a's in-flight computation
        task_a = asyncio.create_task(
            proc.prepare_media_artifacts([payload], cache_salt="tenant-a")
        )
        await asyncio.to_thread(entered_a.wait, 5.0)
        task_b = asyncio.create_task(
            proc.prepare_media_artifacts([payload], cache_salt="tenant-b")
        )
        (art_b,) = await asyncio.wait_for(task_b, timeout=5.0)
        release_a.set()
        (art_a,) = await asyncio.wait_for(task_a, timeout=5.0)

        self.assertEqual(proc.mm_preprocess_cache.singleflight_joins, 0)
        self.assertNotEqual(art_a.artifact_key, art_b.artifact_key)
        self.assertEqual(len(proc.mm_preprocess_cache), 0)

        # second sight by tenant-a admits; third sight hits
        (art_a2,) = await proc.prepare_media_artifacts([payload], cache_salt="tenant-a")
        self.assertEqual(len(proc.mm_preprocess_cache), 1)
        self.assertEqual(art_a2.artifact_key, art_a.artifact_key)
        hits_before = proc.mm_preprocess_cache.hits
        await proc.prepare_media_artifacts([payload], cache_salt="tenant-a")
        self.assertEqual(proc.mm_preprocess_cache.hits, hits_before + 1)

    async def test_token_space_image_key_and_cache_isolation(self):
        store = MultimodalPreprocessCache(max_size_bytes=1 << 20, admission=ADMIT_ALL)
        img_cache = _ImageCache(store)
        self.addCleanup(img_cache.shutdown)

        fake_ts = SimpleNamespace(
            _image_fingerprint="sha256:" + "b" * 64,
            strategy=SimpleNamespace(image_config={}, discard_alpha_channel=True),
            image_processor_backend="auto",
            _pixel_values_dtype=torch.bfloat16,
            apply_exif_orientation=True,
            smart_rgb_conversion=False,
        )
        snap = snapshot_media(b"token-space-image")
        req_opts = {"image_device": "cpu"}
        key_none = TokenSpaceProcessor._image_key(
            fake_ts, snap, {}, req_opts, False, cache_salt=None
        )
        key_empty = TokenSpaceProcessor._image_key(
            fake_ts, snap, {}, req_opts, False, cache_salt=""
        )
        key_a = TokenSpaceProcessor._image_key(
            fake_ts, snap, {}, req_opts, False, cache_salt="tenant-a"
        )
        key_b = TokenSpaceProcessor._image_key(
            fake_ts, snap, {}, req_opts, False, cache_salt="tenant-b"
        )
        self.assertEqual(key_none, key_empty)
        self.assertEqual(len({key_none, key_a, key_b}), 3)

        feat_a = {"pixel_values": torch.full((2, 4), 7.0)}
        flight_a, owner_a, hit_a = img_cache.lookup(key_a)
        self.assertTrue(owner_a)
        self.assertIsNone(hit_a)
        img_cache.publish(flight_a, feat_a, concatenated=False)

        flight_b, owner_b, hit_b = img_cache.lookup(key_b)
        self.assertTrue(owner_b)
        self.assertIsNone(hit_b)
        img_cache.finish(flight_b, {"pixel_values": torch.full((2, 4), 9.0)})

        flight_a2, owner_a2, hit_a2 = img_cache.lookup(key_a)
        self.assertFalse(owner_a2)
        self.assertIsNone(flight_a2)
        self.assertTrue(torch.equal(hit_a2["pixel_values"], feat_a["pixel_values"]))


class TestLayer2PairedShmCacheSaltIsolation(unittest.TestCase):
    def test_make_feature_cache_key_injectivity_and_unsalted_parity(self):
        ident = (12345).to_bytes(32, "big")
        k_none = make_feature_cache_key(ident, FIELD_FEATURE, (4, 8), torch.float32)
        k_empty = make_feature_cache_key(
            ident, FIELD_FEATURE, (4, 8), torch.float32, cache_salt=""
        )
        self.assertEqual(k_none, k_empty)
        self.assertTrue(k_none.endswith(b"torch.float32"))

        salts = [None, "tenant-a", "tenant-b", "a\x00b", "a\x00b\x00", "\x00"]
        keys = [
            make_feature_cache_key(
                ident, FIELD_FEATURE, (4, 8), torch.float32, cache_salt=s
            )
            for s in salts
        ]
        self.assertEqual(len(set(keys)), len(salts))

        # huge 128 KiB salt must bind a fixed 32-byte digest rather than copying raw bytes
        huge_salt = "x" * (128 * 1024)
        k_huge = make_feature_cache_key(
            ident, FIELD_FEATURE, (4, 8), torch.float32, cache_salt=huge_salt
        )
        self.assertEqual(len(k_huge), len(k_none) + 33)
        scoped_huge = mm_schedule._scoped_mm_cache_key(ident, huge_salt)
        self.assertIsInstance(scoped_huge, tuple)
        self.assertEqual(len(scoped_huge[0]), 32)
        self.assertEqual(scoped_huge[1], ident)

    def test_paired_shm_sender_and_receiver_isolate_tenants(self):
        with tempfile.TemporaryDirectory(prefix="sgl_mm_salt_shm_") as shm_dir:
            rc = ShmFeatureReceiverCache(
                max_bytes=8 << 20, max_entries=64, shm_dir=shm_dir, async_remove=False
            )
            self.addCleanup(rc.clear)
            with _shm_env(rc):
                sender = ShmFeatureSenderCache(
                    max_budget_bytes=8 << 20,
                    max_entries=64,
                    min_tensor_bytes=16,
                    admission=ADMIT_ALL,
                    shm_dir=shm_dir,
                    async_remove=False,
                )
                self.addCleanup(sender.shutdown)

                shared_ident = (999).to_bytes(32, "big")
                t_a = torch.full((16, 16), 11.0, dtype=torch.float32)
                t_b = torch.full((16, 16), 22.0, dtype=torch.float32)
                t_none = torch.full((16, 16), 33.0, dtype=torch.float32)

                def roundtrip(tensor: torch.Tensor, salt: str | None, rid: str):
                    item = MultimodalDataItem(
                        modality=Modality.IMAGE, feature=tensor.clone()
                    )
                    item.set_identity(shared_ident)
                    req = _make_tokenized_gen_req([item], rid=rid, cache_salt=salt)
                    leases = []
                    mm_utils.wrap_cached_shm_features(
                        req, shm_cache_sender=sender, shm_cache_leases=leases
                    )
                    ref = req.mm_inputs.mm_items[0].feature
                    self.assertIsInstance(ref, psc.CachedShmFeatureRef)
                    mm_utils.unwrap_shm_features(req)
                    resolved = req.mm_inputs.mm_items[0].feature.clone()
                    for lease in leases:
                        lease.release()
                    return ref, resolved

                ref_a1, out_a1 = roundtrip(t_a, "tenant-a", "r-a1")
                ref_b1, out_b1 = roundtrip(t_b, "tenant-b", "r-b1")
                ref_n1, out_n1 = roundtrip(t_none, None, "r-n1")

                self.assertEqual(
                    len({ref_a1.cache_key, ref_b1.cache_key, ref_n1.cache_key}), 3
                )
                self.assertEqual(
                    len({ref_a1.shm_name, ref_b1.shm_name, ref_n1.shm_name}), 3
                )
                self.assertTrue(torch.equal(out_a1, t_a))
                self.assertTrue(torch.equal(out_b1, t_b))
                self.assertTrue(torch.equal(out_n1, t_none))
                self.assertEqual((sender.promotions, sender.hits), (3, 0))

                ref_a2, out_a2 = roundtrip(t_a, "tenant-a", "r-a2")
                self.assertEqual(ref_a2.cache_key, ref_a1.cache_key)
                self.assertEqual(ref_a2.shm_name, ref_a1.shm_name)
                self.assertTrue(torch.equal(out_a2, t_a))
                self.assertEqual((sender.promotions, sender.hits, rc.hits), (3, 1, 1))

                # byte-only planning skips key construction & salt hashing; enabled wrap hashes salt once
                items4 = []
                for idx in range(4):
                    it = MultimodalDataItem(
                        modality=Modality.IMAGE,
                        feature=torch.full(
                            (16, 16), float(idx + 1), dtype=torch.float32
                        ),
                    )
                    it.set_identity((500 + idx).to_bytes(32, "big"))
                    items4.append(it)
                req4 = _make_tokenized_gen_req(
                    items4, rid="r-plan", cache_salt="tenant-a"
                )
                expected_bytes = 4 * 16 * 16 * 4
                disabled_sender = SimpleNamespace(enabled=False)
                with (
                    patch.object(
                        mm_utils,
                        "hash_feature_cache_salt",
                        wraps=psc.hash_feature_cache_salt,
                    ) as mock_hash,
                    patch.object(
                        mm_utils,
                        "make_feature_cache_key",
                        wraps=psc.make_feature_cache_key,
                    ) as mock_key,
                ):
                    self.assertEqual(
                        mm_utils.plan_shm_feature_bytes(req4, shm_cache_sender=None),
                        expected_bytes,
                    )
                    self.assertEqual(
                        mm_utils.plan_shm_feature_bytes(
                            req4, shm_cache_sender=disabled_sender
                        ),
                        expected_bytes,
                    )
                    self.assertEqual(
                        (mock_hash.call_count, mock_key.call_count), (0, 0)
                    )

                    leases4 = []
                    mm_utils.wrap_cached_shm_features(
                        req4,
                        shm_cache_sender=sender,
                        shm_cache_leases=leases4,
                        allow_promote=True,
                    )
                    for lease in leases4:
                        lease.release()
                    # admission + 4 feature wraps must hash the request salt once total
                    self.assertEqual(mock_hash.call_count, 1)


class TestLayers3And4ViTEmbeddingAndBatchDedupIsolation(unittest.TestCase):
    def setUp(self):
        mm_schedule.init_mm_embedding_cache(1 << 20)
        self.addCleanup(mm_schedule.clear_mm_embedding_cache)

    def test_vit_embedding_cache_isolated_across_all_schedule_paths(self):
        ident = (42).to_bytes(32, "big")

        def make_encoder():
            calls: list[list[float]] = []

            def encode(items):
                calls.append([float(it.feature[0, 0].item()) for it in items])
                return [it.feature.clone() for it in items]

            return encode, calls

        # 1. per-image batched path (_batch_encode_per_image_misses)
        encode, calls = make_encoder()
        for salt, val, expected_calls in (
            ("tenant-a", 10.0, 1),
            ("tenant-b", 20.0, 2),
            (None, 30.0, 3),
            ("tenant-a", 999.0, 3),
            ("tenant-b", 888.0, 3),
            (None, 777.0, 3),
        ):
            req = mm_schedule.PerImageRequestInfo(
                req_idx=0,
                items=[_make_item(identity=ident, value=val, start=0, tokens=4)],
                items_offset=[(0, 3)],
                extend_prefix_len=0,
                extend_seq_len=4,
                owner=f"req-{salt}-{val}",
                cache_salt=salt,
            )
            embs = mm_schedule._batch_encode_per_image_misses(
                encode, [req], torch.device("cpu")
            )
            chunks = mm_schedule._assemble_per_image_chunk(req, embs)
            self.assertEqual(len(calls), expected_calls)
            expected_val = {"tenant-a": 10.0, "tenant-b": 20.0, None: 30.0}[salt]
            self.assertTrue(torch.equal(chunks[0], torch.full((4, 4), expected_val)))
        # unsalted key in embedding_cache remains raw bytes (bit-identical to main)
        self.assertIsNotNone(mm_schedule.embedding_cache.get_single(ident))

        # 2. per-item and full/multi-span paths isolate cache entries per salt
        ids = torch.zeros(4, dtype=torch.long)
        for path_name, call_fn in (
            (
                "by_item",
                lambda enc, val, salt: mm_schedule._get_chunked_embedding_by_item(
                    enc,
                    [_make_item(identity=ident, value=val)],
                    0,
                    4,
                    torch.device("cpu"),
                    cache_salt=salt,
                )[0],
            ),
            (
                "full",
                lambda enc, val, salt: mm_schedule._get_chunked_embedding_full(
                    enc,
                    [_make_item(identity=ident, value=val)],
                    [(0, 3)],
                    0,
                    4,
                    ids,
                    torch.device("cpu"),
                    cache_salt=salt,
                )[0],
            ),
        ):
            with self.subTest(path=path_name):
                mm_schedule.init_mm_embedding_cache(1 << 20)
                enc, path_calls = make_encoder()
                out_a = call_fn(enc, 11.0, "tenant-a")
                out_b = call_fn(enc, 22.0, "tenant-b")
                out_a_hit = call_fn(enc, 99.0, "tenant-a")
                self.assertEqual(len(path_calls), 2)
                self.assertTrue(torch.equal(out_a, torch.full((4, 4), 11.0)))
                self.assertTrue(torch.equal(out_b, torch.full((4, 4), 22.0)))
                self.assertTrue(torch.equal(out_a_hit, torch.full((4, 4), 11.0)))

    def test_same_batch_vit_dedup_isolates_distinct_tenants_and_dedups_same_tenant(
        self,
    ):
        ident = (77).to_bytes(32, "big")
        encoded_values: list[float] = []

        def encode(items):
            encoded_values.extend(float(it.feature[0, 0].item()) for it in items)
            return [it.feature.clone() for it in items]

        reqs = [
            mm_schedule.PerImageRequestInfo(
                req_idx=idx,
                items=[_make_item(identity=ident, value=val)],
                items_offset=[(0, 3)],
                extend_prefix_len=0,
                extend_seq_len=4,
                owner=owner,
                cache_salt=salt,
            )
            for idx, (owner, salt, val) in enumerate(
                [
                    ("a-1", "tenant-a", 111.0),
                    ("b-1", "tenant-b", 222.0),
                    ("none-1", None, 333.0),
                    ("a-2", "tenant-a", 999.0),
                ]
            )
        ]
        embs = mm_schedule._batch_encode_per_image_misses(
            encode, reqs, torch.device("cpu")
        )
        self.assertEqual(encoded_values, [111.0, 222.0, 333.0])

        out = [mm_schedule._assemble_per_image_chunk(r, embs)[0] for r in reqs]
        for tensor, expected in zip(out, (111.0, 222.0, 333.0, 111.0)):
            self.assertTrue(torch.equal(tensor, torch.full((4, 4), expected)))

    def test_16_image_prefill_hashes_cache_salt_once_across_lookup_and_assembly(self):
        items = [
            _make_item(
                identity=(1000 + i).to_bytes(32, "big"),
                value=float(i + 1),
                start=4 * i,
                tokens=4,
            )
            for i in range(16)
        ]
        offsets = [it.offsets[0] for it in items]
        input_ids = torch.zeros(64, dtype=torch.long)

        def encode(batch_items):
            return [it.feature.clone() for it in batch_items]

        # cold pass + warm pass (16 images x lookup & assembly) each hash salt once total
        for pass_idx in range(2):
            with patch.object(
                mm_schedule, "structured_digest", wraps=mm_schedule.structured_digest
            ) as mock_digest:
                emb, _ = mm_schedule._get_chunked_prefill_embedding(
                    data_embedding_func=encode,
                    embedding_items=items,
                    items_size=[0, 16],
                    prefix_length=[0],
                    extend_length=[64],
                    items_offset_list=[offsets],
                    input_ids=input_ids,
                    owner_rids=["r-16"],
                    cache_salts=["tenant-16"],
                )
                self.assertEqual(emb.shape, (64, 4))
                self.assertEqual(mock_digest.call_count, 1, msg=f"pass={pass_idx}")

        # unsalted 16-image prefill never hashes at all
        with patch.object(
            mm_schedule, "structured_digest", wraps=mm_schedule.structured_digest
        ) as mock_digest:
            mm_schedule._get_chunked_prefill_embedding(
                data_embedding_func=encode,
                embedding_items=items,
                items_size=[0, 16],
                prefix_length=[0],
                extend_length=[64],
                items_offset_list=[offsets],
                input_ids=input_ids,
                owner_rids=["r-16-u"],
                cache_salts=[None],
            )
            self.assertEqual(mock_digest.call_count, 0)

    def test_early_embeddings_prefetch_isolated_by_cache_salt(self):
        ident = (88).to_bytes(32, "big")
        early = EarlyEmbeddings(
            encode=lambda items: [it.feature.clone() for it in items]
        )
        key_a = mm_schedule._scoped_mm_cache_key(ident, "tenant-a")
        key_b = mm_schedule._scoped_mm_cache_key(ident, "tenant-b")
        early._by_key[key_a] = torch.full((4, 4), 12.0)
        early._owned["rid-a"] = {key_a}

        self.assertIsNotNone(early.prefetched(key_a, 4))
        self.assertIsNone(early.prefetched(key_b, 4))
        self.assertIsNone(early.prefetched(ident, 4))
        self.assertTrue(early.holds_for("rid-a", key_a))
        self.assertFalse(early.holds_for("rid-a", key_b))

    def test_user_cache_salt_preserved_across_mm_namespace_rebinding(self):
        img1 = _make_item(
            identity=(1).to_bytes(32, "big"), value=1.0, start=4, tokens=2
        )
        img2 = _make_item(
            identity=(2).to_bytes(32, "big"), value=2.0, start=10, tokens=2
        )

        def make_req(items, salt, page_size=0, total_len=16):
            ids = array("q", [11]) * total_len
            for it in items:
                s, e = it.offsets[0]
                ids[s : e + 1] = array("q", it.padding_sequence(e - s + 1))
            req = Req("r", None, ids, SamplingParams(), cache_salt=salt)
            req.extend_image_inputs(
                MultimodalInputs(mm_items=items), cache_page_size=page_size
            )
            return req

        # short spans trigger sglang-mm-v1 namespace rebinding per turn; _user_cache_salt stays invariant
        r1 = make_req([img1], "tenant-a")
        r2 = make_req([img1, img2], "tenant-a")
        self.assertTrue(r1.cache_salt.startswith("sglang-mm-v1:"))
        self.assertNotEqual(r1.cache_salt, r2.cache_salt)
        self.assertEqual(
            (r1._user_cache_salt, r2._user_cache_salt), ("tenant-a", "tenant-a")
        )

        big_img = _make_item(
            identity=(3).to_bytes(32, "big"), value=3.0, start=16, tokens=16
        )
        r_unsalted = make_req([big_img], None, page_size=16, total_len=48)
        self.assertTrue(r_unsalted.cache_salt.startswith("sglang-mm-page-v1:pages:"))
        self.assertIsNone(r_unsalted._user_cache_salt)


class TestHitRateParityAndMemoryBounds(unittest.IsolatedAsyncioTestCase):
    async def test_multiturn_cua_100pct_reuse_within_tenant_and_0pct_cross_tenant(self):
        proc = _FakeArtifactProcessor(admission=ADMIT_ON_REUSE)
        self.addCleanup(proc.close)
        mm_schedule.init_mm_embedding_cache(1 << 20)
        self.addCleanup(mm_schedule.clear_mm_embedding_cache)

        tmpdir = tempfile.TemporaryDirectory(prefix="sgl_cua_parity_")
        self.addCleanup(tmpdir.cleanup)
        rc = ShmFeatureReceiverCache(
            max_bytes=8 << 20, max_entries=64, shm_dir=tmpdir.name, async_remove=False
        )
        self.addCleanup(rc.clear)

        with _shm_env(rc):
            sender = ShmFeatureSenderCache(
                max_budget_bytes=8 << 20,
                max_entries=64,
                min_tensor_bytes=16,
                admission=ADMIT_ON_REUSE,
                shm_dir=tmpdir.name,
                async_remove=False,
            )
            self.addCleanup(sender.shutdown)

            vit_calls = 0

            def vit_encode(items):
                nonlocal vit_calls
                vit_calls += len(items)
                return [it.feature.clone() for it in items]

            allocator = TokenToKVPoolAllocator(
                size=512,
                dtype=torch.float16,
                device="cpu",
                kvcache=None,
                need_sort=False,
            )
            radix_cache = RadixCache.create_simulated(
                page_size=16, mock_allocator=allocator
            )
            img1, img2, img3 = b"cua-step-1", b"cua-step-2", b"cua-step-3"

            async def run_turn(images: list[bytes], salt: str, rid: str):
                artifacts = await proc.prepare_media_artifacts(images, cache_salt=salt)
                items = []
                ids = array("q", [11]) * (16 + 32 * len(images))
                for idx, art in enumerate(artifacts):
                    start = 16 + 32 * idx
                    item = MultimodalDataItem(
                        modality=Modality.IMAGE,
                        feature=art.feature.clone(),
                        offsets=[(start, start + 15)],
                    )
                    item.set_identity(art.feature_hash.to_bytes(32, "big"))
                    ids[start : start + 16] = array("q", item.padding_sequence(16))
                    items.append(item)

                tok_req = _make_tokenized_gen_req(items, rid=rid, cache_salt=salt)
                leases = []
                mm_utils.wrap_cached_shm_features(
                    tok_req, shm_cache_sender=sender, shm_cache_leases=leases
                )
                mm_utils.unwrap_shm_features(tok_req)
                for lease in leases:
                    lease.release()

                req = Req(rid, None, ids, SamplingParams(), cache_salt=salt)
                req.extend_image_inputs(
                    MultimodalInputs(mm_items=tok_req.mm_inputs.mm_items),
                    cache_page_size=16,
                )
                kv_hit = match_kv_cache(req, radix_cache).device_prefix_len
                key = RadixKey.from_req(req, req.origin_input_ids)
                radix_cache.insert(
                    InsertParams(key=key, value=allocator.alloc(len(key)))
                )

                req_info = mm_schedule.PerImageRequestInfo(
                    req_idx=0,
                    items=tok_req.mm_inputs.mm_items,
                    items_offset=[it.offsets[0] for it in tok_req.mm_inputs.mm_items],
                    extend_prefix_len=0,
                    extend_seq_len=len(ids),
                    owner=rid,
                    cache_salt=req._user_cache_salt,
                )
                mm_schedule._batch_encode_per_image_misses(
                    vit_encode, [req_info], torch.device("cpu")
                )
                return kv_hit

            self.assertEqual(await run_turn([img1], "tenant-a", "a-t1"), 0)
            self.assertEqual(vit_calls, 1)

            self.assertEqual(await run_turn([img1, img2], "tenant-a", "a-t2"), 48)
            self.assertEqual(vit_calls, 2)

            pp_before, shm_before = proc.mm_preprocess_cache.hits, sender.hits
            self.assertEqual(await run_turn([img1, img2, img3], "tenant-a", "a-t3"), 80)
            self.assertEqual(vit_calls, 3)
            self.assertEqual(proc.mm_preprocess_cache.hits - pp_before, 2)
            self.assertEqual(sender.hits - shm_before, 2)

            # tenant-b gets 0% cross-tenant hits across all 4 layers + RadixTree
            pp_b, shm_b, vit_b = proc.mm_preprocess_cache.hits, sender.hits, vit_calls
            self.assertEqual(await run_turn([img1, img2, img3], "tenant-b", "b-t1"), 0)
            self.assertEqual(proc.mm_preprocess_cache.hits, pp_b)
            self.assertEqual(sender.hits, shm_b)
            self.assertEqual(vit_calls - vit_b, 3)

    async def test_lru_memory_strictly_bounded_under_1000_distinct_cache_salts(self):
        # 1. preprocess cache global LRU cap
        pp_cap_bytes, pp_cap_entries = 32 * 1024, 16
        proc = _FakeArtifactProcessor(
            max_size_bytes=pp_cap_bytes,
            max_entries=pp_cap_entries,
            admission=ADMIT_ALL,
        )
        self.addCleanup(proc.close)
        digest = snapshot_media(b"bounded-lru-image").content_digest
        for i in range(1000):
            key = build_artifact_key(
                digest,
                modality="image",
                processor_fingerprint=proc.processor_fingerprint,
                cache_salt=f"tenant-{i}",
            )
            proc.mm_preprocess_cache.put(key, torch.zeros(256, dtype=torch.float32))
            proc.mm_preprocess_cache.note_seen(key)
        self.assertLessEqual(proc.mm_preprocess_cache.current_size_bytes, pp_cap_bytes)
        self.assertLessEqual(len(proc.mm_preprocess_cache), pp_cap_entries)
        self.assertLessEqual(len(proc.mm_preprocess_cache._seen), pp_cap_entries)

        # 2. ViT embedding cache global LRU cap
        vit_cap_bytes = 8 * 1024
        emb_cache = MultiModalStaticCache(max_size=vit_cap_bytes)
        ident = (1).to_bytes(32, "big")
        for i in range(1000):
            emb_cache.set(
                mm_schedule._scoped_mm_cache_key(ident, f"tenant-{i}"),
                EmbeddingResult(embedding=torch.zeros(64, 4, dtype=torch.float32)),
            )
        self.assertLessEqual(emb_cache.current_size, vit_cap_bytes)

        # 3. paired SHM sender & receiver global LRU caps
        with tempfile.TemporaryDirectory(prefix="sgl_shm_bound_") as shm_dir:
            rc = ShmFeatureReceiverCache(
                max_bytes=16 * 1024, max_entries=12, shm_dir=shm_dir, async_remove=False
            )
            with _shm_env(rc):
                sender = ShmFeatureSenderCache(
                    max_budget_bytes=16 * 1024,
                    max_entries=12,
                    min_tensor_bytes=16,
                    admission=ADMIT_ALL,
                    shm_dir=shm_dir,
                    async_remove=False,
                )
                try:
                    t = torch.zeros((16, 16), dtype=torch.float32)
                    for i in range(200):
                        k = make_feature_cache_key(
                            ident,
                            FIELD_FEATURE,
                            t.shape,
                            t.dtype,
                            cache_salt=f"tenant-{i}",
                        )
                        leases = []
                        ref = sender.try_wrap_tensor(
                            cache_key=k,
                            tensor=t,
                            precomputed_hash=None,
                            admit_new=True,
                            leases=leases,
                        )
                        self.assertIsNotNone(ref)
                        rc.resolve(ref)
                        for lease in leases:
                            lease.release()
                    self.assertLessEqual(sender._live_bytes, 16 * 1024)
                    self.assertLessEqual(len(sender._entries), 12)
                    self.assertLessEqual(len(sender._seen), sender._max_seen)
                    self.assertLessEqual(rc._current_bytes, 16 * 1024)
                    self.assertLessEqual(len(rc._entries), 12)
                finally:
                    rc.clear()
                    sender.shutdown()


class TestEntrypointAndEPDCacheSaltPropagation(unittest.IsolatedAsyncioTestCase):
    def test_entrypoint_protocols_and_embed_mm_inputs_preserve_cache_salt(self):
        single = io_struct.GenerateReqInput(text="hi", cache_salt="tenant-a")
        single.normalize_batch_and_arguments()
        self.assertEqual(single.cache_salt, "tenant-a")

        empty = io_struct.GenerateReqInput(text="hi", cache_salt="")
        empty.normalize_batch_and_arguments()
        self.assertIsNone(empty.cache_salt)

        batch = io_struct.GenerateReqInput(
            text=["p1", "p2"],
            cache_salt=["tenant-a", "tenant-b"],
            sampling_params={"n": 2},
        )
        batch.normalize_batch_and_arguments()
        self.assertEqual(
            [batch[i].cache_salt for i in range(4)],
            ["tenant-a", "tenant-b", "tenant-a", "tenant-b"],
        )

        self.assertEqual(
            ChatCompletionRequest(
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                cache_salt="t-c",
            ).cache_salt,
            "t-c",
        )
        self.assertEqual(
            CompletionRequest(model="m", prompt="hi", cache_salt="t-p").cache_salt,
            "t-p",
        )
        self.assertEqual(
            ResponsesRequest(model="m", input="hi", cache_salt="t-r").cache_salt, "t-r"
        )
        self.assertEqual(
            AnthropicMessagesRequest(
                model="m",
                max_tokens=16,
                messages=[{"role": "user", "content": "hi"}],
                cache_salt="t-a",
            ).cache_salt,
            "t-a",
        )

        # _mm_prefill_cache_salts exits before scanning multimodal_inputs/reqs when num_prefill_rows() == 0
        class _PoisonReq:
            @property
            def _user_cache_salt(self):
                raise AssertionError(
                    "decode/draft-extend/text-only batches must not read cache_salt"
                )

        class _PoisonMMInputs:
            def __bool__(self):
                return True

            def __iter__(self):
                raise AssertionError(
                    "batches with num_prefill_rows() == 0 must not scan multimodal_inputs"
                )

        for mode in (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DRAFT_EXTEND_V2,
        ):
            with self.subTest(mode=mode):
                batch = ScheduleBatch(
                    reqs=[_PoisonReq()],
                    forward_mode=mode,
                    multimodal_inputs=_PoisonMMInputs(),
                )
                self.assertEqual(batch.num_prefill_rows(), 0)
                self.assertIsNone(_mm_prefill_cache_salts(batch))

        for mode, mm_inputs in (
            (ForwardMode.EXTEND, None),
            (ForwardMode.EXTEND, [None]),
            (ForwardMode.MIXED, None),
            (ForwardMode.MIXED, [None]),
        ):
            with self.subTest(mode=mode, mm_inputs=mm_inputs):
                batch = ScheduleBatch(
                    reqs=[_PoisonReq()],
                    forward_mode=mode,
                    multimodal_inputs=mm_inputs,
                )
                self.assertIsNone(_mm_prefill_cache_salts(batch))

        mm_batch = ScheduleBatch(
            reqs=[
                SimpleNamespace(_user_cache_salt="tenant-a"),
                SimpleNamespace(_user_cache_salt=None),
            ],
            forward_mode=ForwardMode.EXTEND,
            multimodal_inputs=[MultimodalInputs(mm_items=[]), None],
        )
        self.assertEqual(_mm_prefill_cache_salts(mm_batch), ["tenant-a", None])
        ident = (101).to_bytes(32, "big")
        mm_schedule.init_mm_embedding_cache(1 << 20)
        self.addCleanup(mm_schedule.clear_mm_embedding_cache)
        encoded = []
        item_a = _make_item(identity=ident, value=5.0, start=0, tokens=4)
        item_b = _make_item(identity=ident, value=9.0, start=0, tokens=4)
        model = SimpleNamespace(
            get_image_feature=lambda items: (
                encoded.extend(float(it.feature[0, 0].item()) for it in items)
                or [it.feature.clone() for it in items]
            )
        )
        out, _ = mm_utils.embed_mm_inputs(
            mm_inputs_list=[
                MultimodalInputs(mm_items=[item_a], im_token_id=1),
                MultimodalInputs(mm_items=[item_b], im_token_id=1),
            ],
            extend_prefix_lens=[0, 0],
            extend_seq_lens=[4, 4],
            input_ids=torch.cat(
                [
                    torch.tensor(item_a.padding_sequence(4), dtype=torch.long),
                    torch.tensor(item_b.padding_sequence(4), dtype=torch.long),
                ]
            ),
            input_embedding=torch.nn.Embedding(16, 4),
            multimodal_model=model,
            owner_rids=["ra", "rb"],
            cache_salts=["tenant-a", "tenant-b"],
        )
        self.assertEqual(encoded, [5.0, 9.0])
        self.assertTrue(torch.equal(out[:4], torch.full((4, 4), 5.0)))
        self.assertTrue(torch.equal(out[4:], torch.full((4, 4), 9.0)))

    async def test_epd_encoder_validates_and_scopes_global_and_prefix_caches(self):
        base_req = {
            "req_id": "r1",
            "modality": "IMAGE",
            "mm_items": ["http://example.com/a.png"],
            "num_parts": 1,
            "part_idx": 0,
        }
        self.assertIsNone(enc_runtime.validate_encode_request(base_req))
        self.assertIsNone(
            enc_runtime.validate_encode_request({**base_req, "cache_salt": "tenant-a"})
        )
        self.assertIsNotNone(
            enc_runtime.validate_encode_request({**base_req, "cache_salt": 123})
        )

        # MMReceiverHTTP.encode includes cache_salt when set and omits when None
        captured_payloads = []

        class _FakeSession:
            status = 200

            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def post(self, url, json=None):
                captured_payloads.append(json)
                return self

        fake_recv = SimpleNamespace(
            encode_urls=["http://127.0.0.1:9999"],
            host="127.0.0.1",
            _assign_items_by_modality=lambda items, n: {Modality.IMAGE: [len(items)]},
        )
        mm_data = [{"url": "http://example.com/a.png", "modality": Modality.IMAGE}]
        with patch.object(enc_receiver.aiohttp, "ClientSession", _FakeSession):
            await enc_receiver.MMReceiverHTTP.encode(
                fake_recv, "r1", mm_data, 1234, "encode", cache_salt="tenant-a"
            )
            await enc_receiver.MMReceiverHTTP.encode(
                fake_recv, "r2", mm_data, 1234, "encode", cache_salt=None
            )
        self.assertEqual(captured_payloads[0]["cache_salt"], "tenant-a")
        self.assertNotIn("cache_salt", captured_payloads[1])

        # MMReceiverGrpc.encode fails closed on salted requests
        fake_grpc = SimpleNamespace(
            encode_urls=["http://127.0.0.1:9999"], host="127.0.0.1"
        )
        with self.assertRaisesRegex(NotImplementedError, "cache_salt"):
            await enc_receiver.MMReceiverGrpc.encode(
                fake_grpc, "r-g1", mm_data, 1234, "encode", cache_salt="tenant-a"
            )

        # All direct encoder dispatch paths forward cache_salt via encode_request
        dispatched: list[tuple[str | None, Modality]] = []

        async def _fake_encode_request(req, modality):
            dispatched.append((req.get("cache_salt"), modality))
            return (0, 0, 0, None, None)

        direct_enc = SimpleNamespace(
            encode_request=_fake_encode_request,
            encode_dispatch_lock=asyncio.Lock(),
            transfer_backend="mooncake",
            req_states={},
        )
        salted_req = {
            "req_id": "r-vid",
            "modality": "VIDEO",
            "mm_items": ["http://example.com/v.mp4"],
            "num_parts": 1,
            "part_idx": 0,
            "cache_salt": "tenant-v",
        }
        await enc_runtime._run_dispatched_encode(direct_enc, salted_req, Modality.VIDEO)
        sched = SimpleNamespace(encoder=direct_enc, send_sockets=[])
        fut = asyncio.get_running_loop().create_future()
        pending = SimpleNamespace(future=fut, request=salted_req, submit_time=0.0)
        await enc_runtime.EncoderScheduler._dispatch_per_request(
            sched, [pending], Modality.VIDEO
        )

        async def _fake_publish(*a, **kw):
            return None

        with (
            patch.object(enc_runtime, "sock_send"),
            patch.object(enc_runtime.server_module, "encoder_metrics_collector", None),
            patch.object(enc_runtime, "_record_pipeline_result"),
            patch.object(
                enc_runtime.server_module,
                "meta_registry",
                SimpleNamespace(publish=_fake_publish),
            ),
        ):
            await enc_runtime.execute_encode_pipeline(
                direct_enc, None, dict(salted_req), send_sockets=None
            )
            await enc_runtime.execute_encode_pipeline(
                direct_enc, None, dict(salted_req), send_sockets=[SimpleNamespace()]
            )
        self.assertEqual(dispatched, [("tenant-v", Modality.VIDEO)] * 4)

        # MMEncoder._prepare_encode_context scopes global cache str_mm_hashes per salt
        raw_hash = b"\xab" * 32
        fake_pre = SimpleNamespace(
            mm_inputs={"pixel_values": torch.zeros((3, 4))},
            grid_thw=[[1, 2, 2], [1, 2, 2], [1, 2, 2]],
            token_counts=[4, 4, 4],
        )

        async def _fake_preprocess(requests, modality):
            return fake_pre, [1, 1, 1]

        shared_ident = (303).to_bytes(32, "big")
        fake_encoder = SimpleNamespace(
            rank=0,
            model_type="qwen2_vl",
            model=SimpleNamespace(get_image_feature=lambda x: x),
            _calculate_hashes_from_features=lambda *a, **kw: [raw_hash] * 3,
            preprocessor=SimpleNamespace(process_batch_mm_items=_fake_preprocess),
            mm_cache=MultiModalStaticCache(max_size=1 << 20),
            mm_cache_lock=asyncio.Lock(),
            _build_model_mm_items=lambda feat, pre, idxs, mod: [
                _make_item(identity=shared_ident, value=float(feat[0, 0].item()))
            ],
            _validate_embedding_token_count=lambda ctx, emb: None,
        )
        requests = [
            {"req_id": "r-none", "mm_items": ["x"], "num_parts": 1, "part_idx": 0},
            {
                "req_id": "r-a",
                "mm_items": ["x"],
                "num_parts": 1,
                "part_idx": 0,
                "cache_salt": "tenant-a",
            },
            {
                "req_id": "r-b",
                "mm_items": ["x"],
                "num_parts": 1,
                "part_idx": 0,
                "cache_salt": "tenant-b",
            },
        ]
        with patch.object(enc_server, "_build_mm_aux_data", return_value={}):
            ctx = await enc_server.MMEncoder._prepare_encode_context(
                fake_encoder, requests, Modality.IMAGE, use_global_cache=True
            )
        self.assertEqual(ctx.str_mm_hashes[0], raw_hash.hex())
        self.assertEqual(len(set(ctx.str_mm_hashes)), 3)

        # MMEncoder._compute_direct_embedding scopes self.mm_cache by cache_salt
        direct_calls = []

        def _make_direct_ctx(val: float, salt: str | None):
            return enc_server.EncodeContext(
                req_id=f"r-{salt}-{val}",
                modality=Modality.IMAGE,
                preprocess_result=SimpleNamespace(
                    mm_inputs={}, grid_thw=[[1, 2, 2]], token_counts=[4]
                ),
                get_feature_fn=lambda items: (
                    direct_calls.append(val) or torch.full((4, 4), val)
                ),
                mm_feature=_make_item(identity=shared_ident, value=val).feature,
                num_items=1,
                items_per_req=[1],
                aux_data={},
                str_mm_hashes=None,
                use_global_cache=False,
                is_health_check=False,
                cache_salt=salt,
            )

        with (
            patch.object(
                enc_server,
                "get_mm",
                return_value=SimpleNamespace(enable_prefix_mm_cache=True),
            ),
            patch.object(enc_server, "encoder_metrics_collector", None),
        ):
            e_a1 = await enc_server.MMEncoder._compute_direct_embedding(
                fake_encoder, _make_direct_ctx(11.0, "tenant-a"), keep_on_gpu=False
            )
            e_b1 = await enc_server.MMEncoder._compute_direct_embedding(
                fake_encoder, _make_direct_ctx(22.0, "tenant-b"), keep_on_gpu=False
            )
            e_a2 = await enc_server.MMEncoder._compute_direct_embedding(
                fake_encoder, _make_direct_ctx(99.0, "tenant-a"), keep_on_gpu=False
            )
        self.assertEqual(direct_calls, [11.0, 22.0])
        self.assertTrue(torch.equal(e_a1, torch.full((4, 4), 11.0)))
        self.assertTrue(torch.equal(e_b1, torch.full((4, 4), 22.0)))
        self.assertTrue(torch.equal(e_a2, torch.full((4, 4), 11.0)))

    async def test_all_artifact_and_token_space_processors_forward_cache_salt(self):
        # 1. TokenSpaceSGLangProcessor forwards GenerateReqInput.cache_salt to _core.process
        seen_salts: list[str | None] = []

        async def _fake_core_process(*args, cache_salt=None, **kwargs):
            seen_salts.append(cache_salt)
            return MultimodalProcessorOutput(input_ids=[1], mm_items=[])

        fake_ts = SimpleNamespace(
            _image_device="cpu",
            _video_preprocessing_device=None,
            _gpu_image_decode=False,
            _core=SimpleNamespace(process=_fake_core_process),
            _package_output=lambda x: x,
        )
        await TokenSpaceSGLangProcessor.process_mm_data_async(
            fake_ts,
            image_data=[b"x"],
            input_ids=[1],
            request_obj=io_struct.GenerateReqInput(cache_salt="tenant-ts"),
        )
        await TokenSpaceSGLangProcessor.process_mm_data_async(
            fake_ts,
            image_data=[b"x"],
            input_ids=[1],
            request_obj=io_struct.EmbeddingReqInput(),
        )
        self.assertEqual(seen_salts, ["tenant-ts", None])

        # 2. DeepseekV41, KimiK3, MuseSpark, QwenVL all forward cache_salt via
        # _artifact_request_kwargs and ignore missing cache_salt on EmbeddingReqInput
        io_exec = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(io_exec.shutdown, wait=True)
        for cls_name, expected_salt in (
            ("deepseek_v41", "tenant-ds"),
            ("kimi_k3", "tenant-k3"),
            ("muse_spark", "tenant-ms"),
            ("qwen_vl", "tenant-qv"),
        ):
            captured: list[str | None] = []

            async def _record_prepare(
                media_data, *, content_hashes=None, cache_salt=None, **kwargs
            ):
                captured.append(cache_salt)
                raise _StopAfterCapture()

            base_stub = SimpleNamespace(
                _artifact_request_kwargs=MediaArtifactCacheMixin._artifact_request_kwargs,
                prepare_media_artifacts=_record_prepare,
                reject_caller_image_identity=KimiK3ImageProcessor.reject_caller_image_identity,
                count_image_placeholders=lambda *a, **kw: 1,
                validate_mm_data=lambda *a, **kw: None,
                mm_preprocess_cache=SimpleNamespace(enabled=True),
                uses_media_artifacts_without_cache=False,
                _is_preprocessed_input=lambda x: False,
                mm_tokens=SimpleNamespace(image_token_id=99),
                io_executor=io_exec,
                _tokenize_image_prompt=lambda *a, **kw: [1],
            )
            gen_req = io_struct.GenerateReqInput(cache_salt=expected_salt)
            other_req = (
                SimpleNamespace(video_data=None, mm_content_hashes=None)
                if cls_name == "kimi_k3"
                else io_struct.EmbeddingReqInput()
            )
            for req_obj in (gen_req, other_req):
                with self.assertRaises(_StopAfterCapture):
                    if cls_name == "deepseek_v41":
                        await DeepseekV41ImageProcessor._process_cached_images(
                            base_stub, [1], [b"x"], req_obj
                        )
                    elif cls_name == "kimi_k3":
                        await KimiK3ImageProcessor.process_mm_data_async(
                            base_stub, [b"x"], [99], req_obj
                        )
                    elif cls_name == "muse_spark":
                        await MuseSpark1xOmniMultimodalProcessor._process_cached_images(
                            base_stub, [b"x"], "<image>", req_obj
                        )
                    elif cls_name == "qwen_vl":
                        await QwenVLImageProcessor.process_mm_data_async(
                            base_stub, [b"x"], "hi", req_obj
                        )
            self.assertEqual(captured, [expected_salt, None], msg=cls_name)

    async def test_qwen_vl_video_and_mixed_cache_salt_forwarding_and_paired_shm(self):
        io_exec = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(io_exec.shutdown, wait=True)
        calls: list[tuple[Modality | None, dict[str, object]]] = []

        async def _record_prepare(media_data, *, modality=None, **kwargs):
            calls.append((modality, dict(kwargs)))
            return []

        stub = SimpleNamespace(
            _artifact_request_kwargs=MediaArtifactCacheMixin._artifact_request_kwargs,
            prepare_media_artifacts=_record_prepare,
            mm_preprocess_cache=SimpleNamespace(enabled=True),
            uses_media_artifacts_without_cache=False,
            _hf_processor_takes_input_ids=False,
            model_type="qwen3_vl",
            _is_preprocessed_input=lambda x: False,
            io_executor=io_exec,
            _tokenize_image_prompt=lambda *a, **kw: [1],
            compose_media_artifacts=lambda prompt_ids, imgs, vids: (
                MultimodalProcessorOutput(input_ids=prompt_ids, mm_items=[])
            ),
        )
        # video-only salted, video-only unsalted, and mixed image+video salted
        await QwenVLImageProcessor.process_mm_data_async(
            stub,
            [],
            "<video>",
            io_struct.GenerateReqInput(video_data=[b"v"], cache_salt="tenant-vid"),
        )
        await QwenVLImageProcessor.process_mm_data_async(
            stub,
            [],
            "<video>",
            io_struct.GenerateReqInput(video_data=[b"v"]),
        )
        await QwenVLImageProcessor.process_mm_data_async(
            stub,
            [b"img"],
            "<image><video>",
            io_struct.GenerateReqInput(
                image_data=[b"img"],
                video_data=[b"v"],
                cache_salt="tenant-mix",
            ),
        )
        self.assertEqual(calls[0], (Modality.VIDEO, {"cache_salt": "tenant-vid"}))
        # unsalted video call omits cache_salt and content_hashes kwargs
        self.assertEqual(calls[1], (Modality.VIDEO, {}))
        mixed_by_mod = {mod: kw for mod, kw in calls[2:]}
        self.assertEqual(
            mixed_by_mod[None],
            {"content_hashes": None, "cache_salt": "tenant-mix"},
        )
        self.assertEqual(
            mixed_by_mod[Modality.VIDEO],
            {"cache_salt": "tenant-mix"},
        )

        # paired /dev/shm video cache isolates tenants while reusing within one tenant
        ident = (777).to_bytes(32, "big")

        def make_video_req(val: float, salt: str | None, rid: str):
            item = MultimodalDataItem(
                modality=Modality.VIDEO,
                feature=torch.full((32, 8), val, dtype=torch.float32),
                offsets=[(0, 3)],
            )
            item.set_identity(ident)
            return _make_tokenized_gen_req([item], rid=rid, cache_salt=salt)

        with tempfile.TemporaryDirectory(prefix="sgl_vid_shm_salt_") as shm_dir:
            rc = ShmFeatureReceiverCache(
                max_bytes=4 << 20, max_entries=16, shm_dir=shm_dir, async_remove=False
            )
            with _shm_env(rc):
                sender = ShmFeatureSenderCache(
                    max_budget_bytes=4 << 20,
                    max_entries=16,
                    min_tensor_bytes=16,
                    admission=ADMIT_ALL,
                    shm_dir=shm_dir,
                    async_remove=False,
                )
                try:
                    req_a1 = make_video_req(5.0, "tenant-a", "va1")
                    leases_a1 = []
                    mm_utils.wrap_cached_shm_features(
                        req_a1, shm_cache_sender=sender, shm_cache_leases=leases_a1
                    )
                    self.assertEqual(sender.promotions, 1)
                    self.assertEqual(sender.hits, 0)

                    req_a2 = make_video_req(5.0, "tenant-a", "va2")
                    self.assertEqual(
                        mm_utils.plan_shm_feature_bytes(
                            req_a2, shm_cache_sender=sender
                        ),
                        0,
                    )
                    leases_a2 = []
                    mm_utils.wrap_cached_shm_features(
                        req_a2, shm_cache_sender=sender, shm_cache_leases=leases_a2
                    )
                    self.assertEqual(sender.hits, 1)

                    req_b = make_video_req(9.0, "tenant-b", "vb1")
                    self.assertGreater(
                        mm_utils.plan_shm_feature_bytes(req_b, shm_cache_sender=sender),
                        0,
                    )
                    leases_b = []
                    mm_utils.wrap_cached_shm_features(
                        req_b, shm_cache_sender=sender, shm_cache_leases=leases_b
                    )
                    self.assertEqual(sender.hits, 1)
                    self.assertEqual(sender.promotions, 2)

                    for lease in (*leases_a1, *leases_a2, *leases_b):
                        lease.release()
                finally:
                    sender.shutdown()
                    rc.clear()

    def test_dsv41_deferred_ipc_dp_encoder_path_isolated_by_cache_salt(self):
        mm_schedule.init_mm_embedding_cache(1 << 20)
        self.addCleanup(mm_schedule.clear_mm_embedding_cache)

        ident = (919).to_bytes(32, "big")
        encoded_tags: list[float] = []

        class _DeferredProxyModel:
            def get_image_feature(self, items):
                spans = []
                for it in items:
                    val = float(it.feature[0, 0].item())
                    encoded_tags.append(val)
                    spans.append(torch.full((4, 4), val, dtype=torch.float32))
                return spans

        def _make_deferred_mm_inputs(val: float):
            item = _make_item(identity=ident, value=val, start=0, tokens=4)
            item.model_specific_data[DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY] = True
            return MultimodalInputs(mm_items=[item]), item.padding_sequence(4)

        model = _DeferredProxyModel()
        text_embed = torch.nn.Embedding(16, 4)

        # same-batch tenant-a and tenant-b with identical cache_key must not deduplicate
        mm_a1, pad_a1 = _make_deferred_mm_inputs(17.0)
        mm_b1, pad_b1 = _make_deferred_mm_inputs(29.0)
        embeds, _ = mm_utils.embed_mm_inputs(
            mm_inputs_list=[mm_a1, mm_b1],
            extend_prefix_lens=[0, 0],
            extend_seq_lens=[4, 4],
            input_ids=torch.tensor(pad_a1 + pad_b1, dtype=torch.long),
            input_embedding=text_embed,
            multimodal_model=model,
            owner_rids=["ds-a1", "ds-b1"],
            cache_salts=["tenant-a", "tenant-b"],
        )
        self.assertEqual(encoded_tags, [17.0, 29.0])
        self.assertTrue(torch.equal(embeds[:4], torch.full((4, 4), 17.0)))
        self.assertTrue(torch.equal(embeds[4:], torch.full((4, 4), 29.0)))

        # turn 2: tenant-a hits cache (0 encodes), unsalted misses and encodes its own
        encoded_tags.clear()
        mm_a2, pad_a2 = _make_deferred_mm_inputs(99.0)
        mm_u1, pad_u1 = _make_deferred_mm_inputs(41.0)
        embeds2, _ = mm_utils.embed_mm_inputs(
            mm_inputs_list=[mm_a2, mm_u1],
            extend_prefix_lens=[0, 0],
            extend_seq_lens=[4, 4],
            input_ids=torch.tensor(pad_a2 + pad_u1, dtype=torch.long),
            input_embedding=text_embed,
            multimodal_model=model,
            owner_rids=["ds-a2", "ds-u1"],
            cache_salts=["tenant-a", None],
        )
        self.assertEqual(encoded_tags, [41.0])
        self.assertTrue(torch.equal(embeds2[:4], torch.full((4, 4), 17.0)))
        self.assertTrue(torch.equal(embeds2[4:], torch.full((4, 4), 41.0)))


if __name__ == "__main__":
    unittest.main()

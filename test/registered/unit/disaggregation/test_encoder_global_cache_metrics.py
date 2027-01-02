"""CPU unit tests for global multimodal cache metrics in MMEncoder."""

from __future__ import annotations

import asyncio
import unittest
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import sglang.srt.disaggregation.encoder.server as encoder_server
from sglang.srt.disaggregation.encoder.preprocessor import EncoderPreprocessResult
from sglang.srt.disaggregation.encoder.server import (
    EncodeContext,
    InternalError,
    MMEncoder,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.observability.metrics_collector import EncoderMetricsCollector

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _BoundRecordingMetric:
    def __init__(self, metric: _RecordingMetric, labels: Dict[str, str]):
        self.metric = metric
        self.labels = labels

    def inc(self, value: float = 1) -> None:
        self.metric.increments.append((dict(self.labels), value))

    def observe(self, value: float) -> None:
        self.metric.observations.append((dict(self.labels), value))

    def set(self, value: float) -> None:
        self.metric.sets.append((dict(self.labels), value))


class _RecordingMetric:
    """Minimal prometheus_client-compatible metric for pure-CPU tests."""

    def __init__(self, *args: Any, name: Optional[str] = None, labelnames=(), **kwargs):
        self.name = name if name is not None else args[0]
        self.labelnames = tuple(labelnames)
        self.increments: List[tuple[Dict[str, str], float]] = []
        self.observations: List[tuple[Dict[str, str], float]] = []
        self.sets: List[tuple[Dict[str, str], float]] = []

    def labels(self, *values: Any, **labels: str) -> _BoundRecordingMetric:
        if values:
            labels = dict(zip(self.labelnames, values, strict=True))
        return _BoundRecordingMetric(self, labels)

    def total_for(self, modality: str) -> float:
        return sum(
            value
            for labels, value in self.increments
            if labels.get("modality") == modality
        )


class _RecordingEncoderMetricsCollector(EncoderMetricsCollector):
    _counter_cls = _RecordingMetric
    _gauge_cls = _RecordingMetric
    _histogram_cls = _RecordingMetric


class _FakeGlobalCacheController:
    """In-memory stub for EmbeddingCacheController covering hit/miss/fallback."""

    def __init__(
        self,
        *,
        cached_embeddings: Dict[str, torch.Tensor],
        fail_prefetch: bool = False,
        missing_after_prefetch: Optional[set[str]] = None,
        dim: int = 4,
    ) -> None:
        self.cached_embeddings = cached_embeddings
        self.fail_prefetch = fail_prefetch
        self.missing_after_prefetch = missing_after_prefetch or set()
        self.dim = dim
        self.staged: List[tuple[List[str], int]] = []

    async def batch_is_exist(self, hashes: List[str]) -> List[bool]:
        return [h in self.cached_embeddings for h in hashes]

    def prefetch(
        self,
        req_id: str,
        hashes: List[str],
        token_counts: List[int],
        modality: Modality,
    ) -> None:
        if self.fail_prefetch:
            raise RuntimeError("simulated prefetch failure")

    def check_prefetch_progress(self, req_id: str) -> bool:
        return True

    def has_local_embedding(self, mm_hash: str) -> bool:
        return (
            mm_hash in self.cached_embeddings
            and mm_hash not in self.missing_after_prefetch
        )

    def store_to_pool_async(
        self,
        hashes: List[str],
        slices: List[torch.Tensor],
        modality: Modality,
    ) -> List[str]:
        self.staged.append((list(hashes), len(slices)))
        return list(hashes)

    def get_embedding_dim(self, modality: Modality) -> int:
        return self.dim


class _GlobalCacheTestEncoder(MMEncoder):
    """Lightweight MMEncoder subclass constructed normally (no ``__new__``)."""

    def __init__(
        self,
        cache: _FakeGlobalCacheController,
        *,
        rank: int = 0,
        broadcast_mask: Optional[List[int]] = None,
        fail_assembly: bool = False,
    ) -> None:
        self.rank = rank
        self.device = "cpu"
        self._embedding_dtype = torch.float32
        self.mm_global_cache = cache
        self._broadcast_mask = broadcast_mask
        self._fail_assembly = fail_assembly
        self.inserted_hashes: List[str] = []

    def _broadcast_global_cache_mask(self, mask_tensor: torch.Tensor) -> None:
        if self.rank != 0 and self._broadcast_mask is not None:
            for idx, val in enumerate(self._broadcast_mask):
                mask_tensor[idx] = val

    def _encode_missing(
        self,
        mm_feature,
        preprocess_result: EncoderPreprocessResult,
        indices: List[int],
        modality: Modality = Modality.IMAGE,
        get_feature_fn=None,
    ) -> List[torch.Tensor]:
        dim = self.mm_global_cache.dim
        return [
            torch.full(
                (preprocess_result.token_counts[idx], dim),
                float(100 + idx),
                dtype=self._embedding_dtype,
            )
            for idx in indices
        ]

    def _assemble_from_slices(
        self,
        ctx: EncodeContext,
        missing_indices: List[int],
        fallback_indices: List[int],
        new_slices: List[torch.Tensor],
        fallback_slices: List[torch.Tensor],
    ) -> torch.Tensor:
        if self._fail_assembly:
            raise InternalError("simulated cache disappearance during assembly")
        miss_pos = {idx: pos for pos, idx in enumerate(missing_indices)}
        fallback_pos = {idx: pos for pos, idx in enumerate(fallback_indices)}
        parts: List[torch.Tensor] = []
        for idx in range(ctx.num_items):
            if idx in miss_pos:
                parts.append(new_slices[miss_pos[idx]])
            elif idx in fallback_pos:
                parts.append(fallback_slices[fallback_pos[idx]])
            else:
                parts.append(
                    self.mm_global_cache.cached_embeddings[ctx.str_mm_hashes[idx]]
                )
        return torch.cat(parts, dim=0)

    def _assemble_global_cache_cpu(
        self,
        ctx: EncodeContext,
        hit_indices: List[int],
        missing_indices: List[int],
        fallback_indices: List[int],
        new_slices: List[torch.Tensor],
        fallback_slices: List[torch.Tensor],
    ) -> torch.Tensor:
        return self._assemble_from_slices(
            ctx, missing_indices, fallback_indices, new_slices, fallback_slices
        )

    def _assemble_global_cache_gpu(
        self,
        ctx: EncodeContext,
        missing_indices: List[int],
        fallback_indices: List[int],
        new_slices: List[torch.Tensor],
        fallback_slices: List[torch.Tensor],
    ) -> torch.Tensor:
        return self._assemble_from_slices(
            ctx, missing_indices, fallback_indices, new_slices, fallback_slices
        )

    def _launch_global_cache_insert(
        self,
        ctx: EncodeContext,
        hashes: List[str],
        d2h_handles: List[Any],
    ) -> None:
        self.inserted_hashes.extend(hashes)


def _make_context(
    token_counts: List[int],
    hashes: List[str],
    *,
    modality: Modality = Modality.IMAGE,
    is_health_check: bool = False,
) -> EncodeContext:
    num_items = len(token_counts)
    return EncodeContext(
        req_id="global-cache-metrics-test",
        modality=modality,
        preprocess_result=EncoderPreprocessResult(
            mm_inputs={},
            grid_thw=torch.ones((num_items, 3), dtype=torch.int64),
            token_counts=token_counts,
        ),
        get_feature_fn=None,
        mm_feature=None,
        num_items=num_items,
        items_per_req=[num_items],
        aux_data={},
        str_mm_hashes=hashes,
        use_global_cache=True,
        is_health_check=is_health_check,
    )


class TestEncoderGlobalCacheMetrics(CustomTestCase):
    def _make_collector(self) -> _RecordingEncoderMetricsCollector:
        return _RecordingEncoderMetricsCollector(
            {"model_name": "test-vlm", "dp_rank": "0"}
        )

    def test_partial_hit_miss_and_fallback_metrics_cpu_and_gpu(self):
        """Fallback items must be excluded from hit counters with zero double-counting."""
        token_counts = [4, 6, 8, 10]
        hashes = ["h0", "h1", "h2", "h3"]
        cached = {
            "h0": torch.full((4, 4), 1.0),
            "h1": torch.full((6, 4), 2.0),  # hits lookup, then falls back to ViT
            "h3": torch.full((10, 4), 4.0),
        }

        for keep_on_gpu in (False, True):
            with self.subTest(keep_on_gpu=keep_on_gpu):
                collector = self._make_collector()
                cache = _FakeGlobalCacheController(
                    cached_embeddings=cached,
                    missing_after_prefetch={"h1"},
                )
                encoder = _GlobalCacheTestEncoder(cache, rank=0)
                ctx = _make_context(token_counts, hashes)

                with patch.object(
                    encoder_server, "encoder_metrics_collector", collector
                ):
                    embedding = asyncio.run(
                        encoder._compute_global_cache_embedding(
                            ctx, keep_on_gpu=keep_on_gpu
                        )
                    )

                self.assertIsNotNone(embedding)
                self.assertEqual(tuple(embedding.shape), (28, 4))
                # Item 0 & 3 came from cache (1.0, 4.0); item 1 fell back (101.0); item 2 missed (102.0).
                torch.testing.assert_close(embedding[:4], cached["h0"])
                torch.testing.assert_close(embedding[4:10], torch.full((6, 4), 101.0))
                torch.testing.assert_close(embedding[10:18], torch.full((8, 4), 102.0))
                torch.testing.assert_close(embedding[18:28], cached["h3"])

                # Effective hits: items 0 (4 tokens) and 3 (10 tokens) = 14 tokens, 2 files.
                self.assertEqual(
                    collector.cache_hit_tokens_total.total_for("image"), 14
                )
                self.assertEqual(
                    collector.cache_total_tokens_total.total_for("image"), 28
                )
                self.assertEqual(collector.cache_hit_files_total.total_for("image"), 2)
                self.assertEqual(
                    collector.cache_total_files_total.total_for("image"), 4
                )
                self.assertEqual(len(collector.cache_total_tokens_total.increments), 1)
                self.assertEqual(len(collector.cache_total_files_total.increments), 1)
                self.assertEqual(encoder.inserted_hashes, ["h2", "h1"])

    def test_full_hit_and_video_modality(self):
        collector = self._make_collector()
        cached = {
            "v0": torch.full((12, 4), 3.0),
            "v1": torch.full((20, 4), 5.0),
        }
        cache = _FakeGlobalCacheController(cached_embeddings=cached)
        encoder = _GlobalCacheTestEncoder(cache, rank=0)
        ctx = _make_context([12, 20], ["v0", "v1"], modality=Modality.VIDEO)

        with patch.object(encoder_server, "encoder_metrics_collector", collector):
            embedding = asyncio.run(
                encoder._compute_global_cache_embedding(ctx, keep_on_gpu=False)
            )

        self.assertEqual(tuple(embedding.shape), (32, 4))
        self.assertEqual(collector.cache_hit_tokens_total.total_for("video"), 32)
        self.assertEqual(collector.cache_total_tokens_total.total_for("video"), 32)
        self.assertEqual(collector.cache_hit_files_total.total_for("video"), 2)
        self.assertEqual(collector.cache_total_files_total.total_for("video"), 2)

    def test_full_miss_and_prefetch_exception_record_zero_hits(self):
        # Case 1: full miss
        collector = self._make_collector()
        cache = _FakeGlobalCacheController(cached_embeddings={})
        encoder = _GlobalCacheTestEncoder(cache, rank=0)
        ctx = _make_context([5, 7], ["m0", "m1"])

        with patch.object(encoder_server, "encoder_metrics_collector", collector):
            asyncio.run(encoder._compute_global_cache_embedding(ctx, keep_on_gpu=False))

        self.assertEqual(collector.cache_hit_tokens_total.increments, [])
        self.assertEqual(collector.cache_total_tokens_total.total_for("image"), 12)
        self.assertEqual(collector.cache_hit_files_total.increments, [])
        self.assertEqual(collector.cache_total_files_total.total_for("image"), 2)

        # Case 2: lookup hits everything, but prefetch raises -> all items fall back
        collector2 = self._make_collector()
        cached = {"f0": torch.ones((5, 4)), "f1": torch.ones((7, 4))}
        cache2 = _FakeGlobalCacheController(
            cached_embeddings=cached, fail_prefetch=True
        )
        encoder2 = _GlobalCacheTestEncoder(cache2, rank=0)
        ctx2 = _make_context([5, 7], ["f0", "f1"])

        with patch.object(encoder_server, "encoder_metrics_collector", collector2):
            asyncio.run(
                encoder2._compute_global_cache_embedding(ctx2, keep_on_gpu=True)
            )

        self.assertEqual(collector2.cache_hit_tokens_total.increments, [])
        self.assertEqual(collector2.cache_total_tokens_total.total_for("image"), 12)
        self.assertEqual(collector2.cache_hit_files_total.increments, [])
        self.assertEqual(collector2.cache_total_files_total.total_for("image"), 2)

    def test_nonzero_rank_health_check_none_collector_and_assembly_failure(self):
        cached = {"h0": torch.ones((8, 4))}
        ctx = _make_context([8], ["h0"])

        # Non-zero TP rank must not record metrics even when rank 0 broadcasts hits.
        collector = self._make_collector()
        rank1_encoder = _GlobalCacheTestEncoder(
            _FakeGlobalCacheController(cached_embeddings=cached),
            rank=1,
            broadcast_mask=[1],
        )
        with patch.object(encoder_server, "encoder_metrics_collector", collector):
            result = asyncio.run(
                rank1_encoder._compute_global_cache_embedding(ctx, keep_on_gpu=False)
            )
        self.assertIsNone(result)
        self.assertEqual(collector.cache_total_tokens_total.increments, [])
        self.assertEqual(collector.cache_total_files_total.increments, [])

        # Health checks must not pollute cache metrics.
        health_ctx = _make_context([8], ["h0"], is_health_check=True)
        rank0_encoder = _GlobalCacheTestEncoder(
            _FakeGlobalCacheController(cached_embeddings=cached), rank=0
        )
        with patch.object(encoder_server, "encoder_metrics_collector", collector):
            asyncio.run(
                rank0_encoder._compute_global_cache_embedding(
                    health_ctx, keep_on_gpu=False
                )
            )
        self.assertEqual(collector.cache_total_tokens_total.increments, [])
        self.assertEqual(collector.cache_total_files_total.increments, [])

        # Disabled metrics collector (None) must succeed cleanly.
        with patch.object(encoder_server, "encoder_metrics_collector", None):
            embedding = asyncio.run(
                rank0_encoder._compute_global_cache_embedding(ctx, keep_on_gpu=False)
            )
        self.assertEqual(tuple(embedding.shape), (8, 4))

        # Failed assembly must not record bogus hits.
        failing_encoder = _GlobalCacheTestEncoder(
            _FakeGlobalCacheController(cached_embeddings=cached),
            rank=0,
            fail_assembly=True,
        )
        with patch.object(encoder_server, "encoder_metrics_collector", collector):
            with self.assertRaises(InternalError):
                asyncio.run(
                    failing_encoder._compute_global_cache_embedding(
                        ctx, keep_on_gpu=False
                    )
                )
        self.assertEqual(collector.cache_hit_tokens_total.increments, [])
        self.assertEqual(collector.cache_total_tokens_total.increments, [])


if __name__ == "__main__":
    unittest.main()

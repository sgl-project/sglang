"""CPU unit tests for DSA shared-KV prefill caches in DeepseekSparseAttnBackend."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.layers.attention.dsa_backend as dsa_backend_mod
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeKVLayers:
    def __init__(self, kv_by_layer: dict[int, torch.Tensor]) -> None:
        self._kv_by_layer = kv_by_layer

    def read(self, layer_id: int):
        kv = self._kv_by_layer[layer_id]
        return SimpleNamespace(key=lambda: kv)

    def layer(self, layer_id: int):
        return SimpleNamespace(store_mla=lambda *args, **kwargs: None)


def _make_metadata(*, page_table_1_flattened=None) -> SimpleNamespace:
    return SimpleNamespace(
        page_table_1=torch.tensor([[10, 11, 12], [20, 21, 0]], dtype=torch.int32),
        page_table_1_flattened=page_table_1_flattened,
        shared_kv_dequant_cache=None,
        indexer_seq_lens_cpu=torch.tensor([3, 2], dtype=torch.int32),
        topk_indices_offset=torch.tensor([0, 3], dtype=torch.int32),
        dsa_cache_seqlens_int32=torch.tensor([3, 2], dtype=torch.int32),
        dcp_gathered_prefill=False,
    )


def _make_backend(
    kv_by_layer: dict[int, torch.Tensor],
    metadata: SimpleNamespace,
    *,
    in_breakable_graph: bool = False,
    in_piecewise_graph: bool = False,
) -> tuple[DeepseekSparseAttnBackend, list[torch.Tensor]]:
    backend = object.__new__(DeepseekSparseAttnBackend)
    backend.dsa_prefill_impl = "flashmla_sparse"
    backend.dsa_decode_impl = "flashmla_sparse"
    backend.use_mha = False
    backend.dsa_shards_index_k = False
    backend.use_fused_topk = False
    backend.hisparse_coordinator = None
    backend.has_shared_kv_consumers = True
    backend.token_to_kv_pool = SimpleNamespace(layer_router=_FakeKVLayers(kv_by_layer))
    backend.forward_metadata = metadata
    backend._resolve_kpool_tail_backend = lambda topk, impl: impl
    backend._check_kpool_tail_backend = lambda topk, impl, phase: None
    backend.get_topk_transform_method = lambda mode: TopkTransformMethod.RAGGED
    backend._pad_topk_indices = lambda topk, n: topk
    backend._is_in_breakable_cuda_graph = lambda: in_breakable_graph
    backend._is_in_tc_piecewise_cuda_graph = lambda: in_piecewise_graph

    seen_kv: list[torch.Tensor] = []

    def _fake_flashmla_sparse(**kwargs):
        seen_kv.append(kwargs["kv_cache"])
        return kwargs["q_all"][:, :, : kwargs["v_head_dim"]]

    backend._forward_flashmla_sparse = _fake_flashmla_sparse
    return backend, seen_kv


def _make_layer(layer_id: int) -> SimpleNamespace:
    return SimpleNamespace(
        is_cross_attention=False,
        layer_id=layer_id,
        tp_q_head_num=2,
        head_dim=6,
        v_head_dim=4,
        scaling=0.5,
    )


class TestDSASharedKVPrefillCache(CustomTestCase):
    def _run_extend(
        self,
        backend: DeepseekSparseAttnBackend,
        layer_id: int,
        *,
        mode: ForwardMode = ForwardMode.EXTEND,
        save_kv_cache: bool = False,
        extend_prefix_lens_cpu: list[int] | None = None,
    ) -> torch.Tensor:
        q = torch.randn(2, 2, 6)
        topk = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32)
        fb = SimpleNamespace(
            forward_mode=mode,
            extend_prefix_lens_cpu=extend_prefix_lens_cpu or [0, 0],
        )
        return backend.forward_extend(
            q,
            None,
            None,
            _make_layer(layer_id),
            fb,
            save_kv_cache=save_kv_cache,
            topk_indices=topk,
        )

    def test_eager_extend_caches_flattened_table_and_dequant_kv_across_consumers(self):
        provider_kv = torch.randn(32, 6)
        other_provider_kv = torch.randn(32, 6)
        metadata = _make_metadata()
        backend, seen_kv = _make_backend(
            {39: provider_kv, 43: provider_kv, 47: other_provider_kv}, metadata
        )
        dequant = MagicMock(side_effect=lambda kv, flat: kv[flat.long()].clone())

        with (
            patch.object(dsa_backend_mod, "dequantize_k_cache_paged_dsa", dequant),
            patch.object(
                dsa_backend_mod,
                "concat_mla_absorb_q_general",
                lambda a, b: torch.cat([a, b], dim=-1),
            ),
            patch.object(dsa_backend_mod, "is_cuda", return_value=False),
            patch.object(torch.compiler, "is_compiling", return_value=False),
        ):
            # Consumer 39 populates both caches; consumer 43 hits both.
            self._run_extend(backend, 39)
            self._run_extend(backend, 43)
            self.assertEqual(dequant.call_count, 1)
            self.assertIsNotNone(metadata.page_table_1_flattened)
            self.assertEqual(
                metadata.page_table_1_flattened.tolist(), [10, 11, 12, 20, 21]
            )
            self.assertIs(seen_kv[0], seen_kv[1])

            # Different provider KV tensor misses and evicts the previous entry.
            self._run_extend(backend, 47)
            self.assertEqual(dequant.call_count, 2)
            self.assertIsNot(seen_kv[2], seen_kv[0])

            # Returning to provider 39 must recompute because the cache holds one entry.
            self._run_extend(backend, 39)
            self.assertEqual(dequant.call_count, 3)
            self.assertIsNot(seen_kv[3], seen_kv[0])

            # Next forward builds a fresh DSAMetadata, invalidating both caches.
            next_meta = _make_metadata()
            backend.forward_metadata = next_meta
            self._run_extend(backend, 39)
            self.assertEqual(dequant.call_count, 4)
            self.assertIsNotNone(next_meta.shared_kv_dequant_cache)
            self.assertIsNot(seen_kv[4], seen_kv[3])

    def test_never_cached_under_cuda_graph_compile_speculative_or_save_kv(self):
        provider_kv = torch.randn(32, 6)
        cases = [
            (
                "stream_capturing",
                dict(
                    is_cuda=True,
                    capturing=True,
                    compiling=False,
                    breakable=False,
                    piecewise=False,
                    mode=ForwardMode.EXTEND,
                    save_kv_cache=False,
                ),
            ),
            (
                "breakable_cuda_graph",
                dict(
                    is_cuda=False,
                    capturing=False,
                    compiling=False,
                    breakable=True,
                    piecewise=False,
                    mode=ForwardMode.EXTEND,
                    save_kv_cache=False,
                ),
            ),
            (
                "tc_piecewise_cuda_graph",
                dict(
                    is_cuda=False,
                    capturing=False,
                    compiling=False,
                    breakable=False,
                    piecewise=True,
                    mode=ForwardMode.EXTEND,
                    save_kv_cache=False,
                ),
            ),
            (
                "torch_compiling",
                dict(
                    is_cuda=False,
                    capturing=False,
                    compiling=True,
                    breakable=False,
                    piecewise=False,
                    mode=ForwardMode.EXTEND,
                    save_kv_cache=False,
                ),
            ),
            (
                "target_verify_speculative",
                dict(
                    is_cuda=False,
                    capturing=False,
                    compiling=False,
                    breakable=False,
                    piecewise=False,
                    mode=ForwardMode.TARGET_VERIFY,
                    save_kv_cache=False,
                ),
            ),
            (
                "save_kv_cache_provider",
                dict(
                    is_cuda=False,
                    capturing=False,
                    compiling=False,
                    breakable=False,
                    piecewise=False,
                    mode=ForwardMode.EXTEND,
                    save_kv_cache=True,
                ),
            ),
        ]
        for label, cfg in cases:
            with self.subTest(case=label):
                preflat = (
                    torch.tensor([10, 11, 12, 20, 21], dtype=torch.int32)
                    if cfg["save_kv_cache"]
                    else None
                )
                metadata = _make_metadata(page_table_1_flattened=preflat)
                backend, seen_kv = _make_backend(
                    {39: provider_kv, 43: provider_kv},
                    metadata,
                    in_breakable_graph=cfg["breakable"],
                    in_piecewise_graph=cfg["piecewise"],
                )
                dequant = MagicMock(
                    side_effect=lambda kv, flat: kv[flat.long()].clone()
                )
                with (
                    patch.object(
                        dsa_backend_mod, "dequantize_k_cache_paged_dsa", dequant
                    ),
                    patch.object(
                        dsa_backend_mod,
                        "concat_mla_absorb_q_general",
                        lambda a, b: torch.cat([a, b], dim=-1),
                    ),
                    patch.object(
                        dsa_backend_mod, "is_cuda", return_value=cfg["is_cuda"]
                    ),
                    patch.object(
                        torch.cuda,
                        "is_current_stream_capturing",
                        return_value=cfg["capturing"],
                    ),
                    patch.object(
                        torch.compiler,
                        "is_compiling",
                        return_value=cfg["compiling"],
                    ),
                ):
                    prefix = [2, 2] if cfg["save_kv_cache"] else [0, 0]
                    self._run_extend(
                        backend,
                        39,
                        mode=cfg["mode"],
                        save_kv_cache=cfg["save_kv_cache"],
                        extend_prefix_lens_cpu=prefix,
                    )
                    self._run_extend(
                        backend,
                        43,
                        mode=cfg["mode"],
                        save_kv_cache=cfg["save_kv_cache"],
                        extend_prefix_lens_cpu=prefix,
                    )
                self.assertEqual(dequant.call_count, 2)
                self.assertIsNone(metadata.shared_kv_dequant_cache)
                if not cfg["save_kv_cache"]:
                    self.assertIsNone(metadata.page_table_1_flattened)
                self.assertIsNot(seen_kv[0], seen_kv[1])


if __name__ == "__main__":
    unittest.main()

"""FlashInfer verify's per-forward indices: GDN builds its arena slots once per
forward and hands each layer its rows, and KDA builds its flat scratch slots
once; both match a per-layer build and are dropped before a graph capture."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.srt.layers.attention.linear.kernels.kda_flashinfer import (
    FlashInferKDAKernel,
    flat_verify_indices,
)
from sglang.srt.layers.attention.linear.kernels.state_pool_io import (
    arena_verify_indices,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "mem_cache" / "kv"))
from test_declared_parts import _build  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_T = 3
# The small fixture's slots are aligned to 32 bytes, not the arena's granule.
_GRANULE = 32


def _backend(flashinfer=True):
    storage, _, _ = _build(state=True, gamma=_T)
    alloc = storage.allocator
    kv = alloc.get_kvcache()
    alloc.state.bind_routes(kv.layer_router)
    backend = object.__new__(GDNAttnBackend)
    backend.state_pool = alloc.state.pool
    backend.token_to_kv_pool = kv
    backend.kernel_dispatcher = SimpleNamespace(verify_kernel_is_flashinfer=flashinfer)
    backend.forward_metadata = ForwardMetadata(
        query_start_loc=torch.arange(0, 4 * _T, _T, dtype=torch.int32),
        mamba_cache_indices=torch.tensor([5, 2, -1], dtype=torch.int32),
    )
    return backend


@patch.object(gdn_backend, "ADDRESS_GRANULE_BYTES", _GRANULE)
class TestGDNArenaVerifyIndices(CustomTestCase):
    def test_one_build_per_forward_matches_a_per_layer_build(self):
        backend = _backend()
        md = backend.forward_metadata
        rows = torch.tensor([4, 1, 0], dtype=torch.int32)
        layer_ids = sorted(backend.state_pool.mamba_layer_ids)
        got = [
            backend._arena_verify_indices(i, md.mamba_cache_indices, rows, _T)
            for i in layer_ids
        ]
        shared = md.arena_verify_indices
        self.assertIsNotNone(shared)
        for layer_id, indices in zip(layer_ids, got):
            state = backend.state_layer(layer_id)
            cache = state.view.mamba2_layer_cache(state.view_layer_id)
            alone = arena_verify_indices(
                cache.temporal.unsqueeze(0),
                cache.intermediate_ssm.unsqueeze(0),
                md.mamba_cache_indices,
                rows,
                _T,
                _GRANULE,
            ).layer(0)
            self.assertTrue(torch.equal(indices.committed, alone.committed))
            self.assertTrue(torch.equal(indices.scratch, alone.scratch))
        self.assertEqual(int(got[0].committed[2]), -1)
        # The next layer reuses the forward's build.
        self.assertIs(md.arena_verify_indices, shared)

    def test_none_off_the_flashinfer_arena_path(self):
        backend = _backend(flashinfer=False)
        md = backend.forward_metadata
        rows = torch.tensor([4, 1, 0], dtype=torch.int32)
        layer_id = backend.state_pool.mamba_layer_ids[0]
        self.assertIsNone(
            backend._arena_verify_indices(layer_id, md.mamba_cache_indices, rows, _T)
        )
        self.assertIsNone(md.arena_verify_indices)


class TestKDAVerifyStateIndices(CustomTestCase):
    def _backend(self, kernel):
        backend = object.__new__(KDAAttnBackend)
        backend.accept_count = None
        backend.kernel_dispatcher = SimpleNamespace(verify_kernel=kernel)
        backend.forward_metadata = ForwardMetadata(
            query_start_loc=torch.arange(0, 4 * _T, _T, dtype=torch.int32),
            mamba_cache_indices=torch.tensor([5, 2, -1], dtype=torch.int32),
        )
        return backend

    def _kwargs(self, backend, scratch):
        md = backend.forward_metadata
        return backend._flashinfer_verify_kwargs(
            cache_indices=md.mamba_cache_indices,
            scratch_rows=torch.tensor([4, 1, 0, 7], dtype=torch.int32),
            query_start_loc=md.query_start_loc,
            intermediate_state_cache=scratch,
            draft_token_num=_T,
        )

    def test_one_build_per_forward(self):
        backend = self._backend(object.__new__(FlashInferKDAKernel))
        # Rows a request entry (here 40 slots) apart, as on the unified pool.
        scratch = torch.zeros(9, 40, 2, 2, 2)[:, :_T]
        first = self._kwargs(backend, scratch)["verify_state_indices"]
        rows = torch.tensor([4, 1, 0])
        self.assertTrue(torch.equal(first, flat_verify_indices(rows, 40, _T)))
        self.assertIs(self._kwargs(backend, scratch)["verify_state_indices"], first)
        with patch.object(AttentionBackend, "init_forward_metadata_in_graph"):
            backend.init_forward_metadata_in_graph(None)
        self.assertIsNone(backend.forward_metadata.verify_state_indices)

    def test_none_for_other_verify_kernels(self):
        backend = self._backend(object())
        self.assertEqual(self._kwargs(backend, torch.zeros(9, _T, 2, 2, 2)), {})


if __name__ == "__main__":
    unittest.main()

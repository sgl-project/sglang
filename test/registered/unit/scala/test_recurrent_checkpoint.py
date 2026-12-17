# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decode checkpoints must be saved before a streamed layer releases its arena."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import hybrid_linear_attn_backend as backend_module
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class CheckpointBackend:
    """Run the backend's decode tracking against CPU state and metadata."""

    _track_pools = backend_module.MambaAttnBackendBase._track_pools
    track_mamba_state_decode = (
        backend_module.MambaAttnBackendBase.track_mamba_state_decode
    )

    def __init__(self, pool, layer_indices, destinations):
        self.state_pool = pool
        self.state_layer_indices = layer_indices
        self.enable_unified_memory = False
        self.forward_metadata = SimpleNamespace(
            mamba_track_indices=torch.tensor(destinations)
        )


def copy_layer(conv, temporal, src, mask, dst, batch_size, **kwargs):
    src, dst = src[:batch_size][mask], dst[:batch_size][mask]
    conv[dst] = conv[src]
    temporal[dst] = temporal[src]


def copy_all_layers(conv, temporal, src, mask, dst, batch_size, **kwargs):
    src, dst = src[:batch_size][mask], dst[:batch_size][mask]
    conv[:, dst] = conv[:, src]
    temporal[:, dst] = temporal[:, src]


class TestRecurrentCheckpoint(CustomTestCase):
    def _decode_checkpoints(self, *, streamed, arenas=2):
        # Global layer IDs deliberately differ from family-local ordinals.
        layer_ids = (0, 1, 2, 4, 5, 6)
        if arenas == 6:
            layer_ids += (8, 9, 10, 12, 13, 14)
        physical_layers = arenas if streamed else len(layer_ids)
        conv = torch.full((physical_layers, 5, 3, 2), -1.0)
        temporal = torch.full((physical_layers, 5, 2, 3, 4), -1.0)
        # The backend sees SGLang's native layer ordinals; a streamed layer's
        # arena is its ordinal modulo the arena count.
        layer_map = {layer: ordinal for ordinal, layer in enumerate(layer_ids)}
        pool = SimpleNamespace(
            mamba_cache=SimpleNamespace(conv=[conv], temporal=temporal)
        )
        backend = CheckpointBackend(pool, layer_map, [3, 4])
        batch = SimpleNamespace(
            mamba_track_mask=torch.tensor([True, False]), batch_size=2
        )
        sources = torch.tensor([1, 2])
        saved = []
        with (
            patch.object(
                backend_module, "track_mamba_states_if_needed", side_effect=copy_layer
            ) as per_layer,
            patch.object(
                backend_module,
                "track_mamba_states_all_layers",
                side_effect=copy_all_layers,
            ) as all_layers,
        ):
            for ordinal, layer in enumerate(layer_ids):
                physical = layer_map[layer] % physical_layers
                if streamed:
                    # H2D replaces this arena with the next logical layer.
                    conv[physical].fill_(-1)
                    temporal[physical].fill_(-1)
                conv[physical, 1].fill_(ordinal + 10)
                temporal[physical, 1].fill_(ordinal + 20)
                backend.track_mamba_state_decode(
                    batch, conv[physical], temporal[physical], sources, layer
                )
                if streamed:
                    # D2H after CONSUMED may finish before the next consumer.
                    saved.append(
                        (conv[physical, 3].clone(), temporal[physical, 3].clone())
                    )
            if not streamed:
                saved = [(conv[i, 3], temporal[i, 3]) for i in range(len(layer_ids))]
            self.assertTrue(torch.all(conv[:, 4] == -1))
            self.assertTrue(torch.all(temporal[:, 4] == -1))
            for ordinal, (saved_conv, saved_temporal) in enumerate(saved):
                with self.subTest(layer=layer_ids[ordinal]):
                    self.assertTrue(torch.all(saved_conv == ordinal + 10))
                    self.assertTrue(torch.all(saved_temporal == ordinal + 20))
            return per_layer.call_count, all_layers.call_count

    def test_streamed_checkpoint_survives_arena_turnover(self):
        """A delayed all-layer copy leaves consumed layers' checkpoints stale."""
        self.assertEqual(self._decode_checkpoints(streamed=True), (6, 0))

    def test_resident_checkpoints_still_use_one_fused_copy(self):
        self.assertEqual(self._decode_checkpoints(streamed=False), (0, 1))

    def test_six_arena_checkpoint_survives_logical_layer_turnover(self):
        self.assertEqual(self._decode_checkpoints(streamed=True, arenas=6), (12, 0))


if __name__ == "__main__":
    unittest.main()

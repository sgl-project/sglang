"""A pipeline stage's token-major entries hold only its own layers. Its span
copies must put every one of its rows at that layer's place in a peer entry
holding all layers, and write nothing else of the peer's pages."""

import unittest

import numpy as np
import torch

from sglang.srt.mem_cache.kv.decl import TensorPartDecl
from sglang.srt.mem_cache.kv.layout.mha import MHASubPoolSpec
from sglang.srt.mem_cache.kv.layout.mla import MLASubPoolSpec
from sglang.srt.mem_cache.kv.layout.stage_spans import stage_entry_spans
from sglang.srt.mem_cache.kv.layout.state import MambaSubPoolSpec
from sglang.srt.mem_cache.layout.token_major import build_dense_views
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

PEER_LAYERS = (0, 3, 4, 7, 9, 12)
# The stage owns the peer's third to fifth layers of this sub-pool.
STAGE_LAYERS = (4, 7, 9)
FIRST = 2
SENTINEL = 0xAB


def _mha(layer_num, **kw):
    return MHASubPoolSpec(
        name="full",
        layer_num=layer_num,
        grow_direction="up",
        head_num=2,
        head_dim=40,
        store_dtype=torch.bfloat16,
        **kw,
    )


def _mxfp8(layer_num):
    return MHASubPoolSpec(
        name="full",
        layer_num=layer_num,
        grow_direction="up",
        head_num=1,
        head_dim=128,
        store_dtype=torch.uint8,
        kv_cache_dtype=torch.float8_e4m3fn,
        is_mxfp8=True,
    )


def _mla(layer_num):
    return MLASubPoolSpec(
        name="full",
        layer_num=layer_num,
        grow_direction="up",
        kv_lora_rank=64,
        qk_rope_head_dim=16,
        store_dtype=torch.bfloat16,
    )


def _mamba(layer_num, **kw):
    # A 42-byte conv row and a 60-byte temporal row both leave per-layer padding.
    return MambaSubPoolSpec(
        name="state",
        layer_num=layer_num,
        grow_direction="down",
        conv_state_shapes=((3, 7), (2, 5)),
        conv_dtype=torch.bfloat16,
        temporal_state_shape=(3, 5),
        temporal_dtype=torch.float32,
        **kw,
    )


def _copy(ranges, src: torch.Tensor, dst: torch.Tensor) -> None:
    for s, d, n in ranges.tolist():
        dst[d : d + n] = src[s : s + n]


def _dense_parts(spec, raw, rows):
    return {
        part.name: build_dense_views(
            raw, layout=spec.layout(), part_name=part.name, num_slots=rows
        )
        for part in spec.layout().parts
    }


def _state_parts(spec, raw, rows):
    views = spec.entry_layout().views(raw, rows, entry_bytes=spec.entry_bytes())
    return {name: list(view.unbind(0)) for name, view in views.items()}


class _Arena:
    """One sub-pool's band as raw bytes, with its per-layer part views."""

    def __init__(self, spec, rows: int, parts_of):
        self.spec = spec
        self.raw = torch.full((rows * spec.entry_bytes(),), SENTINEL, dtype=torch.uint8)
        self.parts = parts_of(spec, self.raw, rows)


class TestStageEntrySpans(CustomTestCase):
    def _check(self, make, parts_of, *, unit_tokens, src_units, dst_units, rows):
        stage = _Arena(make(len(STAGE_LAYERS)), rows, parts_of)
        peer = _Arena(make(len(PEER_LAYERS)), rows, parts_of)
        gen = torch.Generator().manual_seed(0)
        stage.raw.copy_(torch.randint(0, 256, stage.raw.shape, generator=gen))
        spans = stage_entry_spans(
            stage.spec,
            stage_layer_ids=STAGE_LAYERS,
            peer_layer_ids=PEER_LAYERS,
            unit_tokens=unit_tokens,
        )
        self.assertEqual(spans.dst_unit_bytes, unit_tokens * peer.spec.entry_bytes())

        _copy(spans.ranges(src_units, dst_units), stage.raw, peer.raw)

        offsets = np.arange(unit_tokens)
        src_rows = (np.asarray(src_units)[:, None] * unit_tokens + offsets).ravel()
        dst_rows = (np.asarray(dst_units)[:, None] * unit_tokens + offsets).ravel()
        untouched = sorted(set(range(rows)) - set(dst_rows.tolist()))
        for name, peer_layers in peer.parts.items():
            for layer, peer_view in enumerate(peer_layers):
                got = peer_view[dst_rows].contiguous().view(torch.uint8)
                if FIRST <= layer < FIRST + len(STAGE_LAYERS):
                    want = stage.parts[name][layer - FIRST][src_rows]
                    self.assertTrue(
                        torch.equal(got, want.contiguous().view(torch.uint8)),
                        f"{name} layer {layer}",
                    )
                else:
                    self.assertTrue(bool((got == SENTINEL).all()), f"{name} {layer}")
        entry = peer.spec.entry_bytes()
        rest = peer.raw.view(rows, entry)[untouched]
        self.assertTrue(bool((rest == SENTINEL).all()))

    def test_mha_pages(self):
        self._check(
            _mha,
            _dense_parts,
            unit_tokens=4,
            src_units=[3, 0],
            dst_units=[1, 5],
            rows=32,
        )

    def test_mxfp8_scales_ride_with_their_layer(self):
        self._check(
            _mxfp8,
            _dense_parts,
            unit_tokens=2,
            src_units=[2, 3],
            dst_units=[0, 6],
            rows=16,
        )

    def test_mla_pages(self):
        self._check(
            _mla, _dense_parts, unit_tokens=4, src_units=[1], dst_units=[6], rows=32
        )

    def test_mamba_slots_skip_padding(self):
        self._check(
            _mamba,
            _state_parts,
            unit_tokens=1,
            src_units=[5, 1, 2],
            dst_units=[0, 7, 3],
            rows=8,
        )

    def test_layers_must_be_a_run_of_the_peer(self):
        for stage_ids in ((4, 9, 12), (4, 7, 8), (12, 13, 14)):
            with self.subTest(stage_ids=stage_ids), self.assertRaises(ValueError):
                stage_entry_spans(
                    _mha(3),
                    stage_layer_ids=stage_ids,
                    peer_layer_ids=PEER_LAYERS,
                    unit_tokens=4,
                )

    def test_state_parts_off_the_sub_pool_layers_are_refused(self):
        """A per-slot part belongs to no stage, and a part with its own layer
        set would be placed at the sub-pool's layer offset; the peer's unit can
        still match through padding, so only refusing here catches it."""
        for extra in (
            TensorPartDecl(
                name="write_pos", shape=(4,), dtype=torch.int32, layer_ids=()
            ),
            TensorPartDecl(
                name="short_conv", shape=(12,), dtype=torch.bfloat16, layer_ids=(0,)
            ),
        ):
            with self.subTest(part=extra.name), self.assertRaises(ValueError):
                stage_entry_spans(
                    _mamba(3, extra_parts=(extra,)),
                    stage_layer_ids=STAGE_LAYERS,
                    peer_layer_ids=PEER_LAYERS,
                    unit_tokens=1,
                )


if __name__ == "__main__":
    unittest.main()

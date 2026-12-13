"""Declared parts placed by the three placement strategies (`kv/layout/unit.py`):
contract A's worked examples with a label, rows of mixed dtypes and odd widths
in both page layouts, the replicated balance, the order of a draft's rows, a
latent's value prefix, and the rows and parts they refuse."""

import unittest

import torch

from sglang.srt.mem_cache.kv.decl import (
    FP8_DS_MLA,
    FullLifetime,
    IndexKeyGeometry,
    MHAGeometry,
    MLAGeometry,
    MLARowFormat,
    PartDecl,
    RowFamily,
    RowGeometry,
    StateGeometry,
    WindowLifetime,
    kv_layer_decls,
    token_parts,
)
from sglang.srt.mem_cache.kv.layout.unit import (
    layer_major,
    replicated,
    rows_view,
    token_major,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

_P = 4


def _rows(name, row_shape, dtype=torch.uint8, page_grid=16):
    return RowGeometry(
        family=RowFamily(
            name=name, row_shape=row_shape, dtype=dtype, page_grid=page_grid
        )
    )


def _part(name, geometry, layer_ids=(), owner="target", token_replicas=1):
    return PartDecl(
        name=name,
        lifetime=FullLifetime(),
        geometry=geometry,
        layer_ids=layer_ids,
        owner=owner,
        token_replicas=token_replicas,
    )


def _mha(head_dim, v_head_dim):
    return MHAGeometry(
        head_num=1,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        kv_cache_dtype=torch.bfloat16,
    )


def _offsets(layout):
    """Each of the target's row types: its layers' offsets and row stride."""
    return {
        (rows.part, rows.family): (rows.layer_offsets, rows.row_stride)
        for rows in layout.types
        if rows.owner == "target"
    }


class TestContractA(CustomTestCase):
    """Contract A's unit: P = 4, one layer (7) of 16 B K and 32 B V rows, and
    a 32 B label declared beside every token."""

    def _parts(self):
        kv = _mha(head_dim=8, v_head_dim=16)
        (label,) = token_parts(
            kv_layer_decls(full_layer_ids=(7,), full_geometry=kv),
            name="label",
            geometry=_rows("label", (32,)),
        )
        return (_part("kv", kv, layer_ids=(7,)), label)

    def _addresses(self, layout, page=None):
        """Bytes of the K, V and label rows of tokens 3, 4 and 6, read through
        `rows_view`; with ``page``, of token 6 when its page is that one."""
        raw = torch.zeros(8 * layout.page_bytes, dtype=torch.uint8)

        def at(part, family, token, unit):
            rows = layout.rows(part=part, family=family)
            view = rows_view(
                raw=raw,
                layout=layout,
                rows=rows,
                layer=rows.layer_ids[0] if rows.layer_ids else None,
                pages=8,
            )
            return view[unit, token % _P].data_ptr() - raw.data_ptr()

        if page is not None:
            return at("kv", "k", 6, page)
        return {
            token: tuple(
                at(part, family, token, token // _P)
                for part, family in (("kv", "k"), ("kv", "v"), ("label", "label"))
            )
            for token in (3, 4, 6)
        }

    def test_token_major_entry(self):
        """96 B entries, K at 0, V at 16, the label at 48; a 384 B page."""
        layout = token_major(self._parts(), page_size=_P)
        self.assertEqual(layout.page_bytes, 384)
        self.assertEqual(
            self._addresses(layout),
            {3: (288, 304, 336), 4: (384, 400, 432), 6: (576, 592, 624)},
        )
        self.assertEqual(self._addresses(layout, page=5), 2112)

    def test_layer_major_page(self):
        """The K region at 0, V at 64, the label at 192; a 320 B page."""
        layout = layer_major(self._parts(), page_size=_P)
        self.assertEqual(layout.page_bytes, 320)
        self.assertEqual(
            self._addresses(layout),
            {3: (48, 160, 288), 4: (320, 384, 512), 6: (352, 448, 576)},
        )
        self.assertEqual(self._addresses(layout, page=5), 1632)

    def test_a_label_of_a_negative_dimension_is_refused(self):
        """A label of shape (-1, -8) multiplies to the 8 bytes of one of
        (8,), and would pad to a 256 B page, but a view takes no negative
        dimension: every strategy refuses it. A label of no dimensions is one
        byte, padded to 16 B as well, and placed."""
        kv = _mha(head_dim=8, v_head_dim=16)

        def parts(shape):
            return (
                _part("kv", kv, layer_ids=(7,)),
                _part("label", _rows("label", shape)),
            )

        for place in (token_major, layer_major):
            with (
                self.subTest(place.__name__),
                self.assertRaisesRegex(
                    ValueError, r"target label\.label rows have shape \(-1, -8\)"
                ),
            ):
                place(parts((-1, -8)), page_size=_P)
        layout = token_major(parts(()), page_size=_P)
        self.assertEqual(layout.page_bytes, 256)
        label = layout.rows(part="label", family="label")
        self.assertEqual((label.row_shape, label.layer_offsets), ((), (48,)))

    def test_token_parts_take_the_token_lifetimes(self):
        """A label goes beside the tokens of every full and window lifetime
        the target declares, never into a state slot."""
        decls = kv_layer_decls(
            full_layer_ids=(0,),
            full_geometry=_mha(8, 8),
            window_layer_ids=(1,),
            window_geometry=_mha(8, 8),
            window=32,
            state_layer_ids=(2,),
            state_geometry=StateGeometry(
                conv_state_shapes=((3, 8),),
                conv_dtype=torch.bfloat16,
                temporal_state_shape=(1, 4, 8),
                temporal_dtype=torch.float32,
            ),
        )
        parts = token_parts(decls, name="label", geometry=_rows("label", (32,)))
        self.assertEqual(
            [part.lifetime for part in parts],
            [FullLifetime(), WindowLifetime(window=32)],
        )


class TestRowWidths(CustomTestCase):
    """Rows of mixed dtypes and odd widths: 12 B of float32, 10 B of
    float16, 7 B of bytes."""

    def _parts(self):
        return (
            _part("f32", _rows("f32", (3,), torch.float32)),
            _part("f16", _rows("f16", (5,), torch.float16)),
            _part("u8", _rows("u8", (7,))),
        )

    def test_token_entries_pad_each_row(self):
        """Each row starts on a 16 B boundary of the entry, which is padded to
        32 B: 64 B entries, every row one entry from the next."""
        layout = token_major(self._parts(), page_size=_P)
        self.assertEqual(layout.page_bytes, _P * 64)
        self.assertEqual(
            _offsets(layout),
            {
                ("f32", "f32"): ((0,), 64),
                ("f16", "f16"): ((16,), 64),
                ("u8", "u8"): ((32,), 64),
            },
        )

    def test_layer_major_regions_pack(self):
        """Each region starts where the previous ended (48 B of float32 rows,
        40 B of float16 rows, 28 B of bytes), its rows a row apart; the page is
        rounded to 16 B."""
        layout = layer_major(self._parts(), page_size=_P)
        self.assertEqual(layout.page_bytes, 128)
        self.assertEqual(
            _offsets(layout),
            {
                ("f32", "f32"): ((0,), 12),
                ("f16", "f16"): ((48,), 10),
                ("u8", "u8"): ((88,), 7),
            },
        )

    def test_a_grid_rounds_the_page_not_the_region(self):
        """A family's page grid sets only the page stride: 160 B rows after a
        64 B region start at byte 64, a valid 16 B offset off their 160 B
        grid, and the 704 B the regions take round to an 800 B page."""
        layout = layer_major(
            (
                _part("a", _rows("a", (16,))),
                _part("b", _rows("b", (160,), page_grid=160)),
            ),
            page_size=_P,
        )
        self.assertEqual(layout.rows(part="b", family="b").layer_offsets, (64,))
        self.assertEqual(layout.page_bytes, 800)

    def test_a_region_starts_on_its_element_size(self):
        """A region of 8 B elements cannot start after 20 B of byte rows."""
        parts = (
            _part("u8", _rows("u8", (5,))),
            _part("f64", _rows("f64", (1,), torch.float64)),
        )
        with self.assertRaisesRegex(ValueError, "cannot start a region at byte 20"):
            layer_major(parts, page_size=_P)

    def test_index_keys_start_on_16_bytes(self):
        """The paged index kernels load keys and scales through TMA: FP8 keys
        after 20 B of byte rows are refused, though their element size would
        allow byte 20; after 32 B they start there."""
        keys = _part("keys", IndexKeyGeometry(index_head_dim=128), layer_ids=(0,))
        with self.assertRaisesRegex(ValueError, "cannot start a region at byte 20"):
            layer_major((_part("u8", _rows("u8", (5,))), keys), page_size=_P)
        layout = layer_major((_part("u8", _rows("u8", (8,))), keys), page_size=_P)
        self.assertEqual(
            layout.rows(part="keys", family="index_k").layer_offsets, (32,)
        )

    def test_kv_regions_start_on_16_bytes(self):
        """K, V and latent readers take regions starting on 16 B: an MHA part
        declared after 28 B of 7-byte label rows is refused, though its BF16
        elements would allow byte 28."""
        parts = (
            _part("label", _rows("label", (7,))),
            _part("kv", _mha(8, 8), layer_ids=(0,)),
        )
        with self.assertRaisesRegex(ValueError, "cannot start a region at byte 28"):
            layer_major(parts, page_size=_P)


class TestTargetRows(CustomTestCase):
    def test_target_kv_rows_are_whole_16_byte_units(self):
        """A target's 12 B K row is refused by every strategy; a draft's is
        padded to 16 B instead."""
        odd = _mha(head_dim=6, v_head_dim=8)
        for place in (token_major, layer_major):
            with self.subTest(strategy=place.__name__):
                with self.assertRaisesRegex(ValueError, "12-byte k row"):
                    place((_part("kv", odd, layer_ids=(0,)),), page_size=_P)
        with self.assertRaisesRegex(ValueError, "12-byte k row"):
            replicated(
                (
                    _part("kv", odd, layer_ids=(0,)),
                    _part("kv", _mha(8, 8), (0,), owner="draft.0", token_replicas=2),
                ),
                page_size=_P,
            )
        layout = token_major(
            (
                _part("kv", _mha(8, 8), layer_ids=(0,)),
                _part("kv", odd, layer_ids=(0,), owner="draft.0"),
            ),
            page_size=_P,
        )
        draft = layout.rows(part="kv", family="v", owner="draft.0")
        self.assertEqual(draft.layer_offsets, (48,))


class TestDomains(CustomTestCase):
    def test_a_strategy_refuses_parts_it_does_not_place(self):
        """Only the replicated strategy places a part repeated over DCP
        replicas, and it needs one such draft beside target rows placed once
        a token; a layer-major page holds no draft's rows."""
        kv = _part("kv", _mha(8, 8), layer_ids=(0,))
        draft = _part("kv", _mha(8, 8), (0,), owner="draft.0")
        repeated = _part("kv", _mha(8, 8), (0,), owner="draft.0", token_replicas=2)
        repeated_target = _part("kv", _mha(8, 8), (0,), token_replicas=2)
        refused = {
            "token-major replicas": (token_major, (kv, repeated), "repeats over 2"),
            "layer-major replicas": (layer_major, (kv, repeated), "repeats over 2"),
            "layer-major draft": (layer_major, (kv, draft), "holds no draft"),
            "no draft": (replicated, (kv,), "replicated strategy places"),
            "draft once a token": (
                replicated,
                (kv, draft),
                "replicated strategy places",
            ),
            "target repeated": (
                replicated,
                (repeated_target, repeated),
                "replicated strategy places",
            ),
        }
        for why, (place, parts, reason) in refused.items():
            with self.subTest(why), self.assertRaisesRegex(ValueError, reason):
                place(parts, page_size=_P)


class TestOrder(CustomTestCase):
    def test_draft_rows_go_part_by_part_then_family_by_family(self):
        """A draft's row types follow its parts in declaration order, each
        part's families in turn over the runners writing it: both runners' K
        rows, their V rows, then their labels. A draft part declared before
        the target's is still placed after them."""
        kv = _part("kv", _mha(8, 8), layer_ids=(0,))
        drafts = [
            _part(name, geometry, layer_ids, owner=f"draft.{runner}")
            for name, geometry, layer_ids in (
                ("kv", _mha(8, 8), (0,)),
                ("label", _rows("label", (16,)), ()),
            )
            for runner in (0, 1)
        ]
        layout = token_major((drafts[0], kv, *drafts[1:]), page_size=_P)
        self.assertEqual(
            [(rows.owner, rows.part, rows.family) for rows in layout.types],
            [
                ("target", "kv", "k"),
                ("target", "kv", "v"),
                ("draft.0", "kv", "k"),
                ("draft.1", "kv", "k"),
                ("draft.0", "kv", "v"),
                ("draft.1", "kv", "v"),
                ("draft.0", "label", "label"),
                ("draft.1", "label", "label"),
            ],
        )
        self.assertEqual(
            layout.rows(part="kv", family="k", owner="draft.0").layer_offsets, (32,)
        )


class TestLatentRows(CustomTestCase):
    def test_a_latent_names_its_value_prefix_unless_stored_with_scales(self):
        """A plain latent row's value read takes its first kv_lora_rank
        elements, which its rows state wherever they are placed. An
        fp8_ds_mla row holds the value quantized, its scales after it, so no
        prefix is the value and its rows state none."""
        plain = MLAGeometry(
            kv_lora_rank=16, qk_rope_head_dim=8, kv_cache_dtype=torch.bfloat16
        )
        stored = MLAGeometry(
            kv_lora_rank=128,
            qk_rope_head_dim=8,
            kv_cache_dtype=torch.float8_e4m3fn,
            row_format=MLARowFormat(name=FP8_DS_MLA, row_bytes=160),
            layer_major=True,
        )
        for geometry, place, width in (
            (plain, token_major, 16),
            (plain, layer_major, 16),
            (stored, layer_major, None),
        ):
            with self.subTest(strategy=place.__name__, width=width):
                layout = place((_part("kv", geometry, layer_ids=(0,)),), page_size=_P)
                rows = layout.rows(part="kv", family="kv")
                self.assertEqual(rows.value_width, width)


class TestReplicated(CustomTestCase):
    def test_ties_go_by_family_before_layer(self):
        """Two replicas, two target layers of equal 64 B K and V rows and a
        draft of 32 B K and V rows: every target row ties on size, so they
        go by family, then layer. The two layers' K rows open the two
        prefixes and their V rows follow, K at bytes 0 and 192 and V at 64 and
        256 of a 384 B entry; taking layers before families would put K at 0
        and 64 with the same sizes."""
        target = _part("kv", _mha(32, 32), layer_ids=(0, 1))
        draft = _part("kv", _mha(16, 16), (0,), owner="draft.0", token_replicas=2)
        layout = replicated((target, draft), page_size=_P)
        self.assertEqual(layout.page_bytes, _P * 384)
        self.assertEqual(
            _offsets(layout),
            {("kv", "k"): ((0, 192), 384), ("kv", "v"): ((64, 256), 384)},
        )
        self.assertEqual(
            [rows.layer_offsets for rows in layout.types if rows.owner == "draft.0"],
            [(128,), (160,)],
        )

    def test_a_label_fills_a_shorter_replica_prefix(self):
        """Two replicas, target K 96 B and V 32 B, a 32 B draft: the target's
        rows balance over the replicas' prefixes (K in the first, V in the
        second), the draft follows the longer one, and each replica takes a
        128 B stride. A 32 B label takes the second prefix before V, so the
        entry stays 256 B while V moves from byte 128 to 160."""
        target = _part("kv", _mha(head_dim=48, v_head_dim=16), layer_ids=(0,))
        draft = _part("kv", _mha(8, 8), (0,), owner="draft.0", token_replicas=2)
        label = _part("label", _rows("label", (32,)))
        plain = replicated((target, draft), page_size=_P)
        labelled = replicated((target, label, draft), page_size=_P)
        for layout in (plain, labelled):
            self.assertEqual(layout.page_bytes, _P * 256)
            self.assertEqual(
                [
                    (rows.layer_offsets, rows.row_stride, rows.rows_per_page)
                    for rows in layout.types
                    if rows.owner == "draft.0"
                ],
                [((96,), 128, 2 * _P), ((112,), 128, 2 * _P)],
            )
        self.assertEqual(
            _offsets(plain), {("kv", "k"): ((0,), 256), ("kv", "v"): ((128,), 256)}
        )
        self.assertEqual(
            _offsets(labelled),
            {
                ("kv", "k"): ((0,), 256),
                ("kv", "v"): ((160,), 256),
                ("label", "label"): ((128,), 256),
            },
        )


if __name__ == "__main__":
    unittest.main()

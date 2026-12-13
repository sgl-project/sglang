"""The DSA page of a unified layer-major sub-pool: every layer's FP8 latent
rows, then one index-key blob per indexer layer, padded to whole rows and whole
token entries.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import (
    FP8_DS_MLA,
    INDEX_K_PART,
    INDEX_K_SCALE,
    FullLayerParts,
    IndexKeyGeometry,
    MHAGeometry,
    MLAGeometry,
    MLARowFormat,
    StateGeometry,
    kv_layer_decls,
)
from sglang.srt.mem_cache.kv.layout.mla import LayerMajorMLAView, MLAView
from sglang.srt.mem_cache.kv.layout.unit import LAYER_MAJOR, TOKEN_MAJOR
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import setup_allocator_context

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_PAGE = 4


def _rows(row_bytes=32, kv_lora_rank=8):
    return MLAGeometry(
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=8,
        kv_cache_dtype=torch.float8_e4m3fn,
        row_format=MLARowFormat(name=FP8_DS_MLA, row_bytes=row_bytes, scale_ue8m0=True),
    )


def _decls(*, full=(0, 2, 4), index=(0, 4), rows=None, state=(1, 3)):
    return kv_layer_decls(
        full_layer_ids=full,
        full_geometry=rows or _rows(),
        full_layer_parts=(
            FullLayerParts(
                layer_ids=index,
                geometry=IndexKeyGeometry(index_head_dim=128),
            ),
        ),
        state_layer_ids=state,
        state_geometry=StateGeometry(
            conv_state_shapes=((3, 8),),
            conv_dtype=torch.bfloat16,
            temporal_state_shape=(1, 4, 8),
            temporal_dtype=torch.float32,
        ),
    )


class TestPageArithmetic(CustomTestCase):
    def test_stored_rows_need_the_layer_major_layout(self):
        rows = MLAGeometry(
            kv_lora_rank=8,
            qk_rope_head_dim=8,
            kv_cache_dtype=torch.float8_e4m3fn,
            row_format=MLARowFormat(name=FP8_DS_MLA, row_bytes=32),
        )
        decls = kv_layer_decls(
            full_layer_ids=(0,),
            full_geometry=rows,
            state_layer_ids=(1,),
            state_geometry=StateGeometry(
                conv_state_shapes=((3, 8),),
                conv_dtype=torch.bfloat16,
                temporal_state_shape=(1, 4, 8),
                temporal_dtype=torch.float32,
            ),
        )
        with self.assertRaisesRegex(ValueError, "layer_major"):
            plan_kv_storage(decls, page_size=_PAGE)

    def test_a_layer_major_page_keeps_plain_rows_for_the_paged_view(self):
        """Packed FP8 rows with block scales have a layer-major reader of their
        own (`LayerMajorMLAView`); plain rows on a layer-major page are read by
        page through `MLAView`. The builder picks the view by the rows'
        format."""
        _, storage = _build(
            kv_layer_decls(full_layer_ids=(0,), full_geometry=_PLAIN), page_size=16
        )
        view = storage.view("full")
        self.assertIs(type(view), MLAView)
        self.assertTrue(view.paged_kv_only)


def _latent_decls(
    *, rope=0, row_bytes=528, row_format=FP8_DS_MLA, dtype=torch.float8_e4m3fn
):
    """One layer of 512 latent values and ``rope`` RoPE values, stored as
    ``row_bytes`` B rows of ``row_format`` (528 B `fp8_ds_mla` rows: 512 FP8
    values and four FP32 scales), and its indexer's 128-wide FP8 keys."""
    return kv_layer_decls(
        full_layer_ids=(0,),
        full_geometry=MLAGeometry(
            kv_lora_rank=512,
            qk_rope_head_dim=rope,
            kv_cache_dtype=dtype,
            row_format=MLARowFormat(name=row_format, row_bytes=row_bytes),
        ),
        full_layer_parts=(
            FullLayerParts(
                layer_ids=(0,), geometry=IndexKeyGeometry(index_head_dim=128)
            ),
        ),
    )


def _build(decls, *, page_size):
    """Plan, size and build ``decls`` (full layers only) on the CPU, as a plan
    that runs: the build context's default."""
    setup_allocator_context()
    plan = plan_kv_storage(decls, page_size=page_size, layer_major={"full"})
    sized = size_plan(
        plan,
        KVSizingInputs(
            full_tokens=4 * page_size,
            state_slots=0,
            max_running_requests=2,
            context_len=64,
            req_to_token_row_width=64,
            alignment=1,
        ),
    )
    return plan, build_kv_storage(
        plan,
        sized,
        UnifiedBuildContext(
            device="cpu",
            start_layer=0,
            end_layer=1,
            enable_memory_saver=False,
            need_sort=False,
            max_num_reqs=2,
        ),
    )


class TestTheLatentRowsAPlanAdmits(CustomTestCase):
    """The planner admits latent rows by the check of the view that reads
    them (`latent_rows_refusal`), so what no view reads is refused before an
    arena is built, and what one reads is planned."""

    def test_a_page_without_rope_keeps_its_layout(self):
        """FlashMLA reads a zero RoPE width as `V32_NO_ROPE`, and the page is
        the one R2 planned at `1de2c722dc`: 16 latent rows of 528 B at byte
        0, the keys' 16 rows of 128 B at 8,448 and their 16 scales of 4 B at
        10,496, 10,560 B a page. `LayerMajorMLAView` reads the rows, with no
        RoPE part."""
        plan, storage = _build(_latent_decls(), page_size=16)
        layout = plan.unit_layout("full")
        self.assertEqual((layout.strategy, layout.page_bytes), (LAYER_MAJOR, 10560))
        self.assertEqual(
            [
                (rows.part, rows.family, rows.layer_offsets, rows.row_stride)
                for rows in layout.types
            ],
            [
                ("kv", "kv", (0,), 528),
                (INDEX_K_PART, INDEX_K_PART, (8448,), 128),
                (INDEX_K_PART, INDEX_K_SCALE, (10496,), 4),
            ],
        )
        self.assertEqual({rows.rows_per_page for rows in layout.types}, {16})
        view = storage.view("full")
        self.assertIs(type(view), LayerMajorMLAView)
        self.assertEqual(
            (view.qk_rope_head_dim, view.kv_cache_dim, view.page_bytes),
            (0, 528, 10560),
        )

    def test_plain_rows_keep_needing_a_rope_part(self):
        """Plain latent rows are read from token entries (`MLAView`), whose
        RoPE part is written and read apart: a zero RoPE width is refused at
        planning, as R2's plain sub-pool refused it. A negative RoPE width or
        no latent values are no latent rows at all."""
        plain = kv_layer_decls(
            full_layer_ids=(0,),
            full_geometry=MLAGeometry(
                kv_lora_rank=512, qk_rope_head_dim=0, kv_cache_dtype=torch.bfloat16
            ),
        )
        with self.assertRaisesRegex(
            ValueError,
            "'full': target part 'kv' on layers \\[0\\]: plain latent rows need "
            "a positive RoPE width; got qk_rope_head_dim=0",
        ):
            plan_kv_storage(plain, page_size=16)
        for kv_lora_rank, rope in ((512, -1), (0, 64)):
            with (
                self.subTest(kv_lora_rank=kv_lora_rank, rope=rope),
                self.assertRaisesRegex(ValueError, "a nonnegative RoPE width"),
            ):
                MLAGeometry(
                    kv_lora_rank=kv_lora_rank,
                    qk_rope_head_dim=rope,
                    kv_cache_dtype=torch.bfloat16,
                )

    def test_an_unread_format_is_refused_before_the_arena(self):
        """A row format no view reads (`fp8_unknown`, 528 B rows with a RoPE
        part) is refused at planning, with the reason `LayerMajorMLAView`
        gives, and no `KVArena` is built."""
        from unittest.mock import patch

        from sglang.srt.mem_cache.kv import build

        decls = _latent_decls(rope=64, row_format="fp8_unknown")
        with self.assertRaises(ValueError) as viewed:
            LayerMajorMLAView(
                arena=None,
                sub_pool="full",
                layout=None,
                geometry=decls[0].parts[0].geometry,
                model_layer_ids=(0,),
            )
        reason = str(viewed.exception)
        self.assertEqual(
            reason,
            "layer-major latent rows are plain or stored in the 'fp8_ds_mla' "
            "row format; got 'fp8_unknown'",
        )
        with patch.object(build, "KVArena") as arena:
            with self.assertRaises(ValueError) as planned:
                _build(decls, page_size=16)
            arena.assert_not_called()
        self.assertEqual(
            str(planned.exception),
            f"sub-pool 'full': target part 'kv' on layers [0]: {reason}",
        )

    def test_a_plan_that_runs_holds_rows_its_writer_fills(self):
        """A plan built to run is refused before its arena unless the
        `fp8_ds_mla` writer (`quantize_k_cache_separate`) fills its rows:
        FP8 latent values in 128-value tiles, a RoPE part of 0 or 64 values,
        and rows of `fp8_ds_mla_row_width` bytes. 512/0/528 and 512/64/656
        build. Refused, with no `KVArena` built: 512/32/592, which plans an
        11,840 B page but whose RoPE part the writer refuses; 512/64/528,
        whose 528 B stride the writer's 656 B record overruns; and BF16
        values. The small arithmetic page (`_decls`: 8 latent and 8 RoPE
        values in 32 B rows) runs nowhere: only a fixture writing its bytes
        itself builds it (`layout_only`, as `TestViewsOverTheArena`)."""
        from unittest.mock import patch

        from sglang.srt.mem_cache.kv import build

        for rope, row_bytes in ((0, 528), (64, 656)):
            with self.subTest(rope=rope, row_bytes=row_bytes):
                _, storage = _build(
                    _latent_decls(rope=rope, row_bytes=row_bytes), page_size=16
                )
                self.assertEqual(storage.view("full").kv_cache_dim, row_bytes)
        self.assertEqual(
            plan_kv_storage(
                _latent_decls(rope=32, row_bytes=592),
                page_size=16,
                layer_major={"full"},
            )
            .unit_layout("full")
            .page_bytes,
            11840,
        )
        prefix = (
            "sub-pool 'full': target part 'kv' on layers \\[0\\]: 'fp8_ds_mla' rows "
        )
        for decls, reason in (
            (
                _latent_decls(rope=32, row_bytes=592),
                "encode a RoPE part of 0 or 64 values; got qk_rope_head_dim=32",
            ),
            (
                _latent_decls(rope=64, row_bytes=528),
                "of 512 latent and 64 RoPE values are 656 B; the format declares 528 B",
            ),
            (
                _latent_decls(rope=64, row_bytes=656, dtype=torch.bfloat16),
                "encode float8_e4m3fn latent values; got torch.bfloat16",
            ),
        ):
            with (
                self.subTest(reason),
                patch.object(build, "KVArena") as arena,
            ):
                with self.assertRaisesRegex(ValueError, prefix + reason):
                    _build(decls, page_size=16)
                arena.assert_not_called()
        setup_allocator_context()
        plan = plan_kv_storage(_decls(), page_size=_PAGE, layer_major={"full"})
        with self.assertRaisesRegex(
            ValueError, "whole 128-value tiles; got kv_lora_rank=8"
        ):
            build.check_writers(plan)

    def test_the_shared_builder_checks_writers_unless_told(self):
        """The shared builder (`build_declared_bundle`) builds as serving
        does: 512 latent and 64 RoPE values declared at 528 B are refused
        before any `KVArena`. Only a caller whose declarations are an
        arithmetic shape says so (``layout_only``), as the golden's synthetic
        DSA trunk does (`test_unified_layout_golden`)."""
        from unittest.mock import patch

        from sglang.srt.mem_cache.kv import build
        from sglang.test.unified_allocator_fixtures import build_declared_bundle

        setup_allocator_context()
        with patch.object(build, "KVArena") as arena:
            with self.assertRaisesRegex(
                ValueError, "are 656 B; the format declares 528 B"
            ):
                build_declared_bundle(
                    _latent_decls(rope=64, row_bytes=528),
                    page_size=16,
                    full_tokens=64,
                    layer_major=frozenset({"full"}),
                )
            arena.assert_not_called()


_PLAIN = MLAGeometry(kv_lora_rank=8, qk_rope_head_dim=8, kv_cache_dtype=torch.bfloat16)
_MHA_ROWS = MHAGeometry(
    head_num=2, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16
)
_SPARSE_CONFIG = SimpleNamespace(
    architectures=["DeepseekV32ForCausalLM"], index_topk=2048
)
_DENSE_CONFIG = SimpleNamespace(architectures=["DeepseekV2ForCausalLM"])


class TestTheConfiguratorsPlan(CustomTestCase):
    def _plan(self, decls, *, hf_config, mode="auto", dcp_size=1, window=False):
        """The configurator's plan of ``decls`` for a model of ``hf_config``
        under --unified-memory-page-layout ``mode``: an MLA model, or an MHA
        model with sliding-window layers (``window``)."""
        from unittest.mock import patch

        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
        from sglang.srt.runtime_context import get_context, get_parallel

        cfg = KVCacheConfigurator.__new__(KVCacheConfigurator)
        cfg.page_size = _PAGE
        cfg.use_mla_backend = not window
        cfg.model_config = SimpleNamespace(
            hf_config=hf_config, has_asymmetric_kv=False, is_hybrid_swa=window
        )
        with (
            get_context().override_server_args(unified_memory_page_layout=mode),
            get_parallel().override(attn_dcp_size=dcp_size),
            patch.object(KVCacheConfigurator, "_kv_layer_decls", return_value=decls),
        ):
            return cfg._plan_unified(None)

    def test_a_sparse_attention_model_stays_layer_major(self):
        """Under auto the configurator lays a sparse-attention (DSA) model's
        full sub-pool out layer by layer, the only layout its readers take,
        and a dense MLA model's token by token."""
        for decls, hf_config, strategy in (
            (_decls(), _SPARSE_CONFIG, LAYER_MAJOR),
            (_decls(rows=_PLAIN, index=()), _DENSE_CONFIG, TOKEN_MAJOR),
        ):
            with self.subTest(strategy=strategy):
                plan = self._plan(decls, hf_config=hf_config)
                self.assertEqual(plan.unit_layout("full").strategy, strategy)

    def test_the_layout_is_the_model_s_on_every_stage(self):
        """Two pipeline stages of one sparse-attention model, one holding
        indexer layers and one not, lay their full sub-pool out alike: the
        layout follows the model's rows. Resolving it from the parts a stage
        declares (its indexer keys) would lay the second stage out otherwise."""
        for name, decls in (
            ("with indexer layers", _decls(full=(0, 2), index=(0,), state=(1,))),
            ("without", _decls(full=(4, 6), index=(), state=(5,))),
        ):
            with self.subTest(stage=name):
                plan = self._plan(decls, hf_config=_SPARSE_CONFIG)
                self.assertEqual(plan.unit_layout("full").strategy, LAYER_MAJOR)

    def test_a_named_layout_reaches_the_planner(self):
        """--unified-memory-page-layout names the layout of every token
        sub-pool, a dense model's latent rows included; decode context
        parallelism, which no layer-major page serves yet, is refused."""
        plain = _decls(rows=_PLAIN, index=())
        for mode, strategy in (
            ("token-major", TOKEN_MAJOR),
            ("layer-major", LAYER_MAJOR),
        ):
            with self.subTest(mode=mode):
                plan = self._plan(plain, hf_config=_DENSE_CONFIG, mode=mode)
                self.assertEqual(plan.unit_layout("full").strategy, strategy)
        self._plan(plain, hf_config=_DENSE_CONFIG, mode="token-major", dcp_size=2)
        with self.assertRaisesRegex(ValueError, "decode context parallelism"):
            self._plan(plain, hf_config=_DENSE_CONFIG, mode="layer-major", dcp_size=2)

    def test_a_window_model_lays_both_sub_pools_out_alike(self):
        """A sliding-window model's full and window sub-pools take the named
        layout together: under layer-major both are laid out layer by layer,
        so a window sub-pool never keeps token entries beside layer-major
        full pages."""
        decls = kv_layer_decls(
            full_layer_ids=(0, 2),
            full_geometry=_MHA_ROWS,
            window_layer_ids=(1, 3),
            window_geometry=_MHA_ROWS,
            window=8,
        )
        for mode, strategy in (
            ("token-major", TOKEN_MAJOR),
            ("layer-major", LAYER_MAJOR),
        ):
            with self.subTest(mode=mode):
                plan = self._plan(
                    decls, hf_config=_DENSE_CONFIG, mode=mode, window=True
                )
                self.assertEqual(
                    {s.name: plan.unit_layout(s.name).strategy for s in plan.sub_pools},
                    {"full": strategy, "window_8": strategy},
                )


class TestViewsOverTheArena(CustomTestCase):
    def _storage(self):
        setup_allocator_context()
        plan = plan_kv_storage(_decls(), page_size=_PAGE, layer_major={"full"})
        sized = size_plan(
            plan,
            KVSizingInputs(
                full_tokens=64,
                state_slots=4,
                max_running_requests=2,
                context_len=64,
                req_to_token_row_width=64,
                alignment=1,
            ),
        )
        storage = build_kv_storage(
            plan,
            sized,
            UnifiedBuildContext(
                device="cpu",
                start_layer=0,
                end_layer=5,
                enable_memory_saver=False,
                need_sort=False,
                max_num_reqs=2,
                state_cache_params=SimpleNamespace(layers=(1, 3)),
                # 32 B rows of 8 latent and 8 RoPE values, no writer's.
                layout_only=True,
            ),
        )
        return plan, storage

    def test_rows_and_blobs_land_in_their_page(self):
        """Every layer's rows of a page and every index blob occupy disjoint
        bytes inside that page's unit of the arena, where the layer-major
        rule puts them: the latent rows of layers 0, 2 and 4, four of 32 B
        each, at 0, 128 and 256; then per indexer layer (0, 4) its four key
        rows of 128 B and its four scale rows of 4 B, keys at 384 and 912,
        scales at 896 and 1,424; 1,440 B a page, a multiple of the 32 B row
        grid. The index kernels find a blob's scales 4 x 128 = 512 B into it."""
        plan, storage = self._storage()
        page_bytes = 1440
        layout = plan.unit_layout("full")
        self.assertEqual(layout.page_bytes, page_bytes)
        self.assertEqual(
            [
                layout.rows(part=INDEX_K_PART, family=family).layer_offsets
                for family in (INDEX_K_PART, INDEX_K_SCALE)
            ],
            [(384, 912), (896, 1424)],
        )
        pool = storage.allocator.get_kvcache()
        arena = storage.view("full")._arena
        raw = arena.raw
        raw.zero_()
        first = arena.first_entry("full") // _PAGE + 1
        stamp, expected = 1, {}
        for page in range(first, first + 3):
            for index, layer in enumerate((0, 2, 4)):
                rows = pool.get_key_buffer(layer).view(torch.uint8)
                for slot in range(_PAGE):
                    rows[page, slot] = stamp
                    start = page * page_bytes + index * _PAGE * 32 + slot * 32
                    expected[stamp] = range(start, start + 32)
                    stamp += 1
            for keys, layer in ((384, 0), (912, 4)):
                blob = pool.get_index_k_with_scale_buffer(layer)
                self.assertEqual(blob.stride(0), page_bytes)
                blob[page, :512] = stamp
                blob[page, 512:] = stamp + 1
                start = page * page_bytes + keys
                expected[stamp] = range(start, start + 512)
                expected[stamp + 1] = range(start + 512, start + 528)
                stamp += 2
        for value, span in expected.items():
            self.assertTrue(
                bool((raw[span.start : span.stop] == value).all()), f"stamp {value}"
            )
        self.assertEqual(int((raw != 0).sum()), sum(map(len, expected.values())))


if __name__ == "__main__":
    unittest.main()

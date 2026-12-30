"""Exact BF16 contracts for the Ascend 910C and 950 vision paths."""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=60, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=60, suite="nightly-acc-test-4-npu-a5", nightly=True)


# The processor maps a 2400 x 1700 image to this complete-tile grid.
_LARGE_GRID_PATCHES = 78 * 110


@torch.inference_mode()
def _make_tower(test, *, fused):
    from sglang.srt.environ import envs
    from sglang.srt.hardware_backend.npu.dsv4.vision_tower import AscendViT
    from sglang.srt.model_loader.utils import set_default_torch_dtype
    from sglang.srt.runtime_context import get_parallel

    args = SimpleNamespace(
        vision_dim=1024,
        vision_inter_dim=2816,
        vision_n_heads=16,
        vision_n_layers=1,
        vision_rope_theta=10000,
        vision_patch_size=14,
    )
    with (
        get_parallel().override(tp_group=None, tp_size=1),
        envs.SGLANG_NPU_VIT_FUSION.override(fused),
        envs.SGLANG_NPU_VIT_GRAPH_CAPACITY.override(0),
        patch(
            "sglang.srt.layers.attention.vision.get_mm",
            return_value=SimpleNamespace(mm_attention_backend="ascend_attn"),
        ),
        set_default_torch_dtype(torch.bfloat16),
    ):
        tower = AscendViT(args).eval()
    # Parallel projections leave their weights uninitialized before loading.
    rng = torch.Generator().manual_seed(1214)
    for p in tower.parameters():
        if p.ndim == 2:
            p.normal_(std=p.shape[1] ** -0.5, generator=rng)
        elif p.dtype == torch.bfloat16:
            p.zero_()
    tower.npu()
    test.assertEqual(tower.fused_blocks is not None, fused)
    test.assertTrue(tower.can_pack_images())
    if not fused:
        with tower.norm.register_forward_hook(lambda *args: None):
            test.assertFalse(tower.can_pack_images())
    return tower, args, rng


@torch.inference_mode()
def _check_packed_tower(test, *, fused):
    tower, args, rng = _make_tower(test, fused=fused)
    # Short unequal grids can change the first MLP matmul on 910C.
    # Transposed grids have equal lengths but different rotary coordinates.
    for grids in (
        [(8, 8), (8, 16)],
        [(34, 46), (46, 34)],
        [(30, 34), (34, 46), (46, 34)],
    ):
        patches = [
            torch.randn(
                h * w,
                3 * args.vision_patch_size**2,
                dtype=torch.bfloat16,
                generator=rng,
            ).npu()
            for h, w in grids
        ]
        expected = tuple(tower(x, *grid) for x, grid in zip(patches, grids))
        actual = tower.forward_packed(patches, grids)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _replay_shard(lengths, rows, *tensors):
    """Check each local contribution before supplying the reference peer rows."""
    reference = iter(tensors)

    def gather(local, *, out=None):
        full = next(reference)
        torch.testing.assert_close(local, full[rows], rtol=0, atol=0)
        return full if out is None else out.copy_(full)

    return SimpleNamespace(rows=rows, lengths=lengths, gather=Mock(side_effect=gather))


class TestNativeVision(unittest.TestCase):
    @torch.inference_mode()
    def test_native_shard_matches_full_image(self):
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch22

        if not is_npu_arch22():
            self.skipTest("Only 910C exchanges native K/V")

        tower, args, rng = _make_tower(self, fused=False)
        # The 2400 x 1700 grid has an uneven tail. A 1050 x 1050 grid also
        # catches output projection rounding changes on interior shards.
        for h, w, rank, packed in [(78, 110, 3, False), (75, 75, 1, True)]:
            with self.subTest(grid=(h, w), rank=rank):
                self._check_native_shard(tower, args, rng, h, w, rank, packed)

    def _check_native_shard(self, tower, args, rng, h, w, rank, packed):
        from sglang.srt.hardware_backend.npu.dsv4 import vision_tower
        from sglang.srt.hardware_backend.npu.dsv4.vision import _query_lengths

        patches = torch.randn(
            h * w, 3 * args.vision_patch_size**2, dtype=torch.bfloat16, generator=rng
        ).npu()
        lengths = _query_lengths(h * w, args.vision_dim, 4)
        start = sum(lengths[:rank])
        rows = slice(start, start + lengths[rank])
        inputs = tower.prepare_grids(((h, w),), patches.device)
        with (
            patch.object(vision_tower, "_attend", wraps=vision_tower._attend) as attend,
            patch.object(tower.norm, "forward", wraps=tower.norm.forward) as norm,
        ):
            expected = tower._run_blocks(patches, *inputs)
        _, _, k, v, *_ = attend.call_args.args
        kv = (k.flatten(1), v.flatten(1))
        if packed:
            kv = (torch.cat(kv, dim=1),)
        shard = _replay_shard(lengths, rows, *kv, norm.call_args.args[0])
        actual = tower._run_blocks(patches, *inputs, shard=shard)
        self.assertEqual(shard.gather.call_count, len(kv) + 1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_rotary_matches_half_split_reference(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision_tower import (
            _rotary_tables,
            _split_rotary,
        )
        from sglang.srt.models.deepseek_v41_vit import apply_rotary, get_vision_cos_sin

        rng = torch.Generator().manual_seed(1214)
        for h, w in ((17, 23), (78, 110)):
            with self.subTest(grid=(h, w)):
                cos, sin = get_vision_cos_sin(h, w, 32, 10000.0)
                cos, sin = cos.npu(), sin.npu()
                qkv = torch.randn(
                    h * w, 3, 16, 64, generator=rng, dtype=torch.bfloat16
                ).npu()
                q, k, v = qkv.unbind(1)
                q_out, k_out, v_out = _split_rotary(
                    qkv.flatten(1), q.shape[1], *_rotary_tables(cos, sin)
                )
                torch.testing.assert_close(v_out, v, rtol=0, atol=0)
                for x, actual in ((q, q_out), (k, k_out)):
                    torch.testing.assert_close(
                        actual, apply_rotary(x, cos, sin), rtol=0, atol=0
                    )

    @torch.inference_mode()
    def test_patch_order_and_rounding_without_resize(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision_preprocess import (
            materialize_image_npu,
            normalize_patches,
        )

        # Include every byte value and cross both patch boundaries.
        p = 14
        h, w = 2 * p, 3 * p
        pixels = torch.arange(h * w * 3).to(torch.uint8).view(h, w, 3)
        plan = dict(height=h, width=w, resize_h=h, resize_w=w, patch_size=p)
        patches = torch.stack(
            [
                pixels[y : y + p, x : x + p].permute(2, 0, 1)
                for y in range(0, h, p)
                for x in range(0, w, p)
            ]
        )
        actual = materialize_image_npu(pixels.npu(), plan)
        torch.testing.assert_close(
            actual.cpu(), normalize_patches(patches), rtol=0, atol=0
        )

    @torch.inference_mode()
    def test_resized_patches_match_pillow(self):
        import numpy as np
        from PIL import Image

        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4.vision_preprocess import (
            IMAGE_PAD_VALUE,
            materialize_image_npu,
            normalize_patches,
            pack_rgb_patches,
        )

        # Cover both axes, one unchanged axis, and a padded RGB canvas with
        # a partial final word. Sharp edges exercise bicubic saturation.
        rng = np.random.default_rng(1214)
        for h, w in [(13, 19), (13, 31), (25, 19), (25, 31), (1, 1)]:
            with self.subTest(height=h, width=w):
                pixels = rng.integers(0, 2, (h, w, 3), dtype=np.uint8) * 255
                image = Image.fromarray(pixels).resize(
                    (19, 13), Image.Resampling.BICUBIC
                )
                canvas = Image.new("RGB", (21, 15), (IMAGE_PAD_VALUE,) * 3)
                canvas.paste(image, (1, 1))
                plan = dict(
                    height=15,
                    width=21,
                    top=1,
                    left=1,
                    resize_h=13,
                    resize_w=19,
                    patch_size=3,
                )
                expected = normalize_patches(
                    pack_rgb_patches(torch.from_numpy(np.array(canvas)), 3)
                )
                rgb = torch.from_numpy(pixels).npu()
                for fused in (False, True):
                    with (
                        self.subTest(fused=fused),
                        envs.SGLANG_NPU_VIT_FUSION.override(fused),
                    ):
                        actual = materialize_image_npu(rgb, plan)
                        torch.testing.assert_close(
                            actual.cpu(), expected, rtol=0, atol=0
                        )

    @torch.inference_mode()
    def test_resize_rounding_at_pixel_boundaries(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision_preprocess import (
            _PIL_PRECISION_BITS,
            _PIL_ROUNDING_BIAS,
            _round_pixels,
        )

        # Probe both sides of each half-integer, including clipping to uint8.
        scale = 1 << _PIL_PRECISION_BITS
        edges = torch.arange(-1, 257, dtype=torch.int32) * scale - _PIL_ROUNDING_BIAS
        acc = edges[:, None] + torch.arange(-1, 2, dtype=torch.int32)
        expected = ((acc + _PIL_ROUNDING_BIAS) >> _PIL_PRECISION_BITS).clamp(0, 255)
        for arch22 in (False, True):
            actual = _round_pixels(acc.npu(), arch22)
            torch.testing.assert_close(actual.cpu(), expected.byte(), rtol=0, atol=0)

    @torch.inference_mode()
    def test_native_packed_norm_matches_independent_reductions(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision_tower import _vision_norm
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch22
        from sglang.srt.models.deepseek_v41_vit import _rms_norm

        width = 1024
        rng = torch.Generator().manual_seed(1214)
        layer = _rms_norm(width).npu()
        layer.weight.copy_(torch.randn(width, generator=rng).npu())
        for sizes in ([512, 512], [513, 768, 769]):
            x = torch.randn(sum(sizes), width, generator=rng)
            x *= (torch.randn(x.shape, generator=rng) * 2.3).exp()
            x = x.bfloat16().npu()
            expected = torch.cat([layer(part) for part in x.split(sizes)])
            torch.testing.assert_close(
                _vision_norm(layer, x, None if is_npu_arch22() else sizes),
                expected,
                rtol=0,
                atol=0,
            )

    def test_native_packed_tower_matches_independent_images(self):
        _check_packed_tower(self, fused=False)

    @torch.inference_mode()
    def test_byte_normalization(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision_preprocess import (
            normalize_patches,
        )

        # Include both sides of the gray padding value and both endpoints.
        pixels = torch.arange(256, dtype=torch.uint8)
        expected = ((pixels.float() / 255 - 0.5) * 2).bfloat16()
        actual = normalize_patches(pixels.npu())
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


class TestVisionBlocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.hardware_backend.npu.dsv4.vision import _load_fused_blocks

        if _load_fused_blocks() is None:
            raise unittest.SkipTest("requires sgl-kernel-npu vision operators")

    def test_fused_packed_tower_matches_independent_images(self):
        _check_packed_tower(self, fused=True)

    def setUp(self):
        self.rng = torch.Generator().manual_seed(1214)

    def rand(self, *shape, dtype=torch.bfloat16):
        return torch.randn(*shape, generator=self.rng, dtype=dtype).npu()

    @torch.inference_mode()
    def test_replicated_attention_projections(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision_blocks import _project
        from sglang.srt.layers.linear import QKVParallelLinear, RowParallelLinear
        from sglang.srt.runtime_context import get_parallel

        self.enterContext(get_parallel().override(tp_group=None))
        width, heads = 1024, 16
        options = {"params_dtype": torch.bfloat16, "parallel_group": "replicated"}
        x = self.rand(127, width)
        for layer in (
            QKVParallelLinear(width, width // heads, heads, **options),
            RowParallelLinear(width, width, bias=True, **options),
        ):
            layer = layer.npu()
            layer.weight.copy_(self.rand(*layer.weight.shape))
            layer.bias.copy_(self.rand(*layer.bias.shape))
            expected, _ = layer(x)
            torch.testing.assert_close(_project(layer, x), expected, rtol=0, atol=0)

            # A hook can change the result even with ordinary BF16 weights.
            with layer.register_forward_hook(lambda mod, args, out: (-out[0], out[1])):
                torch.testing.assert_close(
                    _project(layer, x), -expected, rtol=0, atol=0
                )

    def test_local_projections_preserve_layer_hooks(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision_tower import (
            supports_local_projections,
        )
        from sglang.srt.layers.linear import QKVParallelLinear, RowParallelLinear
        from sglang.srt.runtime_context import get_parallel

        self.enterContext(get_parallel().override(tp_group=None))
        width, heads, intermediate = 1024, 16, 2816
        qkv = QKVParallelLinear(
            width, width // heads, heads, parallel_group="replicated"
        )
        mlp = SimpleNamespace(
            w1=torch.nn.Linear(width, 2 * intermediate, bias=False),
            w2=torch.nn.Linear(intermediate, width, bias=False),
        )
        proj = RowParallelLinear(width, width, parallel_group="replicated")
        block = SimpleNamespace(attn=SimpleNamespace(qkv_proj=qkv, proj=proj), mlp=mlp)
        self.assertTrue(supports_local_projections([block]))
        for layer in (qkv, proj, mlp.w1, mlp.w2):
            with layer.register_forward_hook(lambda mod, args, out: out):
                self.assertFalse(supports_local_projections([block]))

        # A later block with a different MLP width must veto the entire plan.
        narrower = SimpleNamespace(
            w1=torch.nn.Linear(width, 2 * width, bias=False),
            w2=torch.nn.Linear(width, width, bias=False),
        )
        other = SimpleNamespace(attn=block.attn, mlp=narrower)
        self.assertFalse(supports_local_projections([block, other]))

    @torch.inference_mode()
    def test_local_context_matches_full_grid_projection(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision import _query_lengths
        from sglang.srt.hardware_backend.npu.dsv4.vision_blocks import _attention
        from sglang.srt.hardware_backend.npu.dsv4.vision_tower import (
            _attend,
            _RowAttention,
        )

        # Changing the row count of this projection can change BF16 rounding.
        tokens, heads, dim = 82 * 84, 16, 64
        width = heads * dim
        q, k, v = (self.rand(tokens, heads, dim) for _ in range(3))
        weight, bias = self.rand(width, width), self.rand(width)
        attn = SimpleNamespace(
            softmax_scale=None,
            proj=lambda x: (torch.nn.functional.linear(x, weight, bias), None),
        )
        ends = [tokens]
        context = _attend(attn, q, k, v, ends, ends)
        full = torch.nn.functional.linear(context, weight, bias)
        start = 0
        lengths = _query_lengths(tokens, width, 4)
        for length in lengths:
            rows = slice(start, start + length)
            grid = torch.zeros_like(full)
            shard = _replay_shard(lengths, rows, k.flatten(1), v.flatten(1))
            project = Mock(return_value=(q[rows], k[rows], v[rows]))
            project.shard = shard
            project.attend = _RowAttention(shard, grid, heads)
            out = _attention(attn, q[rows], project, [length], ends, grid)
            torch.testing.assert_close(out, full[rows], rtol=0, atol=0)
            start += length

    @torch.inference_mode()
    def test_grouped_projections_match_full_grid(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision import _query_lengths
        from sglang.srt.hardware_backend.npu.dsv4.vision_blocks import (
            _MAX_LOCAL_OUTPUT_ROWS,
            _MIN_LOCAL_DOWN_ROWS,
            _MIN_LOCAL_OUTPUT_ROWS,
            _MIN_LOCAL_QKV_ROWS,
        )
        from sglang.srt.hardware_backend.npu.dsv4.vision_tower import _grouped_linear
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch22

        if not is_npu_arch22():
            self.skipTest("Only the 910C path uses grouped vision projections")

        width, intermediate = 1024, 2816
        for inputs, outputs, bias in (
            (width, width, True),
            (width, 3 * width, True),
            (width, 2 * intermediate, False),
            (intermediate, width, False),
        ):
            layer = torch.nn.Linear(
                inputs, outputs, bias=bias, dtype=torch.bfloat16
            ).npu()
            layer.weight.copy_(self.rand(outputs, inputs))
            if bias:
                layer.bias.copy_(self.rand(outputs))
            grids = (82 * 84, _LARGE_GRID_PATCHES)
            if inputs == outputs:
                grids = (
                    _MIN_LOCAL_OUTPUT_ROWS,
                    _MIN_LOCAL_OUTPUT_ROWS + 1,
                    _LARGE_GRID_PATCHES,
                    _MAX_LOCAL_OUTPUT_ROWS,
                )
            elif outputs == 3 * width:
                grids += (_MIN_LOCAL_QKV_ROWS, _MIN_LOCAL_QKV_ROWS + 1)
            elif inputs == intermediate:
                grids += (_MIN_LOCAL_DOWN_ROWS, _MIN_LOCAL_DOWN_ROWS + 1)
            for tokens in grids:
                x = self.rand(tokens, inputs)
                ref = layer(x)
                lengths = _query_lengths(tokens, width, 8)
                for local, expected in zip(x.split(lengths), ref.split(lengths)):
                    actual = _grouped_linear(layer, local)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_local_projection_exchanges_key_and_value_together(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision import _query_lengths
        from sglang.srt.hardware_backend.npu.dsv4.vision_blocks import (
            _LocalVisionQKV,
            split_qkv_rope,
        )
        from sglang.srt.hardware_backend.npu.dsv4.vision_tower import _attend
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch22

        if not is_npu_arch22():
            self.skipTest("Only 910C exchanges projected K/V")

        tokens, heads, dim = _LARGE_GRID_PATCHES, 16, 64
        width = heads * dim
        layer = torch.nn.Linear(width, 3 * width, dtype=torch.bfloat16).npu()
        attn = SimpleNamespace(
            qkv_proj=layer,
            q_size=width,
            num_attention_heads_per_partition=heads,
            softmax_scale=None,
        )
        x = self.rand(tokens, width)
        angle = self.rand(tokens, 1, dim // 2, dtype=torch.float32)
        cos, sin = angle.cos(), angle.sin()
        buffers = tuple(x.new_empty(tokens, heads, dim) for _ in range(3))
        q, k, v = split_qkv_rope(
            layer(x), cos.view(tokens, -1), sin.view(tokens, -1), out=buffers
        )
        # Take the uneven last shard to check the row offset and K/V ordering.
        lengths = _query_lengths(tokens, width, 8)
        rows = slice(sum(lengths[:-1]), tokens)
        packed = torch.cat((k.flatten(1), v.flatten(1)), dim=1)
        shard = _replay_shard(lengths, rows, packed)
        grid = torch.zeros_like(x)
        project = _LocalVisionQKV(attn, grid, cos, sin, shard)
        local = project(attn, x[rows])
        for result, ref in zip(local, (q[rows], k[rows], v[rows]), strict=True):
            torch.testing.assert_close(result, ref, rtol=0, atol=0)
        ends = [tokens]
        project.attend(attn, *local, [lengths[-1]], ends)
        shard.gather.assert_called_once()
        expected = _attend(attn, q[rows], k, v, [lengths[-1]], ends)
        torch.testing.assert_close(grid[rows], expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_head_exchange_with_uneven_rows(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision import _query_lengths
        from sglang.srt.hardware_backend.npu.dsv4.vision_blocks import (
            _HeadParallelQKV,
            split_qkv_rope,
        )
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch22

        if not is_npu_arch22():
            self.skipTest("Only 910C exchanges attention heads")

        tokens, heads, dim, peers = _LARGE_GRID_PATCHES, 16, 64, 4
        width = heads * dim
        lengths = _query_lengths(tokens, width, peers)
        rows = slice(sum(lengths[:-1]), tokens)
        layer = torch.nn.Linear(width, 3 * width, dtype=torch.bfloat16).npu()
        attn = SimpleNamespace(
            qkv_proj=layer, q_size=width, num_attention_heads_per_partition=heads
        )
        x = self.rand(tokens, width)
        angle = self.rand(tokens, dim // 2, dtype=torch.float32)
        cos, sin = angle.cos(), angle.sin()
        qkv = layer(x)
        outputs = tuple(x.new_empty(tokens, heads, dim) for _ in range(3))
        expected = split_qkv_rope(qkv, cos, sin, out=outputs)

        # Emulate the last peer using the original projection as the source.
        per_peer = width // peers
        chunks = qkv.view(tokens, 3, width).split(per_peer, dim=-1)
        context = self.rand(tokens, width)
        parts = context.split(per_peer, dim=-1)
        group = Mock()

        def exchange_qkv(out, send, counts, *, group):
            self.assertEqual(counts, [[n * 3 * per_peer] * peers for n in lengths])
            torch.testing.assert_close(
                send, torch.stack([c[rows] for c in chunks]), rtol=0, atol=0
            )
            out.copy_(chunks[-1].flatten(1))

        def exchange_context(out, send, counts, *, group):
            self.assertEqual(counts, [[n * per_peer for n in lengths]] * peers)
            torch.testing.assert_close(send, parts[-1], rtol=0, atol=0)
            out.copy_(torch.stack([p[rows] for p in parts]))

        shard = SimpleNamespace(
            rows=rows,
            lengths=lengths,
            group=group,
            head_exchange=Mock(side_effect=exchange_qkv),
        )
        project = _HeadParallelQKV(attn, x, cos, sin, shard)
        for result, ref in zip(project(attn, x[rows]), expected, strict=True):
            torch.testing.assert_close(
                result, ref[:, -heads // peers :], rtol=0, atol=0
            )
        shard.head_exchange.side_effect = exchange_context
        with patch(
            "sglang.srt.hardware_backend.npu.dsv4.vision_blocks._attend",
            return_value=parts[-1].contiguous(),
        ):
            project.attend(attn, *project.outputs, [tokens], [tokens])
        torch.testing.assert_close(x[rows], context[rows], rtol=0, atol=0)

    @torch.inference_mode()
    def test_sharded_query_projection(self):
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        if not is_npu_arch35():
            self.skipTest("Only Ascend 950 reprojects the remote KV rows")

        from sglang.srt.hardware_backend.npu.dsv4.vision_blocks import VisionQKV
        from sglang.srt.layers.linear import QKVParallelLinear

        width, heads = 1024, 16
        projection = QKVParallelLinear(
            width,
            width // heads,
            heads,
            params_dtype=torch.bfloat16,
            parallel_group="replicated",
        ).npu()
        projection.weight.copy_(self.rand(3 * width, width))
        projection.bias.copy_(self.rand(3 * width))
        attn = SimpleNamespace(
            qkv_proj=projection, q_size=width, num_attention_heads_per_partition=heads
        )
        # First, middle and last ranks exercise both empty and nonempty
        # remote regions, including boundaries inside a rotary tile.
        for lengths, rank in [
            ((63, 64), 0),
            ((64,) * 4, 2),
            ((68, 68, 68, 69), 1),
            ((256, 257), 1),
        ]:
            n = sum(lengths)
            start = sum(lengths[:rank])
            rows = slice(start, start + lengths[rank])
            x = self.rand(n, width)
            angle = self.rand(n, 1, 32, dtype=torch.float32)
            for copies in (1, 2):
                tables = [t.repeat(1, 1, 1, copies) for t in (angle.cos(), angle.sin())]
                full_input = x.clone()
                work = Mock()
                next_x = self.rand(n, width)
                work.wait.side_effect = partial(full_input.copy_, next_x)
                shard = SimpleNamespace(
                    rows=rows,
                    lengths=lengths,
                    graph_plan=None,
                    gather_async=Mock(return_value=(full_input, work)),
                )
                project = VisionQKV(attn, full_input, *tables, shard)
                # Use a separate workspace for the full-projection reference.
                reference = VisionQKV(attn, x, *tables, shard)
                method = Mock(wraps=projection.quant_method)
                for full in (x, next_x):
                    with patch.object(projection, "quant_method", method):
                        expected = reference(attn, full)
                        method.apply.assert_called_with(
                            projection, full, projection.bias
                        )

                    local = full_input if full is x else full[rows]
                    with patch.object(
                        projection, "forward", side_effect=AssertionError
                    ):
                        actual = project(attn, local)
                    if full is x:
                        shard.gather_async.assert_not_called()
                        buffers = actual
                    else:
                        shard.gather_async.assert_called_once_with(
                            local, out=full_input
                        )
                        work.wait.assert_called_once_with()
                    for result, target, buffer in zip(
                        actual, expected, buffers, strict=True
                    ):
                        self.assertIs(result, buffer)
                        self.assertTrue(result.is_contiguous())
                        torch.testing.assert_close(result, target, rtol=0, atol=0)

    @torch.inference_mode()
    def test_sharded_norm_preserves_full_grid_reduction(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision import _query_lengths
        from sglang.srt.hardware_backend.npu.dsv4.vision_blocks import ResidualNorm
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch22

        width = 1024
        norm = SimpleNamespace(
            weight=self.rand(width, dtype=torch.float32), variance_epsilon=1e-6
        )
        for tokens, ranks in [
            (64 * 48, 8),
            (65 * 49, 8),
            (75 * 75, 4),
            (_LARGE_GRID_PATCHES, 4),
            (8639, 2),
            (8641, 4),
            (8642, 2),
            (8643, 4),
        ]:
            x, branch = self.rand(tokens, width), self.rand(tokens, width)
            fp = (x + branch).float()
            inv = torch.rsqrt(
                fp.square().mean(-1, keepdim=True) + norm.variance_epsilon
            )
            expected = (fp * inv * norm.weight).bfloat16()
            start = 0
            for length in _query_lengths(tokens, width, ranks):
                rows = slice(start, start + length)
                if is_npu_arch22():
                    residual = ResidualNorm(x[rows], slice(None), [slice(None)])
                else:
                    residual = ResidualNorm(x, rows, [slice(None)])
                _, actual = residual(x[rows], branch[rows], norm)
                torch.testing.assert_close(actual, expected[rows], rtol=0, atol=0)
                start += length

    @torch.inference_mode()
    def test_residual_and_fp32_weight(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision_blocks import ResidualNorm

        for rows, width in [
            (7, 64),
            (1, 512),
            (768, 512),
            (769, 512),
            (137, 1024),
            (512, 1024),
            (513, 1024),
            (1540, 1024),
            (3456, 1024),
            (_LARGE_GRID_PATCHES, 1024),
        ]:
            norm = SimpleNamespace(
                weight=self.rand(width, dtype=torch.float32), variance_epsilon=1e-6
            )
            x, branch = self.rand(rows, width), self.rand(rows, width)
            # A wide dynamic range exposes FP32 reduction changes that can
            # survive BF16 rounding on either side of a tile boundary.
            if rows in (512, 513, 768, 769):
                x *= (self.rand(rows, width, dtype=torch.float32) * 2.3).exp()
                branch *= 0.03
            update = ResidualNorm(x, slice(None), [slice(None)])
            expected_residual = x
            for _ in range(2):
                expected_residual = expected_residual + branch
                fp = expected_residual.float()
                inv = torch.rsqrt(
                    fp.square().mean(-1, keepdim=True) + norm.variance_epsilon
                )
                expected = (fp * inv * norm.weight).bfloat16()
                x, actual = update(x, branch, norm)
                torch.testing.assert_close(x, expected_residual, rtol=0, atol=0)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_packed_norm_matches_independent_images(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision_blocks import ResidualNorm

        # Two complete tiles can select a different reduction when packed.
        # Also cover unequal grids and an image too short for calibration.
        width = 1024
        for first, second in [(512, 512), (34 * 46, 28 * 55), (34 * 46, 32)]:
            with self.subTest(first=first, second=second):
                images = [slice(0, first), slice(first, first + second)]
                x = self.rand(first + second, width)
                x *= (self.rand(*x.shape, dtype=torch.float32) * 2.3).exp()
                branch = self.rand(*x.shape) * 0.03
                norm = SimpleNamespace(
                    weight=self.rand(width, dtype=torch.float32), variance_epsilon=1e-6
                )
                update = ResidualNorm(x, slice(None), images)
                _, actual = update(x, branch, norm)
                for image in images:
                    fp = (x[image] + branch[image]).float()
                    inv = torch.rsqrt(
                        fp.square().mean(-1, keepdim=True) + norm.variance_epsilon
                    )
                    expected = (fp * inv * norm.weight).bfloat16()
                    torch.testing.assert_close(actual[image], expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

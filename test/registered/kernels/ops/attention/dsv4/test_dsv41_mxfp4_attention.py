"""Stored-byte sparse attention oracle and DSPARK-shaped graph replay guards.

These cases distinguish reader/operator error from source quantization loss.
The oracle interprets literal physical bytes and computes attention in FP64;
it does not call the production MXFP4 decoder or attention implementation.
"""

import math
import unittest

import torch

from sglang.kernels.ops.attention.dsv4.mxfp4_kv_cache.attention import (
    dsv41_mxfp4_decode,
    dsv41_mxfp4_prefill,
)
from sglang.kernels.ops.attention.dsv4.mxfp4_kv_cache.format import (
    make_dsv41_mxfp4_views,
)
from sglang.kernels.ops.kvcache.dsv41_mxfp4_store import dsv41_mxfp4_store_kv
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=240, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


def _decode_literal_rows(raw):
    """Independent UE8M0/32 + E2M1 byte interpretation, including code-zero scale."""
    raw = raw.cpu()
    packed = raw[:, :224].to(torch.int64)
    code = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(-1, 448)
    table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
    magnitude = table[code & 7]
    sign = torch.where(code & 8 == 0, 1.0, -1.0)
    exponent = raw[:, 224:238].to(torch.float64) - 127
    scale = torch.exp2(exponent).repeat_interleave(32, dim=-1)
    nope = magnitude * sign * scale
    nope = torch.where(
        raw[:, 224:238].repeat_interleave(32, dim=-1) == 255, float("nan"), nope
    )
    rope = raw[:, 240:368].contiguous().view(torch.bfloat16).to(torch.float64)
    return torch.cat((nope, rope), dim=-1)


def _oracle(
    q,
    keys,
    indices,
    lengths,
    sink,
    *,
    extra_keys=None,
    extra_indices=None,
    extra_lengths=None,
    softmax_scale=512**-0.5,
    active_rows=None,
    inv_rope=None,
):
    q, indices, lengths = q.cpu().double(), indices.cpu(), lengths.cpu()
    sink = None if sink is None else sink.cpu().double()
    if extra_indices is not None:
        extra_indices, extra_lengths = extra_indices.cpu(), extra_lengths.cpu()
    out = torch.zeros_like(q)
    live = len(q) if active_rows is None else max(0, min(len(q), int(active_rows)))
    for row in range(live):
        selected = []
        for values, slots, counts in (
            (keys, indices, lengths),
            (extra_keys, extra_indices, extra_lengths),
        ):
            if values is None:
                continue
            count = max(0, min(slots.shape[1], int(counts[row])))
            slot = slots[row, :count].long()
            slot = slot[(slot >= 0) & (slot < len(values))]
            selected.append(values[slot])
        kv = torch.cat(selected)
        if not len(kv):
            continue
        logits = (q[row] @ kv.T) * softmax_scale
        if sink is None:
            probabilities = logits.softmax(dim=-1)
        else:
            # A zero-valued virtual key per head, appended once after both
            # streams. Handle infinite sinks without inf-inf softmax NaNs.
            denominator_logits = torch.cat((logits, sink[: q.shape[1], None]), dim=1)
            probabilities = denominator_logits.softmax(dim=-1)[:, :-1]
            probabilities[sink[: q.shape[1]] == float("inf")] = 0
        out[row] = probabilities @ kv
    out = out.bfloat16()
    if inv_rope is not None:
        freqs, positions = inv_rope[0].cpu().double(), inv_rope[1].cpu()
        for row in range(live):
            pos = int(positions[row])
            if not 0 <= pos < len(freqs):
                out[row].zero_()
                continue
            x = out[row, :, 448:].float()
            cos, sin = freqs[pos, 0::2].float(), freqs[pos, 1::2].float()
            # Match model's one rounded sine product before the cosine FMA.
            even, odd = x[:, 0::2], x[:, 1::2]
            result = torch.empty_like(x)
            result[:, 0::2] = (
                even.double() * cos.double() + (odd * sin).double()
            ).float()
            result[:, 1::2] = (
                odd.double() * cos.double() + (-even * sin).double()
            ).float()
            out[row, :, 448:] = result.bfloat16()
    return out


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip is not None, "ROCm required"
)
class TestDSV41MXFP4Attention(CustomTestCase):
    def setUp(self):
        if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"):
            self.skipTest("gfx950 required")
        torch.manual_seed(913)

    @staticmethod
    def _literal_cache(rows):
        # Wider backing forces the reader to honor physical row strides. The
        # reserved bytes and external guard region are deliberately nonzero.
        raw = torch.full((rows, 384), 0xA5, dtype=torch.uint8)
        raw[:, :224] = torch.randint(0, 256, (rows, 224), dtype=torch.uint8)
        raw[:, 224:238] = torch.randint(123, 130, (rows, 14), dtype=torch.uint8)
        raw[:, 240:368] = torch.randn(rows, 64).bfloat16().view(torch.uint8)
        device = raw.cuda()
        return raw, device, make_dsv41_mxfp4_views(device[:, :368])

    def test_two_sparse_streams_tails_head_padding_and_inverse_rope_match_bytes(self):
        """Wrong nibble order, scale width, slot stride or RoPE rounding changes output."""
        cpu_k, backing_k, cache = self._literal_cache(97)
        cpu_e, backing_e, extra = self._literal_cache(43)
        q = torch.randn((7, 19, 528), dtype=torch.bfloat16, device="cuda")[:, :, :512]
        q.mul_(0.2)
        indices = torch.randint(-3, 102, (7, 141), device="cuda")[:, :137]
        indices[3, :64] = -1
        indices[3, 64] = 1
        lengths = torch.tensor([-2, 0, 1, 65, 64, 137, 1000], device="cuda")
        extra_indices = torch.randint(-4, 48, (7, 70), device="cuda")[:, :67]
        extra_lengths = torch.tensor([5, 0, 67, 1, -1, 12, 1000], device="cuda")
        sink = torch.linspace(-9, 9, 19, device="cuda")
        sink[0], sink[-1] = -float("inf"), float("inf")
        angles = torch.randn(11, 32, device="cuda")
        freqs = torch.stack((angles.cos(), angles.sin()), dim=-1).reshape(11, 64)
        positions = torch.tensor([0, 1, 10, 4, 7, 2, 8], device="cuda")
        expected = _oracle(
            q,
            _decode_literal_rows(cpu_k[:, :368]),
            indices,
            lengths,
            sink,
            extra_keys=_decode_literal_rows(cpu_e[:, :368]),
            extra_indices=extra_indices,
            extra_lengths=extra_lengths,
            inv_rope=(freqs, positions),
        )
        for operation in (dsv41_mxfp4_prefill, dsv41_mxfp4_decode):
            with self.subTest(operation=operation.__name__):
                guard = torch.full((7, 19, 528), 93, dtype=q.dtype, device="cuda")
                out = guard[:, :, :512]
                returned = operation(
                    q,
                    cache,
                    indices,
                    lengths,
                    sink,
                    extra_cache=extra,
                    extra_indices=extra_indices,
                    extra_lengths=extra_lengths,
                    inv_rope=(freqs, positions),
                    out=out,
                )
                self.assertEqual(returned.data_ptr(), out.data_ptr())
                torch.testing.assert_close(out.cpu(), expected, rtol=0.015, atol=0.02)
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue(
                    torch.equal(
                        guard[:, :, 512:], torch.full_like(guard[:, :, 512:], 93)
                    )
                )
        self.assertTrue(torch.equal(backing_k.cpu(), cpu_k))
        self.assertTrue(torch.equal(backing_e.cpu(), cpu_e))

    def test_decode_single_split_still_reads_the_extra_stream(self):
        """Split and one-program decode must both read the compressed stream."""
        from sglang.kernels.ops.attention.dsv4.mxfp4_kv_cache import attention_hip

        cpu_k, _, cache = self._literal_cache(40)
        cpu_e, _, extra = self._literal_cache(30)
        q = (torch.randn((3, 32, 512), device="cuda") * 0.2).bfloat16()
        indices = torch.randint(0, 40, (3, 64), device="cuda", dtype=torch.int32)
        lengths = torch.tensor([64, 10, 1], device="cuda", dtype=torch.int32)
        extra_indices = torch.randint(0, 30, (3, 96), device="cuda", dtype=torch.int32)
        extra_lengths = torch.tensor([96, 0, 50], device="cuda", dtype=torch.int32)
        sink = torch.zeros(32, device="cuda")
        expected = _oracle(
            q,
            _decode_literal_rows(cpu_k[:, :368]),
            indices,
            lengths,
            sink,
            extra_keys=_decode_literal_rows(cpu_e[:, :368]),
            extra_indices=extra_indices,
            extra_lengths=extra_lengths,
        )
        original = attention_hip._DECODE_SPLIT_TARGET
        try:
            for target in (1, 512):
                attention_hip._DECODE_SPLIT_TARGET = target
                with self.subTest(target=target):
                    out = dsv41_mxfp4_decode(
                        q,
                        cache,
                        indices,
                        lengths,
                        sink,
                        extra_cache=extra,
                        extra_indices=extra_indices,
                        extra_lengths=extra_lengths,
                    )
                    torch.testing.assert_close(
                        out.cpu(), expected, rtol=0.015, atol=0.02
                    )
        finally:
            attention_hip._DECODE_SPLIT_TARGET = original

    def test_full_head_tile_epilogue_on_one_kv_buffer(self):
        """4096-row prefill and unsplit compressed decode stage all 16 heads of a tile."""
        from sglang.kernels.ops.attention.dsv4.mxfp4_kv_cache import attention_hip

        cpu_k, _, cache = self._literal_cache(300)
        cpu_e, _, extra = self._literal_cache(200)
        rows, heads = 4096, 32
        q = (torch.randn((rows, heads, 512), device="cuda") * 0.2).bfloat16()
        indices = torch.randint(0, 300, (rows, 128), device="cuda", dtype=torch.int32)
        lengths = torch.randint(1, 129, (rows,), device="cuda", dtype=torch.int32)
        extra_indices = torch.randint(
            0, 200, (rows, 64), device="cuda", dtype=torch.int32
        )
        extra_lengths = torch.randint(0, 65, (rows,), device="cuda", dtype=torch.int32)
        sink = torch.linspace(-2, 2, heads, device="cuda")
        angles = torch.randn(rows, 32, device="cuda")
        freqs = torch.stack((angles.cos(), angles.sin()), dim=-1).reshape(rows, 64)
        positions = torch.arange(rows, device="cuda")
        keys = _decode_literal_rows(cpu_k[:, :368])
        extra_keys = _decode_literal_rows(cpu_e[:, :368])

        def check(operation, n):
            expected = _oracle(
                q[:n],
                keys,
                indices[:n],
                lengths[:n],
                sink,
                extra_keys=extra_keys,
                extra_indices=extra_indices[:n],
                extra_lengths=extra_lengths[:n],
                inv_rope=(freqs, positions[:n]),
            )
            out = operation(
                q[:n],
                cache,
                indices[:n],
                lengths[:n],
                sink,
                extra_cache=extra,
                extra_indices=extra_indices[:n],
                extra_lengths=extra_lengths[:n],
                inv_rope=(freqs, positions[:n]),
            )
            torch.testing.assert_close(out.cpu(), expected, rtol=0.015, atol=0.02)

        self.assertEqual(attention_hip.prefill_splits(rows, heads, 128, 64), 1)
        check(dsv41_mxfp4_prefill, rows)
        original = attention_hip._DECODE_SPLIT_TARGET
        try:
            attention_hip._DECODE_SPLIT_TARGET = 1
            self.assertEqual(attention_hip.decode_splits(64, heads, 128, 64), 1)
            check(dsv41_mxfp4_decode, 64)
        finally:
            attention_hip._DECODE_SPLIT_TARGET = original

    def test_split_and_unsplit_round_to_bf16_before_inverse_rope(self):
        """Two equal keys, RoPE pair (1, 0), zero logits and sink, angle 1."""
        from sglang.kernels.ops.attention.dsv4.mxfp4_kv_cache import attention_hip

        def one_key_cache():
            raw = torch.zeros((1, 368), dtype=torch.uint8)
            raw[:, 224:238] = 127
            rope = torch.zeros((1, 64), dtype=torch.bfloat16)
            rope[0, 0] = 1
            raw[:, 240:368] = rope.view(torch.uint8)
            return make_dsv41_mxfp4_views(raw.cuda())

        heads = 16
        q = torch.zeros((1, heads, 512), device="cuda", dtype=torch.bfloat16)
        indices = torch.zeros((1, 64), device="cuda", dtype=torch.int32)
        lengths = torch.ones(1, device="cuda", dtype=torch.int32)
        sink = torch.zeros(heads, device="cuda")
        freqs = torch.zeros((1, 64), device="cuda")
        freqs[0, 0::2] = 1
        freqs[0, 0] = math.cos(1.0)
        freqs[0, 1] = math.sin(1.0)
        positions = torch.zeros(1, device="cuda", dtype=torch.int32)
        kwargs = dict(
            extra_cache=one_key_cache(),
            extra_indices=indices,
            extra_lengths=lengths,
            inv_rope=(freqs, positions),
        )
        # Attention gives 2/3 at dim 448 (BF16 0.66796875); rotating that by
        # cos(1) gives 0.361328125, rotating FP32 2/3 first gives 0.359375.
        expected = torch.zeros((1, heads, 512), dtype=torch.bfloat16)
        expected[..., 448] = 0.361328125
        expected[..., 449] = (torch.tensor(-0.66796875) * freqs[0, 1].cpu()).bfloat16()
        originals = (
            attention_hip._DECODE_SPLIT_TARGET,
            attention_hip._PREFILL_SPLIT_TARGET,
        )
        try:
            for target in (1, 512):
                attention_hip._DECODE_SPLIT_TARGET = target
                attention_hip._PREFILL_SPLIT_TARGET = target
                for operation, splits in (
                    (dsv41_mxfp4_decode, attention_hip.decode_splits),
                    (dsv41_mxfp4_prefill, attention_hip.prefill_splits),
                ):
                    with self.subTest(operation=operation.__name__, target=target):
                        self.assertEqual(splits(1, heads, 64, 64) > 1, target == 512)
                        out = operation(
                            q, one_key_cache(), indices, lengths, sink, **kwargs
                        )
                        self.assertEqual(out[0, 0, 448].item(), 0.361328125)
                        self.assertTrue(torch.equal(out.cpu(), expected))
        finally:
            (
                attention_hip._DECODE_SPLIT_TARGET,
                attention_hip._PREFILL_SPLIT_TARGET,
            ) = originals

    def test_live_locations_fold_padding_holes_and_short_or_long_metadata(self):
        """In-kernel padding: rows past metadata or with location <= 0 write zero."""
        cpu_k, _, cache = self._literal_cache(50)
        cpu_e, _, extra = self._literal_cache(20)
        q = (torch.randn((9, 32, 512), device="cuda") * 0.2).bfloat16()
        keys = _decode_literal_rows(cpu_k[:, :368])
        extra_keys = _decode_literal_rows(cpu_e[:, :368])
        sink = torch.zeros(32, device="cuda")
        for rows, loc_rows in ((6, 9), (12, 7)):
            indices = torch.randint(0, 50, (rows, 64), device="cuda")
            lengths = torch.randint(1, 65, (rows,), device="cuda")
            extra_indices = torch.randint(0, 20, (rows, 32), device="cuda")
            extra_lengths = torch.randint(0, 33, (rows,), device="cuda")
            locations = torch.arange(1, loc_rows + 1, device="cuda")
            locations[2] = 0
            locations[4] = -5
            live = min(9, rows, loc_rows)
            keep = torch.zeros(9, dtype=torch.bool)
            keep[:live] = locations[:live].cpu() > 0

            def padded(t, fill, live=live):
                tail = torch.full((9 - live, *t.shape[1:]), fill, dtype=t.dtype)
                return torch.cat((t[:live].cpu(), tail))

            expected = _oracle(
                q,
                keys,
                padded(indices, -1),
                padded(lengths, 0) * keep,
                sink,
                extra_keys=extra_keys,
                extra_indices=padded(extra_indices, -1),
                extra_lengths=padded(extra_lengths, 0) * keep,
            )
            for operation in (dsv41_mxfp4_prefill, dsv41_mxfp4_decode):
                with self.subTest(rows=rows, operation=operation.__name__):
                    out = torch.full_like(q, 7)
                    operation(
                        q,
                        cache,
                        indices,
                        lengths,
                        sink,
                        extra_cache=extra,
                        extra_indices=extra_indices,
                        extra_lengths=extra_lengths,
                        live_locations=locations,
                        out=out,
                    )
                    torch.testing.assert_close(
                        out.cpu(), expected, rtol=0.015, atol=0.02
                    )
                    self.assertTrue(
                        torch.equal(
                            out[~keep.cuda()], torch.zeros_like(out[~keep.cuda()])
                        )
                    )

    def test_zero_row_metadata_stays_in_bounds_and_writes_zeros(self):
        """Empty metadata must not be loaded for any query row."""
        _, _, cache = self._literal_cache(8)
        _, _, extra = self._literal_cache(8)
        q = (torch.randn((9, 32, 512), device="cuda") * 0.2).bfloat16()
        for dtype in (torch.int32, torch.int64):
            indices = torch.empty((0, 64), dtype=dtype, device="cuda")
            lengths = torch.empty((0,), dtype=dtype, device="cuda")
            extra_indices = torch.empty((0, 32), dtype=dtype, device="cuda")
            extra_lengths = torch.empty((0,), dtype=dtype, device="cuda")
            locations = torch.empty((0,), dtype=dtype, device="cuda")
            for operation in (dsv41_mxfp4_prefill, dsv41_mxfp4_decode):
                with self.subTest(dtype=dtype, operation=operation.__name__):
                    out = torch.full_like(q, 7)
                    operation(
                        q,
                        cache,
                        indices,
                        lengths,
                        None,
                        extra_cache=extra,
                        extra_indices=extra_indices,
                        extra_lengths=extra_lengths,
                        live_locations=locations,
                        out=out,
                    )
                    self.assertTrue(torch.equal(out, torch.zeros_like(out)))

    def test_sink_counted_once_and_all_invalid_first_segment_is_neutral(self):
        """A sink per cache or an -inf/-inf empty tile silently changes the mean."""
        raw_k = torch.zeros((2, 368), device="cuda", dtype=torch.uint8)
        raw_e = torch.zeros((3, 368), device="cuda", dtype=torch.uint8)
        k, e = make_dsv41_mxfp4_views(raw_k), make_dsv41_mxfp4_views(raw_e)
        k.nope.payload.fill_(0x22)
        e.nope.payload.fill_(0x44)
        k.nope.scales.fill_(127)
        e.nope.scales.fill_(127)
        k.rope.fill_(1)
        e.rope.fill_(2)
        q = torch.zeros((3, 3, 512), device="cuda", dtype=torch.bfloat16)
        indices = torch.tensor(
            [[0, 1, -1, 2], [-1, -1, 2, -7], [-1, -1, 2, -7]], device="cuda"
        )
        lengths = torch.tensor([4, 4, 4], device="cuda")
        extra_indices = torch.tensor([[0, 1, 2], [0, 1, 2], [-1, 3, -7]], device="cuda")
        extra_lengths = torch.tensor([3, 3, 3], device="cuda")
        sink = torch.tensor([math.log(2), -float("inf"), float("inf")], device="cuda")
        for operation in (dsv41_mxfp4_prefill, dsv41_mxfp4_decode):
            with self.subTest(operation=operation.__name__):
                out = operation(
                    q,
                    k,
                    indices,
                    lengths,
                    sink,
                    extra_cache=e,
                    extra_indices=extra_indices,
                    extra_lengths=extra_lengths,
                )
                expected = torch.tensor(
                    [[8 / 7, 8 / 5, 0], [6 / 5, 2, 0], [0, 0, 0]], dtype=torch.bfloat16
                )
                torch.testing.assert_close(
                    out.cpu(), expected[:, :, None].expand_as(out), rtol=0, atol=0
                )
                empty = operation(q, k, torch.full_like(indices, -1), lengths, None)
                self.assertTrue(torch.equal(empty, torch.zeros_like(empty)))
                mean = operation(
                    q,
                    k,
                    indices,
                    lengths,
                    None,
                    extra_cache=e,
                    extra_indices=extra_indices,
                    extra_lengths=extra_lengths,
                )
                expected_mean = torch.tensor([8 / 5, 2, 0], dtype=torch.bfloat16)
                torch.testing.assert_close(
                    mean.cpu(),
                    expected_mean[:, None, None].expand_as(mean),
                    rtol=0,
                    atol=0,
                )

        # Three uniform keys give an unrounded RoPE mean (1/3, 2/3). The
        # baseline rounds this mean to BF16 before inverse RoPE. Rotating the
        # FP32 accumulator instead produces 0.6953125 rather than 0.69921875.
        e.rope.zero_()
        e.rope[0, 0::2] = 1
        e.rope[0, 1::2] = 2
        freqs = torch.tensor([0.1, 0.994987428188324] * 32, device="cuda")[None]
        for operation in (dsv41_mxfp4_prefill, dsv41_mxfp4_decode):
            rounded = operation(
                q[:1],
                e,
                extra_indices[:1],
                extra_lengths[:1],
                None,
                inv_rope=(freqs, torch.zeros(1, dtype=torch.int64, device="cuda")),
            )
            expected_tail = torch.tensor(
                [0.69921875, -0.265625] * 32, dtype=torch.bfloat16
            )
            torch.testing.assert_close(
                rounded[0, :, 448:].cpu(),
                expected_tail[None].expand(3, -1),
                rtol=0,
                atol=0,
            )

    def test_graph_replay_reads_changed_live_rows_indices_cache_and_positions(self):
        """DSPARK padding must not read poisoned rows or reuse a captured live count."""
        _, _, k = self._literal_cache(9)
        _, _, e = self._literal_cache(7)
        q = torch.randn((4, 5, 512), device="cuda", dtype=torch.bfloat16)
        indices = torch.arange(65, device="cuda").repeat(4, 1) % 9
        lengths = torch.full((4,), 65, device="cuda", dtype=torch.int32)
        ei = torch.tensor([[0, 3, 6]] * 4, device="cuda", dtype=torch.int32)
        el = torch.full((4,), 3, device="cuda", dtype=torch.int32)
        active = torch.tensor([4], device="cuda", dtype=torch.int32)
        sink = torch.zeros(5, device="cuda")
        angles = torch.randn((8, 32), device="cuda")
        freqs = torch.stack((angles.cos(), angles.sin()), dim=-1).reshape(8, 64)
        positions = torch.arange(4, device="cuda")
        output = torch.empty_like(q)
        arguments = dict(
            extra_cache=e,
            extra_indices=ei,
            extra_lengths=el,
            active_rows=active,
            inv_rope=(freqs, positions),
            out=output,
        )
        dsv41_mxfp4_decode(q, k, indices, lengths, sink, **arguments)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dsv41_mxfp4_decode(q, k, indices, lengths, sink, **arguments)
        for iteration, count in enumerate((0, 2, 4, 99, -7)):
            live = min(4, max(count, 0))
            q.normal_(0, 0.02)
            q[live:] = float("nan")
            k.nope.payload.fill_(0x22 + (iteration % 2) * 0x11)
            k.nope.scales.fill_(126 + iteration % 3)
            k.rope.fill_(0.25 * iteration)
            indices.copy_(
                (torch.arange(65, device="cuda") + iteration).repeat(4, 1) % 9
            )
            indices[live:] = torch.iinfo(indices.dtype).max
            lengths.fill_(65 - iteration)
            el.fill_(iteration % 4)
            positions.copy_((torch.arange(4, device="cuda") + iteration) % 8)
            positions[live:] = torch.iinfo(positions.dtype).max
            sink.fill_(iteration - 2)
            active.fill_(count)
            output.fill_(float("nan"))
            graph.replay()
            expected = _oracle(
                q,
                _decode_literal_rows(k.raw),
                indices,
                lengths,
                sink,
                extra_keys=_decode_literal_rows(e.raw),
                extra_indices=ei,
                extra_lengths=el,
                active_rows=count,
                inv_rope=(freqs, positions),
            )
            torch.testing.assert_close(output.cpu(), expected, rtol=0.015, atol=0.02)
            self.assertTrue(torch.isfinite(output).all())
            self.assertTrue(torch.equal(output[live:], torch.zeros_like(output[live:])))

        # Isolate the live count from every other padding mask. All rows now
        # carry valid, finite, nonzero query/cache/index/position data. Only
        # active_rows changes across these replays, so ignoring that device
        # scalar cannot accidentally pass through invalid-index/position masks.
        q.fill_(0.03125)
        k.nope.payload.fill_(0x22)
        k.nope.scales.fill_(127)
        k.rope.fill_(0.5)
        e.nope.payload.fill_(0x44)
        e.nope.scales.fill_(127)
        e.rope.fill_(1)
        indices.copy_(torch.arange(65, device="cuda").repeat(4, 1) % 9)
        lengths.fill_(65)
        el.fill_(3)
        positions.copy_(torch.arange(4, device="cuda"))
        sink.zero_()
        all_live = _oracle(
            q,
            _decode_literal_rows(k.raw),
            indices,
            lengths,
            sink,
            extra_keys=_decode_literal_rows(e.raw),
            extra_indices=ei,
            extra_lengths=el,
            inv_rope=(freqs, positions),
        )
        self.assertTrue((all_live.float().flatten(1).norm(dim=1) > 0).all())
        for count in (0, 1, len(q)):
            active.fill_(count)
            graph.replay()
            expected = all_live.clone()
            expected[count:].zero_()
            torch.testing.assert_close(output.cpu(), expected, rtol=0.015, atol=0.02)
            self.assertTrue(
                torch.equal(output[count:], torch.zeros_like(output[count:]))
            )

    def test_stored_byte_operator_error_is_separate_from_source_quantization(self):
        """A coarse source tolerance must not hide a wrong scale/nibble reader."""
        values = torch.randn((41, 512), device="cuda", dtype=torch.bfloat16)
        q = torch.randn((3, 7, 512), device="cuda", dtype=torch.bfloat16) * 0.2
        cache = make_dsv41_mxfp4_views(
            torch.zeros((41, 368), device="cuda", dtype=torch.uint8)
        )
        dsv41_mxfp4_store_kv(values, cache)
        indices = torch.arange(41, device="cuda").repeat(3, 1)
        lengths = torch.tensor([41, 19, 3], device="cuda")
        sink = torch.linspace(-2, 2, 7, device="cuda")
        decoded = _decode_literal_rows(cache.raw)
        stored_result = _oracle(q, decoded, indices, lengths, sink)
        source_result = _oracle(q, values.cpu().double(), indices, lengths, sink)
        result = dsv41_mxfp4_prefill(q, cache, indices, lengths, sink).cpu()
        operator_gap = (result.double() - stored_result.double()).norm().item()
        quantization_gap = (
            (stored_result.double() - source_result.double()).norm().item()
        )
        self.assertGreater(quantization_gap, 0.01)
        self.assertLess(operator_gap, 0.2 * quantization_gap)
        torch.testing.assert_close(result, stored_result, rtol=0.015, atol=0.01)
        # RoPE is part of the physical cache but is outside NoPE quantization.
        self.assertTrue(torch.equal(cache.rope, values[:, 448:]))

    def test_misaligned_query_output_and_rope_views_are_rejected(self):
        """Vector loads and stores require 16-byte aligned base pointers and strides."""
        _, _, cache = self._literal_cache(8)
        indices = torch.arange(8, device="cuda", dtype=torch.int32).repeat(2, 1)
        lengths = torch.full((2,), 8, device="cuda", dtype=torch.int32)
        q = torch.zeros((2, 2, 512), device="cuda", dtype=torch.bfloat16)

        # A 514-element head stride is not a multiple of 8 BF16 elements.
        bad_q_stride = torch.zeros((2, 2, 514), device="cuda", dtype=torch.bfloat16)[
            :, :, :512
        ]
        with self.assertRaisesRegex(ValueError, "16-byte aligned"):
            dsv41_mxfp4_decode(bad_q_stride, cache, indices, lengths, None)

        # Aligned strides, but a base pointer offset by one BF16 element.
        bad_q_base = torch.zeros((2, 2, 520), device="cuda", dtype=torch.bfloat16)[
            ..., 1:513
        ]
        with self.assertRaisesRegex(ValueError, "16-byte aligned"):
            dsv41_mxfp4_decode(bad_q_base, cache, indices, lengths, None)

        bad_out_stride = torch.zeros((2, 2, 514), device="cuda", dtype=torch.bfloat16)[
            :, :, :512
        ]
        with self.assertRaisesRegex(ValueError, "16-byte aligned"):
            dsv41_mxfp4_prefill(q, cache, indices, lengths, None, out=bad_out_stride)

        bad_out_base = torch.zeros((2, 2, 520), device="cuda", dtype=torch.bfloat16)[
            ..., 1:513
        ]
        with self.assertRaisesRegex(ValueError, "16-byte aligned"):
            dsv41_mxfp4_prefill(q, cache, indices, lengths, None, out=bad_out_base)

        positions = torch.zeros((2,), device="cuda", dtype=torch.int64)
        for bad_freqs in (
            torch.zeros((8, 66), device="cuda", dtype=torch.float32)[:, :64],
            torch.zeros((8, 68), device="cuda", dtype=torch.float32)[:, 1:65],
        ):
            with self.subTest(freqs_stride=bad_freqs.stride()):
                with self.assertRaisesRegex(ValueError, "16-byte aligned"):
                    dsv41_mxfp4_decode(
                        q,
                        cache,
                        indices,
                        lengths,
                        None,
                        inv_rope=(bad_freqs, positions),
                    )


if __name__ == "__main__":
    unittest.main()

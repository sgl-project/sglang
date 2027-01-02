"""gfx950 MXFP4 store bytes against the float64 oracle, plus graph and
invalid/padded row write regressions."""

import unittest

import torch

from sglang.kernels.ops.attention.dsv4.mxfp4_kv_cache.format import (
    make_dsv41_mxfp4_views,
)
from sglang.kernels.ops.attention.dsv4.mxfp4_kv_cache.norm_rope_store import (
    dsv41_mxfp4_norm_rope_store,
)
from sglang.kernels.ops.kvcache.dsv41_mxfp4_store import (
    dsv41_mxfp4_store_kv,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.deepseek_v4.mxfp4_kv_reference import (
    ds_mla_codec_cases,
    ds_mla_nope_bytes,
    quantize_mxfp4_reference,
)
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip is not None, "ROCm required"
)
class TestMXFP4Store(CustomTestCase):
    def setUp(self):
        if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"):
            self.skipTest("gfx950 required")

    def test_swa_norm_preserves_the_unrounded_nope_quantization_source(self):
        """BF16 materialization after norm would turn a below-midpoint .75 into a tie."""
        kv = torch.ones((1, 512), device="cuda", dtype=torch.bfloat16)
        weight = torch.ones(512, device="cuda", dtype=torch.bfloat16)
        weight[0], weight[31] = 0.75, 6.0
        freq = torch.ones((1, 32), device="cuda", dtype=torch.complex64)
        pos = torch.zeros(1, device="cuda", dtype=torch.int64)
        loc = torch.zeros(1, device="cuda", dtype=torch.int32)
        raw = torch.full((2, 368), 0xAB, device="cuda", dtype=torch.uint8)
        dsv41_mxfp4_norm_rope_store(
            kv, weight, 1e-6, freq, pos, loc, make_dsv41_mxfp4_views(raw)
        )
        # RMS is just above one: (.75 * rsqrt(1+eps)) rounds to .5 in
        # E2M1/scale1. A BF16 temporary would produce .75 -> RNE1 instead.
        self.assertEqual(raw[0, 0].item(), 0x21)
        self.assertEqual(raw[0, 224].item(), 127)
        normalized = (
            kv.cpu().double()
            * torch.rsqrt(torch.tensor(1.0 + 1e-6, dtype=torch.float64))
        ) * weight.cpu().double()
        oracle = quantize_mxfp4_reference(normalized[:, :448].contiguous())
        self.assertTrue(torch.equal(raw[0, :224].cpu(), oracle.payload[0]))
        self.assertTrue(torch.equal(raw[0, 224:238].cpu(), oracle.scales[0]))
        self.assertTrue(
            torch.equal(
                raw[0, 238:240].cpu(), torch.full((2,), 0xAB, dtype=torch.uint8)
            )
        )
        self.assertTrue(
            torch.equal(raw[1].cpu(), torch.full((368,), 0xAB, dtype=torch.uint8))
        )
        self.assertTrue(torch.equal(kv.cpu(), torch.ones(1, 512, dtype=torch.bfloat16)))

    def test_swa_norm_rope_store_matches_v4_rope_and_query_bytes(self):
        """SWA K follows V4 FP32 rotation; Q rotates even without a KV slot.
        Both int32 and int64 positions and locations."""
        for pos_dtype, loc_dtype in (
            (torch.int64, torch.int32),
            (torch.int32, torch.int64),
        ):
            with self.subTest(positions=pos_dtype, locations=loc_dtype):
                self._check_swa_norm_rope_store_against_v4(pos_dtype, loc_dtype)

    def _check_swa_norm_rope_store_against_v4(self, pos_dtype, loc_dtype):
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.kernels.ops.attention.dsv4.norm_rope import (
            fused_k_norm_rope_flashmla,
        )

        torch.manual_seed(1604)
        rows, heads, capacity, page_size = 9, 5, 16, 64
        kv = torch.randn((rows, 768), device="cuda", dtype=torch.bfloat16)[:, 128:640]
        original_kv = kv.clone()
        weight = (1 + 0.1 * torch.randn(512, device="cuda")).to(torch.bfloat16)
        angles = torch.randn((128, 32), device="cuda")
        freq = torch.polar(torch.ones_like(angles), angles)
        pos = torch.randint(0, 128, (rows,), device="cuda", dtype=pos_dtype)
        slots = [-1, 0, 15, 2, -2, 4, 6, 7, 8]
        loc = torch.tensor(slots, device="cuda", dtype=loc_dtype)
        query = torch.randn((rows, heads + 1, 512), device="cuda", dtype=torch.bfloat16)
        expected_query = query.clone()
        legacy = torch.full(
            (1, KVLayout.V4.page_bytes(page_size)),
            0xAB,
            device="cuda",
            dtype=torch.uint8,
        )
        fused_k_norm_rope_flashmla(
            kv,
            weight,
            1e-6,
            freq,
            pos,
            loc.to(torch.int32),
            legacy,
            page_size,
            layout=KVLayout.V4,
            q=expected_query[:, :heads],
        )
        backing = torch.full((capacity, 384), 0xAB, device="cuda", dtype=torch.uint8)
        raw = backing[:, :368]
        dsv41_mxfp4_norm_rope_store(
            kv,
            weight,
            1e-6,
            freq,
            pos,
            loc,
            make_dsv41_mxfp4_views(raw),
            q=query[:, :heads],
        )
        normalized = kv.cpu().double()
        normalized = (
            normalized
            * torch.rsqrt(normalized.square().mean(-1, keepdim=True) + 1e-6)
            * weight.cpu().double()
        )
        oracle = quantize_mxfp4_reference(normalized[:, :448].contiguous())
        expected = torch.full_like(backing.cpu(), 0xAB)
        legacy_bytes = legacy.cpu()
        for row, slot in enumerate(slots):
            if slot >= 0:
                expected[slot, :224] = oracle.payload[row]
                expected[slot, 224:238] = oracle.scales[row]
                start = (slot % page_size) * 576 + 448
                expected[slot, 240:368] = legacy_bytes[
                    slot // page_size, start : start + 128
                ]
        self.assertTrue(torch.equal(backing.cpu(), expected))
        self.assertTrue(torch.equal(query, expected_query))
        self.assertTrue(torch.equal(kv, original_kv))

    def test_swa_norm_rope_graph_masks_refresh_query_and_cache_independently(self):
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.kernels.ops.attention.dsv4.norm_rope import (
            fused_k_norm_rope_flashmla,
        )

        rows, heads = 4, 2
        kv = torch.ones((rows, 512), device="cuda", dtype=torch.bfloat16)
        weight = torch.ones(512, device="cuda", dtype=torch.bfloat16)
        angles = (
            torch.arange(4, device="cuda", dtype=torch.float32)[:, None]
            .expand(4, 32)
            .contiguous()
        )
        freq = torch.polar(torch.ones_like(angles), angles)
        pos = torch.arange(rows, device="cuda", dtype=torch.int32)
        loc = torch.tensor([0, 1, 2, 3], device="cuda", dtype=torch.int32)
        active = torch.tensor([rows], device="cuda", dtype=torch.int32)
        q = torch.full((rows, heads, 512), -1.5, device="cuda", dtype=torch.bfloat16)
        original_q = q.clone()
        raw = torch.full((8, 368), 0xAB, device="cuda", dtype=torch.uint8)
        cache = make_dsv41_mxfp4_views(raw)
        dsv41_mxfp4_norm_rope_store(
            kv, weight, 1e-6, freq, pos, loc, cache, q=q, active_rows=active
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dsv41_mxfp4_norm_rope_store(
                kv, weight, 1e-6, freq, pos, loc, cache, q=q, active_rows=active
            )
        for count, slots in (
            (0, [7, 0, -1, 8]),
            (2, [-1, 0, 8, 7]),
            (4, [1, -1, 7, 0]),
        ):
            raw.fill_(0xAB)
            q.copy_(original_q)
            pos.copy_(torch.tensor([3, 2, 1, 0], device="cuda", dtype=torch.int32))
            loc.copy_(torch.tensor(slots, device="cuda", dtype=torch.int32))
            active.fill_(count)
            graph.replay()
            expected_q = original_q.clone()
            legacy = torch.full(
                (1, KVLayout.V4.page_bytes(64)), 0xAB, device="cuda", dtype=torch.uint8
            )
            if count:
                fused_k_norm_rope_flashmla(
                    kv[:count],
                    weight,
                    1e-6,
                    freq,
                    pos[:count],
                    loc[:count],
                    legacy,
                    64,
                    layout=KVLayout.V4,
                    q=expected_q[:count],
                )
            normalized = kv.cpu().double() * torch.rsqrt(
                torch.tensor(1 + 1e-6, dtype=torch.float64)
            )
            oracle = quantize_mxfp4_reference(normalized[:, :448].contiguous())
            expected = torch.full_like(raw.cpu(), 0xAB)
            legacy_bytes = legacy.cpu()
            for row, slot in enumerate(slots):
                if row < count and 0 <= slot < 8:
                    expected[slot, :224] = oracle.payload[row]
                    expected[slot, 224:238] = oracle.scales[row]
                    expected[slot, 240:368] = legacy_bytes[
                        0, slot * 576 + 448 : slot * 576 + 576
                    ]
            self.assertTrue(torch.equal(raw.cpu(), expected))
            self.assertTrue(torch.equal(q, expected_q))

    def test_row_store_matches_ds_mla_row_encoder_bytes(self):
        """NoPE bytes equal the merged DSA writer contract on ties, saturation,
        negative zero, tiny, zero and overflowing blocks; RoPE is copied except
        in a zeroed row."""
        nope = ds_mla_codec_cases(torch.Generator().manual_seed(1))
        rope = torch.randn((len(nope), 64)).bfloat16()
        values = torch.cat([nope, rope], -1).cuda()
        raw = torch.full((len(nope) + 3, 368), 0xAB, device="cuda", dtype=torch.uint8)
        loc = torch.randperm(len(raw))[: len(nope)].cuda()
        dsv41_mxfp4_store_kv(values, make_dsv41_mxfp4_views(raw), locations=loc)
        payload, scales = ds_mla_nope_bytes(nope)
        rows = raw[loc].cpu()
        self.assertTrue(torch.equal(rows[:, :224], payload))
        self.assertTrue(torch.equal(rows[:, 224:238], scales))
        self.assertTrue(torch.all(rows[:, 238:240] == 0xAB))
        # Row 4 has a block scale above 2^30, so the whole row, RoPE included, is zero.
        expected_rope = rope.clone()
        expected_rope[4] = 0
        self.assertTrue(torch.equal(rows[:, 240:], expected_rope.view(torch.uint8)))

    def test_nope_bytes_match_the_merged_dsa_writer(self):
        """The 448 NoPE values encode identically to the writer merged in
        sgl-project/sglang#54178; the enclosing row layouts remain distinct."""
        from sglang.kernels.ops.kvcache.dsa_quant_mxfp4 import (
            set_mla_kv_buffer_mxfp4,
        )

        nope = ds_mla_codec_cases(torch.Generator().manual_seed(1))
        # Row 4 intentionally overflows 2^30 and is rejected by the merged
        # writer instead of being zeroed. Keep the valid contract cases here.
        nope = nope[torch.arange(len(nope)) != 4]
        rope = torch.randn((len(nope), 64)).bfloat16()
        values = torch.cat([nope, rope], -1).cuda()
        raw = torch.full((len(nope) + 1, 368), 0xAB, device="cuda", dtype=torch.uint8)
        loc = torch.arange(1, len(nope) + 1, device="cuda", dtype=torch.int32)
        dsv41_mxfp4_store_kv(values, make_dsv41_mxfp4_views(raw), locations=loc)

        dsa_cache = torch.full(
            (len(nope) + 1, 1, 400), 0xA5, device="cuda", dtype=torch.uint8
        )
        dsa_nope = torch.zeros((len(nope), 1, 512), device="cuda", dtype=torch.bfloat16)
        dsa_nope[:, 0, :448] = nope.cuda()
        set_mla_kv_buffer_mxfp4(
            dsa_cache,
            loc,
            dsa_nope,
            rope[:, None, :].cuda(),
        )
        rows = raw[loc.long()]
        dsa_rows = dsa_cache[loc.long(), 0]
        self.assertTrue(torch.equal(rows[:, :224], dsa_rows[:, :224]))
        self.assertTrue(torch.equal(rows[:, 224:238], dsa_rows[:, 256:270]))

    def test_scale_boundaries_and_subnormals_match_high_precision_oracle(self):
        rows = []
        for exponent in (-129, -128, -127, -126, -100, -1, 0, 1, 29, 30, 100, 125):
            peak = torch.tensor(6.0 * 2.0**exponent, dtype=torch.float32)
            for direction in (float("-inf"), None, float("inf")):
                boundary = (
                    peak
                    if direction is None
                    else torch.nextafter(peak, torch.tensor(direction))
                )
                row = torch.zeros(512, dtype=torch.float32)
                row[0] = boundary
                row[1:8] = (
                    torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
                    * 2.0**exponent
                )
                rows.append(row)
        source = torch.stack(rows)
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                values = source.to(dtype=dtype, device="cuda")
                raw = torch.zeros((len(values), 368), device="cuda", dtype=torch.uint8)
                dsv41_mxfp4_store_kv(values, make_dsv41_mxfp4_views(raw))
                oracle = quantize_mxfp4_reference(values[:, :448].cpu().contiguous())
                self.assertTrue(torch.equal(raw[:, :224].cpu(), oracle.payload))
                self.assertTrue(torch.equal(raw[:, 224:238].cpu(), oracle.scales))

    def test_nonfinite_and_overflowing_rows_store_as_zero_rows(self):
        """Like the DSA writer: a NaN/Inf anywhere in the row, or a block scale
        above 2^30, stores payload 0, scales 127 and RoPE 0; other rows encode."""
        values = torch.full((6, 512), 0.5, dtype=torch.float32)
        values[0, 3] = float("nan")
        values[1, 447] = float("-inf")
        values[2, 500] = float("inf")  # RoPE only
        values[3, 40] = 6.0 * 2.0**30  # scale code 157: kept
        values[4, 40] = torch.nextafter(
            torch.tensor(6.0 * 2.0**30), torch.tensor(float("inf"))
        )  # code 158: zeroed
        zero = torch.zeros(368, dtype=torch.uint8)
        zero[224:238] = 127
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                source = values.to(dtype)
                raw = torch.full((6, 368), 0xAB, device="cuda", dtype=torch.uint8)
                dsv41_mxfp4_store_kv(source.cuda(), make_dsv41_mxfp4_views(raw))
                rows = raw.cpu()
                for row in (0, 1, 2) + ((4,) if dtype == torch.float32 else ()):
                    expected = zero.clone()
                    expected[238:240] = 0xAB
                    self.assertTrue(torch.equal(rows[row], expected), row)
                kept = (3, 5) if dtype == torch.float32 else (3, 4, 5)
                oracle = quantize_mxfp4_reference(source[list(kept), :448].contiguous())
                self.assertTrue(torch.equal(rows[list(kept), :224], oracle.payload))
                self.assertTrue(torch.equal(rows[list(kept), 224:238], oracle.scales))
                payload, scales = ds_mla_nope_bytes(source[:, :448])
                self.assertTrue(
                    torch.equal(rows[[0, 1, 3, 5], :224], payload[[0, 1, 3, 5]])
                )
                self.assertTrue(
                    torch.equal(rows[[0, 1, 3, 5], 224:238], scales[[0, 1, 3, 5]])
                )
        kv = torch.ones((2, 512), device="cuda", dtype=torch.bfloat16)
        kv[0, 10] = float("nan")
        raw = torch.full((2, 368), 0xAB, device="cuda", dtype=torch.uint8)
        dsv41_mxfp4_norm_rope_store(
            kv,
            torch.ones(512, device="cuda", dtype=torch.bfloat16),
            1e-6,
            torch.ones((1, 32), device="cuda", dtype=torch.complex64),
            torch.zeros(2, device="cuda", dtype=torch.int64),
            torch.arange(2, device="cuda", dtype=torch.int32),
            make_dsv41_mxfp4_views(raw),
        )
        expected = zero.clone()
        expected[238:240] = 0xAB
        self.assertTrue(torch.equal(raw[0].cpu(), expected))
        normalized = kv[1:].cpu().double() * torch.rsqrt(
            torch.tensor(1 + 1e-6, dtype=torch.float64)
        )
        oracle = quantize_mxfp4_reference(normalized[:, :448].contiguous())
        self.assertTrue(torch.equal(raw[1, :224].cpu(), oracle.payload[0]))
        self.assertTrue(torch.equal(raw[1, 224:238].cpu(), oracle.scales[0]))

    def test_model_store_preserves_rope_bytes_and_both_graph_write_masks(self):
        values = torch.randn((6, 528), device="cuda", dtype=torch.float32)[:, :512]
        backing = torch.full((12, 384), 0xAB, device="cuda", dtype=torch.uint8)
        cache = make_dsv41_mxfp4_views(backing[:, :368])
        locations = torch.tensor(
            [-1, 0, 11, 12, 2, 3], device="cuda", dtype=torch.int64
        )
        active = torch.tensor([4], device="cuda", dtype=torch.int32)
        dsv41_mxfp4_store_kv(values, cache, locations=locations, active_rows=active)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dsv41_mxfp4_store_kv(values, cache, locations=locations, active_rows=active)
        for count in (0, 2, 6):
            backing.fill_(0xAB)
            values.fill_(0.5)
            # A BF16 round-trip before the NoPE encoder would move this below-
            # midpoint value onto an RNE tie, changing .5 into 1 at scale 1.
            values[:, 0] = 0.75 - 2.0**-24
            values[:, 31] = 6.0
            values[:, 448] = -0.0
            active.fill_(count)
            graph.replay()
            oracle = quantize_mxfp4_reference(values[:, :448].cpu().contiguous())
            rope_bytes = (
                values[:, 448:].to(torch.bfloat16).cpu().contiguous().view(torch.uint8)
            )
            expected = torch.full_like(backing.cpu(), 0xAB)
            for row, slot in enumerate((-1, 0, 11, 12, 2, 3)):
                if row < count and 0 <= slot < 12:
                    expected[slot, :224] = oracle.payload[row]
                    expected[slot, 224:238] = oracle.scales[row]
                    expected[slot, 240:368] = rope_bytes[row]
            self.assertTrue(torch.equal(backing.cpu(), expected))
        with self.assertRaisesRegex(ValueError, "must not alias"):
            aliased = torch.zeros((4, 2048), dtype=torch.uint8, device="cuda")
            dsv41_mxfp4_store_kv(
                aliased.view(torch.float32)[:, :512],
                make_dsv41_mxfp4_views(aliased[:, :368]),
            )

    def test_paged_locations_skip_zero_in_kernel_like_host_masking(self):
        """paged_locations=True equals the former host masked_fill(loc <= 0, -1)."""
        generator = torch.Generator(device="cpu").manual_seed(2611)
        capacity, rows = 32, 11
        locations = torch.randperm(capacity, generator=generator)[:rows].cuda()
        locations[1], locations[4], locations[7] = 0, -3, 0
        masked = locations.masked_fill(locations <= 0, -1)
        values = (torch.randn((rows, 512), generator=generator) * 2).cuda()
        kv = values.bfloat16()
        weight = torch.ones(512, dtype=torch.bfloat16, device="cuda")
        angles = torch.randn((40, 32), generator=generator).cuda()
        freq = torch.polar(torch.ones_like(angles), angles)
        positions = torch.randint(0, 40, (rows,), generator=generator).cuda()
        for paged_store in ("store", "norm_rope"):
            raw_a = torch.full((capacity, 368), 0xAB, dtype=torch.uint8, device="cuda")
            raw_b = raw_a.clone()
            for raw, locs, paged in ((raw_a, locations, True), (raw_b, masked, False)):
                if paged_store == "store":
                    dsv41_mxfp4_store_kv(
                        values,
                        make_dsv41_mxfp4_views(raw),
                        locations=locs,
                        paged_locations=paged,
                    )
                else:
                    dsv41_mxfp4_norm_rope_store(
                        kv,
                        weight,
                        1e-6,
                        freq,
                        positions,
                        locs,
                        make_dsv41_mxfp4_views(raw),
                        paged_locations=paged,
                    )
            with self.subTest(store=paged_store):
                self.assertTrue(torch.equal(raw_a, raw_b))
                self.assertTrue(torch.all(raw_a[0] == 0xAB))

    def test_norm_rope_store_rejects_misaligned_source_rows_and_weights(self):
        """BF16 sources cast to uint32 require 4-byte aligned base pointers."""
        rows = 4
        raw = torch.full((rows, 368), 0xAB, dtype=torch.uint8, device="cuda")
        cache = make_dsv41_mxfp4_views(raw)
        freq = torch.ones((4, 32), dtype=torch.complex64, device="cuda")
        positions = torch.zeros(rows, dtype=torch.int64, device="cuda")
        locations = torch.zeros(rows, dtype=torch.int32, device="cuda")
        weight = torch.ones(512, dtype=torch.bfloat16, device="cuda")

        # Even row stride, but the base pointer is only 2-byte aligned.
        bad_kv = torch.zeros((rows, 516), dtype=torch.bfloat16, device="cuda")[:, 1:513]
        with self.assertRaisesRegex(RuntimeError, "4-byte aligned"):
            dsv41_mxfp4_norm_rope_store(
                bad_kv, weight, 1e-6, freq, positions, locations, cache
            )

        kv = torch.zeros((rows, 514), dtype=torch.bfloat16, device="cuda")[:, :512]
        bad_weight = torch.ones(514, dtype=torch.bfloat16, device="cuda")[1:513]
        with self.assertRaisesRegex(RuntimeError, "4-byte aligned"):
            dsv41_mxfp4_norm_rope_store(
                kv, bad_weight, 1e-6, freq, positions, locations, cache
            )


if __name__ == "__main__":
    unittest.main()

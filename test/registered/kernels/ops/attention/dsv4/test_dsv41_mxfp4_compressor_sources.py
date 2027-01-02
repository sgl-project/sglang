"""Admitted fused C1/C2 source math before changing persistent KV storage.

Native output must retain pre-RoPE index latents, intrinsic per-16 E4M3/E2M1
rounding, and pair-state publication across decode/verify/chunk boundaries.
This fixture builds the real C++ source kernels; it is separate from the
Triton reader/store tests and does not launch a serving model.
"""

import unittest
from itertools import product

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope_hip import (
    index_k_norm_rope_pack_store_split,
)
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.attention.dsv4.low_ratio_compress import (
    c1_decode_norm_rope_finished,
    c1_decode_norm_rope_store,
    c2_decode_norm_rope_finished,
    c2_decode_norm_rope_store,
    c2_prefill_norm_rope_finished,
    c2_prefill_norm_rope_store,
)
from sglang.srt.layers.attention.dsv4.dsv41_sparse import _rope_fq4
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=480, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip is not None, "ROCm required"
)
class TestMXFP4CompressorSources(CustomTestCase):
    def setUp(self):
        if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"):
            self.skipTest("gfx950 required")
        torch.manual_seed(289)
        self.weight = torch.randn(512, device="cuda").bfloat16()
        angles = torch.randn(256, 32, device="cuda")
        self.freqs_cis = torch.polar(torch.ones_like(angles), angles)
        self.freqs = torch.view_as_real(self.freqs_cis).flatten(-2)
        self.index_weight = (torch.randn(128, 512, device="cuda") * 0.05).bfloat16()
        self.index_norm = torch.randn(128, device="cuda").bfloat16()

    @staticmethod
    def _legacy_cache(page_size):
        return torch.full(
            (8, KVLayout.V4.page_bytes(page_size)),
            0xA5,
            device="cuda",
            dtype=torch.uint8,
        )

    def _assert_sources(
        self, latent, native_latent, finished, cache, positions, raw_loc, ratio
    ):
        # Equality includes untouched sentinel rows: pending C2 groups and
        # graph padding must not publish a new latent as a completed group.
        self.assertTrue(torch.equal(latent, native_latent))
        valid = (raw_loc > 0) & ((positions % ratio) == ratio - 1)
        self.assertTrue(valid.any())
        slots = raw_loc[valid] // ratio
        group_pos = positions[valid] - (ratio - 1)
        reference_finished = _rope_fq4(
            latent[valid], self.freqs_cis[group_pos], 64, compressed_kv=True
        )
        torch.testing.assert_close(finished[valid], reference_finished, rtol=0, atol=0)

        # Re-encode finished values through the admitted legacy storage
        # boundary. Compare all physical bytes, including BF16 RoPE and guard
        # regions: the source before persistent MXFP4 quantization is fixed.
        requantized = self._legacy_cache(64 // ratio)
        fused_store_cache(
            finished[valid],
            requantized,
            slots,
            page_size=64 // ratio,
            type="flashmla",
            layout=KVLayout.V4,
        )

        # A call may follow earlier chunks. Re-encode only its affected slots
        # into a copy of the old cache, preserving untouched history bytes.
        def selected_bytes(raw):
            page, row = slots // (64 // ratio), slots % (64 // ratio)
            data = raw[
                page[:, None], row[:, None] * 576 + torch.arange(576, device="cuda")
            ]
            scale = raw[
                page[:, None],
                (64 // ratio) * 576 + row[:, None] * 8 + torch.arange(8, device="cuda"),
            ]
            return torch.cat((data, scale), dim=1)

        self.assertTrue(torch.equal(selected_bytes(cache), selected_bytes(requantized)))

        # Run the actual split HIP index-K norm/RoPE/FP4 pack on the pre-RoPE
        # source. The main-cache finished values must never replace this input.
        # Index pages have a fixed 64-slot transpose, independent of the
        # compressed-KV page size and ratio.
        index_outputs = []
        for source in (latent[valid], native_latent[valid]):
            payload = torch.full(
                (8, 1, 4, 64, 16), 0xA5, device="cuda", dtype=torch.uint8
            )
            scales = torch.full((8, 1, 4, 64), 0xA5, device="cuda", dtype=torch.uint8)
            projected = F.linear(source, self.index_weight)
            index_k_norm_rope_pack_store_split(
                projected,
                self.index_norm,
                1e-6,
                self.freqs,
                positions[valid],
                slots,
                payload,
                scales,
                ratio=ratio,
            )
            index_outputs.append((payload, scales))
        for expected, actual in zip(index_outputs[0], index_outputs[1]):
            self.assertTrue(torch.equal(expected, actual))

    def test_c1_finished_rows_preserve_pre_rope_index_source(self):
        positions = torch.tensor([0, 1, 7, 8, 31, 0], device="cuda", dtype=torch.int32)
        raw_loc = torch.tensor(
            [64, 65, 71, 72, 95, 0], device="cuda", dtype=torch.int64
        )
        kv = torch.randn((6, 512), device="cuda", dtype=torch.bfloat16)
        cache = self._legacy_cache(64)
        latent = torch.full_like(kv, 27)
        native_latent = torch.full_like(kv, 27)
        finished = torch.full_like(kv, 13)
        args = (kv, self.weight, positions, raw_loc, 1e-6, self.freqs)
        c1_decode_norm_rope_store(*args, cache, page_size=64, out=latent)
        c1_decode_norm_rope_finished(*args, finished, page_size=64, out=native_latent)
        self._assert_sources(
            latent, native_latent, finished, cache, positions, raw_loc, 1
        )
        self.assertTrue(torch.equal(cache[0], torch.full_like(cache[0], 0xA5)))

    def _run_c2(self, mode):
        ring = 8
        state = torch.randn((4 * ring, 1024), device="cuda")
        native_state = state.clone()
        cache = self._legacy_cache(32)
        # An odd initial prefix reads the carried ring. The first extend is
        # longer than the ring, and the next chunk must read its final partner.
        prefixes = [0, 7, 1]
        chunks = [[11, 7, 1], [3, 4, 2]] if mode == "prefill" else [[1, 1, 1]] * 7
        if mode == "verify":
            prefixes, chunks = [2, 7], [[5, 5]]
        for counts in chunks:
            rows = [
                (r, prefixes[r] + j)
                for r, count in enumerate(counts)
                for j in range(count)
            ]
            pad = 5 if mode == "verify" else 2
            req = torch.tensor(
                [r for r, _ in rows] + [0] * pad, device="cuda", dtype=torch.int64
            )
            positions = torch.tensor(
                [p for _, p in rows] + [0] * pad, device="cuda", dtype=torch.int32
            )
            raw_loc = torch.tensor(
                [64 * (1 + r) + p for r, p in rows] + [0] * pad,
                device="cuda",
                dtype=torch.int64,
            )
            values = torch.randn((len(rows) + pad, 1024), device="cuda")
            latent = torch.full(
                (len(values), 512), 27, device="cuda", dtype=torch.bfloat16
            )
            native_latent = torch.full_like(latent, 27)
            finished = torch.full_like(latent, 13)
            args = (values, self.weight, positions, req, raw_loc, 1e-6, self.freqs)
            kwargs = dict(page_size=32, ring_size=ring)
            if mode == "prefill":
                starts = torch.tensor(
                    [0, *torch.tensor(counts).cumsum(0).tolist()[:-1]],
                    device="cuda",
                    dtype=torch.int32,
                )
                lens = torch.tensor(counts, device="cuda", dtype=torch.int32)
                c2_prefill_norm_rope_store(
                    args[0],
                    state,
                    *args[1:],
                    cache,
                    starts,
                    lens,
                    out=latent,
                    layout=KVLayout.V4,
                    **kwargs,
                )
                c2_prefill_norm_rope_finished(
                    args[0],
                    native_state,
                    *args[1:],
                    finished,
                    starts,
                    lens,
                    out=native_latent,
                    **kwargs,
                )
            else:
                kwargs["draft_len"] = 5 if mode == "verify" else 1
                c2_decode_norm_rope_store(
                    args[0],
                    state,
                    *args[1:],
                    cache,
                    out=latent,
                    layout=KVLayout.V4,
                    **kwargs,
                )
                c2_decode_norm_rope_finished(
                    args[0],
                    native_state,
                    *args[1:],
                    finished,
                    out=native_latent,
                    **kwargs,
                )
            self.assertTrue(torch.equal(state, native_state))
            self._assert_sources(
                latent, native_latent, finished, cache, positions, raw_loc, 2
            )
            prefixes = [p + count for p, count in zip(prefixes, counts)]

    def test_c2_decode_preserves_carried_pairs_and_index_sources(self):
        self._run_c2("decode")

    def test_c2_verify_preserves_in_block_pairs_and_padding(self):
        self._run_c2("verify")

    def test_c2_prefill_preserves_ring_wrap_and_chunk_boundary(self):
        self._run_c2("prefill")

    def test_c2_accepted_prefix_rejects_tail(self):
        """A next verify reads only the actually committed C2 timeline."""
        ring, max_pos, generator = 8, 512, torch.Generator(device="cuda")
        generator.manual_seed(411)
        inv_freq = 1.0 / (
            1e5 ** (torch.arange(0, 64, 2, device="cuda", dtype=torch.float32) / 64)
        )
        angles = torch.outer(torch.arange(max_pos, device="cuda"), inv_freq)
        self.freqs = torch.view_as_real(torch.polar(torch.ones_like(angles), angles))
        self.freqs = self.freqs.flatten(-2)
        weight = torch.randn(512, device="cuda", generator=generator).bfloat16()

        def native(tokens, state, start):
            count = tokens.shape[0]
            out = torch.full((count, 512), 77, device="cuda", dtype=torch.bfloat16)
            finished = torch.full_like(out, 99)
            c2_decode_norm_rope_finished(
                tokens,
                state,
                weight,
                torch.arange(start, start + count, device="cuda", dtype=torch.int32),
                torch.ones(count, device="cuda", dtype=torch.int64),
                torch.tensor(
                    [((pos // 2 + 1) << 1) | 1 for pos in range(start, start + count)],
                    device="cuda",
                    dtype=torch.int32,
                ),
                1e-6,
                self.freqs,
                finished,
                page_size=32,
                ring_size=ring,
                draft_len=count if count > 1 else 1,
                out=out,
            )
            return out, finished

        def clean(tokens, state, start):
            rows = []
            for i in range(tokens.shape[0]):
                out, finished = native(tokens[i : i + 1], state, start + i)
                if (start + i) % 2:
                    rows.append((out[0].clone(), finished[0].clone()))
            return rows

        def check(prefix, accepted):
            warm_state = torch.zeros((32, 1024), device="cuda")
            warm = torch.randn((1, 1024), device="cuda", generator=generator)
            native(warm, warm_state, prefix - 1)
            spec_state, clean_state = warm_state.clone(), warm_state.clone()
            proposed = torch.randn((6, 1024), device="cuda", generator=generator)
            native(proposed, spec_state, prefix)
            clean(proposed[:accepted], clean_state, prefix)
            actual = torch.randn((6, 1024), device="cuda", generator=generator)
            start = prefix + accepted
            spec_out, spec_finished = native(actual, spec_state, start)
            oracle_state = clean_state.clone()
            expected = clean(actual, oracle_state, start)
            expected = iter(expected)
            for pos, (out, finished) in enumerate(zip(spec_out, spec_finished), start):
                if pos % 2:
                    expected_out, expected_finished = next(expected)
                    self.assertTrue(torch.equal(out, expected_out))
                    self.assertTrue(torch.equal(finished, expected_finished))

            # An even final position parks the live partner for the next row.
            if (start + 5) % 2 == 0:
                pending_pos = start + 5
                pending = ring + pending_pos % ring
                self.assertTrue(
                    torch.equal(spec_state[pending], oracle_state[pending]),
                    f"pending pair poison, prefix={prefix}, accept={accepted}",
                )
            # Request 0 is padding-like probe state, separate from request 1.
            self.assertTrue(
                torch.equal(spec_state[:ring], warm_state[:ring]),
                f"request-slot lifetime leak, prefix={prefix}, accept={accepted}",
            )
            return actual, start, oracle_state

        controls = []
        for prefix, accepted in product((7, 8, 127, 128, 255, 256), range(1, 7)):
            controls.append(check(prefix, accepted))

        # A rejected position that is still live must affect the next completed
        # group. The control differs from the clean oracle at that real output.
        actual, start, clean_state = controls[0]
        poisoned = clean_state.clone()
        poisoned[ring + (start + 4) % ring] = torch.randn(
            1024, device="cuda", generator=generator
        )
        bad_out, bad_finished = native(actual[5:], poisoned, start + 5)
        clean_out, clean_finished = native(actual[5:], clean_state.clone(), start + 5)
        self.assertFalse(torch.equal(bad_out, clean_out))
        self.assertFalse(torch.equal(bad_finished, clean_finished))


if __name__ == "__main__":
    unittest.main()

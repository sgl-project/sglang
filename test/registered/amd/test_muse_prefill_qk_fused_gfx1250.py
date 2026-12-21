"""gfx1250 Muse Spark prefill: fused QK norm / RoPE / FP8 K/V store / |q| maxima against the unfused sequence.

The default prefill stack runs ``fused_qk_norm`` (norm + RoPE), ``launch_reshape_and_cache_flash`` (FP8 K/V into
the NHD page-16 pool) and ``quantize_q_fp8`` (|q| absmax, FP8 Q with a per-tensor descale) as four launches
(five with the absmax's zero fill); ``fused_qk_norm_kv_store`` + ``quantize_q_fp8_from_partials`` do the same
work in two. Everything must be bitwise: the BF16 q / k, every byte of the K/V pools (untouched slots included),
the FP8 Q bytes and the descale, at 1 / 7 / 2048 / 2061 / 16384 rows, with and without RoPE, for the TP
(q|k|v|gate) and Ulysses (q|k|v) row layouts at TP8 (2 KV heads) and TP4 (4), a ragged multi-request slot
mapping with skipped (-1) rows, and the 2047-window layers' full -> SWA slot mapping. The backend hand-off of
the maxima (``MusePrefillQAbsmax``) must match only the very Q storage it was offered.
"""

import unittest

import torch

from sglang.srt.utils.device import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd")

D, PAGE = 64, 16
GQA = 8  # query heads per KV head; 2 KV heads at TP8, 4 at TP4
EPS = 1e-5
Q_SCALE = 1.7  # a non-trivial query scale, applied to the BF16-rounded normed value
MAX_POSITION = 131072
DEVICE = "cuda"


def _rope_cache():
    from sglang.srt.layers.rotary_embedding import get_rope

    rope = get_rope(
        D,
        rotary_dim=D,
        max_position=MAX_POSITION,
        base=500000,
        is_neox_style=False,
        dtype=torch.float32,
    ).to(DEVICE)
    cache = rope.cos_sin_cache
    assert cache.dtype == torch.float32 and cache.is_contiguous()
    return cache


def _qkv_views(rows: int, layout: str, gen: torch.Generator, hk: int):
    """q / k / v as strided row views of one buffer: ``tp`` = the QKV + gate projection output, ``ulysses`` = the
    all-to-all result (q|k|v of this rank's heads)."""
    HQ, HK = GQA * hk, hk
    width = HQ * D + 2 * HK * D + (HQ * D if layout == "tp" else 0)
    qkv = torch.randn(rows, width, device=DEVICE, generator=gen).to(torch.bfloat16)
    # a few rows far out of the others' range, so the per-tensor |q| maximum is not a toss-up
    hot = torch.randint(0, rows, (5,), device=DEVICE, generator=gen)
    qkv[hot, : HQ * D] *= 37.0
    q = qkv[:, : HQ * D]
    k = qkv[:, HQ * D : HQ * D + HK * D]
    v = qkv[:, HQ * D + HK * D : HQ * D + 2 * HK * D]
    return q, k, v


def _ragged_locations(rows: int, pages: int, gen: torch.Generator, skipped: bool):
    """out_cache_loc of three requests of unequal length, each on its own run of pages, pages shuffled; with
    ``skipped`` a few rows (never all of them) point nowhere (-1), as a slot the store must skip."""
    lengths = [rows // 2 + 100, rows // 4 - 37] if rows >= 512 else [rows]
    lengths.append(rows - sum(lengths))
    page_order = torch.randperm(pages, generator=gen)
    loc = torch.empty(rows, dtype=torch.int64)
    next_page, start = 0, 0
    for n in lengths:
        n_pages = (n + PAGE - 1) // PAGE
        run = page_order[next_page : next_page + n_pages, None] * PAGE
        slots = (run + torch.arange(PAGE)[None, :]).reshape(-1)
        loc[start : start + n] = slots[:n]
        next_page += n_pages
        start += n
    assert next_page <= pages
    n_skip = min(3, rows // 2) if skipped else 0
    if n_skip:
        loc[torch.randint(0, rows, (n_skip,), generator=gen)] = -1
    return loc.to(DEVICE)


def _byte_diff(out: torch.Tensor, ref: torch.Tensor) -> str:
    """Element-level account of where ``out`` differs from ``ref`` (same shape and dtype): count, first index and
    the two values there, NaN counts; empty when the bytes are equal."""
    a, b = out.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8)
    differ = a != b
    if not bool(differ.any()):
        return ""
    flat = differ.reshape(-1).nonzero().reshape(-1)
    first = int(flat[0])
    index = tuple(int(i) for i in torch.unravel_index(flat[0], out.shape))
    o, r = out.reshape(-1)[first].float().item(), ref.reshape(-1)[first].float().item()
    rows = differ.reshape(out.shape[0], -1).any(dim=1).nonzero().reshape(-1)
    nan_out = int(out.float().isnan().sum())
    nan_ref = int(ref.float().isnan().sum())
    return (
        f"{int(differ.sum())} of {a.numel()} bytes differ in {rows.numel()} rows;"
        f" first at {index}: out {int(a.reshape(-1)[first])} ({o})"
        f" vs ref {int(b.reshape(-1)[first])} ({r}); first rows {rows[:8].tolist()};"
        f" NaN out {nan_out} ref {nan_ref}"
    )


def _pools(slots: int, gen: torch.Generator, hk: int):
    """Two identical FP8 pools [slots, HK, D] filled with the same random bytes, so untouched slots must stay
    equal as well."""
    raw = torch.randint(0, 256, (slots, hk, D), dtype=torch.uint8, generator=gen)
    k_ref = raw.to(DEVICE).view(torch.float8_e4m3fn)
    v_ref = raw.flip(0).to(DEVICE).view(torch.float8_e4m3fn)
    return (k_ref, v_ref), (k_ref.clone(), v_ref.clone())


@unittest.skipUnless(is_gfx1250_supported(), "requires an AMD gfx1250 GPU")
class TestMusePrefillQkFused(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.cos_sin = _rope_cache()
        cls.k_scale = torch.tensor([0.8125], device=DEVICE)
        cls.v_scale = torch.tensor([1.375], device=DEVICE)

    def _run(
        self,
        rows: int,
        layout: str,
        use_rope: bool,
        swa: bool,
        seed: int = 0,
        hk: int = 2,
    ):
        from sglang.kernels.ops.attention.muse_extend_gfx1250 import (
            quantize_q_fp8,
            quantize_q_fp8_from_partials,
        )
        from sglang.kernels.ops.kvcache.cache_ops import (
            launch_reshape_and_cache_flash,
        )
        from sglang.srt.rocm_muse_spark.muse_qk_norm import (
            fused_qk_norm,
            fused_qk_norm_kv_store,
        )

        HQ, HK = GQA * hk, hk
        gen = torch.Generator().manual_seed(seed)
        dev_gen = torch.Generator(device=DEVICE).manual_seed(seed)
        q, k, v = _qkv_views(rows, layout, dev_gen, hk)
        positions = torch.randint(
            0, MAX_POSITION, (rows,), device=DEVICE, generator=dev_gen
        )
        rope = (positions, self.cos_sin) if use_rope else None
        full_pages = rows // PAGE + 8
        # reshape_and_cache_flash indexes the SWA table with the raw slot before its own ``slot < 0`` check, so a
        # -1 row is undefined for the reference on window layers (production prefill rows never carry -1); the
        # fused kernel's skipping is checked separately below.
        loc = _ragged_locations(rows, full_pages, gen, skipped=not swa)
        full_slots = full_pages * PAGE
        mapping = None
        pool_slots = full_slots
        if swa:
            # the SWA allocator's full -> SWA table: a smaller pool, unused full slots 0, trailing -1 for loc -1
            swa_slots = (rows // PAGE + 4) * PAGE
            used = loc[loc >= 0].unique()
            table = torch.zeros(full_slots + 1, dtype=torch.int64)
            swa_perm = torch.randperm(swa_slots, generator=gen)
            table[used.cpu()] = swa_perm[: used.numel()]
            table[-1] = -1
            mapping = table.to(DEVICE)
            pool_slots = swa_slots
        (k_ref, v_ref), (k_out, v_out) = _pools(pool_slots, gen, hk)
        k_fill, v_fill = k_out.clone(), v_out.clone()  # the pools before any store

        # the unfused sequence of the default path
        qo_ref, ko_ref = fused_qk_norm(q, k, D, EPS, Q_SCALE, rope)
        launch_reshape_and_cache_flash(
            ko_ref.view(rows, HK, D),
            v.view(rows, HK, D),
            k_ref.view(-1, PAGE, HK, D),
            v_ref.view(-1, PAGE, HK, D),
            loc,
            mapping.long() if mapping is not None else None,
            k_scale=self.k_scale,
            v_scale=self.v_scale,
        )
        q8_ref, descale_ref = quantize_q_fp8(qo_ref, HQ)

        qo, ko, partials, copies = fused_qk_norm_kv_store(
            q,
            k,
            v,
            D,
            EPS,
            Q_SCALE,
            rope,
            k_out,
            v_out,
            loc,
            mapping,
            self.k_scale,
            self.v_scale,
        )
        self.assertIsNone(copies)
        q8, descale = quantize_q_fp8_from_partials(qo, HQ, partials)
        torch.cuda.synchronize()

        self.assertEqual(partials.numel(), (rows + 7) // 8)
        self.assertEqual(_byte_diff(qo, qo_ref), "", "bf16 q")
        self.assertEqual(_byte_diff(ko, ko_ref), "", "bf16 k")
        self.assertEqual(partials.max().item(), qo_ref.abs().amax().float().item())
        slots = loc[loc >= 0]
        if mapping is not None:
            slots = mapping[slots]
        for name, out, ref in (("K pool", k_out, k_ref), ("V pool", v_out, v_ref)):
            diff = _byte_diff(out, ref)
            if diff:
                hit = out.view(torch.uint8) != ref.view(torch.uint8)
                hit = hit.reshape(hit.shape[0], -1).any(dim=1)
                written = torch.zeros_like(hit)
                written[slots] = True
                diff += (
                    f"; differing slots: {int((hit & written).sum())} written,"
                    f" {int((hit & ~written).sum())} never written"
                )
            self.assertEqual(diff, "", name)
        self.assertEqual(
            descale.item(), descale_ref.item(), f"q descale {descale} vs {descale_ref}"
        )
        self.assertEqual(_byte_diff(q8, q8_ref), "", "fp8 q bytes")
        # the store did reach the pool: every mapped row's K/V slot changed from the random fill
        self.assertGreater(slots.numel(), 0)
        after, before = k_out.view(torch.uint8), k_fill.view(torch.uint8)
        self.assertFalse(torch.equal(after[slots], before[slots]))
        # With the FP8 copies (the FlyDSL extend's operands): the same pool bytes, the same bf16 q / k and
        # partials, and the copies hold every token's stored bytes in token order (rows without a slot too).
        k_cp, v_cp = k_fill.clone(), v_fill.clone()
        qo2, ko2, partials2, (k8, v8) = fused_qk_norm_kv_store(
            q,
            k,
            v,
            D,
            EPS,
            Q_SCALE,
            rope,
            k_cp,
            v_cp,
            loc,
            mapping,
            self.k_scale,
            self.v_scale,
            fp8_copies=True,
        )
        torch.cuda.synchronize()
        self.assertEqual(_byte_diff(qo2, qo), "", "bf16 q with copies")
        self.assertEqual(_byte_diff(ko2, ko), "", "bf16 k with copies")
        self.assertEqual(_byte_diff(partials2, partials), "", "partials with copies")
        self.assertEqual(_byte_diff(k_cp, k_out), "", "K pool with copies")
        self.assertEqual(_byte_diff(v_cp, v_out), "", "V pool with copies")
        self.assertEqual((k8.shape, k8.dtype), ((rows, HK * D), k_out.dtype))
        self.assertEqual((v8.shape, v8.dtype), ((rows, HK * D), v_out.dtype))
        rows_with_slot = (loc >= 0).nonzero().squeeze(1)
        self.assertEqual(
            _byte_diff(k8[rows_with_slot], k_out.view(-1, HK * D)[slots]), "", "k8"
        )
        self.assertEqual(
            _byte_diff(v8[rows_with_slot], v_out.view(-1, HK * D)[slots]), "", "v8"
        )
        # rows without a slot: the same FP8 of their K/V as the reference store would make (torch's fp32 -> e4m3
        # cast, which agrees with the kernel's away from the FP8 range; the pool comparison above is the
        # byte-for-byte check of the kernel's own rounding)
        k8_ref = (ko_ref.float() / self.k_scale).to(k_out.dtype)
        v8_ref = (v.float() / self.v_scale).to(v_out.dtype)
        self.assertEqual(_byte_diff(k8, k8_ref), "", "k8 every row")
        self.assertEqual(_byte_diff(v8, v8_ref), "", "v8 every row")
        if swa:
            # -1 rows on a window layer: the fused kernel skips them (slot checked before the table lookup);
            # every other slot gets the same bytes as without them, the skipped rows' slots keep the fill
            skip = torch.randint(0, rows, (3,), device=DEVICE, generator=dev_gen)
            loc_skip = loc.clone()
            loc_skip[skip] = -1
            k_skip, v_skip = k_fill.clone(), v_fill.clone()
            fused_qk_norm_kv_store(
                q,
                k,
                v,
                D,
                EPS,
                Q_SCALE,
                rope,
                k_skip,
                v_skip,
                loc_skip,
                mapping,
                self.k_scale,
                self.v_scale,
            )
            skipped = mapping[loc[skip]]
            kept = torch.ones(pool_slots, dtype=torch.bool, device=DEVICE)
            kept[skipped] = False
            for name, out, same, fill in (
                ("K pool (-1 rows)", k_skip, k_out, k_fill),
                ("V pool (-1 rows)", v_skip, v_out, v_fill),
            ):
                self.assertEqual(_byte_diff(out[kept], same[kept]), "", name)
                self.assertEqual(
                    _byte_diff(out[skipped], fill[skipped]), "", name + " skipped slots"
                )

    def test_tp_layout_2048_rows(self):
        self._run(2048, "tp", use_rope=True, swa=False)

    def test_ulysses_layout_16384_rows(self):
        self._run(16384, "ulysses", use_rope=True, swa=False, seed=1)

    def test_ulysses_layout_2048_rows_no_rope(self):
        self._run(2048, "ulysses", use_rope=False, swa=False, seed=2)

    def test_swa_mapping_16384_rows(self):
        self._run(16384, "tp", use_rope=True, swa=True, seed=3)

    def test_swa_mapping_2048_rows_ulysses(self):
        self._run(2048, "ulysses", use_rope=True, swa=True, seed=4)

    def test_ragged_odd_rows(self):
        # rows not a multiple of the token block: the tail block is partly out of range
        self._run(2048 + 13, "tp", use_rope=True, swa=False, seed=5)

    def test_single_row(self):
        # one program, one live token
        self._run(1, "tp", use_rope=True, swa=False, seed=6)

    def test_seven_rows_swa(self):
        # one program, all of it the tail of the token block
        self._run(7, "ulysses", use_rope=True, swa=True, seed=7)

    def test_tp4_heads_2048_rows(self):
        # 4 KV heads x 32 query heads (TP4): 2048-wide q rows, 256-wide k / v
        self._run(2048, "tp", use_rope=True, swa=False, seed=8, hk=4)

    def test_tp4_heads_swa_ulysses(self):
        self._run(2048 + 5, "ulysses", use_rope=True, swa=True, seed=9, hk=4)

    def test_q_absmax_handoff(self):
        from sglang.srt.layers.attention.aiter_backend import MusePrefillQAbsmax
        from sglang.srt.rocm_muse_spark import attention_kv_write

        HQ = GQA * 2
        q = torch.zeros(64, HQ * D, dtype=torch.bfloat16, device=DEVICE)
        partials = torch.ones(8, device=DEVICE)
        handoff = MusePrefillQAbsmax()
        self.assertIsNone(handoff.take(q))
        self.assertIsNone(handoff.take_stored(q))
        handoff.offer(q, partials)
        self.assertIs(handoff.take(q), partials)
        self.assertIsNone(handoff.take_stored(q))  # no FP8 copies offered
        # the backend's dense view of the same storage
        self.assertIs(handoff.take(q.view(64, HQ, D)), partials)
        # a copy, a row slice (padded rows) or another dtype is not the offered Q
        self.assertIsNone(handoff.take(q.contiguous().clone()))
        self.assertIsNone(handoff.take(q[:63]))
        self.assertIsNone(handoff.take(q.view(torch.int16)))
        handoff.clear()
        self.assertIsNone(handoff.take(q))
        k8 = torch.zeros(64, 2 * D, dtype=torch.float8_e4m3fn, device=DEVICE)
        v8 = torch.ones_like(k8)
        handoff.offer(q, partials, (k8, v8))
        stored = handoff.take_stored(q.view(64, HQ, D))
        self.assertIsNotNone(stored)
        self.assertIs(stored[0], k8)
        self.assertIs(stored[1], v8)
        self.assertIs(stored[2], partials)
        self.assertIsNone(handoff.take_stored(q[:63]))
        handoff.clear()
        shared = attention_kv_write.MUSE_PREFILL_Q_ABSMAX
        with attention_kv_write.offered_q_absmax(q, partials):
            self.assertIs(shared.take(q), partials)
            self.assertIsNone(shared.take_stored(q))
        self.assertIsNone(shared.take(q))
        with attention_kv_write.offered_q_absmax(q, partials, (k8, v8)):
            self.assertIs(shared.take(q), partials)
            self.assertIs(shared.take_stored(q)[0], k8)
        self.assertIsNone(shared.take_stored(q))
        with attention_kv_write.offered_q_absmax(q, None):
            self.assertIsNone(shared.take(q))


if __name__ == "__main__":
    unittest.main()

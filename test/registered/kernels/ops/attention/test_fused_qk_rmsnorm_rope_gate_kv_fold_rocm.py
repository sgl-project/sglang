"""The ROCm QSA KV fold of the fused Q/K norm-RoPE-gate kernel: the K programs also
cast K/V to FP8 E4M3FN and write the pool, and must leave q/k/gate and the pool
bitwise what the unfolded kernel plus MHATokenToKVPool.set_kv_buffer produce; q/k
also match an fp32 torch reference within a bf16 rounding bound."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention import fused_qk_rmsnorm_rope_gate as fused_mod
from sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import (
    fused_qk_gemma_rmsnorm_rope_gate,
)
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# The fold is gated to gfx95 and only measured on MI355X.
register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

# Qwen4 QSA attention as served: 24 Q heads, 2 KV heads, head_dim 256, rotary 64.
NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM, ROTARY_DIM = 24, 2, 256, 64
POOL_SLOTS = 256
SENTINEL = 0x5A


@triton.jit
def _fp8_bits_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, fused_mod._fp8e4m3fn_bits(x), mask=mask)


def _fp8_bits(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=torch.uint8, device=x.device)
    _fp8_bits_kernel[(triton.cdiv(x.numel(), 1024),)](x, out, x.numel(), BLOCK=1024)
    return out


def _new_pool() -> MHATokenToKVPool:
    pool = MHATokenToKVPool(
        size=POOL_SLOTS,
        page_size=1,
        dtype=torch.float8_e4m3fn,
        head_num=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        layer_num=1,
        device="cuda",
        enable_memory_saver=False,
        enable_alt_stream=False,
        kv_cache_layout="nhd",
    )
    pool.k_buffer[0].view(torch.uint8).fill_(SENTINEL)
    pool.v_buffer[0].view(torch.uint8).fill_(SENTINEL)
    return pool


class TestKVFoldBitwise(CustomTestCase):
    def setUp(self):
        if torch.version.hip is None or not torch.cuda.is_available():
            self.skipTest("the KV fold is a ROCm kernel path")
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        torch.manual_seed(0)
        self.rope = MRotaryEmbedding(
            head_size=HEAD_DIM,
            rotary_dim=ROTARY_DIM,
            max_position_embeddings=4096,
            base=10000,
            is_neox_style=True,
            dtype=torch.bfloat16,
            mrope_section=[11, 11, 10],
            mrope_interleaved=True,
        ).to("cuda")

    def test_fp8_bits_match_tensor_to_for_every_16_bit_value(self):
        """Every bf16 and fp16 bit pattern (subnormals, 448..480, overflow, inf,
        NaN, -0) casts to the bits Tensor.to(float8_e4m3fn) gives, which is what
        set_kv_buffer stores."""
        patterns = torch.arange(-(2**15), 2**15, dtype=torch.int32, device="cuda")
        patterns = patterns.to(torch.int16)
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                x = patterns.view(dtype)
                want = x.to(torch.float8_e4m3fn).view(torch.uint8)
                got = _fp8_bits(x.float())
                bad = (got != want).nonzero().flatten()
                self.assertEqual(
                    bad.numel(),
                    0,
                    f"{bad.numel()} mismatches, first bits "
                    f"{patterns[bad[:4]].tolist()}",
                )

    def _inputs(self, num_tokens, dtype, mrope):
        q_size, kv_size = NUM_Q_HEADS * HEAD_DIM, NUM_KV_HEADS * HEAD_DIM
        qkv = torch.randn(
            num_tokens, 2 * q_size + 2 * kv_size, device="cuda", dtype=dtype
        )
        # V reaches the pool unnormalized: put the FP8 edge values in it.
        edges = torch.tensor(
            [448.0, 464.0, 480.0, 1e4, -1e4, float("inf"), float("nan"), -0.0]
            + [2.0**-7, 2.0**-9, 2.0**-10, 3 * 2.0**-10, 2.0**-6, -(2.0**-8)],
            device="cuda",
            dtype=dtype,
        )
        qkv[:, -edges.numel() :] = edges
        q_gate, k, v = qkv.split([2 * q_size, kv_size, kv_size], dim=-1)
        # Large K weights push normalized K past the FP8 range (cast to NaN 0x7F).
        k_weight = torch.randn(HEAD_DIM, device="cuda", dtype=dtype) * 200
        q_weight = torch.randn(HEAD_DIM, device="cuda", dtype=dtype)
        steps = torch.arange(num_tokens, device="cuda") * 37 % 4000
        # Distinct temporal / height / width rows, so the axis map is exercised.
        positions = (
            torch.stack([steps, (steps * 3 + 1) % 4000, (steps * 7 + 2) % 4000])
            if mrope
            else steps
        )
        # Decode-style slots: distinct, with the first rows on padding slot 0.
        loc = torch.randperm(POOL_SLOTS - 1, device="cuda")[:num_tokens] + 1
        loc[: min(2, num_tokens - 1)] = 0
        return q_gate, k, v, q_weight, k_weight, positions, loc

    def _run(
        self, q_gate, k, v, q_weight, k_weight, positions, kv_cache=None, copy_gate=True
    ):
        mrope = positions.dim() == 2
        return fused_qk_gemma_rmsnorm_rope_gate(
            q_gate,
            k,
            q_weight,
            k_weight,
            self.rope.cos_sin_cache,
            positions,
            1e-6,
            NUM_Q_HEADS,
            NUM_KV_HEADS,
            HEAD_DIM,
            ROTARY_DIM,
            has_gate=True,
            mrope_axis_map=self.rope.axis_map if mrope else None,
            copy_gate=copy_gate,
            v=v if kv_cache is not None else None,
            kv_cache=kv_cache,
        )

    def _reference(self, q_gate, k, q_weight, k_weight, positions):
        """fp32 torch q/k (GemmaRMSNorm rounded to the activation dtype, NeoX RoPE
        on the first ROTARY_DIM lanes at each lane's mrope axis, tail passed
        through), each with the magnitude its rounding error scales with, and the
        gate halves of q_gate."""
        num_tokens, dtype, half = q_gate.shape[0], q_gate.dtype, ROTARY_DIM // 2
        lanes = torch.arange(half, device="cuda")
        if positions.dim() == 2:
            pos = positions[self.rope.axis_map].t()
        else:
            pos = positions[:, None].expand(num_tokens, half)
        cache = self.rope.cos_sin_cache.float()
        cos = cache[pos, lanes][:, None]
        sin = cache[pos, half + lanes][:, None]

        def norm_rope(x, weight):
            x = x.float()
            inv_rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
            xn = (x * inv_rms * (weight.float() + 1.0)).to(dtype).float()
            x1, x2, tail = (
                xn[..., :half],
                xn[..., half:ROTARY_DIM],
                xn[..., ROTARY_DIM:],
            )
            out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, tail], -1)
            scale = torch.cat(
                [
                    (x1 * cos).abs() + (x2 * sin).abs(),
                    (x2 * cos).abs() + (x1 * sin).abs(),
                    tail.abs(),
                ],
                -1,
            )
            return out, scale

        q_heads = q_gate.reshape(num_tokens, NUM_Q_HEADS, 2, HEAD_DIM)
        k_heads = k.reshape(num_tokens, NUM_KV_HEADS, HEAD_DIM)
        return (
            norm_rope(q_heads[:, :, 0], q_weight),
            norm_rope(k_heads, k_weight),
            q_heads[:, :, 1].contiguous(),
        )

    def _check_reference(self, got, q_gate, k, q_weight, k_weight, positions):
        num_tokens = q_gate.shape[0]
        q_ref, k_ref, gate_ref = self._reference(
            q_gate, k, q_weight, k_weight, positions
        )
        for name, out, (ref, scale) in (("q", got[0], q_ref), ("k", got[1], k_ref)):
            err = (out.float().view(ref.shape) - ref).abs()
            # One bf16 ulp of each term (the kernel's rsqrt and summation order can
            # move the rounded norm by one) plus the final rounding, with margin.
            bound = scale * 2.0**-6 + ref.abs() * 2.0**-8 + 1e-6
            bad = int((err > bound).sum())
            self.assertEqual(bad, 0, f"{name}: {bad} elements off the fp32 reference")
        self.assertTrue(
            torch.equal(
                got[2].reshape(gate_ref.shape).view(torch.int16),
                gate_ref.view(torch.int16),
            ),
            f"gate at T={num_tokens}",
        )

    def test_fold_matches_unfolded_kernel_plus_set_kv_buffer(self):
        """At decode (T=1, 8), verify / draft extend (T=32) and a large verify batch
        (T=192), 1-D and mrope positions, bf16, with the gate copied and as the
        in-place view the Qwen3.5 prepare uses (copy_gate=False): q/k/gate unchanged
        by the fold and within rounding of an fp32 reference, the K/V pool rows
        identical to set_kv_buffer's, and slot 0 left untouched; int32 slots too."""
        for copy_gate in (False, True):
            for num_tokens in (1, 8, 32, 192):
                for mrope in (False, True):
                    with self.subTest(T=num_tokens, mrope=mrope, copy_gate=copy_gate):
                        self._check_fold(
                            num_tokens, torch.bfloat16, mrope, copy_gate=copy_gate
                        )
        with self.subTest(T=32, mrope=True, loc="int32"):
            self._check_fold(32, torch.bfloat16, True, loc_dtype=torch.int32)

    def test_slots_outside_the_pool_are_not_written(self):
        """store_cache device-asserts a slot outside the pool; the fold never writes
        one (nor a negative one), so the pool equals the store of the valid rows."""
        for copy_gate in (False, True):
            with self.subTest(copy_gate=copy_gate):
                self._check_outside_slots(copy_gate)

    def _check_outside_slots(self, copy_gate):
        q_gate, k, v, q_weight, k_weight, positions, loc = self._inputs(
            8, torch.bfloat16, mrope=True
        )
        got_pool = _new_pool()
        buffers = got_pool.get_fp8_cast_store_buffers(0)
        rows = buffers[0].shape[0]
        bad = loc.clone()
        bad[2], bad[3], bad[4] = rows, 10**6, -3
        args = (q_gate, k, v, q_weight, k_weight, positions)
        want = self._run(*args, copy_gate=copy_gate)
        want_pool = _new_pool()
        valid = torch.where((bad > 0) & (bad < rows), bad, torch.zeros_like(bad))
        want_pool.set_kv_buffer(
            SimpleNamespace(layer_id=0),
            valid,
            want[1].view(8, NUM_KV_HEADS, HEAD_DIM),
            v.view(8, NUM_KV_HEADS, HEAD_DIM),
        )
        got = self._run(*args, kv_cache=(*buffers, bad), copy_gate=copy_gate)
        for name, a, b in zip(("q", "k", "gate"), got, want):
            self.assertTrue(torch.equal(a.view(torch.int16), b.view(torch.int16)), name)
        for name, a, b in (
            ("k pool", got_pool.k_buffer[0], want_pool.k_buffer[0]),
            ("v pool", got_pool.v_buffer[0], want_pool.v_buffer[0]),
        ):
            self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)), name)

    def test_fp16_activations_are_rejected(self):
        """The fp16 build without the fold rounds the RoPE products differently, so
        the fold is bf16-only (the layer keeps the store for fp16 models)."""
        q_gate, k, v, q_weight, k_weight, positions, loc = self._inputs(
            8, torch.float16, mrope=True
        )
        pool = _new_pool()
        with self.assertRaises(ValueError):
            self._run(
                q_gate,
                k,
                v,
                q_weight,
                k_weight,
                positions,
                kv_cache=(*pool.get_fp8_cast_store_buffers(0), loc),
            )

    def _check_fold(
        self, num_tokens, dtype, mrope, loc_dtype=torch.int64, copy_gate=True
    ):
        q_gate, k, v, q_weight, k_weight, positions, loc = self._inputs(
            num_tokens, dtype, mrope
        )
        args = (q_gate, k, v, q_weight, k_weight, positions)

        want_pool = _new_pool()
        want = self._run(*args, copy_gate=copy_gate)
        want_pool.set_kv_buffer(
            SimpleNamespace(layer_id=0),
            loc,
            want[1].view(num_tokens, NUM_KV_HEADS, HEAD_DIM),
            v.view(num_tokens, NUM_KV_HEADS, HEAD_DIM),
        )

        got_pool = _new_pool()
        buffers = got_pool.get_fp8_cast_store_buffers(0)
        self.assertIsNotNone(buffers)
        got = self._run(
            *args, kv_cache=(*buffers, loc.to(loc_dtype)), copy_gate=copy_gate
        )

        for name, a, b in zip(("q", "k", "gate"), got, want):
            self.assertTrue(torch.equal(a.view(torch.int16), b.view(torch.int16)), name)
        self._check_reference(got, q_gate, k, q_weight, k_weight, positions)
        for name, a, b in (
            ("k pool", got_pool.k_buffer[0], want_pool.k_buffer[0]),
            ("v pool", got_pool.v_buffer[0], want_pool.v_buffer[0]),
        ):
            self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)), name)
            self.assertTrue(bool((a[0].view(torch.uint8) == SENTINEL).all()), name)

    def test_loc_shorter_than_rows_is_rejected(self):
        """A loc without a slot per row (MLP-sync padded rows), a non-integer loc
        or positions for another row count must raise, never launch: the kernel
        would read past loc or positions and write at arbitrary slots."""
        q_gate, k, v, q_weight, k_weight, positions, loc = self._inputs(
            8, torch.bfloat16, mrope=True
        )
        pool = _new_pool()
        buffers = pool.get_fp8_cast_store_buffers(0)
        for name, pos, slots in (
            ("short loc", positions, loc[:6]),
            ("float loc", positions, loc.float()),
            ("short positions", positions[:, :6], loc),
        ):
            with self.subTest(name), self.assertRaises(ValueError):
                self._run(
                    q_gate,
                    k,
                    v,
                    q_weight,
                    k_weight,
                    pos,
                    kv_cache=(*buffers, slots),
                )


class TestKVFoldGating(CustomTestCase):
    """Which forward modes and batches take the fold: excluded modes never reach the
    fused writer, intended ones still do."""

    def _backend_buffers(self, mode, plain=False):
        from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsab

        view = mock.MagicMock(spec=MHATokenToKVPool)
        view.requires_physical_write_loc = False
        view.size, view.page_size = POOL_SLOTS, 1
        view.get_fp8_cast_store_buffers.return_value = ("k_buf", "v_buf")
        kv = SimpleNamespace(plain=plain, owner=True, view=view, view_layer_id=0)
        backend = SimpleNamespace(
            _kv_shard_pool=None, kv_layers=SimpleNamespace(layer=lambda layer_id: kv)
        )
        batch = SimpleNamespace(forward_mode=mode, out_cache_loc="loc")
        with mock.patch.multiple(
            qsab,
            _is_hip=True,
            is_cp_active=lambda forward_batch: False,
            is_in_prefill_graph_scope=lambda: False,
            maybe_detect_oob=lambda *args: None,
        ):
            got = qsab.QwenSparseAttnBackend.get_fused_kv_write_buffers(
                backend, SimpleNamespace(layer_id=3), batch
            )
        return got, view

    def test_backend_folds_only_decode_verify_and_draft_extend_v2(self):
        for mode in (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DRAFT_EXTEND_V2,
        ):
            with self.subTest(mode=mode):
                got, _ = self._backend_buffers(mode)
                self.assertEqual(got, ("k_buf", "v_buf", "loc"))
        folded = (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DRAFT_EXTEND_V2,
        )
        # Every other mode (extend, mixed, idle, prebuilt, dLLM extend, and any
        # mode added later) keeps the store.
        for mode in (m for m in ForwardMode if m not in folded):
            with self.subTest(mode=mode):
                got, view = self._backend_buffers(mode)
                self.assertIsNone(got)
                view.get_fp8_cast_store_buffers.assert_not_called()

    def test_backend_keeps_the_store_for_a_plain_layer(self):
        got, _ = self._backend_buffers(ForwardMode.DECODE, plain=True)
        self.assertIsNone(got)

    def test_layer_keeps_the_store_for_padded_rows(self):
        """A batch whose out_cache_loc does not hold one slot per prepared row must
        keep the attention's store instead of folding."""
        from sglang.srt.models import qwen4_exp

        loc = torch.arange(6)
        backend = mock.MagicMock()
        backend.resolve.return_value.get_fused_kv_write_buffers.return_value = (
            "k_buf",
            "v_buf",
            loc,
        )
        layer = SimpleNamespace(qsa_kv_fold=True, attn="attn")
        batch = SimpleNamespace(forward_mode=ForwardMode.DRAFT_EXTEND_V2)
        fold_buffers = qwen4_exp.Qwen4ExpAttentionDecoderLayer._qsa_kv_fold_buffers
        with mock.patch.object(qwen4_exp, "get_attn_backend", return_value=backend):
            padded = fold_buffers(layer, torch.zeros(3, 8), batch)
            exact = fold_buffers(layer, torch.zeros(3, 6), batch)
            layer.qsa_kv_fold = False
            off = fold_buffers(layer, torch.zeros(3, 6), batch)
        self.assertIsNone(padded)
        self.assertEqual(exact, ("k_buf", "v_buf", loc))
        self.assertIsNone(off)

    def test_prepare_hands_the_cache_only_to_the_fused_prepare(self):
        """The cache buffers reach the fused prepare exactly when the layer folds;
        without them every prepare path runs with no cache."""
        from sglang.srt.models import qwen3_5

        def path(name):
            def prepare(positions, hidden_states, kv_cache=None, **kwargs):
                return name, kv_cache

            return prepare

        layer = SimpleNamespace(
            attn_output_gate=True,
            rotary_emb=SimpleNamespace(_force_native=False),
            forward_prepare_cuda_fused=path("fused"),
            forward_prepare_fused_gate=path("two-kernel"),
            forward_prepare_native=path("native"),
            forward_prepare_npu=path("npu"),
            forward_prepare_npu_prefill=path("npu"),
        )
        prepare = qwen3_5.Qwen3_5AttentionDecoderLayer._prepare_qkv_gate
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        self.assertEqual(
            prepare(layer, "positions", "hidden", batch, kv_cache="kv"), ("fused", "kv")
        )
        self.assertIsNone(prepare(layer, "positions", "hidden", batch)[1])

    def _self_attention(self, buffers, mode=ForwardMode.DECODE):
        """Runs Qwen4ExpAttentionDecoderLayer.self_attention with stub parts; returns
        what prepare received and the attention's keyword arguments (None: no call)."""
        from sglang.srt.models import qwen4_exp

        seen = {"prepare": "not called", "attn": None}
        x = torch.zeros(2, 8)

        def prepare(positions, hidden_states, forward_batch, kv_cache):
            seen["prepare"] = kv_cache
            return x, x, x, None

        def attn(q, k, v, forward_batch, **kwargs):
            seen["attn"] = kwargs
            return q

        layer = SimpleNamespace(
            is_qsa=True,
            alt_stream=None,
            kv_fp4_quant=False,
            q_size=8,
            attn=attn,
            o_proj=lambda t: (t, None),
            _qsa_kv_fold_buffers=lambda positions, forward_batch: buffers,
            _prepare_qkv_gate=prepare,
            _compute_qsa_topk_indices=lambda *args: torch.zeros(2, 4),
        )
        batch = SimpleNamespace(forward_mode=mode, _original_forward_mode=None)
        with (
            mock.patch.object(qwen4_exp, "get_is_capture_mode", return_value=False),
            mock.patch.object(qwen4_exp, "_shards_rows_over_cp", return_value=False),
        ):
            qwen4_exp.Qwen4ExpAttentionDecoderLayer.self_attention(
                layer, torch.zeros(2, dtype=torch.int64), x, batch
            )
        return seen

    def test_store_is_off_only_when_prepare_received_the_cache(self):
        buffers = ("k_buf", "v_buf", torch.arange(2))
        folded = self._self_attention(buffers)
        self.assertIs(folded["prepare"], buffers)
        self.assertIs(folded["attn"]["save_kv_cache"], False)
        stored = self._self_attention(None)
        self.assertIsNone(stored["prepare"])
        self.assertNotIn("save_kv_cache", stored["attn"])

    def test_idle_rank_never_folds(self):
        """An idle (padded) rank returns before the attention's store, so it must not
        write K/V through the fold either."""
        idle = self._self_attention(
            ("k_buf", "v_buf", torch.arange(2)), mode=ForwardMode.IDLE
        )
        self.assertIsNone(idle["prepare"])
        self.assertIsNone(idle["attn"])

    def test_layer_gate(self):
        from sglang.srt.models import qwen4_exp

        def layer(**overrides):
            fields = dict(
                is_qsa=True,
                attn_output_gate=True,
                rotary_emb=SimpleNamespace(_force_native=False),
                kv_fp4_quant=False,
            )
            fields.update(overrides)
            return SimpleNamespace(**fields)

        with (
            mock.patch.object(qwen4_exp, "_use_aiter", True),
            mock.patch.object(qwen4_exp, "fused_qk_gemma_rmsnorm_rope_gate", object()),
            mock.patch.object(qwen4_exp, "is_gfx95_supported", return_value=True),
            mock.patch.object(torch, "get_default_dtype", return_value=torch.bfloat16),
        ):
            self.assertTrue(qwen4_exp._qsa_kv_fold_enabled(layer()))
            self.assertFalse(qwen4_exp._qsa_kv_fold_enabled(layer(kv_fp4_quant=True)))
            self.assertFalse(
                qwen4_exp._qsa_kv_fold_enabled(
                    layer(rotary_emb=SimpleNamespace(_force_native=True))
                )
            )
        with mock.patch.object(qwen4_exp, "_use_aiter", False):
            self.assertFalse(qwen4_exp._qsa_kv_fold_enabled(layer()))
        # A gfx95 Triton that cannot import the kernel keeps main's 2-kernel prepare.
        with mock.patch.object(qwen4_exp, "fused_qk_gemma_rmsnorm_rope_gate", None):
            self.assertFalse(qwen4_exp._qsa_kv_fold_enabled(layer()))


if __name__ == "__main__":
    unittest.main()

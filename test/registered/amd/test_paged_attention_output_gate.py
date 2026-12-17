"""Qwen3-Next full-attention decode through aiter's fused
``paged_attention_output_gate_group_fp8_quant``.

Three things are checked, and they fail for different reasons:

1. **The kernel computes the right thing.** A single-GPU comparison against an
   fp32 eager reference (dequantize the fp8 KV, softmax, multiply by
   ``sigmoid(gate)``) across both kernel bodies -- the short-context one and
   the long-context one, which ``max_context > 32768`` selects. The gate's
   rounding is checked against the stock HIP gate separately, on inputs where
   the attention result is exact.

2. **The in-tree caller writes the KV cache, then attends over it.** The caller
   runs against a real FP8 cache, written by the kernel the backend's FP8
   decode write launches. The current token's slot is preloaded with a
   sentinel, so a missing, misplaced or late write changes the output. The
   cases where the caller must stay out of the way are checked the same way:
   no write, and the cache left untouched.

3. **The in-tree caller declines instead of raising.** Every ineligible case
   (prefill, no gate, a non-aiter backend, an aiter build without the op) must
   return ``None`` so ``Qwen3HybridAttentionDecoderLayer.self_attention`` runs
   its existing path. A crash here would take down any non-gfx950 deployment,
   so it runs on any machine, GPU or not.

Requires one gfx950 GPU for (1) and (2); skipped elsewhere. Both also skip on
Triton older than 3.9, where the aiter op declines by design and decode stays
on the unfused path.

    python -m unittest test.registered.amd.test_paged_attention_output_gate
"""

import re
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.aiter_paged_attention_output_gate import (
    _SHORT_CONTEXT_MAX,
    fused_gated_decode_attention,
    fused_gated_decode_on_backend,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.mem_cache_utils import routed
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, suite="base-c-test-large-8-gpu-amd-mi35x")

HEAD_DIM = 256


def _is_gfx950() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        arch = torch.cuda.get_device_properties(0).gcnArchName
    except Exception:
        return False
    return arch.split(":", 1)[0] == "gfx950"


def _have_op() -> bool:
    try:
        import aiter.ops.triton.attention.paged_attention_output_gate  # noqa: F401
    except ImportError:
        return False
    return True


def _triton_version() -> tuple:
    try:
        import triton
    except ImportError:
        return (0, 0)
    matched = re.match(r"(\d+)\.(\d+)", triton.__version__ or "")
    return (int(matched.group(1)), int(matched.group(2))) if matched else (0, 0)


# The aiter op is written against the Gluon API of Triton 3.9. On older Triton
# (the rocm720/rocm724 images) it reports itself unsupported and the model
# keeps the unfused path, so the GPU tests skip there instead of failing.
_OLD_TRITON = _triton_version() < (3, 9)


def _reference(
    query, key_cache, value_cache, kv_indptr, kv_indices, gate, k_scale, v_scale
):
    """fp32 eager: dequantized paged attention, then the sigmoid gate."""
    rows, heads, head_dim = query.shape
    out = torch.empty(rows, heads * head_dim, device=query.device, dtype=torch.float32)
    for t in range(rows):
        slots = kv_indices[kv_indptr[t] : kv_indptr[t + 1]].long()
        k = key_cache[slots, 0, :].to(torch.float32) * k_scale
        v = value_cache[slots, 0, :].to(torch.float32) * v_scale
        logits = (query[t].to(torch.float32) @ k.T) * (head_dim**-0.5)
        out[t] = (torch.softmax(logits, dim=-1) @ v).reshape(-1)
    return out * torch.sigmoid(gate.to(torch.float32))


def _bf16_step(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """One BF16 step at the magnitude of the larger of two fp32 values."""
    magnitude = torch.maximum(a.abs(), b.abs()).clamp_min(1.0e-30)
    return torch.pow(2.0, torch.floor(torch.log2(magnitude)) - 7)


class _ForwardMode:
    def __init__(self, decode: bool):
        self._decode = decode

    def is_decode(self) -> bool:
        return self._decode


class _ForwardBatch:
    def __init__(self, decode: bool = True, out_cache_loc=None):
        self.forward_mode = _ForwardMode(decode)
        self.out_cache_loc = out_cache_loc


class _Pool:
    def __init__(self, key_cache, value_cache):
        self._kv = (key_cache, value_cache)

    def get_kv_buffer(self, layer_id):
        return self._kv


class _DecodeBackend:
    """The decode interface the caller uses of ``AiterAttnBackend``.

    ``save_kv_cache`` launches the kernel the backend's FP8 decode write
    launches, into a cache the test owns, and counts its calls. Without a cache
    there is no ``kv_layers``, so a caller that reaches for it raises.
    """

    page_size = 1
    use_mla = False

    def __init__(
        self,
        kv_indptr,
        kv_indices,
        max_kv_len,
        cache=None,
        k_scale=None,
        v_scale=None,
        page_table=False,
    ):
        self.forward_metadata = SimpleNamespace(
            kv_indptr=kv_indptr, kv_indices=kv_indices
        )
        self.max_kv_len = max_kv_len
        self.decode_uses_page_table = page_table
        self.k_scale = k_scale
        self.v_scale = v_scale
        self.writes = 0
        if cache is not None:
            self.kv_layers = routed(_Pool(*cache)).layer_router

    def save_kv_cache(self, layer, forward_batch, k, v):
        from sglang.kernels.ops.kvcache.cache_ops import (
            launch_reshape_and_cache_flash,
        )

        self.writes += 1
        key_cache, value_cache = self.kv_layers.read(layer.layer_id).kv()
        launch_reshape_and_cache_flash(
            k,
            v,
            key_cache.view(-1, 1, layer.tp_k_head_num, layer.qk_head_dim),
            value_cache.view(-1, 1, layer.tp_v_head_num, layer.v_head_dim),
            forward_batch.out_cache_loc,
            k_scale=self.k_scale,
            v_scale=self.v_scale,
        )


class TestPagedAttentionOutputGateKernel(CustomTestCase):
    @unittest.skipUnless(
        _is_gfx950() and _have_op(), "needs a gfx950 GPU and a recent aiter"
    )
    def test_matches_fp32_reference(self):
        from aiter.ops.triton.attention.paged_attention_output_gate import (
            paged_attention_output_gate_group_fp8_quant,
            paged_attention_output_gate_supported,
        )

        torch.manual_seed(1234)
        device = torch.device("cuda", 0)
        # (heads, decode rows, context, max_context). The last column picks the
        # kernel body; the final case is above the 32768 crossover so the
        # long-context body is exercised with a real long context, not just a
        # large capacity hint.
        cases = [
            (4, 1, 1024, 8192),
            (4, 8, 4096, 8192),
            (16, 3, 2048, 8192),
            (4, 5, 8192, 65536),
            (16, 2, 40000, 65536),
        ]
        for heads, rows, context, max_context in cases:
            with self.subTest(heads=heads, rows=rows, context=context):
                lengths = [max(1, context - 7 * i) for i in range(rows)]
                total = sum(lengths)
                pages = total + 64
                query = (torch.randn(rows, heads, HEAD_DIM, device=device) * 0.3).to(
                    torch.bfloat16
                )
                gate = torch.randn(rows, heads * HEAD_DIM, device=device).to(
                    torch.bfloat16
                )
                key_cache = (torch.randn(pages, 1, HEAD_DIM, device=device) * 0.4).to(
                    torch.float8_e4m3fn
                )
                value_cache = (torch.randn(pages, 1, HEAD_DIM, device=device) * 0.4).to(
                    torch.float8_e4m3fn
                )
                kv_indptr = torch.zeros(rows + 1, dtype=torch.int32, device=device)
                kv_indptr[1:] = torch.tensor(lengths, device=device).cumsum(0)
                # Scattered slots, as a real paged cache hands them over.
                kv_indices = torch.randperm(pages, device=device)[:total].to(
                    torch.int32
                )
                k_scale = torch.tensor(0.7, device=device)
                v_scale = torch.tensor(1.3, device=device)

                ok, reason = paged_attention_output_gate_supported(
                    query, key_cache, value_cache, gate, None
                )
                if not ok and _OLD_TRITON:
                    self.skipTest(f"op unsupported on this Triton: {reason}")
                self.assertTrue(ok, reason)

                out, quantized, scales = paged_attention_output_gate_group_fp8_quant(
                    query,
                    key_cache,
                    value_cache,
                    kv_indptr,
                    kv_indices,
                    gate,
                    scale=HEAD_DIM**-0.5,
                    max_context=max_context,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    quant_dtype=None,
                )
                # SGLang asks for no FP8 epilogue: o_proj takes the BF16 tensor.
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertIsNone(quantized)
                self.assertIsNone(scales)

                ref = _reference(
                    query,
                    key_cache,
                    value_cache,
                    kv_indptr,
                    kv_indices,
                    gate,
                    k_scale,
                    v_scale,
                )
                err = (out.to(torch.float32) - ref).abs().max().item()
                # A few bf16 ULP of the largest output element. The kernel
                # accumulates in fp32 and rounds once, so this is tight.
                tol = 1.0e-2 * max(ref.abs().max().item(), 1.0e-3)
                self.assertLess(err, tol, f"max abs error {err} >= {tol}")

    @unittest.skipUnless(
        _is_gfx950() and _have_op(), "needs a gfx950 GPU and a recent aiter"
    )
    def test_gate_rounding_against_stock(self):
        """The op rounds ``sigmoid(gate)`` to BF16 before the multiply; the
        stock HIP gate multiplies by the FP32 sigmoid.

        Every row attends over a single KV token with unit scales, so the
        attention result is that token's value exactly and only the gate's
        rounding is left. The op must equal ``round_sigmoid=True`` and stay
        within one BF16 step of the stock HIP call (``round_sigmoid=False``).
        """
        from aiter.ops.triton.attention.paged_attention_output_gate import (
            paged_attention_output_gate_group_fp8_quant,
            paged_attention_output_gate_supported,
        )

        from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul

        torch.manual_seed(99)
        device = torch.device("cuda", 0)
        heads, rows, pages = 4, 6, 64
        one = torch.tensor([1.0], device=device)
        # Values e4m3 holds exactly, so the cache adds no error of its own.
        grid = torch.arange(-8, 9, device=device) * 0.25
        query = (torch.randn(rows, heads, HEAD_DIM, device=device) * 0.3).to(
            torch.bfloat16
        )
        key_cache = (torch.randn(pages, 1, HEAD_DIM, device=device) * 0.4).to(
            torch.float8_e4m3fn
        )
        kv_indptr = torch.arange(rows + 1, dtype=torch.int32, device=device)
        kv_indices = torch.randperm(pages, device=device)[:rows].to(torch.int32)

        def fused(value_cache, gate, max_context):
            ok, reason = paged_attention_output_gate_supported(
                query, key_cache, value_cache, gate, None
            )
            if not ok and _OLD_TRITON:
                self.skipTest(f"op unsupported on this Triton: {reason}")
            self.assertTrue(ok, reason)
            out, _, _ = paged_attention_output_gate_group_fp8_quant(
                query,
                key_cache,
                value_cache,
                kv_indptr,
                kv_indices,
                gate,
                scale=HEAD_DIM**-0.5,
                max_context=max_context,
                k_scale=one,
                v_scale=one,
                quant_dtype=None,
            )
            return out

        # One KV head serves every query head, so the attention result repeats.
        def attention(value_cache):
            token = value_cache[kv_indices.long(), 0, :].to(torch.float32)
            return token.to(torch.bfloat16).repeat(1, heads)

        for max_context in (8192, 65536):
            with self.subTest(case="value 1.5, gate 0.5", max_context=max_context):
                value_cache = torch.full((pages, 1, HEAD_DIM), 1.5, device=device).to(
                    torch.float8_e4m3fn
                )
                gate = torch.full(
                    (rows, heads * HEAD_DIM), 0.5, dtype=torch.bfloat16, device=device
                )
                out = fused(value_cache, gate, max_context)
                stock = fused_sigmoid_mul(attention(value_cache), gate)
                # bf16(1.5 * bf16(sigmoid(0.5))) against bf16(1.5 * sigmoid(0.5)).
                self.assertTrue(torch.all(out == 0.9296875).item())
                self.assertTrue(torch.all(stock == 0.93359375).item())

            with self.subTest(case="random gates", max_context=max_context):
                value_cache = grid[
                    torch.randint(len(grid), (pages, 1, HEAD_DIM), device=device)
                ].to(torch.float8_e4m3fn)
                gate = (torch.randn(rows, heads * HEAD_DIM, device=device) * 2).to(
                    torch.bfloat16
                )
                out = fused(value_cache, gate, max_context).to(torch.float32)
                attn = attention(value_cache)
                rounded = fused_sigmoid_mul(attn, gate, round_sigmoid=True)
                stock = fused_sigmoid_mul(attn, gate).to(torch.float32)
                mismatch = (out != rounded.to(torch.float32)).float().mean().item()
                self.assertLess(mismatch, 1.0e-3, "differs from round_sigmoid=True")
                steps = ((out - stock).abs() / _bf16_step(out, stock)).max().item()
                self.assertLessEqual(steps, 1.0, "more than one BF16 step from stock")

    @unittest.skipUnless(_have_op(), "needs the aiter op")
    def test_short_context_threshold_matches_aiter(self):
        """The caller keeps eager short-context decode on the stock path, and
        decides "short" with its own copy of aiter's crossover."""
        import aiter.ops.triton.attention.paged_attention_output_gate as op

        crossover = getattr(op, "_SHORT_CONTEXT_MAX", None)
        if crossover is None:
            self.skipTest("this aiter does not expose its crossover")
        self.assertEqual(_SHORT_CONTEXT_MAX, crossover)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
    def test_backend_exposes_save_kv_cache(self):
        """The fused caller writes the KV cache through the backend, not a copy
        of its dispatch chain. Import is ROCm-only."""
        from sglang.srt.utils import is_hip

        if not is_hip():
            self.skipTest("aiter backend is ROCm only")
        from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend

        self.assertTrue(callable(getattr(AiterAttnBackend, "save_kv_cache", None)))


@unittest.skipUnless(
    _is_gfx950() and _have_op(), "needs a gfx950 GPU and a recent aiter"
)
class TestPagedAttentionOutputGateCaller(CustomTestCase):
    """The caller against a real FP8 cache and the backend's FP8 write kernel."""

    def _case(self, max_kv_len: int):
        """A decode step whose current token is the last slot of each row.

        Those slots hold a sentinel until the caller writes them, and one row
        is a single token, so its output is that write and nothing else. The
        current K/V are exact in e4m3 after the scale, which makes the expected
        cache exact too.
        """
        from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype

        torch.manual_seed(4321)
        device = torch.device("cuda", 0)
        heads = 4
        lengths = [1, 37, 512, 3000]
        rows, total = len(lengths), sum(lengths)
        pages = total + 64
        k_scale = torch.tensor([0.5], device=device)
        v_scale = torch.tensor([2.0], device=device)

        key_cache = (torch.randn(pages, 1, HEAD_DIM, device=device) * 0.4).to(fp8_dtype)
        value_cache = (torch.randn(pages, 1, HEAD_DIM, device=device) * 0.4).to(
            fp8_dtype
        )
        kv_indptr = torch.zeros(rows + 1, dtype=torch.int32, device=device)
        kv_indptr[1:] = torch.tensor(lengths, device=device).cumsum(0)
        # Scattered slots, as a real paged cache hands them over.
        kv_indices = torch.randperm(pages, device=device)[:total].to(torch.int32)
        out_cache_loc = kv_indices[(kv_indptr[1:] - 1).long()].long()
        sentinel = torch.full((rows, HEAD_DIM), 3.0, device=device)
        key_cache[out_cache_loc, 0] = sentinel.to(fp8_dtype)
        value_cache[out_cache_loc, 0] = (-sentinel).to(fp8_dtype)

        grid = torch.arange(-8, 9, device=device) * 0.25
        k = (grid[torch.randint(len(grid), (rows, HEAD_DIM), device=device)] * 0.5).to(
            torch.bfloat16
        )
        v = (grid[torch.randint(len(grid), (rows, HEAD_DIM), device=device)] * 2.0).to(
            torch.bfloat16
        )
        expected_key = key_cache.clone()
        expected_value = value_cache.clone()
        expected_key[out_cache_loc, 0] = (k.float() / k_scale).to(fp8_dtype)
        expected_value[out_cache_loc, 0] = (v.float() / v_scale).to(fp8_dtype)

        backend = _DecodeBackend(
            kv_indptr,
            kv_indices,
            max_kv_len,
            cache=(key_cache, value_cache),
            k_scale=k_scale,
            v_scale=v_scale,
        )
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=heads,
            tp_k_head_num=1,
            tp_v_head_num=1,
            qk_head_dim=HEAD_DIM,
            v_head_dim=HEAD_DIM,
            k_scale=None,
            v_scale=None,
            scaling=HEAD_DIM**-0.5,
        )
        query = (torch.randn(rows, heads, HEAD_DIM, device=device) * 0.3).to(
            torch.bfloat16
        )
        # [Q || gate] laid out per head, as qkv_proj produces it.
        q_gate = torch.randn(rows, heads, 2 * HEAD_DIM, device=device).to(
            torch.bfloat16
        )
        return SimpleNamespace(
            backend=backend,
            layer=layer,
            batch=_ForwardBatch(out_cache_loc=out_cache_loc),
            query=query,
            k=k,
            v=v,
            gate_view=q_gate[..., HEAD_DIM:],
            gate=q_gate[..., HEAD_DIM:].reshape(rows, -1),
            key_cache=key_cache,
            value_cache=value_cache,
            before=(key_cache.clone(), value_cache.clone()),
            expected=(expected_key, expected_value),
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    def _call(self, case, gate):
        from aiter.ops.triton.attention.paged_attention_output_gate import (
            paged_attention_output_gate_group_fp8_quant,
            paged_attention_output_gate_supported,
        )

        return fused_gated_decode_on_backend(
            case.backend,
            (
                paged_attention_output_gate_group_fp8_quant,
                paged_attention_output_gate_supported,
            ),
            case.layer,
            case.query.reshape(case.query.shape[0], -1),
            case.k,
            case.v,
            gate,
            case.batch,
        )

    def _assert_declined(self, case, out):
        self.assertIsNone(out)
        self.assertEqual(case.backend.writes, 0)
        self._assert_cache(case, case.before)

    def _assert_cache(self, case, expected):
        for name, got, want in (
            ("key", case.key_cache, expected[0]),
            ("value", case.value_cache, expected[1]),
        ):
            self.assertTrue(
                torch.equal(got.view(torch.uint8), want.view(torch.uint8)),
                f"{name} cache differs from the expected contents",
            )

    def _assert_fused(self, case, out):
        if out is None and _OLD_TRITON:
            self.skipTest("op unsupported on this Triton")
        self.assertIsNotNone(out, "the fused path declined")
        # One write: exactly the current-token slots changed, to the new K/V.
        self.assertEqual(case.backend.writes, 1)
        self._assert_cache(case, case.expected)
        ref = _reference(
            case.query,
            case.expected[0],
            case.expected[1],
            case.kv_indptr,
            case.kv_indices,
            case.gate,
            case.k_scale,
            case.v_scale,
        )
        err = (out.to(torch.float32) - ref).abs().max().item()
        tol = 1.0e-2 * max(ref.abs().max().item(), 1.0e-3)
        self.assertLess(err, tol, f"max abs error {err} >= {tol}")

    def test_short_context_under_capture(self):
        """Capture mode is where a short-context deployment uses the fused
        path: the warmup runs before each graph capture, and the capture."""
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            model_capture_mode,
        )

        case = self._case(max_kv_len=8193)
        with model_capture_mode():
            out = self._call(case, case.gate)
        self._assert_fused(case, out)

    def test_long_context_eager(self):
        """The long-context kernel is not compiled per batch size, so it is
        used outside capture as well."""
        case = self._case(max_kv_len=65537)
        self._assert_fused(case, self._call(case, case.gate))

    def test_short_context_eager_keeps_stock_path(self):
        """An eager short-context step would compile the kernel for its batch
        size while the request waits. The caller declines and writes nothing:
        the stock path owns the KV write then."""
        case = self._case(max_kv_len=8193)
        self._assert_declined(case, self._call(case, case.gate))

    def test_strided_gate_declines_without_copying(self):
        """The native prologue's gate is a strided view into ``[Q || gate]``.
        The caller declines it instead of flattening it: no allocation, and no
        KV write."""
        case = self._case(max_kv_len=65537)
        self.assertFalse(case.gate_view.is_contiguous())
        # Once before measuring, so one-time imports are out of the count.
        self.assertIsNone(self._call(case, case.gate_view))
        allocations = torch.cuda.memory_stats(0)["allocation.all.allocated"]
        out = self._call(case, case.gate_view)
        self.assertEqual(
            torch.cuda.memory_stats(0)["allocation.all.allocated"], allocations
        )
        self._assert_declined(case, out)


class TestPagedAttentionOutputGateFallback(CustomTestCase):
    """The ineligible cases must return None, never raise. No GPU needed."""

    def test_no_gate(self):
        self.assertIsNone(
            fused_gated_decode_attention(None, None, None, None, None, _ForwardBatch())
        )

    def test_not_decode(self):
        self.assertIsNone(
            fused_gated_decode_attention(
                None,
                None,
                None,
                None,
                torch.zeros(1, 1024),
                _ForwardBatch(decode=False),
            )
        )

    def test_no_forward_context(self):
        """A decode batch with no published forward context, i.e. nowhere to
        read the attention backend from."""
        from sglang.srt.model_executor.forward_context import set_forward_context

        previous = set_forward_context(None)
        try:
            self.assertIsNone(
                fused_gated_decode_attention(
                    None, None, None, None, torch.zeros(1, 1024), _ForwardBatch()
                )
            )
        finally:
            set_forward_context(previous)

    def test_non_aiter_backend(self):
        """A published backend that is not AiterAttnBackend -- every CUDA
        deployment, and every ROCm one not using --attention-backend aiter."""
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )

        with forward_context(ForwardContext(attn_backend=object())):
            self.assertIsNone(
                fused_gated_decode_attention(
                    None, None, None, None, torch.zeros(1, 1024), _ForwardBatch()
                )
            )

    def _decline_on(self, *, page_table: bool, kv_indices_dim: int):
        """The caller on a backend that reaches the metadata checks.

        The backend has no KV cache and the op raises, so a test that passes
        proves the caller declined before it reached either.
        """

        def op(*args, **kwargs):
            raise AssertionError("the caller reached the aiter op")

        shape = (4,) if kv_indices_dim == 1 else (2, 4)
        backend = _DecodeBackend(
            torch.zeros(3, dtype=torch.int32),
            torch.zeros(shape, dtype=torch.int32),
            max_kv_len=8193,
            page_table=page_table,
        )
        out = fused_gated_decode_on_backend(
            backend, (op, op), None, None, None, None, torch.zeros(1, 1024), None
        )
        self.assertEqual(backend.writes, 0)
        return out

    def test_page_table_decode(self):
        """Unified attention and the 5D pool fill kv_indptr but hand decode a
        2-D (bs, max_kv_len) page table. Reading that as a flat slot list gives
        wrong attention for every row after the first, so the op must decline
        and leave those modes on their own decode kernel."""
        self.assertIsNone(self._decline_on(page_table=True, kv_indices_dim=2))

    def test_non_flat_kv_indices(self):
        """Second line of defence: a 2-D kv_indices declines even if a future
        mode builds one without setting decode_uses_page_table."""
        self.assertIsNone(self._decline_on(page_table=False, kv_indices_dim=2))

    def test_short_context_outside_capture(self):
        """Eager short-context decode declines before it reads the KV cache."""
        self.assertIsNone(self._decline_on(page_table=False, kv_indices_dim=1))


if __name__ == "__main__":
    unittest.main()

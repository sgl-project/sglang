"""Exact parity tests for the Qwen3.8 TP1 GDN fused prefill producer."""

import itertools
import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.kernels.ops.attention.linear.fused_gdn_gating import fused_gdn_gating
from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    QWEN38_GDN_HEAD_DIM,
    QWEN38_GDN_NUM_QK_HEADS,
    QWEN38_GDN_NUM_V_HEADS,
    QWEN38_GDN_PROLOGUE_TILE_M,
    QWEN38_GDN_QKV_DIM,
    _causal_conv1d_fn_triton,
    can_use_qwen38_gdn_prefill_prologue,
    causal_conv1d_fn,
    qwen38_gdn_prefill_prologue,
)
from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.layers.attention.linear.kernels import gdn_triton
from sglang.srt.layers.attention.linear.kernels.gdn_flydsl import FlyDSLGDNKernel
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kits.attention_unittest.attention_methods import (
    gdn_attention as gdn_kit,
)
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd-mi35x")


def _cu_seqlens(lengths: list[int]) -> torch.Tensor:
    return torch.tensor(
        [0, *itertools.accumulate(lengths)],
        dtype=torch.int32,
        device="cuda",
    )


def _make_inputs(
    lengths: list[int],
    *,
    has_initial_state: bool,
    projection_stride: bool = True,
    has_bias: bool = True,
    seed: int = 20260921,
    lead_rows: int = 0,
) -> dict[str, torch.Tensor | list[int] | None]:
    torch.manual_seed(seed)
    tokens = sum(lengths)
    if projection_stride:
        # lead_rows unused rows precede the first sequence in the buffer.
        qkvz = torch.randn(
            lead_rows + tokens,
            QWEN38_GDN_QKV_DIM + QWEN38_GDN_NUM_V_HEADS * QWEN38_GDN_HEAD_DIM,
            dtype=torch.bfloat16,
            device="cuda",
        )[lead_rows:]
        x = qkvz[:, :QWEN38_GDN_QKV_DIM].transpose(0, 1)
    else:
        x = torch.randn(
            tokens,
            QWEN38_GDN_QKV_DIM,
            dtype=torch.bfloat16,
            device="cuda",
        ).transpose(0, 1)

    ba = torch.randn(
        tokens,
        2 * QWEN38_GDN_NUM_V_HEADS,
        dtype=torch.bfloat16,
        device="cuda",
    )
    raw_b = ba[:, :QWEN38_GDN_NUM_V_HEADS]
    raw_a = ba[:, QWEN38_GDN_NUM_V_HEADS:]
    weight = (
        torch.randn(
            QWEN38_GDN_QKV_DIM,
            4,
            dtype=torch.bfloat16,
            device="cuda",
        )
        * 0.125
    )
    bias = (
        torch.randn(
            QWEN38_GDN_QKV_DIM,
            dtype=torch.bfloat16,
            device="cuda",
        )
        * 0.125
        if has_bias
        else None
    )
    num_sequences = len(lengths)
    num_slots = num_sequences + 3
    conv_state = torch.randn(
        num_slots,
        QWEN38_GDN_QKV_DIM,
        3,
        dtype=torch.bfloat16,
        device="cuda",
    )
    cache_indices = torch.arange(
        1,
        num_sequences + 1,
        dtype=torch.int32,
        device="cuda",
    )
    initial = torch.full(
        (num_sequences,),
        has_initial_state,
        dtype=torch.bool,
        device="cuda",
    )
    A_log = torch.randn(
        QWEN38_GDN_NUM_V_HEADS,
        dtype=torch.float32,
        device="cuda",
    )
    dt_bias = torch.randn(
        QWEN38_GDN_NUM_V_HEADS,
        dtype=torch.bfloat16,
        device="cuda",
    )
    return {
        "x": x,
        "weight": weight,
        "bias": bias,
        "conv_state": conv_state,
        "query_start_loc": _cu_seqlens(lengths),
        "seq_lens_cpu": lengths,
        "cache_indices": cache_indices,
        "has_initial_state": initial,
        "A_log": A_log,
        "a": raw_a,
        "b": raw_b,
        "dt_bias": dt_bias,
    }


def _legacy_prologue(
    inputs: dict[str, torch.Tensor | list[int]],
    conv_state: torch.Tensor,
    conv=_causal_conv1d_fn_triton,
) -> tuple[torch.Tensor, ...]:
    """The unfused path. By default with the Triton conv, whose tile arithmetic
    the producer reproduces bit for bit."""
    mixed_qkv = conv(
        inputs["x"],
        inputs["weight"],
        inputs["bias"],
        activation="silu",
        conv_states=conv_state,
        has_initial_state=inputs["has_initial_state"],
        cache_indices=inputs["cache_indices"],
        query_start_loc=inputs["query_start_loc"],
        seq_lens_cpu=inputs["seq_lens_cpu"],
    ).transpose(0, 1)
    tokens = mixed_qkv.shape[0]
    qk_dim = QWEN38_GDN_NUM_QK_HEADS * QWEN38_GDN_HEAD_DIM
    q_raw = (
        mixed_qkv[:, :qk_dim]
        .reshape(1, tokens, QWEN38_GDN_NUM_QK_HEADS, QWEN38_GDN_HEAD_DIM)
        .contiguous()
    )
    k_raw = (
        mixed_qkv[:, qk_dim : 2 * qk_dim]
        .reshape(1, tokens, QWEN38_GDN_NUM_QK_HEADS, QWEN38_GDN_HEAD_DIM)
        .contiguous()
    )
    v = (
        mixed_qkv[:, 2 * qk_dim :]
        .reshape(1, tokens, QWEN38_GDN_NUM_V_HEADS, QWEN38_GDN_HEAD_DIM)
        .contiguous()
    )
    q = l2norm_fwd(q_raw)
    k = l2norm_fwd(k_raw)
    g, beta = fused_gdn_gating(
        inputs["A_log"],
        inputs["a"],
        inputs["b"],
        inputs["dt_bias"],
    )
    return q_raw, k_raw, v, g, beta, q, k


@unittest.skipIf(
    not torch.cuda.is_available()
    or torch.version.hip is None
    or not is_gfx95_supported(),
    "Qwen3.8 fused prefill prologue requires ROCm gfx950",
)
class TestQwen38GDNPrefillPrologue(unittest.TestCase):
    def _assert_exact(
        self,
        name: str,
        candidate: torch.Tensor,
        reference: torch.Tensor,
    ) -> None:
        self.assertEqual(candidate.shape, reference.shape, name)
        self.assertEqual(candidate.dtype, reference.dtype, name)
        bit_dtype = {
            torch.bfloat16: torch.int16,
            torch.float16: torch.int16,
            torch.float32: torch.int32,
            torch.float64: torch.int64,
        }.get(candidate.dtype)
        if bit_dtype is None:
            candidate_bits = candidate
            reference_bits = reference
        else:
            candidate_bits = candidate.contiguous().view(bit_dtype)
            reference_bits = reference.contiguous().view(bit_dtype)
        if torch.equal(candidate_bits, reference_bits):
            return
        mismatch = candidate_bits != reference_bits
        first_index = tuple(int(index) for index in mismatch.nonzero()[0].tolist())
        diff = (candidate.float() - reference.float()).abs()
        self.fail(
            f"{name} crossed an exact legacy boundary: "
            f"mismatches={int(mismatch.sum().item())}/{mismatch.numel()}, "
            f"first_index={first_index}, "
            f"candidate={candidate[first_index].item()}, "
            f"reference={reference[first_index].item()}, "
            f"candidate_bits={candidate_bits[first_index].item()}, "
            f"reference_bits={reference_bits[first_index].item()}, "
            f"max_abs={diff.max().item()}"
        )

    def _assert_within_one_ulp(
        self,
        name: str,
        candidate: torch.Tensor,
        reference: torch.Tensor,
    ) -> None:
        """q and k are normalized in the producer's registers instead of by a
        second kernel: at most one BF16 ulp apart from l2norm_fwd, rarely."""
        self.assertEqual(candidate.shape, reference.shape, name)
        self.assertEqual(candidate.dtype, reference.dtype, name)
        ulps = (
            candidate.contiguous().view(torch.int16).int()
            - reference.contiguous().view(torch.int16).int()
        ).abs()
        self.assertLessEqual(int(ulps.max()), 1, name)
        self.assertLess(float((ulps > 0).float().mean()), 1e-3, name)

    def _assert_matches_unfused(
        self,
        inputs: dict[str, torch.Tensor | list[int] | None],
        ref_state: torch.Tensor,
        fused_state: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        expected = _legacy_prologue(inputs, ref_state)
        actual = qwen38_gdn_prefill_prologue(
            inputs["x"],
            inputs["weight"],
            inputs["bias"],
            fused_state,
            inputs["query_start_loc"],
            inputs["seq_lens_cpu"],
            inputs["cache_indices"],
            inputs["has_initial_state"],
            inputs["A_log"],
            inputs["a"],
            inputs["b"],
            inputs["dt_bias"],
        )
        for name, candidate, reference in zip(
            ("v", "g", "beta"), actual[2:], expected[2:5]
        ):
            self._assert_exact(name, candidate, reference)
        # q and k leave the producer normalized (the legacy path's l2norm_fwd).
        self._assert_within_one_ulp("q", actual[0], expected[5])
        self._assert_within_one_ulp("k", actual[1], expected[6])
        self._assert_exact("conv_state", fused_state, ref_state)
        return actual

    def _assert_prologue_exact(
        self,
        lengths: list[int],
        *,
        has_initial_state: bool,
        projection_stride: bool = True,
        has_bias: bool = True,
    ) -> None:
        inputs = _make_inputs(
            lengths,
            has_initial_state=has_initial_state,
            projection_stride=projection_stride,
            has_bias=has_bias,
        )
        self._assert_matches_unfused(
            inputs, inputs["conv_state"].clone(), inputs["conv_state"].clone()
        )

    def test_state_tail_past_int32_offset_exact(self):
        """At the 16384-element QKVZ row stride, a sequence's token 131072 lies
        2**31 elements past its start. The saved 3-row state, and the extend
        resuming from it, must match on both sides of that boundary."""
        stride = QWEN38_GDN_QKV_DIM + QWEN38_GDN_NUM_V_HEADS * QWEN38_GDN_HEAD_DIM
        boundary = 2**31 // stride
        for tokens in (boundary, boundary + 1, boundary + 3):
            with self.subTest(tokens=tokens):
                # The lead rows keep a wrapped (negative) offset inside the buffer.
                inputs = _make_inputs(
                    [tokens], has_initial_state=False, lead_rows=boundary
                )
                ref_state = inputs["conv_state"].clone()
                fused_state = inputs["conv_state"].clone()
                self._assert_matches_unfused(inputs, ref_state, fused_state)
                resumed = _make_inputs([5], has_initial_state=True)
                self._assert_matches_unfused(resumed, ref_state, fused_state)

    def test_padded_rows_match_unfused_and_write_no_state(self):
        """Rows with cache slot -1 (one token, and two token tiles) get the
        unfused path's zeros and gates although the outputs start as NaN, and
        no state changes for them."""
        inputs = _make_inputs([1, 2, 40], has_initial_state=True)
        inputs["cache_indices"] = torch.tensor(
            [-1, 1, -1], dtype=torch.int32, device="cuda"
        )
        # A guard slot ahead of the pool, where slot -1 would point.
        pool = torch.cat([inputs["conv_state"][:1], inputs["conv_state"]])
        fused_pool = pool.clone()
        # Makes torch.empty, so the producer's output buffers, start as NaN.
        self.addCleanup(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
        )
        torch.use_deterministic_algorithms(True, warn_only=True)
        outputs = self._assert_matches_unfused(inputs, pool[1:].clone(), fused_pool[1:])
        for output in outputs:
            self.assertTrue(torch.isfinite(output.float()).all())
        self._assert_exact("guard_slot", fused_pool[0], pool[0])

    def test_dense_and_packed_varlen_exact(self):
        cases = (
            [64],
            [65],
            [13, 17, 19, 23],
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        )
        for lengths in cases:
            for has_initial_state in (False, True):
                with self.subTest(
                    lengths=lengths,
                    has_initial_state=has_initial_state,
                ):
                    self._assert_prologue_exact(
                        lengths,
                        has_initial_state=has_initial_state,
                    )

    def test_without_conv_bias_exact(self):
        """Qwen3.8 checkpoints have no Conv1D bias; the producer must still
        dispatch and match the legacy bias-free Conv1D bit for bit."""
        for lengths in ([65], [13, 17, 19, 23]):
            for has_initial_state in (False, True):
                with self.subTest(
                    lengths=lengths,
                    has_initial_state=has_initial_state,
                ):
                    self._assert_prologue_exact(
                        lengths,
                        has_initial_state=has_initial_state,
                        has_bias=False,
                    )

    def test_conv_bias_contract(self):
        inputs = _make_inputs([8], has_initial_state=False)

        def check(bias: torch.Tensor | None) -> tuple[bool, str]:
            return can_use_qwen38_gdn_prefill_prologue(
                inputs["x"],
                inputs["weight"],
                bias,
                inputs["conv_state"],
                inputs["query_start_loc"],
                inputs["seq_lens_cpu"],
                inputs["cache_indices"],
                inputs["has_initial_state"],
                inputs["A_log"],
                inputs["a"],
                inputs["b"],
                inputs["dt_bias"],
            )

        bias = inputs["bias"]
        self.assertEqual(check(bias), (True, "eligible"))
        self.assertEqual(check(None), (True, "eligible"))
        rejected = {
            "shape": bias[:-1],
            "dtype": bias.float(),
            "stride": bias.repeat_interleave(2)[::2],
        }
        for name, bad_bias in rejected.items():
            with self.subTest(rejected=name):
                self.assertFalse(check(bad_bias)[0])

    def test_scheduler_chunk_tail_exact(self):
        self._assert_prologue_exact(
            [16384, 1],
            has_initial_state=True,
            projection_stride=False,
        )

    def test_tiled_kernel_tile_edges_exact(self):
        """The tiled producer at its token-tile edges: sequences that fill a
        tile, end one past it, are shorter than the conv state or than a tile,
        and a long one that ends inside a tile."""
        tile = QWEN38_GDN_PROLOGUE_TILE_M
        for lengths in (
            [tile],
            [tile + 1],
            [tile - 1, 1, 2],
            [3, 2 * tile + 5, 1],
            [4096 + 7],
        ):
            for has_initial_state in (False, True):
                with self.subTest(
                    lengths=lengths,
                    has_initial_state=has_initial_state,
                ):
                    self._assert_prologue_exact(
                        lengths,
                        has_initial_state=has_initial_state,
                    )

    def test_tap_products_at_extreme_magnitudes_exact(self):
        """Tap products far from 1 (FP32 subnormal, ~2^100, signed zero and
        BF16-subnormal inputs) round to BF16 as the legacy kernel's BF16
        multiply rounds them."""
        for has_initial_state in (False, True):
            with self.subTest(has_initial_state=has_initial_state):
                inputs = _make_inputs(
                    [700, 64, 333],
                    has_initial_state=has_initial_state,
                )
                x = inputs["x"]
                x[:, 0::7] *= 2.0**100
                x[:, 1::7] *= 2.0**-100
                x[:, 2::7] = -0.0
                x[:, 3::7] *= 2.0**-130
                inputs["weight"][::5] *= 2.0**-30
                inputs["conv_state"][:, ::3] *= 2.0**-110
                ref_state = inputs["conv_state"].clone()
                fused_state = inputs["conv_state"].clone()
                expected = _legacy_prologue(inputs, ref_state)
                actual = qwen38_gdn_prefill_prologue(
                    inputs["x"],
                    inputs["weight"],
                    inputs["bias"],
                    fused_state,
                    inputs["query_start_loc"],
                    inputs["seq_lens_cpu"],
                    inputs["cache_indices"],
                    inputs["has_initial_state"],
                    inputs["A_log"],
                    inputs["a"],
                    inputs["b"],
                    inputs["dt_bias"],
                )
                self._assert_exact("v", actual[2], expected[2])
                self._assert_within_one_ulp("q", actual[0], expected[5])
                self._assert_within_one_ulp("k", actual[1], expected[6])
                self._assert_exact("conv_state", fused_state, ref_state)

    def test_large_prefill_matches_dispatched_conv(self):
        """At this size the unfused path's conv is AITER's FlyDSL kernel where
        it is enabled (gfx950, SGLANG_USE_AITER). It sums FP32 tap products; the
        Triton conv and the producer round each product to BF16 first, so their
        outputs differ by that rounding, relatively most where taps cancel."""
        inputs = _make_inputs([4103], has_initial_state=True, has_bias=False)
        ref_state = inputs["conv_state"].clone()
        fused_state = inputs["conv_state"].clone()
        expected = _legacy_prologue(inputs, ref_state, conv=causal_conv1d_fn)
        actual = qwen38_gdn_prefill_prologue(
            inputs["x"],
            inputs["weight"],
            inputs["bias"],
            fused_state,
            inputs["query_start_loc"],
            inputs["seq_lens_cpu"],
            inputs["cache_indices"],
            inputs["has_initial_state"],
            inputs["A_log"],
            inputs["a"],
            inputs["b"],
            inputs["dt_bias"],
        )
        # Above the taps' rounding (q and k also pass through the norm), far
        # below what a wrong history, weight or stride would change.
        for candidate, reference, atol in (
            (actual[0], expected[5], 2**-7),
            (actual[1], expected[6], 2**-7),
            (actual[2], expected[2], 2**-6),
        ):
            torch.testing.assert_close(
                candidate.float(), reference.float(), rtol=2**-7, atol=atol
            )
        self._assert_exact("g", actual[3], expected[3])
        self._assert_exact("beta", actual[4], expected[4])
        self._assert_exact("conv_state", fused_state, ref_state)

    def test_signed_zero_and_softplus_threshold_exact(self):
        inputs = _make_inputs([8], has_initial_state=False)
        inputs["A_log"].zero_()
        inputs["dt_bias"].zero_()
        threshold_values = torch.tensor(
            [20.0, 20.125, -0.0, 0.0],
            dtype=torch.bfloat16,
            device="cuda",
        )
        inputs["a"][:, :4] = threshold_values
        inputs["b"][:, :4] = torch.tensor(
            [-0.0, 0.0, -20.0, 20.0],
            dtype=torch.bfloat16,
            device="cuda",
        )
        ref_state = inputs["conv_state"].clone()
        fused_state = inputs["conv_state"].clone()
        expected = _legacy_prologue(inputs, ref_state)
        actual = qwen38_gdn_prefill_prologue(
            inputs["x"],
            inputs["weight"],
            inputs["bias"],
            fused_state,
            inputs["query_start_loc"],
            inputs["seq_lens_cpu"],
            inputs["cache_indices"],
            inputs["has_initial_state"],
            inputs["A_log"],
            inputs["a"],
            inputs["b"],
            inputs["dt_bias"],
        )
        self._assert_exact("g_threshold", actual[3], expected[3])
        self._assert_exact("beta_signed_zero", actual[4], expected[4])

    def test_unchanged_chunk_scan_state_semantics(self):
        for has_initial_state in (False, True):
            with self.subTest(has_initial_state=has_initial_state):
                inputs = _make_inputs(
                    [31, 33, 64, 65],
                    has_initial_state=has_initial_state,
                )
                ref_conv_state = inputs["conv_state"].clone()
                fused_conv_state = inputs["conv_state"].clone()
                q_raw, k_raw, v, g, beta, q_ref, k_ref = _legacy_prologue(
                    inputs,
                    ref_conv_state,
                )
                q_fused, k_fused, v_fused, g_fused, beta_fused = (
                    qwen38_gdn_prefill_prologue(
                        inputs["x"],
                        inputs["weight"],
                        inputs["bias"],
                        fused_conv_state,
                        inputs["query_start_loc"],
                        inputs["seq_lens_cpu"],
                        inputs["cache_indices"],
                        inputs["has_initial_state"],
                        inputs["A_log"],
                        inputs["a"],
                        inputs["b"],
                        inputs["dt_bias"],
                    )
                )
                num_slots = inputs["conv_state"].shape[0]
                ref_ssm = torch.randn(
                    num_slots,
                    QWEN38_GDN_NUM_V_HEADS,
                    QWEN38_GDN_HEAD_DIM,
                    QWEN38_GDN_HEAD_DIM,
                    dtype=torch.float32,
                    device="cuda",
                )
                fused_ssm = ref_ssm.clone()
                ref_out, _, _ = chunk_gated_delta_rule(
                    q_raw,
                    k_raw,
                    v,
                    g,
                    beta,
                    initial_state=ref_ssm,
                    initial_state_indices=inputs["cache_indices"],
                    cu_seqlens=inputs["query_start_loc"],
                    use_qk_l2norm_in_kernel=True,
                )
                # As the GDN backend runs it: q and k come normalized from the
                # producer, so the scan skips its own norm.
                fused_out, _, _ = chunk_gated_delta_rule(
                    q_fused,
                    k_fused,
                    v_fused,
                    g_fused,
                    beta_fused,
                    initial_state=fused_ssm,
                    initial_state_indices=inputs["cache_indices"],
                    cu_seqlens=inputs["query_start_loc"],
                    use_qk_l2norm_in_kernel=False,
                )
                self._assert_within_one_ulp("scan_q", q_fused, q_ref)
                self._assert_within_one_ulp("scan_k", k_fused, k_ref)
                self._assert_exact("scan_v", v_fused, v)
                self._assert_exact("scan_g", g_fused, g)
                self._assert_exact("scan_beta", beta_fused, beta)
                torch.testing.assert_close(fused_out, ref_out, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(fused_ssm, ref_ssm, atol=2e-3, rtol=2e-2)


@unittest.skipIf(
    not torch.cuda.is_available()
    or torch.version.hip is None
    or not is_gfx95_supported(),
    "Qwen3.8 fused prefill prologue requires ROCm gfx950",
)
class TestQwen38GDNPrefillPrologueDispatch(CustomTestCase):
    """GDNAttnBackend.forward_extend with the producer on and off."""

    def setUp(self):
        self._build(
            num_k_heads=QWEN38_GDN_NUM_QK_HEADS,
            head_k_dim=QWEN38_GDN_HEAD_DIM,
            head_v_dim=QWEN38_GDN_HEAD_DIM,
        )

    def _build(self, *, num_k_heads, head_k_dim, head_v_dim, runner_batch_size=None):
        # A fresh request, a fresh request resuming a retained state (as after an
        # eviction) and a request with a cached prefix.
        case = gdn_kit.GDNAttentionCase(
            name="qwen38_prologue_dispatch",
            backend="triton",
            forward_mode=ForwardMode.EXTEND,
            num_k_heads=num_k_heads,
            num_v_heads=QWEN38_GDN_NUM_V_HEADS,
            page_size=16,
            prefix_lens=(0, 0, 48),
            extend_lens=(1, 37, 64),
        )
        # The kit's state pool has a width-2 conv; Qwen3.8's is width 4.
        create = gdn_kit.Mamba2StateShape.create
        with patch.object(
            gdn_kit.Mamba2StateShape,
            "create",
            lambda **kwargs: create(**{**kwargs, "conv_kernel": 4}),
        ):
            self.fixture = gdn_kit.build_gdn_attention_fixture(
                self,
                case,
                head_k_dim=head_k_dim,
                head_v_dim=head_v_dim,
                max_context_len=128,
                runner_batch_size=runner_batch_size,
            )
        self.addCleanup(self.fixture.runner._server_args_override.restore)
        torch.manual_seed(7)
        attn = self.fixture.actual_module.attn
        attn.conv_weights = (
            torch.randn(QWEN38_GDN_QKV_DIM, 4, dtype=torch.bfloat16, device="cuda")
            * 0.25
        )
        attn.activation = "silu"
        self.fixture.forward_batch.retained_recurrent_state = torch.tensor(
            [False, True, False], device="cuda"
        )
        state = self.fixture.runner.req_to_token_pool.mamba_pool.mamba2_layer_cache(0)
        self.conv, self.ssm = state.conv[0], state.temporal
        self.conv.normal_(std=0.3)
        self.ssm.normal_(std=0.05)
        self.conv_start, self.ssm_start = self.conv.clone(), self.ssm.clone()

    def _forward(self, enabled):
        self.conv.copy_(self.conv_start)
        self.ssm.copy_(self.ssm_start)
        scan_inputs = []
        extend = gdn_backend.GDNKernelDispatcher.extend

        def record(dispatcher, q, k, v, g, beta, **kwargs):
            scan_inputs.append(
                (
                    *(t.contiguous().clone() for t in (q, k, v, g, beta)),
                    kwargs.get("use_qk_l2norm_in_kernel", True),
                )
            )
            return extend(dispatcher, q, k, v, g, beta, **kwargs)

        with (
            patch.object(gdn_backend, "_enable_qwen38_gdn_prefill_prologue", enabled),
            patch.object(gdn_backend.GDNKernelDispatcher, "extend", record),
            patch.object(
                gdn_backend,
                "qwen38_gdn_prefill_prologue",
                wraps=gdn_backend.qwen38_gdn_prefill_prologue,
            ) as producer,
        ):
            out = gdn_kit.run_gdn_fixture_eager(self.fixture)
        torch.cuda.synchronize()
        (scan,) = scan_inputs
        return out, self.conv.clone(), self.ssm.clone(), producer.call_count, scan

    def test_forward_extend_on_and_off_match(self):
        out_ref, conv_ref, ssm_ref, calls_ref, scan_ref = self._forward(False)
        out, conv, ssm, calls, scan = self._forward(True)
        self.assertEqual((calls_ref, calls), (0, 1))
        self.assertTrue(torch.equal(conv, conv_ref))

        # The chunk scan gets the same v, g and beta; q and k arrive normalized,
        # so the scan is told to skip its own norm.
        q_ref, k_ref, v_ref, g_ref, beta_ref, norm_in_kernel_ref = scan_ref
        q, k, v, g, beta, norm_in_kernel = scan
        self.assertEqual((norm_in_kernel_ref, norm_in_kernel), (True, False))
        for name, fused, unfused in (
            ("v", v, v_ref),
            ("g", g, g_ref),
            ("beta", beta, beta_ref),
        ):
            self.assertTrue(torch.equal(fused, unfused), name)
        for name, fused, raw in (("q", q, q_ref), ("k", k, k_ref)):
            ulps = (
                fused.view(torch.int16).int() - l2norm_fwd(raw).view(torch.int16).int()
            )
            self.assertLessEqual(int(ulps.abs().max()), 1, name)

        torch.testing.assert_close(out, out_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(ssm, ssm_ref, atol=2e-3, rtol=2e-2)

    def test_other_head_layouts_take_the_unfused_path(self):
        # Qwen3.8's 10240 channels and 48 gates split into other heads: the
        # flag must change no output and no state slot.
        for num_k_heads, head_k_dim, head_v_dim in ((8, 256, 128), (8, 64, 192)):
            with self.subTest(head_k_dim=head_k_dim, head_v_dim=head_v_dim):
                # An unowned fourth slot follows the three requests' slots.
                self._build(
                    num_k_heads=num_k_heads,
                    head_k_dim=head_k_dim,
                    head_v_dim=head_v_dim,
                    runner_batch_size=4,
                )
                out_ref, conv_ref, ssm_ref, _, _ = self._forward(False)
                out, conv, ssm, calls, _ = self._forward(True)
                self.assertTrue(torch.equal(ssm, ssm_ref))
                self.assertTrue(torch.equal(conv, conv_ref))
                self.assertTrue(torch.equal(out, out_ref))
                self.assertEqual(calls, 0)


class TestQwen38GDNPrologueKernelSupport(CustomTestCase):
    """Only the FLA Triton chunk kernel takes the producer's normalized q/k."""

    def test_gluon_and_flydsl_prefill_are_excluded(self):
        kernel = gdn_triton.TritonGDNKernel()
        with patch.object(
            gdn_triton, "_gfx950_gdn_prefill_enabled", return_value=False
        ):
            self.assertTrue(kernel.supports_fused_raw_qk_prefill)
        with patch.object(gdn_triton, "_gfx950_gdn_prefill_enabled", return_value=True):
            self.assertFalse(kernel.supports_fused_raw_qk_prefill)
        self.assertFalse(FlyDSLGDNKernel.supports_fused_raw_qk_prefill)


if __name__ == "__main__":
    unittest.main()

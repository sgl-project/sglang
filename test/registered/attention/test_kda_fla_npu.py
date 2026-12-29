"""Correctness tests for the Ascend NPU ``fla_npu`` KDA kernel backend.

Compares ``FLANpuKDAKernel`` (decode via ``fla_npu.ops.ascendc.recurrent_kda``
and Ascend 950 fused ``chunk_size=32`` prefill via ``fla_npu.ops.ascendc.chunk_kda_fwd``)
against both an independent pure-PyTorch FP32 reference and ``TritonKDAKernel``
using SGLang's KDA tolerance standards (``atol=3e-2, rtol=3e-2``, relative L2
norm ``< 5e-2``, and stricter decode/graph bounds), plus ``is_npu_arch35()``
gating and ACLGraph capture/replay.
"""

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=120, suite="extra-a-test-npu")

_NPU_AVAILABLE = is_npu() and hasattr(torch, "npu") and torch.npu.is_available()
if _NPU_AVAILABLE:
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
    from sglang.srt.layers.attention.linear.kda_backend import KDAKernelDispatcher
    from sglang.srt.layers.attention.linear.kernels.kda_fla_npu import (
        FLANpuKDAKernel,
        is_fla_npu_kda_available,
    )
    from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
    from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
    from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend

    _FLA_NPU_AVAILABLE = is_fla_npu_kda_available()
    _IS_ARCH35 = is_npu_arch35()
else:
    _FLA_NPU_AVAILABLE = False
    _IS_ARCH35 = False

H, HV, K, V = 8, 8, 128, 128


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a, e = actual.float().reshape(-1), expected.float().reshape(-1)
    return (torch.linalg.vector_norm(a - e) / (torch.linalg.vector_norm(e) + 1e-12)).item()


def _torch_kda_decode_golden(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    lower_bound: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent pure-PyTorch FP32 single-step KDA decode golden oracle."""
    B = cache_indices.shape[0]
    qf = F.normalize(q.reshape(B, H, K).float(), p=2, dim=-1, eps=1e-6) * (K**-0.5)
    kf = F.normalize(k.reshape(B, H, K).float(), p=2, dim=-1, eps=1e-6)
    vf = v.reshape(B, HV, V).float()
    af = a.reshape(B, HV, K).float() + dt_bias.reshape(1, HV, K).float()
    decay = A_log.reshape(1, HV, 1).float().exp()
    if lower_bound is not None:
        g = lower_bound * torch.sigmoid(decay * af)
    else:
        g = -decay * F.softplus(af)
    beta = torch.sigmoid(b.reshape(B, HV, 1).float())

    idx = cache_indices.long()
    S = ssm_states[idx].float().clone()  # [B, HV, V, K]
    S = S * g.exp().unsqueeze(2)
    kv_mem = torch.einsum("bhvk,bhk->bhv", S, kf)
    delta = (vf - kv_mem) * beta
    S = S + delta.unsqueeze(-1) * kf.unsqueeze(2)
    out = torch.einsum("bhvk,bhk->bhv", S, qf)
    return out.unsqueeze(0), S


def _make_decode_inputs(
    batch_size: int,
    *,
    state_dtype: torch.dtype = torch.float32,
    cache_indices: torch.Tensor | None = None,
    pool_size: int | None = None,
):
    B = batch_size
    pool = pool_size or (B + 16)
    idx = (
        cache_indices
        if cache_indices is not None
        else torch.arange(B, device="npu", dtype=torch.int32)
    )
    return dict(
        B=B,
        q=(torch.randn(1, B, H, K, device="npu", dtype=torch.bfloat16) * 0.5).contiguous(),
        k=(torch.randn(1, B, H, K, device="npu", dtype=torch.bfloat16) * 0.5).contiguous(),
        v=(torch.randn(1, B, HV, V, device="npu", dtype=torch.bfloat16) * 0.5).contiguous(),
        a=(
            torch.randn(B, HV * K, device="npu", dtype=torch.bfloat16) * 0.5 - 1.0
        ).contiguous(),
        b=(torch.randn(B, HV, device="npu", dtype=torch.bfloat16) * 0.5).contiguous(),
        A_log=torch.randn(HV, device="npu", dtype=torch.float32) * 0.2,
        dt_bias=torch.randn(HV * K, device="npu", dtype=torch.float32) * 0.1,
        ssm=(torch.randn(pool, HV, V, K, device="npu", dtype=state_dtype) * 0.05).contiguous(),
        cache_indices=idx,
        qsl=torch.arange(B + 1, device="npu", dtype=torch.int32),
    )


@unittest.skipUnless(
    _NPU_AVAILABLE and _FLA_NPU_AVAILABLE,
    "Requires Ascend NPU with flash-linear-attention-npu (fla_npu) installed.",
)
class TestFLANpuKDAKernel(CustomTestCase):
    """Regression checks for FLANpuKDAKernel decode, fused C=32 extend, arch35 gate, and ACLGraph.

    Fails if ``FLANpuKDAKernel`` mis-reshapes gate/beta inputs, drops ``safe_gate``
    / ``lower_bound`` handling, corrupts padded ``-1`` slots or per-layer state
    views, enables fused C=32 on non-arch35 NPUs, breaks varlen C=32 fused prefill
    state scatter, or violates ACLGraph capture rules.
    """

    def test_decode_matches_golden_and_triton_across_batch_sizes_and_gates(self):
        tri = TritonKDAKernel()
        fla = FLANpuKDAKernel(fallback_extend_kernel=tri)

        configs = [
            (1, -5.0, torch.float32),
            (8, -5.0, torch.float32),
            (64, -5.0, torch.float32),
            (128, -5.0, torch.float32),
            (8, None, torch.float32),
            (8, -5.0, torch.bfloat16),
        ]
        for batch_size, lower_bound, state_dtype in configs:
            with self.subTest(
                batch_size=batch_size,
                lower_bound=lower_bound,
                state_dtype=state_dtype,
            ):
                torch.manual_seed(batch_size + (100 if lower_bound is None else 0))
                d = _make_decode_inputs(batch_size, state_dtype=state_dtype)
                st_ref = d["ssm"].clone()
                st_fla = d["ssm"].clone()
                a_4d = d["a"].reshape(1, batch_size, HV, K)
                b_3d = d["b"].reshape(1, batch_size, HV)

                golden_out, golden_state = _torch_kda_decode_golden(
                    d["q"],
                    d["k"],
                    d["v"],
                    d["a"],
                    b_3d,
                    A_log=d["A_log"],
                    dt_bias=d["dt_bias"],
                    ssm_states=d["ssm"],
                    cache_indices=d["cache_indices"],
                    lower_bound=lower_bound,
                )
                ref_out = tri.decode(
                    d["q"],
                    d["k"],
                    d["v"],
                    a_4d,
                    b_3d,
                    A_log=d["A_log"],
                    dt_bias=d["dt_bias"].reshape(HV, K),
                    ssm_states=st_ref,
                    cache_indices=d["cache_indices"],
                    query_start_loc=d["qsl"],
                    lower_bound=lower_bound,
                )
                out = fla.decode(
                    d["q"],
                    d["k"],
                    d["v"],
                    d["a"],
                    b_3d,
                    A_log=d["A_log"],
                    dt_bias=d["dt_bias"],
                    ssm_states=st_fla,
                    cache_indices=d["cache_indices"],
                    query_start_loc=d["qsl"],
                    lower_bound=lower_bound,
                )
                torch.npu.synchronize()

                self.assertEqual(tuple(out.shape), (1, batch_size, HV, V))
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue(torch.isfinite(st_fla).all())

                # SGLang community standards (test_kda_decode_flashinfer + kda_attention)
                o_err = (out.float() - ref_out.float()).abs()
                self.assertLess(o_err.max().item(), 1e-2)
                self.assertLess(o_err.mean().item(), 1e-3)
                self.assertLess(_rel_l2(out, golden_out), 5e-2)
                torch.testing.assert_close(out.float(), golden_out, atol=3e-2, rtol=3e-2)

                idx = d["cache_indices"].long()
                s_err = (st_fla[idx].float() - st_ref[idx].float()).abs()
                self.assertLess(s_err.max().item(), 5e-2)
                self.assertLess(s_err.mean().item(), 5e-3)
                self.assertLess(_rel_l2(st_fla[idx], golden_state), 5e-2)
                torch.testing.assert_close(
                    st_fla[idx].float(), golden_state, atol=3e-2, rtol=3e-2
                )

    def test_decode_non_contiguous_indices_padding_and_layer_view(self):
        torch.manual_seed(7)
        tri = TritonKDAKernel()
        fla = FLANpuKDAKernel(fallback_extend_kernel=tri)
        B = 4
        # Slot 0 is untouched; index -1 is a padded graph row that must not write slot 0.
        cache_indices = torch.tensor([11, 3, 7, -1], device="npu", dtype=torch.int32)
        d = _make_decode_inputs(B, cache_indices=cache_indices, pool_size=16)

        pool_3d_ref = torch.randn(3, 16, HV, V, K, device="npu", dtype=torch.float32) * 0.05
        pool_3d_ref[:, 0].zero_()
        pool_3d_fla = pool_3d_ref.clone()
        layer_ref = pool_3d_ref[2]
        layer_fla = pool_3d_fla[2]

        ref_out = tri.decode(
            d["q"][:, :3],
            d["k"][:, :3],
            d["v"][:, :3],
            d["a"][:3].reshape(1, 3, HV, K),
            d["b"][:3].reshape(1, 3, HV),
            A_log=d["A_log"],
            dt_bias=d["dt_bias"].reshape(HV, K),
            ssm_states=layer_ref,
            cache_indices=cache_indices[:3],
            query_start_loc=torch.arange(4, device="npu", dtype=torch.int32),
            lower_bound=-5.0,
        )
        out = fla.decode(
            d["q"],
            d["k"],
            d["v"],
            d["a"],
            d["b"].reshape(1, B, HV),
            A_log=d["A_log"],
            dt_bias=d["dt_bias"],
            ssm_states=layer_fla,
            cache_indices=cache_indices,
            query_start_loc=d["qsl"],
            lower_bound=-5.0,
        )
        torch.npu.synchronize()

        self.assertLess((out[:, :3].float() - ref_out.float()).abs().max().item(), 1e-2)
        valid_slots = cache_indices[:3].long()
        self.assertLess(
            (layer_fla[valid_slots] - layer_ref[valid_slots]).abs().max().item(), 5e-2
        )
        # Padded row (-1) must never mutate slot 0 or sibling layers.
        self.assertEqual(layer_fla[0].abs().max().item(), 0.0)
        self.assertTrue(torch.equal(pool_3d_fla[0], pool_3d_ref[0]))
        self.assertTrue(torch.equal(pool_3d_fla[1], pool_3d_ref[1]))

    def test_fused_extend_gate_respects_arch35_and_constraints(self):
        q = torch.empty((1, 64, H, K), device="npu", dtype=torch.bfloat16)
        k = torch.empty_like(q)
        v = torch.empty_like(q)
        A_log = torch.zeros(HV, device="npu", dtype=torch.float32)

        self.assertEqual(
            FLANpuKDAKernel.can_run_fused_extend(
                q=q, k=k, v=v, A_log=A_log, lower_bound=-5.0, return_intermediate_states=False
            ),
            _IS_ARCH35,
        )
        # Tracking intermediate states or unbounded gate must fall back even on arch35.
        self.assertFalse(
            FLANpuKDAKernel.can_run_fused_extend(
                q=q, k=k, v=v, A_log=A_log, lower_bound=-5.0, return_intermediate_states=True
            )
        )
        self.assertFalse(
            FLANpuKDAKernel.can_run_fused_extend(
                q=q, k=k, v=v, A_log=A_log, lower_bound=None, return_intermediate_states=False
            )
        )
        # Non-arch35 NPU must never enter the Ascend 950 fused chunk_size=32 path.
        with patch(
            "sglang.srt.layers.attention.linear.kernels.kda_fla_npu._is_npu_arch35",
            return_value=False,
        ):
            self.assertFalse(
                FLANpuKDAKernel.can_run_fused_extend(
                    q=q,
                    k=k,
                    v=v,
                    A_log=A_log,
                    lower_bound=-5.0,
                    return_intermediate_states=False,
                )
            )

    @unittest.skipUnless(_IS_ARCH35, "Fused chunk_size=32 KDA prefill requires Ascend 950 (arch35).")
    def test_extend_fused_c32_varlen_and_state_writeback_matches_triton(self):
        torch.manual_seed(42)
        tri = TritonKDAKernel()
        fla = FLANpuKDAKernel(fallback_extend_kernel=tri)

        seqlens = [137, 513, 19]
        T = sum(seqlens)
        cu = torch.tensor([0, 137, 650, T], device="npu", dtype=torch.int32)
        # Third sequence is a padded slot (-1) whose state must not be written back.
        cache_indices = torch.tensor([5, 2, -1], device="npu", dtype=torch.int32)

        q = (torch.randn(1, T, H, K, device="npu", dtype=torch.bfloat16) * 0.5).contiguous()
        k = (torch.randn(1, T, H, K, device="npu", dtype=torch.bfloat16) * 0.5).contiguous()
        v = (torch.randn(1, T, HV, V, device="npu", dtype=torch.bfloat16) * 0.5).contiguous()
        g = (torch.randn(1, T, HV * K, device="npu", dtype=torch.bfloat16) * 0.5).contiguous()
        beta = (torch.randn(1, T, HV, device="npu", dtype=torch.bfloat16) * 0.5).contiguous()
        A_log = torch.randn(HV, device="npu", dtype=torch.float32) * 0.2
        dt_bias = torch.randn(HV * K, device="npu", dtype=torch.float32) * 0.1

        pool_3d_ref = torch.randn(2, 8, HV, V, K, device="npu", dtype=torch.float32) * 0.05
        pool_3d_ref[:, 0].zero_()
        pool_3d_fla = pool_3d_ref.clone()

        ref_out = tri.extend(
            q[:, :650],
            k[:, :650],
            v[:, :650].clone(),
            g[:, :650].unflatten(-1, (HV, K)),
            beta[:, :650],
            ssm_states=pool_3d_ref[1],
            cache_indices=cache_indices[:2],
            query_start_loc=cu[:3],
            A_log=A_log,
            dt_bias=dt_bias.reshape(HV, K),
            lower_bound=-5.0,
            beta_is_raw=True,
        )
        if isinstance(ref_out, tuple):
            ref_out = ref_out[0]

        out = fla.extend(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=pool_3d_fla[1],
            cache_indices=cache_indices,
            query_start_loc=cu,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=-5.0,
            beta_is_raw=True,
        )
        torch.npu.synchronize()

        self.assertEqual(tuple(out.shape), (1, T, HV, V))
        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(
            out[:, :650].float(), ref_out.float(), atol=3e-2, rtol=3e-2
        )
        self.assertLess(_rel_l2(out[:, :650], ref_out), 5e-2)

        valid = cache_indices[:2].long()
        torch.testing.assert_close(
            pool_3d_fla[1, valid], pool_3d_ref[1, valid], atol=3e-2, rtol=3e-2
        )
        self.assertLess(_rel_l2(pool_3d_fla[1, valid], pool_3d_ref[1, valid]), 5e-2)
        # Padded row (-1) must not write back to slot 0.
        self.assertEqual(pool_3d_fla[1, 0].abs().max().item(), 0.0)

    def test_dispatcher_and_aclgraph_capture(self):
        torch.manual_seed(11)
        dispatcher = KDAKernelDispatcher(
            decode_backend=LinearAttnKernelBackend.FLA_NPU,
            prefill_backend=LinearAttnKernelBackend.FLA_NPU,
            verify_backend=LinearAttnKernelBackend.TRITON,
        )
        self.assertIsInstance(dispatcher.decode_kernel, FLANpuKDAKernel)
        self.assertIsInstance(dispatcher.extend_kernel, FLANpuKDAKernel)

        d = _make_decode_inputs(8)
        st_eager = d["ssm"].clone()
        st_graph = d["ssm"].clone()
        b_3d = d["b"].reshape(1, 8, HV)

        eager_out = dispatcher.decode(
            d["q"],
            d["k"],
            d["v"],
            d["a"],
            b_3d,
            A_log=d["A_log"],
            dt_bias=d["dt_bias"],
            ssm_states=st_eager,
            cache_indices=d["cache_indices"],
            query_start_loc=d["qsl"],
            lower_bound=-5.0,
        )
        torch.npu.synchronize()

        st_warm = d["ssm"].clone()
        dispatcher.decode(
            d["q"],
            d["k"],
            d["v"],
            d["a"],
            b_3d,
            A_log=d["A_log"],
            dt_bias=d["dt_bias"],
            ssm_states=st_warm,
            cache_indices=d["cache_indices"],
            query_start_loc=d["qsl"],
            lower_bound=-5.0,
        )
        torch.npu.synchronize()

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            graph_out = dispatcher.decode(
                d["q"],
                d["k"],
                d["v"],
                d["a"],
                b_3d,
                A_log=d["A_log"],
                dt_bias=d["dt_bias"],
                ssm_states=st_graph,
                cache_indices=d["cache_indices"],
                query_start_loc=d["qsl"],
                lower_bound=-5.0,
            )
        st_graph.copy_(d["ssm"])
        graph.replay()
        torch.npu.synchronize()

        torch.testing.assert_close(graph_out, eager_out, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(st_graph, st_eager, atol=1e-4, rtol=1e-4)

    @unittest.skipUnless(_IS_ARCH35, "Fused chunk_size=32 KDA prefill requires Ascend 950 (arch35).")
    def test_extend_fused_c32_aclgraph_capture_and_masked_writeback(self):
        torch.manual_seed(77)
        fla = FLANpuKDAKernel()
        self.assertTrue(fla.wants_host_cu_seqlens)
        self.assertFalse(fla.wants_int64_query_start_loc)

        seqlens = [64, 96, 32]
        T = sum(seqlens)
        cu_list = [0, 64, 160, T]
        cu = torch.tensor(cu_list, device="npu", dtype=torch.int32)

        q = (torch.randn(1, T, H, K, device="npu", dtype=torch.bfloat16) * 0.5).contiguous()
        k = (torch.randn(1, T, H, K, device="npu", dtype=torch.bfloat16) * 0.5).contiguous()
        v = (torch.randn(1, T, HV, V, device="npu", dtype=torch.bfloat16) * 0.5).contiguous()
        g = (torch.randn(1, T, HV * K, device="npu", dtype=torch.bfloat16) * 0.5).contiguous()
        beta = (torch.randn(1, T, HV, device="npu", dtype=torch.bfloat16) * 0.5).contiguous()
        A_log = torch.randn(HV, device="npu", dtype=torch.float32) * 0.2
        dt_bias = torch.randn(HV * K, device="npu", dtype=torch.float32) * 0.1

        # 1. Verify zero torch.Tensor.nonzero() calls and exact slot-0 semantics across
        #    all valid/padded index orderings: [5, 2, -1], [0, 2, -1], [-1, 0, 2].
        for indices_list, slot0_should_change in [
            ([5, 2, -1], False),
            ([0, 2, -1], True),
            ([-1, 0, 2], True),
        ]:
            cache_indices = torch.tensor(indices_list, device="npu", dtype=torch.int32)
            pool = torch.randn(2, 8, HV, V, K, device="npu", dtype=torch.float32) * 0.05
            slot0_sentinel = torch.full((HV, V, K), 1.25, device="npu", dtype=torch.float32)
            pool[1, 0].copy_(slot0_sentinel)
            fwd_meta = ForwardMetadata(
                query_start_loc=cu,
                mamba_cache_indices=cache_indices,
                cu_seqlens_cpu=cu_list,
            )

            with patch.object(
                torch.Tensor,
                "nonzero",
                side_effect=AssertionError("nonzero() triggers D2H sync on Ascend"),
            ):
                out_eager = fla.extend(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    ssm_states=pool[1],
                    cache_indices=cache_indices,
                    query_start_loc=cu,
                    forward_metadata=fwd_meta,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    lower_bound=-5.0,
                    beta_is_raw=True,
                )
            torch.npu.synchronize()
            self.assertTrue(torch.isfinite(out_eager).all())
            if not slot0_should_change:
                torch.testing.assert_close(pool[1, 0], slot0_sentinel, atol=0.0, rtol=0.0)
            else:
                self.assertGreater(
                    (pool[1, 0] - slot0_sentinel).abs().max().item(), 1e-3
                )

        # 2. Verify fused extend ACLGraph capture & replay with precomputed host cu_seqlens.
        cache_indices = torch.tensor([5, 2, -1], device="npu", dtype=torch.int32)
        fwd_meta = ForwardMetadata(
            query_start_loc=cu,
            mamba_cache_indices=cache_indices,
            cu_seqlens_cpu=cu_list,
        )
        pool_init = torch.randn(2, 8, HV, V, K, device="npu", dtype=torch.float32) * 0.05
        pool_init[1, 0].fill_(2.5)
        pool_eager = pool_init.clone()
        pool_warm = pool_init.clone()
        pool_graph = pool_init.clone()

        eager_out = fla.extend(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=pool_eager[1],
            cache_indices=cache_indices,
            query_start_loc=cu,
            forward_metadata=fwd_meta,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=-5.0,
            beta_is_raw=True,
        )
        torch.npu.synchronize()

        fla.extend(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=pool_warm[1],
            cache_indices=cache_indices,
            query_start_loc=cu,
            forward_metadata=fwd_meta,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=-5.0,
            beta_is_raw=True,
        )
        torch.npu.synchronize()

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            graph_out = fla.extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=pool_graph[1],
                cache_indices=cache_indices,
                query_start_loc=cu,
                forward_metadata=fwd_meta,
                A_log=A_log,
                dt_bias=dt_bias,
                lower_bound=-5.0,
                beta_is_raw=True,
            )
        pool_graph.copy_(pool_init)
        graph.replay()
        torch.npu.synchronize()

        torch.testing.assert_close(graph_out, eager_out, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(pool_graph[1], pool_eager[1], atol=1e-4, rtol=1e-4)
        # Padded slot (-1) must preserve slot 0 sentinel across graph replay too.
        torch.testing.assert_close(
            pool_graph[1, 0], pool_init[1, 0], atol=0.0, rtol=0.0
        )


if __name__ == "__main__":
    unittest.main(verbosity=3)

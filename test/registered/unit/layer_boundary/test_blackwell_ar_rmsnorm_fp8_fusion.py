"""Invariants for Blackwell fused push AllReduce + RMSNorm + 1x128 UE8M0 FP8 dispatch:
rank-uniform collective routing, local residual staging, hook/dumper TP sync,
and EAGLE3/DFlash aux-capture residual ownership."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
import torch.nn as nn

from sglang.kernels import KernelBackend, select_kernel
from sglang.kernels.ops.communication.fused_all_reduce import push
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.layer_boundary.residual import add_norm
from sglang.srt.layers.layer_boundary.residual.add_norm import (
    should_use_fused_ar_fp8_two_shot,
    sync_fused_ar_fp8_hook_eligibility,
    try_fused_allreduce_residual_norm_cuda_fp8_group,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeCustomAR(CustomAllReduceV2):
    def __init__(self, world_size: int = 4, max_push_size: int = 4 * 1024 * 1024):
        self.disabled = False
        self.forced_algo = None
        self.world_size = world_size
        self._max_push_size = max_push_size
        self.obj = object()

    def close(self):
        pass


class _FakeGroup:
    def __init__(self, ca_comm, pymscclpp_comm=None):
        self.ca_comm = ca_comm
        self.pymscclpp_comm = pymscclpp_comm


class TestBlackwellFusedARNormFP8Invariants(unittest.TestCase):
    def _make_setup(self, rows: int = 16, hidden: int = 5120, world_size: int = 4):
        norm = RMSNorm(hidden).to(torch.bfloat16)
        norm._forward_method = norm.forward_cuda
        partial = torch.randn((rows, hidden), dtype=torch.bfloat16)
        residual = torch.randn((rows, hidden), dtype=torch.bfloat16)
        group = _FakeGroup(_FakeCustomAR(world_size=world_size))
        fb = SimpleNamespace(can_run_tbo=False)
        fake_exec = SimpleNamespace(
            deterministic=SimpleNamespace(
                enable_deterministic_inference=False,
                rl_on_policy_target=None,
            ),
            comm=SimpleNamespace(
                enable_quant_communications=False,
                enable_layerwise_nvtx_marker=False,
                flashinfer_allreduce_fusion_backend=None,
            ),
        )
        fake_obs = SimpleNamespace(
            forward_hooks=None,
            debug_tensor_dump_output_folder=None,
        )
        return norm, partial, residual, group, fb, fake_exec, fake_obs

    def _run_dispatch(
        self,
        norm,
        partial,
        residual,
        group,
        fb,
        fake_exec,
        fake_obs,
        *,
        flashinfer_applies: bool = False,
    ):
        dispatched = []

        def fake_kernel(
            comm, p, r, w, eps, *, cluster_size, two_shot, residual_out=None
        ):
            dispatched.append((cluster_size, two_shot, r.is_contiguous()))
            target = r if residual_out is None else residual_out
            target.copy_(p + r)
            q = torch.empty(p.shape, dtype=torch.float8_e4m3fn)
            s = torch.empty(
                (p.shape[0], (p.shape[1] // 128 + 3) // 4), dtype=torch.int32
            )
            return (q, s), target

        with (
            mock.patch.object(add_norm, "_is_sm100_or_sm103_supported", True),
            mock.patch.object(add_norm, "get_exec", return_value=fake_exec),
            mock.patch.object(
                add_norm,
                "flashinfer_ar_fusion_applies",
                return_value=flashinfer_applies,
            ),
            mock.patch(
                "sglang.srt.runtime_context.get_observability", return_value=fake_obs
            ),
            mock.patch(
                "sglang.kernels.fused_op.get_fused_op_backend", return_value=None
            ),
            mock.patch(
                "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.is_in_breakable_cuda_graph",
                return_value=False,
            ),
            mock.patch(
                "sglang.kernels.ops.communication.fused_all_reduce.push.all_reduce_residual_norm_fp8_group_quant_ue8m0",
                side_effect=fake_kernel,
            ),
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
        ):
            res = try_fused_allreduce_residual_norm_cuda_fp8_group(
                group,
                partial,
                residual,
                norm,
                fb,
                quant_format="fp8_ue8m0",
            )
            return res, dispatched

    def test_two_shot_thresholds_and_kernel_registry(self):
        spec = select_kernel(
            "communication.push.all_reduce_residual_norm_fp8_group_quant_ue8m0",
            backend=KernelBackend.JIT,
        )
        self.assertIs(spec.load(), push.all_reduce_residual_norm_fp8_group_quant_ue8m0)

        for ws, rows, hidden, expected in (
            (2, 128, 8192, False),
            (4, 43, 5120, False),
            (4, 44, 5120, True),
            (4, 27, 8192, False),
            (4, 28, 8192, True),
            (8, 15, 5120, False),
            (8, 16, 5120, True),
            (8, 19, 4096, False),
            (8, 20, 4096, True),
        ):
            self.assertEqual(
                should_use_fused_ar_fp8_two_shot(ws, rows, hidden), expected
            )

    def test_rank_uniform_decision_and_local_staging(self):
        # Asymmetric rank-local hook must never diverge the collective protocol across ranks.
        setup_r0 = self._make_setup(rows=48, hidden=5120, world_size=4)
        setup_r1 = self._make_setup(rows=48, hidden=5120, world_size=4)
        h = setup_r0[0].register_forward_hook(lambda m, i, o: o)
        try:
            res_r0, d0 = self._run_dispatch(*setup_r0)
            res_r1, d1 = self._run_dispatch(*setup_r1)
            self.assertIsNotNone(res_r0)
            self.assertIsNotNone(res_r1)
            self.assertEqual(d0[0][:2], (5, True))
            self.assertEqual(d0[0][:2], d1[0][:2])
        finally:
            h.remove()

        # Non-contiguous view stages locally and writes back in place.
        norm, partial, _, group, fb, fake_exec, fake_obs = self._make_setup(
            rows=4, hidden=5120
        )
        non_contig_res = torch.randn((4, 5121), dtype=torch.bfloat16)[:, 1:]
        expected = partial + non_contig_res
        res, d = self._run_dispatch(
            norm, partial, non_contig_res, group, fb, fake_exec, fake_obs
        )
        self.assertIsNotNone(res)
        self.assertTrue(d[0][2])
        self.assertIs(res[1], non_contig_res)
        torch.testing.assert_close(non_contig_res, expected)

        # Broadcast residual returns independent contiguous storage instead of aliasing rows.
        norm, partial, _, group, fb, fake_exec, fake_obs = self._make_setup(
            rows=2, hidden=5120
        )
        partial[0].fill_(1.0)
        partial[1].fill_(2.0)
        bcast = torch.full((1, 5120), 10.0, dtype=torch.bfloat16).expand(2, -1)
        res, _ = self._run_dispatch(
            norm, partial, bcast, group, fb, fake_exec, fake_obs
        )
        self.assertIsNotNone(res)
        self.assertIsNot(res[1], bcast)
        torch.testing.assert_close(
            res[1][0], torch.full((5120,), 11.0, dtype=torch.bfloat16)
        )
        torch.testing.assert_close(
            res[1][1], torch.full((5120,), 12.0, dtype=torch.bfloat16)
        )

    def test_aux_capture_safety_and_cutedsl_deferral(self):
        # When FlashInfer certifies preserves_residual=True -> owned=True, our fusion must
        # defer so the captured EAGLE3/DFlash aux tensor keeps its pre-FFN snapshot intact.
        for flashinfer_on in (False, True):
            norm, partial, residual, group, fb, fake_exec, fake_obs = self._make_setup(
                rows=4, hidden=5120
            )
            snapshot = residual.clone()
            aux = AuxHiddenStateList()
            aux.capture(residual, owned=flashinfer_on)
            res, _ = self._run_dispatch(
                norm,
                partial,
                residual,
                group,
                fb,
                fake_exec,
                fake_obs,
                flashinfer_applies=flashinfer_on,
            )
            torch.testing.assert_close(aux[0], snapshot, rtol=0, atol=0)
            self.assertEqual(res is None, flashinfer_on)

        norm, partial, residual, group, fb, fake_exec, fake_obs = self._make_setup()
        fake_exec.comm.flashinfer_allreduce_fusion_backend = "cutedsl"
        res, _ = self._run_dispatch(
            norm, partial, residual, group, fb, fake_exec, fake_obs
        )
        self.assertIsNone(res)

        # Defer to requested MSCCL++ path when it handles this payload.
        norm, partial, residual, group, fb, fake_exec, fake_obs = self._make_setup()
        group.pymscclpp_comm = SimpleNamespace(should_mscclpp_allreduce=lambda _t: True)
        self.assertIsNone(
            self._run_dispatch(norm, partial, residual, group, fb, fake_exec, fake_obs)[
                0
            ]
        )

        # Keep existing path on the two TP=8, H=4096 regressed buckets (M=8 and M=20).
        for m_skip in (8, 20):
            self.assertIsNone(
                self._run_dispatch(
                    *self._make_setup(rows=m_skip, hidden=4096, world_size=8)
                )[0]
            )

    def test_sync_hook_and_dumper_eligibility(self):
        def _sync_ranks(
            models,
            tp_groups,
            attn_groups,
            *,
            sm_flags=None,
            dumper_flags=None,
        ) -> int:
            n = len(models)
            if sm_flags is None:
                sm_flags = [True] * n
            if dumper_flags is None:
                dumper_flags = [False] * n
            slot_max = {}

            def run_pass(apply: bool):
                per_rank_counts = {}
                with (
                    mock.patch.object(dist, "is_available", return_value=True),
                    mock.patch.object(dist, "is_initialized", return_value=True),
                ):
                    for r in range(n):

                        def _ar(t, op=None, group=None, _r=r):
                            idx = per_rank_counts.get((_r, group), 0)
                            per_rank_counts[(_r, group)] = idx + 1
                            key = (group, idx)
                            if not apply:
                                prev = slot_max.get(key)
                                slot_max[key] = (
                                    t.clone()
                                    if prev is None
                                    else torch.maximum(prev, t.clone())
                                )
                            else:
                                t.copy_(slot_max[key])

                        with (
                            mock.patch.object(dist, "all_reduce", side_effect=_ar),
                            mock.patch.object(
                                add_norm, "_is_sm100_or_sm103_supported", sm_flags[r]
                            ),
                            mock.patch(
                                "sglang.srt.debug_utils.dumper.dumper",
                                SimpleNamespace(may_enable=dumper_flags[r]),
                            ),
                        ):
                            sync_fused_ar_fp8_hook_eligibility(
                                models[r], tp_groups[r], attn_groups[r]
                            )

            run_pass(apply=False)
            if not slot_max:
                return 0
            run_pass(apply=True)
            return len({g for g, _ in slot_max})

        def _sync_two_ranks(
            m0,
            m1,
            dumper_r0=False,
            dumper_r1=False,
            sm_r0=True,
            sm_r1=True,
            use_custom_ar=True,
            ca_r0=None,
            ca_r1=None,
            attn_tp_r0=None,
            attn_tp_r1=None,
        ):
            if ca_r0 is None:
                ca_r0 = _FakeCustomAR(world_size=2)
            if ca_r1 is None:
                ca_r1 = _FakeCustomAR(world_size=2)
            cpu_group = object()
            tp_r0 = SimpleNamespace(
                unique_name="tp:0",
                ranks=[0, 1],
                world_size=2,
                cpu_group=cpu_group,
                use_custom_allreduce=use_custom_ar,
                ca_comm=None if ca_r0 is False else ca_r0,
                pymscclpp_comm=None,
            )
            tp_r1 = SimpleNamespace(
                unique_name="tp:0",
                ranks=[0, 1],
                world_size=2,
                cpu_group=cpu_group,
                use_custom_allreduce=use_custom_ar,
                ca_comm=None if ca_r1 is False else ca_r1,
                pymscclpp_comm=None,
            )
            n_groups = _sync_ranks(
                [m0, m1],
                [tp_r0, tp_r1],
                [attn_tp_r0, attn_tp_r1],
                sm_flags=[sm_r0, sm_r1],
                dumper_flags=[dumper_r0, dumper_r1],
            )
            return n_groups, tp_r0, tp_r1

        m0, m1 = nn.Module(), nn.Module()
        for m in (m0, m1):
            m.layer0 = RMSNorm(5120).to(torch.bfloat16)
            m.layer1 = RMSNorm(5120).to(torch.bfloat16)
            m.proj = nn.Module()
        m0.proj.small_m_w8a16 = True
        m1.proj.small_m_w8a16 = False

        h = m0.layer0.register_forward_hook(lambda m, i, o: o)
        try:
            _sync_two_ranks(m0, m1)
            self.assertTrue(m0.layer0._fused_ar_fp8_disabled_by_hooks)
            self.assertTrue(m1.layer0._fused_ar_fp8_disabled_by_hooks)
            self.assertFalse(m0.layer1._fused_ar_fp8_disabled_by_hooks)
            self.assertFalse(m1.layer1._fused_ar_fp8_disabled_by_hooks)
            self.assertFalse(m0.proj.small_m_w8a16)
            self.assertFalse(m1.proj.small_m_w8a16)

            _, partial, residual, group, fb, fake_exec, fake_obs = self._make_setup()
            m1.layer0._forward_method = m1.layer0.forward_cuda
            self.assertIsNone(
                self._run_dispatch(
                    m1.layer0, partial, residual, group, fb, fake_exec, fake_obs
                )[0]
            )
        finally:
            h.remove()

        _sync_two_ranks(m0, m1, dumper_r0=True, dumper_r1=False)
        self.assertTrue(m0.layer1._fused_ar_fp8_disabled_by_hooks)
        self.assertTrue(m1.layer1._fused_ar_fp8_disabled_by_hooks)

        # Mixed Hopper/Blackwell TP group: both ranks enter collective together (no deadlock)
        # and uniformly disable fusion across all layers.
        m0.layer1._fused_ar_fp8_disabled_by_hooks = False
        m1.layer1._fused_ar_fp8_disabled_by_hooks = False
        self.assertGreater(_sync_two_ranks(m0, m1, sm_r0=True, sm_r1=False)[0], 0)
        self.assertTrue(m0.layer1._fused_ar_fp8_disabled_by_hooks)
        self.assertTrue(m1.layer1._fused_ar_fp8_disabled_by_hooks)

        # Single-worker IPCManager setup failure (ca_comm=None on rank 1): both ranks enter
        # the group collective together, clear the cached approved comm, and log the fallback.
        m0.layer1._fused_ar_fp8_disabled_by_hooks = False
        m1.layer1._fused_ar_fp8_disabled_by_hooks = False
        with self.assertLogs(add_norm.logger, level="WARNING") as cm:
            n_groups, tp_r0, tp_r1 = _sync_two_ranks(m0, m1, ca_r1=False)
        self.assertGreater(n_groups, 0)
        self.assertIsNone(tp_r0._fused_ar_fp8_comm)
        self.assertIsNone(tp_r1._fused_ar_fp8_comm)
        self.assertTrue(
            any("tp:0" in msg and "ranks=[0, 1]" in msg for msg in cm.output)
        )
        _, partial, residual, _, fb, fake_exec, fake_obs = self._make_setup(
            world_size=2
        )
        m0.layer1._forward_method = m0.layer1.forward_cuda
        del tp_r0.ca_comm
        self.assertIsNone(
            self._run_dispatch(
                m0.layer1, partial, residual, tp_r0, fb, fake_exec, fake_obs
            )[0]
        )

        # TP4 + attention CP2 (both pairs named attention_tp:0 in their own processes):
        # an IPC failure on pair 1 ([2, 3]) falls back and logs ranks=[2, 3], keeping pair 0 fused.
        tp4_cpu = object()
        pair0_cpu = object()
        pair1_cpu = object()
        models = [nn.Module() for _ in range(4)]
        for m in models:
            m.norm = RMSNorm(5120).to(torch.bfloat16)
            m.norm._forward_method = m.norm.forward_cuda
        tp_groups = [
            SimpleNamespace(
                unique_name="tp:0",
                ranks=[0, 1, 2, 3],
                world_size=4,
                cpu_group=tp4_cpu,
                use_custom_allreduce=True,
                ca_comm=None if r == 3 else _FakeCustomAR(world_size=4),
                pymscclpp_comm=None,
            )
            for r in range(4)
        ]
        attn_groups = [
            SimpleNamespace(
                unique_name="attention_tp:0",
                ranks=[0, 1] if r < 2 else [2, 3],
                world_size=2,
                cpu_group=pair0_cpu if r < 2 else pair1_cpu,
                use_custom_allreduce=True,
                ca_comm=None if r == 3 else _FakeCustomAR(world_size=2),
                pymscclpp_comm=None,
            )
            for r in range(4)
        ]
        with self.assertLogs(add_norm.logger, level="WARNING") as cm_cp:
            self.assertEqual(_sync_ranks(models, tp_groups, attn_groups), 3)
        self.assertIs(attn_groups[0]._fused_ar_fp8_comm, attn_groups[0].ca_comm)
        self.assertIs(attn_groups[1]._fused_ar_fp8_comm, attn_groups[1].ca_comm)
        self.assertIsNone(attn_groups[2]._fused_ar_fp8_comm)
        self.assertIsNone(attn_groups[3]._fused_ar_fp8_comm)
        self.assertTrue(all(g._fused_ar_fp8_comm is None for g in tp_groups))
        self.assertTrue(
            any(
                "attention_tp:0" in msg and "ranks=[2, 3]" in msg
                for msg in cm_cp.output
            )
        )
        self.assertFalse(any("ranks=[0, 1]" in msg for msg in cm_cp.output))
        self.assertIsNotNone(
            self._run_dispatch(
                models[0].norm,
                partial,
                residual.clone(),
                attn_groups[0],
                fb,
                fake_exec,
                fake_obs,
            )[0]
        )
        self.assertIsNone(
            self._run_dispatch(
                models[2].norm,
                partial,
                residual.clone(),
                attn_groups[2],
                fb,
                fake_exec,
                fake_obs,
            )[0]
        )

        # Cross-node TP (no custom AR) + intra-node attention TP (active custom AR):
        # hook/dumper sync still runs and disables fusion on dumper, while clean ranks stay enabled.
        disabled_tp_ca = _FakeCustomAR(world_size=2)
        disabled_tp_ca.disabled = True
        attn_cpu = object()
        attn_r0 = SimpleNamespace(
            unique_name="attention_tp:0",
            ranks=[0, 1],
            world_size=2,
            cpu_group=attn_cpu,
            use_custom_allreduce=True,
            ca_comm=_FakeCustomAR(world_size=2),
            pymscclpp_comm=None,
        )
        attn_r1 = SimpleNamespace(
            unique_name="attention_tp:0",
            ranks=[0, 1],
            world_size=2,
            cpu_group=attn_cpu,
            use_custom_allreduce=True,
            ca_comm=_FakeCustomAR(world_size=2),
            pymscclpp_comm=None,
        )
        m0.layer1._fused_ar_fp8_disabled_by_hooks = False
        m1.layer1._fused_ar_fp8_disabled_by_hooks = False
        n_groups, tp_r0, _ = _sync_two_ranks(
            m0,
            m1,
            ca_r0=disabled_tp_ca,
            ca_r1=disabled_tp_ca,
            attn_tp_r0=attn_r0,
            attn_tp_r1=attn_r1,
        )
        self.assertEqual(n_groups, 2)
        self.assertIsNone(tp_r0._fused_ar_fp8_comm)
        self.assertIs(attn_r0._fused_ar_fp8_comm, attn_r0.ca_comm)
        self.assertFalse(m0.layer1._fused_ar_fp8_disabled_by_hooks)
        self.assertFalse(m1.layer1._fused_ar_fp8_disabled_by_hooks)
        self.assertEqual(
            _sync_two_ranks(
                m0,
                m1,
                dumper_r0=True,
                ca_r0=disabled_tp_ca,
                ca_r1=disabled_tp_ca,
                attn_tp_r0=attn_r0,
                attn_tp_r1=attn_r1,
            )[0],
            2,
        )
        self.assertTrue(m0.layer1._fused_ar_fp8_disabled_by_hooks)
        self.assertTrue(m1.layer1._fused_ar_fp8_disabled_by_hooks)

        # Custom all-reduce disabled by group-wide config skips the collective cleanly.
        self.assertEqual(
            _sync_two_ranks(m0, m1, sm_r0=True, sm_r1=False, use_custom_ar=False)[0], 0
        )


if __name__ == "__main__":
    unittest.main()

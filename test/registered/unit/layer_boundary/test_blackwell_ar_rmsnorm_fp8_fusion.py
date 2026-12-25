"""CPU unit tests for Blackwell fused AllReduce + RMSNorm + 1x128 UE8M0 FP8 dispatch,
rank-uniform collective routing, local staging semantics, and aux-capture residual ownership."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.layer_boundary import prepare
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.layers.layer_boundary.output import UnreducedOutput
from sglang.srt.layers.layer_boundary.residual import add_norm
from sglang.srt.layers.layer_boundary.residual.add_norm import (
    NORM_QUANT_READOUT,
    NORM_READOUT,
    PLAIN_ADD,
    Fp8Input,
    NormQuantReadout,
    should_use_fused_ar_fp8_two_shot,
    sync_fused_ar_fp8_hook_eligibility,
    try_fused_allreduce_residual_norm_cuda_fp8_group,
)
from sglang.srt.layers.layernorm import GemmaRMSNorm, RMSNorm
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
    def __init__(self, ca_comm):
        self.ca_comm = ca_comm


class TestBlackwellFusedARNormFP8Dispatch(unittest.TestCase):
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

    def _run_with_mocks(
        self,
        norm,
        partial,
        residual,
        group,
        fb,
        fake_exec,
        fake_obs,
        *,
        quant_format="fp8_ue8m0",
        post_residual_addition=None,
        env_disable="",
        breakable_cg=False,
        flashinfer_applies=False,
        kernel_fn=None,
    ):
        called = []

        def fake_kernel(
            comm,
            p,
            r,
            w,
            eps,
            *,
            cluster_size,
            two_shot,
            residual_out=None,
        ):
            called.append(
                {
                    "cluster_size": cluster_size,
                    "two_shot": two_shot,
                    "partial_contig": p.is_contiguous(),
                    "residual_contig": r.is_contiguous(),
                    "same_res_buf": r is residual,
                }
            )
            if kernel_fn is not None:
                return kernel_fn(p, r, w, residual_out)
            res_target = r if residual_out is None else residual_out
            res_target.copy_(p + r)
            q = torch.empty(p.shape, dtype=torch.float8_e4m3fn)
            s = torch.empty(
                (p.shape[0], (p.shape[1] // 128 + 3) // 4), dtype=torch.int32
            )
            return (q, s), res_target

        env_patch = (
            {"SGLANG_DISABLE_FUSED_AR_QUANT": env_disable} if env_disable else {}
        )
        with (
            mock.patch.dict(os.environ, env_patch, clear=False),
            mock.patch.object(add_norm, "_is_sm100_supported", True),
            mock.patch.object(add_norm, "get_exec", return_value=fake_exec),
            mock.patch.object(
                add_norm,
                "flashinfer_ar_fusion_applies",
                return_value=flashinfer_applies,
            ),
            mock.patch(
                "sglang.srt.runtime_context.get_observability",
                return_value=fake_obs,
            ),
            mock.patch(
                "sglang.kernels.fused_op.get_fused_op_backend", return_value=None
            ),
            mock.patch(
                "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.is_in_breakable_cuda_graph",
                return_value=breakable_cg,
            ),
            mock.patch(
                "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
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
                post_residual_addition=post_residual_addition,
                quant_format=quant_format,
            )
            return res, called

    def test_happy_path_and_two_shot_thresholds(self):
        res, called = self._run_with_mocks(
            *self._make_setup(rows=16, hidden=5120, world_size=4)
        )
        self.assertIsNotNone(res)
        self.assertEqual((called[0]["cluster_size"], called[0]["two_shot"]), (5, False))

        res2, called2 = self._run_with_mocks(
            *self._make_setup(rows=44, hidden=5120, world_size=4)
        )
        self.assertIsNotNone(res2)
        self.assertEqual(
            (called2[0]["cluster_size"], called2[0]["two_shot"]), (5, True)
        )

        # TP=2 always stays 1-shot
        res3, called3 = self._run_with_mocks(
            *self._make_setup(rows=128, hidden=5120, world_size=2)
        )
        self.assertIsNotNone(res3)
        self.assertEqual(
            (called3[0]["cluster_size"], called3[0]["two_shot"]), (5, False)
        )

        # TP=4 at H=8192 switches at 440 KiB -> M=28 (M=27 stays 1-shot, M=28 uses 2-shot)
        res_h8_1s, c_h8_1s = self._run_with_mocks(
            *self._make_setup(rows=27, hidden=8192, world_size=4)
        )
        self.assertIsNotNone(res_h8_1s)
        self.assertEqual(
            (c_h8_1s[0]["cluster_size"], c_h8_1s[0]["two_shot"]), (8, False)
        )
        res_h8_2s, c_h8_2s = self._run_with_mocks(
            *self._make_setup(rows=28, hidden=8192, world_size=4)
        )
        self.assertIsNotNone(res_h8_2s)
        self.assertEqual(
            (c_h8_2s[0]["cluster_size"], c_h8_2s[0]["two_shot"]), (8, True)
        )

        # TP=8 switches at 160 KiB -> M=16 at H=5120, M=20 at H=4096
        res4, called4 = self._run_with_mocks(
            *self._make_setup(rows=16, hidden=5120, world_size=8)
        )
        self.assertIsNotNone(res4)
        self.assertEqual(
            (called4[0]["cluster_size"], called4[0]["two_shot"]), (5, True)
        )
        res5, called5 = self._run_with_mocks(
            *self._make_setup(rows=17, hidden=4096, world_size=8)
        )
        self.assertIsNotNone(res5)
        self.assertEqual(
            (called5[0]["cluster_size"], called5[0]["two_shot"]), (4, False)
        )

    def test_rank_uniform_decision_under_asymmetric_local_state(self):
        """Rank-local hooks, misaligned pointers, or non-contiguous views must NEVER cause
        one rank to diverge onto a different collective protocol than its TP peers."""
        # 1. Rank-0-only ad-hoc module hook still takes the exact same 2-shot collective
        setup_r0 = self._make_setup(rows=48, hidden=5120, world_size=4)
        setup_r1 = self._make_setup(rows=48, hidden=5120, world_size=4)
        h = setup_r0[0].register_forward_hook(lambda m, i, o: o)
        try:
            res_r0, c_r0 = self._run_with_mocks(*setup_r0)
            res_r1, c_r1 = self._run_with_mocks(*setup_r1)
            self.assertIsNotNone(res_r0)
            self.assertIsNotNone(res_r1)
            self.assertEqual(c_r0[0]["two_shot"], c_r1[0]["two_shot"])
            self.assertTrue(c_r0[0]["two_shot"])
        finally:
            h.remove()

        # 2. Rank-local misaligned pointer (offset by 2 bytes via slice) stages locally & preserves in-place residual
        norm, partial, _, group, fb, fake_exec, fake_obs = self._make_setup(
            rows=4, hidden=5120
        )
        parent = torch.randn((4, 5121), dtype=torch.bfloat16)
        non_contig_res = parent[:, 1:]  # non-contiguous, misaligned view
        expected = partial + non_contig_res
        res, called = self._run_with_mocks(
            norm, partial, non_contig_res, group, fb, fake_exec, fake_obs
        )
        self.assertIsNotNone(res)
        self.assertTrue(called[0]["residual_contig"])
        self.assertIs(res[1], non_contig_res)
        torch.testing.assert_close(non_contig_res, expected)

        # 3. Broadcast / overlapping residual stages into independent contiguous storage (never corrupts row aliasing)
        norm, partial, _, group, fb, fake_exec, fake_obs = self._make_setup(
            rows=2, hidden=5120
        )
        partial[0].fill_(1.0)
        partial[1].fill_(2.0)
        bcast = torch.full((1, 5120), 10.0, dtype=torch.bfloat16).expand(2, -1)
        res, called = self._run_with_mocks(
            norm, partial, bcast, group, fb, fake_exec, fake_obs
        )
        self.assertIsNotNone(res)
        self.assertTrue(called[0]["residual_contig"])
        self.assertIsNot(res[1], bcast)
        torch.testing.assert_close(
            res[1][0], torch.full((5120,), 11.0, dtype=torch.bfloat16)
        )
        torch.testing.assert_close(
            res[1][1], torch.full((5120,), 12.0, dtype=torch.bfloat16)
        )

    def test_guards_decline_cleanly(self):
        # 1. Wrong quant_format
        res, called = self._run_with_mocks(*self._make_setup(), quant_format="")
        self.assertIsNone(res)
        self.assertEqual(called, [])

        # 2. Env disable switch
        res, _ = self._run_with_mocks(*self._make_setup(), env_disable="1")
        self.assertIsNone(res)

        # 3. Rank-uniform observability hooks (--forward-hooks, --debug-tensor-dump, --enable-layerwise-nvtx-marker)
        norm, partial, residual, group, fb, fake_exec, fake_obs = self._make_setup()
        fake_obs.forward_hooks = [{"name": "test"}]
        self.assertIsNone(
            self._run_with_mocks(
                norm, partial, residual, group, fb, fake_exec, fake_obs
            )[0]
        )

        norm, partial, residual, group, fb, fake_exec, fake_obs = self._make_setup()
        fake_obs.debug_tensor_dump_output_folder = "/tmp/dump"
        self.assertIsNone(
            self._run_with_mocks(
                norm, partial, residual, group, fb, fake_exec, fake_obs
            )[0]
        )

        norm, partial, residual, group, fb, fake_exec, fake_obs = self._make_setup()
        fake_exec.comm.enable_layerwise_nvtx_marker = True
        self.assertIsNone(
            self._run_with_mocks(
                norm, partial, residual, group, fb, fake_exec, fake_obs
            )[0]
        )

        # 4. FlashInfer AR fusion deferral (respects CLI flag and EAGLE3/DFlash preserves_residual contract)
        self.assertIsNone(
            self._run_with_mocks(*self._make_setup(), flashinfer_applies=True)[0]
        )

        # 5. forced_algo, TBO, breakable CG, post_residual_addition, GemmaRMSNorm, M=0, exceeds push slot
        norm, partial, residual, group, fb, fake_exec, fake_obs = self._make_setup()
        group.ca_comm.forced_algo = "ring"
        self.assertIsNone(
            self._run_with_mocks(
                norm, partial, residual, group, fb, fake_exec, fake_obs
            )[0]
        )

        norm, partial, residual, group, fb, fake_exec, fake_obs = self._make_setup()
        fb.can_run_tbo = True
        self.assertIsNone(
            self._run_with_mocks(
                norm, partial, residual, group, fb, fake_exec, fake_obs
            )[0]
        )

        self.assertIsNone(
            self._run_with_mocks(*self._make_setup(), breakable_cg=True)[0]
        )
        norm, partial, residual, group, fb, fake_exec, fake_obs = self._make_setup()
        self.assertIsNone(
            self._run_with_mocks(
                norm,
                partial,
                residual,
                group,
                fb,
                fake_exec,
                fake_obs,
                post_residual_addition=torch.ones_like(partial),
            )[0]
        )
        gemma = GemmaRMSNorm(5120).to(torch.bfloat16)
        self.assertIsNone(
            self._run_with_mocks(
                gemma, partial, residual, group, fb, fake_exec, fake_obs
            )[0]
        )
        self.assertIsNone(self._run_with_mocks(*self._make_setup(rows=0))[0])

        norm, partial, residual, group, fb, fake_exec, fake_obs = self._make_setup(
            rows=128, hidden=5120
        )
        group.ca_comm._max_push_size = 1024
        self.assertIsNone(
            self._run_with_mocks(
                norm, partial, residual, group, fb, fake_exec, fake_obs
            )[0]
        )

    def test_prepare_boundaries_guard_read_contract_and_aux_capture_safety(self):
        norm, partial, residual, group, fb, fake_exec, fake_obs = self._make_setup(
            rows=4, hidden=5120
        )
        sentinel = ((torch.empty(0), torch.empty(0)), residual)

        # 1. _reduce_update_read fires for NORM_QUANT_READOUT
        with (
            mock.patch.object(prepare, "_sum_group", return_value=group),
            mock.patch.object(
                prepare,
                "try_fused_allreduce_residual_norm_cuda_fp8_group",
                return_value=sentinel,
            ) as mock_try,
        ):
            out = prepare._reduce_update_read(
                partial,
                residual,
                fb,
                norm,
                gathers_residual=False,
                fusions=(),
                group=SumGroup.ATTN_TP,
                read=NORM_QUANT_READOUT,
                update=PLAIN_ADD,
                quant_format="fp8_ue8m0",
            )
            self.assertIs(out, sentinel)
            self.assertEqual(mock_try.call_count, 1)

        # 2. _reduce_update_read skips fused path for TUPLE_AND_BF16 and non-NormQuantReadout
        for bad_read in (
            NormQuantReadout(fp8_input=Fp8Input.TUPLE_AND_BF16),
            NORM_READOUT,
        ):
            with (
                mock.patch.object(prepare, "_sum_group", return_value=group),
                mock.patch.object(
                    prepare,
                    "try_fused_allreduce_residual_norm_cuda_fp8_group",
                    return_value=sentinel,
                ) as mock_try,
                mock.patch.object(prepare, "attn_tp_all_reduce", return_value=partial),
                mock.patch.object(
                    type(bad_read),
                    "update_and_read",
                    return_value=("fallback", residual),
                ),
            ):
                out = prepare._reduce_update_read(
                    partial,
                    residual,
                    fb,
                    norm,
                    gathers_residual=False,
                    fusions=(),
                    group=SumGroup.ATTN_TP,
                    read=bad_read,
                    update=PLAIN_ADD,
                    quant_format="fp8_ue8m0",
                )
                self.assertEqual(out[0], "fallback")
                self.assertEqual(mock_try.call_count, 0)

        # 3. _run_entry fires for NORM_QUANT_READOUT and skips TUPLE_AND_BF16
        owed = UnreducedOutput(partial=partial, group=group)
        fallback_step = lambda h, r, f, n, **kw: ("fallback", r)
        with mock.patch.object(
            prepare,
            "try_fused_allreduce_residual_norm_cuda_fp8_group",
            return_value=sentinel,
        ) as mock_try:
            out = prepare._run_entry(
                owed,
                residual,
                fb,
                norm,
                step=fallback_step,
                is_plain_add=True,
                carried_fusions=(),
                update=PLAIN_ADD,
                read=NORM_QUANT_READOUT,
                quant_format="fp8_ue8m0",
            )
            self.assertIs(out, sentinel)
            self.assertEqual(mock_try.call_count, 1)

        # 4. Cross-stage EAGLE3/DFlash AuxHiddenStateList capture safety:
        # When FlashInfer certifies preserves_residual=True -> owned=True (no clone in aux capture),
        # our fusion MUST defer so the FlashInfer candidate returns a fresh residual and the
        # captured aux tensor retains its exact pre-FFN snapshot.
        for flashinfer_on in (False, True):
            norm, partial, residual, group, fb, fake_exec, fake_obs = self._make_setup(
                rows=4, hidden=5120
            )
            snapshot = residual.clone()
            aux = AuxHiddenStateList()
            aux.capture(residual, owned=flashinfer_on)  # mirrors stage.py:486-494

            def fake_flashinfer_candidate(h, r, f):
                return (h + r, r + h)  # fresh residual tensor, leaves input r untouched

            with mock.patch.object(prepare, "_sum_group", return_value=group):
                res, called = self._run_with_mocks(
                    norm,
                    partial,
                    residual,
                    group,
                    fb,
                    fake_exec,
                    fake_obs,
                    flashinfer_applies=flashinfer_on,
                )
                if res is None:
                    # Deferred -> FlashInfer candidate runs with fresh residual
                    fake_flashinfer_candidate(partial, residual, fb)
            # In BOTH cases, captured aux hidden state must be bit-identical to pre-FFN snapshot!
            torch.testing.assert_close(aux[0], snapshot, rtol=0, atol=0)
            self.assertEqual(len(called), 0 if flashinfer_on else 1)

    def test_col_broadcast_residual_and_1d_partial(self):
        # 1. Column-broadcast residual with stride (H, 0) must NOT attempt overlapping copy_
        for rows in (1, 4):
            norm, partial, _, group, fb, fake_exec, fake_obs = self._make_setup(
                rows=rows, hidden=5120
            )
            partial.fill_(1.5)
            col_bcast = torch.full((rows, 5120), 2.0, dtype=torch.bfloat16)[
                :, :1
            ].expand(-1, 5120)
            self.assertEqual(col_bcast.stride(), (5120, 0))
            res, called = self._run_with_mocks(
                norm, partial, col_bcast, group, fb, fake_exec, fake_obs
            )
            self.assertIsNotNone(res)
            self.assertEqual(len(called), 1)
            self.assertIsNot(res[1], col_bcast)
            torch.testing.assert_close(
                res[1], torch.full((rows, 5120), 3.5, dtype=torch.bfloat16)
            )

        # 2. 1D partial must decline cleanly with None (not IndexError)
        norm, _, residual, group, fb, fake_exec, fake_obs = self._make_setup(
            rows=4, hidden=5120
        )
        p1d = torch.randn((5120,), dtype=torch.bfloat16)
        res, called = self._run_with_mocks(
            norm, p1d, residual, group, fb, fake_exec, fake_obs
        )
        self.assertIsNone(res)
        self.assertEqual(called, [])

    def test_real_push_wrapper_and_parallel_compile_dispatch(self):
        """Exercise the REAL push.all_reduce_residual_norm_fp8_group_quant_ue8m0 and
        _dispatch_ar_norm_fp8_modules (mocking only _module) to catch missing imports
        and verify paired 1-shot/2-shot compilation."""
        from sglang.kernels.jit.utils import cache_once
        from sglang.kernels.ops.communication.fused_all_reduce import push

        compiled_specs = []
        run_calls = []

        class _DummyMod:
            def __init__(self, spec):
                self.spec = spec

            def run(self, *args):
                run_calls.append((self.spec, len(args)))

        def fake_module(file_stem, func_name, w, h, c, two_shot, pack_smem, eff_mc):
            spec = (file_stem, func_name, w, h, c, two_shot, pack_smem, eff_mc)
            compiled_specs.append(spec)
            return _DummyMod(spec)

        isolated_dispatch = cache_once(push._dispatch_ar_norm_fp8_modules.__wrapped__)
        with (
            mock.patch.object(push, "_dispatch_ar_norm_fp8_modules", isolated_dispatch),
            mock.patch.object(push, "_module", side_effect=fake_module),
        ):
            comm = SimpleNamespace(world_size=4)
            p_t = torch.randn((8, 5120), dtype=torch.bfloat16)
            r_t = torch.randn((8, 5120), dtype=torch.bfloat16)
            w_t = torch.ones((5120,), dtype=torch.bfloat16)
            (q, sc), r_out = push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
                comm, p_t, r_t, w_t, 1e-6, cluster_size=5, two_shot=False
            )
            self.assertEqual(q.shape, (8, 5120))
            self.assertEqual(sc.shape, (8, 10))
            self.assertIs(r_out, r_t)
            # Both 1-shot AND 2-shot must have been compiled together for W=4
            self.assertEqual(len(compiled_specs), 2)
            self.assertEqual({sp[5] for sp in compiled_specs}, {False, True})
            self.assertEqual(len(run_calls), 1)
            self.assertFalse(run_calls[0][0][5])

            # Calling 2-shot reuses cached pair with zero extra compilation
            push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
                comm, p_t, r_t, w_t, 1e-6, cluster_size=5, two_shot=True
            )
            self.assertEqual(len(compiled_specs), 2)
            self.assertTrue(run_calls[1][0][5])

            # W=2 compiles 1-shot only and rejects two_shot=True
            comm2 = SimpleNamespace(world_size=2)
            push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
                comm2, p_t, r_t, w_t, 1e-6, cluster_size=5, two_shot=False
            )
            self.assertEqual(len(compiled_specs), 3)
            with self.assertRaises(ValueError):
                push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
                    comm2, p_t, r_t, w_t, 1e-6, cluster_size=5, two_shot=True
                )

            # M=0 returns empty tensors with zero kernel launch
            z = torch.empty((0, 5120), dtype=torch.bfloat16)
            (q0, s0), _ = push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
                comm, z, z.clone(), w_t, 1e-6, cluster_size=5, two_shot=False
            )
            self.assertEqual(q0.numel(), 0)
            self.assertEqual(s0.numel(), 0)
            self.assertEqual(len(run_calls), 3)

    def test_dumper_and_instrumentation_disable_fusion_and_preserve_hooks(self):
        """TP-synchronized hook/dumper eligibility, obs_ctx.forward_hooks, and
        SGLANG_DISABLE_FUSED_AR_QUANT must uniformly disable fusion across all ranks
        so hooks/dumper fire and can rewrite outputs, while unsynced per-process
        dumper.configure(enable=True) after startup must NEVER diverge collectives."""
        import torch.distributed as dist
        import torch.nn as nn

        from sglang.srt.debug_utils.dumper import _NonIntrusiveDumper

        # 1. Unsynced per-process dumper.may_enable mutation after startup must NOT
        #    diverge rank 0 (dumper=True) from rank 1 (dumper=False) on TP4 M=48 H=5120.
        setup_r0 = self._make_setup(rows=48, hidden=5120, world_size=4)
        setup_r1 = self._make_setup(rows=48, hidden=5120, world_size=4)
        with mock.patch(
            "sglang.srt.debug_utils.dumper.dumper", SimpleNamespace(may_enable=True)
        ):
            res_r0, c_r0 = self._run_with_mocks(*setup_r0)
        with mock.patch(
            "sglang.srt.debug_utils.dumper.dumper", SimpleNamespace(may_enable=False)
        ):
            res_r1, c_r1 = self._run_with_mocks(*setup_r1)
        self.assertIsNotNone(res_r0)
        self.assertIsNotNone(res_r1)
        self.assertEqual(c_r0[0]["two_shot"], c_r1[0]["two_shot"])
        self.assertTrue(c_r0[0]["two_shot"])

        # 2. TP-group sync (simulated 2-rank MAX all_reduce):
        #    - Rank 0 attaches a module hook on layer 0 only; layer 1 is unhooked on both ranks.
        #    - After sync_fused_ar_fp8_hook_eligibility, layer 0 is disabled on BOTH ranks,
        #      while layer 1 stays enabled on BOTH ranks.
        def _sync_two_ranks(
            m0, m1, dumper_r0=False, dumper_r1=False, pass_explicit_group=True
        ):
            tp = SimpleNamespace(world_size=2, cpu_group=object())
            raw = []

            def record(tensor, op=None, group=None):
                raw.append(tensor.clone())

            with (
                mock.patch.object(add_norm, "_is_sm100_supported", True),
                mock.patch.object(dist, "is_available", return_value=True),
                mock.patch.object(dist, "is_initialized", return_value=True),
                mock.patch.object(dist, "all_reduce", side_effect=record),
                mock.patch(
                    "sglang.srt.runtime_context.get_parallel",
                    return_value=SimpleNamespace(tp_group=tp),
                ),
            ):
                with mock.patch(
                    "sglang.srt.debug_utils.dumper.dumper",
                    SimpleNamespace(may_enable=dumper_r0),
                ):
                    sync_fused_ar_fp8_hook_eligibility(
                        m0, tp if pass_explicit_group else None
                    )
                with mock.patch(
                    "sglang.srt.debug_utils.dumper.dumper",
                    SimpleNamespace(may_enable=dumper_r1),
                ):
                    sync_fused_ar_fp8_hook_eligibility(
                        m1, tp if pass_explicit_group else None
                    )

            merged = torch.maximum(raw[0], raw[1])

            def apply_merged(tensor, op=None, group=None):
                tensor.copy_(merged)

            with (
                mock.patch.object(add_norm, "_is_sm100_supported", True),
                mock.patch.object(dist, "is_available", return_value=True),
                mock.patch.object(dist, "is_initialized", return_value=True),
                mock.patch.object(dist, "all_reduce", side_effect=apply_merged),
                mock.patch(
                    "sglang.srt.runtime_context.get_parallel",
                    return_value=SimpleNamespace(tp_group=tp),
                ),
            ):
                with mock.patch(
                    "sglang.srt.debug_utils.dumper.dumper",
                    SimpleNamespace(may_enable=dumper_r0),
                ):
                    sync_fused_ar_fp8_hook_eligibility(
                        m0, tp if pass_explicit_group else None
                    )
                with mock.patch(
                    "sglang.srt.debug_utils.dumper.dumper",
                    SimpleNamespace(may_enable=dumper_r1),
                ):
                    sync_fused_ar_fp8_hook_eligibility(
                        m1, tp if pass_explicit_group else None
                    )

        m0, m1 = nn.Module(), nn.Module()
        m0.layer0, m0.layer1 = (
            RMSNorm(5120).to(torch.bfloat16),
            RMSNorm(5120).to(torch.bfloat16),
        )
        m1.layer0, m1.layer1 = (
            RMSNorm(5120).to(torch.bfloat16),
            RMSNorm(5120).to(torch.bfloat16),
        )
        m0.proj, m1.proj = nn.Module(), nn.Module()
        m0.proj.small_m_w8a16 = True
        m1.proj.small_m_w8a16 = False

        h_layer0 = m0.layer0.register_forward_hook(lambda m, i, o: o)
        try:
            _sync_two_ranks(m0, m1)
            self.assertTrue(m0.layer0._fused_ar_fp8_disabled_by_hooks)
            self.assertTrue(m1.layer0._fused_ar_fp8_disabled_by_hooks)
            self.assertFalse(m0.layer1._fused_ar_fp8_disabled_by_hooks)
            self.assertFalse(m1.layer1._fused_ar_fp8_disabled_by_hooks)
            # Asymmetric small_m_w8a16 (True on rank 0, False on rank 1) becomes False on both ranks.
            self.assertFalse(m0.proj.small_m_w8a16)
            self.assertFalse(m1.proj.small_m_w8a16)

            # Calling without explicit tp_group auto-resolves get_parallel().tp_group and preserves protection.
            _sync_two_ranks(m0, m1, pass_explicit_group=False)
            self.assertTrue(m0.layer0._fused_ar_fp8_disabled_by_hooks)
            self.assertTrue(m1.layer0._fused_ar_fp8_disabled_by_hooks)
        finally:
            h_layer0.remove()
        # Re-syncing after hook removal re-enables layer 0 on both ranks.
        _sync_two_ranks(m0, m1)
        self.assertFalse(m0.layer0._fused_ar_fp8_disabled_by_hooks)
        self.assertFalse(m1.layer0._fused_ar_fp8_disabled_by_hooks)

        # Rank-0-only dumper.may_enable=True before sync disables ALL layers on BOTH ranks.
        _sync_two_ranks(m0, m1, dumper_r0=True, dumper_r1=False)
        self.assertTrue(m0.layer0._fused_ar_fp8_disabled_by_hooks)
        self.assertTrue(m1.layer0._fused_ar_fp8_disabled_by_hooks)
        self.assertTrue(m0.layer1._fused_ar_fp8_disabled_by_hooks)
        self.assertTrue(m1.layer1._fused_ar_fp8_disabled_by_hooks)

        # Non-SM100 skips sync cleanly with zero collective calls.
        with (
            mock.patch.object(add_norm, "_is_sm100_supported", False),
            mock.patch.object(
                dist, "all_reduce", side_effect=AssertionError("unexpected collective")
            ),
        ):
            sync_fused_ar_fp8_hook_eligibility(m0)

        # 3. End-to-end layer_boundary fallback with real module/global pre+post hooks
        #    and real _NonIntrusiveDumper after sync_fused_ar_fp8_hook_eligibility.
        for mode in ("synced_hooks", "synced_dumper", "obs_hooks", "env_disable"):
            norm, partial, residual, group, fb, fake_exec, fake_obs = self._make_setup(
                rows=4, hidden=5120, world_size=4
            )
            if mode == "obs_hooks":
                fake_obs.forward_hooks = ["post_attention_layernorm"]
            counts = {"mod_pre": 0, "mod_post": 0, "glob_pre": 0, "glob_post": 0}
            sentinel = torch.full((4, 5120), 42.0, dtype=torch.bfloat16)

            def _mod_pre(m, inp):
                counts["mod_pre"] += 1
                return inp

            def _mod_post(m, inp, out):
                counts["mod_post"] += 1
                return sentinel, out[1]

            def _glob_pre(m, inp):
                if m is norm:
                    counts["glob_pre"] += 1
                return inp

            def _glob_post(m, inp, out):
                if m is norm:
                    counts["glob_post"] += 1
                return out

            norm.forward_cuda = lambda x, r=None, post_res=None: (
                x.clone(),
                (x + r) if r is not None else r,
            )
            norm._forward_method = norm.forward_cuda

            model = nn.Module()
            model.post_attention_layernorm = norm
            sink = mock.Mock()
            handles = []
            dumper_handle = None
            if mode == "synced_dumper":
                dumper_handle = _NonIntrusiveDumper(sink, model, mode="all")
            else:
                handles = [
                    norm.register_forward_pre_hook(_mod_pre),
                    norm.register_forward_hook(_mod_post),
                    nn.modules.module.register_module_forward_pre_hook(_glob_pre),
                    nn.modules.module.register_module_forward_hook(_glob_post),
                ]
            if mode in ("synced_hooks", "synced_dumper"):
                with (
                    mock.patch.object(add_norm, "_is_sm100_supported", True),
                    mock.patch(
                        "sglang.srt.debug_utils.dumper.dumper",
                        SimpleNamespace(may_enable=(mode == "synced_dumper")),
                    ),
                ):
                    sync_fused_ar_fp8_hook_eligibility(model)

            fused_calls = []
            env_patch = (
                {"SGLANG_DISABLE_FUSED_AR_QUANT": "1"} if mode == "env_disable" else {}
            )
            try:
                with (
                    mock.patch.dict(os.environ, env_patch, clear=False),
                    mock.patch.object(add_norm, "_is_sm100_supported", True),
                    mock.patch.object(add_norm, "get_exec", return_value=fake_exec),
                    mock.patch.object(
                        add_norm, "flashinfer_ar_fusion_applies", return_value=False
                    ),
                    mock.patch(
                        "sglang.srt.runtime_context.get_observability",
                        return_value=fake_obs,
                    ),
                    mock.patch(
                        "sglang.kernels.fused_op.get_fused_op_backend",
                        return_value=None,
                    ),
                    mock.patch(
                        "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.is_in_breakable_cuda_graph",
                        return_value=False,
                    ),
                    mock.patch(
                        "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
                        return_value=False,
                    ),
                    mock.patch(
                        "sglang.kernels.ops.communication.fused_all_reduce.push.all_reduce_residual_norm_fp8_group_quant_ue8m0",
                        side_effect=lambda *a, **kw: fused_calls.append(1),
                    ),
                    mock.patch.object(prepare, "_sum_group", return_value=group),
                    mock.patch.object(
                        prepare, "attn_tp_all_reduce", side_effect=lambda x, fb, **kw: x
                    ),
                    mock.patch.object(
                        torch.Tensor,
                        "is_cuda",
                        new_callable=mock.PropertyMock,
                        return_value=True,
                    ),
                ):
                    out, _ = prepare._reduce_update_read(
                        partial,
                        residual,
                        fb,
                        norm,
                        gathers_residual=False,
                        fusions=(),
                        group=SumGroup.ATTN_TP,
                        read=NormQuantReadout(fp8_input=Fp8Input.TUPLE),
                        update=PLAIN_ADD,
                        quant_format="fp8_ue8m0",
                    )
                self.assertEqual(fused_calls, [])
                if mode == "synced_dumper":
                    dumps = [c.args[0] for c in sink.dump.call_args_list]
                    self.assertEqual(
                        dumps,
                        [
                            "non_intrusive__post_attention_layernorm.inputs.0",
                            "non_intrusive__post_attention_layernorm.inputs.1",
                            "non_intrusive__post_attention_layernorm.output.0",
                            "non_intrusive__post_attention_layernorm.output.1",
                        ],
                    )
                else:
                    self.assertEqual(
                        counts,
                        {"mod_pre": 1, "mod_post": 1, "glob_pre": 1, "glob_post": 1},
                    )
                    torch.testing.assert_close(out, sentinel)
            finally:
                for h in handles:
                    h.remove()
                if dumper_handle is not None:
                    dumper_handle.remove()

    def test_should_use_fused_ar_fp8_two_shot_boundaries(self):
        # TP=2 always stays 1-shot
        self.assertFalse(should_use_fused_ar_fp8_two_shot(2, 128, 8192))
        # TP=4 crosses at 440 KiB => H=5120 crosses at M=44 (44*5120*2 = 450,560 >= 450,560)
        self.assertFalse(should_use_fused_ar_fp8_two_shot(4, 43, 5120))
        self.assertTrue(should_use_fused_ar_fp8_two_shot(4, 44, 5120))
        # TP=8 crosses at 160 KiB => H=5120 crosses at M=16 (16*5120*2 = 163,840 >= 163,840)
        self.assertFalse(should_use_fused_ar_fp8_two_shot(8, 15, 5120))
        self.assertTrue(should_use_fused_ar_fp8_two_shot(8, 16, 5120))
        self.assertFalse(should_use_fused_ar_fp8_two_shot(8, 19, 4096))
        self.assertTrue(should_use_fused_ar_fp8_two_shot(8, 20, 4096))

    def test_push_residual_out_overlap_staging_prevents_races(self):
        """Verify push.all_reduce_residual_norm_fp8_group_quant_ue8m0 uses zero staging for
        exact in-place and disjoint residual_out, and transparently stages forward/reverse
        shifted overlaps as well as overlaps with partial or norm_weight."""
        from sglang.kernels.jit.utils import cache_once
        from sglang.kernels.ops.communication.fused_all_reduce import push

        staged_flags = []

        class _SimMod:
            def run(self, comm, out_q, out_s, partial, residual, res_out, gamma, eps):
                staged_flags.append(res_out.data_ptr())
                # Simulate out-of-order cluster execution: write row 0 first, then read row 1.
                # If res_out partially overlapped residual, row 1 would be corrupted here!
                for r in range(partial.shape[0]):
                    res_out[r].copy_(partial[r] + residual[r] + gamma * 0.0)

        isolated_dispatch = cache_once(push._dispatch_ar_norm_fp8_modules.__wrapped__)
        with (
            mock.patch.object(push, "_dispatch_ar_norm_fp8_modules", isolated_dispatch),
            mock.patch.object(push, "_module", return_value=_SimMod()),
        ):
            comm = SimpleNamespace(world_size=4)
            rows, hidden = 4, 5120
            partial = (
                torch.arange(rows * hidden, dtype=torch.bfloat16).reshape(rows, hidden)
                * 0.001
            )
            base_res = torch.randn((rows, hidden), dtype=torch.bfloat16)
            gamma = torch.ones((hidden,), dtype=torch.bfloat16)
            expected = partial + base_res

            # 1. Exact in-place: zero staging
            r_in = base_res.clone()
            _, r_out = push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
                comm, partial, r_in, gamma, 1e-6, cluster_size=5, two_shot=False
            )
            self.assertIs(r_out, r_in)
            self.assertEqual(staged_flags[-1], r_in.data_ptr())
            torch.testing.assert_close(r_out, expected)

            # 2. Disjoint residual_out: zero staging
            r_dis = torch.empty_like(base_res)
            _, r_out = push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
                comm,
                partial,
                base_res.clone(),
                gamma,
                1e-6,
                cluster_size=5,
                two_shot=False,
                residual_out=r_dis,
            )
            self.assertIs(r_out, r_dis)
            self.assertEqual(staged_flags[-1], r_dis.data_ptr())
            torch.testing.assert_close(r_out, expected)

            # 3. Forward shifted overlap: residual=buf[:-1], residual_out=buf[1:]
            buf_fwd = torch.empty((rows + 1, hidden), dtype=torch.bfloat16)
            buf_fwd[:-1].copy_(base_res)
            _, r_out = push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
                comm,
                partial,
                buf_fwd[:-1],
                gamma,
                1e-6,
                cluster_size=5,
                two_shot=False,
                residual_out=buf_fwd[1:],
            )
            self.assertEqual(r_out.data_ptr(), buf_fwd[1:].data_ptr())
            self.assertNotEqual(staged_flags[-1], buf_fwd[1:].data_ptr())
            torch.testing.assert_close(r_out, expected)

            # 4. Reverse shifted overlap: residual=buf[1:], residual_out=buf[:-1]
            buf_rev = torch.empty((rows + 1, hidden), dtype=torch.bfloat16)
            buf_rev[1:].copy_(base_res)
            _, r_out = push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
                comm,
                partial,
                buf_rev[1:],
                gamma,
                1e-6,
                cluster_size=5,
                two_shot=False,
                residual_out=buf_rev[:-1],
            )
            self.assertEqual(r_out.data_ptr(), buf_rev[:-1].data_ptr())
            self.assertNotEqual(staged_flags[-1], buf_rev[:-1].data_ptr())
            torch.testing.assert_close(r_out, expected)

            # 5. residual_out overlapping partial
            p_alias = partial.clone()
            _, r_out = push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
                comm,
                p_alias,
                base_res.clone(),
                gamma,
                1e-6,
                cluster_size=5,
                two_shot=False,
                residual_out=p_alias,
            )
            self.assertIs(r_out, p_alias)
            self.assertNotEqual(staged_flags[-1], p_alias.data_ptr())
            torch.testing.assert_close(r_out, expected)

            # 6. residual_out overlapping norm_weight
            shared = torch.empty((rows, hidden), dtype=torch.bfloat16)
            shared[0].copy_(gamma)
            _, r_out = push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
                comm,
                partial,
                base_res.clone(),
                shared[0],
                1e-6,
                cluster_size=5,
                two_shot=False,
                residual_out=shared,
            )
            self.assertIs(r_out, shared)
            self.assertNotEqual(staged_flags[-1], shared.data_ptr())
            torch.testing.assert_close(r_out, expected)

            # 7. Empty batch (num_tokens == 0) still validates two_shot vs world_size.
            with self.assertRaises(ValueError):
                push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
                    SimpleNamespace(world_size=2),
                    partial[:0],
                    base_res[:0],
                    gamma,
                    1e-6,
                    cluster_size=5,
                    two_shot=True,
                )

    def test_defers_to_cutedsl_ar_fusion_and_registers_kernel_op(self):
        """Explicit CuTe-DSL FlashInfer AR fusion must not be shadowed by push AR+FP8 fusion."""
        from sglang.kernels import KernelBackend, select_kernel
        from sglang.kernels.ops.communication.fused_all_reduce import push

        spec = select_kernel(
            "communication.push.all_reduce_residual_norm_fp8_group_quant_ue8m0",
            backend=KernelBackend.JIT,
        )
        self.assertIs(spec.load(), push.all_reduce_residual_norm_fp8_group_quant_ue8m0)

        norm, partial, residual, group, fb, fake_exec, fake_obs = self._make_setup(
            rows=8, hidden=5120, world_size=4
        )
        fake_exec.comm.flashinfer_allreduce_fusion_backend = "cutedsl"
        stage_called = []

        def _fake_cutedsl_stage(h, r, _fb):
            stage_called.append(h.shape)
            return ("cutedsl_q", "cutedsl_s"), r

        with (
            mock.patch.object(add_norm, "_is_sm100_supported", True),
            mock.patch.object(add_norm, "get_exec", return_value=fake_exec),
            mock.patch.object(
                add_norm, "flashinfer_ar_fusion_applies", return_value=False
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
                "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
                return_value=False,
            ),
            mock.patch(
                "sglang.kernels.ops.communication.fused_all_reduce.push.all_reduce_residual_norm_fp8_group_quant_ue8m0",
                side_effect=AssertionError("push AR+FP8 must defer to CuTe-DSL stage"),
            ),
            mock.patch.object(prepare, "_sum_group", return_value=group),
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
        ):
            out, _ = prepare._reduce_update_read(
                partial,
                residual,
                fb,
                norm,
                gathers_residual=False,
                fusions=(_fake_cutedsl_stage,),
                group=SumGroup.ATTN_TP,
                read=NormQuantReadout(fp8_input=Fp8Input.TUPLE),
                update=PLAIN_ADD,
                quant_format="fp8_ue8m0",
            )
        self.assertEqual(stage_called, [(8, 5120)])
        self.assertEqual(out, ("cutedsl_q", "cutedsl_s"))


if __name__ == "__main__":
    unittest.main()

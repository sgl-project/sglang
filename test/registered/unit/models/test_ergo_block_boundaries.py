# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Ergo block-boundary fusions (models/ergo.py): knob defaults and the fused
Triton boundary against the unfused kernels it replaces. The kernel checks run on
CUDA, or on CPU under TRITON_INTERPRET=1."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_RUN_TRITON = torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1"
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class TestErgoBoundaryKnobs(CustomTestCase):
    def test_defaults_off(self):
        self.assertFalse(envs.SGLANG_OPT_ERGO_FUSE_FFN_OUT_NORMS.get())
        self.assertFalse(envs.SGLANG_OPT_ERGO_AR_NORM_FUSION.get())
        self.assertEqual(envs.SGLANG_OPT_ERGO_AR_NORM_FUSION_MAX_TOKENS.get(), 16)
        self.assertEqual(envs.SGLANG_OPT_ERGO_AR_NORM_TWO_SHOT_MIN_ROWS_ATTN.get(), 0)
        self.assertFalse(envs.SGLANG_OPT_ERGO_AR_NORM_TRIGGER_AFTER_PUSH.get())
        self.assertFalse(envs.SGLANG_OPT_ERGO_AR_NORM_TWO_SHOT_TRIGGER_AFTER_PUSH.get())
        self.assertEqual(envs.SGLANG_OPT_ERGO_AR_NORM_CLUSTER_ATTN_FROM_ROWS.get(), "")
        self.assertFalse(envs.SGLANG_OPT_DFLASH_AR_NORM_FUSION.get())
        self.assertFalse(envs.SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE.get())
        self.assertFalse(envs.SGLANG_OPT_ERGO_PE_PUSH_BOUNDARY.get())
        self.assertFalse(envs.SGLANG_OPT_ERGO_PE_RAW_TAIL.get())


class TestDFlashArNormComm(CustomTestCase):
    def test_unfused_without_a_lease_or_outside_decode_sizes(self):
        from sglang.srt.models.dflash import DFlashDraftModel

        lease = SimpleNamespace(request=SimpleNamespace(push_slot_bytes=4 << 20))
        rows = lambda n, dt=torch.bfloat16: torch.empty(n, 8192, dtype=dt)
        comm = DFlashDraftModel._ar_norm_comm
        self.assertIsNone(comm(SimpleNamespace(_ar_norm_lease=None), rows(4)))
        with_lease = SimpleNamespace(_ar_norm_lease=lease)
        self.assertIsNone(comm(with_lease, rows(0)))
        self.assertIsNone(comm(with_lease, rows(65)))
        self.assertIsNone(comm(with_lease, rows(4, torch.float32)))


class TestErgoArNormCluster(CustomTestCase):
    def _cluster(self, spec, hidden, rows):
        from sglang.srt.models import ergo

        with envs.SGLANG_OPT_ERGO_AR_NORM_CLUSTER_ATTN_FROM_ROWS.override(spec):
            parsed = ergo._parse_ar_norm_cluster_from_rows()
        saved = ergo._AR_NORM_CLUSTER_ATTN_FROM_ROWS
        ergo._AR_NORM_CLUSTER_ATTN_FROM_ROWS = parsed
        ergo._ar_norm_cluster_for.cache_clear()
        try:
            return ergo._ar_norm_cluster(hidden, rows)
        finally:
            ergo._AR_NORM_CLUSTER_ATTN_FROM_ROWS = saved
            ergo._ar_norm_cluster_for.cache_clear()

    def test_automatic_without_the_knob(self):
        self.assertEqual(self._cluster("", 8192, 96), 8)
        self.assertEqual(self._cluster("", 8192, 1), 8)

    def test_from_rows(self):
        self.assertEqual(self._cluster("96:2", 8192, 95), 8)
        self.assertEqual(self._cluster("96:2", 8192, 96), 2)
        self.assertEqual(self._cluster("96:2", 8192, 128), 2)
        # 8192 / 8 / 1 = 1024 vectors: still one CTA of 1024 threads
        self.assertEqual(self._cluster("1:1", 8192, 4), 1)
        # 2048 / 8 / 8 = 32 threads: whole warps; 1024 / 8 / 8 = 16 is not
        self.assertEqual(self._cluster("1:8", 2048, 4), 8)
        self.assertEqual(self._cluster("1:8", 1024, 4), 1)

    def test_bad_spec(self):
        for spec in ("96", "96:3", "0:2", "a:b"):
            with envs.SGLANG_OPT_ERGO_AR_NORM_CLUSTER_ATTN_FROM_ROWS.override(spec):
                from sglang.srt.models import ergo

                with self.assertRaises(ValueError):
                    ergo._parse_ar_norm_cluster_from_rows()


def _mode(decode=False, verify=False):
    return SimpleNamespace(
        is_decode=lambda: decode,
        is_target_verify=lambda: verify,
        is_decode_or_idle=lambda: decode,
    )


def _fake_model(lease=True, split_ok=True):
    lease_ = SimpleNamespace(
        request=SimpleNamespace(push_slot_bytes=4 << 20),
        get_communicator=lambda: "comm",
    )
    return SimpleNamespace(
        ar_norm_lease=lease_ if lease else None,
        shared_split_ok=split_ok,
        config=SimpleNamespace(hidden_size=8192),
    )


class TestErgoArNormComm(CustomTestCase):
    def _comm(self, rows, lease=True, on=True, **mode):
        from sglang.srt.models import ergo

        fb = SimpleNamespace(forward_mode=_mode(**mode))
        with mock.patch.object(ergo, "_AR_NORM_FUSION", on):
            return ergo.ErgoModel._ar_norm_comm(_fake_model(lease), fb, rows)

    def test_decode_and_verify_up_to_the_row_cap(self):
        self.assertEqual(self._comm(1, decode=True), "comm")
        self.assertEqual(self._comm(16, verify=True), "comm")
        self.assertIsNone(self._comm(17, verify=True))  # default cap 16
        self.assertIsNone(self._comm(0, decode=True))

    def test_not_in_extend_without_a_lease_or_knob(self):
        self.assertIsNone(self._comm(4))
        self.assertIsNone(self._comm(4, lease=False, decode=True))
        # The lease alone (SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE) does not fuse.
        self.assertIsNone(self._comm(4, on=False, decode=True))


class TestErgoSharedSplitComm(CustomTestCase):
    def _comm(self, rows, lease=True, split_ok=True, on=True, **mode):
        from sglang.srt.models import ergo

        fb = SimpleNamespace(forward_mode=_mode(**mode))
        model = _fake_model(lease, split_ok)
        with mock.patch.object(ergo, "_SHARED_AR_SPLIT", on):
            return ergo.ErgoModel._shared_split_comm(model, fb, rows)

    def test_decode_and_verify_up_to_the_row_cap(self):
        self.assertEqual(self._comm(1, decode=True), "comm")
        self.assertEqual(self._comm(160, verify=True), "comm")
        self.assertIsNone(self._comm(161, verify=True))
        self.assertIsNone(self._comm(0, decode=True))

    def test_off_outside_decode_or_without_the_lease_or_free_sms(self):
        self.assertIsNone(self._comm(4))
        self.assertIsNone(self._comm(4, on=False, decode=True))
        self.assertIsNone(self._comm(4, lease=False, decode=True))
        self.assertIsNone(self._comm(4, split_ok=False, decode=True))


class TestErgoPersistentPartials(CustomTestCase):
    """`forward_partials` on the persistent experts kernel's rows: None (the kernel
    all-reduces them itself) unless SGLANG_OPT_ERGO_PE_PUSH_BOUNDARY."""

    def _partials(self, rows, push_boundary, persistent=True):
        from sglang.srt.models import ergo

        ff = SimpleNamespace(
            allreduce_ep=True,
            shard_shared_expert=True,
            _use_persistent_experts=lambda x, fb: persistent,
            _persistent_experts_partials=lambda x: ("shared", "routed"),
        )
        fb = SimpleNamespace(forward_mode=_mode(decode=True))
        x = torch.empty(rows, 8192, dtype=torch.bfloat16)
        with mock.patch.object(ergo, "_PE_PUSH_BOUNDARY", push_boundary):
            return ergo.ErgoMoEFeedForward.forward_partials(ff, x, fb)

    def test_persistent_rows_only_with_the_push_boundary(self):
        self.assertIsNone(self._partials(4, push_boundary=False))
        self.assertEqual(self._partials(4, push_boundary=True), ("shared", "routed"))
        self.assertIsNone(self._partials(0, push_boundary=True))


class TestErgoArNormMoeBoundaryRawTail(CustomTestCase):
    """`_ar_norm_moe_boundary`: a routed partial goes to the MoE push boundary, the
    persistent experts' raw outputs (SGLANG_OPT_ERGO_PE_RAW_TAIL) to its raw-tail
    variant, both 1-shot with the same norms."""

    def _boundary(self, routed):
        from sglang.kernels.ops.communication.fused_all_reduce import push
        from sglang.srt.models import ergo

        w = lambda: torch.ones(8192)
        norm = SimpleNamespace(weight=w(), eps=1e-5)
        blend = SimpleNamespace(branch_coefficient=w(), residual_coefficient=w())
        ff = SimpleNamespace(shared_expert_output_norm=SimpleNamespace(scale=w()))
        block = SimpleNamespace(
            post_ffn_norm=norm, post_ffn_residual=blend, feed_forward=ff
        )
        shared, res = torch.zeros(2, 8192, dtype=torch.bfloat16), torch.zeros(2, 8192)
        calls = []
        fake = lambda name: lambda *a, **k: calls.append((name, a, k)) or name
        with (
            mock.patch.object(
                push, "ergo_moe_out_all_reduce_norm_residual_norm", fake("partial")
            ),
            mock.patch.object(
                push, "ergo_pe_raw_moe_out_all_reduce_norm_residual_norm", fake("raw")
            ),
            mock.patch.object(ergo, "_ar_norm_cluster", lambda h: 8),
        ):
            out = ergo.ErgoBlock._ar_norm_moe_boundary(
                block, "comm", shared, routed, res, norm
            )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][2]["cluster_size"], 8)
        passed = calls[0][1][2]
        if isinstance(routed, dict):
            self.assertIs(passed, routed)
        else:
            self.assertTrue(passed.is_contiguous())
            self.assertTrue(torch.equal(passed, routed))
        return out

    def test_partial_and_raw_outputs(self):
        # a non-contiguous partial: the boundary passes a contiguous copy
        routed = torch.zeros(8192, 2, dtype=torch.bfloat16).t()
        self.assertEqual(self._boundary(routed), "partial")
        self.assertEqual(self._boundary({"y": None, "meta": None}), "raw")


@unittest.skipUnless(_RUN_TRITON, "needs CUDA or TRITON_INTERPRET=1")
class TestErgoMoeOutNormResidualNorm(CustomTestCase):
    def test_matches_the_unfused_kernels(self):
        from sglang.kernels.ops.layernorm.ergo_norm_residual import (
            ergo_moe_out_norm_residual_norm,
            ergo_norm_residual_norm,
        )
        from sglang.kernels.ops.layernorm.fused_rmsnorm import fused_rmsnorm

        g = torch.Generator().manual_seed(0)
        rows, h, eps = 3, 512, 1e-5

        def rnd(*shape, dtype=torch.float32, scale=1.0):
            t = torch.randn(*shape, generator=g) * scale
            return t.to(dtype).to(_DEVICE)

        shared = rnd(rows, h, dtype=torch.bfloat16)
        routed = rnd(rows, h, dtype=torch.bfloat16, scale=0.5)
        residual = rnd(rows, h, scale=4.0)
        sw, bw, nw = (1.0 + 0.1 * rnd(h) for _ in range(3))
        bc, rc = torch.sigmoid(rnd(h)), torch.sigmoid(rnd(h))

        # The unfused path: ErgoMoEFeedForward.moe_output, then _blend.
        sh_n = fused_rmsnorm(shared.clone(), sw, eps, inplace=True)
        ffn_out = (routed.float() + sh_n.float()).to(torch.bfloat16)
        ref = ergo_norm_residual_norm(ffn_out, residual, bw, bc, rc, nw, eps=eps)
        out = ergo_moe_out_norm_residual_norm(
            shared,
            routed,
            residual,
            shared_norm_weight=sw,
            branch_norm_weight=bw,
            branch_coefficient=bc,
            residual_coefficient=rc,
            next_norm_weight=nw,
            eps=eps,
        )
        self.assertEqual(out[0].dtype, torch.float32)
        self.assertEqual(out[1].dtype, torch.bfloat16)
        if torch.cuda.is_available():
            self.assertTrue(torch.equal(out[0], ref[0]))
            self.assertTrue(torch.equal(out[1], ref[1]))
        else:
            # The interpreter truncates fp32 -> bf16 where the GPU and torch round to
            # nearest even, so only the arithmetic is checked here, not the bits.
            torch.testing.assert_close(out[0], ref[0], rtol=0.02, atol=0.05)
            torch.testing.assert_close(out[1], ref[1], rtol=0.02, atol=0.05)


if __name__ == "__main__":
    unittest.main()

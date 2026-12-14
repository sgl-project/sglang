# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Unit tests for the FP32-accumulation reduction policy.

SGLANG_REDUCTION_FP32_STRICT: every BF16/FP16 sum handed to NCCL runs NVLS
(.acc::f32) or reduces an FP32 copy, else raises. The CPU tests cover the
decision logic, NCCL_ALGO parsing and the upcast numerics; the CUDA tests check
that pynccl and torch.distributed hand NCCL an FP32 tensor.
"""

import os
import types
import unittest
from unittest.mock import patch

import torch

from sglang.srt.distributed import reduction_policy as rp
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_ENV_KEYS = (
    "SGLANG_REDUCTION_CHUNKED_CUSTOM_AR",
    "SGLANG_REDUCTION_CHUNKED_CUSTOM_AR_GRAPH",
    "SGLANG_REDUCTION_FP32_STRICT",
    "SGLANG_REDUCTION_NCCL_FP32_UPCAST",
    "SGLANG_REDUCTION_TRACE",
    "NCCL_NVLS_ENABLE",
    "NCCL_ALGO",
)


def _fake_cuda(dtype, shape=(4, 8)):
    return types.SimpleNamespace(is_cuda=True, dtype=dtype, shape=shape)


class _EnvCase(CustomTestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in _ENV_KEYS}
        for k in _ENV_KEYS:
            os.environ.pop(k, None)
        rp.reset_cache()

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        rp.reset_cache()

    def set_env(self, **kw):
        for k, v in kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        rp.reset_cache()


class TestNcclAlgoParse(_EnvCase):
    def test_unset_is_free_choice(self):
        self.assertEqual(rp.parse_nccl_algo(None)["allreduce"], None)
        self.assertEqual(rp.parse_nccl_algo("")["reducescatter"], None)

    def test_global_list(self):
        parsed = rp.parse_nccl_algo("NVLS")
        self.assertEqual(parsed["allreduce"], frozenset({"nvls"}))
        self.assertEqual(parsed["reducescatter"], frozenset({"nvls"}))

    def test_per_function_lists(self):
        parsed = rp.parse_nccl_algo("ring;allreduce:nvls;ReduceScatter:NVLS")
        self.assertEqual(parsed["allreduce"], frozenset({"nvls"}))
        self.assertEqual(parsed["reducescatter"], frozenset({"nvls"}))
        self.assertEqual(parsed["reduce"], frozenset({"ring"}))

    def test_exclusion_is_free_choice(self):
        self.assertIsNone(rp.parse_nccl_algo("^ring")["allreduce"])

    def test_nvls_forced(self):
        env = {
            "NCCL_NVLS_ENABLE": "1",
            "NCCL_ALGO": "allreduce:nvls;reducescatter:nvls",
        }
        self.assertTrue(rp.nvls_forced("allreduce", env))
        self.assertTrue(rp.nvls_forced("reducescatter", env))
        self.assertFalse(rp.nvls_forced("reduce", env))  # NCCL has no NVLS Reduce
        self.assertFalse(rp.nvls_forced("allreduce", {"NCCL_ALGO": "nvls"}))
        self.assertFalse(
            rp.nvls_forced("allreduce", {"NCCL_NVLS_ENABLE": "0", "NCCL_ALGO": "nvls"})
        )
        self.assertFalse(
            rp.nvls_forced(
                "allreduce", {"NCCL_NVLS_ENABLE": "1", "NCCL_ALGO": "nvls,ring"}
            )
        )
        self.assertFalse(
            rp.nvls_forced(
                "allreduce", {"NCCL_NVLS_ENABLE": "1", "NCCL_ALGO": "nvlstree"}
            )
        )
        self.assertFalse(
            rp.nvls_forced(
                "reducescatter",
                {"NCCL_NVLS_ENABLE": "1", "NCCL_ALGO": "allreduce:nvls"},
            )
        )


class TestDecision(_EnvCase):
    def test_default_upcasts_half_sums(self):
        for dtype in (torch.bfloat16, torch.float16):
            for func in rp.NCCL_FUNCS:
                self.assertEqual(
                    rp.nccl_action(
                        "pynccl",
                        func,
                        _fake_cuda(dtype),
                        torch.distributed.ReduceOp.SUM,
                    ),
                    rp.UPCAST,
                )

    def test_fp32_and_non_sum_pass(self):
        self.assertEqual(
            rp.nccl_action(
                "pynccl",
                "allreduce",
                _fake_cuda(torch.float32),
                torch.distributed.ReduceOp.SUM,
            ),
            rp.PASS,
        )
        self.assertEqual(
            rp.nccl_action(
                "pynccl",
                "allreduce",
                _fake_cuda(torch.bfloat16),
                torch.distributed.ReduceOp.MAX,
            ),
            rp.PASS,
        )
        cpu = types.SimpleNamespace(is_cuda=False, dtype=torch.bfloat16, shape=(2,))
        self.assertEqual(
            rp.nccl_action("torch.distributed", "allreduce", cpu, "SUM"), rp.PASS
        )

    def test_nvls_forced_passes_bf16(self):
        self.set_env(
            NCCL_NVLS_ENABLE="1", NCCL_ALGO="allreduce:nvls;reducescatter:nvls"
        )
        bf16 = _fake_cuda(torch.bfloat16)
        self.assertEqual(rp.nccl_action("pynccl", "allreduce", bf16, "SUM"), rp.PASS)
        self.assertEqual(
            rp.nccl_action("pynccl", "reducescatter", bf16, "SUM"), rp.PASS
        )
        # ncclReduce (reduce_scatter with sizes) has no NVLS: still upcast.
        self.assertEqual(rp.nccl_action("pynccl", "reduce", bf16, "SUM"), rp.UPCAST)

    def test_strict_without_upcast_raises(self):
        self.set_env(SGLANG_REDUCTION_NCCL_FP32_UPCAST="0")
        with self.assertRaises(rp.ReductionPolicyError):
            rp.nccl_action("pynccl", "allreduce", _fake_cuda(torch.bfloat16), "SUM")
        self.set_env(NCCL_NVLS_ENABLE="1", NCCL_ALGO="nvls")
        self.assertEqual(
            rp.nccl_action("pynccl", "allreduce", _fake_cuda(torch.bfloat16), "SUM"),
            rp.PASS,
        )

    def test_strict_off_is_legacy(self):
        self.set_env(SGLANG_REDUCTION_FP32_STRICT="0")
        self.assertEqual(
            rp.nccl_action("pynccl", "allreduce", _fake_cuda(torch.bfloat16), "SUM"),
            rp.LEGACY,
        )

    def test_describe(self):
        line = rp.describe()
        self.assertTrue(
            line.startswith("reduction policy: FP32 accumulation everywhere (paths:")
        )
        self.assertIn("allreduce=FP32 upcast", line)
        self.set_env(
            NCCL_NVLS_ENABLE="1", NCCL_ALGO="allreduce:nvls;reducescatter:nvls"
        )
        line = rp.describe()
        self.assertIn("allreduce=NVLS .acc::f32", line)
        self.assertIn("reduce=FP32 upcast", line)
        self.set_env(SGLANG_REDUCTION_FP32_STRICT="0")
        self.assertIn("NOT ENFORCED", rp.describe())

    def test_trace_counts(self):
        self.set_env(SGLANG_REDUCTION_TRACE="1")
        before = sum(rp.trace_snapshot().values())
        rp.nccl_action(
            "pynccl", "allreduce", _fake_cuda(torch.bfloat16, (1500, 8192)), "SUM"
        )
        snap = rp.trace_snapshot()
        self.assertEqual(sum(snap.values()), before + 1)
        self.assertIn(("pynccl:allreduce:upcast", "bfloat16", "1025-2048"), snap)


class TestUpcastNumerics(_EnvCase):
    """A BF16 ring rounds after every hop; the FP32 copy rounds once."""

    def test_fp32_accumulation_rounds_once(self):
        g = torch.Generator().manual_seed(0)
        parts = [
            (torch.randn(1 << 14, generator=g) * (10 ** (i % 3))).to(torch.bfloat16)
            for i in range(4)
        ]
        exact = torch.stack([p.double() for p in parts]).sum(0).to(torch.bfloat16)
        once = torch.stack([p.float() for p in parts]).sum(0).to(torch.bfloat16)
        ring = parts[0].clone()
        for p in parts[1:]:
            ring = ring + p  # BF16 add per hop, as NCCL's __hadd2

        out = torch.empty(1, parts[0].numel(), dtype=torch.bfloat16)
        rp.upcast_outplace(
            torch.stack(parts),
            out,
            lambda i32, o32: o32.copy_(i32.sum(0, keepdim=True)),
        )
        self.assertEqual(int((out[0] != once).sum()), 0)

        work = parts[0].clone()

        def reduce_fp32(t):
            t.copy_(torch.stack([p.float() for p in parts]).sum(0))

        rp.upcast_inplace(work, reduce_fp32)
        self.assertEqual(int((work != once).sum()), 0)
        # FP32 accumulation is (nearly) exact; the BF16 ring is not.
        self.assertLess(int((once != exact).sum()), int((ring != exact).sum()))
        self.assertGreater(int((ring != exact).sum()), 0)


class TestChunkedCustomAllReduce(_EnvCase):
    """All-reduces above the custom-AR cap run custom AR v2 chunk by chunk."""

    def _coordinator(self, cap_bytes):
        from sglang.srt.distributed.parallel_state import GroupCoordinator

        calls = []

        class FakeCA:
            disabled = False
            zero_copy = False

            def _zero_copy_inputs(self):
                return self.zero_copy

            def should_custom_ar(self, t):
                return t.numel() * t.element_size() <= cap_bytes

            def custom_all_reduce(self, t):
                calls.append(t.shape[0])
                return t * 4  # four ranks holding the same rows

        coord = GroupCoordinator.__new__(GroupCoordinator)
        coord.ca_comm = FakeCA()
        return coord, calls

    def test_chunks_at_the_cap(self):
        coord, calls = self._coordinator(
            cap_bytes=1024 * 64 * 2
        )  # 1024 rows of 64 bf16
        x = torch.randn(2500, 64).to(torch.bfloat16)
        # Eager (not capturing); patched so the test needs no CUDA device.
        no_capture = patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        )
        no_capture.start()
        self.addCleanup(no_capture.stop)
        out = coord._maybe_chunked_custom_all_reduce(x)
        self.assertEqual(calls, [1024, 1024, 452])
        self.assertTrue(torch.equal(out, x * 4))
        # fits whole: not chunked (the regular custom AR path takes it)
        self.assertIsNone(coord._maybe_chunked_custom_all_reduce(x[:1000]))
        # fp32 and STRICT=0 keep their earlier path
        self.assertIsNone(coord._maybe_chunked_custom_all_reduce(x.float()))
        self.set_env(SGLANG_REDUCTION_FP32_STRICT="0")
        self.assertIsNone(coord._maybe_chunked_custom_all_reduce(x))
        self.set_env(
            SGLANG_REDUCTION_FP32_STRICT="1", SGLANG_REDUCTION_CHUNKED_CUSTOM_AR="0"
        )
        self.assertIsNone(coord._maybe_chunked_custom_all_reduce(x))

    def test_chunks_in_graph_capture_only_without_zero_copy(self):
        import sglang.srt.distributed.parallel_state as ps

        coord, calls = self._coordinator(cap_bytes=1024 * 64 * 2)
        x = torch.randn(1120, 64).to(torch.bfloat16)  # MRR 160 x 7 verify rows
        with (
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            patch.object(ps, "is_in_tc_piecewise_cuda_graph", return_value=False),
        ):
            # multi-node group (graph inputs staged through the pull buffer): chunked
            out = coord._maybe_chunked_custom_all_reduce(x)
            self.assertEqual(calls, [1024, 96])
            self.assertTrue(torch.equal(out, x * 4))
            # single-node zero-copy graph inputs: keep the FP32-copy path
            coord.ca_comm.zero_copy = True
            self.assertIsNone(coord._maybe_chunked_custom_all_reduce(x))
            coord.ca_comm.zero_copy = False
            # knob off = FP32-copy behaviour inside graphs
            self.set_env(SGLANG_REDUCTION_CHUNKED_CUSTOM_AR_GRAPH="0")
            self.assertIsNone(coord._maybe_chunked_custom_all_reduce(x))
            self.set_env(SGLANG_REDUCTION_CHUNKED_CUSTOM_AR_GRAPH="1")
        with (
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            patch.object(ps, "is_in_tc_piecewise_cuda_graph", return_value=True),
        ):
            self.assertIsNone(coord._maybe_chunked_custom_all_reduce(x))
        rp.reset_cache()
        self.assertIn("(also in multi-node CUDA graphs)", rp.describe())


@unittest.skipUnless(torch.cuda.is_available(), "CUDA")
class TestCudaPaths(_EnvCase):
    def test_pynccl_hands_nccl_fp32(self):
        from sglang.srt.distributed.device_communicators.pynccl import (
            PyNcclCommunicator,
        )

        seen = []

        class FakeNccl:
            def ncclAllReduce(self, send, recv, count, dtype, op, comm, stream):
                seen.append(("allreduce", dtype))

            def ncclReduceScatter(self, send, recv, count, dtype, op, comm, stream):
                seen.append(("reducescatter", dtype))

            def ncclReduce(self, send, recv, count, dtype, op, root, comm, stream):
                seen.append(("reduce", dtype))

            def ncclGroupStart(self):
                pass

            def ncclGroupEnd(self):
                pass

        comm = PyNcclCommunicator.__new__(PyNcclCommunicator)
        comm.disabled = False
        comm.available = True
        comm.device = torch.device("cuda", torch.cuda.current_device())
        comm.nccl = FakeNccl()
        comm.comm = None
        x = torch.ones(8, 16, dtype=torch.bfloat16, device=comm.device)
        comm.all_reduce(x)
        comm.outplace_all_reduce(x)
        comm.reduce_scatter(
            torch.empty(2, 16, dtype=torch.bfloat16, device=comm.device), x
        )
        comm.reduce_scatter(
            torch.empty(2, 16, dtype=torch.bfloat16, device=comm.device),
            x,
            sizes=[2, 2, 2, 2],
        )
        from sglang.srt.distributed.device_communicators.pynccl_wrapper import (
            ncclDataTypeEnum,
        )

        fp32 = ncclDataTypeEnum.from_torch(torch.float32)
        self.assertTrue(seen)
        self.assertTrue(all(d == fp32 for _, d in seen), seen)
        # STRICT off: BF16 reaches NCCL (earlier behaviour).
        self.set_env(SGLANG_REDUCTION_FP32_STRICT="0")
        seen.clear()
        comm.all_reduce(x)
        self.assertEqual(
            seen, [("allreduce", ncclDataTypeEnum.from_torch(torch.bfloat16))]
        )

    def test_torch_distributed_wrapper_upcasts(self):
        seen = []

        def fake_all_reduce(tensor, op=None, group=None, async_op=False):
            seen.append(tensor.dtype)
            tensor.mul_(2)

        wrapped = rp._wrap_all_reduce(fake_all_reduce)
        x = torch.full((4,), 1.5, dtype=torch.bfloat16, device="cuda")
        wrapped(x)
        self.assertEqual(seen, [torch.float32])
        self.assertEqual(x.dtype, torch.bfloat16)
        self.assertTrue(torch.all(x == 3.0))

        def fake_rs(output, input, op=None, group=None, async_op=False):
            seen.append(input.dtype)
            output.copy_(input[: output.shape[0]])

        wrapped_rs = rp._wrap_reduce_scatter_tensor(fake_rs)
        out = torch.empty(2, dtype=torch.bfloat16, device="cuda")
        wrapped_rs(out, torch.arange(4, dtype=torch.bfloat16, device="cuda"))
        self.assertEqual(seen[-1], torch.float32)
        self.assertEqual(out.tolist(), [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()

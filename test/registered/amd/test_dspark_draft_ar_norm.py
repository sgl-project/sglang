"""gfx950 TP4 DSpark MiniMax draft with SGLANG_OPT_DSPARK_MINIMAX_DRAFT_AR_NORM: the fused draft boundaries against the unfused draft.

Four GPUs, TP4, one process per rank on AITER's custom all-reduce; skipped off gfx950 or with fewer than four GPUs.
At 8, 17, 63, 112 and 128 rows (one-shot up to 16 rows, two-shot above, as the default limits pick), through the
fusion's own entry points with their eligibility checks (the runtime-context reads they make are stubbed to the
draft's decode configuration):
* draft input norm: AllReduceNormQuantFusion's attention-input boundary on a rank-local partial sum (the previous
  layer's MLP output) and the residual, with the quant format qkv_proj's weight asks for, against what the unfused
  draft runs (the all-reduce, then gemma_add_rmsnorm_fp8 for qkv_proj), with the exact rank-order sum and with AITER's
  all-reduce: residual bit for bit, fp8 codes within one code, per-token scales within one bf16 step (2^-7 relative:
  the scale is the row's amax, and the amax element may be a norm value one ulp away).
* final norm: _final_norm (AllReduceNormFinalRead's fusion) on an UnreducedOutput against the all-reduce followed by
  the draft's final GemmaRMSNorm forward: residual bit for bit, bf16 norm within one ulp.
A negative control (one rank's partial changed) must change the result.
"""

import queue as queue_module
import time
import types
import unittest
from unittest import mock

import torch
import torch.multiprocessing as mp

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# backend-specific: the kernel is gfx950 HIP IPC; the suite's MI35x box supplies 4 GPUs
register_amd_ci(est_time=300, suite="base-c-test-large-8-gpu-amd-mi35x")

TP, HIDDEN, EPS = 4, 6144, 1e-6
ROWS = (8, 17, 63, 112, 128)


def _code_order(t):
    u = t.view(torch.uint8).to(torch.int32)
    mag = u & 0x7F
    return torch.where(u >= 128, -mag, mag)


def _bf16_ulps(a, b):
    def order(t):
        u = t.view(torch.int16).to(torch.int32)
        return torch.where(u < 0, -(u & 0x7FFF), u)

    return int((order(a) - order(b)).abs().max())


def _exact_sum(group, x):
    """The four ranks' x summed in rank order in fp32, rounded once to bf16."""
    gathered = group.all_gather(x, dim=0).view(TP, *x.shape).float()
    acc = gathered[0]
    for r in range(1, TP):
        acc = acc + gathered[r]
    return acc.bfloat16()


def _decode_batch():
    mode = types.SimpleNamespace(is_decode=lambda: True, is_target_verify=lambda: False)
    return types.SimpleNamespace(forward_mode=mode, can_run_tbo=False)


def _draft_context(m):
    """The runtime-context reads of the eligibility check, as in the draft's TP4 decode."""
    exec_ctx = types.SimpleNamespace(
        deterministic=types.SimpleNamespace(enable_deterministic_inference=False),
        comm=types.SimpleNamespace(enable_quant_communications=False),
    )
    return (
        mock.patch.object(m, "get_exec", return_value=exec_ctx),
        mock.patch.object(
            m, "get_forward", return_value=types.SimpleNamespace(sp_active=False)
        ),
        mock.patch.object(
            m,
            "get_attn_tp_context",
            return_value=types.SimpleNamespace(input_scattered=False),
        ),
        mock.patch.object(m, "is_in_breakable_cuda_graph", return_value=False),
        mock.patch.object(m, "is_batch_invariant_mode_enabled", return_value=False),
    )


def _quant_diffs(got, ref):
    (q, s), r = got
    (qr, sr), rr = ref
    return {
        "res_equal": bool(torch.equal(r, rr)),
        "q_maxdiff": int((_code_order(q) - _code_order(qr)).abs().max()),
        "scale_rel": float(((s - sr).abs() / sr.abs().clamp_min(1e-30)).max()),
    }


def _worker(rank, init_method, queue):
    try:
        torch.cuda.set_device(rank)
        from contextlib import ExitStack

        from aiter.dist.communication_op import tensor_model_parallel_all_reduce
        from aiter.dist.parallel_state import (
            ensure_model_parallel_initialized,
            get_tp_group,
            init_distributed_environment,
            set_custom_all_reduce,
        )

        set_custom_all_reduce(True)
        init_distributed_environment(
            world_size=TP, rank=rank, distributed_init_method=init_method
        )
        ensure_model_parallel_initialized(TP, 1)
        group = get_tp_group()
        ca = group.device_communicator.ca_comm

        from sglang.kernels.ops.communication.all_reduce_norm_quant_lamport_hip import (
            lamport_state,
        )
        from sglang.kernels.ops.layernorm.minimax_m3_rmsnorm import (
            gemma_add_rmsnorm_fp8,
        )
        from sglang.srt.layers.layer_boundary import UnreducedOutput
        from sglang.srt.layers.layer_boundary.fusions import all_reduce_norm_quant as m
        from sglang.srt.layers.layernorm import GemmaRMSNorm
        from sglang.srt.layers.quantization.fp8_utils import fp8_input_quant_format

        lamport_state(ca)  # what init_lamport_states builds at layer construction
        gen = torch.Generator(device="cuda").manual_seed(11)
        norm = GemmaRMSNorm(HIDDEN, eps=EPS).cuda()
        norm.weight.data = (
            0.1 * torch.randn(HIDDEN, generator=gen, device="cuda")
        ).bfloat16()
        norm.refresh_gemma_weight()
        weight = norm.weight.data
        # qkv_proj's weight with the rowwise copy: its GEMM reads per-token fp8 up to 128 rows
        qkv_weight = torch.empty(1, device="cuda")
        qkv_weight._ptpc_weight = qkv_weight
        fusion = m.AllReduceNormQuantFusion.__new__(m.AllReduceNormQuantFusion)
        fusion.attn_quant_format_for = lambda rows: fp8_input_quant_format(
            qkv_weight, rows
        )
        fusion.ffn_quant_format_for = lambda rows: ""
        plan = types.SimpleNamespace(
            norm=norm,
            fused_input_rows=lambda fb: types.SimpleNamespace(sharded=frozenset()),
        )
        tp_group = types.SimpleNamespace(ca_comm=ca)
        fb = _decode_batch()
        out = {"input": [], "final": []}

        def inputs(rows, seed):
            g = torch.Generator(device="cuda").manual_seed(seed)
            xs = [
                torch.randn(
                    (rows, HIDDEN), dtype=torch.bfloat16, device="cuda", generator=g
                )
                for _ in range(TP)
            ]
            res = torch.randn(
                (rows, HIDDEN), dtype=torch.bfloat16, device="cuda", generator=g
            )
            return xs[rank].clone(), res

        with ExitStack() as stack:
            for p in _draft_context(m):
                stack.enter_context(p)
            for i, rows in enumerate(ROWS):
                # draft input norm (keep_bf16=False: qkv_proj reads only the fp8)
                x, res = inputs(rows, 300 + i)
                owed = UnreducedOutput(partial=x, group=tp_group)
                got = fusion._attn_input(plan, owed, res, fb, None)
                exact = gemma_add_rmsnorm_fp8(_exact_sum(group, x), res, weight, EPS)
                aiter = gemma_add_rmsnorm_fp8(
                    tensor_model_parallel_all_reduce(x), res, weight, EPS
                )
                x2 = x.clone()
                if rank == 1:
                    x2 += 1.0
                control = fusion._attn_input(
                    plan, UnreducedOutput(partial=x2, group=tp_group), res, fb, None
                )
                torch.cuda.synchronize()
                case = {"rows": rows, "fused": got is not None}
                if got is not None:
                    case["vs_exact"] = _quant_diffs(got, exact)
                    case["vs_aiter"] = _quant_diffs(got, aiter)
                    case["control_differs"] = control is not None and not torch.equal(
                        control[1], exact[1]
                    )
                out["input"].append(case)

                # final norm (the bf16 norm feeds the draft's logits)
                x, res = inputs(rows, 700 + i)
                got = m._final_norm(
                    UnreducedOutput(partial=x, group=tp_group), res, fb, norm
                )
                ref_norm, ref_res = norm.forward(
                    _exact_sum(group, x).clone(), res.clone()
                )
                aiter_norm, aiter_res = norm.forward(
                    tensor_model_parallel_all_reduce(x).clone(), res.clone()
                )
                torch.cuda.synchronize()
                case = {"rows": rows, "fused": got is not None}
                if got is not None:
                    normed, residual_out = got
                    case.update(
                        res_equal=bool(torch.equal(residual_out, ref_res)),
                        norm_ulps=_bf16_ulps(normed, ref_norm),
                        vs_aiter_res_equal=bool(torch.equal(residual_out, aiter_res)),
                        vs_aiter_norm_ulps=_bf16_ulps(normed, aiter_norm),
                    )
                out["final"].append(case)
        group.barrier()
        queue.put((rank, out, None))
    except Exception:  # noqa: BLE001
        import traceback

        queue.put((rank, None, traceback.format_exc()))


@unittest.skipUnless(is_gfx95_supported(), "gfx950 (MI35x) only")
@unittest.skipUnless(torch.cuda.device_count() >= TP, "needs 4 GPUs")
class TestDraftArNormTp4(CustomTestCase):
    def test_fused_draft_boundaries_match_unfused(self):
        from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        init_method = get_distributed_init_method(get_ip(), get_open_port())
        procs = [
            ctx.Process(target=_worker, args=(r, init_method, queue)) for r in range(TP)
        ]
        for p in procs:
            p.start()
        results = {}
        deadline = time.monotonic() + 900
        try:
            while len(results) < TP:
                try:
                    rank, out, err = queue.get(
                        timeout=max(1.0, deadline - time.monotonic())
                    )
                except queue_module.Empty:
                    break
                results[rank] = (out, err)
        finally:
            for p in procs:
                p.join(timeout=60)
                # a rank stuck polling its inbox would keep its GPU busy
                if p.is_alive():
                    p.kill()
        if len(results) < TP:
            errors = [f"rank {r}: {e}" for r, (_, e) in sorted(results.items()) if e]
            raise AssertionError(
                f"ranks {sorted(results)} reported within 900 s, the others hung"
                + "".join("\n" + e for e in errors)
            )
        for rank, (out, err) in results.items():
            self.assertIsNone(err, f"rank {rank}: {err}")
            self.assertEqual(len(out["input"]), len(ROWS))
            self.assertEqual(len(out["final"]), len(ROWS))
            for c in out["input"]:
                with self.subTest(rank=rank, boundary="input norm", rows=c["rows"]):
                    self.assertTrue(c["fused"], "the fusion declined")
                    for ref in ("vs_exact", "vs_aiter"):
                        self.assertTrue(c[ref]["res_equal"], ref)
                        self.assertLessEqual(c[ref]["q_maxdiff"], 1, ref)
                        self.assertLessEqual(c[ref]["scale_rel"], 2.0**-7, ref)
                    self.assertTrue(c["control_differs"])
            for c in out["final"]:
                with self.subTest(rank=rank, boundary="final norm", rows=c["rows"]):
                    self.assertTrue(c["fused"], "the fusion declined")
                    self.assertTrue(c["res_equal"])
                    self.assertLessEqual(c["norm_ulps"], 1)
                    self.assertTrue(c["vs_aiter_res_equal"])
                    self.assertLessEqual(c["vs_aiter_norm_ulps"], 1)


if __name__ == "__main__":
    unittest.main()

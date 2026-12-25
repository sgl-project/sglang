import os
import types
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.gemm import mla_v_bmm_gfx942 as V
from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
from sglang.srt.models.deepseek_common.attention_forward_methods import (
    forward_mla_rocm,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd")

MS = (1, 2, 4, 8, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64)
FP8 = torch.float8_e4m3fnuz


def _w(seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    wf = torch.randn(16, 128, 512, device="cuda", generator=g) * 0.02
    s = (wf.abs().max() / torch.finfo(FP8).max).float()
    return (wf / s).to(FP8).transpose(1, 2), s.reshape(())


def _x(m, kind, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, 16, 512, device="cuda", generator=g)
    if kind == "range":
        e = torch.randint(-10, 11, (m, 16, 1), device="cuda", generator=g).float()
        x = x * torch.exp2(e)
    return x.bfloat16()


def _ref(x, w, s):
    out = torch.empty(x.shape[0], 16, 128, dtype=torch.bfloat16, device="cuda")
    torch.bmm(x.transpose(0, 1), w.to(torch.bfloat16) * s, out=out.transpose(0, 1))
    return out


@unittest.skipUnless(
    torch.version.hip
    and torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx942"),
    "gfx942 (MI300X / MI325X) only",
)
class TestMlaVBmmGfx942(CustomTestCase):
    def test_bit_identical_to_bmm(self):
        for seed in (0, 1):
            w, s = _w(seed)
            for m in MS:
                for kind in ("randn", "range"):
                    x = _x(m, kind, seed * 1000 + m)
                    out = torch.full(
                        (m, 16, 128), float("nan"), device="cuda"
                    ).bfloat16()
                    self.assertTrue(V.try_mla_v_bmm(x, w, s, out), m)
                    self.assertTrue(torch.equal(out, _ref(x, w, s)), f"{m=} {kind}")

    def test_graph_on_side_stream(self):
        w, s = _w(1)
        stream = torch.cuda.Stream()
        for m in (1, 64):
            x = _x(m, "randn", 7)
            out = torch.zeros(m, 16, 128, dtype=torch.bfloat16, device="cuda")
            graph = torch.cuda.CUDAGraph()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.assertTrue(V.try_mla_v_bmm(x, w, s, out))
                with torch.cuda.graph(graph, stream=stream):
                    V.try_mla_v_bmm(x, w, s, out)
            out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, _ref(x, w, s)), m)

    def test_batch_invariant_mode(self):
        w, s = _w(0)
        x = _x(65, "randn", 0)
        attn = types.SimpleNamespace(
            w_vc=w,
            w_vc_bf16=None,
            w_kc=w,
            w_scale=s,
            num_local_heads=16,
            o_proj=torch.nn.Linear(1, 1, dtype=torch.bfloat16),
        )
        exec_config = types.SimpleNamespace(
            kernel=types.SimpleNamespace(enable_amd_monokernel=False)
        )
        with (
            mock.patch.object(forward_mla_rocm, "get_exec", return_value=exec_config),
            mock.patch.object(forward_mla_rocm, "_use_aiter", True),
            mock.patch.object(V, "try_mla_v_bmm", wraps=V.try_mla_v_bmm) as hook,
        ):
            with set_batch_invariant_mode(True):
                full = _ref(x, w, s).flatten(1, 2)
                for m in MS:
                    out = torch.empty(m, 16, 128, dtype=torch.bfloat16, device="cuda")
                    self.assertFalse(V.try_mla_v_bmm(x[:m], w, s, out), m)
                    got = forward_mla_rocm.rocm_absorb_v_bmm(attn, x[:m])
                    self.assertTrue(torch.equal(got, full[:m]), m)
            hook.reset_mock()
            got = forward_mla_rocm.rocm_absorb_v_bmm(attn, x[:4])
            hook.assert_called_once()
            self.assertTrue(torch.equal(got, _ref(x[:4], w, s).flatten(1, 2)))

    def test_fallback(self):
        w, s = _w(0)
        x = _x(4, "randn", 0)
        out = torch.empty(4, 16, 128, dtype=torch.bfloat16, device="cuda")
        big = _x(65, "randn", 0)
        for args in (
            (big, w, s, torch.empty(65, 16, 128, dtype=torch.bfloat16, device="cuda")),
            (x.half(), w, s, out),
            (x.transpose(0, 1).contiguous().transpose(0, 1), w, s, out),
            (x, w.view(torch.float8_e4m3fn), s, out),
            (x, w.contiguous(), s, out),
            (x, w, float(s), out),
            (x, w, s.reshape(1), out),
            (x, w, s, out.float()),
            (x.cpu(), w, s, out),
            (x, w.cpu(), s, out),
            (x, w, s.cpu(), out),
            (x, w, s, out.cpu()),
        ):
            self.assertFalse(V.try_mla_v_bmm(*args))
        with mock.patch.dict(os.environ, {"SGLANG_ROCM_MLA_V_BMM_GFX942": "0"}):
            self.assertFalse(V.try_mla_v_bmm(x, w, s, out))


if __name__ == "__main__":
    unittest.main()

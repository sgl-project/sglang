"""CUDA conv for GDN target-verify draft windows (width 4 and 8): bitwise parity with Triton."""

import unittest

import torch

from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
from sglang.kernels.ops.mamba.gdn_verify_conv import (
    gdn_verify_conv,
    gdn_verify_conv_supported,
    gdn_verify_conv_window,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

DEVICE = "cuda"
SLOTS = 16


def _case(seed, dim, rows, index_dtype, draft=4, pad_row=None):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)

    def rand(*shape, scale=1.0):
        return (torch.randn(*shape, device=DEVICE, generator=gen) * scale).to(
            torch.bfloat16
        )

    T = rows * draft
    proj = rand(T, dim + 136)
    slots = torch.randperm(SLOTS, generator=torch.Generator().manual_seed(seed))[:rows]
    if pad_row is not None:
        slots[pad_row] = -1
    window = torch.zeros(rows + 1, dim, draft + 2, dtype=torch.bfloat16, device=DEVICE)
    return dict(
        x=proj[:, :dim],
        conv_states=rand(SLOTS, dim, 3),
        weight=rand(dim, 4, scale=0.4),
        window=window,
        conv_state_indices=slots.to(index_dtype).to(DEVICE),
        window_indices=torch.arange(rows, dtype=index_dtype, device=DEVICE),
    )


def _window_view(window, draft=4):
    rows, dim, cols = window.shape
    return window.as_strided((rows, draft, dim, 3), (window.stride(0), 1, cols, 1))


def _clone(case):
    out = dict(case)
    out["conv_states"] = case["conv_states"].clone()
    out["window"] = case["window"].clone()
    return out


def _triton(case, draft=4):
    rows = case["conv_state_indices"].shape[0]
    x = case["x"].view(rows, draft, -1).transpose(1, 2)
    out = causal_conv1d_update(
        x,
        case["conv_states"],
        case["weight"],
        None,
        "silu",
        conv_state_indices=case["conv_state_indices"],
        intermediate_conv_window=_window_view(case["window"], draft),
        intermediate_state_indices=case["window_indices"],
    )
    torch.cuda.synchronize()
    return out.transpose(1, 2).reshape(rows * draft, -1)


def _cuda(case, draft=4):
    out = gdn_verify_conv(**case, draft_token_num=draft)
    torch.cuda.synchronize()
    return out


def _bits(t):
    return t.view(torch.int16)


@unittest.skipIf(
    not torch.cuda.is_available() or torch.version.hip is not None,
    "the verify conv is a CUDA kernel",
)
class TestGdnVerifyConvCuda(CustomTestCase):
    def test_matches_triton_conv(self):
        for draft in (4, 8):
            for dim in (8192, 1288):
                for index_dtype in (torch.int32, torch.int64):
                    for rows in (1, 5, 13):
                        with self.subTest(
                            draft=draft, dim=dim, index_dtype=index_dtype, rows=rows
                        ):
                            case = _case(rows, dim, rows, index_dtype, draft=draft)
                            triton_case, cuda_case = _clone(case), _clone(case)
                            want = _triton(triton_case, draft=draft)
                            got = _cuda(cuda_case, draft=draft)
                            self.assertTrue(torch.equal(_bits(got), _bits(want)))
                            self.assertTrue(
                                torch.equal(
                                    _bits(cuda_case["window"]),
                                    _bits(triton_case["window"]),
                                )
                            )
                            self.assertTrue(
                                torch.equal(
                                    _bits(cuda_case["conv_states"]),
                                    _bits(triton_case["conv_states"]),
                                )
                            )

    def test_pad_rows_are_left_alone(self):
        for draft in (4, 8):
            with self.subTest(draft=draft):
                case = _case(7, 1288, 6, torch.int64, draft=draft, pad_row=2)
                triton_case, cuda_case = _clone(case), _clone(case)
                want = _triton(triton_case, draft=draft)
                got = _cuda(cuda_case, draft=draft)
                for r in range(6):
                    if r == 2:
                        continue
                    rows = slice(r * draft, (r + 1) * draft)
                    self.assertTrue(torch.equal(_bits(got[rows]), _bits(want[rows])))
                self.assertTrue(
                    torch.equal(
                        _bits(cuda_case["window"]), _bits(triton_case["window"])
                    )
                )
                self.assertTrue(
                    torch.equal(
                        _bits(cuda_case["conv_states"]),
                        _bits(triton_case["conv_states"]),
                    )
                )
                self.assertFalse(cuda_case["window"][2].any().item())

    def test_cuda_graph_replay(self):
        for draft in (4, 8):
            with self.subTest(draft=draft):
                case = _case(3, 8192, 9, torch.int32, draft=draft)
                eager_case = _clone(case)
                eager = _cuda(eager_case, draft=draft)
                captured = _clone(case)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = gdn_verify_conv(**captured, draft_token_num=draft)
                captured["conv_states"].copy_(case["conv_states"])
                captured["window"].zero_()
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(_bits(out), _bits(eager)))
                self.assertTrue(
                    torch.equal(_bits(captured["window"]), _bits(eager_case["window"]))
                )
                self.assertTrue(
                    torch.equal(
                        _bits(captured["conv_states"]),
                        _bits(eager_case["conv_states"]),
                    )
                )

    def test_layout_gate(self):
        for draft in (4, 8):
            with self.subTest(draft=draft):
                case = _case(0, 1288, 4, torch.int32, draft=draft)
                view = _window_view(case["window"], draft=draft)
                window = gdn_verify_conv_window(view)
                self.assertIsNotNone(window)
                self.assertEqual(window.data_ptr(), case["window"].data_ptr())
                self.assertEqual(window.stride(), case["window"].stride())

                def ok(**override):
                    args = dict(
                        x=case["x"],
                        conv_states=case["conv_states"],
                        weight=case["weight"],
                        bias=None,
                        activation="silu",
                        window=window,
                        draft_token_num=draft,
                        retrieve_next_token=None,
                        conv_state_indices=case["conv_state_indices"],
                        window_indices=case["window_indices"],
                    )
                    args.update(override)
                    return gdn_verify_conv_supported(**args)

                self.assertTrue(ok())
                self.assertFalse(ok(bias=case["weight"][:, 0]))
                self.assertFalse(ok(activation=None))
                self.assertFalse(ok(draft_token_num=3))
                self.assertFalse(ok(retrieve_next_token=case["window_indices"]))
                self.assertFalse(ok(weight=case["weight"].float()))
                self.assertIsNone(
                    gdn_verify_conv_window(
                        torch.zeros(4, draft, 1288, 3, device=DEVICE)
                    )
                )


if __name__ == "__main__":
    unittest.main()

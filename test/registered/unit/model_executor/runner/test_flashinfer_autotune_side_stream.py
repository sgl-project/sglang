"""SGLANG_OPT_FLASHINFER_AUTOTUNE_SIDE_STREAM: tactic profiling off the caller's stream.

A graph captured on the forward stream keeps the cuBLAS workspace that torch cached for
(handle, stream). A temporary profiling graph captured and reset on the same stream frees
that workspace, and later replays of the first graph write into whatever the allocator puts
there (canaries below). With the side stream the temporary graph is captured elsewhere and
the canaries stay intact. Each case runs in a fresh process (allocator state matters).

Cases for ``torch.cuda.graph.default_capture_stream`` during profiling: unset (stream-less
captures draw torch's own stream; the wrapper leaves it alone), the caller's stream (as
``_profile_captures_on_current_stream`` sets it; the wrapper points it at the side stream
and restores it), another stream (left alone), and a call while capturing (pass-through).
"""

import gc
import json
import os
import subprocess
import sys
import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_CASES = ("off", "explicit", "unset", "caller", "other", "capturing")


def _run_case(case: str) -> dict:
    from flashinfer.autotuner import AutoTuner

    from sglang.srt.environ import envs
    from sglang.srt.model_executor.runner import flashinfer_autotune as fa

    torch.manual_seed(0)
    dev = torch.device("cuda", 0)
    caller = torch.cuda.Stream(device=dev)
    x = torch.randn(18, 4096, device=dev, dtype=torch.bfloat16)
    w = torch.randn(32, 4096, device=dev, dtype=torch.float32)
    out = torch.empty(18, 32, device=dev)

    def gate():
        out.copy_(torch.nn.functional.linear(x.float(), w))

    with torch.cuda.stream(caller):
        gate()
        gate()
    torch.cuda.synchronize()
    ref = out.clone()
    served = torch.cuda.CUDAGraph()
    with torch.cuda.stream(caller):
        with torch.cuda.graph(served, stream=caller):
            gate()
    torch.cuda.synchronize()

    seen = {}
    graph_cls = torch.cuda.graph

    def fake_profile(self, *args, **kwargs):
        cur = torch.cuda.current_stream()
        seen["on_caller"] = cur == caller
        seen["default_in"] = graph_cls.default_capture_stream
        if torch.cuda.is_current_stream_capturing():
            seen["capturing"] = True
            return 0.0
        a = torch.randn(64, 64, device=dev)
        g = torch.cuda.CUDAGraph()
        if kwargs.get("stream_less"):
            with torch.cuda.graph(g):
                b = a @ a
        else:  # FlashInfer's cold-L2 profile: captured on the current stream
            with torch.cuda.graph(g, stream=cur):
                b = a @ a
        g.replay()
        torch.cuda.synchronize()
        seen["default_after_capture"] = graph_cls.default_capture_stream
        del g, b
        gc.collect()
        return 0.0

    AutoTuner._profile_single_kernel = fake_profile
    fa._profile_side_stream_installed = False
    with envs.SGLANG_OPT_FLASHINFER_AUTOTUNE_SIDE_STREAM.override(case != "off"):
        installed = fa.install_flashinfer_profile_side_stream()
    tuner = object.__new__(AutoTuner)
    other = torch.cuda.Stream(device=dev)
    result = {"installed": installed}
    graph_cls.default_capture_stream = None
    with torch.cuda.stream(caller):
        if case in ("off", "explicit"):
            tuner._profile_single_kernel()
            result["default_out"] = repr(graph_cls.default_capture_stream)
        elif case == "unset":
            tuner._profile_single_kernel(stream_less=True)
            result["default_untouched"] = (
                graph_cls.default_capture_stream is seen["default_after_capture"]
            )
            result["default_not_side"] = all(
                graph_cls.default_capture_stream != s
                for s in fa._autotune_side_streams.values()
            )
        elif case == "caller":
            with fa._profile_captures_on_current_stream():
                tuner._profile_single_kernel(stream_less=True)
                result["restored_to_caller"] = (
                    graph_cls.default_capture_stream == caller
                )
                result["swapped_in"] = any(
                    seen["default_in"] == s for s in fa._autotune_side_streams.values()
                )
            result["unset_after_context"] = graph_cls.default_capture_stream is None
        elif case == "other":
            graph_cls.default_capture_stream = other
            tuner._profile_single_kernel(stream_less=True)
            result["left_alone"] = (
                seen["default_in"] == other
                and graph_cls.default_capture_stream == other
            )
        elif case == "capturing":
            z = torch.zeros(1, device=dev)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=caller):
                z.add_(1)
                tuner._profile_single_kernel()
            result["passthrough"] = bool(seen.get("capturing")) and seen["on_caller"]
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    canaries = [torch.full((1 << 20,), -7.0, device=dev) for _ in range(64)]
    torch.cuda.synchronize()
    with torch.cuda.stream(caller):
        for _ in range(3):
            served.replay()
    torch.cuda.synchronize()
    result["profile_on_caller"] = bool(seen.get("on_caller"))
    result["canary_words_changed"] = sum(int((c != -7.0).sum()) for c in canaries)
    result["served_bitexact"] = bool(torch.equal(out, ref))
    return result


def _case_in_subprocess(case: str) -> dict:
    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--case", case],
        capture_output=True,
        text=True,
        timeout=600,
    )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("SIDE_STREAM_CASE ")]
    if proc.returncode != 0 or not lines:
        raise AssertionError(f"case {case} failed:\n{proc.stdout}\n{proc.stderr}")
    return json.loads(lines[-1][len("SIDE_STREAM_CASE ") :])


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestFlashInferAutotuneSideStream(CustomTestCase):
    def test_cases(self):
        results = {case: _case_in_subprocess(case) for case in _CASES}
        print("SIDE_STREAM_RESULTS", json.dumps(results, sort_keys=True))
        self.assertFalse(results["off"]["installed"])
        self.assertTrue(results["off"]["profile_on_caller"])
        for case in _CASES[1:]:
            r = results[case]
            self.assertTrue(r["installed"], case)
            self.assertTrue(r["served_bitexact"], case)
            self.assertEqual(r["canary_words_changed"], 0, case)
        for case in ("explicit", "unset", "caller", "other"):
            self.assertFalse(results[case]["profile_on_caller"], case)
        self.assertTrue(results["unset"]["default_untouched"])
        self.assertTrue(results["unset"]["default_not_side"])
        self.assertTrue(results["caller"]["swapped_in"])
        self.assertTrue(results["caller"]["restored_to_caller"])
        self.assertTrue(results["caller"]["unset_after_context"])
        self.assertTrue(results["other"]["left_alone"])
        self.assertTrue(results["capturing"]["passthrough"])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--case":
        print("SIDE_STREAM_CASE " + json.dumps(_run_case(sys.argv[2])), flush=True)
    else:
        unittest.main()

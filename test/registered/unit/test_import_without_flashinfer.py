"""Server start must not need FlashInfer.

Importing the HTTP entrypoint reaches every module that bound FlashInfer at
module level behind ``is_cuda()`` alone (sampler, dflash_utils, fp8_utils,
attention/vision); a FlashInfer-less CUDA image failed there at import time.
"""

import os
import subprocess
import sys
import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=17, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "exercises CUDA paths")
class TestFlashInferAvailability(CustomTestCase):
    def test_http_server_imports_without_flashinfer(self) -> None:
        # None in sys.modules makes `import flashinfer` raise and find_spec return None.
        code = (
            "import sys; sys.modules['flashinfer'] = None; "
            "import sglang.srt.entrypoints.http_server"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=600
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])

    def test_disabled_flashinfer_rejects_selection_and_preserves_renorm(self) -> None:
        """Explicit selection fails early and shared sampling still works on CUDA."""
        code = """
import builtins
from importlib.util import find_spec
from types import SimpleNamespace

import torch

assert find_spec("flashinfer") is not None

# Catch even optional imports that silently fall back on ImportError.
attempts = []
original_import = builtins.__import__

def track_import(name, globals=None, *args, **kwargs):
    if name.split(".")[0] == "flashinfer" and (globals or {}).get(
        "__name__", ""
    ).startswith("sglang."):
        attempts.append(name)
        raise ImportError(name)
    return original_import(name, globals, *args, **kwargs)

builtins.__import__ = track_import

from sglang.kernels.ops.speculative.uno_tree import build_uno_tree_proposal
from sglang.srt.arg_groups.model_override_base import get_default_attn_backend
from sglang.srt.layers.sampling_renorm import top_k_renorm_prob, top_p_renorm_prob
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs

from sglang.srt.layers.attention.vision_auto import _flashinfer_cudnn_available
from sglang.srt.layers.quantization import mxfp8_dispatch_cache, row_fp8_weights
from sglang.srt.speculative import dflash_utils

assert not _flashinfer_cudnn_available()

for options in (
    {"sampling_backend": "flashinfer"},
    {"attention_backend": "flashmla"},
    {"speculative_draft_attention_backend": "trtllm_mha"},
    {"bf16_gemm_backend": "cutedsl"},
    {"moe_runner_backend": "flashinfer_prims_ts"},
    {"speculative_moe_runner_backend": "flashinfer_batch_invariant"},
):
    try:
        ServerArgs(model_path="dummy", **options).resolve_once()
    except ValueError as error:
        assert "requires FlashInfer" in str(error), error
    else:
        raise AssertionError(f"FlashInfer-dependent options resolved: {options}")

model_config = SimpleNamespace(
    hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
    has_asymmetric_kv=False,
    head_dim=128,
    v_head_dim=128,
    swa_head_dim=128,
    swa_v_head_dim=128,
)
with override_platform(is_sm100=True, is_hopper_with_cuda_12_3=False):
    args = ServerArgs(model_path="dummy")
    assert get_default_attn_backend(args, False, model_config) == "triton"
    assert get_default_attn_backend(args, True, model_config) == "triton"

try:
    build_uno_tree_proposal(
        torch.zeros(1, device="cuda", dtype=torch.long),
        torch.zeros((1, 1, 8), device="cuda"),
        max_nodes=2,
        candidate_top_k=1,
        temperature=1.0,
    )
except RuntimeError as error:
    assert "UNO tree construction requires enabled FlashInfer support" in str(error)
else:
    raise AssertionError("UNO tree construction accepted disabled FlashInfer")

probs = torch.tensor([[0.5, 0.3, 0.2]], device="cuda")
expected = torch.tensor([[0.625, 0.375, 0.0]], device="cuda")
torch.testing.assert_close(top_k_renorm_prob(probs, 2, deterministic=True), expected)
torch.testing.assert_close(top_p_renorm_prob(probs, 0.7, deterministic=True), expected)
assert not attempts, attempts
"""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "SGLANG_IS_FLASHINFER_AVAILABLE": "0"},
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])


if __name__ == "__main__":
    unittest.main()

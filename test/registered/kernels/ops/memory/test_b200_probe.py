"""B200 pool probe: measure the cards the runner hands to the job."""

import math
import os
import subprocess

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


def test_b200_probe():
    for var in ("CUDA_VISIBLE_DEVICES", "RUNNER_NAME", "RUNNER_LABELS", "GPU_CONFIG"):
        print(var, "=", os.environ.get(var))
    print("torch", torch.__version__, "cuda", torch.version.cuda)
    print("device_count", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        name = torch.cuda.get_device_name(i)
        print(i, name, props.total_memory // (1024**3), "GiB", f"sm{props.major}{props.minor}")
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    out = []
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i):
            x = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
            y = (x @ x).float().abs().sum().item()
            del x
            torch.cuda.synchronize()
            out.append(int(y))
    print("matmul_sums", out)
    assert torch.cuda.device_count() >= 1
    assert all(math.isclose(a / out[0], 1.0, rel_tol=0.05) for a in out)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-s"]))

"""B200 pool probe: report the cards the runner actually hands to the job."""

import subprocess

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


def test_b200_probe():
    print("torch", torch.__version__, "cuda", torch.version.cuda)
    print("device_count", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(i, props.name, props.total_memory // (1024**3), "GiB", props.major, props.minor)
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    print("matmul_sum", float((x @ x).float().abs().sum()))
    assert torch.cuda.device_count() >= 1


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-s"]))

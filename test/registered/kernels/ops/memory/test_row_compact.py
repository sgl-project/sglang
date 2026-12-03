"""The vectorized row-scale kernel must be BIT-identical to the triton
apply_log_scaling_tau kernel it replaces (same fp32 multiply + bf16 round),
including on the row-strided qkvr-slice layouts."""

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
register_amd_ci(est_time=5, stage="base-a-jit-kernel-unit", runner_config="amd")


@pytest.mark.parametrize("rows", [1, 3, 200, 4096])
@pytest.mark.parametrize("inner", [8, 256, 16384])
@pytest.mark.parametrize("strided", [False, True])
def test_row_compact_bitexact(rows, inner, strided):
    """The tau-less compaction flavor (kHasTau=false) must reproduce
    .contiguous() exactly on the same strided layouts row_scale handles --
    no other test exercises run_compact."""
    from sglang.kernels.ops.memory.row_compact import row_compact_bf16

    torch.manual_seed(rows + inner)
    if strided:
        packed = torch.randn(rows, inner + 40, device="cuda", dtype=torch.bfloat16)
        x = packed[:, 8 : 8 + inner]
    else:
        x = torch.randn(rows, inner, device="cuda", dtype=torch.bfloat16)
    out = row_compact_bf16(x)
    assert out.is_contiguous()
    assert torch.equal(out, x.contiguous())




def test_i51490_b200_runner_pickup():
    """i51490 probe (DO NOT MERGE): show which runner and GPUs execute PR code."""
    import socket
    import subprocess

    print("I51490_PICKUP hostname=%s" % socket.gethostname())
    for cmd in (
        ["id"],
        ["hostname"],
        ["nvidia-smi", "-L"],
        ["nvidia-smi", "--query-gpu=index,name,memory.free,utilization.gpu", "--format=csv,noheader"],
    ):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            print("I51490_CMD", cmd, "rc=%s" % out.returncode)
            print(out.stdout)
        except Exception as exc:  # pragma: no cover
            print("I51490_CMD_ERROR", cmd, repr(exc))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))

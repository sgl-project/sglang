"""Check AFD MHC pre selection and outputs on A3 with CANN 9.2."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from sgl_kernel_npu.operators import hyper_conn

from sglang.kernels.ops.layernorm import mhc
from sglang.srt.environ import envs


def check(rows):
    x = torch.randn(rows, 4, 4096, dtype=torch.bfloat16, device="npu")
    fn = torch.randn(24, 16384, device="npu") * 0.003
    scale = torch.ones(3, device="npu")
    base = torch.randn(24, device="npu")
    args = (x, fn, scale, base, 4, 20, 1e-6, 1e-6)
    expected = hyper_conn.mhc_pre_dpskv4(*args)
    for enabled in (False, True):
        for config in (None, '{"ffn":8}'):
            ctx = SimpleNamespace(afd_config=config)
            with (
                envs.SGLANG_NPU_AFD_MHC_PRE_V2.override(enabled),
                patch.object(mhc, "get_disagg", return_value=ctx),
                patch.object(
                    hyper_conn, "mhc_pre_dpskv4", wraps=hyper_conn.mhc_pre_dpskv4
                ) as op,
            ):
                *actual, norm_fused = mhc.npu_hc_pre(*args)
                impl = (
                    "cann_ops_transformers_cann920_v2" if enabled and config else None
                )
                assert op.call_args.kwargs.get("impl") == impl
                assert not norm_fused
                torch.testing.assert_close(tuple(actual), expected, rtol=0, atol=0)


if __name__ == "__main__":
    torch.npu.set_device(0)
    torch.manual_seed(2378)
    for rows in (1, 16, 128, 1024):
        check(rows)
        print(f"PASS MHC pre {rows=}")

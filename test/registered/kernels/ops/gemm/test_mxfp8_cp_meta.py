"""`mxfp8_cp_meta` pack/unpack must preserve multi-rank scale and routing tensors bit-for-bit."""

import sys

import pytest
import torch

from sglang.kernels.ops.gemm.mxfp8_cp_meta import (
    can_use_mxfp8_cp_meta,
    is_supported_arch,
    pack_cp_mxfp8_meta,
    unpack_cp_mxfp8_meta_swizzle,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="extra-a", runner_config="1-gpu-b200")


@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_supported_arch(),
    reason="mxfp8_cp_meta requires CUDA SM100/SM103",
)
@pytest.mark.parametrize("has_packed", [False, True])
@pytest.mark.parametrize("m_local,k", [(128, 128), (512, 6144), (4096, 6144)])
def test_mxfp8_cp_meta_pack_unpack_bit_exact(m_local, k, has_packed):
    """Distinct per-rank chunks must unpack and swizzle bit-identically across all row tiles."""
    from sglang.kernels.ops.gemm.mxfp8_quant_dual import mxfp8_quant_dual

    torch.manual_seed(261)
    num_ranks = 4
    sf_lins, sf_swzs, tws, tis, pks, packeds = [], [], [], [], [], []
    for _ in range(num_ranks):
        x = torch.randn((m_local, k), dtype=torch.bfloat16, device="cuda")
        _, sf_lin, sf_swz_ref = mxfp8_quant_dual(x)
        tw = torch.rand((m_local, 8), dtype=torch.float32, device="cuda")
        ti = torch.randint(0, 256, (m_local, 8), dtype=torch.int32, device="cuda")
        pk = (
            torch.randint(0, 1 << 20, (m_local, 8), dtype=torch.int32, device="cuda")
            if has_packed
            else None
        )
        assert can_use_mxfp8_cp_meta(sf_lin, tw, ti, pk)
        packeds.append(pack_cp_mxfp8_meta(sf_lin, tw, ti, pk))
        sf_lins.append(sf_lin)
        sf_swzs.append(sf_swz_ref)
        tws.append(tw)
        tis.append(ti)
        if pk is not None:
            pks.append(pk)

    gathered = torch.cat(packeds, dim=0).contiguous()
    sf_lin_out, sf_swz_out, tw_out, ti_out, pk_out = unpack_cp_mxfp8_meta_swizzle(
        gathered,
        sf_lins[0].shape[1],
        tis[0].shape[1],
        tws[0].dtype,
        tis[0].dtype,
        pks[0].dtype if has_packed else None,
    )
    assert torch.equal(sf_lin_out, torch.cat(sf_lins, dim=0))
    assert torch.equal(sf_swz_out, torch.cat(sf_swzs, dim=0))
    assert torch.equal(tw_out, torch.cat(tws, dim=0))
    assert torch.equal(ti_out, torch.cat(tis, dim=0))
    if has_packed:
        assert pk_out is not None and torch.equal(pk_out, torch.cat(pks, dim=0))
    else:
        assert pk_out is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

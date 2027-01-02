import sys

import pytest
import torch

from sglang.kernels.ops.attention.dsv4.attn_glue_hip import expand_same_length
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    torch.version.hip is None, reason="DSV4 HIP attention glue"
)


def _reference(seq_lens, req_pool_indices, qo_len, seq_offset):
    seq = seq_lens + seq_offset
    casual = seq.to(torch.int32)[:, None] + torch.arange(
        -qo_len + 1, 1, dtype=torch.int32, device=seq.device
    )
    rep = req_pool_indices.repeat_interleave(qo_len)
    extend = torch.full_like(seq, qo_len)
    extend = torch.minimum(extend, seq).clamp_min_(1)
    return casual.flatten(), rep, seq, extend


@pytest.mark.parametrize("bs", [0, 1, 7, 512])
@pytest.mark.parametrize("qo_len", [1, 5, 6])
@pytest.mark.parametrize("seq_offset", [0, 5])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("per_request", [False, True])
def test_matches_torch(bs, qo_len, seq_offset, dtype, per_request) -> None:
    seq_lens = torch.randint(0, 70000, (bs,), dtype=dtype, device="cuda")
    if bs:
        seq_lens[: min(bs, 4)] = torch.arange(min(bs, 4), dtype=dtype)
    req = torch.randperm(4096, device="cuda")[:bs].to(torch.int32)
    got = expand_same_length(
        seq_lens, req, qo_len, seq_offset=seq_offset, per_request=per_request
    )
    want = _reference(seq_lens, req, qo_len, seq_offset)
    assert len(got) == (4 if per_request else 2)
    for g, w in zip(got, want):
        assert g.dtype == w.dtype
        torch.testing.assert_close(g, w, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))

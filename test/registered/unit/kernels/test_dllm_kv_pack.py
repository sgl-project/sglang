"""pack_prefix_current must work when the token tile count exceeds gridY's limit."""

from itertools import accumulate

import pytest
import torch

from sglang.kernels.ops.attention.dllm_kv_pack import pack_prefix_current
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b", runner_config="2-gpu-large")
register_amd_ci(est_time=15, stage="base-b", runner_config="2-gpu-large-amd")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _reference_pack(k, v, kb, vb, qo, ki, ids, total_len):
    h, d = k.shape[1:]
    batch = qo.numel() - 1
    kd = torch.zeros((total_len, h, d), device=k.device, dtype=k.dtype)
    vd = torch.zeros_like(kd)
    cu = torch.zeros(batch + 1, dtype=torch.int32, device=k.device)
    for row in range(batch):
        qs, qe = int(qo[row]), int(qo[row + 1])
        ps, pe = int(ki[row]), int(ki[row + 1])
        prefix = pe - ps
        length = prefix + qe - qs
        start = ps + qs
        cu[row] = start
        if prefix:
            slot = ids[ps:pe].long()
            kd[start : start + prefix] = kb[slot]
            vd[start : start + prefix] = vb[slot]
        kd[start + prefix : start + length] = k[qs:qe]
        vd[start + prefix : start + length] = v[qs:qe]
    cu[batch] = int(ki[-1] + qo[-1])
    return kd, vd, cu


@pytest.mark.parametrize("max_length", [128, 65536])
def test_pack_prefix_current_long_context(max_length: int):
    h, d = 8, 128
    torch.manual_seed(0)
    k = torch.randn((1, h, d), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((1, h, d), device="cuda", dtype=torch.bfloat16)
    kb = torch.randn((max_length - 1, h, d), device="cuda", dtype=torch.bfloat16)
    vb = torch.randn((max_length - 1, h, d), device="cuda", dtype=torch.bfloat16)
    qo = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    ki = torch.tensor([0, max_length - 1], device="cuda", dtype=torch.int32)
    ids = torch.arange(max_length - 1, device="cuda", dtype=torch.int32)
    kd = torch.empty((max_length, h, d), device="cuda", dtype=torch.bfloat16)
    vd = torch.empty((max_length, h, d), device="cuda", dtype=torch.bfloat16)
    cu = torch.empty(2, device="cuda", dtype=torch.int32)

    pack_prefix_current(k, v, kb, vb, qo, ki, ids, kd, vd, cu, max_length)
    torch.cuda.synchronize()

    assert cu.tolist() == [0, max_length]
    torch.testing.assert_close(kd[-1], k[0])
    torch.testing.assert_close(vd[-1], v[0])
    torch.testing.assert_close(kd[0], kb[0])
    torch.testing.assert_close(vd[0], vb[0])


@pytest.mark.parametrize(
    "prefix_lens,current_lens",
    [
        ([3, 5], [2, 4]),
        ([3, 0, 5], [2, 0, 4]),
    ],
    ids=["two-rows", "with-zero-length-row"],
)
def test_pack_prefix_current_mixed_batch(prefix_lens, current_lens):
    h, d = 8, 128
    torch.manual_seed(0)
    batch = len(prefix_lens)
    qo = torch.tensor([0, *accumulate(current_lens)], device="cuda", dtype=torch.int32)
    ki = torch.tensor([0, *accumulate(prefix_lens)], device="cuda", dtype=torch.int32)
    total_prefix, total_current = sum(prefix_lens), sum(current_lens)
    total_len = total_prefix + total_current
    ids = torch.tensor([3, 1, 0, 7, 6, 5, 4, 2], device="cuda", dtype=torch.int32)[
        :total_prefix
    ]
    k = torch.randn((total_current, h, d), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((total_current, h, d), device="cuda", dtype=torch.bfloat16)
    kb = torch.randn((total_prefix, h, d), device="cuda", dtype=torch.bfloat16)
    vb = torch.randn((total_prefix, h, d), device="cuda", dtype=torch.bfloat16)
    kd = torch.zeros((total_len, h, d), device="cuda", dtype=torch.bfloat16)
    vd = torch.zeros_like(kd)
    cu = torch.empty(batch + 1, device="cuda", dtype=torch.int32)

    max_length = max(p + c for p, c in zip(prefix_lens, current_lens))
    pack_prefix_current(k, v, kb, vb, qo, ki, ids, kd, vd, cu, max_length)
    torch.cuda.synchronize()

    expected_k, expected_v, expected_cu = _reference_pack(
        k, v, kb, vb, qo, ki, ids, total_len
    )
    torch.testing.assert_close(kd, expected_k)
    torch.testing.assert_close(vd, expected_v)
    assert cu.tolist() == expected_cu.tolist()


def test_pack_prefix_current_zero_max_length():
    h, d, batch = 8, 128, 2
    k = torch.empty((0, h, d), device="cuda", dtype=torch.bfloat16)
    v = torch.empty_like(k)
    kb = torch.empty_like(k)
    vb = torch.empty_like(k)
    qo = torch.zeros(batch + 1, device="cuda", dtype=torch.int32)
    ki = torch.zeros(batch + 1, device="cuda", dtype=torch.int32)
    ids = torch.empty(0, device="cuda", dtype=torch.int32)
    kd = torch.empty_like(k)
    vd = torch.empty_like(k)
    cu = torch.full((batch + 1,), 7, device="cuda", dtype=torch.int32)

    pack_prefix_current(k, v, kb, vb, qo, ki, ids, kd, vd, cu, 0)
    torch.cuda.synchronize()

    assert cu.tolist() == [0, 0, 0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

"""Each of the three FA4 MLA (qv) kernels on SM100 must run from a cold and from a
warm persistent JIT cache.

A kernel loaded from the cache takes every parameter of its signature and fills
no defaults, and the three kernels do not have the same signature (only the 2CTA
kernel has mValue). The interface calls all three from one place, so a call that
works on a fresh compile can fail on the second process start, or the other way
round. Each case runs the same call in two new processes that share one cache
directory.
"""

import os
import subprocess
import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=240, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Requires an SM100-family GPU",
)

PAGE_SIZE = 128
NUM_HEADS, HEAD_DIM, HEAD_DIM_V = 16, 64, 512
# kernel -> (FLASH_ATTENTION_MLA_1CTA, query rows per request)
# With the 1CTA override, a one-row decode over one KV head takes the 64-key-block
# kernel and a longer query chunk the 128-key one.
KERNELS = {
    "2cta": ("0", 1),
    "1cta": ("1", 37),
    "1cta_kb64": ("1", 1),
}
LENGTHS = (700, 300, 129, 1500)


def _child(kernel, out_path):
    from sglang.kernels.ops.attention.flash_attention_v4 import (
        flash_attn_with_kvcache,
    )
    from sglang.kernels.ops.attention.flash_attn.cute import interface
    from sglang.kernels.ops.attention.flash_attn.cute.config import MlaFwdConfig

    selected = []
    get_fwd_config = interface._get_fwd_config

    def recording(*args, **kwargs):
        config, inputs = get_fwd_config(*args, **kwargs)
        kernel = config.kernel if isinstance(config, MlaFwdConfig) else "not MLA"
        selected.append(kernel)
        return config, inputs

    interface._get_fwd_config = recording

    num_q = KERNELS[kernel][1]
    torch.manual_seed(0)
    device = "cuda"

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16)

    num_pages = [-(-length // PAGE_SIZE) for length in LENGTHS]
    k_cache = rand(sum(num_pages), PAGE_SIZE, 1, HEAD_DIM)
    v_cache = rand(sum(num_pages), PAGE_SIZE, 1, HEAD_DIM_V)
    table = torch.zeros(len(LENGTHS), max(num_pages), device=device, dtype=torch.int32)
    first_page = 0
    for i, pages in enumerate(num_pages):
        table[i, :pages] = torch.arange(first_page, first_page + pages)
        first_page += pages
    q = rand(len(LENGTHS) * num_q, NUM_HEADS, HEAD_DIM)
    qv = rand(len(LENGTHS) * num_q, NUM_HEADS, HEAD_DIM_V)
    scale = (HEAD_DIM + HEAD_DIM_V) ** -0.5
    out = flash_attn_with_kvcache(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        qv=qv,
        page_table=table,
        cache_seqlens=torch.tensor(LENGTHS, device=device, dtype=torch.int32),
        cu_seqlens_q=torch.arange(len(LENGTHS) + 1, device=device, dtype=torch.int32)
        * num_q,
        max_seqlen_q=num_q,
        softmax_scale=scale,
        causal=True,
        num_splits=1,
    )
    torch.cuda.synchronize()

    # Reference: scores = q k^T + qv v^T, output = softmax(scores) v, causal with
    # the query rows at the end of each request.
    ref = []
    first_page = 0
    for i, (length, pages) in enumerate(zip(LENGTHS, num_pages)):
        keys = k_cache[first_page : first_page + pages].flatten(0, 1)[:length, 0]
        values = v_cache[first_page : first_page + pages].flatten(0, 1)[:length, 0]
        first_page += pages
        rows = slice(i * num_q, (i + 1) * num_q)
        scores = (
            torch.einsum("qhd,kd->hqk", q[rows].float(), keys.float())
            + torch.einsum("qhd,kd->hqk", qv[rows].float(), values.float())
        ) * scale
        q_pos = length - num_q + torch.arange(num_q, device=device)
        future = torch.arange(length, device=device)[None, :] > q_pos[:, None]
        scores.masked_fill_(future[None], -torch.inf)
        ref.append(torch.einsum("hqk,kd->qhd", scores.softmax(-1), values.float()))
    ref = torch.cat(ref)
    error = (out.float() - ref).abs().max().item()
    torch.save(out.cpu(), out_path)
    print(f"MLA_KERNELS_SELECTED={','.join(sorted(set(selected)))}")
    print(f"MLA_MAX_ABS_ERROR={error:.6f}")


def _run(kernel, cache_dir, out_path):
    env = dict(os.environ)
    env["FLASH_ATTENTION_MLA_1CTA"] = KERNELS[kernel][0]
    env["SGLANG_CUTE_AOT_CACHE_DIR"] = str(cache_dir)
    result = subprocess.run(
        [sys.executable, __file__, "--child", kernel, str(out_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, (result.stdout + result.stderr)[-3000:]
    fields = dict(
        line.split("=", 1)
        for line in result.stdout.splitlines()
        if line.startswith("MLA_")
    )
    return fields["MLA_KERNELS_SELECTED"], float(fields["MLA_MAX_ABS_ERROR"])


def _cached_kernels(cache_dir):
    return sorted(
        os.path.join(root, name)
        for root, _, names in os.walk(cache_dir)
        for name in names
        if name.endswith(".o")
    )


@pytest.mark.parametrize("kernel", list(KERNELS))
def test_mla_kernel_runs_from_a_cold_and_a_warm_cache(kernel, tmp_path):
    cache_dir = tmp_path / "cache"

    selected, error = _run(kernel, cache_dir, tmp_path / "cold.pt")
    assert selected == kernel
    assert error < 2e-2
    compiled = _cached_kernels(cache_dir)
    assert compiled, "the cold run stored no kernel"

    selected, error = _run(kernel, cache_dir, tmp_path / "warm.pt")
    assert selected == kernel
    assert error < 2e-2
    assert _cached_kernels(cache_dir) == compiled, "the warm run compiled again"
    assert torch.equal(
        torch.load(tmp_path / "cold.pt"), torch.load(tmp_path / "warm.pt")
    )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        _child(sys.argv[2], sys.argv[3])
    else:
        sys.exit(pytest.main([__file__, "-v", "-s"]))

"""Regression for negative zero in the DSA k-pool index cache on gfx942."""

from types import SimpleNamespace

import pytest
import torch
import triton.language as tl
from triton.runtime.interpreter import InterpretedFunction
from triton.runtime.jit import JITFunction

from sglang.srt.layers.attention.dsa import kpool_fp8_index as kpool
from sglang.srt.utils import is_gfx942_supported
from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")


@pytest.mark.parametrize(
    "device,writer",
    [
        ("cpu", "prefill"),
        # The Triton interpreter rejects the decode kernel's tail store mask.
        ("cpu", "assemble"),
        ("cpu", "verify"),
        ("cuda", "prefill"),
        ("cuda", "decode"),
        ("cuda", "assemble"),
        ("cuda", "verify"),
    ],
)
def test_kpool_cache_clears_fnuz_nan(monkeypatch, writer, device):
    """A key that rounds to OCP negative zero must retain its paged score."""
    if device == "cpu":
        # Load Gluon before patching the Triton standard library for interpretation.
        import triton.experimental.gluon  # noqa: F401

        for module in (tl, tl.standard, kpool):
            for name, fn in vars(module).copy().items():
                if isinstance(fn, JITFunction):
                    monkeypatch.setattr(module, name, InterpretedFunction(fn.fn))
        monkeypatch.setattr(kpool, "is_gfx942_supported", lambda: True)
    elif not (torch.cuda.is_available() and is_gfx942_supported()):
        pytest.skip("requires gfx942 and AITER paged MQA")

    # Use the layout expected by the AITER preshuffled paged scorer on gfx942.
    monkeypatch.setattr(
        kpool, "_preshuffle_tile", lambda: kpool.INDEXER_K_CACHE_PRESHUFFLE_TILE
    )
    pool = SimpleNamespace(
        index_kpool=4,
        tail_extra_slots=1,
        index_head_dim=128,
        index_page_size=64,
        page_size=256,
    )
    cache = torch.zeros((1, 64 * 132), dtype=torch.uint8, device=device)
    keys = torch.zeros((4, 128), dtype=torch.bfloat16, device=device)
    # The Hadamard produces small negative components on the even columns.
    # Some round to -0, and others round to the smallest negative subnormal.
    keys[:, 0] = -(2.0**-17)
    keys[:, 4] = 7 * 2.0**-20
    keys[:, 2] = 1
    keys[:, 3] = -1
    scores = torch.zeros((4, 128), device=device)
    tail_k = torch.cat((keys, torch.zeros_like(keys[:1]))).unsqueeze(0)
    tail_score = torch.zeros_like(tail_k, dtype=torch.float32)
    zero = torch.zeros(1, dtype=torch.int64, device=device)
    pages = zero.to(torch.int32)

    if writer == "prefill":
        compressed, _ = kpool.kpool_softmax_rotate_write_cache(
            pool,
            cache,
            keys[None],
            scores[None],
            scores,
            zero,
            round_scale=True,
            return_compressed=True,
        )
    elif writer == "decode":
        kpool.kpool_decode_update_and_maybe_write_cache(
            pool,
            cache,
            tail_k,
            tail_score,
            keys[-1:],
            scores[-1:],
            scores,
            pages[None],
            zero,
            zero + 3,
            zero + 4,
            zero + 4,
            round_scale=True,
        )
    elif writer == "assemble":
        kpool.kpool_assemble_softmax_rotate_write_cache(
            pool,
            cache,
            keys,
            scores,
            tail_k,
            tail_score,
            zero,
            zero + 2,
            zero + 2,
            zero,
            scores,
            zero,
            round_scale=True,
        )
    else:
        kpool.kpool_write_tail_and_maybe_compress(
            pool,
            cache,
            keys[-1:],
            scores[-1:],
            tail_k,
            tail_score,
            scores,
            zero,
            zero + 3,
            zero,
            zero[None],
            zero + 4,
            num_draft_tokens=1,
            round_scale=True,
        )

    stored = torch.empty((1, 128), dtype=torch.uint8, device=device)
    scale = torch.empty(1, dtype=torch.float32, device=device)
    kpool.gather_index_k_scale_prefix_into(pool, cache, pages, 1, stored, scale)
    q = torch.zeros((1, 32, 128), dtype=torch.float32, device=device)
    q[:, :, 1] = 1
    q = q.to(torch.float8_e4m3fnuz)
    weights = torch.zeros((1, 32), device=device)
    weights[:, 0] = -1
    if device == "cpu":
        dots = q[0].float() @ stored.view(torch.float8_e4m3fnuz).float().T
        logit = (torch.fmax(dots * scale, torch.zeros(())) * weights.T).sum()
    else:
        from sglang.kernels.ops.attention.dsa import aiter_paged_mqa_logits

        logit = aiter_paged_mqa_logits(
            q,
            cache.view(1, 64, 1, 132),
            weights,
            pages + 1,
            pages[None],
            64,
            preshuffle=True,
            kv_block_size=64,
        )[0, 0]
    torch.testing.assert_close(logit, logit.new_tensor(-0.0859375), rtol=0, atol=0)
    expected = stored.new_tensor([[0, 0x7B, 0, 0xFB, 0x81, 0x7B, 0x81, 0xFB] * 16])
    torch.testing.assert_close(stored, expected, rtol=0, atol=0)
    torch.testing.assert_close(scale, scale.new_tensor([2.0**-11]), rtol=0, atol=0)
    if writer == "prefill":
        torch.testing.assert_close(
            compressed.view(torch.uint8), expected, rtol=0, atol=0
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))

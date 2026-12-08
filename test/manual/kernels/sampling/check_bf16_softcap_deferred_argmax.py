"""Bitwise check: a bf16 target-verify vocab shard taken through the deferred path.

Old route (bf16 lm_head output): all-gather the bf16 shards, cast to FP32 and
softcap (softcap_to_float32_logits), torch.argmax.
New routes: (a) gathered_softcap_logits on the rank-major gather (the non-deferred
fused gather) must give the same FP32 tensor; (b) softcap_row_argmax per shard +
merge_row_argmax_shards (the deferred argmax) must give the same token ids,
ties included (lowest vocab index).

Single GPU: the TP all-gather is emulated by stacking the shards.
    python check_bf16_softcap_deferred_argmax.py
"""

import torch

from sglang.kernels.ops.activation.softcap import (
    gathered_softcap_logits,
    softcap_to_float32_logits,
)
from sglang.kernels.ops.sampling.softcap_row_argmax import (
    merge_row_argmax_shards,
    softcap_row_argmax,
)


def check(rows: int, vocab: int, world: int, cap: float, dtype, ties: bool, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    full = (torch.randn(rows, vocab, generator=g, device="cuda") * 8).to(dtype)
    if ties:
        # Saturating maxima in several shards: equal after the softcap.
        for r in range(rows):
            cols = torch.randint(0, vocab, (3,), generator=g, device="cuda")
            full[r, cols] = torch.tensor(1e4 + r, dtype=torch.float32).to(dtype)
    shard = vocab // world
    shards = full.view(rows, world, shard).permute(1, 0, 2).contiguous()

    ref_f32 = softcap_to_float32_logits(
        full, cap, torch.empty(rows, vocab, dtype=torch.float32, device="cuda")
    )
    ref_ids = torch.argmax(ref_f32, dim=-1)

    out = torch.empty(rows, vocab, dtype=torch.float32, device="cuda")
    fused = gathered_softcap_logits(shards, cap, out)
    assert torch.equal(fused.view(torch.int32), ref_f32.view(torch.int32)), (
        "gathered_softcap_logits differs"
    )

    local = torch.stack(
        [softcap_row_argmax(shards[k], cap, shard, k * shard) for k in range(world)]
    ).contiguous()
    ids = merge_row_argmax_shards(local)
    assert torch.equal(ids, ref_ids), (ids, ref_ids)
    return True


def main():
    n = 0
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for rows in (1, 6, 36, 78, 114, 144):
            for ties in (False, True):
                for seed in range(3):
                    check(rows, 163840, 8, 30.0, dtype, ties, seed)
                    n += 1
    print(f"ALL PASS ({n} cases)")


if __name__ == "__main__":
    main()

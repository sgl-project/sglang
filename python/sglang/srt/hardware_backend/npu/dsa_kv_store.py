"""Small-batch writes into separate DSA latent and RoPE buffers on Ascend."""

import triton
import triton.language as tl


@triton.jit
def _store_dsa_kv_kernel(latent, rope, slots, k, k_rope):
    row = tl.program_id(0)
    slot = tl.load(slots + row)
    # A non-owner in token-interleaved DCP has a negative slot.
    if slot >= 0:
        cols = tl.arange(0, 512)
        rcols = tl.arange(0, 64)
        tl.store(latent + slot * 512 + cols, tl.load(k + row * 512 + cols))
        tl.store(rope + slot * 64 + rcols, tl.load(k_rope + row * 64 + rcols))


def store_dsa_kv(latent, rope, slots, k, k_rope):
    """Write both BF16 components with one slot lookup per input row."""
    _store_dsa_kv_kernel[(slots.numel(),)](latent, rope, slots, k, k_rope)

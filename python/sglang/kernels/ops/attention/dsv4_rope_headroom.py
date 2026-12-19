"""RoPE rows a DeepSeek-V4/V4.1 model keeps past `max_position_embeddings`.

`max_position_embeddings` is the last position the model knows, but a
speculative decode verifies `gamma + 1` slots ahead of a request's last token.
A request admitted at `--context-length` therefore asks the RoPE table for the
row at `max_position_embeddings` itself, which a table built with exactly
`max_position_embeddings` rows does not have -- that gather triggers
`vectorized_gather_kernel`'s device-side assert.

Keeping `POSITION_HEADROOM` rows makes the edge row a real position. DSpark's
block size up to 7 (an 8-slot verify window) stays inside the table, and
`rope_rows()` still clamps any window that ever grows past it.

This module stays free of torch/triton imports: the server argument hook
imports it while arguments are parsed, before any device is initialized.
"""

POSITION_HEADROOM = 8


def require_headroom(verify_window: int) -> None:
    """Reject a verify window the RoPE table has no headroom for."""

    if verify_window > POSITION_HEADROOM:
        raise ValueError(
            f"A DSpark verify window of {verify_window} slots exceeds the "
            f"{POSITION_HEADROOM} rows of RoPE headroom kept past "
            f"--context-length: the last slot would read the final table row "
            f"instead of its own position. Lower --speculative-dspark-block-size "
            f"to at most {POSITION_HEADROOM - 1} or raise POSITION_HEADROOM."
        )

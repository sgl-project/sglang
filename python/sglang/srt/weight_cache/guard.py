# SPDX-License-Identifier: Apache-2.0
"""The guard of every operation that writes, frees or moves model weights."""

from sglang.srt.runtime_context import get_model


def assert_weight_cache_inactive(op: str) -> None:
    """Refuse ``op`` while the weight cache is active: the model weights are the
    daemon's, shared with every engine attached to it, so changing them in place
    would change them for all of them."""
    mode = get_model().weight_cache_mode
    if mode != "off":
        raise RuntimeError(
            f"[weight_cache] {op} is not supported while the weight cache is "
            f"active (--weight-cache-mode {mode}): model weights are shared with "
            "the daemon and every co-attached engine, so changing them in place "
            "would corrupt them all. Restart with --weight-cache-mode off to use "
            "this operation."
        )

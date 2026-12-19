# SPDX-License-Identifier: Apache-2.0
"""Request-level seamless VAE edges: the ``vae_seamless`` field of a request."""

VAE_SEAMLESS_CHOICES = ("x", "y", "xy")

# (wrap top/bottom, wrap left/right)
SeamlessAxes = tuple[bool, bool]
NOT_SEAMLESS: SeamlessAxes = (False, False)


def parse_vae_seamless(value: str | None) -> SeamlessAxes:
    """``"x"`` wraps the left and right edges, ``"y"`` the top and bottom ones."""
    if value is None:
        return NOT_SEAMLESS
    if value not in VAE_SEAMLESS_CHOICES:
        raise ValueError(
            f"vae_seamless must be one of {VAE_SEAMLESS_CHOICES}, got {value!r}"
        )
    return "y" in value, "x" in value

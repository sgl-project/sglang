# SPDX-License-Identifier: Apache-2.0
"""1-launch FlyDSL indexed multinomial sampler from FP32 [B, stride, 200064] probabilities."""

from .host import multinomial_indexed, warmup_multinomial_indexed

__all__ = ["multinomial_indexed", "warmup_multinomial_indexed"]

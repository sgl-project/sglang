# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Make an mlx-lm model compute attention in the KV cache dtype.

With ``--kv-cache-dtype bf16`` the cache stores bf16 while the projections
still produce the checkpoint dtype (float32 for this MiniCPM5 MoE export,
whose quantization scales are float32).  MLX resolves the mixed dtypes by
promoting keys/values back to float32 inside every
``mx.fast.scaled_dot_product_attention`` call, i.e. the whole cached prefix
is converted once per layer per step: ~3x the cost of native bf16 attention
at 32k context, which defeats the point of halving the cache.

The decode path lives in ``MLXAttentionWrapper`` and casts queries itself.
Prefill runs through the model's own attention, and mlx-lm models bind
``scaled_dot_product_attention`` at import time — so the module global is
the one hook that reaches every model without editing it.  The wrapper is a
no-op whenever queries and cached K/V already agree, which is every model
that loads in bf16/fp16: it only fires for an explicit KV dtype override.
"""

from __future__ import annotations

import importlib
import logging

import mlx.core as mx

logger = logging.getLogger(__name__)

# Marker attribute stored on patched modules, so repeat installs are no-ops
# and tests can assert the hook is present.
_HOOK_ATTR = "_sglang_attention_compute_dtype"


def install_attention_compute_dtype(model_type: str, dtype: mx.Dtype) -> bool:
    """Patch ``mlx_lm.models.<model_type>``'s SDPA to run in *dtype*.

    Returns whether the model's attention will now compute in the cache
    dtype.  A model whose attention does not import
    ``scaled_dot_product_attention`` from ``mlx_lm.models.base`` cannot be
    hooked; the caller keeps the (correct but slower) promoting path and
    should say so once at startup.
    """
    module_name = f"mlx_lm.models.{model_type}"
    try:
        module = importlib.import_module(module_name)
    except Exception:
        logger.warning(
            "Cannot import %s to install the attention dtype hook; attention "
            "stays in the model dtype.",
            module_name,
            exc_info=True,
        )
        return False

    installed = getattr(module, _HOOK_ATTR, None)
    if installed is not None:
        if installed != dtype:
            logger.warning(
                "%s already computes attention in %s; ignoring the later "
                "request for %s (one process serves one KV dtype).",
                module_name,
                installed,
                dtype,
            )
        return installed == dtype

    original = getattr(module, "scaled_dot_product_attention", None)
    if not callable(original):
        logger.warning(
            "%s does not bind scaled_dot_product_attention; with "
            "--kv-cache-dtype=%s each attention call promotes the cached "
            "prefix back to the model dtype (correct, but slower at long "
            "context).",
            module_name,
            dtype,
        )
        return False

    def cast_scaled_dot_product_attention(
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        cache=None,
        scale: float = 1.0,
        mask=None,
        **kwargs,
    ):
        if keys.dtype != queries.dtype:
            # Attention arithmetic runs in the cache dtype; the projection
            # output (and the O projection after it) keep the model dtype.
            queries = queries.astype(keys.dtype)
        return original(queries, keys, values, cache, scale, mask, **kwargs)

    module.scaled_dot_product_attention = cast_scaled_dot_product_attention
    setattr(module, _HOOK_ATTR, dtype)
    logger.info(
        "Attention in %s computes in the KV cache dtype %s", module_name, dtype
    )
    return True

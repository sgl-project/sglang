"""Constrained-decoding / grammar kernels (Triton).

The Triton kernels migrated here live in this package
(``sglang.kernels.ops.grammar.<module>``); import them from there. Their
``KernelSpec`` metadata is registered below for inventory (backend = Triton).
"""

from sglang.kernels.registry import _register_op
from sglang.kernels.spec import KernelBackend

# (module, public_fn) migrated from constrained/triton_ops.
_TRITON_KERNELS = [
    ("bitmask_ops", "apply_token_bitmask_inplace_triton"),
    ("token_filter_ops", "set_token_filter_triton"),
    ("trie_mask", "materialize_sparse_mask"),
    ("trie_mask", "mask_sparse_prefix_logits"),
]
for _mod, _fn in _TRITON_KERNELS:
    _register_op(f"grammar.{_fn}", KernelBackend.TRITON, module=_mod)
del _mod, _fn

__all__ = []

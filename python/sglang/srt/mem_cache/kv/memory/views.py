"""Public layout view types.

A view is one sub-pool's per-layer storage in one layout. Code outside the KV
package may check a view's type (a backend asserting the layouts it serves),
never a pool class. A view's per-layer methods take the layer id the router's
`KVLayer.view_layer_id` names.
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Literal, NamedTuple, Optional

if TYPE_CHECKING:
    import torch


class KVLayoutView(abc.ABC):
    """Per-layer token KV storage."""

    token_origins: Optional[torch.Tensor] = None


class MHAKVView(KVLayoutView):
    """Separate K and V buffers per layer."""


class MLAKVView(KVLayoutView):
    """One latent buffer per layer. ``set_mla_kv_buffer`` and
    ``get_mla_kv_buffer`` take ``layer_id_override``, so a caller need not
    rewrite ``RadixAttention.layer_id`` to address the view's layer."""

    storage_rank_replicated = True


class LabeledCpuCopy(NamedTuple):
    """A static sub-pool's CPU backup with one label row per saved slot."""

    layers: list
    labels: list[torch.Tensor]


class LabelViewSpec(NamedTuple):
    """Physical rows exposed for labeling by this implementation."""

    rows: Literal["separate_kv", "latent", "indexed_latent"]
    cpu_copy: Literal["none", "kv_chunks", "latent_chunks"] = "none"
    packed_fp4: bool = False


def label_view_spec(view: object) -> LabelViewSpec | None:
    """Only a concrete implementation can opt in. Subclasses may repack rows."""
    declared = vars(type(view))
    spec = declared.get("kv_label_view")
    if not isinstance(spec, LabelViewSpec) or "kv_label_routing" in declared:
        return None
    if spec.rows == "separate_kv":
        if (
            isinstance(view, MHAKVView)
            and getattr(view, "kv_cache_layout", None) is not None
        ):
            return spec
    elif isinstance(view, MLAKVView):
        if spec.rows == "latent" or (
            spec.rows == "indexed_latent"
            and getattr(view, "index_kpool", None) is not None
        ):
            return spec
    return None


def label_routing(pool: object) -> Literal["attention_only", "full_and_window"] | None:
    """A wrapper declares its token routes independently of its children."""
    declared = vars(type(pool))
    kind = declared.get("kv_label_routing")
    if "kv_label_view" in declared or kind not in ("attention_only", "full_and_window"):
        return None
    return kind

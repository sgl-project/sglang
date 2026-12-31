"""Shared module-site protocol for request-scoped diffusion fast paths."""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable, Iterator
from typing import Any

from torch import nn

from sglang.kernels.ops.diffusion.common.platform import platform_key

logger = logging.getLogger(__name__)

RejectReason = Callable[[nn.Module], str | None]


class QualityGatedFusion:
    """Track and toggle one family of opt-in fusion sites.

    The marker metadata describes the model attribute(s) owned by a site. The
    enabled flag remains a plain module attribute so compiled model forwards
    can read it without depending on this helper object. ``reject_reason``
    holds the static guards :meth:`mount` checks on every marked site.
    """

    __slots__ = ("enabled_attr", "marker_attr", "name", "reject_reason")

    def __init__(
        self,
        *,
        name: str,
        marker_attr: str,
        enabled_attr: str,
        reject_reason: RejectReason | None = None,
    ) -> None:
        self.name = name
        self.marker_attr = marker_attr
        self.enabled_attr = enabled_attr
        self.reject_reason = reject_reason

    def mark(self, module: nn.Module, metadata: Any = True) -> None:
        setattr(module, self.marker_attr, metadata)
        setattr(module, self.enabled_attr, False)

    def metadata(self, module: nn.Module, default: Any = None) -> Any:
        return getattr(module, self.marker_attr, default)

    def is_enabled(self, module: nn.Module) -> bool:
        return bool(getattr(module, self.enabled_attr, False))

    def iter_sites(self, root: nn.Module) -> Iterator[nn.Module]:
        for module in root.modules():
            if hasattr(module, self.marker_attr):
                yield module

    def mount(self, root: nn.Module) -> bool:
        """Enable every eligible site, or leave the whole family disabled."""
        sites = list(self.iter_sites(root))
        if not sites:
            return False

        # Weights and devices can change between mounts; cache only the message.
        rejected_attr = f"{self.enabled_attr}_last_rejection"

        if self.reject_reason is not None:
            for site in sites:
                reason = self.reject_reason(site)
                if reason is None:
                    continue
                self._set_enabled(sites, False)
                rejection = (type(site).__name__, reason)
                if getattr(root, rejected_attr, None) != rejection:
                    setattr(root, rejected_attr, rejection)
                    logger.info(
                        "%s: %s site failed static guards (%s); keeping the "
                        "whole model on the reference path",
                        self.name,
                        *rejection,
                    )
                return False

        setattr(root, rejected_attr, None)
        self._set_enabled(sites, True)
        return True

    def unmount(self, root: nn.Module) -> None:
        self._set_enabled(self.iter_sites(root), False)

    def _set_enabled(
        self, sites: Iterator[nn.Module] | list[nn.Module], enabled: bool
    ) -> None:
        for site in sites:
            setattr(site, self.enabled_attr, enabled)


def is_unquantized_linear(linear: Any) -> bool:
    """True iff ``linear`` carries plain, unquantized weights."""
    # Quantized checkpoints can leave selected layers unquantized via their
    # exclude list; keep every layer of a quantized model on the reference
    # path (all-or-nothing would reject the model anyway).
    if getattr(linear, "quant_config", None) is not None:
        return False
    quant_method = getattr(linear, "quant_method", None)
    if quant_method is None:
        # Plain nn.Linear has no quant_method.
        return True
    from sglang.multimodal_gen.runtime.layers.linear import UnquantizedLinearMethod

    return isinstance(quant_method, UnquantizedLinearMethod)


class LinearQualityGatedFusion(QualityGatedFusion):
    """CUDA-only quality-gated fusion that caches per-linear static verdicts."""

    __slots__ = ("verdicts",)

    def __init__(
        self,
        *,
        name: str,
        marker_attr: str,
        enabled_attr: str,
        verdicts: weakref.WeakKeyDictionary,
        reject_reason: RejectReason | None = None,
    ) -> None:
        super().__init__(
            name=name,
            marker_attr=marker_attr,
            enabled_attr=enabled_attr,
            reject_reason=reject_reason,
        )
        self.verdicts = verdicts

    def mark(self, module: nn.Module, metadata: Any = True) -> None:
        if platform_key() in ("npu", "musa"):
            return
        super().mark(module, metadata)

    def mount(self, root: nn.Module) -> bool:
        self.verdicts.clear()
        return super().mount(root)

    def unmount(self, root: nn.Module) -> None:
        self.verdicts.clear()
        super().unmount(root)

# SPDX-License-Identifier: Apache-2.0
"""Zero-byte placeholder modules returned by component loaders when startup
weight loading is skipped (``--skip-dit-load``, ``--vae-load-mode none``).

Returning an empty ``nn.Module`` stub from the loader keeps every downstream
pipeline invariant intact (non-None module attributes, ``forward`` signature for
kwarg filtering, zero-parameter residency/offload no-ops, and config
initialization inside the loader itself) while failing loudly with an explicit
error if any request actually invokes the skipped component.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn

from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType

SKIP_DIT_LOAD_UNSUPPORTED_REQUEST_ERROR = (
    "Server started with --skip-dit-load has no DiT loaded and only supports "
    "rollout requests with rollout=True, rollout_stop_step_index=-1, and "
    "rollout_return_generated_output=False"
)
SKIP_VAE_LOAD_UNSUPPORTED_REQUEST_ERROR = (
    "Server started with --vae-load-mode none has no VAE loaded and only "
    "supports rollout requests with rollout=True and "
    "rollout_return_generated_output=False"
)
SKIP_VAE_DECODER_LOAD_UNSUPPORTED_REQUEST_ERROR = (
    "Server started with --vae-load-mode encoder_only has no VAE decoder loaded "
    "and only supports rollout requests with rollout=True and "
    "rollout_return_generated_output=False"
)
SKIP_VAE_LOAD_ENCODING_UNSUPPORTED_ERROR = (
    "Server started with --vae-load-mode none has no VAE loaded and cannot "
    "encode conditioning or reference media; use --vae-load-mode encoder_only "
    "to keep the VAE encoder loaded"
)

SKIP_LOAD_CLIENT_ERROR_MESSAGES: tuple[str, ...] = (
    SKIP_DIT_LOAD_UNSUPPORTED_REQUEST_ERROR,
    SKIP_VAE_LOAD_UNSUPPORTED_REQUEST_ERROR,
    SKIP_VAE_DECODER_LOAD_UNSUPPORTED_REQUEST_ERROR,
    SKIP_VAE_LOAD_ENCODING_UNSUPPORTED_ERROR,
)


class SkipLoadUnsupportedRequestError(RuntimeError):
    """Raised when a request attempts to execute a component skipped at startup."""


class SkippedComponentStub(nn.Module):
    """Base class for zero-parameter component stubs created when weight loading is skipped."""

    def __init__(self, component_name: str) -> None:
        super().__init__()
        self.component_name = component_name

    def raise_unavailable(self, *, stage_role: RoleType | None = None) -> None:
        raise SkipLoadUnsupportedRequestError(
            f"Component {self.component_name!r} was skipped at startup and cannot be executed"
        )


def is_skipped_component(module: Any) -> bool:
    return isinstance(module, SkippedComponentStub)


def is_encoder_only_vae(module: Any) -> bool:
    return (
        getattr(module, "encoder", None) is not None
        and getattr(module, "decoder", None) is None
        and getattr(module, "checkpoint_key_filter", None) is not None
    )


def has_skipped_dit(modules: Mapping[str, Any]) -> bool:
    return any(isinstance(module, SkippedDiTStub) for module in modules.values())


def _bound_forward_signature(model_cls: type) -> inspect.Signature | None:
    forward = getattr(model_cls, "forward", None)
    if forward is None:
        return None
    try:
        sig = inspect.signature(inspect.unwrap(forward))
    except (TypeError, ValueError):
        return None
    params = list(sig.parameters.values())
    if params and params[0].name == "self":
        sig = sig.replace(parameters=params[1:])
    return sig


class SkippedDiTStub(SkippedComponentStub):
    """Zero-byte DiT stub that preserves ``model_cls.forward``'s signature and
    arch config while rejecting any actual denoising forward."""

    def __init__(
        self,
        component_name: str,
        model_cls: type | None = None,
        config: Any = None,
    ) -> None:
        super().__init__(component_name=component_name)
        self.model_cls = model_cls
        self.config = config
        self.sglang_config = config
        stub_sig = (
            _bound_forward_signature(model_cls) if model_cls is not None else None
        )

        def _skipped_forward(*args: Any, **kwargs: Any) -> Any:
            self.raise_unavailable(stage_role=RoleType.DENOISER)

        if stub_sig is not None:
            _skipped_forward.__signature__ = stub_sig  # type: ignore[attr-defined]
        # Per-instance callable so DenoisingStage's id-keyed signature cache never
        # mixes signatures across different model classes.
        self.forward = _skipped_forward  # type: ignore[assignment]

    def raise_unavailable(self, *, stage_role: RoleType | None = None) -> None:
        del stage_role
        raise SkipLoadUnsupportedRequestError(SKIP_DIT_LOAD_UNSUPPORTED_REQUEST_ERROR)


class SkippedVAEStub(SkippedComponentStub):
    """Zero-byte VAE stub that keeps arch metadata readable while rejecting any
    encode or decode call with an explicit client-facing error."""

    use_parallel_decode: bool = False
    parallel_tiling: bool = False

    def __init__(
        self,
        component_name: str,
        config: Any = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(component_name=component_name)
        self.config = config
        self.sglang_config = config
        self._stub_dtype = dtype

    @property
    def dtype(self) -> torch.dtype:
        return self._stub_dtype

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def raise_unavailable(self, *, stage_role: RoleType | None = None) -> None:
        if stage_role == RoleType.DECODER:
            raise SkipLoadUnsupportedRequestError(
                SKIP_VAE_LOAD_UNSUPPORTED_REQUEST_ERROR
            )
        raise SkipLoadUnsupportedRequestError(SKIP_VAE_LOAD_ENCODING_UNSUPPORTED_ERROR)

    def encode(self, *args: Any, **kwargs: Any) -> Any:
        self.raise_unavailable(stage_role=RoleType.ENCODER)

    def decode(self, *args: Any, **kwargs: Any) -> Any:
        self.raise_unavailable(stage_role=RoleType.DECODER)

    tiled_encode = encode_base = encode
    tiled_decode = decode_base = decode_image_raw = forward = decode

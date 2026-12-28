# SPDX-License-Identifier: Apache-2.0
"""Bind a forward provider to a loaded model without replacing runner dispatch."""

from __future__ import annotations

import functools
from typing import Any, Callable

import msgspec

from sglang.kernels.plugin_kernels.megakernel.spec import PlatformPreparationView
from sglang.srt.plugins.model_forward import (
    BuiltModelForward,
    ForwardBuildContext,
    ModelForwardSpec,
    SupportsForwardPlanning,
    SupportsPoolLayout,
    SupportsPreparation,
)


class ForwardSelection(msgspec.Struct, frozen=True):
    name: str
    architecture: str
    target: str
    path: str
    api_version: int
    has_request_validator: bool | None = None


class InstalledForward(msgspec.Struct, frozen=True):
    built: BuiltModelForward
    pool_layout: Any
    mlp_sync_cohort_metadata: bool

    def prepare(self, runner) -> None:
        if isinstance(self.built, SupportsPreparation):
            self.built.prepare(
                PlatformPreparationView(
                    token_to_kv_pool=runner.token_to_kv_pool,
                    req_to_token_pool=runner.req_to_token_pool,
                    attn_backend=runner.attn_backend,
                )
            )


class ForwardBuild(msgspec.Struct, frozen=True):
    spec: ModelForwardSpec
    context: ForwardBuildContext
    selection: ForwardSelection

    def build(self, runner) -> tuple[InstalledForward, dict[str, Any]]:
        built = self.spec.build(
            runner.model, runner.model_config.hf_config, self.context
        )
        if self.spec.selective:
            if not isinstance(built, SupportsForwardPlanning) or not callable(
                built.plan
            ):
                raise TypeError(
                    "A selective forward provider must implement plan(batch)"
                )
        elif not callable(built.forward):
            raise TypeError("A complete forward provider must implement forward()")

        layout = built.pool_layout if isinstance(built, SupportsPoolLayout) else None
        if layout is not None:
            from sglang.srt.platforms import current_platform

            if self.spec.selective or runner.spec_algorithm.is_speculative():
                raise ValueError(
                    "Custom forward pools cannot be shared with fallback or draft forwards"
                )
            current_platform.activate_megakernel_pool_layout(layout)
        installed = InstalledForward(built, layout, self.spec.mlp_sync_cohort_metadata)
        return installed, {
            "selection": self.selection,
            "selective": self.spec.selective,
            "preparation": isinstance(built, SupportsPreparation),
            "cohort": installed.mlp_sync_cohort_metadata,
            "pool layout": (type(layout).__module__, type(layout).__qualname__),
        }

    def stage_dispatch(self, model, installed: InstalledForward) -> Callable[[], None]:
        original = model.forward
        built = installed.built
        # Graph runners inspect the signature, including pp_proxy_tensors.
        if self.spec.selective:
            assert isinstance(built, SupportsForwardPlanning)
            plan = built.plan

            @functools.wraps(original)
            def forward(*args, **kwargs):
                batch = args[2] if len(args) > 2 else kwargs["forward_batch"]
                selected = plan(batch)
                run = original if selected is None else selected
                return run(*args, **kwargs)
        else:
            run = built.forward

            @functools.wraps(original)
            def forward(*args, **kwargs):
                return run(*args, **kwargs)

        def publish():
            model.forward = forward
            model.__dict__["_model_forward"] = installed

        return publish


def installed_forward(model) -> InstalledForward | None:
    return None if model is None else model.__dict__.get("_model_forward")

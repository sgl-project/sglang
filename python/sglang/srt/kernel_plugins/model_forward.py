# SPDX-License-Identifier: Apache-2.0
"""Bind the ROCm model forward provider to its target and draft."""

from __future__ import annotations

import logging
from typing import Any

import torch

from sglang.kernels.plugin_kernels.megakernel.spec import BuildContext
from sglang.srt.kernel_plugins.megakernel.binding import (
    _InstalledMegakernel,
    _model_disable_reasons,
    _offered_entries,
    _stage_forward,
    _tokens_per_request,
)
from sglang.srt.kernel_plugins.megakernel.lifecycle import (
    MegakernelBuild,
    PlatformBinding,
    _local_phase,
    load_selected_megakernel,
)
from sglang.srt.kernel_plugins.megakernel.validation import (
    deadline_s,
    requirement_reasons,
)
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import get_device, get_exec, get_parallel, get_spec
from sglang.srt.speculative.dspark_components.dspark_config import (
    get_dspark_sample_from_anchor,
)

logger = logging.getLogger(__name__)


class _ForwardBatchView:
    """Passes the provider the ``ForwardBatch`` itself instead of step views."""

    def prefill_view(self) -> None:
        return None

    def forward_view(self, forward_batch: Any) -> Any:
        return forward_batch

    def assert_live(self) -> None:
        """No captured buffers to check."""


class ModelForwardBinding(PlatformBinding):
    """The target registration builds both roles, including sampler-only drafts."""

    flag = "--model-forward-backend"

    def plan(self, model_runner) -> MegakernelBuild[_InstalledMegakernel]:
        is_draft = model_runner.is_draft_worker
        hf_config = model_runner.model_config.hf_config

        def preflight():
            spec = load_selected_megakernel(model_runner.server_args)
            if spec is None:
                raise ValueError("model forward worker has no launch selection")
            if spec.prepare is not None:
                raise ValueError(f"{spec.name} has a prepare hook, which would not run")
            # A provider can opt into a graph body on its own spec subclass.
            prefill_graph = not is_draft and getattr(spec, "prefill_graph", False)
            if not is_draft:
                graph = get_exec().graph.cuda_graph_config
                reasons = requirement_reasons(
                    spec=spec,
                    hf_config=hf_config,
                    tp_size=get_parallel().tp_size,
                    graph=graph,
                )
                reasons += _model_disable_reasons(
                    spec=spec, model=model_runner.model, hf_config=hf_config
                )
                if (
                    not prefill_graph
                    and graph is not None
                    and graph.prefill.backend in (Backend.BREAKABLE, Backend.FULL)
                ):
                    reasons.append(
                        f"prefill graphs require a prefill body from {spec.name}"
                    )
                if reasons:
                    raise ValueError("; ".join(reasons))

            tokens = _tokens_per_request()
            if (
                is_draft
                and get_spec().speculative_algorithm == "DSPARK"
                and get_dspark_sample_from_anchor(hf_config)
            ):
                tokens -= 1
            context = BuildContext(
                widths=tuple(range(tokens, spec.max_rows + 1, tokens)),
                tokens_per_request=tokens,
                deadline_s=deadline_s(get_device().watchdog_timeout),
            )
            return spec, context, prefill_graph

        spec, context, prefill_graph = _local_phase("model validation", preflight)

        def bind(built):
            entries_only = (
                is_draft
                and spec.max_rows > 0
                and not built.widths
                and bool(_offered_entries(built))
            )
            return _InstalledMegakernel(
                built=built,
                binding=_ForwardBatchView(),
                prepare=None,
                entries_only=entries_only,
            )

        def stage_dispatch(installed):
            logger.info("Binding %s (%s)", spec.name, "draft" if is_draft else "target")
            return _stage_forward(
                model_runner,
                spec=spec,
                installed=installed,
                prefill_graph=prefill_graph,
                is_capturing=torch.cuda.is_current_stream_capturing,
            )

        return MegakernelBuild(
            spec=spec, context=context, bind=bind, stage_dispatch=stage_dispatch
        )

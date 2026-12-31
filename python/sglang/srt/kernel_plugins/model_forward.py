# SPDX-License-Identifier: Apache-2.0
"""Install the --model-forward-backend provider on the target and its draft."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable

import torch

from sglang.kernels.plugin_kernels.megakernel.spec import BuildContext
from sglang.srt.kernel_plugins.megakernel import load_selected_oot_megakernel
from sglang.srt.kernel_plugins.nvidia.binding import (
    _CaptureCheck,
    _decode_graphs_enabled,
    _Dispatch,
    _gather_tp,
    _install_prefill_body,
    _InstalledMegakernel,
    _model_disable_reasons,
    _offered_entries,
    _requirement_reasons,
    _tokens_per_request,
    check_build,
    deadline_s,
)
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import get_device, get_exec, get_spec
from sglang.srt.speculative.dspark_components.dspark_config import (
    get_dspark_sample_from_anchor,
)

if TYPE_CHECKING:
    from transformers import PretrainedConfig

logger = logging.getLogger(__name__)


class _ModelForwardBinding:
    """Passes the provider the ``ForwardBatch`` itself instead of step views."""

    def prefill_view(self) -> None:
        return None

    def forward_view(self, forward_batch: Any) -> Any:
        return forward_batch

    def assert_live(self) -> None:
        """No captured buffers to check."""


def install_model_forward(
    *,
    model: torch.nn.Module,
    hf_config: PretrainedConfig,
    capture_tail_hooks: list[Callable[..., None]],
    is_draft: bool,
    server_args: Any,
) -> None:
    """Collective: every TP rank installs the provider, or every rank raises."""

    def select():
        spec = load_selected_oot_megakernel(server_args)
        if spec.prepare is not None:
            raise ValueError(f"{spec.name} has a prepare hook, which would not run")
        # the spec's checks describe the target; its build validates the draft
        if not is_draft:
            reasons = _requirement_reasons(spec=spec, hf_config=hf_config)
            reasons += _model_disable_reasons(
                spec=spec, model=model, hf_config=hf_config
            )
            graph = get_exec().graph.cuda_graph_config
            if (
                not spec.prefill_graph
                and graph is not None
                and graph.prefill.backend in (Backend.BREAKABLE, Backend.FULL)
            ):
                # these capture the layer module, which runs SGLang's layers
                reasons.append(
                    f"prefill graphs require a prefill body from {spec.name}"
                )
            if reasons:
                raise ValueError("; ".join(reasons))
        return spec

    def build():
        deadline = deadline_s(get_device().watchdog_timeout)
        return spec.build(model, hf_config, BuildContext(widths, tokens, deadline))

    spec = _on_every_rank(select)
    tokens = _tokens_per_request()
    # an anchor-sampling draft runs one row fewer than the target verifies
    if (
        is_draft
        and get_spec().speculative_algorithm == "DSPARK"
        and get_dspark_sample_from_anchor(hf_config)
    ):
        tokens -= 1
    widths = tuple(range(tokens, spec.max_rows + 1, tokens))
    built = _on_every_rank(build)
    # a draft may supply only a sampler; max_rows=0 plans steps without listing widths
    entries_only = (
        is_draft
        and spec.max_rows > 0
        and not built.widths
        and bool(_offered_entries(built))
    )
    check_build(spec, built, widths, entries_only=entries_only)
    binding = _ModelForwardBinding()
    dispatch = _Dispatch(built=built, original=model.forward, binding=binding)
    if spec.prefill_graph and not is_draft:
        _install_prefill_body(model, spec=spec, dispatch=dispatch)
    model.forward = dispatch.wrapped()
    if _decode_graphs_enabled():
        capture_tail_hooks.append(
            _CaptureCheck(spec=spec, dispatch=dispatch, entries_only=entries_only)
        )
    model.__dict__["_megakernel"] = _InstalledMegakernel(
        built=built, binding=binding, prepare=None
    )
    model._derived_weight_cache_error = (
        f"Online weight updates are unsupported by {spec.name}"
    )
    logger.info("Installed %s (%s)", spec.name, "draft" if is_draft else "target")


def _on_every_rank(stage: Callable[[], Any]) -> Any:
    """Run ``stage``, then raise on every TP rank if it failed on any."""
    value = failure = None
    try:
        value = stage()
    except Exception as exc:
        failure = exc
    errors = _gather_tp(None if failure is None else repr(failure))
    if any(errors):
        raise ValueError(f"model forward failed across TP ranks: {errors}") from failure
    return value

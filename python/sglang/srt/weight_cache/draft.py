# SPDX-License-Identifier: Apache-2.0
"""Speculative decoding drafts in unified weight snapshot loading (#50943).

Under SnapshotLoader, target and draft models are two independent snapshot
loads, each with its own LoadSpec (role="target" vs role="draft"), export,
install, and validator attestation. After both load, the engine's draft worker
performs its normal target-to-draft wiring (such as EagleDraftWorker's
init_token_map / init_lm_head), just as after a raw checkpoint load.

The drafts of EAGLE, EAGLE3, NEXTN (MTP), and STANDALONE are supported; NGRAM
has no draft model. ``unsupported_reason`` names what is refused, and why.
"""

from __future__ import annotations

import contextlib
import dataclasses
from typing import Any, Optional

# Algorithms whose draft the cache daemon and snapshot loaders support (NEXTN is
# EAGLE's MTP alias), and the one without a draft model.
_SERVED = ("EAGLE", "EAGLE3", "NEXTN", "STANDALONE")
_NO_DRAFT = ("NGRAM",)


def _check_unsupported(
    *,
    algorithm: Optional[str],
    enable_multi_layer_eagle: bool,
    pp_size: int,
    nnodes: int,
) -> Optional[str]:
    if algorithm is None:
        return None
    name = str(algorithm).upper()
    if name in _NO_DRAFT:
        return None
    if name not in _SERVED:
        return (
            f"--speculative-algorithm {name}: weight snapshots serve "
            f"{', '.join(_SERVED)} only"
        )
    if name != "STANDALONE" and enable_multi_layer_eagle:
        return (
            "--enable-multi-layer-eagle: weight snapshots serve one draft "
            "model, not one per step"
        )
    if pp_size > 1:
        return (
            "speculative decoding with --pp-size > 1: a draft on the last "
            "stage reads the target's embedding from checkpoint files"
        )
    if nnodes > 1:
        return "speculative decoding with --nnodes > 1: not tested yet"
    return None


def unsupported_reason(server_args) -> Optional[str]:
    """Why weight snapshots cannot serve this speculative decoding setup (None:
    they can). Checked when server arguments are resolved and by the daemon."""
    from sglang.srt.arg_groups.model_override_base import resolving_view

    cfg = resolving_view(server_args)
    return _check_unsupported(
        algorithm=cfg.speculative_algorithm,
        enable_multi_layer_eagle=bool(cfg.enable_multi_layer_eagle),
        pp_size=int(cfg.pp_size),
        nnodes=int(cfg.nnodes),
    )


def unsupported_reason_from_context() -> Optional[str]:
    """Same check as ``unsupported_reason``, reading the published runtime
    context (used by ``snapshot_settings()``)."""
    from sglang.srt.runtime_context import get_parallel, get_spec

    spec = get_spec()
    if spec.speculative_algorithm is None:
        return None
    parallel = get_parallel()
    return _check_unsupported(
        algorithm=spec.speculative_algorithm,
        enable_multi_layer_eagle=bool(spec.enable_multi_layer_eagle),
        pp_size=int(parallel.pp_size),
        nnodes=int(parallel.nnodes),
    )


@dataclasses.dataclass
class DraftPlan:
    """How the engine's draft worker for ``algorithm`` builds its draft."""

    algorithm: Any  # SpeculativeAlgorithm

    @property
    def standalone(self) -> bool:
        return self.algorithm.is_standalone()

    def layout(self, server_args, target_model_config):
        """The draft's parallel layout, resolved in the target's scope as the
        worker resolves it (EagleDraftWorker / StandaloneDraftWorker.__init__)."""
        from sglang.srt.configs.draft_parallel import (
            DraftParallelSpec,
            DraftTPExecution,
        )
        from sglang.srt.speculative.draft_parallel import (
            model_draft_parallel_spec,
            resolve_draft_parallel_layout,
        )

        if self.standalone:
            return resolve_draft_parallel_layout(
                DraftParallelSpec(tp_execution=DraftTPExecution.TARGET_LAYOUT)
            )
        from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
            resolve_spec_aux_hidden_state_config,
        )

        aux = resolve_spec_aux_hidden_state_config(
            server_args=server_args,
            model_config=target_model_config,
            spec_algorithm=self.algorithm,
            is_draft_worker=False,
        )
        return resolve_draft_parallel_layout(
            model_draft_parallel_spec(
                aux.draft_model_config, spec_algorithm=self.algorithm
            )
        )

    @contextlib.contextmanager
    def scope(self, layout):
        """The contexts the worker builds and loads its draft in, in the same
        order (EagleDraftWorker / StandaloneDraftWorker.__init__)."""
        from sglang.srt.layers.moe.utils import (
            draft_model_build_scope,
            speculative_moe_a2a_backend_context,
            speculative_moe_backend_context,
        )
        from sglang.srt.speculative.spec_utils import (
            draft_pp_context,
            draft_tp_context,
        )

        if self.standalone:
            contexts = (
                draft_tp_context(layout),
                draft_pp_context(),
                draft_model_build_scope(),
            )
        else:
            contexts = (
                draft_tp_context(layout),
                draft_pp_context(),
                speculative_moe_backend_context(),
                speculative_moe_a2a_backend_context(),
                draft_model_build_scope(),
            )
        with contextlib.ExitStack() as stack:
            for context in contexts:
                stack.enter_context(context)
            yield


def plan_draft(server_args) -> Optional[DraftPlan]:
    """The draft the engine's draft runner loads alongside its target, as
    ``SpeculativeAlgorithm.create_worker`` picks the worker; None when there is
    no draft model. Raises ValueError for a setup weight snapshots cannot serve."""
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    reason = unsupported_reason(server_args)
    if reason is not None:
        raise ValueError(f"Weight snapshots do not support {reason}.")
    name = resolving_view(server_args).speculative_algorithm
    if name is None or str(name).upper() in _NO_DRAFT:
        return None
    algorithm = SpeculativeAlgorithm.from_string(name)
    if algorithm.get_platform_worker_cls() is not None:
        raise ValueError(
            f"Weight snapshots do not support --speculative-algorithm {name} "
            f"on this platform: its own worker builds the draft."
        )
    return DraftPlan(algorithm=algorithm)

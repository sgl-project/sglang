"""Bundled single-layer DSV4 EAGLE, fixed EP4 and native PREBUILT relay.

P fills both target and draft KV through native draft-extend. D retains target
verify and draft-extend graphs; steps=1 executes no independent draft forward.
Neither worker, weights, row table nor KV allocator is replaced at a flip.
"""

import logging

logger = logging.getLogger(__name__)


def config_reject_reason(cfg):
    from sglang.srt.environ import envs

    checks = (
        (cfg.speculative_num_steps != 1, "EAGLE requires --speculative-num-steps 1"),
        (cfg.speculative_eagle_topk != 1, "EAGLE requires --speculative-eagle-topk 1"),
        (
            cfg.speculative_num_draft_tokens != 2,
            "EAGLE requires --speculative-num-draft-tokens 2",
        ),
        (
            cfg.speculative_draft_model_path not in (None, cfg.model_path),
            "EAGLE requires the draft bundled in the target checkpoint",
        ),
        (
            cfg.speculative_moe_a2a_backend not in (None, cfg.moe_a2a_backend),
            "EAGLE requires the target's fixed DeepEP backend for the draft",
        ),
        (cfg.enable_multi_layer_eagle, "EAGLE requires a single-layer draft"),
        (cfg.speculative_adaptive, "EAGLE does not support adaptive speculation"),
        (
            cfg.speculative_use_rejection_sampling,
            "EAGLE local carry does not yet support rejection sampling",
        ),
        (
            envs.SGLANG_SIMULATE_ACC_LEN.get() > 0,
            "EAGLE requires real, not simulated, acceptance",
        ),
        (
            envs.SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH.get(),
            "EAGLE local carry does not support lazy post-verify graphs",
        ),
    )
    return next((reason for rejected, reason in checks if rejected), None)


def worker_for(scheduler):
    algorithm = getattr(scheduler, "spec_algorithm", None)
    if algorithm is None or not getattr(algorithm, "is_eagle", lambda: False)():
        return None
    worker = scheduler.draft_worker
    if worker is None:
        raise RuntimeError("Local EAGLE requires its retained draft worker")
    return worker


def _validate_worker(worker):
    if (
        not worker._hosts_draft
        or worker.draft_worker is None
        or worker.topk != 1
        or worker.speculative_num_steps != 1
        or worker.speculative_num_draft_tokens != 2
        or worker.adaptive_controller is not None
        or worker._post_verify_graphs is not None
    ):
        raise RuntimeError(
            "Local EAGLE requires a fixed single-layer steps1/topk1 draft"
        )
    draft = worker.draft_worker
    target = worker.target_worker.model_runner
    if draft.parallel_layout.local_dp or draft.parallel_layout.attn_tp_size != 1:
        raise RuntimeError("Local EAGLE requires the target-layout attention-TP1 draft")
    if draft.draft_runner.model_config.hf_config.num_nextn_predict_layers != 1:
        raise RuntimeError("Local EAGLE requires one bundled nextn layer")
    if (
        draft.draft_runner.req_to_token_pool is not target.req_to_token_pool
        or draft.draft_runner.token_to_kv_pool_allocator
        is not target.token_to_kv_pool_allocator
    ):
        raise RuntimeError("Local EAGLE must retain the shared request/KV allocator")
    # DSV4's native set_embed_and_head shares Parameters, not module objects.
    # Keep both projection wrappers: their cached output policy is role-local.
    head = draft.draft_runner.model.lm_head
    target_head = target.model.lm_head
    if head.weight is not target_head.weight or head.tp_size != target_head.tp_size:
        raise RuntimeError(
            "Local EAGLE requires shared target LM-head weights and geometry"
        )


def sync_role_state(scheduler, new_role):
    worker = worker_for(scheduler)
    if worker is None:
        return
    from sglang.srt.disaggregation.role_switch.local.role_switch_dsv4 import (
        sync_output_state,
    )
    from sglang.srt.speculative.draft_parallel import (
        model_draft_parallel_spec,
        resolve_draft_parallel_layout,
    )

    _validate_worker(worker)
    draft = worker.draft_worker
    layout = resolve_draft_parallel_layout(
        model_draft_parallel_spec(
            draft.draft_runner.model_config, spec_algorithm=worker.speculative_algorithm
        )
    )
    if layout.local_dp or layout.attn_tp_size != draft.parallel_layout.attn_tp_size:
        raise RuntimeError("Local EAGLE cannot change draft projection geometry")
    draft.parallel_layout = layout
    sync_output_state(draft.draft_runner, new_role)
    logger.info(
        "Local EAGLE role state: role=%s retained draft and shared KV", new_role
    )


def capture_draft_graphs(original, draft):
    """Defer D graphs at P startup; never overwrite a retained graph runner."""
    from sglang.srt.runtime_context import get_disagg, get_spec

    if get_spec().speculative_algorithm != "EAGLE":
        return original(draft)
    if getattr(draft, "_pd_eagle_decode_graph_ready", False):
        return
    if get_disagg().disaggregation_mode == "prefill":
        draft.cuda_graph_runner = None
        draft.cuda_graph_runner_for_draft_extend = None
        return
    return original(draft)


def decode_graphs_ready(scheduler):
    if not scheduler.tp_worker.get_decode_cuda_graph_bs():
        return False
    worker = worker_for(scheduler)
    if worker is None:
        return True
    draft = worker.draft_worker
    return bool(
        getattr(draft, "_pd_eagle_decode_graph_ready", False)
        and draft.cuda_graph_runner_for_draft_extend is not None
        and draft.cuda_graph_runner is None
    )


def ensure_decode_graphs(scheduler, capture_bs):
    scheduler.tp_worker.ensure_decode_cuda_graphs(capture_bs)
    worker = worker_for(scheduler)
    if worker is None or decode_graphs_ready(scheduler):
        return
    if scheduler.disaggregation_mode.value != "decode":
        raise RuntimeError("Local EAGLE graphs must be prepared in decode role")
    from sglang.srt.configs.model_execution import draft_model_scope
    from sglang.srt.disaggregation.role_switch.local.role_switch_dspark import (
        _draft_capture_headroom,
    )
    from sglang.srt.speculative.spec_utils import draft_pp_context, draft_tp_context

    _validate_worker(worker)
    if _draft_capture_headroom(scheduler) < 1.0:
        raise RuntimeError("Insufficient all-rank EAGLE draft graph headroom")
    draft = worker.draft_worker
    with (
        draft_pp_context(),
        draft_tp_context(draft.parallel_layout),
        draft_model_scope(),
    ):
        # CP startup disables decode graphs, so the native shared logits-output
        # factory returned None then. Mirror target ensure_decode_cuda_graphs:
        # materialize this prerequisite once after enabling D, without redoing
        # draft-worker initialization or replacing its retained phase runners.
        if draft.draft_runner.graph_shared_output is None:
            from sglang.srt.model_executor.graph_shared_output import GraphSharedOutput

            draft.draft_runner.graph_shared_output = (
                GraphSharedOutput.create_for_model_runner(draft.draft_runner)
            )
        if draft.draft_runner.graph_shared_output is None:
            raise RuntimeError(
                "Local EAGLE requires the native shared graph-output buffer"
            )
        draft._capture_cuda_graphs()
    if (
        draft.cuda_graph_runner_for_draft_extend is None
        or draft.cuda_graph_runner is not None
    ):
        raise RuntimeError(
            "Local EAGLE steps1 draft-extend CUDA graph capture did not complete"
        )
    draft._pd_eagle_decode_graph_ready = True
    logger.info(
        "Local EAGLE startup-ready: retained target verify and draft-extend graphs"
    )


def own_prefill_metadata(scheduler, req):
    if worker_for(scheduler) is None:
        return
    # Native topk fields can be views into replay outputs. P may run more
    # prefills while this request is parked; retain small independent CPU data.
    for name in (
        "output_topk_p",
        "output_topk_index",
        "hidden_states_tensor",
        "output_dsa_topk_indices",
    ):
        value = getattr(req, name, None)
        if value is not None:
            setattr(req, name, value.detach().cpu().clone())
    validate_carry(scheduler, [req])


def validate_carry(scheduler, reqs):
    worker = worker_for(scheduler)
    if worker is None:
        return
    import torch

    for req in reqs:
        if (
            not req.kv.holds_kv
            or req.kv.req_pool_idx is None
            or len(req.output_ids) != 1
        ):
            raise RuntimeError(
                "Local EAGLE carry must own prefill KV and one bonus token"
            )
        for name in ("output_topk_p", "output_topk_index", "hidden_states_tensor"):
            value = getattr(req, name, None)
            if not isinstance(value, torch.Tensor) or value.numel() == 0:
                raise RuntimeError(f"Local EAGLE carry requires owned {name}")
            if value.device.type != "cpu" or value._base is not None:
                raise RuntimeError(f"Local EAGLE carry requires independent CPU {name}")
        if req.output_topk_p.numel() != 1 or req.output_topk_index.numel() != 1:
            raise RuntimeError("Local EAGLE carry requires one topk state")
        config = worker.draft_worker.draft_runner.model_config
        if req.hidden_states_tensor.numel() != config.spec_hidden_size:
            raise RuntimeError("Local EAGLE carry has an invalid hidden-state width")
        if (
            not torch.isfinite(req.output_topk_p).all()
            or not 0 <= req.output_topk_p.item() <= 1
            or not 0 <= req.output_topk_index.item() < config.vocab_size
        ):
            raise RuntimeError("Local EAGLE carry has invalid topk metadata")


def preflight_ready(scheduler):
    try:
        worker = worker_for(scheduler)
        if worker is None:
            return True
        _validate_worker(worker)
        if scheduler.disaggregation_mode.value == "prefill":
            validate_carry(
                scheduler,
                [
                    req
                    for req in scheduler.disagg_carry_queue
                    if getattr(req, "_pd_decode_owner", None) is None
                ],
            )
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        logger.warning("Local EAGLE preflight refused: %s", exc)
        return False
    return True


def decode_extra_tokens(scheduler):
    worker = worker_for(scheduler)
    if worker is None:
        return 0
    if (
        worker.speculative_num_steps,
        worker.topk,
        worker.speculative_num_draft_tokens,
    ) != (1, 1, 2):
        raise RuntimeError(
            "Local EAGLE decode reserve requires steps1/topk1/draft_tokens2"
        )
    # Current verify and one-result overlap pipeline, independent of timing.
    return 2 * worker.speculative_num_draft_tokens

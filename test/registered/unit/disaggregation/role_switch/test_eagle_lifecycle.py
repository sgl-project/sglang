"""Retained EAGLE lifecycle and native carry relay, without accelerator work."""

from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.role_switch.local import role_switch_eagle as eagle
from sglang.srt.disaggregation.role_switch.local import (
    role_switch_speculative as speculative,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def scheduler_fixture():
    weight = object()
    table, allocator = object(), object()

    def runner():
        return NS(
            model=NS(
                lm_head=NS(weight=weight, tp_size=4),
                logits_processor=NS(
                    do_tensor_parallel_all_gather=True,
                    do_tensor_parallel_all_gather_dp_attn=False,
                    use_attn_tp_group=False,
                    _sharded_verify_eligible=True,
                    input_logprob_processor=NS(chunking_group=object()),
                ),
            ),
            sampler=NS(tp_sync_group=object(), cp_sync_group=object()),
            graph_shared_output=object(),
            req_to_token_pool=table,
            token_to_kv_pool_allocator=allocator,
            model_config=NS(
                hf_config=NS(num_nextn_predict_layers=1),
                spec_hidden_size=8,
                dtype=torch.float32,
                vocab_size=128,
            ),
        )

    target = NS(model_runner=runner(), get_decode_cuda_graph_bs=lambda: [1, 2, 4])
    target.ensure_decode_cuda_graphs = Mock()
    draft = NS(
        draft_runner=runner(),
        parallel_layout=NS(local_dp=False, attn_tp_size=1),
        cuda_graph_runner=None,
        cuda_graph_runner_for_draft_extend=None,
    )
    worker = NS(
        _hosts_draft=True,
        draft_worker=draft,
        target_worker=target,
        topk=1,
        speculative_num_steps=1,
        speculative_num_draft_tokens=2,
        speculative_algorithm=SpeculativeAlgorithm.EAGLE,
        adaptive_controller=None,
        _post_verify_graphs=None,
    )
    return NS(
        spec_algorithm=SpeculativeAlgorithm.EAGLE,
        draft_worker=worker,
        tp_worker=target,
        disaggregation_mode=DisaggregationMode.PREFILL,
        disagg_carry_queue=[],
    )


def request_fixture():
    return NS(
        kv=NS(holds_kv=True, req_pool_idx=3),
        output_ids=[42],
        output_topk_p=torch.tensor([0.7]),
        output_topk_index=torch.tensor([43]),
        hidden_states_tensor=torch.arange(8, dtype=torch.float32),
        output_dsa_topk_indices=None,
    )


def config_fixture():
    return NS(
        speculative_algorithm="EAGLE",
        speculative_num_steps=1,
        speculative_eagle_topk=1,
        speculative_num_draft_tokens=2,
        model_path="bundled",
        speculative_draft_model_path="bundled",
        moe_a2a_backend="deepep",
        speculative_moe_a2a_backend="deepep",
        enable_multi_layer_eagle=False,
        speculative_adaptive=False,
        speculative_use_rejection_sampling=False,
    )


def test_config_accepts_balanced_eagle_and_preserves_dspark_dispatch():
    assert speculative.config_reject_reason(config_fixture()) is None
    s = scheduler_fixture()
    assert speculative.adapter_for(s) is eagle
    assert speculative.decode_extra_tokens(s) == 4
    s.spec_algorithm = SpeculativeAlgorithm.DSPARK
    assert speculative.adapter_for(s) is speculative.role_switch_dspark
    s.spec_algorithm = SpeculativeAlgorithm.NONE
    assert speculative.decode_extra_tokens(s) == 0


@pytest.mark.parametrize(
    "field,value,marker",
    [
        ("speculative_num_steps", 3, "num-steps"),
        ("speculative_eagle_topk", 2, "topk"),
        ("speculative_num_draft_tokens", 4, "draft-tokens"),
        ("speculative_draft_model_path", "external", "bundled"),
        ("speculative_moe_a2a_backend", "none", "DeepEP"),
        ("enable_multi_layer_eagle", True, "single-layer"),
        ("speculative_adaptive", True, "adaptive"),
        ("speculative_use_rejection_sampling", True, "rejection"),
    ],
)
def test_unsupported_eagle_configuration_fails_closed(field, value, marker):
    cfg = config_fixture()
    setattr(cfg, field, value)
    assert marker in eagle.config_reject_reason(cfg)


def test_simulated_acceptance_and_lazy_graphs_rejected():
    from sglang.srt.environ import envs

    with envs.SGLANG_SIMULATE_ACC_LEN.override(2):
        assert "simulated" in eagle.config_reject_reason(config_fixture())
    with envs.SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH.override(True):
        assert "lazy" in eagle.config_reject_reason(config_fixture())


def test_metadata_owns_storage_before_later_prefill_overwrites_outputs():
    s, req = scheduler_fixture(), request_fixture()
    buffers = {}
    for name in ("output_topk_p", "output_topk_index", "hidden_states_tensor"):
        buffers[name] = getattr(req, name).repeat(2, 1)
        setattr(req, name, buffers[name][0])
    req.output_dsa_topk_indices = torch.tensor([1, 2, 3])[1:]
    dsa_buffer = req.output_dsa_topk_indices
    eagle.own_prefill_metadata(s, req)
    for name, buffer in buffers.items():
        expected = buffer[0].clone()
        buffer.fill_(0)
        assert torch.equal(getattr(req, name), expected)
        assert getattr(req, name)._base is None
    dsa_buffer.fill_(0)
    assert req.output_dsa_topk_indices.tolist() == [2, 3]


@pytest.mark.parametrize(
    "field,value",
    [
        ("output_ids", []),
        ("output_ids", [42, 43]),
        ("output_topk_p", None),
        ("output_topk_index", torch.tensor([1, 2])),
        ("hidden_states_tensor", torch.empty(0)),
        ("hidden_states_tensor", torch.ones(4)),
        ("output_topk_p", torch.tensor([float("nan")])),
        ("output_topk_index", torch.tensor([128])),
        ("output_topk_p", torch.tensor([0.7, 0.8])[:1]),
    ],
)
def test_malformed_carry_refused_before_queue_mutation(field, value):
    s, req = scheduler_fixture(), request_fixture()
    setattr(req, field, value)
    s.disagg_carry_queue = [req]
    assert not eagle.preflight_ready(s)
    assert s.disagg_carry_queue == [req]


def test_foreign_allocator_and_missing_kv_are_refused():
    s, req = scheduler_fixture(), request_fixture()
    s.disagg_carry_queue = [req]
    assert eagle.preflight_ready(s)
    req.kv.holds_kv = False
    assert not eagle.preflight_ready(s)
    req.kv.holds_kv = True
    s.draft_worker.draft_worker.draft_runner.token_to_kv_pool_allocator = object()
    assert not eagle.preflight_ready(s)


def test_native_distinct_head_modules_share_weights_not_identity():
    s = scheduler_fixture()
    draft_head = s.draft_worker.draft_worker.draft_runner.model.lm_head
    target_head = s.tp_worker.model_runner.model.lm_head
    assert draft_head is not target_head and draft_head.weight is target_head.weight
    assert eagle.preflight_ready(s)
    draft_head.weight = object()
    assert not eagle.preflight_ready(s)
    draft_head.weight = target_head.weight
    draft_head.tp_size = 1
    assert not eagle.preflight_ready(s)


def test_sync_preserves_shared_resources_and_restores_output_state():
    s = scheduler_fixture()
    worker, draft = s.draft_worker, s.draft_worker.draft_worker
    runner = draft.draft_runner
    head, allocator, table = (
        runner.model.lm_head,
        runner.token_to_kv_pool_allocator,
        runner.req_to_token_pool,
    )
    p_sampler = runner.sampler.tp_sync_group, runner.sampler.cp_sync_group
    singleton = NS(device_group=object())
    with (
        get_context().override_server_args(),
        get_parallel().override(attn_tp_group=singleton),
    ):
        with (
            patch("sglang.srt.speculative.draft_parallel.model_draft_parallel_spec"),
            patch(
                "sglang.srt.speculative.draft_parallel.resolve_draft_parallel_layout",
                return_value=NS(local_dp=False, attn_tp_size=1),
            ),
        ):
            for role in ("decode", "prefill", "decode", "prefill"):
                eagle.sync_role_state(s, role)
                assert s.draft_worker is worker and worker.draft_worker is draft
                assert runner.model.lm_head is head
                assert runner.token_to_kv_pool_allocator is allocator
                assert runner.req_to_token_pool is table
                assert (
                    runner.model.logits_processor.do_tensor_parallel_all_gather_dp_attn
                    == (role == "decode")
                )
                if role == "decode":
                    assert runner.sampler.tp_sync_group is singleton.device_group
                    assert runner.sampler.cp_sync_group is None
                else:
                    assert (
                        runner.sampler.tp_sync_group,
                        runner.sampler.cp_sync_group,
                    ) == p_sampler


def test_prefill_defers_graphs_and_retained_graph_never_recaptures():
    draft = scheduler_fixture().draft_worker.draft_worker
    original = Mock()
    with get_context().override_server_args(
        speculative_algorithm="EAGLE", disaggregation_mode="prefill"
    ):
        eagle.capture_draft_graphs(original, draft)
    original.assert_not_called()
    draft._pd_eagle_decode_graph_ready = True
    retained = object()
    draft.cuda_graph_runner_for_draft_extend = retained
    for role in ("prefill", "decode", "prefill", "decode"):
        with get_context().override_server_args(
            speculative_algorithm="EAGLE", disaggregation_mode=role
        ):
            eagle.capture_draft_graphs(original, draft)
        assert draft.cuda_graph_runner_for_draft_extend is retained
    original.assert_not_called()
    assert draft.cuda_graph_runner_for_draft_extend is retained


def test_target_graph_alone_not_ready_and_steps1_extend_capture_idempotent():
    s = scheduler_fixture()
    s.disaggregation_mode = DisaggregationMode.DECODE
    draft = s.draft_worker.draft_worker
    assert not eagle.decode_graphs_ready(s)
    retained = object()
    draft._capture_cuda_graphs = Mock(
        side_effect=lambda: setattr(
            draft, "cuda_graph_runner_for_draft_extend", retained
        )
    )
    with (
        patch(
            "sglang.srt.disaggregation.role_switch.local.role_switch_dspark._draft_capture_headroom",
            return_value=2,
        ),
        patch(
            "sglang.srt.speculative.spec_utils.draft_tp_context",
            return_value=nullcontext(),
        ),
        patch(
            "sglang.srt.speculative.spec_utils.draft_pp_context",
            return_value=nullcontext(),
        ),
        patch(
            "sglang.srt.configs.model_execution.draft_model_scope",
            return_value=nullcontext(),
        ),
    ):
        eagle.ensure_decode_graphs(s, [1, 2, 4])
        assert eagle.decode_graphs_ready(s)
        eagle.ensure_decode_graphs(s, [1, 2, 4])
    draft._capture_cuda_graphs.assert_called_once()
    assert draft.cuda_graph_runner is None
    assert draft.cuda_graph_runner_for_draft_extend is retained


def test_missing_startup_graph_output_is_created_once_before_capture():
    s = scheduler_fixture()
    s.disaggregation_mode = DisaggregationMode.DECODE
    draft = s.draft_worker.draft_worker
    draft.draft_runner.graph_shared_output = None
    shared = object()

    def capture():
        assert draft.draft_runner.graph_shared_output is shared
        draft.cuda_graph_runner_for_draft_extend = object()

    draft._capture_cuda_graphs = Mock(side_effect=capture)
    with (
        patch(
            "sglang.srt.model_executor.graph_shared_output.GraphSharedOutput.create_for_model_runner",
            return_value=shared,
        ) as create,
        patch(
            "sglang.srt.disaggregation.role_switch.local.role_switch_dspark._draft_capture_headroom",
            return_value=2,
        ),
        patch(
            "sglang.srt.speculative.spec_utils.draft_tp_context",
            return_value=nullcontext(),
        ),
        patch(
            "sglang.srt.speculative.spec_utils.draft_pp_context",
            return_value=nullcontext(),
        ),
        patch(
            "sglang.srt.configs.model_execution.draft_model_scope",
            return_value=nullcontext(),
        ),
    ):
        eagle.ensure_decode_graphs(s, [1, 2, 4])
        eagle.ensure_decode_graphs(s, [1, 2, 4])
    create.assert_called_once_with(draft.draft_runner)
    draft._capture_cuda_graphs.assert_called_once()
    assert eagle.decode_graphs_ready(s)


@pytest.mark.parametrize(
    "headroom,marker", [(0.9, "all-rank"), (2.0, "did not complete")]
)
def test_failed_capture_never_publishes_readiness(headroom, marker):
    s = scheduler_fixture()
    s.disaggregation_mode = DisaggregationMode.DECODE
    draft = s.draft_worker.draft_worker
    draft._capture_cuda_graphs = Mock()
    with (
        patch(
            "sglang.srt.disaggregation.role_switch.local.role_switch_dspark._draft_capture_headroom",
            return_value=headroom,
        ),
        patch(
            "sglang.srt.speculative.spec_utils.draft_tp_context",
            return_value=nullcontext(),
        ),
        patch(
            "sglang.srt.speculative.spec_utils.draft_pp_context",
            return_value=nullcontext(),
        ),
        patch(
            "sglang.srt.configs.model_execution.draft_model_scope",
            return_value=nullcontext(),
        ),
        pytest.raises(RuntimeError, match=marker),
    ):
        eagle.ensure_decode_graphs(s, [1, 2, 4])
    assert not eagle.decode_graphs_ready(s)
    if headroom < 1:
        draft._capture_cuda_graphs.assert_not_called()


def test_native_relay_preserves_bonus_hidden_and_future_payload():
    from sglang.srt.speculative.eagle_disaggregation import (
        build_eagle_disagg_draft_input,
    )

    reqs = [request_fixture(), request_fixture()]
    reqs[1].output_topk_index = torch.tensor([77])
    batch = NS(
        reqs=reqs,
        device="cpu",
        seq_lens=torch.tensor([16384, 32768]),
        req_pool_indices=torch.tensor([3, 7]),
        model_config=NS(hf_config=NS(model_type="deepseek_v4"), vocab_size=128),
    )
    future = Mock()
    with get_context().override_server_args(
        speculative_algorithm="EAGLE",
        speculative_eagle_topk=1,
        speculative_num_steps=1,
        speculative_num_draft_tokens=2,
    ):
        result = build_eagle_disagg_draft_input(batch, torch.tensor([42, 99]), future)
    assert result.bonus_tokens.tolist() == [42, 99]
    assert result.topk_index.flatten().tolist() == [43, 77]
    assert result.hidden_states.shape == (2, 8)
    future.publish.assert_called_once_with(batch.req_pool_indices, batch.seq_lens)
    future.stash.assert_called_once()


class EagleReserveRegression(CustomTestCase):
    def test_reserve_tracks_supported_worker_window_and_rejects_drift(self):
        s = scheduler_fixture()
        self.assertEqual(
            eagle.decode_extra_tokens(s),
            2 * s.draft_worker.speculative_num_draft_tokens,
        )
        for field, value in (
            ("speculative_num_steps", 2),
            ("topk", 2),
            ("speculative_num_draft_tokens", 1),
        ):
            with self.subTest(field=field), patch.object(s.draft_worker, field, value):
                with self.assertRaisesRegex(RuntimeError, "decode reserve"):
                    eagle.decode_extra_tokens(s)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))

"""Exercise GLM compact DP verification with scheduler metadata."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components import dp_attn
from sglang.srt.model_executor import forward_batch_info as fbi
from sglang.srt.speculative.dspark_components import dspark_planner, dspark_worker_v2
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=20, suite="extra-a-test-npu")


def _worker():
    worker = dspark_worker_v2.DSparkWorkerV2.__new__(dspark_worker_v2.DSparkWorkerV2)
    worker.device = torch.device("cpu")
    worker.verify_num_draft_tokens = 9
    worker._compact_attention_dp = True
    worker._draft_is_moe = False
    worker.model_runner = SimpleNamespace(
        device=worker.device,
        attn_backend=SimpleNamespace(needs_cpu_seq_lens=True),
        decode_cuda_graph_runner=SimpleNamespace(
            ragged_verify_mode=True,
            max_bs=8,
            capture_num_tokens=[9, 18, 36],
        ),
    )
    worker._verify_planner = planner = dspark_planner.DSparkVerifyPlanner.__new__(
        dspark_planner.DSparkVerifyPlanner
    )
    planner.model_runner = worker.model_runner
    planner.verify_num_draft_tokens = 9
    planner._ragged_verify_mode = dspark_planner.RaggedVerifyMode.COMPACT
    planner._dynamic_graph_tier = False
    planner._align_verify_tokens_to_graph_tier = False
    planner._is_verify_all = False
    return worker


def _sync_info(bs, *, counts):
    return dp_attn.MLPSyncBatchInfo(
        num_dp_ranks=2,
        tp_size=2,
        cp_size=1,
        num_tokens=bs,
        num_tokens_for_logprob=bs,
        can_run_decode_cuda_graph=True,
        can_run_draft_cuda_graph=True,
        can_run_prefill_cuda_graph=False,
        is_extend_in_batch=False,
        local_can_run_tbo=False,
        local_forward_mode=fbi.ForwardMode.DECODE.value,
        global_num_tokens=counts,
    )


def _sync_batch(info):
    batch = SimpleNamespace(
        forward_mode=fbi.ForwardMode(info.local_forward_mode),
        global_spec_verify_tier_num_tokens=None,
    )
    with envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.override(False):
        dp_attn._update_gather_batch(
            batch,
            info,
            require_mlp_tp_gather=True,
        )
    return batch


@pytest.mark.parametrize(
    ("global_tier_num_tokens", "expected"),
    [([16, 7], 18), ([16, -1], 36)],
)
def test_dp_verify_uses_common_budget(global_tier_num_tokens, expected):
    worker = _worker()
    bs = 2
    busy_batch = _sync_batch(_sync_info(bs, counts=[4, bs]))
    busy_batch.global_spec_verify_tier_num_tokens = global_tier_num_tokens
    planner = worker._verify_planner
    dp_tier_num_tokens = worker._dp_verify_tier_num_tokens(busy_batch)
    lens = torch.full((bs,), 4, dtype=torch.int32)
    with patch.object(planner, "_schedule_verify_lens", return_value=lens):
        busy_layout = planner.schedule_layout(
            req_pool_indices=torch.arange(bs),
            prefix_lens=torch.full((bs,), 32),
            device=worker.device,
            confidence=None,
            budget=12,
            global_num_reqs=max(busy_batch.global_num_tokens),
            dp_tier_num_tokens=dp_tier_num_tokens,
        )
    assert busy_layout.graph_num_tokens == expected
    assert busy_layout.verify_lens.tolist() == [4, 4]


@pytest.mark.parametrize(
    ("dp_size", "attn_dp_size", "pd_mode", "opt_in"),
    [
        (1, 4, "null", None),
        (2, 1, "null", None),
        (1, 4, "prefill", "prefill_cp"),
        (1, 4, "decode", None),
        (1, 4, "null", "dp_spec_prefill_coordination"),
    ],
)
def test_production_glm_dspark_reuses_parallel_and_speculative_validation(
    dp_size, attn_dp_size, pd_mode, opt_in
):
    from sglang.srt.arg_groups.parallel_hook import handle_data_parallelism
    from sglang.srt.arg_groups.speculative_hook import _handle_dspark
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        CudaGraphConfig,
        PhaseConfig,
    )
    from sglang.srt.server_args import ServerArgs

    args = ServerArgs(model_path="dummy")
    args.device = "npu"
    args.speculative_algorithm = "DSPARK"
    args.speculative_draft_model_path = "unused-draft"
    args.speculative_dspark_block_size = 8
    args.speculative_num_draft_tokens = 9
    args.tp_size = 16
    args.dp_size = dp_size
    args.attn_dp_size = attn_dp_size
    args.disaggregation_mode = pd_mode
    if opt_in == "prefill_cp":
        args.enable_prefill_cp = True
        args.cp_strategy = "interleave"
        args.attn_cp_size = 2
    # The generic parallel hook runs after prefill defaults are resolved.
    args.chunked_prefill_size = 2048
    args.enable_dp_lm_head = attn_dp_size > 1
    args.moe_a2a_backend = "deepep"
    args.cuda_graph_config = CudaGraphConfig(
        decode=PhaseConfig(backend=Backend.FULL, bs=[4, 8]),
        prefill=PhaseConfig(backend=Backend.DISABLED),
    )
    args._model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["GlmMoeDsaForCausalLM"])
    )
    with (
        envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"),
        envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.override(
            opt_in == "dp_spec_prefill_coordination"
        ),
        patch(
            "sglang.srt.speculative.dspark_components.dspark_config.read_draft_checkpoint_config",
            return_value=None,
        ),
    ):
        handle_data_parallelism(args)
        _handle_dspark(args)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

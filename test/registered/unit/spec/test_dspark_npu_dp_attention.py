"""Exercise GLM compact DP verification with scheduler metadata."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components import dp_attn
from sglang.srt.model_executor import forward_batch_info as fbi
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.speculative.dspark_components import dspark_planner, dspark_worker_v2
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=20, suite="extra-a-test-npu")


def _worker(*, graph=True):
    worker = dspark_worker_v2.DSparkWorkerV2.__new__(dspark_worker_v2.DSparkWorkerV2)
    worker.device = torch.device("cpu")
    worker.verify_num_draft_tokens = 9
    worker._compact_attention_dp = True
    worker._draft_is_moe = False
    worker.model_runner = SimpleNamespace(
        device=worker.device,
        attn_backend=SimpleNamespace(needs_cpu_seq_lens=True),
        decode_cuda_graph_runner=(
            SimpleNamespace(
                ragged_verify_mode=True,
                capture_hidden_mode=fbi.CaptureHiddenMode.FULL,
                attn_backend=SimpleNamespace(supports_ragged_verify_graph=True),
                max_bs=8,
                capture_num_tokens=[32, 64],
            )
            if graph
            else None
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


def _sync_info(bs, *, counts=None):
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


def _sync_batch(info, *, skip_global_metadata=False):
    batch = SimpleNamespace(
        forward_mode=fbi.ForwardMode(info.local_forward_mode),
        global_spec_verify_tier_num_tokens=None,
    )
    with envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.override(False):
        dp_attn._update_gather_batch(
            batch,
            info,
            require_mlp_tp_gather=True,
            skip_global_metadata=skip_global_metadata,
        )
    return batch


@pytest.mark.parametrize(
    ("global_tier_num_tokens", "expected"),
    [([16, 7], 18), ([16, -1], 36)],
)
def test_dp_verify_uses_common_budget(global_tier_num_tokens, expected):
    worker = _worker()
    worker.model_runner.decode_cuda_graph_runner.capture_num_tokens = [9, 18, 36]
    counts = [4, 2]
    busy_batch = _sync_batch(_sync_info(4, counts=counts))
    busy_batch.global_spec_verify_tier_num_tokens = global_tier_num_tokens
    planner = worker._verify_planner
    dp_tier_num_tokens = worker._dp_verify_tier_num_tokens(busy_batch)
    lens = torch.full((4,), 4, dtype=torch.int32)
    with patch.object(planner, "_schedule_verify_lens", return_value=lens):
        busy_layout = planner.schedule_layout(
            req_pool_indices=torch.arange(4),
            prefix_lens=torch.full((4,), 32),
            device=worker.device,
            confidence=None,
            budget=12,
            global_num_reqs=worker._compact_dp_verify_num_reqs(
                busy_batch, dp_tier_num_tokens=dp_tier_num_tokens
            ),
            dp_tier_num_tokens=dp_tier_num_tokens,
        )
    assert busy_layout.graph_num_tokens == expected
    assert busy_layout.verify_lens.tolist() == [4, 4, 4, 4]


def test_no_common_tier_blocks_graph_replay():
    worker = _worker()
    bs = 2
    # This rank's scheduler was configured to skip the DP exchange.
    batch = _sync_batch(_sync_info(bs), skip_global_metadata=True)
    assert worker._compact_dp_verify_num_reqs(batch) is None
    runner = Mock(
        ragged_verify_mode=True,
        captured_req_width=9,
        require_mlp_tp_gather=False,
        max_bs=8,
        disable_padding=False,
        require_mlp_sync=True,
        is_encoder_decoder=False,
        enable_two_batch_overlap=False,
    )
    runner.model_runner.spec_algorithm.is_ngram.return_value = False
    fb = SimpleNamespace(
        forward_mode=fbi.ForwardMode.TARGET_VERIFY,
        batch_size=bs,
        replace_embeds=None,
        ragged_verify_layout=None,
        beam=None,
        spec_info=SimpleNamespace(num_tokens_per_req=9),
        can_run_decode_cuda_graph=batch.can_run_decode_cuda_graph,
    )
    assert not DecodeCudaGraphRunner.can_run_graph(runner, fb)


def test_no_ragged_graph_uses_uniform_verify_inputs():
    from sglang.srt.speculative.dflash_info import DFlashVerifyInput
    from sglang.srt.speculative.dspark_components.dspark_verify import (
        TargetVerifyExecutor,
    )

    worker = _worker(graph=False)
    bs = 2
    batch = _sync_batch(_sync_info(bs, counts=[2, 0]))
    batch.seq_lens_cpu = torch.arange(bs)
    batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
    assert worker._compact_dp_verify_num_reqs(batch) is None
    assert not batch.can_run_decode_cuda_graph
    executor = TargetVerifyExecutor.__new__(TargetVerifyExecutor)
    executor.model_runner = worker.model_runner
    executor.target_worker = Mock(model_runner=worker.model_runner)
    executor.verify_epilogue = None
    executor.verify_num_draft_tokens = 9
    executor._verify_backend_self_adds_seq_lens_cache = False
    ids = torch.arange(bs * 9).reshape(bs, 9)

    def prepare(spec, schedule_batch, target_worker):
        assert schedule_batch is batch
        assert spec.ragged_verify_layout is None
        assert spec.draft_token_num == 9
        torch.testing.assert_close(spec.draft_token, ids.flatten())
        return Mock(), False

    with patch.object(DFlashVerifyInput, "prepare_for_verify", prepare):
        executor.run_non_compact(
            batch=batch,
            draft_input=Mock(),
            verify_ids_2d=ids,
            verify_window=SimpleNamespace(
                positions_2d=ids, verify_cache_loc=ids.flatten(), iteration_ids=None
            ),
        )
    executor.target_worker.forward_batch_generation.assert_called_once()
    assert batch.forward_mode == fbi.ForwardMode.DECODE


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

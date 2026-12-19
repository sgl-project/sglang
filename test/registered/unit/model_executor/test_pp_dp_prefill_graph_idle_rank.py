from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.model_executor import forward_batch_info
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_TBO_PREPARE = (
    "sglang.srt.batch_overlap.two_batch_overlap."
    "TboForwardBatchPreparer.prepare"
)


def _run_prepare_mlp_sync(
    *,
    pp_size: int,
    forward_mode: ForwardMode,
    local_tokens: int,
    global_num_tokens: list[int],
    env_override: bool | None = None,
) -> forward_batch_info.ForwardBatch:
    bs = 0 if local_tokens == 0 else 1
    batch = forward_batch_info.ForwardBatch(
        forward_mode=forward_mode,
        batch_size=bs,
        input_ids=torch.zeros(local_tokens, dtype=torch.int64),
        req_pool_indices=torch.zeros(bs, dtype=torch.int64),
        seq_lens=torch.full((bs,), local_tokens, dtype=torch.int32),
        orig_seq_lens=torch.full((bs,), local_tokens, dtype=torch.int32),
        seq_lens_cpu=torch.full((bs,), local_tokens, dtype=torch.int32),
        out_cache_loc=torch.zeros(local_tokens, dtype=torch.int64),
        seq_lens_sum=local_tokens,
        positions=torch.arange(local_tokens, dtype=torch.int64),
        is_extend_in_batch=True,
        can_run_dp_prefill_cuda_graph=True,
        global_num_tokens_cpu=list(global_num_tokens),
        global_num_tokens_for_logprob_cpu=[
            0 if n == 0 else 1 for n in global_num_tokens
        ],
        global_num_tokens_gpu=torch.zeros(len(global_num_tokens), dtype=torch.int64),
        global_num_token_non_padded=torch.zeros((), dtype=torch.int32),
        global_num_token_non_padded_cpu=local_tokens,
    )
    prefill_runner = SimpleNamespace(
        can_replay_dp_padding=lambda logical_counts, bucket_tokens: True,
    )
    model_runner = SimpleNamespace(
        model_config=SimpleNamespace(),
        is_draft_worker=False,
        prefill_cuda_graph_runner=prefill_runner,
        attn_tp_sequence_sharded=lambda n: False,
        attn_backend=SimpleNamespace(
            get_cpu_graph_seq_len_fill_value=lambda: 0,
            get_cuda_graph_seq_len_fill_value=lambda: 0,
            late_layer_num_tokens=lambda fb: None,
        ),
    )
    parallel = SimpleNamespace(
        pp_size=pp_size,
        attn_tp_size=1,
        attn_dp_size=2,
        attn_dp_rank=0,
        num_dp_ranks=2,
        attn_dp_enabled=True,
        tp_size=2,
        tp_rank=0,
        ep_join_rank_offset=0,
    )
    env_ctx = (
        envs.SGLANG_ENABLE_PREFILL_GRAPH_IDLE_RANK_EAGER.override(env_override)
        if env_override is not None
        else mock.patch.dict(os.environ, {}, clear=False)
    )
    with (
        env_ctx,
        mock.patch.object(
            forward_batch_info,
            "get_flags",
            return_value=SimpleNamespace(
                dp=SimpleNamespace(
                    prefill_graph_has_dp_gather=True,
                    max_len_with_idle=False,
                )
            ),
        ),
        mock.patch.object(
            forward_batch_info,
            "get_exec",
            return_value=SimpleNamespace(
                graph=SimpleNamespace(
                    cuda_graph_config=SimpleNamespace(
                        prefill=SimpleNamespace(bs=[64, 128, 512])
                    )
                )
            ),
        ),
        mock.patch.object(forward_batch_info, "get_parallel", return_value=parallel),
        mock.patch(
            "sglang.srt.layers.dp_attention.get_parallel", return_value=parallel
        ),
        mock.patch(
            "sglang.srt.layers.dp_attention.get_flags",
            return_value=SimpleNamespace(
                dp=SimpleNamespace(
                    use_world_group_for_gather=False,
                    joiner_skip_all_gather=False,
                    scoped_gather_slot=None,
                    max_len_with_idle=False,
                )
            ),
        ),
        mock.patch(
            "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
            return_value=MoeA2ABackend.MEGAMOE,
        ),
        mock.patch.object(
            forward_batch_info, "_kernel_writes_metadata", return_value=False
        ),
        mock.patch.object(
            forward_batch_info, "is_pin_memory_available", return_value=False
        ),
        mock.patch.object(
            forward_batch_info,
            "_mega_moe_materializes_idle_rank",
            return_value=False,
        ),
        mock.patch.object(
            forward_batch_info, "_dspark_fixed_block_alignment", return_value=None
        ),
        mock.patch.object(
            forward_batch_info,
            "_elastic_should_preserve_local_token_counts",
            return_value=False,
        ),
        mock.patch.object(forward_batch_info, "mambaish_config", return_value=None),
        mock.patch.object(
            forward_batch_info, "set_dp_buffer_len_from_batch", lambda fb: None
        ),
        mock.patch.object(
            forward_batch_info, "set_is_extend_in_batch", lambda flag: None
        ),
        mock.patch(_TBO_PREPARE, lambda **kwargs: None),
    ):
        if env_override is None:
            os.environ.pop("SGLANG_ENABLE_PREFILL_GRAPH_IDLE_RANK_EAGER", None)
        batch.prepare_mlp_sync_batch(model_runner)
    return batch


class TestPpDpPrefillGraphIdleRankEager(CustomTestCase):
    def test_helper_defaults_on_for_pp_gt_1_and_honors_explicit_env(self):
        cases = [
            (1, None, False),
            (4, None, True),
            (1, True, True),
            (1, False, False),
            (4, True, True),
            (4, False, False),
        ]
        for pp_size, env_val, expected in cases:
            with self.subTest(pp_size=pp_size, env_val=env_val):
                with mock.patch.object(
                    forward_batch_info,
                    "get_parallel",
                    return_value=SimpleNamespace(pp_size=pp_size),
                ):
                    if env_val is None:
                        with mock.patch.dict(os.environ, {}, clear=False):
                            os.environ.pop(
                                "SGLANG_ENABLE_PREFILL_GRAPH_IDLE_RANK_EAGER", None
                            )
                            self.assertIs(
                                forward_batch_info._use_prefill_graph_idle_rank_eager(),
                                expected,
                            )
                    else:
                        with envs.SGLANG_ENABLE_PREFILL_GRAPH_IDLE_RANK_EAGER.override(
                            env_val
                        ):
                            self.assertIs(
                                forward_batch_info._use_prefill_graph_idle_rank_eager(),
                                expected,
                            )
        with (
            mock.patch.object(
                forward_batch_info, "get_parallel", return_value=SimpleNamespace()
            ),
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("SGLANG_ENABLE_PREFILL_GRAPH_IDLE_RANK_EAGER", None)
            self.assertFalse(forward_batch_info._use_prefill_graph_idle_rank_eager())

    def test_pp_gt_1_idle_rank_stays_sum_len_without_fabricating_rows(self):
        batch = _run_prepare_mlp_sync(
            pp_size=4,
            forward_mode=ForwardMode.IDLE,
            local_tokens=0,
            global_num_tokens=[0, 64],
            env_override=None,
        )
        self.assertEqual(batch.dp_padding_mode, DpPaddingMode.SUM_LEN)
        self.assertEqual(batch.global_num_tokens_cpu, [0, 64])
        self.assertEqual(batch.forward_mode, ForwardMode.IDLE)
        self.assertIsNone(batch._original_forward_mode)
        self.assertEqual(batch.batch_size, 0)
        self.assertEqual(batch.seq_lens.shape[0], 0)

    def test_pp_gt_1_all_active_dp_ranks_keep_max_len_for_graph_replay(self):
        batch = _run_prepare_mlp_sync(
            pp_size=4,
            forward_mode=ForwardMode.EXTEND,
            local_tokens=64,
            global_num_tokens=[64, 128],
            env_override=None,
        )
        self.assertEqual(batch.dp_padding_mode, DpPaddingMode.MAX_LEN)
        self.assertEqual(batch.global_num_tokens_cpu, [128, 128])
        self.assertTrue(batch.can_run_dp_prefill_cuda_graph)

    def test_pp_eq_1_preserves_max_len_idle_materialization(self):
        batch = _run_prepare_mlp_sync(
            pp_size=1,
            forward_mode=ForwardMode.IDLE,
            local_tokens=0,
            global_num_tokens=[0, 64],
            env_override=None,
        )
        self.assertEqual(batch.dp_padding_mode, DpPaddingMode.MAX_LEN)
        self.assertEqual(batch.global_num_tokens_cpu, [64, 64])
        self.assertEqual(batch.forward_mode, ForwardMode.EXTEND)
        self.assertEqual(batch.batch_size, 1)

    def test_pp_gt_1_explicit_env_zero_restores_max_len(self):
        batch = _run_prepare_mlp_sync(
            pp_size=4,
            forward_mode=ForwardMode.IDLE,
            local_tokens=0,
            global_num_tokens=[0, 64],
            env_override=False,
        )
        self.assertEqual(batch.dp_padding_mode, DpPaddingMode.MAX_LEN)
        self.assertEqual(batch.global_num_tokens_cpu, [64, 64])
        self.assertEqual(batch.forward_mode, ForwardMode.EXTEND)
        self.assertEqual(batch.batch_size, 1)


if __name__ == "__main__":
    unittest.main()

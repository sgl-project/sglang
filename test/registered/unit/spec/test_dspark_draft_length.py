import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.speculative_hook import _handle_dspark
from sglang.srt.models.dflash import _grouped_conv
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dspark_components import dspark_worker_v2
from sglang.srt.speculative.dspark_components.dspark_config import (
    DEFAULT_DSPARK_GAMMA,
    DSparkDraftConfig,
    resolve_runtime_config,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_draft_config(gamma=8) -> DSparkDraftConfig:
    return DSparkDraftConfig(
        num_hidden_layers=2,
        num_target_layers=64,
        gamma=gamma,
        target_layer_ids=[0, 1],
        mask_token="<mask>",
        mask_token_id=10,
        markov_rank=64,
        markov_head_type="vanilla",
    )


def _make_server_args(
    *,
    num_draft_tokens=None,
    dspark_block_size=None,
) -> ServerArgs:
    server_args = ServerArgs(model_path="dummy")
    server_args.device = "cuda"
    server_args.speculative_algorithm = "DSPARK"
    server_args.speculative_draft_model_path = "dummy-draft"
    server_args.speculative_num_draft_tokens = num_draft_tokens
    server_args.speculative_dspark_block_size = dspark_block_size
    return server_args


class TestDSparkDraftLengthResolution(CustomTestCase):
    def test_num_draft_tokens_truncates_checkpoint_gamma(self):
        draft_cfg = _make_draft_config(gamma=8)
        for k in (1, 2, 3, 4):
            verify_window = k + 1
            with self.subTest(k=k):
                server_args = _make_server_args(num_draft_tokens=verify_window)
                with (
                    patch(
                        "sglang.srt.speculative.dspark_components.dspark_config.read_draft_checkpoint_config",
                        return_value=draft_cfg,
                    ),
                    self.assertLogs(
                        "sglang.srt.arg_groups.speculative_hook", level="WARNING"
                    ) as logs,
                ):
                    _handle_dspark(server_args)
                self.assertEqual(
                    resolving_view(server_args).speculative_num_draft_tokens,
                    verify_window,
                )
                self.assertTrue(
                    any(
                        "overriding draft checkpoint block_size=8" in m
                        for m in logs.output
                    )
                )

                runtime_cfg = resolve_runtime_config(
                    draft_hf_config={
                        "block_size": 8,
                        "markov_rank": 64,
                        "markov_head_type": "vanilla",
                        "mask_token_id": 10,
                    },
                    speculative_num_draft_tokens=verify_window,
                    target_vocab_size=1024,
                )
                self.assertEqual(runtime_cfg.gamma, k)
                self.assertEqual(runtime_cfg.verify_num_draft_tokens, verify_window)

    def test_num_draft_tokens_below_two_rejected(self):
        draft_cfg = _make_draft_config(gamma=8)
        for bad_val in (0, 1, -2):
            with self.subTest(bad_val=bad_val):
                server_args = _make_server_args(num_draft_tokens=bad_val)
                with (
                    patch(
                        "sglang.srt.speculative.dspark_components.dspark_config.read_draft_checkpoint_config",
                        return_value=draft_cfg,
                    ),
                    self.assertRaisesRegex(
                        ValueError, "speculative_num_draft_tokens must be >= 2"
                    ),
                ):
                    _handle_dspark(server_args)

    def test_explicit_block_size_and_num_draft_tokens_conflict_rejected(self):
        draft_cfg = _make_draft_config(gamma=8)
        server_args = _make_server_args(num_draft_tokens=5, dspark_block_size=3)
        with (
            patch(
                "sglang.srt.speculative.dspark_components.dspark_config.read_draft_checkpoint_config",
                return_value=draft_cfg,
            ),
            self.assertRaisesRegex(
                ValueError, "speculative_num_draft_tokens must equal"
            ),
        ):
            _handle_dspark(server_args)

    def test_explicit_block_size_and_matching_num_draft_tokens_accepted(self):
        draft_cfg = _make_draft_config(gamma=8)
        server_args = _make_server_args(num_draft_tokens=4, dspark_block_size=3)
        with patch(
            "sglang.srt.speculative.dspark_components.dspark_config.read_draft_checkpoint_config",
            return_value=draft_cfg,
        ):
            _handle_dspark(server_args)
        self.assertEqual(resolving_view(server_args).speculative_num_draft_tokens, 4)

    def test_default_infers_checkpoint_gamma_or_fallback(self):
        for draft_cfg, expected in (
            (_make_draft_config(gamma=8), 9),
            (_make_draft_config(gamma=None), DEFAULT_DSPARK_GAMMA + 1),
            (None, DEFAULT_DSPARK_GAMMA + 1),
        ):
            with self.subTest(gamma=None if draft_cfg is None else draft_cfg.gamma):
                server_args = _make_server_args()
                with patch(
                    "sglang.srt.speculative.dspark_components.dspark_config.read_draft_checkpoint_config",
                    return_value=draft_cfg,
                ):
                    _handle_dspark(server_args)
                self.assertEqual(
                    resolving_view(server_args).speculative_num_draft_tokens,
                    expected,
                )


class TestDSparkTruncatedBlockRuntime(CustomTestCase):
    def test_grouped_conv_handles_small_truncated_block_sizes(self):
        torch.manual_seed(0)
        taps, num_groups, group_size = 4, 2, 8
        hidden_size = num_groups * group_size
        base = torch.randn(taps, hidden_size)
        for block_size in (1, 2, 3, 4, 8):
            for bs in (0, 1, 2, 3):
                n = bs * block_size
                with self.subTest(block_size=block_size, bs=bs):
                    x = torch.randn(n, hidden_size)
                    delta = torch.randn(n, taps, num_groups)
                    out = _grouped_conv.__wrapped__(
                        x, delta, base, block_size, num_groups, group_size, taps
                    )
                    self.assertEqual(out.shape, (n, hidden_size))
                    if n == 0:
                        continue
                    # Independent reference: conv never leaks across block boundaries.
                    blocks = x.view(bs, block_size, num_groups, group_size)
                    coefs = base.view(1, 1, taps, num_groups, group_size) + delta.view(
                        bs, block_size, taps, num_groups, 1
                    )
                    ref = torch.zeros_like(blocks)
                    for pos in range(block_size):
                        for tap in range(min(taps, pos + 1)):
                            ref[:, pos] += coefs[:, pos, tap] * blocks[:, pos - tap]
                    torch.testing.assert_close(out, ref.reshape(n, hidden_size))

    def test_dspark_worker_propagates_query_token_num_to_set_block_size(self):
        """DSparkWorkerV2 must forward query_token_num to draft_model.set_block_size."""
        from transformers import PretrainedConfig, Qwen3Config

        from sglang.srt.model_executor.cuda_graph_config import (
            Backend,
            CudaGraphConfig,
            PhaseConfig,
        )
        from sglang.srt.runtime_context import get_context, get_parallel
        from sglang.srt.speculative.dspark_components import dspark_verify
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang.srt.speculative.spec_tp_sync import SpecTpSync

        cuda_graph_config = CudaGraphConfig(
            decode=PhaseConfig(backend=Backend.DISABLED),
            prefill=PhaseConfig(backend=Backend.DISABLED),
        )

        for sample_from_anchor, expected_block_size in ((True, 3), (False, 4)):
            with self.subTest(sample_from_anchor=sample_from_anchor):
                set_block_size = MagicMock()
                draft_hf = Qwen3Config(
                    hidden_size=8,
                    num_hidden_layers=1,
                    block_size=8,
                    mask_token_id=31,
                    target_layer_ids=[0],
                    markov_rank=4,
                    markov_head_type="vanilla",
                    sample_from_anchor=sample_from_anchor,
                )
                draft_model = SimpleNamespace(
                    sample_from_anchor=sample_from_anchor,
                    uses_own_vocab_modules=True,
                    supports_pre_gather_target_hidden_projection=False,
                    markov_head=SimpleNamespace(vocab_shard=None),
                    confidence_head=None,
                    lm_head=SimpleNamespace(org_vocab_size=32),
                    set_block_size=set_block_size,
                )
                draft_runner = SimpleNamespace(
                    model_config=SimpleNamespace(hf_config=draft_hf),
                    device=torch.device("cpu"),
                    model=draft_model,
                    capture_tail_hooks=[],
                )
                draft_worker = SimpleNamespace(
                    alloc_memory_pool=MagicMock(),
                    init_attention_backends=MagicMock(),
                    init_cuda_graphs=MagicMock(),
                )
                bundle = SimpleNamespace(
                    draft_worker=draft_worker,
                    draft_model_runner=draft_runner,
                    draft_model=draft_model,
                    resolved_attention_backend="flashinfer",
                )
                target_hf = PretrainedConfig(architectures=["Qwen3ForCausalLM"])
                target_cfg = SimpleNamespace(
                    hf_config=target_hf,
                    hf_text_config=target_hf,
                    vocab_size=32,
                    linear_attn_registry_result=None,
                )
                target_runner = SimpleNamespace(
                    model_config=target_cfg,
                    model=object(),
                    capture_tail_hooks=[],
                    decode_graph_runner_cls=None,
                    spec_aux_config=SimpleNamespace(draft_model_config=None),
                    spec_algorithm=SpeculativeAlgorithm.DSPARK,
                )
                target_worker = SimpleNamespace(
                    model_runner=target_runner,
                    device="cpu",
                    random_seed=19,
                )
                group = SimpleNamespace(world_size=1, rank_in_group=0)
                with (
                    get_context().override_server_args(
                        device="cpu",
                        speculative_algorithm="DSPARK",
                        page_size=16,
                        speculative_num_draft_tokens=4,
                        max_running_requests=4,
                        cuda_graph_config=cuda_graph_config,
                    ) as args,
                    get_parallel().override(
                        tp_group=group,
                        attn_tp_group=group,
                        pp_group=SimpleNamespace(world_size=1, is_last_rank=True),
                        tp_rank=0,
                        attn_tp_rank=0,
                        attn_dp_enabled=False,
                    ),
                    patch.object(dspark_worker_v2, "_is_npu", False),
                    patch.object(dspark_verify, "_is_npu", False),
                    patch.object(
                        dspark_worker_v2,
                        "draft_uses_compressed_kv_attention",
                        return_value=False,
                    ),
                    patch.object(
                        dspark_worker_v2, "draft_pp_context", side_effect=nullcontext
                    ),
                    patch.object(
                        dspark_worker_v2, "get_pp_stage_load_group", return_value=group
                    ),
                    patch.object(
                        dspark_worker_v2,
                        "draft_tp_context",
                        side_effect=lambda *_: nullcontext(),
                    ),
                    patch.object(
                        dspark_worker_v2, "get_dp_tp_group", return_value=group
                    ),
                    patch.object(
                        dspark_worker_v2,
                        "build_draft_tp_worker",
                        return_value=bundle,
                    ),
                    patch.object(SpecTpSync, "available_memory_gb", return_value=8.0),
                ):
                    worker = dspark_worker_v2.DSparkWorkerV2(args, 0, 0, target_worker)
                self.assertEqual(worker.gamma, 3)
                self.assertEqual(worker.verify_num_draft_tokens, 4)
                self.assertEqual(worker.query_token_num, expected_block_size)
                set_block_size.assert_called_once_with(expected_block_size)


if __name__ == "__main__":
    unittest.main()

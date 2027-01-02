"""A DSpark draft can propose fewer tokens per step than its checkpoint's block:
the resolved length has to reach argument resolution, the worker and the draft."""

import json
import os
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from transformers import PretrainedConfig, Qwen3Config

import sglang.srt.models.dspark_mla as dspark_mla
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import _handle_dspark
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
    SpecAuxHiddenStateConfig,
)
from sglang.srt.models.dspark import Qwen3DSparkModel
from sglang.srt.runtime_context import get_parallel
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dspark_components import dspark_worker_v2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

CHECKPOINT_GAMMA = 8


def _resolve_num_draft_tokens(
    *, num_draft_tokens=None, block_size=None, checkpoint_gamma=CHECKPOINT_GAMMA
):
    draft_config = {
        "architectures": ["Qwen3DSparkModel"],
        "model_type": "qwen3",
        "markov_rank": 4,
        "markov_head_type": "vanilla",
        "mask_token_id": 31,
    }
    if checkpoint_gamma is not None:
        draft_config["block_size"] = checkpoint_gamma
    with tempfile.TemporaryDirectory() as draft_path:
        with open(os.path.join(draft_path, "config.json"), "w") as f:
            json.dump(draft_config, f)
        server_args = ServerArgs(
            model_path="dummy",
            device="cuda",
            speculative_algorithm="DSPARK",
            speculative_draft_model_path=draft_path,
            speculative_num_draft_tokens=num_draft_tokens,
            speculative_dspark_block_size=block_size,
        )
        server_args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"])
        )
        _handle_dspark(server_args)
    return resolution_result(server_args, "speculative_num_draft_tokens")


class TestDSparkDraftLengthArgs(CustomTestCase):
    def test_resolved_verify_window(self):
        for kwargs, expected in (
            ({}, 9),
            ({"num_draft_tokens": 2}, 2),
            ({"num_draft_tokens": 5}, 5),
            ({"num_draft_tokens": 9}, 9),
            ({"block_size": 3}, 4),
            ({"block_size": 3, "num_draft_tokens": 4}, 4),
            # Only the explicit block size drafts past the trained block.
            ({"block_size": 10}, 11),
            ({"checkpoint_gamma": None, "num_draft_tokens": 5}, 5),
        ):
            with self.subTest(**kwargs):
                self.assertEqual(_resolve_num_draft_tokens(**kwargs), expected)

    def test_rejected_draft_lengths(self):
        for kwargs, message in (
            ({"num_draft_tokens": 1}, "must be >= 2"),
            ({"num_draft_tokens": 10}, "--speculative-dspark-block-size 9"),
            ({"num_draft_tokens": 5, "block_size": 3}, "when both are set"),
            ({"block_size": 0}, "to be positive"),
        ):
            with self.subTest(**kwargs):
                with self.assertRaisesRegex(ValueError, message):
                    _resolve_num_draft_tokens(**kwargs)


def _qwen3_draft(*, sample_from_anchor=True):
    config = PretrainedConfig(
        architectures=["Qwen3DSparkModel"],
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=32,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        max_position_embeddings=64,
        rope_theta=10000.0,
        markov_rank=4,
        markov_head_type="vanilla",
        enable_confidence_head=False,
        sample_from_anchor=sample_from_anchor,
        dflash_config=dict(
            block_size=CHECKPOINT_GAMMA,
            mask_token_id=31,
            target_layer_ids=[0],
            conv_kernel_size=3,
            conv_group_size=2,
        ),
    )
    # CPU runners have no CUDA rope kernel.
    with patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True):
        return Qwen3DSparkModel(config)


def _mistral_draft(*, draft_input):
    config = PretrainedConfig(
        hidden_size=8,
        num_hidden_layers=1,
        vocab_size=32,
        intermediate_size=16,
        num_attention_heads=2,
        kv_lora_rank=4,
        qk_nope_head_dim=4,
        qk_rope_head_dim=2,
        v_head_dim=4,
        hidden_act="silu",
        markov_rank=4,
        markov_head_type="vanilla",
        enable_confidence_head=False,
        dspark_draft_input=draft_input,
        dspark_block_size=CHECKPOINT_GAMMA,
        softmax_tanh_gating=30.0,
        dflash_config=dict(
            block_size=CHECKPOINT_GAMMA, mask_token_id=31, target_layer_ids=[0]
        ),
    )
    # The YaRN rope imports a GPU rotary kernel; these tests never run attention.
    with patch.object(dspark_mla, "_plain_yarn_rope", return_value=None):
        return dspark_mla.MistralLarge4DSparkModel(config)


@contextmanager
def _worker(build_draft, *, num_draft_tokens):
    """A real DSpark worker over a real draft; only model loading is replaced."""
    target_config = Qwen3Config(vocab_size=32)
    embed_tokens = nn.Embedding(32, 8)
    target_runner = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=target_config,
            hf_text_config=target_config,
            vocab_size=32,
            linear_attn_registry_result=None,
        ),
        model=SimpleNamespace(
            get_input_embeddings=lambda: embed_tokens,
            lm_head=nn.Linear(8, 32, bias=False),
        ),
        spec_aux_config=SpecAuxHiddenStateConfig(),
        spec_algorithm=SpeculativeAlgorithm.DSPARK,
    )
    group = SimpleNamespace(world_size=1, rank_in_group=0, is_last_rank=True)

    def load_draft(**kwargs):
        draft = build_draft()
        return SimpleNamespace(
            draft_worker=SimpleNamespace(),
            draft_model_runner=SimpleNamespace(
                model_config=SimpleNamespace(hf_config=draft.config),
                device="cpu",
                model=draft,
            ),
            draft_model=draft,
            resolved_attention_backend="triton",
        )

    with (
        published_topology(
            device="cpu",
            speculative_algorithm="DSPARK",
            speculative_num_draft_tokens=num_draft_tokens,
            page_size=1,
            max_running_requests=4,
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(), prefill=PhaseConfig()
            ),
        ) as server_args,
        get_parallel().override(
            tp_group=group,
            attn_tp_group=group,
            pp_group=group,
            tp_rank=0,
            attn_tp_rank=0,
        ),
        envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
        patch.object(
            dspark_worker_v2, "draft_uses_compressed_kv_attention", return_value=False
        ),
        patch.object(dspark_worker_v2, "draft_pp_context", nullcontext),
        patch.object(dspark_worker_v2, "draft_tp_context", lambda _: nullcontext()),
        patch.object(dspark_worker_v2, "get_pp_stage_load_group", return_value=group),
        patch.object(dspark_worker_v2, "get_dp_tp_group", return_value=group),
        patch.object(dspark_worker_v2, "build_draft_tp_worker", side_effect=load_draft),
    ):
        yield dspark_worker_v2.DSparkWorkerV2(
            server_args=server_args,
            gpu_id=0,
            nccl_port=0,
            target_worker=SimpleNamespace(
                model_runner=target_runner, device="cpu", random_seed=0
            ),
        )


class TestDSparkDraftLengthReachesTheDraft(CustomTestCase):
    def test_shorter_block_keeps_requests_apart_in_the_draft_conv(self):
        """The draft conv reads earlier rows of the same request only. Grouped by the
        checkpoint's block, a shorter draft would mix in the previous request."""
        for sample_from_anchor in (True, False):
            for num_draft_tokens in (2, 4, CHECKPOINT_GAMMA + 1):
                with (
                    self.subTest(
                        sample_from_anchor=sample_from_anchor,
                        num_draft_tokens=num_draft_tokens,
                    ),
                    _worker(
                        lambda: _qwen3_draft(sample_from_anchor=sample_from_anchor),
                        num_draft_tokens=num_draft_tokens,
                    ) as worker,
                ):
                    draft, rows = worker.draft_model, worker.query_token_num
                    torch.manual_seed(0)
                    layer = draft.layers[0]
                    for conv in (layer.attention_conv, layer.mlp_conv):
                        nn.init.normal_(conv.base_kernel)
                        nn.init.normal_(conv.kernel_projection.weight)
                        hidden = torch.randn(3 * rows, 8)
                        batched, _ = conv.prepare(hidden)
                        for request in range(3):
                            own = slice(request * rows, (request + 1) * rows)
                            alone, _ = conv.prepare(hidden[own])
                            torch.testing.assert_close(batched[own], alone)
                    self.assertEqual(draft.gamma, worker.gamma)

    def test_shorter_block_places_the_anchors_in_a_learned_mask_draft(self):
        with _worker(
            lambda: _mistral_draft(draft_input="anchor_mask"), num_draft_tokens=4
        ) as worker:
            draft = worker.draft_model
            embed = nn.Embedding(32, 8)
            draft.embed_tokens = embed
            nn.init.normal_(draft.mask_embedding)
            input_ids = torch.tensor([5, 31, 31, 7, 31, 31])
            out = draft.forward_embed(input_ids)
            expected = draft.mask_embedding.expand(6, -1).clone()
            expected[[0, 3]] = embed(torch.tensor([5, 7]))
            torch.testing.assert_close(out, expected)

    def test_position_specific_masks_reject_another_length_at_startup(self):
        with self.assertRaisesRegex(ValueError, "position-specific masks"):
            with _worker(
                lambda: _mistral_draft(draft_input="position_specific"),
                num_draft_tokens=4,
            ):
                pass


if __name__ == "__main__":
    unittest.main()

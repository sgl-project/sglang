"""Small MLU DSA targets, drafts and greedy generation checks."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from transformers import AutoConfig, LlamaConfig

import sglang as sgl
from sglang.test.mlu.graph_replay import assert_graph_replays, record_graph_replays

if TYPE_CHECKING:
    from unittest import TestCase

    from transformers import PretrainedConfig

    from sglang.srt.entrypoints.engine import Engine


@contextmanager
def engine_args(
    config: PretrainedConfig | None = None, **overrides
) -> Iterator[dict[str, Any]]:
    if config is None:
        config = create_dsa_mtp_config()
    with tempfile.TemporaryDirectory() as model:
        config.save_pretrained(model)
        defaults = dict(
            model_path=model,
            load_format="dummy",
            skip_tokenizer_init=True,
            device="mlu",
            attention_backend="mlu",
            random_seed=42,
            page_size=64,
            max_total_tokens=8192,
            context_length=3072,
            max_running_requests=4,
            mem_fraction_static=0.4,
        )
        yield defaults | overrides


def speculative_args(
    *, steps: int = 3, algorithm: str = "NEXTN", draft: str | None = None
) -> dict[str, Any]:
    return dict(
        speculative_algorithm=algorithm,
        speculative_draft_model_path=draft,
        speculative_eagle_topk=1,
        speculative_num_steps=steps,
        speculative_num_draft_tokens=steps + 1,
    )


def generate_baseline(
    prompts: list[list[int]], params: dict[str, Any], **engine_args
) -> list[list[int]]:
    with sgl.Engine(**engine_args, disable_cuda_graph=True) as engine:
        outputs = engine.generate(input_ids=prompts, sampling_params=params)
    return [o["output_ids"] for o in outputs]


def check_speculative_outputs(
    test: TestCase,
    engine: Engine,
    prompts: list[list[int]],
    params: dict[str, Any],
    expected: list[list[int]],
) -> int:
    outputs = engine.generate(input_ids=prompts, sampling_params=params)
    assert isinstance(outputs, list)
    test.assertEqual(len(outputs), len(prompts))
    test.assertEqual([o["output_ids"] for o in outputs], expected)
    for output in outputs:
        test.assertEqual(len(output["output_ids"]), params["max_new_tokens"])
        test.assertGreater(output["meta_info"]["spec_verify_ct"], 0)
    return sum(o["meta_info"]["spec_num_correct_drafts"] for o in outputs)


def check_greedy_batch(
    test: TestCase,
    prompts: list[list[int]],
    params: dict[str, Any],
    baseline: list[list[int]],
    options: dict[str, Any],
    *,
    graph: bool = True,
    draft_prefill: bool = False,
) -> int:
    """Return the accepted draft count and check graph replay or eager fallback."""
    decode_buckets = [1, 2, 4]
    with (
        record_graph_replays() as log,
        sgl.Engine(
            **options,
            disable_cuda_graph=not graph,
            cuda_graph_backend_prefill="breakable" if graph else None,
            cuda_graph_bs_prefill=[2304],
            cuda_graph_bs_decode=decode_buckets,
        ) as engine,
    ):
        args = engine.server_args.resolved_dict()
        test.assertEqual(args["attention_backend"], "mlu")
        triton_draft = options.get("speculative_draft_attention_backend") == "triton"
        if triton_draft:
            test.assertEqual(args["speculative_draft_attention_backend"], "triton")
            test.assertTrue(args["disable_cuda_graph"])
        accepted = check_speculative_outputs(test, engine, prompts, params, baseline)
        if graph and not triton_draft:
            prefill = (sum(map(len, prompts)), 2304)
            bs = len(prompts)
            assert_graph_replays(
                test,
                log,
                prefill=prefill,
                draft_prefill=prefill if draft_prefill else None,
                decode=(bs, next(size for size in decode_buckets if size >= bs)),
            )
        else:
            test.assertFalse(log.read())
        return accepted


def create_dsa_mtp_config(
    *, glm: bool = True, vocab_size: int = 128
) -> PretrainedConfig:
    params: dict[str, Any] = dict(
        architectures=["GlmMoeDsaForCausalLM" if glm else "DeepseekV32ForCausalLM"],
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        moe_layer_freq=1,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        num_hidden_layers=4 if glm else 1,
        num_attention_heads=8,
        num_key_value_heads=8,
        num_nextn_predict_layers=1,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        first_k_dense_replace=3 if glm else 1,
        kv_lora_rank=512,
        q_lora_rank=128,
        qk_nope_head_dim=192 if glm else 128,
        qk_rope_head_dim=64,
        v_head_dim=256 if glm else 128,
        vocab_size=vocab_size,
        max_position_embeddings=4096,
        dtype="bfloat16",
        index_topk=2048,
        index_n_heads=32 if glm else 64,
        index_head_dim=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    if glm:
        params.update(
            indexer_types=["full", "full", "full", "shared"],
            index_share_for_mtp_iteration=True,
            index_topk_freq=4,
            index_skip_topk_offset=3,
            indexer_rope_interleave=True,
            rope_interleave=True,
            rope_parameters={"rope_type": "default", "rope_theta": 8000000.0},
            qk_head_dim=256,
        )
    else:
        params.update(
            rope_parameters=dict(
                rope_type="yarn",
                rope_theta=10000.0,
                factor=40.0,
                original_max_position_embeddings=4096,
                mscale=1.0,
                mscale_all_dim=1.0,
                beta_fast=32.0,
                beta_slow=1.0,
            )
        )
    return AutoConfig.for_model("glm_moe_dsa" if glm else "deepseek_v32", **params)


def create_dense_draft_config(architecture: str) -> LlamaConfig:
    """Build a small dense draft matching the 128-token GLM test config."""
    return LlamaConfig(
        architectures=[architecture],
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        vocab_size=128,
        draft_vocab_size=128,
        eagle_config={"eagle_aux_hidden_state_layer_ids": [0, 1, 2]},
        dtype="bfloat16",
    )

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.aux_hidden_states import (
    AuxHiddenStatePacker,
    pack_aux_hidden_states,
)
from sglang.srt.mem_cache.draft_kv_budget import resolve_dflash_draft_cell_size
from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
    SpecAuxHiddenStateConfig,
    _check_dflash_target_hidden_size,
    _resolve_eagle_aux_hidden_state,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.draft_parallel import legacy_draft_attn_tp_size
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.pool_configurator_fixtures import make_model_runner, mock_cpu_env
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestBundledMTPBudget(CustomTestCase):
    """A bundled MTP head can consume private KV even when only the draft declares it."""

    def _resolve(self, model_type, architecture, **fields):
        with tempfile.TemporaryDirectory() as directory:
            config = dict(model_type=model_type, architectures=[architecture], **fields)
            (Path(directory) / "config.json").write_text(json.dumps(config))
            args = ServerArgs(
                model_path=directory,
                speculative_algorithm="EAGLE",
                speculative_num_steps=1,
            )
            target = ModelConfig.from_server_args(args)
            runner = make_model_runner(
                self,
                num_layers=target.num_hidden_layers,
                is_hybrid_swa=target.is_hybrid_swa,
                full_attention_layer_ids=target.full_attention_layer_ids,
                swa_attention_layer_ids=target.swa_attention_layer_ids,
                speculative_algorithm=args.speculative_algorithm,
                speculative_num_steps=args.speculative_num_steps,
            )
            runner.model_config = target
            runner.spec_algorithm = SpeculativeAlgorithm.EAGLE
            runner.spec_aux_config = SpecAuxHiddenStateConfig()
            _resolve_eagle_aux_hidden_state(
                config=runner.spec_aux_config,
                server_args=args,
                model_config=target,
                spec_algorithm=runner.spec_algorithm,
                is_draft_worker=False,
            )
            return runner

    def _pool_sizes(self, runner):
        with mock_cpu_env():
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )

            # 300 token-layers with one KV head, 64 elements each for K and V, bf16.
            return create_memory_pool_configurator(runner).calculate_pool_sizes(
                300 * (64 + 64) * 2, page_size=1
            )

    def test_qwen3_5_reserves_one_mtp_layer(self):
        runner = self._resolve(
            "qwen3_5",
            "Qwen3_5ForConditionalGeneration",
            text_config=dict(
                num_hidden_layers=8,
                full_attention_interval=4,
                num_key_value_heads=1,
                head_dim=64,
            ),
        )
        self.assertIsNone(runner.model_config.num_nextn_predict_layers)
        self.assertEqual(self._pool_sizes(runner).max_total_num_tokens, 100)
        self.assertEqual(runner.spec_aux_config.eagle_draft_num_layers, 1)

    def test_mimo_v2_reserves_one_swa_mtp_layer(self):
        runner = self._resolve(
            "mimo_v2_flash",
            "MiMoV2FlashForCausalLM",
            num_hidden_layers=4,
            hybrid_layer_pattern=[0, 1, 1, 1],
            num_key_value_heads=1,
            head_dim=64,
            v_head_dim=64,
        )
        self.assertEqual(runner.model_config.swa_attention_layer_ids, [1, 2, 3])
        sizes = self._pool_sizes(runner)
        self.assertEqual(sizes.full_max_total_num_tokens, 100)
        self.assertEqual(sizes.swa_max_total_num_tokens, 50)
        self.assertEqual(runner.spec_aux_config.eagle_draft_num_layers, 1)
        self.assertEqual(runner.spec_aux_config.eagle_draft_swa_num_layers, 1)

    def test_qwen3_moe_preserves_explicit_zero(self):
        runner = self._resolve(
            "qwen3_moe", "Qwen3MoeForCausalLM", num_nextn_predict_layers=0
        )
        self.assertEqual(runner.spec_aux_config.draft_kv_num_layers, 1)
        self.assertEqual(runner.spec_aux_config.eagle_draft_num_layers, 0)


@pytest.mark.parametrize(
    "attn_dp_size,attn_cp_size,local_kv_heads,draft_dtype,element_bytes",
    [
        (1, 1, 1, "bf16", 2),
        (2, 1, 1, "bf16", 2),
        (8, 1, 4, "fp8_e4m3", 1),
        (2, 2, 2, "bf16", 2),
    ],
)
def test_draft_kv_budget_matches_attention_sharding(
    attn_dp_size,
    attn_cp_size,
    local_kv_heads,
    draft_dtype,
    element_bytes,
):
    draft = ModelConfig.__new__(ModelConfig)
    draft.hf_config = SimpleNamespace(model_type="llama")
    draft.hf_text_config = SimpleNamespace(num_key_value_heads=4)
    draft.is_draft_model = True
    draft.dtype = torch.bfloat16
    draft.head_dim = draft.v_head_dim = 128
    with published_topology(
        tp_size=8,
        attn_dp_size=attn_dp_size,
        attn_cp_size=attn_cp_size,
        kv_cache_dtype="nvfp4",
        speculative_draft_kv_cache_dtype=draft_dtype,
        speculative_draft_attention_backend="trtllm_mha",
    ):
        assert (
            resolve_dflash_draft_cell_size(
                draft_model_config=draft,
                draft_num_layers=5,
                attn_tp_size=legacy_draft_attn_tp_size(SpeculativeAlgorithm.DFLASH),
            )
            == 5 * local_kv_heads * (128 + 128) * element_bytes
        )


def test_packer_writes_into_graph_buffer_like_list_path():
    """A graph runner hands every graph size a row slice of one buffer; the
    packed output must equal the list path's concat and live in that storage,
    and a buffer that does not fit the captures must be rejected."""
    captures = [torch.randn(5, 4) for _ in range(3)]
    shared = torch.full((8, 12), float("nan"))
    packer = AuxHiddenStatePacker.for_batch(
        SimpleNamespace(aux_hidden_states_buffer=shared[:5]), 3
    )
    for hidden in captures:
        packer.append(hidden)
    packed = packer.finalize()

    torch.testing.assert_close(packed, pack_aux_hidden_states(list(captures)))
    assert packed.data_ptr() == shared.data_ptr()
    assert shared[5:].isnan().all()

    too_small = SimpleNamespace(aux_hidden_states_buffer=shared[:4])
    with pytest.raises(ValueError):
        AuxHiddenStatePacker.for_batch(too_small, 3).append(captures[0])


@pytest.mark.parametrize("draft_target_hidden_size", [None, 4096])
def test_dflash_draft_target_width_accepts_matching_or_unset(draft_target_hidden_size):
    _check_dflash_target_hidden_size(
        draft_target_hidden_size=draft_target_hidden_size, target_hidden_size=4096
    )


def test_dflash_draft_target_width_rejects_another_target():
    with pytest.raises(ValueError, match="expects a target with hidden_size=4096"):
        _check_dflash_target_hidden_size(
            draft_target_hidden_size=4096, target_hidden_size=5120
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

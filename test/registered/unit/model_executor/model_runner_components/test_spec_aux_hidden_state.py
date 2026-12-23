import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.aux_hidden_states import (
    AuxHiddenStatePacker,
    pack_aux_hidden_states,
)
from sglang.srt.mem_cache.draft_kv_budget import resolve_dflash_draft_cell_size
from sglang.srt.model_executor.model_runner_components import spec_aux_hidden_state
from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
    SpecAuxHiddenStateConfig,
    _check_dflash_target_hidden_size,
    _resolve_eagle_aux_hidden_state,
)
from sglang.srt.speculative.draft_parallel import legacy_draft_attn_tp_size
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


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


def test_an_mtp_depth_named_mtp_num_hidden_layers_counts_as_the_eagle_draft(
    monkeypatch,
):
    """Qwen3.5 names its MTP depth mtp_num_hidden_layers. Read as no draft, the target's
    KV budget leaves the draft's pool, of the target's token count, outside
    mem_fraction_static."""
    monkeypatch.setattr(
        spec_aux_hidden_state,
        "get_spec",
        lambda: SimpleNamespace(
            speculative_draft_model_path=None,
            speculative_draft_model_revision=None,
        ),
    )
    # A path-less MTP head sizes its pool off the target config below.
    monkeypatch.setattr(
        spec_aux_hidden_state.ModelConfig,
        "from_server_args",
        lambda *args, **kwargs: SimpleNamespace(num_nextn_predict_layers=None),
    )
    config = SpecAuxHiddenStateConfig()

    _resolve_eagle_aux_hidden_state(
        config=config,
        server_args=None,
        model_config=SimpleNamespace(
            num_nextn_predict_layers=None,
            hf_text_config=SimpleNamespace(mtp_num_hidden_layers=1),
            is_hybrid_swa=False,
            is_deepseek_v4_arch=False,
        ),
        spec_algorithm=SpeculativeAlgorithm.EAGLE,
        is_draft_worker=False,
    )

    assert config.eagle_draft_num_layers == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

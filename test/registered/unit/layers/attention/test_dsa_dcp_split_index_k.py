import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import LlamaConfig

from sglang.srt.arg_groups.model_override_base import model_config_of
from sglang.srt.arg_groups.model_overrides.deepseek_v2 import (
    _deepseek_family_overrides,
    cap_glm_split_index_k_dcp_context_length,
)
from sglang.srt.configs.model_config import (
    ModelConfig,
    dsa_draft_shards_under_dcp,
    glm_dsa_shards_index_k,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
    DeepseekMLAForwardMixin,
)
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

FORWARD_MLA = "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla"
EXTEND_MODES = [
    ForwardMode.EXTEND,
    ForwardMode.TARGET_VERIFY,
    ForwardMode.DRAFT_EXTEND_V2,
]


def _config(arch: str):
    return SimpleNamespace(architectures=[arch], index_topk=2048)


def _backend(*, shards_index_k: bool, page_table_1_flattened=None):
    backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
    backend.dsa_shards_index_k = shards_index_k
    backend.device = torch.device("cpu")
    backend._arange_buf = torch.arange(0, dtype=torch.int32)
    backend.forward_metadata = SimpleNamespace(
        page_table_1_flattened=page_table_1_flattened
    )
    return backend


@pytest.mark.parametrize(
    "arch,is_sm90,dcp_size,expected",
    [
        ("GlmMoeDsaForCausalLM", True, 4, True),
        ("GlmMoeDsaForCausalLMNextN", True, 4, True),
        ("GlmMoeDsaForCausalLM", False, 4, False),
        ("GlmMoeDsaForCausalLM", True, 1, False),
        ("DeepseekV32ForCausalLM", True, 4, False),
    ],
)
def test_glm_shards_index_k_only_under_dcp_on_sm90(arch, is_sm90, dcp_size, expected):
    with override_platform(is_sm90=is_sm90, is_sm100=not is_sm90):
        assert glm_dsa_shards_index_k(_config(arch), dcp_size) is expected
        # The draft must shard exactly when its target does.
        assert dsa_draft_shards_under_dcp(_config(arch), dcp_size) is expected


def test_unset_context_length_is_capped_only_under_split_index_k():
    """The top-k merge cannot take a row as long as GLM-5.3's own context, so
    a server started without --context-length must come up under the limit."""
    model_context_len = 1 << 20
    with TemporaryDirectory() as checkpoint:
        LlamaConfig(
            architectures=["GlmMoeDsaForCausalLM"],
            max_position_embeddings=model_context_len,
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_hidden_layers=2,
            vocab_size=128,
            kv_lora_rank=8,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=4,
        ).save_pretrained(checkpoint)

        def context_len(*, is_sm90=True, **fields):
            server_args = ServerArgs(model_path=checkpoint, page_size=64, **fields)
            with override_platform(is_sm90=is_sm90, is_sm100=not is_sm90):
                cap_glm_split_index_k_dcp_context_length(server_args)
                return model_config_of(server_args).context_len

        # Without a draft the request table runs one allocator page ahead.
        assert context_len(dcp_size=4) == model_context_len - 256
        assert context_len() == model_context_len
        assert context_len(is_sm90=False, dcp_size=4) == model_context_len
        assert context_len(dcp_size=4, context_length=4096) == 4096
        with pytest.raises(ValueError, match="--context-length 1048320"):
            context_len(dcp_size=4, context_length=model_context_len)
        # A long draft reserves more than one allocator page of the table.
        long_draft = dict(
            speculative_algorithm="NEXTN",
            speculative_num_steps=64,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=65,
        )
        assert context_len(dcp_size=2, **long_draft) == model_context_len - 257
        # Resolution builds the config before EAGLE picks its draft width.
        early = ServerArgs(
            model_path=checkpoint,
            page_size=64,
            dcp_size=4,
            speculative_algorithm="EAGLE",
        )
        with override_platform(is_sm90=True, is_sm100=False):
            assert ModelConfig.from_server_args(early).context_len == model_context_len


_SPLIT_INDEX_K_FIELDS = ("dsa_prefill_backend", "dsa_decode_backend", "kv_cache_dtype")


def _glm_overrides(*, is_sm90=True, **fields):
    args = dict(
        dcp_size=4,
        enable_hisparse=False,
        enable_hierarchical_cache=False,
        disaggregation_mode="null",
        speculative_eagle_topk=1,
        dsa_prefill_backend=None,
        dsa_decode_backend=None,
        dcp_replicate_q_proj=None,
        dcp_comm_backend=None,
        attention_backend=None,
        prefill_attention_backend=None,
        decode_attention_backend=None,
        enable_prefill_cp=False,
        kv_cache_dtype="auto",
        dsa_topk_backend="sgl-kernel",
        enable_return_indexer_topk=False,
        speculative_algorithm=None,
        speculative_dsa_topk_backend="sgl-kernel",
    )
    args.update(fields)
    with override_platform(is_npu=False, is_xpu=False, is_hip=False, is_sm90=is_sm90):
        overrides = _deepseek_family_overrides(
            SimpleNamespace(**args), _config("GlmMoeDsaForCausalLM")
        )
    return {k: v for k, v in overrides.items() if k in _SPLIT_INDEX_K_FIELDS}


def test_unset_fields_get_the_supported_values_only_under_dcp_on_sm90():
    assert _glm_overrides() == {
        "dsa_prefill_backend": "flashmla_sparse_q8",
        "dsa_decode_backend": "flashmla_kv",
        "kv_cache_dtype": "fp8_e4m3",
    }
    assert _glm_overrides(is_sm90=False, kv_cache_dtype="bfloat16") == {
        "dsa_prefill_backend": "trtllm",
        "dsa_decode_backend": "trtllm",
    }
    assert _glm_overrides(dcp_size=1, dsa_decode_backend="fa3") == {}


def test_explicit_supported_prefill_backend_is_kept():
    assert _glm_overrides(dsa_prefill_backend="flashmla_kv") == {
        "dsa_prefill_backend": "flashmla_kv",
        "dsa_decode_backend": "flashmla_kv",
        "kv_cache_dtype": "fp8_e4m3",
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("dsa_prefill_backend", "flashmla_sparse"),
        ("dsa_decode_backend", "trtllm"),
        ("kv_cache_dtype", "bfloat16"),
    ],
)
def test_unsupported_explicit_values_are_rejected(field, value):
    with pytest.raises(ValueError, match=field.replace("_", "-")):
        _glm_overrides(**{field: value})


def test_settings_the_sharded_top_k_cannot_serve_are_rejected():
    """The ranks merge local top-k through the fused sgl-kernel v2 path and
    keep rank-local slots, so another backend or a rank-0 broadcast would
    attend the wrong KV rows."""
    for fields in (
        {"dsa_topk_backend": "flashinfer"},
        {"speculative_algorithm": "NEXTN", "speculative_dsa_topk_backend": "torch"},
    ):
        with pytest.raises(ValueError, match="fused sgl-kernel v2"):
            _glm_overrides(**fields)
    for algorithm in (None, "ngram"):
        _glm_overrides(
            speculative_algorithm=algorithm, speculative_dsa_topk_backend="torch"
        )
    with envs.SGLANG_DSA_FUSE_TOPK.override(False):
        with pytest.raises(ValueError, match="SGLANG_DSA_FUSE_TOPK"):
            _glm_overrides()
    with envs.SGLANG_DSA_TOPK_BROADCAST.override(True):
        with pytest.raises(ValueError, match="SGLANG_DSA_TOPK_BROADCAST"):
            _glm_overrides()
    with pytest.raises(ValueError, match="--enable-return-indexer-topk"):
        _glm_overrides(enable_return_indexer_topk=True)


@pytest.mark.parametrize("mode", [ForwardMode.EXTEND, ForwardMode.MIXED])
def test_flashmla_kv_prefill_top_k_is_ragged_under_split_index_k(mode):
    """A mixed batch prefills from the gathered KV like an extend, so its top-k
    must address that buffer too; a paged top-k would export widened slots as
    the draft's seed."""
    backend = _backend(shards_index_k=True)
    backend.dsa_kv_cache_store_fp8 = True
    backend.dsa_prefill_impl = "flashmla_kv"
    assert backend.get_topk_transform_method(mode) == TopkTransformMethod.RAGGED


def test_prefix_rows_index_the_ragged_gathered_kv_under_split_index_k():
    """Under split index-K the prefix KV is the buffer dcp_gather_kv_cache
    returns in position order, so its rows are 0..n-1, not the DCP-widened
    slot ids page_table_1_flattened holds."""
    widened_slots = torch.tensor([8, 9, 10, 40, 41], dtype=torch.int32)
    gathered = torch.arange(len(widened_slots)) * 10
    backend = _backend(shards_index_k=True, page_table_1_flattened=widened_slots)
    assert torch.equal(gathered[backend._ragged_prefix_kv_rows()], gathered)


@pytest.mark.parametrize("mode", EXTEND_MODES, ids=lambda m: m.name)
def test_forward_mla_merges_exactly_the_extends_that_return_dcp_partials(mode):
    """Under split index-K an extend returns (o, lse) partials exactly when the
    backend attends its local KV shard, so forward_mla must merge across DCP
    ranks for those modes and for no other extend."""
    backend = _backend(shards_index_k=True)
    layer = SimpleNamespace(dcp_size=4, use_dsa=True)
    with patch(f"{FORWARD_MLA}.dsa_shards_index_k", return_value=True):
        merged = DeepseekMLAForwardMixin.is_dcp_mla_decode_phase(
            layer, SimpleNamespace(forward_mode=mode)
        )
    assert merged == backend._attends_local_kv_shard(mode)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

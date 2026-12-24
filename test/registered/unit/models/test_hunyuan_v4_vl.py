import json
import struct
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.speculative.dflash import (
    compute_dflash_correct_drafts_and_bonus,
)
from sglang.srt.arg_groups.memory_hook import _req_to_token_table_mb
from sglang.srt.arg_groups.overrides import (
    collect_model_override_declarations,
    resolution_result,
)
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.configs.hy_v4 import HYV4Config, HYV4VLConfig
from sglang.srt.configs.hy_v4_dfly import (
    build_hyv4_dfly_draft_config,
    check_hyv4_dfly_quant_config,
    resolve_hyv4_dfly_spec,
)
from sglang.srt.configs.hy_v4_flash import (
    INDEXPOOL_RING_SIZE,
    HYV4FlashConfig,
    parse_dfly_config,
)
from sglang.srt.configs.model_config import ModelConfig, is_deepseek_dsa
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    DSAMetadata,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    MM_PAD_SHIFT_VALUE,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner_components.ngram_embedding_manager import (
    NgramEmbeddingManager,
)
from sglang.srt.models import hunyuan_v4_vl
from sglang.srt.models.hunyuan_v4 import HYV4_PACKED_MODULES_MAPPING
from sglang.srt.models.hunyuan_v4_dfly import (
    DFlyDraftModel,
    HYV4DFlyConfidenceHead,
    HYV4DFlyFusion,
    HYV4DFlyLogitCorrection,
)
from sglang.srt.models.hunyuan_v4_flash import (
    FlashEngramHasher,
    HYV4FlashForConditionalGeneration,
    _MRopePositionStore,
    _resolve_hyv4_flash_weight_scale,
    _RowLayout,
)
from sglang.srt.models.hunyuan_v4_flash_dfly import HYV4FlashDFly
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_context, get_parallel, override_platform
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.sampling.verify_accept import BlockAccept
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_utils import block_accept_tokens
from sglang.srt.speculative.dfly_utils import (
    DFLY_DISCARD_SLOT,
    DFlyProducerCapture,
    VLDFlyRequestState,
    build_dfly_sparse_indices,
    dfly_full_width_lengths,
    dfly_source_rows,
    dfly_sparse_attention_metadata,
    plan_dfly_block,
    split_dfly_drafts_for_verify,
)
from sglang.srt.speculative.dfly_validation import validate_dfly_request
from sglang.srt.speculative.dfly_worker_v2 import DFlyWorkerV2, VLDFlyExecution
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils.async_probe import sanitize_nan_logits
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

TEXT_OVERRIDES = dict(
    vocab_size=256,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=1,
    num_attention_heads=4,
    num_key_value_heads=4,
    q_lora_rank=16,
    kv_lora_rank=8,
    qk_nope_head_dim=8,
    qk_rope_head_dim=8,
    v_head_dim=16,
    index_topk=8,
    index_head_dim=8,
    index_n_heads=2,
    max_position_embeddings=512,
)

VISION_OVERRIDES = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=1,
    num_attention_heads=4,
    max_image_size=64,
)


def test_vl_config_nested_text_wins_and_flat_fields_fill_gaps():
    config = HYV4VLConfig(
        text_config={
            "hidden_size": 128,
            "rope_parameters": {"rope_theta": 7000.0, "mrope_section": [4, 2, 2]},
        },
        hidden_size=64,
        num_hidden_layers=2,
        rope_scaling={"rope_theta": 5000.0},
    )
    assert config.text_config.hidden_size == 128
    assert config.text_config.num_hidden_layers == 2
    assert config.vision_config.out_hidden_size == 128
    rope = config.text_config.rope_parameters
    assert rope["rope_theta"] == 7000.0
    assert rope["mrope_section"] == [4, 2, 2]
    assert rope["rope_type"] == "default"
    assert rope["mrope_interleaved"] is True


def test_text_architecture_must_support_dsa():
    with pytest.raises(ValueError, match="text_config.architectures"):
        HYV4VLConfig(text_config={"architectures": ["LlamaForCausalLM"]})


def test_vl_config_with_deepseek_sparse_attention_layers_saves_and_reloads(tmp_path):
    """Checkpoints spell DSA layers deepseek_sparse_attention; save_pretrained must
    pass Transformers' layer_types validation and reload on DSA."""
    layer_types = ["deepseek_sparse_attention"] * TEXT_OVERRIDES["num_hidden_layers"]
    config = HYV4VLConfig(
        text_config=TEXT_OVERRIDES
        | {
            "layer_types": layer_types,
            "architectures": ["HYV4VLForConditionalGeneration"],
        },
        vision_config=VISION_OVERRIDES,
    )
    config.save_pretrained(tmp_path)
    restored = HYV4VLConfig.from_pretrained(tmp_path)
    assert restored.text_config.layer_types == config.text_config.layer_types
    assert restored.text_config.architectures == ["HYV4ForCausalLM"]
    assert is_deepseek_dsa(restored.text_config)


def test_hf_to_sglang_mapper_covers_checkpoint_prefixes():
    mapper = hunyuan_v4_vl.HYV4VLForConditionalGeneration.hf_to_sglang_mapper
    cases = {
        "vit.embeddings.patch_embedding.weight": "visual.embeddings.patch_embedding.weight",
        "vit.vit.layers.0.mlp.dense_h_to_4h.weight": "visual.layers.0.mlp.dense_h_to_4h.weight",
        "model.embed_tokens.weight": "language_model.model.embed_tokens.weight",
        "model.layers.1.mlp.gate.wg.weight": "language_model.model.layers.1.mlp.gate.weight",
    }
    mapped = mapper.apply_dict({name: None for name in cases})
    assert set(mapped) == set(cases.values())


def _dfly_text_config(**dfly_overrides):
    # Six layers: indexer_types full, full, shared, shared, shared, full. No
    # architectures: the indexer layout is read from the config itself.
    keys = dict(
        dfly_num_hidden_layers=2,
        dfly_block_size=4,
        dfly_mask_token_id=250,
        dfly_target_index_layer=[1, 5],
        dfly_target_kv_layers=[3, 4],
        dfly_context_local_window=64,
    )
    return HYV4Config(
        **TEXT_OVERRIDES | {"num_hidden_layers": 6} | keys | dfly_overrides
    )


@pytest.mark.parametrize("nested", [False, True], ids=["top_level", "text_config"])
def test_dfly_spec_follows_the_reference_contract(nested):
    """dfly_* keys resolve from either config level; the draft width counts the
    anchor query and the block-aligned top-k holds history, window and block,
    while the target config stays untouched."""
    text = _dfly_text_config().to_dict()
    dfly = {k: text.pop(k) for k in list(text) if k.startswith("dfly_")}
    vl = HYV4VLConfig(
        text_config=text | dfly if nested else text,
        vision_config=VISION_OVERRIDES,
        **({} if nested else dfly),
    )
    spec = resolve_hyv4_dfly_spec(vl.text_config)
    assert spec.num_speculative_tokens == 3
    assert spec.target_index_layers == (1, 5)
    assert spec.target_kv_layers == (3, 4)
    # index_topk 8 + window 64 + 4 queries, rounded up to the 128-index block.
    assert spec.draft_index_topk == 128
    assert (
        resolve_hyv4_dfly_spec(
            vl.text_config, speculative_num_draft_tokens=8
        ).num_speculative_tokens
        == 7
    )
    scalar = _dfly_text_config(dfly_target_index_layer=5)
    assert resolve_hyv4_dfly_spec(scalar).target_index_layers == (5, 5)

    draft = build_hyv4_dfly_draft_config(vl.text_config, spec)
    assert draft.num_hidden_layers == 2 and not draft.enable_ihc
    assert vl.text_config.num_hidden_layers == 6
    assert vl.text_config.index_topk == 8 and vl.text_config.enable_ihc


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"dfly_target_index_layer": [1, 2]}, "indexer_types entry is 'full'"),
        ({"dfly_target_kv_layers": [3, 3]}, "distinct target KV layer"),
        ({"dfly_mask_token_id": 256}, "outside the vocabulary"),
        ({"dfly_block_size": 1}, "anchor plus drafts"),
    ],
)
def test_dfly_spec_rejects_configs_outside_the_reference_contract(overrides, match):
    with pytest.raises(ValueError, match=match):
        resolve_hyv4_dfly_spec(_dfly_text_config(**overrides))


def _dfly_server_args(path, **overrides):
    fields = dict(
        model_path=path,
        device="cuda",
        tp_size=2,
        speculative_algorithm="DFLY",
        disable_overlap_schedule=True,
        cuda_graph_config=CudaGraphConfig(
            decode=PhaseConfig(backend=Backend.DISABLED),
            prefill=PhaseConfig(backend=Backend.DISABLED),
        ),
    )
    server_args = ServerArgs(**(fields | overrides))
    server_args._model_config = ModelConfig(path)
    return server_args


def test_dfly_bundled_draft_and_strict_thinking(tmp_path):
    HYV4VLConfig(
        text_config=_dfly_text_config().to_dict(), vision_config=VISION_OVERRIDES
    ).save_pretrained(tmp_path)
    path = str(tmp_path)
    args = _dfly_server_args(path)
    handle_speculative_decoding(args)
    assert resolution_result(args, "speculative_draft_model_path") == path
    assert resolution_result(args, "speculative_num_draft_tokens") == 4
    assert resolution_result(args, "max_running_requests") == 48
    with pytest.raises(ValueError, match="--enable-strict-thinking"):
        handle_speculative_decoding(
            _dfly_server_args(path, enable_strict_thinking=True)
        )


def test_dfly_greedy_request_contract():
    req = Req(
        rid="r",
        origin_input_text="hi",
        origin_input_ids=[1],
        sampling_params=SamplingParams(top_k=1),
    )
    assert validate_dfly_request(req, targets_hy4_flash=False) is None
    req.sampling_params.top_k = 2
    assert "greedily" in validate_dfly_request(req, targets_hy4_flash=False)
    req.sampling_params.top_k = 1
    req.sampling_params.regex = "a+"
    assert "grammar" in validate_dfly_request(req, targets_hy4_flash=False)


def test_dfly_block_writes_and_reads_only_for_active_requests():
    """A request without a sampled bonus token or whose block crosses the
    context writes only the discard slot and reads no KV, and its verify rows
    stay inside the RoPE table; an active request, also one whose block ends
    exactly at the context, writes exactly its verify slots."""
    max_context_len, query_width = 32, 4
    verify_slots = torch.arange(101, 101 + 4 * query_width).view(4, query_width)
    block = plan_dfly_block(
        bonus_tokens=torch.tensor([7, 8, 9, 6]),
        anchors=torch.tensor([10, 10, 30, 28]),
        sampled=torch.tensor([True, False, True, True]),
        verify_slots=verify_slots,
        mask_token_id=250,
        max_context_len=max_context_len,
    )
    assert block.active.tolist() == [True, False, False, True]
    writes = block.write_slots.view(4, query_width)
    assert torch.equal(writes[block.active], verify_slots[block.active])
    assert (writes[~block.active] == DFLY_DISCARD_SLOT).all()
    input_ids = block.input_ids.view(4, query_width)
    assert input_ids[:, 0].tolist() == [7, 0, 0, 6]
    assert (input_ids[:, 1:] == 250).all()
    assert block.positions.max() < max_context_len
    assert block.verify_positions.max() < max_context_len
    assert block.verify_positions[[0, 3]].tolist() == [
        [10, 11, 12, 13],
        [28, 29, 30, 31],
    ]
    rows = build_dfly_sparse_indices(
        target_rows=torch.zeros(4, 3, dtype=torch.int64),
        window_ids=torch.empty(4, 0, dtype=torch.int64),
        block_ids=block.positions,
        active=block.active,
        index_topk=128,
    ).view(4, query_width, 128)
    assert (rows[~block.active] == -1).all()


def test_dfly_next_step_state_comes_from_the_last_committed_row():
    """The last committed row seeds the next draft. Inactive drafts can only
    commit the bonus token, even when the target predicts the clamped ID."""
    query_width = 4
    bonus = torch.tensor([5, 5, 5])
    drafts = torch.tensor([[1, 2, 3], [1, 9, 3], [-1, -1, -1]])
    candidates, verify_input = split_dfly_drafts_for_verify(
        bonus_tokens=bonus, draft_tokens=drafts
    )
    assert verify_input.min() >= 0
    target_predict = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4], [0, 0, 0, 4]])
    accept_len, next_bonus = compute_dflash_correct_drafts_and_bonus(
        candidates=candidates, target_predict=target_predict
    )
    out_tokens, commit_lens = block_accept_tokens(candidates, accept_len, next_bonus)
    assert commit_lens.tolist() == [4, 2, 1]
    assert out_tokens[2, 0] == 0 and next_bonus.tolist() == [4, 2, 0]

    source_rows = dfly_source_rows(query_width=query_width, commit_lens=commit_lens)
    query_start_loc = torch.arange(4) * query_width
    assert torch.equal(
        source_rows, query_start_loc[1:] - (query_width - commit_lens) - 1
    )
    anchors = torch.tensor([10, 20, 30])
    verify_positions = (anchors[:, None] + torch.arange(query_width)).flatten()
    assert torch.equal(verify_positions[source_rows] + 1, anchors + commit_lens)

    capture = DFlyProducerCapture(
        producer_layers=(5, 9), max_rows=12, topk=1, device="cpu"
    )
    topk = {i: torch.arange(12).view(12, 1) * 10 + i for i in (5, 7, 9)}
    capture.record(5, topk[5] + 1000)
    capture.begin(num_rows=12)
    for layer_id in (5, 7, 9):
        capture.record(layer_id, topk[layer_id])
    rows = capture.finish()[:, source_rows]
    assert rows[:, :, 0].tolist() == [[35, 55, 85], [39, 59, 89]]
    # A producer that skipped this forward keeps last forward's rows at a
    # valid address; that staleness must still refuse the capture.
    capture.begin(num_rows=2, keep_rows=torch.tensor([2, 7]))
    capture.record(5, topk[5])
    with pytest.raises(RuntimeError, match=r"skipped index layers \[9\]"):
        capture.finish()


def test_dfly_verify_sanitizes_nan_before_greedy_acceptance():
    logits = torch.tensor([[torch.nan, 1.0], [2.0, 1.0]])
    with (
        envs.SGLANG_SANITIZE_NAN_LOGITS.override(True),
        envs.SGLANG_ENABLE_NAN_LOGITS_CHECK.override(False),
        envs.SGLANG_ENABLE_ASYNC_ASSERT.override(False),
    ):
        sanitize_nan_logits(logits, "DFLY verify logits")
    accepted, bonus = compute_dflash_correct_drafts_and_bonus(
        candidates=torch.tensor([[0, 1]]), target_predict=logits.argmax(-1).view(1, 2)
    )
    assert accepted.item() == 1
    assert bonus.item() == 0


def test_dfly_rejects_stale_rows_after_reuse_or_flush():
    state = VLDFlyRequestState(
        num_rows=3,
        hidden_size=2,
        hidden_dtype=torch.float32,
        num_producers=1,
        topk=1,
        device="cpu",
    )
    rows = torch.tensor([2, 1])
    kw = dict(
        rows_cpu=rows,
        rows=rows,
        generations=torch.tensor([1, 1]),
        committed_len=torch.tensor([10, 20]),
    )
    state.write(
        **kw, hidden=torch.zeros(2, 2), topk=torch.zeros(1, 2, 1, dtype=torch.int32)
    )
    assert state.live(**kw).all()
    assert not state.live(
        **(
            kw
            | dict(
                generations=torch.tensor([2, 1]), committed_len=torch.tensor([10, 21])
            )
        )
    ).any()
    state.invalidate_all()
    assert not state.live(**kw).any()


def test_hy4_request_table_reserve_matches_the_runtime_table():
    """Include the padding row and match the runtime dtype."""
    cfg = ServerArgs(model_path="dummy", max_running_requests=3, attn_dp_size=1)
    pool = ReqToTokenPool(3, 40, device="cpu", enable_memory_saver=False)
    assert _req_to_token_table_mb(cfg, 40) * (1 << 20) == pool.req_to_token.nbytes


@pytest.fixture
def interpreted_dfly(monkeypatch):
    import importlib

    import triton.language as tl
    from triton.runtime.interpreter import InterpretedFunction
    from triton.runtime.jit import JITFunction

    from sglang.kernels.ops.attention import dfly as sparse_ops

    # Gluon imports the original standard-library JIT functions on first use.
    importlib.import_module("triton.experimental.gluon")
    for module in (tl, tl.standard):
        for name, fn in vars(module).copy().items():
            if isinstance(fn, JITFunction):
                monkeypatch.setattr(module, name, InterpretedFunction(fn.fn))

    kernel = sparse_ops._build_dfly_sparse_indices_stacked_kernel
    monkeypatch.setattr(
        sparse_ops,
        "_build_dfly_sparse_indices_stacked_kernel",
        InterpretedFunction(kernel.fn),
    )


@pytest.mark.parametrize(
    "capacity,row,topk_capacity",
    [(32768, 32767, 32768), (8192, 0, 131072)],
)
def test_dfly_fused_sparse_offsets_beyond_int32(
    interpreted_dfly, monkeypatch, capacity, row, topk_capacity
):
    """Large fixed-buffer strides must not wrap sparse reads or writes below base."""
    import triton.language as tl
    from triton.runtime.interpreter import TensorHandle, interpreter_builder

    from sglang.kernels.ops.attention import dfly as sparse_ops

    width, topk, out_width, producers = 16, 4096, 4224, 5
    metadata = torch.zeros(1, dtype=torch.int64)
    active = torch.ones(1, dtype=torch.bool)
    history = torch.zeros(1, dtype=torch.int32)
    out = torch.zeros(1, dtype=torch.int32)
    reads, writes = {}, {}
    load = interpreter_builder.create_masked_load
    program_id = interpreter_builder.create_get_program_id

    def sampled_program_id(axis):
        value = program_id(axis)
        if axis == 0:
            value.data[:] = row
        elif axis == 1:
            value.data[:] *= width - 1
        return value

    def record_offsets(records, ptrs, mask, tensor):
        _, query, plane = interpreter_builder.grid_idx
        offsets = (
            ptrs.data.astype("int64") - tensor.data_ptr()
        ) // tensor.element_size()
        records.setdefault((plane, query * (width - 1)), []).extend(
            offsets[mask.data.astype(bool)].tolist()
        )

    def record_load(ptrs, mask, other, *args, **kwargs):
        dtype = ptrs.get_element_ty()
        if dtype == tl.int32:
            record_offsets(reads, ptrs, mask, history)
            tensor = history
        else:
            tensor = metadata if dtype == tl.int64 else active
        # Redirect all reads before dereferencing the virtual multi-GiB addresses.
        safe_ptrs = TensorHandle(ptrs.data * 0 + tensor.data_ptr(), ptrs.dtype)
        return load(safe_ptrs, mask, other, *args, **kwargs)

    def record_store(ptrs, value, mask, *args, **kwargs):
        record_offsets(writes, ptrs, mask, out)

    monkeypatch.setattr(
        interpreter_builder, "create_get_program_id", sampled_program_id
    )
    monkeypatch.setattr(interpreter_builder, "create_masked_load", record_load)
    monkeypatch.setattr(interpreter_builder, "create_masked_store", record_store)
    sparse_ops._build_dfly_sparse_indices_stacked_kernel[(1, 2, producers)](
        history,
        metadata,
        metadata,
        active,
        metadata,
        metadata,
        out,
        REQ_STRIDE=1,
        TOPK_PLANE_STRIDE=topk_capacity * topk,
        CONTEXT_STRIDE=1,
        OUT_PLANE_STRIDE=capacity * width * out_width,
        TOPK=topk,
        WINDOW=0,
        WIDTH=width,
        OUT_WIDTH=out_width,
        PHYSICAL=False,
        BLOCK=256,
        SEARCH_STEPS=1,
    )
    for plane in range(producers):
        for query in (0, width - 1):
            expected_reads = (
                torch.arange(topk, dtype=torch.int64) + plane * topk_capacity * topk
            )
            expected_writes = (
                torch.arange(out_width, dtype=torch.int64)
                + ((plane * capacity + row) * width + query) * out_width
            )
            assert reads[plane, query] == expected_reads.tolist()
            assert writes[plane, query] == expected_writes.tolist()


def test_hyv4_flash_modelopt_fp4_scale_and_exclusion_mapping():
    p = "model.layers"
    nvfp4_p = {f"{p}.1.mlp.experts.{w}_weight_scale" for w in ("w13", "w2")} | {
        f"{p}.0.self_attn.o_proj.weight_scale_inv"
    }
    fp8_p = {
        f"{p}.{s}"
        for s in (
            "1.mlp.experts.w13_weight_scale_inv",
            "1.mlp.experts.w13_weight_scale",
            "0.mlp.gate_up_proj.weight_scale_inv",
            "0.self_attn.fused_qkv_a_proj_with_mqa.weight_scale_inv",
        )
    }
    for rel, params, inv, sfx in (
        ("1.mlp.experts.0.gate_proj", nvfp4_p, False, "weight_scale"),
        ("1.mlp.experts.0.down_proj", nvfp4_p, False, "weight_scale"),
        ("0.self_attn.o_proj", nvfp4_p, False, "weight_scale_inv"),
        ("1.mlp.experts.0.up_proj", fp8_p, True, "weight_scale_inv"),
        ("0.mlp.gate_proj", fp8_p, False, "weight_scale_inv"),
        ("0.self_attn.q_a_proj", fp8_p, False, "weight_scale_inv"),
    ):
        actual = _resolve_hyv4_flash_weight_scale(
            f"{p}.{rel}.weight_scale", params, prefer_inv=inv
        )
        assert actual == f"{p}.{rel}.{sfx}"

    cls = HYV4FlashForConditionalGeneration
    quant_cfg = ModelOptFp4Config.from_config(
        {
            "quant_algo": "NVFP4",
            "group_size": 16,
            "ignore": [
                "vit*",
                f"{p}.0.self_attn.q_a_proj",
                f"{p}.0.self_attn.kv_a_proj_with_mqa",
                f"{p}.1.self_attn.compressed_indexer.query_projection",
                f"{p}.1.mlp.routed_expert_down_proj",
            ],
            "packed_modules_mapping": cls.packed_modules_mapping,
        }
    )
    quant_cfg.apply_weight_name_mapper(cls.hf_to_sglang_mapper)
    for excluded in (
        "visual.layers.0.mlp.dense_h_to_4h",
        f"{p}.1.self_attn.indexer.query_projection",
        f"{p}.1.mlp.routed_latent_down",
    ):
        assert quant_cfg.is_layer_excluded(excluded)
    assert is_layer_skipped(
        f"{p}.0.self_attn.fused_qkv_a_proj_with_mqa",
        quant_cfg.exclude_modules,
        quant_cfg.packed_modules_mapping,
    )
    assert not quant_cfg.is_layer_excluded(f"{p}.1.mlp.experts")


def _flash_v2_config_dict(**overrides):
    n = 6
    text = TEXT_OVERRIDES | {
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": n,
        "q_lora_rank": 128,
        "kv_lora_rank": 128,
        "qk_nope_head_dim": 64,
        "qk_rope_head_dim": 64,
        "v_head_dim": 64,
        "index_topk": 64,
        "compressed_indexer_group_topk": 16,
        "index_head_dim": 128,
        "layer_types": ["deepseek_sparse_attention"] * n,
        "mlp_layer_types": ["dense"] * n,
        "indexer_types": ["full"] * n,
    }
    return {
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
        "text_config": text,
        "vision_config": VISION_OVERRIDES | {"out_hidden_size": 256},
        "dfly_num_hidden_layers": 5,
        "dfly_block_size": 8,
        "dfly_mask_token_id": 250,
        "dfly_target_index_layer": [1, 2, 3, 4, 5],
        "dfly_target_kv_layers": [1, 2, 3, 4, 5],
        "dfly_target_index_topk": 64,
        "dfly_intermediate_size": 512,
        "dfly_mtp_fusion": "fuse012",
        "dfly_use_mtp_fuse012": True,
        "dfly_enable_hidden_correction": False,
        "dfly_enable_logit_correction": True,
        "dfly_logit_correction_rank": 128,
        "dfly_logit_correction_intermediate_size": 256,
        "dfly_logit_correction_num_slots": 7,
        "dfly_sample_from_anchor": True,
        "dfly_enable_confidence_head": True,
        "dfly_confidence_head_with_lc": True,
        "dfly_attn_post_proj_norm": True,
        **overrides,
    }


def _dfly_int4_quant_config():
    def grp(is_int4, act_strategy, targets, **act_kw):
        w = (
            {"num_bits": 4, "type": "int", "strategy": "group", "group_size": 128}
            if is_int4
            else {
                "num_bits": 8,
                "type": "float",
                "strategy": "block",
                "block_structure": [128, 128],
            }
        )
        return {
            "format": "pack-quantized" if is_int4 else "float-quantized",
            "weights": {**w, "symmetric": True, "dynamic": False},
            "input_activations": {
                "num_bits": 8,
                "type": "float",
                "strategy": act_strategy,
                "symmetric": True,
                "dynamic": True,
                **act_kw,
            },
            "targets": targets,
        }

    p = r"re:.*model\.dfly_layers"
    lc_re = rf"{p}\.logit_correction\.(?:gate_proj|up_proj|down_proj|out_proj)$"
    return {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "config_groups": {
            "draft_fp8_block_dfly": {
                **grp(
                    False,
                    "tensor",
                    [
                        rf"{p}\.\d+\.mlp\.(?:down_proj|gate_proj|up_proj)$",
                        rf"{p}\.\d+\.self_attn\.(?:linear_gate|o_proj|q_b_proj)$",
                    ],
                ),
                "dfly_private_lm_head": grp(
                    False, "group", [rf"{p}\.lm_head$"], group_size=128
                ),
                "dfly_lc_proj": grp(True, "token", [lc_re]),
            }
        },
        "ignore": [
            rf"{p}\.\d+\.self_attn\.(?:kv_a_proj_with_mqa|kv_b_proj|q_a_proj)$",
            rf"{p}\.confidence_head\.proj$",
            rf"{p}\.mtp_fusion\.eh_proj$",
        ],
    }


def _hy4_flash_config(**extra):
    mrope = {
        "rope_theta": 10000.0,
        "mrope_section": [12, 10, 10],
        "mrope_interleaved": True,
    }
    text = TEXT_OVERRIDES | {
        "moe_intermediate_size": 64,
        "num_hidden_layers": 2,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "q_lora_rank": 32,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 64,
        "index_topk": 16,
        "compressed_indexer_group_topk": 4,
        "compressed_indexer_num_attention_heads": 2,
        "index_head_dim": 128,
        "sliding_window": 64,
        "layer_types": ["deepseek_sparse_attention", "sliding_attention"],
        "mlp_layer_types": ["dense", "sparse"],
        "indexer_types": ["full", "full"],
        "engram_layer_ids": [1],
        "engram_n_embed_per_ngram": 16,
        "engram_n_head_per_ngram": 2,
        "engram_pad_id": 2,
        "engram_layer_head_vocab_sizes": {"1": [[17, 19], [23, 29]]},
        "rope_parameters": {
            k: dict(mrope) for k in ("deepseek_sparse_attention", "sliding_attention")
        },
    }
    return HYV4FlashConfig(
        architectures=["HYV4FlashForConditionalGeneration"],
        text_config=text,
        vision_config=VISION_OVERRIDES | {"out_hidden_size": 64},
        image_token_id=240,
        video_token_id=244,
        dfly_num_hidden_layers=1,
        dfly_block_size=4,
        dfly_mask_token_id=250,
        dfly_target_index_layer=[0],
        dfly_target_kv_layers=[0],
        dfly_target_index_topk=16,
        **extra,
    )


def test_dfly_v2_and_v1_flash_config_startup_and_validation(tmp_path):
    """DFly v2 separates query_width=7 from verify_block_size=8 when
    sample_from_anchor=True, keeps v1 at Q=V=6, infers confidence_head_with_lc
    from safetensors headers, flattens nested INT4/FP8 config_groups, and
    rejects invalid CLI/HC+LC/slot/TP configs."""
    v2_dir = tmp_path / "v2"
    v2_dir.mkdir()
    v2_dict = _flash_v2_config_dict()
    v2_dict.pop("dfly_confidence_head_with_lc")
    (v2_dir / "config.json").write_text(json.dumps(v2_dict))
    hdr = json.dumps(
        {
            "model.dfly_layers.confidence_head.proj.weight": {
                "dtype": "BF16",
                "shape": [1, 256 + 128],
                "data_offsets": [0, 0],
            }
        }
    ).encode()
    (v2_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr)

    v2_cfg = HYV4FlashConfig.from_pretrained(v2_dir)
    for overrides, expected in (
        ({}, (7, 7, 8)),
        ({"speculative_dfly_block_size": 8}, (7, 7, 8)),
        ({"speculative_num_draft_tokens": 8}, (7, 7, 8)),
        ({"speculative_dfly_block_size": 7}, (6, 6, 7)),
    ):
        args = _dfly_server_args(str(v2_dir), tp_size=4, **overrides)
        handle_speculative_decoding(args)
        vw = resolution_result(args, "speculative_num_draft_tokens")
        assert vw == expected[2]
        p = parse_dfly_config(v2_cfg.text_config, vw, model_path=v2_dir, tp_size=4)
        assert (
            p.num_speculative_tokens,
            p.query_width,
            p.verify_block_size,
        ) == expected

    for bad_cli, match in (
        (
            {"speculative_dfly_block_size": 8, "speculative_num_draft_tokens": 7},
            "for DFLY they must match",
        ),
        (
            {"speculative_dfly_block_size": 0},
            "--speculative-dfly-block-size to be positive",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            handle_speculative_decoding(
                _dfly_server_args(str(v2_dir), tp_size=4, **bad_cli)
            )

    p_v2 = parse_dfly_config(v2_cfg.text_config, model_path=v2_dir, tp_size=4)
    assert (
        p_v2.block_size,
        p_v2.spec.mtp_fusion,
        p_v2.spec.confidence_head_with_lc,
    ) == (
        8,
        "fuse012",
        True,
    )

    legacy_v2_dir = tmp_path / "legacy_v2"
    legacy_v2_dir.mkdir()
    legacy_v2_dict = _flash_v2_config_dict(dfly_block_size=7)
    (legacy_v2_dir / "config.json").write_text(json.dumps(legacy_v2_dict))
    legacy_v2_cfg = HYV4FlashConfig(**legacy_v2_dict)
    for overrides, expected in (
        ({}, (6, 6, 7)),
        ({"speculative_dfly_block_size": 8}, (7, 7, 8)),
    ):
        args_legacy = _dfly_server_args(str(legacy_v2_dir), tp_size=4, **overrides)
        handle_speculative_decoding(args_legacy)
        vw = resolution_result(args_legacy, "speculative_num_draft_tokens")
        assert vw == expected[2]
        p_leg = parse_dfly_config(
            legacy_v2_cfg.text_config, vw if overrides else None, tp_size=4
        )
        assert (
            p_leg.num_speculative_tokens,
            p_leg.query_width,
            p_leg.verify_block_size,
        ) == expected

    v1_dir = tmp_path / "v1"
    v1_dir.mkdir()
    v1_dict = _flash_v2_config_dict(
        dfly_block_size=6,
        dfly_mtp_fusion="slot0",
        dfly_use_mtp_fuse012=False,
        dfly_enable_hidden_correction=True,
        dfly_hidden_correction_intermediate_size=256,
        dfly_enable_logit_correction=False,
        dfly_sample_from_anchor=False,
        dfly_enable_confidence_head=False,
    )
    (v1_dir / "config.json").write_text(json.dumps(v1_dict))
    for overrides in (
        {},
        {"speculative_dfly_block_size": 6},
        {"speculative_num_draft_tokens": 6},
    ):
        args_v1 = _dfly_server_args(str(v1_dir), tp_size=4, **overrides)
        handle_speculative_decoding(args_v1)
        assert resolution_result(args_v1, "speculative_num_draft_tokens") == 6
    p_v1 = parse_dfly_config(HYV4FlashConfig(**v1_dict).text_config, tp_size=4)
    assert (p_v1.num_speculative_tokens, p_v1.query_width, p_v1.verify_block_size) == (
        5,
        6,
        6,
    )

    int4_quant = _dfly_int4_quant_config()
    check_hyv4_dfly_quant_config(int4_quant)
    int4_cfg = HYV4FlashConfig(
        **_flash_v2_config_dict(
            dfly_has_own_lm_head=True, quantization_config=int4_quant
        )
    )
    assert set(int4_cfg.quantization_config["config_groups"]) == {
        "draft_fp8_block_dfly",
        "dfly_private_lm_head",
        "dfly_lc_proj",
    }

    for overrides, hook_err, parse_err in (
        ({"dfly_block_size": 1}, r"\[2, 17\]", "2..17 tokens"),
        ({"dfly_block_size": 18}, r"\[2, 17\]", "2..17 tokens"),
        ({"dfly_block_size": True}, "must be int", "2..17 tokens"),
        ({"dfly_sample_from_anchor": "true"}, "must be boolean", "must be boolean"),
        ({"dfly_sample_from_anchor": 1}, "must be boolean", "must be boolean"),
    ):
        bad_dir = tmp_path / f"bad_{len(list(tmp_path.iterdir()))}"
        bad_dir.mkdir()
        bad_dict = _flash_v2_config_dict(**overrides)
        (bad_dir / "config.json").write_text(json.dumps(bad_dict))
        with pytest.raises(ValueError, match=hook_err):
            handle_speculative_decoding(_dfly_server_args(str(bad_dir), tp_size=4))
        with pytest.raises(ValueError, match=parse_err):
            parse_dfly_config(HYV4FlashConfig(**bad_dict).text_config, tp_size=4)

    for overrides, error in (
        ({"dfly_enable_hidden_correction": True}, "cannot both be set"),
        ({"dfly_logit_correction_num_slots": 6}, "logit_correction_num_slots"),
        (
            {"dfly_logit_correction_intermediate_size": 250},
            "dfly_logit_correction_intermediate_size",
        ),
    ):
        cfg = HYV4FlashConfig(**_flash_v2_config_dict(**overrides))
        with pytest.raises(ValueError, match=error):
            parse_dfly_config(cfg.text_config, tp_size=4)
    bad_vocab = _flash_v2_config_dict(dfly_mask_token_id=200)
    bad_vocab["text_config"] = dict(bad_vocab["text_config"], vocab_size=250)
    with pytest.raises(ValueError, match="vocab_size"):
        parse_dfly_config(HYV4FlashConfig(**bad_vocab).text_config, tp_size=4)


def test_dfly_v2_fusion_logit_correction_and_confidence_parity():
    """Verify numerical parity against reference math for slot0/fuse012 fusion,
    low-rank logit correction, confidence head, fp32 lm_head, and deterministic
    lowest-id tie-breaking."""
    torch.manual_seed(7)
    grp = SimpleNamespace(
        is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
    )

    def rms(x, w, eps=1e-5):
        xf = x.float()
        return (
            xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()
        ).to(x.dtype)

    with (
        get_context().override_server_args(
            model_path="dummy", device="cuda", tp_size=1
        ),
        get_parallel().override(tp_rank=0, tp_size=1, tp_group=grp, pp_group=grp),
    ):
        cfg = SimpleNamespace(hidden_size=16, rms_norm_eps=1e-5, vocab_size=128)
        for mode in ("slot0", "fuse012"):
            fusion = HYV4DFlyFusion(cfg, mode=mode).to(torch.bfloat16)
            with torch.no_grad():
                for param in fusion.parameters():
                    param.normal_(0, 0.2)
            blocks = torch.randn(3, 7, 16, dtype=torch.bfloat16)
            target_h = torch.randn(3, 16, dtype=torch.bfloat16)
            actual = fusion(blocks.clone(), target_h)
            cat_in = torch.cat(
                (
                    rms(blocks[:, 0], fusion.enorm.weight),
                    rms(target_h, fusion.hnorm.weight),
                ),
                -1,
            )
            fused_ref = F.linear(cat_in, fusion.eh_proj.weight)
            expected = blocks.clone()
            expected[:, 0] += fusion.gate * fused_ref
            if mode == "fuse012":
                expected[:, 1] += fusion.gate1 * fused_ref
                expected[:, 2] += fusion.gate2 * fused_ref
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(actual[:, 3:], blocks[:, 3:], rtol=0, atol=0)

        H, R, LI, N, BS, V = 16, 8, 32, 7, 3, 256
        raw = _flash_v2_config_dict(
            dfly_mask_token_id=190,
            dfly_logit_correction_rank=R,
            dfly_logit_correction_intermediate_size=LI,
            dfly_enable_lm_head_fp32=True,
        )
        raw["text_config"] = dict(raw["text_config"], hidden_size=H, vocab_size=V)
        raw["vision_config"] = dict(raw["vision_config"], out_hidden_size=H)
        spec = parse_dfly_config(HYV4FlashConfig(**raw).text_config).spec

        draft = DFlyDraftModel()
        embed_w, head_w = torch.randn(V, H), torch.randn(V, H)
        draft.embed_tokens = lambda ids: embed_w[ids]
        lc = HYV4DFlyLogitCorrection(
            SimpleNamespace(hidden_size=H, rms_norm_eps=1e-5, vocab_size=V),
            rank=R,
            intermediate_size=LI,
            num_slots=N,
        )
        gate_w, up_w = torch.randn(LI, 2 * H), torch.randn(LI, 2 * H)
        down_w, out_w = torch.randn(R, LI), torch.randn(V, R)
        head_w[17].copy_(head_w[V - 5])
        out_w[17].copy_(out_w[V - 5])
        with torch.no_grad():
            lc.hidden_norm.weight.normal_()
            lc.embed_norm.weight.normal_()
            lc.gate_up_proj.weight[:LI].copy_(gate_w)
            lc.gate_up_proj.weight[LI:].copy_(up_w)
            lc.down_proj.weight.copy_(down_w)
            lc.out_proj.weight.copy_(out_w)
            lc.slot_scale.copy_(torch.linspace(0.5, 1.7, N))
            draft.confidence_head = HYV4DFlyConfidenceHead(H + R)
            draft.confidence_head.proj.weight.normal_()
            draft.confidence_head.proj.bias.normal_()
        draft.logit_correction = lc
        draft.confidence_head_with_lc = True
        draft.hidden_correction = None

        lm_head = ParallelLMHead(V, H)
        lm_head.weight.data.copy_(head_w)
        hidden, bonus = torch.randn(BS, N, H), torch.tensor([3, 11, 29])
        conf_actual = torch.zeros(BS, N)
        actual_drafts = draft._propose_drafts(
            hidden,
            bonus,
            spec=spec,
            lm_head=lm_head,
            vocab_size=V,
            confidence_out=conf_actual,
        )

        prev_ref, drafts_ref, conf_ref = bonus.clone(), [], torch.zeros(BS, N)
        base_ref = hidden @ head_w.T
        for s in range(N):
            sh = hidden[:, s]
            comb = torch.cat(
                (
                    rms(sh, lc.hidden_norm.weight),
                    rms(embed_w[prev_ref], lc.embed_norm.weight),
                ),
                -1,
            )
            low = (
                F.linear(F.silu(F.linear(comb, gate_w)) * F.linear(comb, up_w), down_w)
                * lc.slot_scale[s]
            )
            conf_ref[:, s] = torch.sigmoid(
                draft.confidence_head.proj(torch.cat((sh, low), -1)).squeeze(-1)
            )
            prev_ref = (base_ref[:, s] + F.linear(low, out_w)).argmax(dim=-1)
            drafts_ref.append(prev_ref)
        assert torch.equal(actual_drafts, torch.stack(drafts_ref, dim=1))
        torch.testing.assert_close(conf_actual, conf_ref, rtol=1e-5, atol=1e-5)


def _dfly_target_meta(eager: bool):
    pt = torch.stack(
        [
            torch.arange(1000, 1032, dtype=torch.int32),
            torch.arange(2000, 2032, dtype=torch.int32),
        ]
    ).repeat_interleave(8, dim=0)
    q_cu, s20 = (
        torch.arange(17, dtype=torch.int32),
        torch.full((16,), 20, dtype=torch.int32),
    )
    return DSAMetadata(
        page_size=1,
        cache_seqlens_int32=torch.tensor([20, 24], dtype=torch.int32),
        max_seq_len_q=1,
        max_seq_len_k=32,
        cu_seqlens_q=q_cu,
        cu_seqlens_k=torch.tensor([0, 20, 44], dtype=torch.int32),
        seq_lens_sum=44,
        page_table_1=pt,
        real_page_table=pt,
        dsa_cache_seqlens_int32=s20,
        dsa_cu_seqlens_q=q_cu,
        dsa_cu_seqlens_k=torch.arange(0, 321, 20, dtype=torch.int32),
        dsa_seqlens_expanded=s20,
        dsa_extend_seq_lens_list=[8, 8] if eager else [1] * 16,
    )


def test_dfly_v2_vl_slot_layout():
    block = plan_dfly_block(
        bonus_tokens=torch.tensor([9, 10]),
        anchors=torch.tensor([24, 25]),
        sampled=torch.tensor([True, True]),
        verify_slots=torch.arange(14).view(2, 7) + 100,
        mask_token_id=250,
        max_context_len=32,
        verify_width=8,
    )
    assert block.active.tolist() == [True, False]
    assert (block.positions.shape, block.verify_positions.shape) == ((2, 7), (2, 8))

    seen = {}

    class _StubVLDraft:
        spec = SimpleNamespace(
            query_width=7,
            verify_width=8,
            num_speculative_tokens=7,
            mask_token_id=250,
            context_local_window=0,
            draft_index_topk=128,
        )
        is_mrope_enabled = False

        @staticmethod
        def forward_block(
            *, input_ids, positions, forward_batch, target_hidden, topk_indices
        ):
            seen["n"] = input_ids.shape[0]
            seen["loc"] = forward_batch.out_cache_loc.tolist()
            return torch.zeros((input_ids.shape[0], 8))

        @staticmethod
        def propose(hidden_states, bonus_tokens, active):
            out = (
                torch.arange(1, 8).expand(bonus_tokens.shape[0], 7)
                + bonus_tokens[:, None] * 10
            )
            return out.masked_fill(~active[:, None], -1)

    vl_state = VLDFlyRequestState(
        num_rows=4,
        hidden_size=8,
        hidden_dtype=torch.float32,
        num_producers=1,
        topk=4,
        device="cpu",
    )
    exec_v2 = VLDFlyExecution(
        draft_model=_StubVLDraft(),
        state=vl_state,
        draft_topk_planes=(0,),
        physical_ids=True,
        max_context_len=64,
        req_to_token=torch.zeros((4, 64), dtype=torch.int32),
        runner_ids=SimpleNamespace(bind_own_plan=lambda fb: None),
        block_spec_info=None,
        max_requests=3,
        device="cpu",
    )
    exec_v2.stage(live=torch.tensor([True, False]))
    verify_ids = torch.zeros(16, dtype=torch.int64)
    verify_ids[0], verify_ids[8] = 3, 5
    fb = ForwardBatch(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=2,
        input_ids=verify_ids,
        req_pool_indices=torch.tensor([1, 2]),
        seq_lens=torch.tensor([10, 12]),
        out_cache_loc=torch.arange(200, 216),
        seq_lens_sum=22,
    )
    meta = SimpleNamespace(forward_metadata=_dfly_target_meta(True))
    with forward_context(ForwardContext(attn_backend=meta), forward_batch=fb):
        exec_v2.draft_into_verify(input_ids=verify_ids, forward_batch=fb)
    assert (seen["n"], seen["loc"]) == (14, list(range(200, 207)) + [0] * 7)
    assert exec_v2.candidates(2).tolist() == [[3, *range(31, 38)], [5, *([-1] * 7)]]
    assert verify_ids.view(2, 8).tolist() == [[3, *range(31, 38)], [5, *([0] * 7)]]


@pytest.mark.parametrize("precision", ["bf16", "int4"])
def test_dfly_v2_weight_loading(precision):
    if precision == "int4":
        pytest.importorskip(
            "sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a8_fp8",
            reason="INT4 logit correction requires compressed-tensors W4A8 FP8 support",
        )
    prev_dtype = torch.get_default_dtype()
    grp = SimpleNamespace(
        is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
    )
    one_layer = {
        "dfly_num_hidden_layers": 1,
        "dfly_target_index_layer": [1],
        "dfly_target_kv_layers": [1],
    }
    par_kw = {
        **{
            k: 1
            for k in (
                "tp_size",
                "attn_tp_size",
                "attn_dp_size",
                "attn_cp_size",
                "attn_dcp_size",
            )
        },
        "tp_rank": 0,
        "attn_tp_rank": 0,
        "tp_group": grp,
        "pp_group": grp,
        "attn_tp_group": grp,
    }
    try:
        with (
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True),
            patch("torch.cuda.get_device_capability", return_value=(9, 0)),
            get_context().override_server_args(
                model_path="dummy",
                device="cuda",
                tp_size=1,
                speculative_num_draft_tokens=8,
            ),
            get_parallel().override(**par_kw),
        ):
            torch.set_default_dtype(torch.bfloat16)
            H, I, V, R, LI = 256, 512, 256, 128, 256
            ones_h = (
                "0.input_layernorm.weight",
                "0.post_attention_layernorm.weight",
                "0.self_attn.post_proj_norm.weight",
                "final_norm.weight",
                "mtp_fusion.enorm.weight",
                "mtp_fusion.hnorm.weight",
                "mtp_fusion.gate",
                "mtp_fusion.gate1",
                "mtp_fusion.gate2",
                "logit_correction.hidden_norm.weight",
                "logit_correction.embed_norm.weight",
            )
            bf16_w = {k: torch.ones(H) for k in ones_h} | {
                "0.self_attn.q_a_layernorm.weight": torch.ones(128),
                "0.self_attn.kv_a_layernorm.weight": torch.ones(128),
                "logit_correction.slot_scale": torch.ones(7),
                "0.self_attn.learnable_sink_param": torch.zeros(4),
                "0.self_attn.q_a_proj.weight": torch.zeros(128, H),
                "0.self_attn.kv_a_proj_with_mqa.weight": torch.zeros(192, H),
                "0.self_attn.kv_b_proj.weight": torch.zeros(512, 128),
                "mtp_fusion.eh_proj.weight": torch.zeros(H, 2 * H),
                "confidence_head.proj.weight": torch.zeros(1, H + R),
                "confidence_head.proj.bias": torch.zeros(1),
            }
            fp8_projs = {
                "mlp.gate_proj": (I, H),
                "mlp.up_proj": (I, H),
                "mlp.down_proj": (H, I),
                "self_attn.q_b_proj": (512, 128),
                "self_attn.o_proj": (H, 256),
                "self_attn.linear_gate": (256, H),
            }
            lc_projs = {
                "gate_proj": (LI, 2 * H),
                "up_proj": (LI, 2 * H),
                "down_proj": (R, LI),
                "out_proj": (V, R),
            }
            for proj, s in fp8_projs.items():
                bf16_w[f"0.{proj}.weight"] = torch.zeros(*s)
            for proj, s in lc_projs.items():
                bf16_w[f"logit_correction.{proj}.weight"] = torch.zeros(*s)
            if precision == "bf16":
                cfg = HYV4FlashConfig(**_flash_v2_config_dict(**one_layer))
                flash_dfly = HYV4FlashDFly(
                    cfg.text_config, parse_dfly_config(cfg.text_config, tp_size=1)
                )
                flash_dfly.load_weights(bf16_w.items())
                backend = SimpleNamespace(
                    use_fused_topk=False, forward_metadata=_dfly_target_meta(True)
                )
                fb = SimpleNamespace(
                    req_pool_indices=torch.tensor([1, 2]),
                    out_cache_loc=torch.arange(16),
                )
                with (
                    forward_context(ForwardContext(attn_backend=backend)),
                    pytest.raises(ValueError, match="use_fused_topk=True"),
                ):
                    flash_dfly.draft_into_verify(
                        torch.zeros(16, dtype=torch.int64), torch.arange(16), fb
                    )
                return

            cfg_int4 = HYV4FlashConfig(
                **_flash_v2_config_dict(
                    **one_layer,
                    dfly_has_own_lm_head=True,
                    quantization_config=_dfly_int4_quant_config(),
                )
            )
            ct = CompressedTensorsConfig.from_config(
                {
                    **cfg_int4.quantization_config,
                    "packed_modules_mapping": HYV4_PACKED_MODULES_MAPPING,
                }
            )
            flash_int4 = HYV4FlashDFly(
                cfg_int4.text_config,
                parse_dfly_config(cfg_int4.text_config, tp_size=1),
                quant_config=ct,
            )
            int4_w = dict(bf16_w)
            for proj, (r, c) in fp8_projs.items():
                int4_w[f"0.{proj}.weight"] = torch.zeros(
                    r, c, dtype=torch.float8_e4m3fn
                )
                int4_w[f"0.{proj}.weight_scale"] = torch.ones(
                    r // 128, c // 128, dtype=torch.bfloat16
                )
            for proj, (r, c) in lc_projs.items():
                p_lc = f"logit_correction.{proj}"
                del int4_w[f"{p_lc}.weight"]
                int4_w[f"{p_lc}.weight_packed"] = torch.zeros(
                    r, c // 8, dtype=torch.int32
                )
                int4_w[f"{p_lc}.weight_scale"] = torch.ones(
                    r, c // 128, dtype=torch.bfloat16
                )
                int4_w[f"{p_lc}.weight_shape"] = torch.tensor([r, c], dtype=torch.int32)
            int4_w["lm_head.weight"] = torch.zeros(V, H, dtype=torch.float8_e4m3fn)
            int4_w["lm_head.weight_scale"] = torch.ones(2, 2, dtype=torch.bfloat16)
            flash_int4.load_weights(int4_w.items())
            assert (
                flash_int4.lm_head.weight.dtype,
                flash_int4.lm_head.weight_scale.dtype,
            ) == (
                torch.float8_e4m3fn,
                torch.float32,
            )
            assert (
                flash_int4.logit_correction.out_proj.weight_shape.dtype == torch.int64
            )
    finally:
        torch.set_default_dtype(prev_dtype)


def test_dfly_v2_unfused_dsa_guard_and_sparse_metadata(tmp_path):
    """Hy4-Flash fails closed on SGLANG_DSA_FUSE_TOPK=0 / torch top-k at
    CLI resolution, and dfly_sparse_attention_metadata narrows V=8
    verify metadata to Q=7 draft rows."""
    v2_dir = tmp_path / "flash_v2"
    v2_dir.mkdir()
    (v2_dir / "config.json").write_text(json.dumps(_flash_v2_config_dict()))
    with envs.SGLANG_DSA_FUSE_TOPK.override(False):
        with pytest.raises(ValueError, match="SGLANG_DSA_FUSE_TOPK=1"):
            handle_speculative_decoding(_dfly_server_args(str(v2_dir), tp_size=4))
    with pytest.raises(ValueError, match="dsa-topk-backend"):
        handle_speculative_decoding(
            _dfly_server_args(str(v2_dir), tp_size=4, dsa_topk_backend="torch")
        )

    lengths, cu_lengths = dfly_full_width_lengths(
        num_rows=14, index_topk=128, device="cpu"
    )
    for eager in (True, False):
        narrowed = dfly_sparse_attention_metadata(
            _dfly_target_meta(eager),
            lengths=lengths,
            cu_lengths=cu_lengths,
            verify_width=8,
            query_width=7,
        )
        assert narrowed.page_table_1.shape == (14, 32)
        assert narrowed.page_table_1[:7, 0].tolist() == [1000] * 7
        assert narrowed.page_table_1[7:, 0].tolist() == [2000] * 7
        assert (
            narrowed.cu_seqlens_q.tolist()
            == narrowed.dsa_cu_seqlens_q.tolist()
            == list(range(15))
        )
        assert narrowed.dsa_extend_seq_lens_list == [1] * 14


def test_hyv4_flash_hicache_and_pd_server_args_guards(tmp_path):
    cfg = _hy4_flash_config()
    assert (
        cfg.image_token_id,
        cfg.video_token_id,
        cfg.vision_config.out_hidden_size,
    ) == (
        240,
        244,
        cfg.text_config.hidden_size,
    )
    with pytest.raises(ValueError, match="cat_extra_token"):
        HYV4FlashConfig(
            text_config=cfg.text_config.to_dict(),
            vision_config=VISION_OVERRIDES | {"cat_extra_token": 1},
        )
    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()))
    path = str(tmp_path)
    arch = "HYV4FlashForConditionalGeneration"

    with override_platform(is_npu=False, is_xpu=False, is_hip=False):
        for valid_kw in (
            {"enable_hierarchical_cache": True, "hicache_storage_backend": "file"},
            {"enable_hierarchical_cache": True, "disaggregation_mode": "prefill"},
            {
                "enable_hierarchical_cache": True,
                "disaggregation_mode": "decode",
                "disaggregation_decode_enable_radix_cache": True,
            },
        ):
            decls = collect_model_override_declarations(
                arch, ServerArgs(model_path="dummy", device="cuda", **valid_kw), cfg
            )
            assert (
                "_deepseek_family_overrides",
                {"attention_backend": "dsa", "page_size": 64},
            ) in decls

        for bad_kw, match in (
            ({"enable_prefill_cp": True}, "--enable-prefill-cp"),
            ({"dcp_size": 2}, "--dcp-size > 1"),
            ({"pp_size": 2}, "--pp-size > 1"),
            ({"disaggregation_decode_retraction_backup": "host_pool"}, "host-pool PD"),
            ({"disaggregation_decode_host_receive_threshold": 0.5}, "host-pool PD"),
            ({"enable_unified_memory": True}, "--enable-unified-memory"),
            (
                {"speculative_algorithm": "DSPARK"},
                "speculative decoding other than DFLY",
            ),
        ):
            with pytest.raises(ValueError, match=match):
                collect_model_override_declarations(
                    arch, ServerArgs(model_path="dummy", device="cuda", **bad_kw), cfg
                )

    for mode in ("prefill", "decode"):
        sa = _dfly_server_args(
            path,
            tp_size=1,
            enable_hierarchical_cache=True,
            disaggregation_mode=mode,
            disaggregation_decode_enable_radix_cache=(mode == "decode"),
        )
        handle_speculative_decoding(sa)
        assert resolution_result(sa, "speculative_num_draft_tokens") == 4

    assert SpeculativeAlgorithm.DFLY.supports_decode_radix_cache()
    with get_context().override_server_args(
        device="cpu", disable_overlap_schedule=True
    ):
        fmap = SpeculativeAlgorithm.DFLY.create_future_map(
            torch.device("cpu"),
            ReqToTokenPool(4, 64, device="cpu", enable_memory_saver=False),
        )
        disagg_in = SpeculativeAlgorithm.DFLY.build_disagg_draft_input(
            SimpleNamespace(seq_lens=torch.tensor([11, 25])), torch.tensor([7, 9]), fmap
        )
    assert isinstance(disagg_in, DFlashDraftInputV2)
    assert (disagg_in.bonus_tokens.tolist(), disagg_in.new_seq_lens.tolist()) == (
        [7, 9],
        [11, 25],
    )


def test_hyv4_flash_indexpool_ring_wire_and_cpu_retraction():
    """Verify per-request IndexPool/mRoPE ring writes, inactive sink routing,
    verify page-table row sharing, PD REQUEST_ROW wire registration, and CPU
    retraction round-trip across remapped pages and request rows."""

    def make_env(max_reqs: int):
        req_pool = ReqToTokenPool(
            max_reqs, 128, device="cpu", enable_memory_saver=False
        )
        kv_pool = DSATokenToKVPool(
            size=512,
            page_size=64,
            kv_lora_rank=16,
            dtype=torch.bfloat16,
            qk_rope_head_dim=64,
            layer_num=2,
            device="cpu",
            index_head_dim=128,
            enable_memory_saver=False,
            kv_cache_dim=80,
            max_running_requests=req_pool.req_to_token.shape[0],
            indexpool_layer_ids=(0,),
            indexpool_mrope=True,
        )
        alloc = PagedTokenToKVPoolAllocator(
            512,
            page_size=64,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=kv_pool,
            need_sort=False,
        )
        return req_pool, kv_pool, StaticKVStorage(req_pool, alloc, num_hidden_layers=2)

    with (
        get_context().override_server_args(device="cpu"),
        get_parallel().override(attn_dcp_rank=0),
    ):
        req_p, kv_p, storage_p = make_env(3)
        _, kv_d, storage_d = make_env(6)
        assert [w.state_type for w in storage_p.wire_entries()] == [
            StateType.DSA,
            StateType.REQUEST_ROW,
        ]
        assert (
            storage_p.regions("state1").item_lens
            == storage_d.regions("state1").item_lens
            == (INDEXPOOL_RING_SIZE * 128 * 2, INDEXPOOL_RING_SIZE * 3 * 4)
        )

        rope = _MRopePositionStore((12, 10, 10))
        be = SimpleNamespace(req_to_token_pool=req_p, token_to_kv_pool=kv_p)
        mrope_ext = torch.stack(
            [torch.arange(70), torch.arange(100, 170), torch.arange(200, 270)]
        )
        with forward_context(ForwardContext(attn_backend=be)):
            rope.write(
                mrope_ext,
                SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=1,
                    req_pool_indices=torch.tensor([2]),
                    seq_lens=torch.tensor([70]),
                    extend_seq_lens=torch.tensor([70]),
                    out_cache_loc=torch.arange(64, 134),
                ),
            )
            before_row2 = kv_p.get_indexpool_mrope_buffer()[2].clone()
            rope.write(
                torch.tensor([999, 998, 997, 996]),
                SimpleNamespace(
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    batch_size=1,
                    req_pool_indices=torch.tensor([2]),
                    seq_lens=torch.tensor([70]),
                    out_cache_loc=torch.zeros(4, dtype=torch.int64),
                ),
            )
        mrope_buf = kv_p.get_indexpool_mrope_buffer()[2]
        assert torch.equal(mrope_buf, before_row2)
        assert mrope_buf[68 % INDEXPOOL_RING_SIZE].tolist() == [68, 168, 268]
        assert mrope_buf[69 % INDEXPOOL_RING_SIZE].tolist() == [69, 169, 269]

        sl = torch.tensor([5, 6])
        fb_ver = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=2,
            seq_lens=sl,
            seq_lens_cpu=sl,
        )
        meta_ver = SimpleNamespace(
            get_seqlens_expanded=lambda: torch.arange(10, 18, dtype=torch.int32),
            get_page_table_1=lambda: None,
            get_page_table_64=lambda: torch.zeros((8, 2), dtype=torch.int32),
        )
        assert (
            _RowLayout(fb_ver, meta_ver, 8).row_to_batch.tolist() == [0] * 4 + [4] * 4
        )

        kv_d.get_index_k_with_scale_buffer(0)[6].copy_(
            torch.arange(64 * 132, dtype=torch.int64).remainder(251).to(torch.uint8)
        )
        kv_d.get_indexpool_raw_key_buffer(0)[5].normal_()
        kv_d.get_indexpool_mrope_buffer()[5].copy_(mrope_buf)
        exp_idx = kv_d.get_index_k_with_scale_buffer(0)[6].clone()
        exp_raw = kv_d.get_indexpool_raw_key_buffer(0)[5].clone()
        untouched = kv_d.get_indexpool_raw_key_buffer(0)[3].clone()

        saved = kv_d.get_cpu_copy(torch.arange(6 * 64, 7 * 64), req_pool_index=5)
        kv_d.get_index_k_with_scale_buffer(0).zero_()
        kv_d.get_indexpool_raw_key_buffer(0).zero_()
        kv_d.get_indexpool_mrope_buffer().zero_()
        kv_d.load_cpu_copy(saved, torch.arange(4 * 64, 5 * 64), req_pool_index=1)

        assert torch.equal(kv_d.get_index_k_with_scale_buffer(0)[4], exp_idx)
        assert torch.equal(kv_d.get_indexpool_raw_key_buffer(0)[1], exp_raw)
        assert torch.equal(kv_d.get_indexpool_mrope_buffer()[1], mrope_buf)
        assert torch.equal(kv_d.get_indexpool_raw_key_buffer(0)[3], untouched)


def test_hyv4_flash_engram_hasher_multimodal_prefix_and_pd_decode_parity():
    cfg = _hy4_flash_config().text_config
    image_id, video_id, bonus_tok = 240, 244, 33
    lookup = torch.arange(cfg.vocab_size, dtype=torch.int64)
    lookup[image_id], lookup[video_id] = 11, 73

    def make_hasher():
        h = FlashEngramHasher(cfg)
        h.visual_token_ids = (image_id, video_id)
        h.load_lookup(lookup)
        h.init_history(8, torch.device("cpu"))
        return h

    def make_fb(mode, req_idx, pos, loc, **kw):
        return SimpleNamespace(
            forward_mode=mode,
            req_pool_indices=torch.tensor([req_idx]),
            positions=torch.tensor(pos),
            out_cache_loc=torch.tensor(loc),
            **kw,
        )

    img_pad, vid_pad = MM_PAD_SHIFT_VALUE + 42, MM_PAD_SHIFT_VALUE + 999
    mm_inputs = MultimodalInputs(
        mm_items=[
            MultimodalDataItem(modality=Modality.IMAGE, pad_value=img_pad),
            MultimodalDataItem(modality=Modality.VIDEO, pad_value=vid_pad),
        ]
    )
    mm_pad_pair = (torch.tensor([img_pad, vid_pad]), torch.tensor([image_id, video_id]))
    prompt_ids = [10, 12, img_pad, vid_pad]

    h_cold = make_hasher()
    cold_prefill = h_cold(
        torch.tensor([10, 12, image_id, video_id]),
        make_fb(
            ForwardMode.EXTEND,
            1,
            [0, 1, 2, 3],
            [64, 65, 66, 67],
            extend_seq_lens=torch.tensor([4]),
            engram_history=None,
        ),
        mm_pad_ids=mm_pad_pair,
    )
    cold_decode = h_cold(
        torch.tensor([bonus_tok]), make_fb(ForwardMode.DECODE, 1, [4], [68])
    )

    h_warm = make_hasher()
    mgr_warm = NgramEmbeddingManager(
        enabled=False, table=None, n=0, engram_hasher=h_warm, engram_stager=None
    )

    def run_warm(req_idx, fill_ids, prefix_len, tok, pos, loc):
        req = SimpleNamespace(
            full_untruncated_fill_ids=fill_ids,
            multimodal_inputs=mm_inputs,
            kv=SimpleNamespace(req_pool_idx=req_idx),
        )
        sched = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            prefix_lens=[prefix_len],
            engram_history=None,
            reqs=[req],
        )
        mgr_warm._prepare_engram_history(sched)
        fb = make_fb(
            ForwardMode.EXTEND,
            req_idx,
            [pos],
            [loc],
            extend_seq_lens=torch.tensor([1]),
            engram_history=sched.engram_history,
        )
        return h_warm(torch.tensor([tok]), fb, mm_pad_ids=mm_pad_pair)

    assert torch.equal(run_warm(2, prompt_ids, 3, video_id, 3, 67), cold_prefill[3:4])
    assert torch.equal(
        run_warm(3, prompt_ids + [bonus_tok], 4, bonus_tok, 4, 68), cold_decode
    )

    h_pd = make_hasher()
    pd_req = SimpleNamespace(
        origin_input_ids=prompt_ids,
        output_ids=[bonus_tok],
        multimodal_inputs=mm_inputs,
        kv=SimpleNamespace(req_pool_idx=4),
    )
    NgramEmbeddingManager(
        enabled=False, table=None, n=0, engram_hasher=h_pd, engram_stager=None
    )._prepare_engram_history(
        SimpleNamespace(forward_mode=ForwardMode.PREBUILT, reqs=[pd_req])
    )
    pd_decode = h_pd(
        torch.tensor([bonus_tok]), make_fb(ForwardMode.DECODE, 4, [4], [104])
    )
    assert torch.equal(pd_decode, cold_decode)


def test_hyv4_flash_dfly_inactive_rows_pd_step0_and_hicache_wait():
    # 1. HostVerifyTree + BlockAccept clamp -1 inactive draft links without OOB logprobs.
    cand = torch.tensor([[7, 21, 22, 23], [9, -1, -1, -1]], dtype=torch.int64)
    tree = HostVerifyTree.from_block(cand)
    next_tok, _, _ = tree.resolve()
    assert next_tok.tolist() == [[1, 2, 3, -1], [-1, -1, -1, -1]]
    assert tree.uncommitted_output_ids([[100], [200]]) == [
        [100],
        [100, 21],
        [100, 21, 22],
        [100, 21, 22, 23],
        *([[200]] * 4),
    ]
    accept_len, next_bonus = compute_dflash_correct_drafts_and_bonus(
        candidates=cand, target_predict=torch.tensor([[21, 22, 99, 5], [0, 0, 0, 6]])
    )
    accepted_toks, commit_lens = block_accept_tokens(cand, accept_len, next_bonus)
    assert (commit_lens.tolist(), next_bonus.tolist()) == ([3, 1], [99, 0])
    assert (accepted_toks >= 0).all()
    lp_out = LogitsProcessorOutput(next_token_logits=torch.zeros((8, 256)))
    BlockAccept(
        tokens=accepted_toks,
        accept_lens=commit_lens,
        num_correct_drafts=accept_len,
        bonus_tokens=next_bonus,
        new_seq_lens=torch.tensor([13, 16]),
    ).compute_logprobs(
        SimpleNamespace(
            seq_lens=torch.tensor([10, 15]),
            sampling_info=SimpleNamespace(facts=SimpleNamespace(all_greedy=True)),
            top_logprobs_nums=[0, 0],
            token_ids_logprobs=None,
        ),
        lp_out,
    )
    assert lp_out.next_token_logprobs.shape == (2, 4)

    # 2. DFlyWorkerV2 state lifecycle: PD step-0 unlive -> commit -> row_rebound -> clear_cache_pool + HiCache wait.
    req_pool = ReqToTokenPool(3, 64, device="cpu", enable_memory_saver=False)
    req_pool.req_generation.copy_(torch.tensor([0, 5, 1, 0]))
    waited = []
    cfg = parse_dfly_config(_hy4_flash_config().text_config, block_size=4)
    layer = SimpleNamespace(self_attn=SimpleNamespace(indexer=SimpleNamespace()))
    target = SimpleNamespace(
        model_runner=SimpleNamespace(
            device="cpu",
            req_to_token_pool=req_pool,
            attn_backend=Mock(spec=DeepseekSparseAttnBackend, use_fused_topk=False),
            model=SimpleNamespace(
                dfly=SimpleNamespace(dfly_config=cfg),
                model=SimpleNamespace(layers=[layer], engram_hasher=None),
            ),
        ),
        hicache_layer_transfer_counter=SimpleNamespace(
            events=[None, SimpleNamespace(wait=waited.append)], num_layers=42
        ),
    )
    with (
        get_context().override_server_args(
            device="cpu", speculative_num_draft_tokens=4, max_running_requests=4
        ),
        get_parallel().override(tp_size=1, tp_group=SimpleNamespace(world_size=1)),
    ):
        worker = DFlyWorkerV2(get_context().server_args, 0, 0, target)
    with pytest.raises(ValueError, match="use_fused_topk=True"):
        worker.init_attention_backends()
    worker.state = VLDFlyRequestState(
        num_rows=4,
        hidden_size=16,
        hidden_dtype=torch.bfloat16,
        num_producers=1,
        topk=16,
        device="cpu",
    )
    worker._topk_capture.fill_(77)
    worker.state.write(
        rows_cpu=torch.tensor([1]),
        rows=torch.tensor([1]),
        generations=torch.tensor([5]),
        hidden=torch.ones(1, 16, dtype=torch.bfloat16),
        topk=torch.tensor([[[40, 41] + [-1] * 14]], dtype=torch.int32),
        committed_len=torch.tensor([10]),
    )
    req1 = SimpleNamespace(kv=SimpleNamespace(row_rebound=False))
    req2 = SimpleNamespace(kv=SimpleNamespace(row_rebound=True))
    idx = torch.tensor([1, 2])
    batch = SimpleNamespace(
        req_pool_indices=idx,
        req_pool_indices_cpu=idx,
        seq_lens=torch.tensor([10, 15]),
        reqs=[req1, req2],
        hicache_consumer_index=1,
    )
    assert worker._live_rows(batch).tolist() == [True, False]

    worker._commit_state(
        batch,
        hidden_states=torch.ones(8, 16, dtype=torch.bfloat16),
        source_rows=dfly_source_rows(query_width=4, commit_lens=commit_lens),
        new_seq_lens=torch.tensor([13, 16]),
    )
    assert req2.kv.row_rebound is False
    batch.seq_lens = torch.tensor([13, 16])
    assert worker._live_rows(batch).tolist() == [True, True]
    req2.kv.row_rebound = True
    assert worker._live_rows(batch).tolist() == [True, False]
    req2.kv.row_rebound = False
    worker.clear_cache_pool()
    assert worker._live_rows(batch).tolist() == [False, False]

    worker._wait_for_target_hicache_load(batch)
    assert waited == [41]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

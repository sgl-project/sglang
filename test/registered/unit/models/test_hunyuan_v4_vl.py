import json
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from sglang.kernels.fused_op import get_fused_op_backend, set_fused_op_backend
from sglang.kernels.ops.speculative.dflash import (
    compute_dflash_correct_drafts_and_bonus,
)
from sglang.kernels.spec import KernelBackend
from sglang.srt.arg_groups.memory_hook import _req_to_token_table_mb
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.configs.hy_v4 import HYV4Config, HYV4VLConfig
from sglang.srt.configs.hy_v4_dfly import (
    build_hyv4_dfly_draft_config,
    resolve_hyv4_dfly_spec,
)
from sglang.srt.configs.hy_v4_flash import (
    INDEXPOOL_RING_SIZE,
    HYV4FlashConfig,
    parse_dfly_config,
)
from sglang.srt.configs.model_config import ModelConfig, is_deepseek_dsa
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa_backend import DSAMetadata
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.managers.req import Req
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, ReqToTokenPool
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import hunyuan_v4_vl
from sglang.srt.models.hunyuan_v4_dfly import (
    DFlyDraftModel,
    HYV4DFlyConfidenceHead,
    HYV4DFlyFusion,
    HYV4DFlyLogitCorrection,
)
from sglang.srt.models.hunyuan_v4_flash import _MRopePositionStore
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_utils import block_accept_tokens
from sglang.srt.speculative.dfly_utils import (
    DFLY_DISCARD_SLOT,
    DFlyProducerCapture,
    VLDFlyRequestState,
    build_dfly_sparse_indices,
    dfly_full_width_lengths,
    dfly_mrope_positions,
    dfly_source_rows,
    dfly_sparse_attention_metadata,
    plan_dfly_block,
    split_dfly_drafts_for_verify,
)
from sglang.srt.speculative.dfly_validation import validate_dfly_request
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


@pytest.fixture
def dfly_cuda_platform(monkeypatch):
    monkeypatch.setattr(
        "sglang.srt.arg_groups.speculative_hook.current_platform", CudaSRTPlatform()
    )


def test_dfly_bundled_draft_and_strict_thinking(tmp_path, dfly_cuda_platform):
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


def test_dfly_flash_checkpoint_width_and_confidence(tmp_path, dfly_cuda_platform):
    config = {
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
        "text_config": TEXT_OVERRIDES
        | {
            "qk_rope_head_dim": 64,
            "index_head_dim": 128,
            "compressed_indexer_group_topk": 2,
        },
        "vision_config": VISION_OVERRIDES | {"out_hidden_size": 64},
        "dfly_num_hidden_layers": 1,
        "dfly_block_size": 8,
        "dfly_mask_token_id": 250,
        "dfly_target_index_layer": [0],
        "dfly_target_kv_layers": [0],
        "dfly_use_mtp_fuse012": True,
        "dfly_enable_logit_correction": True,
        "dfly_logit_correction_rank": 16,
        "dfly_logit_correction_num_slots": 7,
        "dfly_sample_from_anchor": True,
        "dfly_enable_confidence_head": True,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    save_file(
        {"model.dfly_layers.confidence_head.proj.weight": torch.zeros(1, 64 + 16)},
        tmp_path / "model.safetensors",
    )
    args = _dfly_server_args(str(tmp_path), tp_size=4)
    handle_speculative_decoding(args)
    assert resolution_result(args, "speculative_num_draft_tokens") == 8
    text = HYV4FlashConfig.from_pretrained(tmp_path).text_config
    spec = parse_dfly_config(text, model_path=tmp_path, tp_size=4).spec
    assert (spec.verify_width, spec.query_width, spec.logit_correction_num_slots) == (
        8,
        7,
        7,
    )
    assert spec.confidence_head_with_lc and spec.mtp_fusion == "fuse012"

    with pytest.raises(ValueError, match="dsa-topk-backend"):
        handle_speculative_decoding(
            _dfly_server_args(str(tmp_path), dsa_topk_backend="torch")
        )
    with pytest.raises(ValueError, match="logit_correction_num_slots"):
        parse_dfly_config(text, block_size=9)
    text.dfly_enable_hidden_correction = True
    with pytest.raises(ValueError, match="cannot both be set"):
        parse_dfly_config(text)


@pytest.fixture
def cpu_draft_ops():
    # This CPU reference must not dispatch RMSNorm to CUDA on GPU hosts.
    previous = get_fused_op_backend()
    set_fused_op_backend(KernelBackend.TORCH)
    try:
        yield
    finally:
        set_fused_op_backend(previous)


def test_dfly_v2_fusion_logit_correction_and_confidence_parity(cpu_draft_ops):
    torch.manual_seed(7)
    grp = SimpleNamespace(
        is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
    )

    def rms(x, w):
        return F.rms_norm(x.float(), w.shape, w.float(), eps=1e-5).to(x.dtype)

    with (
        get_context().override_server_args(model_path="dummy", device="cpu", tp_size=1),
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
        spec = resolve_hyv4_dfly_spec(
            _dfly_text_config(
                dfly_block_size=8,
                dfly_sample_from_anchor=True,
                dfly_enable_logit_correction=True,
                dfly_logit_correction_rank=R,
                dfly_logit_correction_num_slots=N,
                dfly_enable_lm_head_fp32=True,
            )
        )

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

    rope = dfly_mrope_positions(
        positions=block.positions, active=block.active, deltas=torch.tensor([3, 9])
    )
    assert rope.view(3, 2, 7)[0].tolist() == [list(range(27, 34)), list(range(7))]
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


def test_dfly_inactive_drafts_are_never_accepted():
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


def test_dfly_indexpool_mrope_survives_inactive_verify_and_retraction():
    with (
        get_context().override_server_args(device="cpu"),
        get_parallel().override(attn_dcp_rank=0),
    ):
        req_pool = ReqToTokenPool(3, 128, device="cpu", enable_memory_saver=False)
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
        rope = _MRopePositionStore((12, 10, 10))
        be = SimpleNamespace(req_to_token_pool=req_pool, token_to_kv_pool=kv_pool)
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
            before_row2 = kv_pool.get_indexpool_mrope_buffer()[2].clone()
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
        mrope_buf = kv_pool.get_indexpool_mrope_buffer()[2]
        assert torch.equal(mrope_buf, before_row2)
        assert mrope_buf[68 % INDEXPOOL_RING_SIZE].tolist() == [68, 168, 268]
        assert mrope_buf[69 % INDEXPOOL_RING_SIZE].tolist() == [69, 169, 269]

        saved = kv_pool.get_cpu_copy(torch.arange(64, 128), req_pool_index=2)
        kv_pool.load_cpu_copy(saved, torch.arange(128, 192), req_pool_index=1)
        assert torch.equal(kv_pool.get_indexpool_mrope_buffer()[1], before_row2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

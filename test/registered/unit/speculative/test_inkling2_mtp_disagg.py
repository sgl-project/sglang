"""Unit tests for Inkling2 MTP disaggregated prefill/decode state transfer."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.utils import (
    MetadataBuffers,
    _draft_entry_layer_ids,
    setup_state_kv_args,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.models.inkling2_mtp import Inkling2ForConditionalGenerationMTP
from sglang.srt.speculative.dspark_components.dspark_draft import make_next_draft_input
from sglang.srt.speculative.inkling2_mtp_worker import Inkling2MTPWorker
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_registry import CustomSpecAlgo
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_stub_draft_model(hidden_size: int = 8, req_pool_size: int = 16):
    """Minimal Inkling2ForConditionalGenerationMTP with real _f_rnn_buf staging."""
    model = object.__new__(Inkling2ForConditionalGenerationMTP)
    model.config = SimpleNamespace(hidden_size=hidden_size)
    model.mask_embed = torch.zeros(1, hidden_size, dtype=torch.bfloat16)
    model._f_rnn_buf = None
    model.ensure_propose_staging(req_pool_size)
    # Deterministic projection so tests check exact values without GPU kernels.
    model.compute_f_rnn = lambda rows: (rows * 2.0 + 0.5).to(torch.bfloat16)
    return model


def _make_stub_worker(draft_model, *, is_pd_prefill: bool):
    worker = object.__new__(Inkling2MTPWorker)
    worker.draft_model = draft_model
    worker._is_pd_prefill = is_pd_prefill
    return worker


def _make_stub_req(
    rid: str,
    *,
    metadata_buffer_index: int = 0,
    hidden_states_tensor: torch.Tensor | None = None,
):
    return SimpleNamespace(
        rid=rid,
        metadata_buffer_index=metadata_buffer_index,
        output_ids=[42],
        cached_tokens=0,
        cached_tokens_device=0,
        cached_tokens_host=0,
        cached_tokens_storage=0,
        get_mm_token_counts=lambda: (0, 0, 0),
        return_logprob=False,
        return_sampling_mask=False,
        customized_info=None,
        hidden_states_tensor=hidden_states_tensor,
        output_topk_p=None,
        output_topk_index=None,
        output_dsa_topk_indices=None,
        bootstrap_room=7,
    )


def _make_swa_pool(
    tag: str,
    *,
    full_layers: int,
    swa_layers: int,
    mapping: torch.Tensor,
    swa_uses_full_indices: bool = False,
):
    pool = object.__new__(SWAKVPool)
    pool.layer_num = full_layers + swa_layers
    pool.full_layer_nums = full_layers
    pool.swa_layer_nums = swa_layers
    pool.full_to_swa_index_mapping = mapping
    pool.swa_uses_full_indices = swa_uses_full_indices
    pool.swa_kv_pool = object.__new__(MHATokenToKVPool)
    pool.swa_kv_pool.kv_cache_layout = "nhd"
    pool.swa_kv_pool.layer_num = swa_layers
    pool.full_kv_pool = object.__new__(MHATokenToKVPool)
    pool.full_kv_pool.layer_num = full_layers
    pool.full_kv_pool.kv_cache_layout = "nhd"
    pool.layer_router = SimpleNamespace(
        sub_pool=lambda kind: pool.swa_kv_pool,
        view=lambda kind: pool.swa_kv_pool,
        wrapped_view=lambda: None,
    )
    pool.get_state_buf_infos = lambda: (
        [f"{tag}SWA_K{i}" for i in range(swa_layers)]
        + [f"{tag}SWA_V{i}" for i in range(swa_layers)],
        [1024] * (2 * swa_layers),
        [64] * (2 * swa_layers),
    )
    pool.get_state_dim_per_tensor = lambda: [None] * (2 * swa_layers)
    pool.get_state_conv_shard_groups = lambda: [None] * (2 * swa_layers)
    pool.get_state_slice_outer_counts = lambda: [None] * (2 * swa_layers)
    return pool


def test_carries_draft_hidden_states_gating():
    inkling_cfg = SimpleNamespace(architectures=["Inkling2ForConditionalGeneration"])
    inkling_loop_cfg = SimpleNamespace(
        architectures=["Inkling2LoopForConditionalGeneration"]
    )
    other_cfg = SimpleNamespace(architectures=["DeepseekV3ForCausalLM"])

    assert SpeculativeAlgorithm.DSPARK.carries_draft_hidden_states(inkling_cfg) is True
    assert (
        SpeculativeAlgorithm.DSPARK.carries_draft_hidden_states(inkling_loop_cfg)
        is True
    )
    assert SpeculativeAlgorithm.DSPARK.carries_draft_hidden_states(other_cfg) is False
    assert SpeculativeAlgorithm.DSPARK.carries_draft_hidden_states(None) is False
    assert SpeculativeAlgorithm.EAGLE.carries_draft_hidden_states(other_cfg) is True
    assert SpeculativeAlgorithm.EAGLE3.carries_draft_hidden_states(None) is True
    assert (
        SpeculativeAlgorithm.STANDALONE.carries_draft_hidden_states(inkling_cfg)
        is False
    )
    plugin_algo = CustomSpecAlgo("TEST_PLUGIN", lambda _args: object)
    assert plugin_algo.carries_draft_hidden_states(inkling_cfg) is False
    assert plugin_algo.carries_draft_hidden_states() is False


def test_prefill_export_and_decode_import_round_trip():
    hidden_size = 8
    prefill_draft = _make_stub_draft_model(hidden_size=hidden_size, req_pool_size=16)
    decode_draft = _make_stub_draft_model(hidden_size=hidden_size, req_pool_size=16)
    prefill_worker = _make_stub_worker(prefill_draft, is_pd_prefill=True)
    decode_worker = _make_stub_worker(decode_draft, is_pd_prefill=False)

    # Two requests with extend_lens=[3, 2]; last token rows are indices 2 and 4.
    target_hidden = torch.arange(5 * hidden_size, dtype=torch.bfloat16).view(
        5, hidden_size
    )
    prefill_batch = SimpleNamespace(
        extend_lens=[3, 2],
        req_pool_indices=torch.tensor([5, 1], dtype=torch.int64),
    )
    exported = prefill_worker._on_prefill_target_hidden(prefill_batch, target_hidden)
    assert exported is not None
    assert exported.shape == (2, hidden_size)
    assert exported.dtype == torch.bfloat16

    # Wrap in DFlashDraftInputV2 just like DSparkWorkerV2._forward_prefill does.
    draft_input = make_next_draft_input(
        bonus_tokens=torch.tensor([10, 11], dtype=torch.int64),
        new_seq_lens=torch.tensor([4, 3], dtype=torch.int64),
        hidden_states=exported,
    )
    assert torch.equal(draft_input.hidden_states, exported)

    # Round-trip through MetadataBuffers without EAGLE topk fields.
    meta = MetadataBuffers(
        size=4,
        hidden_size=hidden_size,
        hidden_states_dtype=torch.bfloat16,
        max_sampling_mask_tokens=0,
    )
    reqs = [
        _make_stub_req(
            f"req-{i}",
            metadata_buffer_index=i,
            hidden_states_tensor=draft_input.hidden_states[i].cpu().clone(),
        )
        for i in range(2)
    ]
    for req in reqs:
        meta.set_buf(req)

    # Decode side restores output_hidden_states into new req objects and
    # admits them at DIFFERENT request-pool indices ([9, 3]).
    decode_reqs = []
    for i in range(2):
        _, cached_tokens, *_, output_hidden_states, _, _ = meta.get_buf(i)
        assert cached_tokens[MetadataBuffers.HIDDEN_STATES_VALID_SLOT].item() == 1
        decode_reqs.append(
            _make_stub_req(
                f"req-{i}",
                metadata_buffer_index=i,
                hidden_states_tensor=output_hidden_states,
            )
        )

    decode_batch = SimpleNamespace(
        reqs=decode_reqs,
        req_pool_indices=torch.tensor([9, 3], dtype=torch.int64),
        device=torch.device("cpu"),
    )
    decode_worker.import_disagg_prebuilt_state(decode_batch)

    # Imported decode rows match the prefill-computed _f_rnn_buf rows bit-for-bit.
    assert torch.equal(decode_draft._f_rnn_buf[9], prefill_draft._f_rnn_buf[5])
    assert torch.equal(decode_draft._f_rnn_buf[3], prefill_draft._f_rnn_buf[1])
    # Imported CPU staging tensors are released after copy.
    assert all(req.hidden_states_tensor is None for req in decode_reqs)


def test_prefill_colocated_does_not_export_hidden_states():
    draft = _make_stub_draft_model(hidden_size=8, req_pool_size=8)
    worker = _make_stub_worker(draft, is_pd_prefill=False)
    batch = SimpleNamespace(
        extend_lens=[2],
        req_pool_indices=torch.tensor([3], dtype=torch.int64),
    )
    target_hidden = torch.ones((2, 8), dtype=torch.bfloat16)
    exported = worker._on_prefill_target_hidden(batch, target_hidden)
    assert exported is None

    draft_input = make_next_draft_input(
        bonus_tokens=torch.tensor([7], dtype=torch.int64),
        new_seq_lens=torch.tensor([3], dtype=torch.int64),
        hidden_states=exported,
    )
    assert draft_input.hidden_states.shape == (1, 0)


def test_decode_import_raises_on_missing_state():
    decode_draft = _make_stub_draft_model(hidden_size=8, req_pool_size=8)
    decode_worker = _make_stub_worker(decode_draft, is_pd_prefill=False)
    batch = SimpleNamespace(
        reqs=[_make_stub_req("req-missing", hidden_states_tensor=None)],
        req_pool_indices=torch.tensor([2], dtype=torch.int64),
        device=torch.device("cpu"),
    )
    with pytest.raises(RuntimeError, match="missing transferred f_rnn state"):
        decode_worker.import_disagg_prebuilt_state(batch)


def test_reused_metadata_slot_without_f_rnn_clears_validity_bit():
    hidden_size = 8
    meta = MetadataBuffers(
        size=2,
        hidden_size=hidden_size,
        hidden_states_dtype=torch.bfloat16,
        max_sampling_mask_tokens=16,
    )
    # Request 1 writes f_rnn into slot 0.
    req1_state = torch.full((hidden_size,), 3.5, dtype=torch.bfloat16)
    meta.set_buf(
        _make_stub_req(
            "req-1", metadata_buffer_index=0, hidden_states_tensor=req1_state
        )
    )
    _, cached_tokens_1, *_, hs_1, _, _ = meta.get_buf(0)
    assert cached_tokens_1[MetadataBuffers.HIDDEN_STATES_VALID_SLOT].item() == 1
    assert torch.equal(hs_1, req1_state)

    # clear_slot resets the validity bit before reuse.
    meta.clear_slot(0)
    assert meta.cached_tokens[0, MetadataBuffers.HIDDEN_STATES_VALID_SLOT].item() == 0

    # Request 2 reuses slot 0 without writing hidden_states_tensor; stale bytes
    # remain in output_hidden_states[0], but the validity bit stays 0 so decode
    # treats hidden_states_tensor as None and rejects the missing f_rnn.
    meta.set_buf(
        _make_stub_req("req-2", metadata_buffer_index=0, hidden_states_tensor=None)
    )
    _, cached_tokens_2, *_, hs_2, _, _ = meta.get_buf(0)
    assert torch.equal(hs_2, req1_state)
    assert cached_tokens_2[MetadataBuffers.HIDDEN_STATES_VALID_SLOT].item() == 0

    decode_draft = _make_stub_draft_model(hidden_size=hidden_size, req_pool_size=8)
    decode_worker = _make_stub_worker(decode_draft, is_pd_prefill=False)
    decoded_hs = (
        hs_2
        if cached_tokens_2[MetadataBuffers.HIDDEN_STATES_VALID_SLOT].item() != 0
        else None
    )
    batch = SimpleNamespace(
        reqs=[_make_stub_req("req-2", hidden_states_tensor=decoded_hs)],
        req_pool_indices=torch.tensor([2], dtype=torch.int64),
        device=torch.device("cpu"),
    )
    with pytest.raises(RuntimeError, match="missing transferred f_rnn state"):
        decode_worker.import_disagg_prebuilt_state(batch)


def test_inkling2_mtp_worker_lifts_disagg_guard():
    seen = {}

    def fake_super_init(self, *args, **kwargs):
        seen["called"] = True
        self.query_token_num = 5
        self.draft_model = SimpleNamespace(
            set_block_size=lambda n: seen.__setitem__("block_size", n)
        )

    with patch.object(Inkling2MTPWorker.__bases__[0], "__init__", fake_super_init):
        Inkling2MTPWorker()

    assert seen == {"called": True, "block_size": 5}


def test_swa_draft_pool_disagg_registration_and_layer_ids():
    shared_mapping = torch.arange(16, dtype=torch.int64)
    target_pool = _make_swa_pool(
        "t", full_layers=4, swa_layers=2, mapping=shared_mapping
    )
    draft_pool = _make_swa_pool(
        "d", full_layers=2, swa_layers=1, mapping=shared_mapping
    )

    # Full-layer entries come from draft_pool.full_kv_pool (2 layers * K/V = 4).
    assert _draft_entry_layer_ids(pool=draft_pool, num_entries=4) == [0, 1, 0, 1]
    assert _draft_entry_layer_ids(pool=draft_pool, num_entries=0) == []

    allocator = SimpleNamespace(
        storage=None, state=None, get_kvcache=lambda: target_pool
    )
    storage = StaticKVStorage(
        None,
        allocator,
        draft_token_to_kv_pool=draft_pool,
        num_hidden_layers=6,
    )
    kv_args = KVArgs()
    setup_state_kv_args(
        kv_args,
        storage,
        draft_token_to_kv_pool=draft_pool,
        total_kv_layers=6,
    )

    swa_components = [
        (t, ptrs)
        for t, ptrs in zip(kv_args.state_types, kv_args.state_data_ptrs, strict=True)
        if t == StateType.SWA
    ]
    assert len(swa_components) == 2
    assert swa_components[0][1] == ["tSWA_K0", "tSWA_K1", "tSWA_V0", "tSWA_V1"]
    assert swa_components[1][1] == ["dSWA_K0", "dSWA_V0"]

    # Reject unshared full_to_swa_index_mapping.
    unshared_draft = _make_swa_pool(
        "u",
        full_layers=2,
        swa_layers=1,
        mapping=torch.arange(16, dtype=torch.int64),
    )
    with pytest.raises(RuntimeError, match="share full_to_swa_index_mapping"):
        setup_state_kv_args(
            KVArgs(),
            StaticKVStorage(
                None,
                allocator,
                draft_token_to_kv_pool=unshared_draft,
                num_hidden_layers=6,
            ),
            draft_token_to_kv_pool=unshared_draft,
            total_kv_layers=6,
        )


def test_prune_to_ctx_kv_injection_preserves_compute_f_rnn():
    hidden_size = 8
    dflare_norm = SimpleNamespace(
        weight=torch.ones(hidden_size, dtype=torch.bfloat16),
        variance_epsilon=1e-6,
    )
    model = object.__new__(Inkling2ForConditionalGenerationMTP)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=hidden_size)
    model.num_context_features = 2
    model.markov_head = SimpleNamespace(dflare_norm=dflare_norm)
    model.confidence_head = object()
    model._dflare_norm = None
    model.layers = [
        SimpleNamespace(mlp=object(), self_attn=SimpleNamespace(o_proj=object()))
    ]
    seen = {}

    def fake_mix_norm(targets, row, norm):
        seen["shape"] = tuple(targets.shape)
        seen["row"] = row
        seen["norm"] = norm
        return targets[:, -1, :]

    model._mix_norm = fake_mix_norm
    model.prune_to_ctx_kv_injection()
    assert model.markov_head is None
    assert model.confidence_head is None
    assert model.layers[0].mlp is None
    assert model.layers[0].self_attn.o_proj is None
    assert model._dflare_norm is dflare_norm

    out = model.compute_f_rnn(torch.ones((3, 2 * hidden_size), dtype=torch.bfloat16))
    assert out.shape == (3, hidden_size)
    assert seen == {"shape": (3, 2, hidden_size), "row": -1, "norm": dflare_norm}


def test_retraction_needs_rebootstrap_for_unbacked_inkling2_draft_state():
    from sglang.srt.mem_cache.common import (
        backup_kv_cache,
        retraction_needs_rebootstrap,
    )

    dummy_pool = SimpleNamespace(device=torch.device("cpu"))
    allocator = SimpleNamespace(
        state=SimpleNamespace(backs_up_state=True),
        get_kvcache=lambda: dummy_pool,
    )
    assert not retraction_needs_rebootstrap(allocator)
    assert retraction_needs_rebootstrap(allocator, has_unbacked_draft_state=True)

    # Without rebootstrap support, backup_kv_cache returns False (clean abort)
    # instead of offloading target-only KV and crashing on resume without f_rnn.
    non_resumable = SimpleNamespace(
        resumable_by_rebootstrap=False,
        offload_kv_cache=MagicMock(),
    )
    assert not backup_kv_cache(
        non_resumable,
        tree_cache=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=allocator,
        backend="cpu_tensor",
        has_unbacked_draft_state=True,
    )
    non_resumable.offload_kv_cache.assert_not_called()

    # With rebootstrap support, backup_kv_cache skips CPU offload and returns True
    # so DecodePreallocQueue.add routes the request through prefill rebootstrap.
    resumable = SimpleNamespace(
        resumable_by_rebootstrap=True,
        offload_kv_cache=MagicMock(),
    )
    with patch("sglang.srt.mem_cache.common.torch.get_device_module") as mock_dev:
        assert backup_kv_cache(
            resumable,
            tree_cache=None,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=allocator,
            backend="cpu_tensor",
            has_unbacked_draft_state=True,
        )
    mock_dev.assert_called_once_with(torch.device("cpu"))
    resumable.offload_kv_cache.assert_not_called()

    # DecodePreallocQueue.add converts is_retracted -> is_rebootstrap when
    # request_retirer.has_unbacked_draft_state is True instead of queueing into retracted_queue.
    from sglang.srt.disaggregation.decode import DecodePreallocQueue

    queue = object.__new__(DecodePreallocQueue)
    queue.token_to_kv_pool_allocator = allocator
    queue.request_retirer = SimpleNamespace(has_unbacked_draft_state=True)
    queue._check_if_req_exceed_kv_capacity = lambda req: False
    enqueued = []
    fake_decode_req = SimpleNamespace(kv_receiver=SimpleNamespace(init=MagicMock()))
    queue._create_receiver_and_enqueue = lambda req, is_rebootstrap=False: (
        enqueued.append((req, is_rebootstrap)) or fake_decode_req
    )
    queue._resolve_prefill_dp_rank = lambda req: None
    queue._start_prefill_dp_rank_query = MagicMock()
    retracted_req = SimpleNamespace(
        rid="req-retract",
        bootstrap_host="127.0.0.1",
        bootstrap_port=8998,
        bootstrap_room=42,
        time_stats=SimpleNamespace(set_retract_time=MagicMock()),
    )
    queue.add(retracted_req, is_retracted=True)
    retracted_req.time_stats.set_retract_time.assert_called_once()
    assert enqueued == [(retracted_req, True)]

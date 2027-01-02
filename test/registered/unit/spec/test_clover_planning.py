# SPDX-License-Identifier: Apache-2.0
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferAttnBackend,
    fast_prefill_plan,
)
from sglang.srt.layers.attention.linear.clover_backend import CloverGDNAttnBackend
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.speculative.clover_draft import CloverPreviewFlashInferBackend
from sglang.srt.speculative.clover_info import CloverPreviewInput
from sglang.srt.speculative.spec_info import SpecInputType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


def make_worker(width):
    from sglang.srt.speculative.clover_worker import CloverWorker

    target = Mock(device="cpu")
    with patch("sglang.srt.speculative.clover_worker.get_spec") as get_spec:
        get_spec.return_value.speculative_num_draft_tokens = width
        return CloverWorker(None, 0, None, target)


def attention_exec_config():
    return SimpleNamespace(
        features=SimpleNamespace(enable_mis=False),
        deterministic=SimpleNamespace(enable_deterministic_inference=False),
    )


def make_flashinfer_backend(backend_type=FlashInferAttnBackend):
    """Use real planner and updater objects with CPU buffers and no CUDA wrappers."""
    from sglang.srt.layers.attention import flashinfer_backend as fi

    runner = Mock(
        device="cpu",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        sliding_window_size=None,
        page_size=1,
        max_running_requests=2,
    )
    runner.req_to_token_pool.size = 2
    runner.model_config.num_attention_heads = 16
    runner.model_config.get_max_num_attention_heads.return_value = 16
    runner.model_config.get_num_kv_heads.return_value = 2
    runner.model_config.head_dim = 128
    runner.model_config.is_encoder_decoder = False
    runner.model_config.hf_config.architectures = ["CloverMoeModelLM"]
    quant = runner.token_to_kv_pool.get_kv_cache_quant_method.return_value
    quant.resolve_attention_access.return_value = None
    quant.needs_global_scale.return_value = False
    with (
        patch.object(fi.DllmConfig, "from_server_args", return_value=None),
        patch.multiple(
            fi,
            resolve_window_kv_pool=Mock(return_value=None),
            resolve_window_id_space=Mock(return_value=None),
            get_parallel=Mock(
                return_value=SimpleNamespace(attn_tp_size=1, attn_dcp_size=1)
            ),
            get_exec=attention_exec_config,
            get_platform=Mock(return_value=SimpleNamespace(is_sm100=False)),
            get_buffer=Mock(return_value=torch.empty(0)),
            get_cuda_graph_max_batch_size=Mock(return_value=2),
            should_use_tensor_core=Mock(return_value=False),
            BatchPrefillWithRaggedKVCacheWrapper=Mock(),
            BatchPrefillWithPagedKVCacheWrapper=Mock(),
            BatchDecodeWithPagedKVCacheWrapper=Mock(),
            create=True,
        ),
    ):
        if backend_type is CloverPreviewFlashInferBackend:
            return backend_type(runner, 16)
        return backend_type(runner)


class TestCloverPlanning(CustomTestCase):
    def test_verify_preplan_marker_and_shape_change(self):
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.speculative.clover_info import CloverVerifyInput

        verify = CloverVerifyInput(draft_token=None, positions=None, draft_token_num=16)
        for mode, ready in [
            (ForwardMode.TARGET_VERIFY, True),
            (ForwardMode.IDLE, False),
        ]:
            fb = ForwardBatch(
                forward_mode=mode,
                batch_size=1,
                input_ids=torch.arange(16),
                req_pool_indices=torch.tensor([0]),
                seq_lens=torch.tensor([16]),
                out_cache_loc=torch.arange(16),
                seq_lens_sum=16,
            )
            with patch(
                "sglang.srt.speculative.clover_info.DFlashVerifyInput.prepare_for_verify",
                return_value=(fb, True),
            ):
                result, graph = verify.prepare_for_verify(
                    SimpleNamespace(forward_mode=mode), None
                )
            self.assertIs(result, fb)
            self.assertTrue(graph)
            self.assertEqual(fb.needs_forward_metadata_init(), not ready)
            fb.input_ids = torch.empty(32, dtype=torch.int64)
            self.assertTrue(fb.needs_forward_metadata_init())

    def test_capture_planner_preserves_existing_routes(self):
        # Install only after capture's ordinary plan initialized the wrapper.
        preview, base = CloverPreviewFlashInferBackend, FlashInferAttnBackend
        verify, extend = ForwardMode.TARGET_VERIFY, ForwardMode.DLLM_EXTEND
        draft = SpecInputType.CLOVER_DRAFT
        cases = [
            (preview, verify, SpecInputType.CLOVER_VERIFY, True, "fa2", None, True),
            (base, verify, SpecInputType.DFLASH_VERIFY, True, "fa2", None, True),
            (base, verify, SpecInputType.EAGLE_VERIFY, True, "fa2", None, False),
            (preview, extend, draft, True, "fa2", None, True),
            (preview, extend, draft, False, "fa2", None, False),
            (preview, extend, None, True, "fa2", None, False),
            (preview, extend, draft, True, "fa3", None, False),
            (preview, extend, draft, True, "fa2", "swa", False),
        ]
        for backend_type, mode, kind, paged, impl, dispatch, fast in cases:
            with self.subTest(
                backend=backend_type.__name__,
                mode=mode,
                kind=kind,
                paged=paged,
                impl=impl,
                dispatch=dispatch,
            ):
                backend = make_flashinfer_backend(backend_type)
                regular = Mock()
                wrapper = SimpleNamespace(begin_forward=regular)
                backend.prefill_cuda_graph_metadata = {1: [wrapper]}
                backend.draft_extend_cuda_graph_metadata = {1: [wrapper]}
                backend.prefill_backend = impl
                backend.dispatch_reason = dispatch
                backend.use_paged = paged
                backend._prepare_cuda_graph_metadata = Mock()

                def update(*args, **kwargs):
                    # Missing preview metadata would fast-plan a normal extend.
                    if mode.is_dllm_extend():
                        self.assertIs(
                            kwargs["spec_info"],
                            (
                                spec
                                if backend_type is CloverPreviewFlashInferBackend
                                else None
                            ),
                        )
                    wrapper.begin_forward()

                backend.indices_updater_prefill = SimpleNamespace(update=update)
                spec = (
                    None
                    if kind is None
                    else SimpleNamespace(
                        spec_input_type=kind,
                        num_tokens_per_req=16,
                        capture_hidden_mode=(
                            CaptureHiddenMode.NULL
                            if kind == SpecInputType.CLOVER_VERIFY
                            else CaptureHiddenMode.FULL
                        ),
                        custom_mask=None,
                        ragged_verify_layout=None,
                    )
                )
                if kind == SpecInputType.CLOVER_DRAFT:
                    spec = CloverPreviewInput(16)
                batch = SimpleNamespace(
                    batch_size=1,
                    forward_mode=mode,
                    spec_info=spec,
                    req_pool_indices=torch.tensor([0]),
                    seq_lens=torch.tensor([101]),
                    seq_lens_cpu=torch.tensor([101]),
                    seq_lens_sum=101,
                    encoder_lens=None,
                    positions=torch.arange(16),
                    iteration_ids=object(),
                    out_cache_loc=None,
                    ragged_verify_layout=None,
                )
                if (
                    backend_type is CloverPreviewFlashInferBackend
                    and mode.is_dllm_extend()
                    and spec is None
                ):
                    with self.assertRaisesRegex(TypeError, "CloverPreviewInput"):
                        backend.init_forward_metadata_out_graph(batch, in_capture=True)
                    continue
                with published_topology(speculative_draft_window_size=None):
                    backend.init_forward_metadata_out_graph(batch, in_capture=True)
                self.assertEqual(regular.call_count, 1)
                if fast and (
                    not mode.is_dllm_extend()
                    or backend_type is CloverPreviewFlashInferBackend
                ):
                    self.assertIs(wrapper.begin_forward.func, fast_prefill_plan)
                else:
                    self.assertIs(wrapper.begin_forward, regular)

    def test_preview_worker_and_capture_share_width_contract(self):
        from sglang.srt.speculative.clover_draft import CloverDraftCudaGraphRunner

        # Worker and capture batches must agree when a capture bucket pads.
        width, bs = 16, 2
        worker = make_worker(width)
        prefixes = torch.arange(bs) * 7 + 7
        batch = SimpleNamespace(
            batch_size=lambda: bs,
            seq_lens=prefixes,
            seq_lens_cpu=prefixes,
            req_pool_indices=torch.arange(bs),
            sampling_info=None,
            spec_algorithm=None,
        )
        fb = worker._preview_batch(
            batch,
            torch.zeros(bs, width, dtype=torch.int64),
            (prefixes[:, None] + torch.arange(width)).reshape(-1),
            torch.arange(bs * width),
            SimpleNamespace(bind=lambda *args: None),
        )
        capture = CloverDraftCudaGraphRunner.get_spec_info(
            SimpleNamespace(captured_req_width=width), 4 * width
        )
        for spec in (fb.spec_info, capture):
            self.assertIsInstance(spec, CloverPreviewInput)
            self.assertTrue(spec.is_draft_input())
            self.assertEqual(spec.num_tokens_per_req, width)
            self.assertEqual(spec.draft_token_num, width)
            self.assertEqual(spec.num_tokens_for_logprob_per_req, width)
            self.assertIsNone(spec.hidden_states)
        self.assertTrue(fb.forward_mode.is_dllm_extend())
        self.assertEqual(fb.seq_lens_cpu.tolist(), (prefixes + width).tolist())
        self.assertEqual(fb.seq_lens_sum, int(prefixes.sum()) + bs * width)
        self.assertEqual(fb.extend_seq_lens_cpu, [width] * bs)
        self.assertEqual(
            fb.extend_start_loc.tolist(), list(range(0, bs * width, width))
        )

    def test_preview_host_layout_uses_batch_speculative_width(self):
        # Preview KV lengths include the block, and host CSR must refresh per call.
        updater = make_flashinfer_backend().indices_updater_prefill
        updater.attn_backend.runner_ids = SimpleNamespace(
            reads_are_translated=False,
            pack_read_stream=lambda plan, **kwargs: kwargs["out"].zero_(),
        )
        snapshots = []

        def capture(wrapper, qo, kv, *args, **kwargs):
            torch.testing.assert_close(qo, kwargs["qo_indptr_host"])
            torch.testing.assert_close(kv, kwargs["kv_indptr_host"])
            snapshots.append((qo.tolist(), kv.tolist(), kwargs["max_q_len"]))

        with patch(
            "sglang.srt.layers.attention.flashinfer_backend.fast_prefill_plan",
            side_effect=capture,
        ) as fast:
            wrapper = SimpleNamespace(
                begin_forward=partial(fast, None),
                is_cuda_graph_enabled=True,
                _custom_mask_buf=None,
            )
            for width, lengths in [(16, [31]), (16, [105]), (32, [43, 59])]:
                seq_lens = torch.tensor(lengths, dtype=torch.int32)
                bs = len(lengths)
                updater.call_begin_forward(
                    None,
                    wrapper,
                    torch.arange(bs),
                    seq_lens,
                    sum(lengths),
                    seq_lens,
                    seq_lens - width,
                    None,
                    torch.zeros(bs + 1, dtype=torch.int32),
                    torch.zeros(bs + 1, dtype=torch.int32),
                    False,
                    CloverPreviewInput(width),
                    seq_lens_cpu=seq_lens,
                    custom_kv_indices=torch.zeros(sum(lengths), dtype=torch.int32),
                    plan=object(),
                )
        self.assertEqual(
            snapshots,
            [
                ([0, 16], [0, 31], 16),
                ([0, 16], [0, 105], 16),
                ([0, 32, 64], [0, 43, 102], 32),
            ],
        )


def make_backend(device="cpu", block_size=4):
    from sglang.srt.layers.attention import hybrid_linear_attn_backend as hybrid
    from sglang.srt.layers.attention.linear import gdn_backend as gdn
    from sglang.srt.layers.attention.linear.utils import (
        LinearAttnBackends,
        LinearAttnKernelBackend,
    )

    mapping = torch.tensor([0, 2, 1, 3], device=device, dtype=torch.int32)
    physical = torch.tensor([0, 3, 2, 1], device=device, dtype=torch.int32)
    runner = Mock(device=device, is_draft_worker=False)
    runner.server_args.enable_mis = False
    runner.spec_algorithm.supports_ragged_verify.return_value = False
    runner.req_to_token_pool.size = 16
    runner.req_to_token_pool.get_mamba_indices.side_effect = lambda reqs: mapping[
        reqs.long()
    ]
    runner.runner_ids.state_ids.return_value.ids.side_effect = lambda slots: physical[
        slots.long()
    ]
    runner.model_config.hf_config.gdn_round_beta_to_input_dtype = False
    runner.token_to_kv_pool.layer_router.part_view.return_value = SimpleNamespace(
        size=4,
        enable_linear_replayssm=False,
        replayssm_request_ring=False,
        mamba_cache=SimpleNamespace(
            temporal=torch.zeros(4, 1, 4, 4), conv=[torch.zeros(4, 12, 3)]
        ),
    )
    triton = LinearAttnKernelBackend.TRITON
    with (
        patch.object(
            hybrid, "get_spec", return_value=SimpleNamespace(speculative_eagle_topk=1)
        ),
        patch.object(
            hybrid,
            "get_memory",
            return_value=SimpleNamespace(enable_unified_memory=False),
        ),
        patch.object(gdn, "get_exec", attention_exec_config),
        patch.object(
            gdn,
            "bound_linear_attn_backends",
            return_value=LinearAttnBackends(triton, triton, triton),
        ),
        patch.object(
            gdn,
            "build_verify_intermediate_state_indices",
            return_value=torch.arange(16, dtype=torch.int32),
        ),
    ):
        backend = CloverGDNAttnBackend(runner)
    backend.init_cuda_graph_state(3, 3 * block_size)
    return backend, mapping, physical


def test_replay_refreshes_reordered_restored_and_padded_state_slots():
    block_size = 32
    backend, mapping, physical = make_backend(block_size=block_size)
    captured = backend._capture_metadata(
        3, torch.tensor([1, 2, 3]), ForwardMode.DLLM_EXTEND, None
    )
    indices, offsets = captured.mamba_cache_indices, captured.query_start_loc
    pointers = indices.data_ptr(), offsets.data_ptr()
    assert indices.tolist() == [2, 3, 1]
    assert offsets.tolist() == [i * block_size for i in range(4)]

    # Reorder, early finish, then restore a radix prefix into different physical
    # state storage. The same captured views must observe all three updates.
    cases = [
        ([2, 1, 3], [132, 68, 36], 0, [3, 2, 1]),
        ([3, 1, 2], [68, 36, 1], 1, [1, 2, -1]),
        ([1, 3, 2], [132, 1, 1], 2, [2, -1, -1]),
    ]
    for reqs, lengths, padding, expected in cases:
        replay = backend._replay_metadata(
            3,
            torch.tensor(reqs),
            ForwardMode.DLLM_EXTEND,
            None,
            torch.tensor(lengths),
            num_padding=padding,
        )
        assert indices.tolist() == expected
        assert pointers == (
            replay.mamba_cache_indices.data_ptr(),
            replay.query_start_loc.data_ptr(),
        )
        # Padded rows retain block-wide offsets and the -1 state sentinel masks them.
        assert offsets.tolist() == [i * block_size for i in range(4)]
    mapping[1] = 1
    physical[1] = 2
    replay = backend._replay_metadata(
        3,
        torch.tensor([1, 2, 3]),
        ForwardMode.DLLM_EXTEND,
        None,
        torch.tensor([260, 132, 68]),
        num_padding=0,
        mamba_track_indices=torch.tensor([1, 2, 3]),
    )
    assert indices.tolist() == [2, 2, 1]
    assert replay.mamba_track_indices.tolist() == [2, 2, 1]
    assert indices.data_ptr() == pointers[0]
    # Each graph bucket owns its views, so replaying bs=1 cannot corrupt bs=3.
    backend._capture_metadata(1, torch.tensor([3]), ForwardMode.DLLM_EXTEND, None)
    assert indices.tolist() == [2, 2, 1]


@pytest.mark.parametrize(
    "mode,causal", [(ForwardMode.EXTEND, True), (ForwardMode.DLLM_EXTEND, False)]
)
def test_flashinfer_context_and_preview_have_distinct_attention_masks(
    monkeypatch, mode, causal
):
    from sglang.srt.layers import radix_attention
    from sglang.srt.layers.radix_attention import AttentionType
    from sglang.srt.models import clover_moe

    backend = make_flashinfer_backend()
    backend.is_dllm_model = True
    wrapper = SimpleNamespace(forward=Mock(return_value=torch.zeros(4, 1, 8)))
    backend.prefill_wrapper_ragged = wrapper
    backend.forward_metadata = SimpleNamespace(
        prefill_wrappers=[wrapper],
        use_ragged=False,
        extend_no_prefix=True,
        multi_item_params=None,
        swa_out_cache_loc=None,
        cp_wrapper=None,
    )
    layer_view = SimpleNamespace(kv=Mock(return_value=None), store=Mock())
    backend.runner_ids = SimpleNamespace(is_translating=False)
    backend.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(
            read=lambda layer_id: layer_view,
            layer=lambda layer_id: layer_view,
        )
    )

    qkv = torch.zeros(4, 8)

    config = SimpleNamespace(
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=8,
        hidden_size=8,
        attn_output_gate=False,
        max_position_embeddings=16,
        partial_rotary_factor=1.0,
        rms_norm_eps=1e-6,
    )
    with patch.multiple(
        clover_moe,
        get_parallel=Mock(
            return_value=SimpleNamespace(attn_tp_size=1, attn_dcp_size=1)
        ),
        resolve_linear_parallel_group=Mock(return_value=(0, 1)),
        get_rope_config=Mock(return_value=(10000, None)),
        get_rope=Mock(),
        QKVParallelLinear=Mock(),
        RowParallelLinear=Mock(),
        _build_moe=Mock(),
        _build_stages=Mock(return_value=(None, None)),
    ):
        model_layer = clover_moe.CloverAttentionDecoderLayer(config, layer_id=0)
    model_layer._prepare_qkv_gate = lambda **kw: (qkv, qkv, qkv, None)
    model_layer.o_proj.return_value = (qkv, None)
    monkeypatch.setattr(radix_attention, "get_attn_backend", lambda: backend)
    forward_batch = SimpleNamespace(
        forward_mode=mode,
        global_num_token_non_padded_cpu=4,
        out_cache_loc=torch.arange(4),
        out_cache_loc_is_physical=False,
        swa_out_cache_loc=None,
    )
    model_layer.self_attention(None, qkv, forward_batch)
    assert model_layer.attn.attn_type == AttentionType.DECODER
    assert model_layer.attn_preview.attn_type == AttentionType.ENCODER_ONLY
    assert wrapper.forward.call_args.kwargs["causal"] is causal


def test_clover_worker_memory_pool_and_draft_graph_spec_info():
    from sglang.srt.speculative.clover_draft import CloverDraftCudaGraphRunner

    req_pool, kv_alloc, sampling_pool = object(), object(), object()
    worker = make_worker(16)
    worker.target_worker.get_memory_pool.return_value = (
        req_pool,
        kv_alloc,
        sampling_pool,
    )
    worker.alloc_memory_pool()
    assert worker.req_to_token_pool is req_pool
    assert worker.token_to_kv_pool_allocator is kv_alloc
    assert worker.offsets.tolist() == list(range(16))

    spec_info = CloverDraftCudaGraphRunner.get_spec_info(
        SimpleNamespace(captured_req_width=16), 32, ragged_verify_layout=True
    )
    assert isinstance(spec_info, CloverPreviewInput)
    assert spec_info.num_tokens_per_req == 16


def test_clover_gdn_verify_forwards_request_unit_scratch_and_arena(monkeypatch):
    from sglang.srt.layers.attention.linear import clover_backend

    width, bs = 16, 2
    raw = torch.zeros(bs * width, 12, dtype=torch.bfloat16)
    mixed_qkv = SimpleNamespace(
        is_cuda=True, dtype=torch.bfloat16, shape=raw.shape, view=raw.view
    )
    slots = torch.tensor([3, 5], dtype=torch.int32)
    scratch_rows = torch.tensor([7, 4], dtype=torch.int32)
    arena_sentinel = object()
    target_verify = Mock(return_value="verified")
    conv_calls = {}

    def fake_conv(x, conv, weight, bias, activation, **kwargs):
        conv_calls.update(kwargs)
        return x

    backend, _, _ = make_backend(block_size=width)
    backend.kernel_dispatcher.target_verify = target_verify
    backend.state_pool.verify_scratch_by_request_unit = True
    backend.forward_metadata = SimpleNamespace(
        mamba_cache_indices=slots,
        query_start_loc=torch.tensor([0, width, bs * width], dtype=torch.int32),
        retrieve_parent_token=None,
        verify_scratch_rows=scratch_rows,
    )
    backend.state_layer_cache = lambda layer_id: SimpleNamespace(
        conv=[torch.zeros(8, 12, 3, dtype=torch.bfloat16)],
        intermediate_conv_window=[torch.zeros(8, width, 12, 3, dtype=torch.bfloat16)],
        temporal=torch.zeros(8, 1, 4, 4),
        intermediate_ssm=torch.zeros(8, width, 1, 4, 4),
    )
    backend._arena_verify_indices = Mock(return_value=arena_sentinel)
    layer = SimpleNamespace(
        layer_id=0,
        conv_weights=torch.zeros(12, 4, dtype=torch.bfloat16),
        bias=None,
        activation="silu",
        q_dim=4,
        k_dim=4,
        v_dim=4,
        num_q_heads=1,
        head_q_dim=4,
        num_k_heads=1,
        head_k_dim=4,
        num_v_heads=1,
        head_v_dim=4,
        A_log=torch.zeros(1),
        dt_bias=torch.zeros(1),
    )
    forward_batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        spec_info=SimpleNamespace(
            spec_input_type=SpecInputType.CLOVER_VERIFY, draft_token_num=width
        ),
        req_pool_indices=torch.tensor([1, 2], dtype=torch.int32),
    )
    monkeypatch.setattr(
        clover_backend, "supports_clover_parallel_causal_conv", lambda *a, **k: True
    )
    monkeypatch.setattr(clover_backend, "clover_parallel_causal_conv", fake_conv)
    out = backend.forward_extend(layer, forward_batch, mixed_qkv, None, None)
    assert out == "verified"
    assert conv_calls["intermediate_state_indices"].tolist() == [7, 4]
    kwargs = target_verify.call_args.kwargs
    assert kwargs["intermediate_state_indices"].tolist() == [7, 4]
    assert kwargs["arena_scratch_rows"] is True
    assert kwargs["arena_indices"] is arena_sentinel
    assert backend._arena_verify_indices.call_count == 1
    layer_id, got_slots, got_rows, got_width = (
        backend._arena_verify_indices.call_args.args
    )
    assert layer_id == 0
    assert got_slots.tolist() == [3, 5]
    assert got_rows.tolist() == [7, 4]
    assert got_width == width


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))

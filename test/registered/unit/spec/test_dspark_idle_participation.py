"""Regression tests for DSpark DP idle participation under RaggedVerifyMode.COMPACT.

Ensures TargetVerifyExecutor.run_idle_participation preserves ForwardMode.IDLE
across eager and ragged verify CUDA-graph replay paths instead of overwriting
batch.forward_mode = ForwardMode.TARGET_VERIFY or fabricating active rows on
reserved slot 0.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import PretrainedConfig

from sglang.srt.layers.attention.deepseek_v4_backend import _get_target_verify_bs
from sglang.srt.layers.attention.dsv4.online_c128_mtp import OnlineC128MTPController
from sglang.srt.layers.attention.mamba.replay_state_indices_validator import (
    validate_replay_state_indices_cpu,
)
from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    CudaGraphBufferRegistry,
    GraphSlot,
    PaddingPolicy,
)
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.dspark_components.dspark_planner import idle_ragged_layout
from sglang.srt.speculative.dspark_components.dspark_verify import TargetVerifyExecutor
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_idle_layout(graph_num_tokens: int = 4) -> RaggedVerifyLayout:
    return RaggedVerifyLayout.from_verify_lens(
        verify_lens_cpu=[1, 1],
        device=torch.device("cpu"),
        grid=[graph_num_tokens],
        graph_num_tokens_floor=graph_num_tokens,
    )


def _make_idle_batch(*, tracks_decode_state: bool = False, can_run_graph: bool = False):
    return SimpleNamespace(
        forward_mode=ForwardMode.IDLE,
        seq_lens=torch.empty((0,), dtype=torch.int64),
        req_pool_indices=torch.empty((0,), dtype=torch.int64),
        seq_lens_cpu=torch.empty((0,), dtype=torch.int64),
        seq_lens_sum=0,
        out_cache_loc=torch.empty((0,), dtype=torch.int64),
        input_ids=torch.empty((0,), dtype=torch.int64),
        reqs=[],
        decoding_reqs=(),
        spec_algorithm=SpeculativeAlgorithm.DSPARK,
        spec_info=None,
        return_hidden_states_mode=CaptureHiddenMode.FULL,
        return_logprob=False,
        is_extend_in_batch=False,
        can_run_decode_cuda_graph=can_run_graph,
        can_run_dp_draft_cuda_graph=False,
        can_run_dp_prefill_cuda_graph=False,
        dp_prefill_cuda_graph_max_prefix_len=None,
        global_forward_mode=ForwardMode.TARGET_VERIFY,
        is_prefill_only=False,
        beam_tail=None,
        tbo_split_seq_index=None,
        top_logprobs_nums=None,
        token_ids_logprobs=None,
        multimodal_inputs=None,
        encoder_cached=None,
        encoder_lens_cpu=None,
        orig_seq_lens=None,
        out_cache_loc_dsv4=None,
        engram_history=None,
        engram_staged_rows=None,
        mamba_track_indices=None,
        mamba_track_mask=None,
        mamba_track_seqlens=None,
        mamba_prefill_track_mask_cpu=None,
        mamba_track_seqlens_cpu=None,
        mamba_cow_src_indices=None,
        mamba_cow_dst_indices=None,
        mamba_clear_indices=None,
        mamba_lazy_spec_track_positions_cpu=None,
        encoder_lens=None,
        encoder_out_cache_loc=None,
        input_embeds=None,
        replace_embeds=None,
        replace_positions=None,
        extend_lens=None,
        prefix_lens=None,
        extend_logprob_start_lens=None,
        extend_num_tokens=None,
        extend_input_logprob_token_ids=None,
        dllm_config=None,
        dp_spec_prefill_coordination_applied=False,
        global_num_tokens=[2, 0],
        global_num_tokens_for_logprob=[2, 0],
        draft_global_num_tokens=None,
        sampling_info=SimpleNamespace(is_all_greedy=True),
        token_to_kv_pool_allocator=SimpleNamespace(
            state=SimpleNamespace(tracks_decode_state=tracks_decode_state)
        ),
    )


def _make_executor(*, decode_cuda_graph_runner=None, model_is_mrope: bool = False):
    req_to_token = torch.zeros((4, 16), dtype=torch.int32)
    runner_ids = RunnerIds(
        req_to_token=req_to_token,
        token_to_kv_pool_allocator=SimpleNamespace(hands_out_virtual_ids=False),
        token_to_kv_pool=SimpleNamespace(
            id_spaces=lambda: {IdSpaceKind.FULL: IdSpace(key=(IdSpaceKind.FULL, None))}
        ),
        page_size=128,
        device="cpu",
    )
    init_metadata_calls = []
    forward_calls = []

    attn_backend = SimpleNamespace(
        init_forward_metadata=lambda fb: init_metadata_calls.append(fb),
        supports_ragged_verify_graph=True,
        get_cpu_graph_seq_len_fill_value=lambda: 1,
        get_cuda_graph_seq_len_fill_value=lambda: 1,
    )
    model_runner = SimpleNamespace(
        device="cpu",
        is_draft_worker=False,
        model_config=SimpleNamespace(
            model_is_mrope=model_is_mrope,
            requires_mm_token_modalities=False,
            hf_config=PretrainedConfig(),
            linear_attn_registry_result=None,
        ),
        runner_ids=runner_ids,
        decode_cuda_graph_runner=decode_cuda_graph_runner,
        attn_backend=attn_backend,
        lora_manager=None,
        prefill_attention_backend_str="triton",
        ngram_embedding_manager=SimpleNamespace(enabled=False),
        attn_tp_sequence_sharded=lambda num_tokens: False,
    )
    target_worker = SimpleNamespace(
        model_runner=model_runner,
        forward_batch_generation=lambda batch=None, forward_batch=None, is_verify=False: (
            forward_calls.append(forward_batch)
        ),
    )
    executor = TargetVerifyExecutor.__new__(TargetVerifyExecutor)
    executor.model_runner = model_runner
    executor.target_worker = target_worker
    executor.verify_epilogue = None
    executor.verify_num_draft_tokens = 4
    return executor, model_runner, init_metadata_calls, forward_calls


def _make_ragged_decode_graph_runner(
    *, max_bs: int = 4, capture_num_tokens=(4, 8), captured_req_width: int = 4
):
    max_tokens = max(capture_num_tokens)
    registry = CudaGraphBufferRegistry(
        device=torch.device("cpu"),
        max_bs=max_bs,
        max_num_tokens=max_tokens,
    )
    buffers = SimpleNamespace(
        input_ids=registry.register_slot(
            GraphSlot(
                "input_ids",
                lambda _bs, mt: (mt,),
                torch.int64,
                axis="tokens",
                padding_policy=PaddingPolicy.ZERO,
            )
        ).buffer,
        positions=registry.register_slot(
            GraphSlot(
                "positions",
                lambda _bs, mt: (mt,),
                torch.int64,
                axis="tokens",
                padding_policy=PaddingPolicy.ZERO,
            )
        ).buffer,
        req_pool_indices=registry.register_slot(
            GraphSlot(
                "req_pool_indices",
                lambda bs, _mt: (bs,),
                torch.int64,
                axis="bs",
                padding_policy=PaddingPolicy.ZERO,
            )
        ).buffer,
        seq_lens=registry.register_slot(
            GraphSlot(
                "seq_lens",
                lambda bs, _mt: (bs,),
                torch.int64,
                axis="bs",
                padding_policy=PaddingPolicy.FILL_SENTINEL,
                pad_value=1,
            )
        ).buffer,
        seq_lens_cpu=registry.register_slot(
            GraphSlot(
                "seq_lens_cpu",
                lambda bs, _mt: (bs,),
                torch.int64,
                device=torch.device("cpu"),
                axis="bs",
                padding_policy=PaddingPolicy.FILL_SENTINEL,
                pad_value=1,
            )
        ).buffer,
        mrope_positions=registry.register_slot(
            GraphSlot(
                "mrope_positions",
                lambda _bs, mt: (3, mt),
                torch.int64,
                axis="tokens",
                padding_policy=PaddingPolicy.ZERO,
                slice_fn=lambda buf, n: buf[:, :n],
            )
        ).buffer,
        encoder_lens=None,
        mamba_track_indices=None,
        pp_proxy_tensors=None,
        num_token_non_padded=torch.full((1,), 99, dtype=torch.int32),
    )
    # Seed stale non-zero values to verify reset_padding clears all bs slots on idle.
    buffers.req_pool_indices.fill_(7)
    buffers.seq_lens.fill_(42)
    buffers.seq_lens_cpu.fill_(42)

    replay_views = []
    dp_real_tokens = []
    attn_backend = SimpleNamespace(
        supports_ragged_verify_graph=True,
        init_forward_metadata_out_graph=lambda fb_view: replay_views.append(fb_view),
        get_decode_graph_variants=lambda mode, width: None,
    )
    runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
    runner.__dict__.update(
        device="cpu",
        device_module=torch.cpu,
        max_bs=max_bs,
        capture_bs=[1, 2, 4],
        capture_num_tokens=list(capture_num_tokens),
        captured_req_width=captured_req_width,
        capture_hidden_mode=CaptureHiddenMode.FULL,
        capture_forward_mode=ForwardMode.TARGET_VERIFY,
        ragged_verify_mode=True,
        _captured_ragged_layouts={},
        dllm_uses_input_embeds=False,
        dllm_input_preparation=None,
        deepep_adapter=SimpleNamespace(replay=lambda: None),
        buffer_registry=registry,
        buffers=buffers,
        require_mlp_sync=True,
        require_mlp_tp_gather=False,
        require_attn_tp_gather=False,
        is_encoder_decoder=False,
        disable_padding=False,
        enable_two_batch_overlap=False,
        seq_len_fill_value=1,
        attn_backend=attn_backend,
        model_runner=SimpleNamespace(
            is_draft_worker=False,
            spec_algorithm=SpeculativeAlgorithm.DSPARK,
            lora_manager=None,
            hisparse_coordinator=None,
            model=torch.nn.Module(),
        ),
        _verify_checkpoint_ids=None,
        _metadata_glue=None,
        _early_verify_metadata=None,
        _draft_metadata_glue=False,
        _target_metadata_glue=False,
        _restage_skip=False,
        _skips_prefilled_inputs=False,
        _prefilled_inputs=None,
        _staged_inputs=None,
        _batched_small_copy=False,
        _skip_glued_replay_view=False,
        _padded_glue=False,
        _ragged_graph_size=None,
        _capture_custom_mask=None,
        raw_bs=0,
        raw_num_token=0,
        bs=0,
    )
    for tier in capture_num_tokens:
        runner._capture_ragged_verify_layout(tier)
    runner._set_dp_real_num_tokens = lambda n: dp_real_tokens.append(int(n))
    runner._validate_capture_hidden_mode = lambda fb: None
    runner._resolve_attention_variant = lambda fb, bs: None
    runner._resolve_lora_variant = lambda fb: None
    runner._resolve_logits_variant = lambda fb, padded=False: None
    runner._with_logits_variant = lambda key, lv: key
    runner._make_graph_key = lambda size, lora, attn: (size, lora, attn)
    runner._glue_key = lambda bs, mode, attn: (bs, mode, attn)
    runner._take_early_verify_metadata = lambda fb, **kw: False
    runner._global_num_tokens_for_graph = lambda num_tokens: [num_tokens, num_tokens]
    runner._replay_pads_rows = lambda raw_bs, bs, is_ragged: raw_bs < bs
    return runner, replay_views, dp_real_tokens


class TestDSparkIdleParticipation(CustomTestCase):
    def test_eager_idle_participation_preserves_idle_mode_and_unmutated_batch(self):
        override = get_context().override_server_args(
            disable_radix_cache=True,
            cuda_graph_config=CudaGraphConfig(),
        )
        override.install()
        try:
            for dp_mode, expected_bs, expected_tokens in (
                (DpPaddingMode.SUM_LEN, 0, 0),
                (DpPaddingMode.MAX_LEN, 2, 8),
            ):
                with self.subTest(dp_mode=dp_mode):
                    executor, model_runner, init_calls, forward_calls = _make_executor()
                    idle_layout = _make_idle_layout(graph_num_tokens=4)
                    batch = _make_idle_batch(
                        tracks_decode_state=False, can_run_graph=False
                    )

                    executor.run_idle_participation(
                        batch=batch, idle_layout=idle_layout
                    )

                    self.assertEqual(batch.forward_mode, ForwardMode.IDLE)
                    self.assertEqual(batch.seq_lens.numel(), 0)
                    self.assertEqual(batch.req_pool_indices.numel(), 0)
                    self.assertEqual(batch.out_cache_loc.numel(), 0)
                    self.assertIsNone(batch.spec_info)

                    self.assertEqual(len(init_calls), 0)
                    self.assertEqual(len(forward_calls), 1)
                    fb = forward_calls[0]
                    self.assertEqual(fb.forward_mode, ForwardMode.IDLE)
                    self.assertEqual(fb.batch_size, 0)
                    self.assertIsNone(fb.ragged_verify_layout)
                    self.assertEqual(fb.input_ids.numel(), 0)
                    self.assertEqual(fb.positions.numel(), 0)
                    self.assertEqual(fb.out_cache_loc.numel(), 0)
                    self.assertTrue(fb.needs_forward_metadata_init())

                    with (
                        patch(
                            "sglang.srt.model_executor.forward_batch_info.DpPaddingMode.get_dp_padding_mode",
                            return_value=dp_mode,
                        ),
                        patch(
                            "sglang.srt.model_executor.forward_batch_info.dp_slot_in",
                            return_value=1,
                        ),
                        patch(
                            "sglang.srt.model_executor.forward_batch_info._is_cpu",
                            True,
                        ),
                        patch(
                            "sglang.srt.model_executor.forward_batch_info.set_dp_buffer_len_from_batch"
                        ),
                        patch(
                            "sglang.srt.model_executor.forward_batch_info.set_is_extend_in_batch"
                        ),
                    ):
                        fb.prepare_mlp_sync_batch(model_runner)
                    self.assertEqual(fb.forward_mode, ForwardMode.IDLE)
                    self.assertEqual(fb.batch_size, expected_bs)
                    self.assertEqual(fb.input_ids.numel(), expected_tokens)
                    self.assertEqual(fb.positions.numel(), expected_tokens)
        finally:
            override.restore()

    def test_idle_participation_does_not_crash_under_lazy_mamba(self):
        override = get_context().override_server_args(
            disable_radix_cache=False,
            mamba_radix_cache_strategy="extra_buffer_lazy",
        )
        override.install()
        try:
            executor, _, init_calls, forward_calls = _make_executor()
            idle_layout = _make_idle_layout(graph_num_tokens=4)
            batch = _make_idle_batch(tracks_decode_state=True, can_run_graph=False)

            executor.run_idle_participation(batch=batch, idle_layout=idle_layout)

            self.assertEqual(batch.forward_mode, ForwardMode.IDLE)
            self.assertEqual(len(init_calls), 0)
            self.assertEqual(len(forward_calls), 1)
            self.assertEqual(forward_calls[0].forward_mode, ForwardMode.IDLE)
        finally:
            override.restore()

    def test_ragged_graph_replay_preserves_idle_identity_and_padding_invariants(self):
        override = get_context().override_server_args(disable_radix_cache=True)
        override.install()
        try:
            runner, replay_views, dp_real_tokens = _make_ragged_decode_graph_runner(
                max_bs=4, capture_num_tokens=(4, 8), captured_req_width=4
            )
            executor, _, init_calls, forward_calls = _make_executor(
                decode_cuda_graph_runner=runner, model_is_mrope=True
            )
            idle_layout = _make_idle_layout(graph_num_tokens=4)
            batch = _make_idle_batch(tracks_decode_state=False, can_run_graph=True)

            executor.run_idle_participation(batch=batch, idle_layout=idle_layout)

            self.assertEqual(len(init_calls), 0)
            self.assertEqual(len(forward_calls), 1)
            fb = forward_calls[0]
            self.assertEqual(fb.forward_mode, ForwardMode.IDLE)
            self.assertEqual(fb.batch_size, 0)
            self.assertIs(fb.ragged_verify_layout, idle_layout)
            self.assertEqual(tuple(fb.input_ids.shape), (4,))
            self.assertEqual(tuple(fb.positions.shape), (4,))
            self.assertEqual(tuple(fb.mrope_positions.shape), (3, 4))
            self.assertFalse(fb.needs_forward_metadata_init())
            # Placeholder tokens must not count as real tokens for MoE masking.
            self.assertEqual(fb.global_num_token_non_padded_cpu, 0)

            # Plan-time load_batch already ran and built the replay FB view.
            self.assertEqual(len(replay_views), 1)
            fb_view = replay_views[0]
            self.assertEqual(fb_view.forward_mode, ForwardMode.TARGET_VERIFY)
            self.assertEqual(fb_view.actual_forward_mode, ForwardMode.IDLE)
            self.assertEqual(fb_view.batch_size, 4)
            self.assertEqual(fb_view.num_padding, 4)
            self.assertEqual(fb_view.req_pool_indices.tolist(), [0, 0, 0, 0])
            self.assertEqual(fb_view.seq_lens.tolist(), [1, 1, 1, 1])

            # Downstream DSV4 / OnlineC128MTP invariants on the replay view:
            self.assertEqual(_get_target_verify_bs(fb_view), 0)
            controller = OnlineC128MTPController(
                SimpleNamespace(mtp_enabled=True, token_to_kv_pool=SimpleNamespace())
            )
            with patch.object(controller, "enabled", return_value=True):
                offset = controller.prepare_forward(
                    fb_view.actual_forward_mode,
                    fb_view.req_pool_indices,
                    fb_view.seq_lens,
                    verify_bs=_get_target_verify_bs(fb_view),
                )
            self.assertEqual(offset, 0)
            self.assertIsNone(controller._verify_ctx)

            # Mamba/GDN/KDA replay state-index invariant: valid_bs == 0 so all
            # bs rows are masked to pad_slot_id (-1) rather than colliding on slot 0.
            valid_bs = fb_view.batch_size - fb_view.num_padding
            self.assertEqual(valid_bs, 0)
            mamba_indices = torch.zeros((fb_view.batch_size,), dtype=torch.int32)
            mamba_indices[valid_bs:] = -1
            validate_replay_state_indices_cpu(
                mamba_indices,
                valid_bs=valid_bs,
                total_bs=fb_view.batch_size,
                num_state_slots=8,
                pad_slot_id=-1,
            )

            # Second load_batch inside runner.execute (pre-planned fast path)
            # also reports 0 real tokens and copies matching 4-token inputs.
            runner.load_batch(fb)
            self.assertEqual(dp_real_tokens, [0, 0])
        finally:
            override.restore()

    def test_idle_ragged_layout_skips_when_no_ragged_graph_runner(self):
        eager_runner = SimpleNamespace(decode_cuda_graph_runner=None)
        self.assertIsNone(
            idle_ragged_layout(
                tier_num_reqs=3,
                dp_tier_num_tokens=6,
                device=torch.device("cpu"),
                verify_num_draft_tokens=4,
                model_runner=eager_runner,
            )
        )

        graph_runner = SimpleNamespace(
            decode_cuda_graph_runner=SimpleNamespace(
                ragged_verify_mode=True,
                capture_num_tokens=[4, 8, 16],
                max_bs=8,
            )
        )
        # Non-MoE draft (dp_tier_num_tokens=None) still builds uniform tier layout.
        uniform = idle_ragged_layout(
            tier_num_reqs=2,
            dp_tier_num_tokens=None,
            device=torch.device("cpu"),
            verify_num_draft_tokens=4,
            model_runner=graph_runner,
        )
        self.assertIsNotNone(uniform)
        self.assertEqual(uniform.graph_num_tokens, 8)
        self.assertEqual(uniform.verify_lens_cpu, [4, 4])

        # MoE draft with DP tier floor aligns to the peer tier bucket.
        tiered = idle_ragged_layout(
            tier_num_reqs=2,
            dp_tier_num_tokens=4,
            device=torch.device("cpu"),
            verify_num_draft_tokens=4,
            model_runner=graph_runner,
        )
        self.assertIsNotNone(tiered)
        self.assertEqual(tiered.graph_num_tokens, 4)
        self.assertEqual(tiered.verify_lens_cpu, [1, 1])


if __name__ == "__main__":
    unittest.main()

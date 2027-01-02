"""CPU unit tests for read-only Mamba SSM borrow on prefill-only bidir question batches."""

import unittest
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.kv.track_slots import StateTrackMetadata
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _req(
    *,
    src_slot=5,
    dst_slot=10,
    bidir_prefix_len=64,
    input_len=80,
    prefix_len=64,
    is_prefill_only=True,
    max_new_tokens=None,
    output_ids=(),
    beam_group=None,
    session=None,
):
    if max_new_tokens is None:
        max_new_tokens = 0 if is_prefill_only else 2
    return SimpleNamespace(
        bidir_prefix_len=bidir_prefix_len,
        origin_input_ids=list(range(input_len)),
        prefix_len=prefix_len,
        is_prefill_only=is_prefill_only,
        sampling_params=SimpleNamespace(max_new_tokens=max_new_tokens),
        output_ids=list(output_ids),
        beam_group=beam_group,
        session=session,
        kv=SimpleNamespace(
            holds_mamba=True,
            mamba_cow_src_index=(
                torch.tensor([src_slot], dtype=torch.int32)
                if src_slot is not None
                else None
            ),
            mamba_pool_idx=torch.tensor(dst_slot, dtype=torch.int32),
            mamba_needs_clear=src_slot is None,
        ),
    )


def _batch(
    *,
    forward_mode=ForwardMode.EXTEND,
    has_bidir_reqs=True,
    track_mask=None,
    track_mask_cpu=None,
):
    return ScheduleBatch(
        reqs=[],
        forward_mode=forward_mode,
        has_bidir_reqs=has_bidir_reqs,
        state_track_metadata=StateTrackMetadata(
            mask=track_mask,
            mask_cpu=track_mask_cpu,
        ),
    )


class TestBidirReadonlyMambaSSM(CustomTestCase):
    def setUp(self):
        reset_context()
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def test_pure_cached_question_batch_enables_readonly_ssm(self):
        # Both no_buffer (track_mask=None) and extra_buffer (all-False track mask),
        # and both max_new_tokens=0 and single-step max_new_tokens=1 scoring,
        # must enable read-only SSM borrow on pure cached-state question batches.
        for name, extra, req_kwargs in (
            ("no_buffer_mnt0", {}, {}),
            (
                "no_buffer_mnt1",
                {},
                {"is_prefill_only": False, "max_new_tokens": 1},
            ),
            (
                "extra_buffer_all_false_mnt0",
                {
                    "track_mask": torch.zeros(4, dtype=torch.bool),
                    "track_mask_cpu": [False, False, False, False],
                },
                {},
            ),
            (
                "extra_buffer_all_false_mnt1",
                {
                    "track_mask": torch.zeros(4, dtype=torch.bool),
                    "track_mask_cpu": [False, False, False, False],
                },
                {"is_prefill_only": False, "max_new_tokens": 1},
            ),
        ):
            with self.subTest(name):
                reqs = [
                    _req(src_slot=5, dst_slot=10 + i, **req_kwargs) for i in range(4)
                ]
                b = _batch(**extra)
                b._take_pending_state_init(reqs)
                self.assertIsNotNone(b.pending_state_init.readonly_ssm_indices)
                self.assertEqual(
                    b.pending_state_init.readonly_ssm_indices.tolist(), [5, 5, 5, 5]
                )
                self.assertEqual(
                    b.pending_state_init.cow_destinations.tolist(), [10, 11, 12, 13]
                )

    def test_hybrid_wrapper_exposes_method_and_keeps_verify_property(self):
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            HybridLinearAttnBackend,
        )

        sentinel_fb = object()
        seen = []
        wrapper = HybridLinearAttnBackend(
            full_attn_backend=SimpleNamespace(
                token_to_kv_pool=None,
                req_to_token_pool=None,
                runner_ids=None,
                needs_cpu_seq_lens=False,
                use_captured_forward_metadata_for_breakable_cuda_graph=False,
                supports_ragged_verify_graph=True,
            ),
            linear_attn_backend=SimpleNamespace(
                needs_cpu_seq_lens=False,
                supports_prefill_graph_extend=lambda: False,
                supports_ragged_verify_graph=False,
                supports_readonly_ssm_extend=lambda fb: seen.append(fb) or True,
            ),
            full_attn_layers=[],
        )
        # getattr must return a bound method (not evaluate a @property) and pass fb.
        fn = getattr(wrapper, "supports_readonly_ssm_extend", None)
        self.assertTrue(callable(fn))
        self.assertTrue(fn(sentinel_fb))
        self.assertEqual(seen, [sentinel_fb])
        # supports_ragged_verify_graph must remain a @property returning a bool.
        self.assertIs(wrapper.supports_ragged_verify_graph, False)
        wrapper.linear_attn_backend.supports_ragged_verify_graph = True
        self.assertIs(wrapper.supports_ragged_verify_graph, True)

    def test_ineligible_batches_fall_back_to_full_cow(self):
        cases = {
            "state_only_prefill": (_batch(), [_req(input_len=64)]),
            "generates_two_tokens": (
                _batch(),
                [_req(is_prefill_only=False, max_new_tokens=2)],
            ),
            "beam_group": (
                _batch(),
                [_req(is_prefill_only=False, max_new_tokens=1, beam_group=object())],
            ),
            "session": (
                _batch(),
                [_req(is_prefill_only=False, max_new_tokens=1, session=object())],
            ),
            "partial_state_hit": (_batch(), [_req(prefix_len=32)]),
            "causal_req": (_batch(), [_req(bidir_prefix_len=-1)]),
            "has_output_ids": (_batch(), [_req(output_ids=[1])]),
            "mixed_with_cold_req": (
                _batch(),
                [_req(src_slot=5, dst_slot=10), _req(src_slot=None, dst_slot=11)],
            ),
            "mixed_mode": (
                _batch(forward_mode=ForwardMode.MIXED),
                [_req(src_slot=5, dst_slot=10)],
            ),
            "tracking_enabled_tensor": (
                _batch(track_mask=torch.tensor([True])),
                [_req(src_slot=5, dst_slot=10)],
            ),
            "tracking_enabled_cpu": (
                _batch(
                    track_mask=torch.tensor([True]),
                    track_mask_cpu=[True],
                ),
                [_req(src_slot=5, dst_slot=10)],
            ),
        }
        for name, (b, reqs) in cases.items():
            with self.subTest(name):
                b._take_pending_state_init(reqs)
                self.assertIsNone(b.pending_state_init.readonly_ssm_indices)

        for mode in ("prefill", "decode"):
            with (
                self.subTest(disagg=mode),
                patch(
                    "sglang.srt.managers.schedule_batch.get_disagg",
                    return_value=SimpleNamespace(disaggregation_mode=mode),
                ),
            ):
                b = _batch()
                b._take_pending_state_init([_req()])
                self.assertIsNone(b.pending_state_init.readonly_ssm_indices)

        with patch(
            "sglang.srt.managers.schedule_batch.get_spec",
            return_value=SimpleNamespace(speculative_algorithm="DFLASH"),
        ):
            b = _batch()
            b._take_pending_state_init([_req(is_prefill_only=False, max_new_tokens=1)])
            self.assertIsNone(b.pending_state_init.readonly_ssm_indices)

    def test_model_runner_disables_readonly_ssm_when_prefill_graph_replays(self):
        for can_run_graph in (True, False):
            with self.subTest(can_run_graph=can_run_graph):
                state = SimpleNamespace(
                    ckpt_pool=None,
                    supports_copy_conv=True,
                    own_state=None,
                    copy=MagicMock(),
                    copy_conv=MagicMock(),
                )
                mr = SimpleNamespace(
                    device="cpu",
                    is_draft_worker=False,
                    model=SimpleNamespace(),
                    model_context=nullcontext,
                    decode_cuda_graph_runner=None,
                    hisparse_coordinator=None,
                    uocr_greedy_graph=None,
                    device_timer=None,
                    pp_group=SimpleNamespace(is_last_rank=True),
                    _prepare_eager_forward_batch=MagicMock(),
                    _extend_forward_kwargs=MagicMock(return_value={}),
                    token_to_kv_pool_allocator=SimpleNamespace(state=state),
                    req_to_token_pool=SimpleNamespace(
                        holds_state_slots=True, state_sub_pool="mamba"
                    ),
                    runner_ids=SimpleNamespace(
                        state_ids=lambda _sub: SimpleNamespace(ids=lambda x: x)
                    ),
                    token_to_kv_pool=SimpleNamespace(
                        layer_router=SimpleNamespace(wait_for_part=MagicMock())
                    ),
                    attn_backend=SimpleNamespace(
                        supports_readonly_ssm_extend=lambda _fb: True
                    ),
                    prefill_cuda_graph_runner=SimpleNamespace(
                        can_run_graph=lambda _fb: can_run_graph,
                        execute=MagicMock(return_value="graph_out"),
                    ),
                    eager_runner=SimpleNamespace(
                        execute=MagicMock(return_value="eager_out")
                    ),
                )
                mr._maybe_execute_deferred_mamba_cow_and_clear = partial(
                    ModelRunner._maybe_execute_deferred_mamba_cow_and_clear, mr
                )

                fb = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    mamba_clear_indices=None,
                    mamba_cow_rows=(),
                    mamba_cow_src_indices=torch.tensor([5], dtype=torch.int32),
                    mamba_cow_dst_indices=torch.tensor([10], dtype=torch.int32),
                    mamba_readonly_ssm_indices=torch.tensor([5], dtype=torch.int32),
                    token_indices_to_pool=None,
                    global_num_tokens_cpu=None,
                    moe_num_token_non_padded=None,
                    moe_dp_real_rows=None,
                )
                with (
                    patch(
                        "sglang.srt.model_executor.model_runner.get_global_dwdp_manager",
                        return_value=None,
                    ),
                    patch(
                        "sglang.srt.model_executor.model_runner._prefill_cuda_graph_allows_context_parallel",
                        return_value=True,
                    ),
                ):
                    out = ModelRunner._forward_raw(mr, fb, pp_proxy_tensors=None)

                if can_run_graph:
                    self.assertTrue(out.can_run_graph)
                    self.assertIsNone(fb.mamba_readonly_ssm_indices)
                    state.copy.assert_called_once()
                    state.copy_conv.assert_not_called()
                else:
                    self.assertFalse(out.can_run_graph)
                    self.assertIsNotNone(fb.mamba_readonly_ssm_indices)
                    state.copy_conv.assert_called_once()
                    state.copy.assert_not_called()


if __name__ == "__main__":
    unittest.main()

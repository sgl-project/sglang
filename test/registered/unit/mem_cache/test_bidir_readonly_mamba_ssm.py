"""CPU unit tests for read-only Mamba SSM borrow on prefill-only bidir question batches."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_mode import ForwardMode

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _req(
    *,
    src_slot=5,
    dst_slot=10,
    bidir_prefix_len=64,
    input_len=80,
    prefix_len=64,
    is_prefill_only=True,
    output_ids=(),
):
    return SimpleNamespace(
        bidir_prefix_len=bidir_prefix_len,
        origin_input_ids=list(range(input_len)),
        prefix_len=prefix_len,
        is_prefill_only=is_prefill_only,
        output_ids=list(output_ids),
        kv=SimpleNamespace(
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
    b = ScheduleBatch.__new__(ScheduleBatch)
    b.forward_mode = forward_mode
    b.has_bidir_reqs = has_bidir_reqs
    b.mamba_track_mask = track_mask
    b.mamba_prefill_track_mask_cpu = track_mask_cpu
    b.mamba_cow_src_indices = None
    b.mamba_cow_dst_indices = None
    b.mamba_readonly_ssm_indices = None
    b.mamba_clear_indices = None
    return b


class TestBidirReadonlyMambaSSM(CustomTestCase):
    def test_pure_cached_question_batch_enables_readonly_ssm(self):
        # Both no_buffer (track_mask=None) and extra_buffer (all-False track mask)
        # must enable read-only SSM borrow on pure cached-state question batches.
        for name, extra in (
            ("no_buffer", {}),
            (
                "extra_buffer_all_false",
                {
                    "track_mask": torch.zeros(4, dtype=torch.bool),
                    "track_mask_cpu": [False, False, False, False],
                },
            ),
        ):
            with self.subTest(name):
                reqs = [_req(src_slot=5, dst_slot=10 + i) for i in range(4)]
                b = _batch(**extra)
                b._collect_deferred_mamba_cow_and_clear(reqs)
                self.assertIsNotNone(b.mamba_readonly_ssm_indices)
                self.assertEqual(b.mamba_readonly_ssm_indices.tolist(), [5, 5, 5, 5])
                self.assertEqual(b.mamba_cow_dst_indices.tolist(), [10, 11, 12, 13])

    def test_hybrid_wrapper_exposes_method_and_keeps_verify_property(self):
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            HybridLinearAttnBackend,
        )

        sentinel_fb = object()
        seen = []
        wrapper = HybridLinearAttnBackend.__new__(HybridLinearAttnBackend)
        wrapper.full_attn_backend = SimpleNamespace(supports_ragged_verify_graph=True)
        wrapper.linear_attn_backend = SimpleNamespace(
            supports_ragged_verify_graph=False,
            supports_readonly_ssm_extend=lambda fb: seen.append(fb) or True,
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
            "generates_tokens": (_batch(), [_req(is_prefill_only=False)]),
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
                b._collect_deferred_mamba_cow_and_clear(reqs)
                self.assertIsNone(b.mamba_readonly_ssm_indices)


if __name__ == "__main__":
    unittest.main()

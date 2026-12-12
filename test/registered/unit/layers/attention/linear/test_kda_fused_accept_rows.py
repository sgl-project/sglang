"""KDA fused-accept keeps its scratch and accept lengths by request-table row.

The scratch and ``accept_lens_pool`` have one row per request-table row, on the
static and the unified pool alike, while mamba slot ids are sized separately and
can exceed them.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.environ import envs
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "mem_cache" / "kv"))
from test_declared_parts import _build  # noqa: E402

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

_HLA = "sglang.srt.layers.attention.hybrid_linear_attn_backend"
_DRAFT_TOKENS = 3
_REQUESTS = 3


def _static_pool():
    shape = Mamba2StateShape.create(
        tp_world_size=1,
        intermediate_size=64,
        n_groups=1,
        num_heads=4,
        head_dim=16,
        state_size=8,
        conv_kernel=4,
    )
    return HybridReqToTokenPool(
        size=_REQUESTS,
        mamba_size=16,
        mamba_spec_state_size=_REQUESTS,
        row_width=32,
        device="cpu",
        enable_memory_saver=False,
        cache_params=Mamba2CacheParams(shape=shape, layers=[0, 1]),
        mamba_layer_ids=[0, 1],
        enable_mamba_extra_buffer=False,
        speculative_num_draft_tokens=_DRAFT_TOKENS,
    )


class _FusedAcceptRound:
    """Three requests in rows 1..3 with slots past the scratch rows, plus an
    eager padded entry (row 0, slot 0)."""

    def __init__(self, state_pool, high_slots, req_size):
        self.state_pool = state_pool
        spec = state_pool.get_speculative_mamba2_params_all_layers()
        self.scratch_rows = spec.intermediate_ssm.shape[1]
        assert int(high_slots.min()) >= self.scratch_rows, (high_slots, spec)
        self.rows = torch.tensor([1, 2, 3, 0])
        self.slots = torch.cat([high_slots.to(torch.int64), torch.tensor([0])])
        self.query_start_loc = torch.arange(
            0, (len(self.rows) + 1) * _DRAFT_TOKENS, _DRAFT_TOKENS, dtype=torch.int32
        )
        kda = self.kda = object.__new__(KDAAttnBackend)
        kda.state_pool = state_pool
        kda.accept_lens_pool = torch.full((req_size + 1,), 7, dtype=torch.int32)
        self.hybrid = object.__new__(HybridLinearAttnBackend)
        self.hybrid.linear_attn_backend = kda

    def layer(self, layer_id):
        return self.state_pool.mamba2_layer_cache(layer_id)

    def stage_extend(self):
        for layer_id in (0, 1):
            cache = self.layer(layer_id)
            for slot in self.slots.tolist():
                cache.temporal[slot] = float(slot + 100 * layer_id)
            self.kda._stage_fused_accept(
                request_rows=self.rows,
                cache_indices=self.slots,
                ssm_states=cache.temporal,
                intermediate_ssm=cache.intermediate_ssm,
            )

    def verify_indices(self):
        self.kda.forward_metadata = ForwardMetadata(
            query_start_loc=self.query_start_loc,
            mamba_cache_indices=self.slots,
            request_rows=self.rows,
        )
        return self.kda._fused_accept_indices(
            cache_indices=self.slots,
            query_start_loc=self.query_start_loc,
            intermediate_state_cache=self.layer(0).intermediate_ssm,
            draft_token_num=_DRAFT_TOKENS,
        )

    def commit(self, last_correct_step_indices):
        with patch(f"{_HLA}.fused_conv_window_scatter_with_mask"):
            self.hybrid.update_mamba_state_after_mtp_verify(
                last_correct_step_indices=last_correct_step_indices,
                mamba_track_indices=None,
                mamba_steps_to_track=None,
                model=None,
                req_pool_indices=self.rows[:_REQUESTS],
            )


class TestKDAFusedAcceptRequestRows(CustomTestCase):
    def _check_round(self, state_pool, high_slots, req_size):
        r = _FusedAcceptRound(state_pool, high_slots, req_size)
        real_rows, real_slots = r.rows[:_REQUESTS], r.slots[:_REQUESTS]

        r.stage_extend()
        for layer_id in (0, 1):
            cache = r.layer(layer_id)
            self.assertTrue(
                torch.equal(
                    cache.intermediate_ssm[real_rows, 0],
                    cache.temporal[real_slots].to(cache.intermediate_ssm.dtype),
                )
            )
        self.assertEqual(r.kda.accept_lens_pool[real_rows].tolist(), [1, 1, 1])

        indices, nat = r.verify_indices()
        step = torch.arange(_DRAFT_TOKENS, dtype=torch.int32)
        expected = real_rows.to(torch.int32)[:, None] * _DRAFT_TOKENS + step
        self.assertTrue(torch.equal(indices[:_REQUESTS], expected))
        flat_rows = r.scratch_rows * r.layer(0).intermediate_ssm.shape[1]
        self.assertLess(int(indices.max()), flat_rows)
        self.assertTrue((indices[_REQUESTS] < 0).all(), "eager pad row is active")
        self.assertEqual(nat[:_REQUESTS].tolist(), [1, 1, 1])

        r.commit(torch.tensor([2, 0, 1]))
        _, nat = r.verify_indices()
        self.assertEqual(nat[:_REQUESTS].tolist(), [3, 1, 2])

    def test_static_pool_slots_past_scratch_rows(self):
        pool = _static_pool()
        slots = pool.mamba_allocator.alloc(16)
        self._check_round(pool.mamba_pool, slots[-_REQUESTS:], pool.size)

    def test_unified_pool_slots_past_scratch_rows(self):
        storage, _, _ = _build(state=True, gamma=_DRAFT_TOKENS)
        alloc = storage.allocator
        alloc.state.bind_routes(alloc.get_kvcache().layer_router)
        slots = alloc.state_slots.alloc(14)
        self._check_round(alloc.state.pool, slots[-_REQUESTS:], storage.requests.size)


class TestFusedAcceptGraphRows(CustomTestCase):
    def test_each_graph_run_rebuilds_the_verify_rows(self):
        """A build cached at warmup would leave the build out of the captured
        graph, and every replay would read the warmup's rows."""
        state_pool = _static_pool().mamba_pool
        r = _FusedAcceptRound(state_pool, torch.tensor([13, 14, 15]), _REQUESTS)
        static_rows = torch.zeros(len(r.rows), dtype=torch.int64)
        r.kda.forward_metadata = ForwardMetadata(
            query_start_loc=r.query_start_loc,
            mamba_cache_indices=r.slots,
            request_rows=static_rows,
        )

        def build():
            r.kda.init_forward_metadata_in_graph(None)
            return r.kda._fused_accept_indices(
                cache_indices=r.slots,
                query_start_loc=r.query_start_loc,
                intermediate_state_cache=r.layer(0).intermediate_ssm,
                draft_token_num=_DRAFT_TOKENS,
            )

        warmup, _ = build()
        self.assertTrue((warmup < 0).all())
        static_rows.copy_(r.rows)  # replay preparation refreshes the rows
        captured, _ = build()
        steps = r.layer(0).intermediate_ssm.shape[1]
        step = torch.arange(_DRAFT_TOKENS, dtype=torch.int32)
        expected = r.rows[:_REQUESTS, None].to(torch.int32) * steps + step
        self.assertTrue(torch.equal(captured[:_REQUESTS], expected))


class _FakeTritonKernel:
    def __init__(self, launches: list):
        self._launches = launches

    def __getitem__(self, grid):
        return lambda *a, **kw: self._launches.append(grid)


class TestKDAReplaySSMFoldSM103Dispatch(CustomTestCase):
    def _make_fold_args(self):
        return dict(
            checkpoint_state=torch.zeros((2, 4, 8, 128, 128), dtype=torch.float32),
            rawv_cache=torch.zeros((2, 3, 8, 6, 128), dtype=torch.bfloat16),
            rawk_cache=torch.zeros((2, 3, 4, 6, 128), dtype=torch.bfloat16),
            gk_cache=torch.zeros((2, 3, 8, 6, 128), dtype=torch.float32),
            beta_cache=torch.zeros((2, 3, 8, 6), dtype=torch.float32),
            ssm_state_indices=torch.tensor([1, 2], dtype=torch.int32),
            accept_lens=torch.tensor([4, 2], dtype=torch.int32),
            max_cache_len=6,
            num_k_heads=4,
            mamba_track_indices=torch.tensor([3, 0], dtype=torch.int32),
            mamba_steps_to_track=torch.tensor([2, -1], dtype=torch.int32),
            use_qk_l2norm_in_kernel=False,
            null_block_id=-1,
            ring_indices=torch.tensor([0, 1], dtype=torch.int32),
        )

    def test_dispatches_to_flashinfer_when_enabled_and_supported(self):
        from sglang.kernels.ops.attention.linear import (
            kda_replayssm_spec_decode as mod,
        )

        args = self._make_fold_args()
        captured_fi = {}
        triton_launches = []

        with (
            envs.SGLANG_OPT_KDA_FOLD_SM103.override(True),
            envs.SGLANG_OPT_KDA_FOLD_SM103_VARIANT.override(6),
            patch.object(mod, "kda_replayssm_fold_sm103_supported", return_value=True),
            patch.object(
                mod,
                "commit_kda_replayssm_fold_sm103",
                lambda **kw: captured_fi.update(kw),
            ),
            patch.object(
                mod,
                "kda_replayssm_exact_fold_kernel",
                _FakeTritonKernel(triton_launches),
            ),
        ):
            mod.commit_kda_replayssm_spec_all_layers(**args)

        self.assertEqual(triton_launches, [])
        self.assertIs(captured_fi["checkpoint_state"], args["checkpoint_state"])
        self.assertIs(captured_fi["track_state_indices"], args["mamba_track_indices"])
        self.assertIs(captured_fi["track_steps"], args["mamba_steps_to_track"])
        self.assertIs(captured_fi["ring_indices"], args["ring_indices"])
        self.assertEqual(captured_fi["max_cache_len"], 6)
        self.assertEqual(captured_fi["num_k_heads"], 4)
        self.assertEqual(captured_fi["null_block_id"], -1)
        self.assertFalse(captured_fi["use_qk_l2norm_in_kernel"])
        self.assertEqual(captured_fi["variant"], 6)

    def test_falls_back_to_triton_when_disabled_unavailable_or_unsupported(self):
        from sglang.kernels.ops.attention.linear import (
            kda_replayssm_spec_decode as mod,
        )

        args = self._make_fold_args()
        for label, enabled, has_fi, supported in (
            ("flag_disabled", False, True, True),
            ("flashinfer_unavailable", True, False, True),
            ("contract_unsupported", True, True, False),
        ):
            with self.subTest(case=label):
                triton_launches = []
                fi_calls = []
                fi_commit = (lambda **kw: fi_calls.append(kw)) if has_fi else None
                fi_supported = (lambda **kw: supported) if has_fi else None
                with (
                    envs.SGLANG_OPT_KDA_FOLD_SM103.override(enabled),
                    patch.object(mod, "commit_kda_replayssm_fold_sm103", fi_commit),
                    patch.object(
                        mod, "kda_replayssm_fold_sm103_supported", fi_supported
                    ),
                    patch.object(
                        mod,
                        "kda_replayssm_exact_fold_kernel",
                        _FakeTritonKernel(triton_launches),
                    ),
                ):
                    mod.commit_kda_replayssm_spec_all_layers(**args)

                self.assertEqual(fi_calls, [])
                self.assertEqual(len(triton_launches), 1)


if __name__ == "__main__":
    unittest.main()

"""FlashAttentionBackend helpers for a frozen-KV MTP draft, whose own pool has
no window sub-pool but whose window layers read the target's SWA sub-pool."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.layers.attention import flashattention_backend as fa_module
from sglang.srt.layers.attention import hybrid_attn_backend as hybrid_module
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=5, stage="base-b", runner_config="1-gpu-small-amd")


class _Space:
    def __init__(self, mapping):
        self.mapping = mapping

    def ids(self, x):
        return self.mapping[x]


def _pool(*, routes_window, mapping=None):
    return SimpleNamespace(
        layer_router=SimpleNamespace(routes_to=lambda kind: routes_window),
        full_to_swa_index_mapping=mapping,
    )


def _fa_kernels_stub(self, device_capability):
    self._get_fa_runtime_policy = None
    self._get_scheduler_metadata = None
    self._fa_kernels = {}


def _backend(*, runner_space, swa_pool, swa_space, own_pool):
    """Build the backend through its constructor. ``swa_pool`` set means a
    frozen-KV MTP draft whose window pool the shared resolver finds in the
    target; None means a plain runner that routes from its own pool."""
    draft = swa_pool is not None
    runner = MagicMock()
    runner.is_draft_worker = draft
    runner.spec_algorithm.is_frozen_kv_mtp = lambda: draft
    runner.token_to_kv_pool = own_pool
    runner.runner_ids = SimpleNamespace(
        space=lambda kind: runner_space,
        ids_in=lambda kind, x: x + 1000,
        is_translating=False,
    )
    runner.model_config.is_encoder_decoder = False
    runner.model_config.is_local_attention_model = False
    runner.model_config.head_dim = 128
    runner.model_config.hf_text_config = SimpleNamespace(num_attention_heads=8)
    runner.sliding_window_size = None
    runner.prefill_aware_swa = False
    runner.page_size = 1
    runner.kv_cache_dtype = torch.bfloat16
    runner.kv_cache_dtype_str = "auto"
    runner.req_to_token_pool.row_width = 64
    with ExitStack() as stack:
        for name in ("get_parallel", "get_spec", "get_exec", "get_schedule"):
            stack.enter_context(patch.object(fa_module, name, MagicMock()))
        stack.enter_context(patch.object(fa_module, "get_model", MagicMock()))
        stack.enter_context(patch.object(fa_module, "get_memory", MagicMock()))
        stack.enter_context(patch.object(fa_module, "current_device_index", lambda: 0))
        stack.enter_context(
            patch.object(fa_module, "get_device_capability", lambda idx: (9, 0))
        )
        stack.enter_context(
            patch.object(
                FlashAttentionBackend,
                "_init_flash_attention_functions",
                _fa_kernels_stub,
            )
        )
        stack.enter_context(
            patch.object(fa_module, "resolve_window_kv_pool", lambda r: swa_pool)
        )
        stack.enter_context(
            patch.object(
                fa_module, "resolve_window_id_space", lambda r, pool: swa_space
            )
        )
        return FlashAttentionBackend(runner)


class TestFrozenDraftSwaHelpers(CustomTestCase):
    def test_draft_translates_through_target_space(self):
        mapping = torch.tensor([0, 7, 8, 9])
        b = _backend(
            runner_space=None,
            swa_pool=_pool(routes_window=True, mapping=mapping),
            swa_space=_Space(mapping),
            own_pool=_pool(routes_window=False),
        )
        ids = torch.tensor([1, 3])
        self.assertTrue(torch.equal(b._swa_ids(ids), torch.tensor([7, 9])))

    def test_runner_with_window_space_keeps_its_own_path(self):
        b = _backend(
            runner_space=object(),
            swa_pool=None,
            swa_space=None,
            own_pool=_pool(routes_window=True),
        )
        self.assertTrue(
            torch.equal(b._swa_ids(torch.tensor([1])), torch.tensor([1001]))
        )

    def test_mapping_comes_from_resolved_pool_not_swapped_pool(self):
        mapping = torch.arange(4)
        b = _backend(
            runner_space=None,
            swa_pool=_pool(routes_window=True, mapping=mapping),
            swa_space=None,
            own_pool=_pool(routes_window=False),
        )
        self.assertIs(b._swa_full_to_swa_index_mapping(), mapping)

    def test_plain_runner_reads_its_own_pool_mapping(self):
        mapping = torch.arange(4)
        b = _backend(
            runner_space=object(),
            swa_pool=None,
            swa_space=None,
            own_pool=_pool(routes_window=True, mapping=mapping),
        )
        self.assertIs(b._swa_full_to_swa_index_mapping(), mapping)

    def test_no_window_write_space_gives_no_write_locations(self):
        b = _backend(
            runner_space=None,
            swa_pool=_pool(routes_window=True),
            swa_space=None,
            own_pool=_pool(routes_window=False),
        )
        self.assertIsNone(b._get_swa_write_locations(SimpleNamespace()))


class TestHybridBackendPoolSwap(CustomTestCase):
    def test_pool_swap_reaches_both_children_and_restores(self):
        draft_pool, target_pool = object(), object()
        prefill = SimpleNamespace(token_to_kv_pool=draft_pool, needs_cpu_seq_lens=False)
        decode = SimpleNamespace(token_to_kv_pool=draft_pool, needs_cpu_seq_lens=False)
        runner = SimpleNamespace(
            kv_cache_dtype=torch.bfloat16,
            token_to_kv_pool=draft_pool,
            req_to_token_pool=object(),
            runner_ids=object(),
        )
        with patch.object(
            hybrid_module,
            "get_spec",
            lambda: SimpleNamespace(speculative_attention_mode="decode"),
        ):
            h = HybridAttnBackend(runner, prefill, decode)

        h.token_to_kv_pool = target_pool
        self.assertIs(prefill.token_to_kv_pool, target_pool)
        self.assertIs(decode.token_to_kv_pool, target_pool)

        h.token_to_kv_pool = draft_pool
        self.assertIs(h.token_to_kv_pool, draft_pool)
        self.assertIs(decode.token_to_kv_pool, draft_pool)


if __name__ == "__main__":
    unittest.main()

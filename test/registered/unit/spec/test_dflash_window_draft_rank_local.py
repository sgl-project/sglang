"""A DFLASH MLA draft whose every layer attends a sliding window runs its attention
rank-local under DCP: execution width 1 and a backend DCP view of its own, over a
rank-local window ring next to a draft pool that keeps the DCP-sharded layout. Every
other model, and a server where the ring does not fit, keeps the server's DCP."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt import runtime_context
from sglang.srt.configs import model_config
from sglang.srt.configs.model_config import (
    dflash_draft_attends_rank_local,
    dflash_window_mla_draft_attends_locally,
    mla_attention_dcp_size,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention import trtllm_mla_backend
from sglang.srt.mem_cache.kv_cache_configurator import draft_loc_space_scale
from sglang.srt.speculative import dflash_draft_window_ring as window_ring
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _draft(**overrides):
    config = dict(
        architectures=["DFlash2DominoDraftModel"],
        dflash_config={"attention_mode": "mla", "block_size": 8},
        layer_types=["sliding_attention"] * 5,
        sliding_window=1024,
    )
    config.update(overrides)
    return SimpleNamespace(**config)


@contextlib.contextmanager
def _server(
    *,
    disaggregation_mode="null",
    draft_window_size=None,
    draft_backend="cutedsl_mla",
    unified_memory=False,
    megakernel=False,
    kv_ring=False,
):
    """``kv_ring``: SGLANG_ENABLE_DFLASH_DRAFT_KV_RING; None leaves it unset."""
    spec = SimpleNamespace(
        speculative_draft_window_size=draft_window_size,
        speculative_draft_attention_backend=draft_backend,
    )
    with (
        patch.object(model_config, "is_hip", return_value=False),
        patch.object(model_config, "is_npu", return_value=False),
        patch.object(runtime_context, "get_spec", return_value=spec),
        patch.object(
            runtime_context,
            "get_disagg",
            return_value=SimpleNamespace(disaggregation_mode=disaggregation_mode),
        ),
        patch.object(
            runtime_context,
            "get_memory",
            return_value=SimpleNamespace(enable_unified_memory=unified_memory),
        ),
        patch.object(
            model_config, "_nvidia_megakernel_enabled", return_value=megakernel
        ),
        (
            contextlib.nullcontext()
            if kv_ring is None
            else envs.SGLANG_ENABLE_DFLASH_DRAFT_KV_RING.override(kv_ring)
        ),
    ):
        yield


class TestDFlashWindowDraftRankLocal(CustomTestCase):
    def test_window_mla_draft_attends_locally_under_dcp(self):
        draft = _draft()
        with _server():
            self.assertTrue(dflash_window_mla_draft_attends_locally(draft, 8))
            self.assertTrue(dflash_draft_attends_rank_local(draft, 8))
            for is_nextn in (True, False):  # the draft's modules pass no is_nextn
                self.assertEqual(
                    mla_attention_dcp_size(draft, dcp_size=8, is_nextn=is_nextn), 1
                )

    def test_pool_keeps_the_dcp_layout(self):
        # The window ring serves the attention; the pool is not replicated.
        with _server():
            self.assertEqual(
                draft_loc_space_scale(
                    hf_config=_draft(), use_mla_backend=True, dcp_size=8
                ),
                1,
            )

    def test_without_dcp_nothing_changes(self):
        with _server():
            self.assertFalse(dflash_draft_attends_rank_local(_draft(), 1))
            self.assertEqual(
                mla_attention_dcp_size(_draft(), dcp_size=1, is_nextn=True), 1
            )

    def test_other_drafts_keep_dcp(self):
        cases = {
            "a full-attention layer": _draft(
                layer_types=["sliding_attention"] * 4 + ["full_attention"]
            ),
            "MHA attention": _draft(dflash_config={"attention_mode": "mha"}),
            "not a DFLASH config": SimpleNamespace(architectures=["X"]),
        }
        with _server():
            for why, config in cases.items():
                with self.subTest(why):
                    self.assertFalse(dflash_window_mla_draft_attends_locally(config, 8))
                    self.assertFalse(dflash_draft_attends_rank_local(config, 8))

    def test_servers_that_keep_the_dcp_draft_attention(self):
        cases = {
            "a PD prefill server": dict(disaggregation_mode="prefill"),
            "a compact draft window": dict(draft_window_size=2048),
            "another draft backend": dict(draft_backend="triton"),
            "unified memory": dict(unified_memory=True),
            # its DFlash runtime composes the round and does not write the ring
            "the megakernel": dict(megakernel=True),
        }
        for why, kwargs in cases.items():
            with self.subTest(why), _server(**kwargs):
                self.assertFalse(dflash_draft_attends_rank_local(_draft(), 8))
                self.assertEqual(
                    mla_attention_dcp_size(_draft(), dcp_size=8, is_nextn=False), 8
                )
                self.assertEqual(
                    draft_loc_space_scale(
                        hf_config=_draft(), use_mla_backend=True, dcp_size=8
                    ),
                    1,
                )
        with self.subTest("a PD decode server"), _server(disaggregation_mode="decode"):
            self.assertTrue(dflash_draft_attends_rank_local(_draft(), 8))

    def test_switches(self):
        with _server():
            with envs.SGLANG_OPT_DFLASH_DRAFT_WINDOW_RING.override(False):
                self.assertFalse(dflash_draft_attends_rank_local(_draft(), 8))
            # The DCP-sharded draft KV ring keeps the DCP draft attention.
            with envs.SGLANG_ENABLE_DFLASH_DRAFT_KV_RING.override(True):
                self.assertFalse(dflash_draft_attends_rank_local(_draft(), 8))
        # The KV ring is on by default, so by default it is the one that runs.
        with _server(kv_ring=None):
            self.assertFalse(dflash_draft_attends_rank_local(_draft(), 8))

    def test_rocm_keeps_its_rank_sharded_window_verify(self):
        with _server(), patch.object(model_config, "is_hip", return_value=True):
            self.assertFalse(dflash_window_mla_draft_attends_locally(_draft(), 8))
            self.assertFalse(dflash_draft_attends_rank_local(_draft(), 8))


class TestRunnerDcpView(CustomTestCase):
    def _runner(self, hf_config, is_draft=True):
        return SimpleNamespace(
            is_draft_worker=is_draft,
            model_config=SimpleNamespace(hf_config=hf_config),
        )

    def _parallel(self, dcp):
        return SimpleNamespace(
            dcp_enabled=dcp > 1,
            dcp_size=dcp,
            dcp_rank=3 if dcp > 1 else 0,
            attn_dcp_size=dcp,
            attn_dcp_rank=3 if dcp > 1 else 0,
        )

    def test_window_draft_runner_sees_rank_local_dcp(self):
        parallel = self._parallel(8)
        with (
            _server(),
            patch.object(trtllm_mla_backend, "get_parallel", return_value=parallel),
        ):
            view = trtllm_mla_backend.runner_dcp(self._runner(_draft()))
            self.assertFalse(view.dcp_enabled)
            self.assertEqual(
                (view.dcp_size, view.dcp_rank, view.attn_dcp_size, view.attn_dcp_rank),
                (1, 0, 1, 0),
            )
            # the target, and a draft that shards, keep the server's view
            self.assertIs(
                trtllm_mla_backend.runner_dcp(self._runner(_draft(), is_draft=False)),
                parallel,
            )
            sharded = _draft(layer_types=["full_attention"] * 5)
            self.assertIs(
                trtllm_mla_backend.runner_dcp(self._runner(sharded)), parallel
            )
        with (
            _server(disaggregation_mode="prefill"),
            patch.object(trtllm_mla_backend, "get_parallel", return_value=parallel),
        ):
            self.assertIs(
                trtllm_mla_backend.runner_dcp(self._runner(_draft())), parallel
            )

    def test_backend_reads_the_servers_view_unless_rank_local(self):
        # A backend built without __init__ (or for any other runner) keeps
        # reading the live server view, as before.
        parallel = self._parallel(8)
        with patch.object(trtllm_mla_backend, "get_parallel", return_value=parallel):
            backend = object.__new__(trtllm_mla_backend.TRTLLMMLABackend)
            self.assertIs(backend._dcp, parallel)
            backend._local_dcp = trtllm_mla_backend._RankLocalDcp()
            self.assertFalse(backend._dcp.dcp_enabled)
            self.assertEqual(backend._dcp.attn_dcp_size, 1)

    def test_no_dcp_is_the_servers_view(self):
        parallel = self._parallel(1)
        with patch.object(trtllm_mla_backend, "get_parallel", return_value=parallel):
            self.assertIs(
                trtllm_mla_backend.runner_dcp(self._runner(_draft())), parallel
            )


class _FakePool:
    """The attributes the window ring reads off a draft MLA pool."""

    def __init__(
        self,
        size,
        page_size,
        dtype,
        kv_lora_rank,
        qk_rope_head_dim,
        layer_num,
        device,
        enable_memory_saver=False,
        start_layer=None,
        end_layer=None,
        dcp_replicated=False,
    ):
        self.size = size
        self.page_size = page_size
        self.dtype = dtype
        self.store_dtype = torch.uint8
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.kv_cache_dim = kv_lora_rank + qk_rope_head_dim
        self.layer_num = layer_num
        self.start_layer = start_layer or 0
        self.end_layer = end_layer
        self.dcp_replicated = dcp_replicated
        self.dsa_kv_cache_store_fp8 = False
        self.kv_buffer = [
            torch.zeros((size + page_size, 1, self.kv_cache_dim), dtype=torch.uint8)
            for _ in range(layer_num)
        ]

    def maybe_get_custom_mem_pool(self):
        return None

    def get_kv_size_bytes(self):
        return sum(b.nbytes for b in self.kv_buffer)


class TestWindowRingSizing(CustomTestCase):
    def test_rows_hold_the_window_and_a_block_on_every_rank(self):
        # Kimi-K3.1-Dflash2-Preview-v2: window 1024 (window_left 1023).
        self.assertEqual(
            window_ring.draft_window_ring_rows_per_req(window_left=1023, block_size=6),
            1024 + 6 + 1,
        )

    def _ring(self, req_rows=5):
        source = _FakePool(64 * 4, 64, torch.float8_e4m3fn, 16, 8, 2, "cpu")
        with patch("sglang.srt.mem_cache.memory_pool.MLATokenToKVPool", _FakePool):
            ring = window_ring.DFlashDraftWindowRing(
                source_pool=source,
                req_to_token=torch.zeros((req_rows, 128), dtype=torch.int32),
                req_to_token_rows=req_rows,
                window_left=15,
                block_size=4,
                page_size=64,
                dcp_size=8,
                dcp_rank=0,
                dcp_group=None,
                device=torch.device("cpu"),
            )
        return ring

    def test_ring_pool_is_replicated_and_small(self):
        ring = self._ring()
        self.assertTrue(ring.pool.dcp_replicated)
        self.assertEqual(ring.rows_per_req, 15 + 1 + 4 + 1)
        self.assertEqual(ring.rows, 128)  # 1 + 5 * 21 rows, whole pages
        self.assertEqual(ring.top_k, 4)

    def test_fills_each_allocation_once(self):
        ring = self._ring()
        filled = []
        ring.fill = lambda req, lens: filled.append((req.tolist(), lens.tolist()))
        generation = torch.tensor([0, 1, 1, 1, 0], dtype=torch.int64)
        reqs = [SimpleNamespace(kv=SimpleNamespace(req_pool_idx=i)) for i in (1, 3)]
        joins = []
        req_idx = torch.tensor([1, 3])
        lens = torch.tensor([40, 7])
        self.assertEqual(
            ring.fill_new_requests(
                reqs, req_idx, lens, generation, before_fill=lambda: joins.append(1)
            ),
            2,
        )
        self.assertEqual(filled, [([1, 3], [40, 7])])
        # The same allocations: nothing to fill, no join.
        self.assertEqual(ring.fill_new_requests(reqs, req_idx, lens, generation), 0)
        # Slot 3 is reallocated, slot 2 joins: only those two fill.
        generation[3] += 1
        reqs.append(SimpleNamespace(kv=SimpleNamespace(req_pool_idx=2)))
        self.assertEqual(
            ring.fill_new_requests(
                reqs,
                torch.tensor([1, 3, 2]),
                torch.tensor([41, 9, 300]),
                generation,
                before_fill=lambda: joins.append(1),
            ),
            2,
        )
        self.assertEqual(filled[-1], ([3, 2], [9, 300]))
        self.assertEqual(len(joins), 2)
        # A streaming session's later turn prefills into its held row 1 with the
        # same generation; its new positions reach only the pool, so it refills.
        ring.mark_unfilled([reqs[0]])
        self.assertEqual(
            ring.fill_new_requests(
                reqs, torch.tensor([1, 3, 2]), torch.tensor([341, 9, 300]), generation
            ),
            1,
        )
        self.assertEqual(filled[-1], ([1], [341]))


if __name__ == "__main__":
    unittest.main()

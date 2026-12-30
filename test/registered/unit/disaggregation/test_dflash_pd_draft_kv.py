"""DFLASH draft KV must be indexed by the same pages its PD transfer uses."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation import decode, prefill
from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.utils import TransferBackend
from sglang.srt.environ import envs
from sglang.srt.mem_cache.kv_cache_configurator import pool_sizing, sizing_helpers
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.tree_cache_builder import _bind_window_retention
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _topology(mode, backend="mori"):
    return published_topology(
        speculative_algorithm="DFLASH",
        speculative_num_draft_tokens=8,
        speculative_draft_window_size=2048,
        disaggregation_mode=mode,
        disaggregation_transfer_backend=backend,
        disaggregation_decode_extra_slots=3,
        page_size=128,
    )


def _uses_swa():
    kvc = SimpleNamespace(
        is_draft_worker=False,
        spec_algorithm=SpeculativeAlgorithm.DFLASH,
        is_hybrid_swa=True,
        sliding_window_size=2047,
        layer_info=SimpleNamespace(full_attention_layer_ids=[0]),
        model_config=SimpleNamespace(hf_config={}),
    )
    return pool_sizing.dflash_draft_kv_follows_target_swa(kvc)


def _registered_args(mode, server_args, follows_swa):
    # Run each queue's real registration with distinct stand-ins for the three
    # device buffers. Stop at the transport boundary before opening any sockets.
    target = SimpleNamespace(
        start_layer=0,
        head_num=1,
        page_size=128,
        full_kv_pool=object(),
        swa_kv_pool=object(),
        layer_router=SimpleNamespace(
            wrapped_view=lambda: None,
            sub_pool=lambda kind: "swa",
            view=lambda kind: None,
        ),
        get_contiguous_buf_infos=lambda: ([11], [4096], [128]),
        get_state_buf_infos=lambda: ([22], [4096], [128]),
    )
    draft = SimpleNamespace(
        follows_target_swa_ids=follows_swa,
        rows_are_dcp_collapsed=False,
        layer_router=SimpleNamespace(wrapped_view=lambda: None),
        get_contiguous_buf_infos=lambda: ([33], [4096], [128]),
    )
    allocator = SimpleNamespace(
        storage=None,
        state=None,
        page_size=128,
        get_kvcache=lambda: target,
        window_pool_names=lambda: ("swa",),
        target_window_pool=lambda: "swa",
    )
    _bind_window_retention(None, allocator, 2047, None)
    storage = kv_storage_of(None, allocator)
    model = SimpleNamespace(
        hf_text_config=None,
        hf_config={},
        num_hidden_layers=2,
        full_attention_layer_ids=[0],
        swa_attention_layer_ids=[1],
        get_total_num_kv_heads=lambda: 1,
    )
    runner = SimpleNamespace(
        model_config=model, watermark=None, kv_cache_dtype_str="bf16"
    )
    scheduler = SimpleNamespace(
        server_args=server_args,
        model_config=model,
        spec_algorithm=SpeculativeAlgorithm.DFLASH,
        rust_server=None,
        tp_worker=SimpleNamespace(model_runner=runner),
        draft_worker=SimpleNamespace(draft_model_runner=runner),
        enable_hisparse=False,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=allocator,
    )
    queue = SimpleNamespace(
        tp_rank=0,
        pp_rank=0,
        scheduler=scheduler,
        token_to_kv_pool=target,
        draft_token_to_kv_pool=draft,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=allocator,
        metadata_buffers=SimpleNamespace(get_buf_infos=lambda: ([], [], [])),
        transfer_backend=TransferBackend.MORI,
        is_mla_backend=False,
        enable_staging=False,
        draft_kv_ring=None,
        corrector_context=None,
        corrector_on_wire=False,
    )
    module, cls = (
        (prefill, prefill.PrefillBootstrapQueue)
        if mode == "prefill"
        else (decode, decode.DecodePreallocQueue)
    )
    with patch.object(
        module, "get_kv_class", side_effect=[KVArgs, lambda args, *rest: args]
    ):
        return cls._init_kv_manager(queue), storage


class TestDFlashPDDraftKV(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(sizing_helpers, "_is_hip", True))
        self.enterContext(envs.SGLANG_ROCM_ENABLE_DFLASH_SWA_DRAFT_KV.override(True))

    def test_pd_registers_the_draft_once_on_the_right_pages(self):
        """Full page indices can exceed the compact draft pool's capacity."""
        for mode in ("prefill", "decode"):
            for enabled in (False, True):
                with (
                    self.subTest(mode=mode, enabled=enabled),
                    _topology(mode) as server_args,
                    envs.SGLANG_ROCM_DFLASH_PD_WINDOW_DRAFT_KV.override(enabled),
                ):
                    follows_swa = _uses_swa()
                    self.assertEqual(follows_swa, enabled)
                    args, storage = _registered_args(mode, server_args, follows_swa)
                    self.assertEqual(args.kv_data_ptrs, [11] if enabled else [11, 33])
                    self.assertEqual(args.num_draft_entries, 0 if enabled else 1)
                    self.assertEqual(
                        args.state_types, [StateType.SWA] * (2 if enabled else 1)
                    )
                    self.assertEqual(
                        args.state_data_ptrs, [[22], [33]] if enabled else [[22]]
                    )
                    self.assertEqual(
                        args.state_window_tails, [2048, 2048] if enabled else [None]
                    )
                    # At this page boundary, omitting one draft token loses a whole page.
                    tails = storage.window_tails(4095, keep_insert_boundary=False)
                    self.assertEqual(tails["swa"], 2175 if enabled else 2047)

    def test_window_draft_requires_mori_only_under_pd(self):
        with envs.SGLANG_ROCM_DFLASH_PD_WINDOW_DRAFT_KV.override(True):
            with (
                _topology("prefill", "mooncake"),
                self.assertRaisesRegex(NotImplementedError, "mori"),
            ):
                _uses_swa()
            with _topology("null", "mooncake"):
                self.assertTrue(_uses_swa())

    def test_decode_sizes_live_and_preallocated_requests_for_the_draft_window(self):
        with _topology("decode"):
            caps = []
            for enabled in (False, True):
                with envs.SGLANG_ROCM_DFLASH_PD_WINDOW_DRAFT_KV.override(enabled):
                    caps.append(
                        pool_sizing.compute_swa_request_cap(
                            page_size=128,
                            window=2047,
                            attn_dp_size=1,
                            max_running_requests=4,
                        )
                    )
            self.assertEqual(caps[1] - caps[0], 4 + 3)


if __name__ == "__main__":
    unittest.main()

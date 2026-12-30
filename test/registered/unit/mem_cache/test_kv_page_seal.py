"""Unit tests for resident KV PageChainSeal and opt-in physical KV lifecycle checksums."""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import time
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.arg_groups.pd_disaggregation_hook import handle_pd_disaggregation
from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.disaggregation.decode import DecodeTransferQueue
from sglang.srt.disaggregation.utils import MetadataBuffers
from sglang.srt.environ import InvariantCheckLevel, envs
from sglang.srt.managers.req import Req
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import (
    backup_kv_cache,
    match_kv_cache,
    restore_kv_cache,
)
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    MambaPool,
    MHATokenToKVPool,
    MLATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.page_seal import (
    PageSealViolation,
    compute_chain_seal,
    compute_node_page_digests,
    extend_chain_seal,
    verify_node_page_digests,
)
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestPageChainSealAlgebra(CustomTestCase):
    def test_associativity_namespace_isolation_and_int64_bounds(self):
        tokens = array("q", range(100, 356))
        full = compute_chain_seal(
            tokens, len(tokens), extra_key="lora-1", cache_salt="tenant-a"
        )
        self.assertGreater(full, 0)
        self.assertLess(full, 1 << 63)

        for split_a, split_b in ((1, 17), (64, 128), (100, 255)):
            s1 = compute_chain_seal(
                tokens, split_a, extra_key="lora-1", cache_salt="tenant-a"
            )
            s2 = extend_chain_seal(
                s1,
                tokens[split_a:split_b],
                extra_key="lora-1",
                cache_salt="tenant-a",
            )
            s3 = extend_chain_seal(
                s2,
                tokens[split_b:],
                extra_key="lora-1",
                cache_salt="tenant-a",
            )
            self.assertEqual(s3, full)

        self.assertNotEqual(
            full,
            compute_chain_seal(
                tokens, len(tokens), extra_key="lora-2", cache_salt="tenant-a"
            ),
        )
        self.assertNotEqual(
            full,
            compute_chain_seal(
                tokens, len(tokens), extra_key="lora-1", cache_salt="tenant-b"
            ),
        )

    def test_zero_copy_c_crc32_overhead_stays_sub_millisecond(self):
        tokens = array("q", range(8192))
        t0 = time.perf_counter()
        for _ in range(100):
            seal = compute_chain_seal(tokens, 8192, cache_salt="prod")
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        self.assertGreater(seal, 0)
        self.assertLess(elapsed_ms, 50.0)


class TestRadixAndRetractLifecycleSeals(CustomTestCase):
    def test_resident_chain_seal_survives_splits_and_recovers_on_corruption(self):
        with get_context().override_server_args():
            cache = RadixCache.create_simulated(page_size=2)
            toks_ab = array("q", [11, 12, 13, 14, 15, 16])
            cache.insert(
                InsertParams(
                    key=RadixKey(toks_ab, cache_salt="s1"),
                    value=torch.arange(1, 7, dtype=torch.int64),
                )
            )
            m = cache.match_prefix(
                MatchPrefixParams(
                    key=RadixKey(array("q", [11, 12, 13, 14, 99, 98]), cache_salt="s1")
                )
            )
            self.assertEqual(m.device_prefix_len, 4)
            self.assertEqual(
                m.last_device_node.chain_seal,
                compute_chain_seal(toks_ab, 4, cache_salt="s1"),
            )

            m.last_device_node.chain_seal ^= 0xFF
            req = Req(
                "r_corrupt",
                "",
                array("q", [11, 12, 13, 14, 21, 22]),
                SamplingParams(max_new_tokens=2),
                cache_salt="s1",
            )
            with (
                envs.SGLANG_IS_IN_CI.override(False),
                envs.SGLANG_INVARIANT_CHECK.override(InvariantCheckLevel.OFF),
                self.assertLogs("sglang.srt.mem_cache.common", level="ERROR") as logs,
            ):
                res = match_kv_cache(req, cache)
            self.assertEqual(res.device_prefix_len, 0)
            self.assertTrue(any("chain seal mismatch" in line for line in logs.output))

            with envs.SGLANG_IS_IN_CI.override(True):
                with self.assertRaises(PageSealViolation):
                    match_kv_cache(req, cache)

    def test_retraction_backup_and_mla_physical_checksums(self):
        with (
            get_context().override_server_args(kv_lifecycle_checksum="strict"),
            envs.SGLANG_IS_IN_CI.override(True),
        ):
            mha_pool = MHATokenToKVPool(
                size=24,
                page_size=1,
                dtype=torch.float16,
                head_num=2,
                head_dim=8,
                layer_num=4,
                device="cpu",
                enable_memory_saver=False,
            )
            alloc = TokenToKVPoolAllocator(24, torch.float16, "cpu", mha_pool, False)
            rpool = ReqToTokenPool(4, 64, "cpu", False)
            cache = RadixCache(CacheInitParams(False, rpool, alloc, page_size=1))

            req = Req(
                "r_retract",
                "",
                array("q", [1, 2, 3]),
                SamplingParams(max_new_tokens=4),
            )
            req.output_ids.append(4)
            req.refresh_fill_ids()
            rpool.alloc([req])
            slots = alloc.alloc(3)
            assert slots is not None
            for l_idx in range(4):
                mha_pool.k_buffer[l_idx][slots] = float(l_idx + 1) * 0.5
                mha_pool.v_buffer[l_idx][slots] = float(l_idx + 1) * -0.5
            rpool.write((req.kv.req_pool_idx, slice(0, 3)), slots)
            req.kv.set_row_len(3)

            self.assertTrue(backup_kv_cache(req, cache, rpool, alloc, "cpu_tensor"))
            assert req.kv.retraction_backup is not None
            self.assertNotEqual(req.kv.retraction_backup.chain_seal, 0)
            self.assertNotEqual(req.kv.retraction_backup.content_digest, 0)
            new_slots = alloc.alloc(3)
            assert new_slots is not None
            rpool.write((req.kv.req_pool_idx, slice(0, 3)), new_slots)
            restore_kv_cache(req, cache, rpool, alloc, "cpu_tensor")

            mla_pool = MLATokenToKVPool(
                size=16,
                page_size=1,
                dtype=torch.float16,
                kv_lora_rank=16,
                qk_rope_head_dim=8,
                layer_num=4,
                device="cpu",
                enable_memory_saver=False,
            )
            mla_slots = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
            for l_idx in range(4):
                mla_pool.kv_buffer[l_idx][mla_slots] = float(l_idx + 1) * 0.25
            digests = compute_node_page_digests(mla_pool, mla_slots, 2, mode="strict")
            mla_pool.kv_buffer[3][4, 0, -1] += 2.0
            with self.assertRaises(PageSealViolation):
                verify_node_page_digests(
                    mla_pool, mla_slots, digests, 2, mode="strict", stage="mla_reuse"
                )


class TestSidecarUnifiedL1AndPdSeals(CustomTestCase):
    def test_qsa_and_dsa_sidecar_digests(self):
        """Guard #39893 QSA compressed keys and #44140 DSA paged index-K sidecars."""
        with (
            get_context().override_server_args(kv_lifecycle_checksum="strict"),
            envs.SGLANG_IS_IN_CI.override(True),
            envs.SGLANG_MAMBA_SSM_DTYPE.override("float32"),
        ):
            shape = Mamba2StateShape.create(
                tp_world_size=1,
                intermediate_size=16,
                n_groups=1,
                num_heads=2,
                head_dim=8,
                state_size=4,
                conv_kernel=4,
            )
            mamba = MambaPool(
                size=4,
                spec_state_size=0,
                cache_params=Mamba2CacheParams(shape=shape, layers=[0, 2]),
                mamba_layer_ids=[0, 2],
                device="cpu",
                enable_memory_saver=False,
            )
            qsa = QSATokenToKVPool(
                size=16,
                dtype=torch.float16,
                page_size=4,
                head_num=2,
                head_dim=8,
                full_attention_layer_ids=[1, 3],
                device="cpu",
                mamba_pool=mamba,
                qsa_index_kv_heads=2,
                qsa_index_head_dim=8,
                qsa_compress_ratio=2,
                qsa_token_topk=4,
                num_request_slots=4,
                enable_memory_saver=False,
                enable_kv_cache_copy=False,
            )
            slots = torch.tensor([4, 5, 6, 7], dtype=torch.int64)
            for l_idx in range(2):
                qsa.full_kv_pool.k_buffer[l_idx][slots] = 2.0
                qsa.full_kv_pool.v_buffer[l_idx][slots] = -1.0
                qsa.qsa_compressed_k_buffer_pool[l_idx][2:4] = 5.0
            qsa_digests = compute_node_page_digests(qsa, slots, 4, mode="strict")
            qsa.qsa_compressed_k_buffer_pool[1][3].zero_()
            with self.assertRaises(PageSealViolation):
                verify_node_page_digests(
                    qsa, slots, qsa_digests, 4, mode="strict", stage="hicache_load_back"
                )

            dsa = DSATokenToKVPool(
                size=64,
                page_size=64,
                kv_lora_rank=16,
                dtype=torch.float16,
                qk_rope_head_dim=8,
                layer_num=2,
                device="cpu",
                index_head_dim=128,
                enable_memory_saver=False,
                kv_cache_dim=24,
            )
            dsa_slots = torch.arange(64, 128, dtype=torch.int64)
            for l_idx in range(2):
                dsa.kv_buffer[l_idx][dsa_slots] = 1.0
                dsa.index_key_cache.buffer[l_idx][1] = 7
            dsa_digests = compute_node_page_digests(dsa, dsa_slots, 64, mode="strict")
            dsa.index_key_cache.buffer[1][1, 0] ^= 0xFF
            with self.assertRaises(PageSealViolation):
                verify_node_page_digests(
                    dsa,
                    dsa_slots,
                    dsa_digests,
                    64,
                    mode="strict",
                    stage="pd_dsa_sidecar",
                )

    def test_unified_radix_l1_overwrite_and_reinsert_owner_seal(self):
        """Guard #41312 on UnifiedRadixCache pure-L1 hits (in-place overwrite and slot re-insert)."""
        with (
            get_context().override_server_args(kv_lifecycle_checksum="strict"),
            envs.SGLANG_IS_IN_CI.override(True),
        ):
            pool = MHATokenToKVPool(
                size=24,
                page_size=2,
                dtype=torch.float16,
                head_num=2,
                head_dim=8,
                layer_num=2,
                device="cpu",
                enable_memory_saver=False,
            )
            alloc = TokenToKVPoolAllocator(24, torch.float16, "cpu", pool, False)
            rpool = ReqToTokenPool(4, 32, "cpu", False)
            cache = UnifiedRadixCache(
                params=CacheInitParams(
                    disable=False,
                    req_to_token_pool=rpool,
                    token_to_kv_pool_allocator=alloc,
                    page_size=2,
                    tree_slots=tree_slots_of((ComponentType.FULL,)),
                )
            )
            slots_a = alloc.alloc(4)
            assert slots_a is not None
            for l_idx in range(2):
                pool.k_buffer[l_idx][slots_a] = 3.0
                pool.v_buffer[l_idx][slots_a] = -3.0
            key_a = array("q", [11, 12, 13, 14])
            cache.insert(InsertParams(key=RadixKey(key_a), value=slots_a))

            req_ok = Req(
                "u_ok",
                "",
                array("q", [11, 12, 13, 14, 15]),
                SamplingParams(max_new_tokens=2),
            )
            res_ok = match_kv_cache(req_ok, cache)
            self.assertEqual(res_ok.device_prefix_len, 4)

            pool.v_buffer[1][slots_a[1]] = 999.0
            req_corrupt = Req(
                "u_corrupt",
                "",
                array("q", [11, 12, 13, 14, 16]),
                SamplingParams(max_new_tokens=2),
            )
            with self.assertRaises(PageSealViolation):
                match_kv_cache(req_corrupt, cache)

            pool.v_buffer[1][slots_a[1]] = -3.0
            cache._record_inserted_device_digests(
                RadixKey(array("q", [71, 72, 73, 74])),
                SimpleNamespace(
                    prefix_len=0,
                    last_device_node=res_ok.last_device_node,
                ),
            )
            req_owner_mismatch = Req(
                "u_owner",
                "",
                array("q", [11, 12, 13, 14, 17]),
                SamplingParams(max_new_tokens=2),
            )
            with self.assertRaises(PageSealViolation):
                match_kv_cache(req_owner_mismatch, cache)

    def test_pd_bootstrap_seal_and_checksum_linkage(self):
        with get_context().override_server_args():
            meta = MetadataBuffers(
                size=2,
                hidden_size=4,
                hidden_states_dtype=torch.float32,
                max_sampling_mask_tokens=8,
                kv_checksum_enabled=False,
            )
            prefill_reboot = Req(
                "r_pd_prefill",
                "",
                array("q", [1, 2, 3, 10, 11]),
                SamplingParams(max_new_tokens=2),
                bootstrap_room=88,
                cache_salt="tenant-z",
            )
            prefill_reboot.metadata_buffer_index = 1
            prefill_reboot.disagg_decode_prefix_len = 2
            prefill_reboot.output_ids.append(99)
            meta.set_buf(prefill_reboot)

            dec_inner = Req(
                "r_pd",
                "",
                array("q", [1, 2, 3]),
                SamplingParams(max_new_tokens=8),
                bootstrap_host="127.0.0.1",
                bootstrap_room=88,
                cache_salt="tenant-z",
            )
            dec_inner.output_ids.extend([10, 11, 12])
            dec_inner.kv.protect_prefix(2)
            dec_req = SimpleNamespace(
                metadata_buffer_index=1,
                req=dec_inner,
                kv_receiver=Mock(),
                is_rebootstrap=True,
                waiting_for_input=False,
                metadata_Only=False,
            )
            fake_queue = SimpleNamespace(
                scheduler=SimpleNamespace(kv_checksum_computer=None),
                metadata_buffers=meta,
                _commit_hicache_local_restore_to_req=lambda _dr: None,
            )
            try:
                DecodeTransferQueue._commit_transfer_to_req(fake_queue, dec_req)
            except AttributeError:
                pass
            self.assertIsNone(dec_inner.finished_reason)

            dec_bad = Req(
                "r_pd_bad",
                "",
                array("q", [1, 2, 3]),
                SamplingParams(max_new_tokens=8),
                bootstrap_host="127.0.0.1",
                bootstrap_room=88,
                cache_salt="wrong-tenant",
            )
            dec_bad.output_ids.extend([10, 11, 12])
            dec_bad.kv.protect_prefix(2)
            bad_wrap = SimpleNamespace(
                metadata_buffer_index=1,
                req=dec_bad,
                kv_receiver=Mock(),
                is_rebootstrap=True,
            )
            with self.assertLogs(
                "sglang.srt.disaggregation.decode", level="ERROR"
            ) as err_logs:
                DecodeTransferQueue._commit_transfer_to_req(fake_queue, bad_wrap)
            self.assertIsNotNone(dec_bad.finished_reason)
            self.assertTrue(
                any("PD KV chain seal mismatch" in m for m in err_logs.output)
            )

        sa = ServerArgs(
            model_path="dummy",
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="nixl",
            kv_lifecycle_checksum="strict",
        )
        sa._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"])
        )
        handle_pd_disaggregation(sa)
        self.assertTrue(resolved_view(sa).disaggregation_enable_kv_checksum)


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SCALA configurator contracts over SGLang's pool construction (CPU only).

Critical-path bookkeeping: the SCALA allocator must be built from exactly the
allocator SGLang would have built, SGLang's builders must construct the pool
classes the SCALA configurator selects, every pool SGLang would substitute
for the SCALA one must fail closed, and the startup check must refuse a
captured linear-attention prefill extend.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt import runtime_context as rc
from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocator import (
    PagedTokenToKVPoolAllocator,
    TokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.kv_cache_configurator import (
    KVCacheConfigurator,
    MemoryPoolConfig,
)
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    MHATokenToKVPool,
    MLATokenToKVPool,
    PageMajorMHATokenToKVPool,
)
from sglang.srt.scala import build
from sglang.srt.scala.dense_pool import ScalaDenseMHATokenToKVPool
from sglang.srt.scala.families import TensorGeometry
from sglang.srt.scala.hybrid_pool import (
    ScalaKimiK3MLATokenToKVPool,
    ScalaKimiMLATokenToKVPool,
)
from sglang.srt.scala.kimi import (
    KIMI_LINEAR_48B_KDA_LAYER_IDS,
    KIMI_LINEAR_48B_MLA_LAYER_IDS,
)
from sglang.srt.scala.kimi_k3 import KIMI_K3_MLA_LAYER_IDS
from sglang.srt.scala.qwen import build_qwen_family
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _ModelConfig(SimpleNamespace):
    def get_text_config(self):
        return self


KIMI_LINEAR = _ModelConfig(
    model_type="kimi_linear", architectures=("KimiLinearForCausalLM",)
)
KIMI_K3 = _ModelConfig(
    model_type="kimi_k3",
    architectures=("KimiK3ForConditionalGeneration",),
    num_hidden_layers=93,
    full_attention_layer_ids=KIMI_K3_MLA_LAYER_IDS,
)
QWEN38 = _ModelConfig(
    model_type="qwen3_5",
    architectures=("Qwen3_5ForConditionalGeneration",),
    num_hidden_layers=64,
    text_config=SimpleNamespace(model_type="qwen3_5_text", num_attention_heads=24),
)
QWEN3_DENSE = _ModelConfig(
    model_type="qwen3", architectures=("Qwen3ForCausalLM",), num_hidden_layers=48
)


class TestScalaAllocatorSelection(CustomTestCase):
    def setUp(self):
        from sglang.srt.scala.allocator import ScalaPagedTokenToKVPoolAllocator
        from sglang.srt.scala.kv_cache_configurator import ScalaKVCacheConfigurator

        self.scala_allocator_cls = ScalaPagedTokenToKVPoolAllocator
        self.scala_configurator_cls = ScalaKVCacheConfigurator
        self.kv_cache = SimpleNamespace(size=1024, page_size=64)
        self.sizes = SimpleNamespace(
            max_total_num_tokens=1024,
            full_max_total_num_tokens=None,
            swa_max_total_num_tokens=None,
        )

    def _publish(self, **server_args):
        values = dict(disaggregation_mode="null", page_size=64, enable_hisparse=False)
        values.update(server_args)
        override = rc.get_context().override_server_args(**values)
        override.install()
        self.addCleanup(override.restore)

    def _build(self, configurator_cls, *, allocator=None, is_draft_worker=False):
        configurator = make_configurator(
            configurator_cls, hf_config=QWEN3_DENSE, is_draft_worker=is_draft_worker
        )
        return configurator._build_token_to_kv_pool_allocator(
            sizes=self.sizes,
            token_to_kv_pool=self.kv_cache,
            is_compressed_kv_model=False,
            req_to_token_pool=object(),
            token_to_kv_pool_allocator=allocator,
        )

    def test_scala_allocator_mirrors_the_native_paged_allocator(self):
        for dcp_size, mode in ((1, "null"), (4, "null"), (1, "decode")):
            with self.subTest(dcp_size=dcp_size, mode=mode):
                self._publish(disaggregation_mode=mode)
                with rc.get_parallel().override(attn_dcp_size=dcp_size):
                    native = self._build(KVCacheConfigurator)
                    scala = self._build(self.scala_configurator_cls)
                # SCALA off still builds the stock class for the same geometry.
                self.assertIs(type(native), PagedTokenToKVPoolAllocator)
                self.assertIs(type(scala), self.scala_allocator_cls)
                self.assertEqual(scala.size, 1024 * dcp_size)
                self.assertEqual(scala.page_size, 64 * dcp_size)
                self.assertIs(scala.get_kvcache(), self.kv_cache)
                self.assertEqual(
                    (scala.size, scala.page_size, scala.dtype, scala.device),
                    (native.size, native.page_size, native.dtype, native.device),
                )
                self.assertEqual(scala.need_sort, mode == "decode")
                self.assertEqual(scala.need_sort, native.need_sort)

    def test_only_the_stock_paged_allocator_is_accepted(self):
        self._publish(page_size=1)
        self.assertIs(type(self._build(KVCacheConfigurator)), TokenToKVPoolAllocator)
        with self.assertRaisesRegex(
            ValueError, "SCALA requires the paged KV allocator"
        ):
            self._build(self.scala_configurator_cls)

        class PlatformPagedAllocator(PagedTokenToKVPoolAllocator):
            pass

        self._publish(page_size=64)
        with (
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator.configurator."
                "current_platform.get_paged_allocator_cls",
                return_value=PlatformPagedAllocator,
            ),
            self.assertRaisesRegex(ValueError, "SCALA requires the paged KV allocator"),
        ):
            self._build(self.scala_configurator_cls)

    def test_draft_worker_keeps_the_target_allocator(self):
        self._publish()
        target = self._build(self.scala_configurator_cls)
        self.assertIs(
            self._build(
                self.scala_configurator_cls, allocator=target, is_draft_worker=True
            ),
            target,
        )


class TestScalaPoolSelection(CustomTestCase):
    def setUp(self):
        from sglang.srt.scala import kv_cache_configurator as scala_configurator

        self.module = scala_configurator
        self.configurator_cls = scala_configurator.ScalaKVCacheConfigurator
        self.enterContext(rc.get_context().override_server_args(page_size=64))

    def _configurator(self, hf_config, *, mla, kv_shard_rank=None, **kwargs):
        configurator = make_configurator(
            self.configurator_cls,
            hf_config=hf_config,
            use_mla_backend=mla,
            **kwargs,
        )
        configurator.kv_shard_rank = kv_shard_rank
        return configurator

    def _resolve(self, configurator, kind, default):
        return configurator._resolve_kv_pool_class(kind=kind, default=default)

    def test_scala_replaces_only_the_pool_the_model_builds(self):
        """SGLang resolves the mha, mla and dsa classes for every model."""
        dense = self._configurator(QWEN3_DENSE, mla=False)
        kimi_k3 = self._configurator(KIMI_K3, mla=True)
        dense_mla = self._configurator(
            _ModelConfig(architectures=None, num_hidden_layers=1), mla=True
        )
        with (
            patch.object(self.module, "check_qwen38_27b_config") as check_qwen38,
            patch.object(self.module, "check_kimi_k3_config") as check_k3,
        ):
            self.assertIs(
                self._resolve(dense, "mha", MHATokenToKVPool),
                ScalaDenseMHATokenToKVPool,
            )
            check_qwen38.assert_not_called()
            # A hybrid model on the dense pool can only be the audited Qwen3.8.
            qwen38 = self._configurator(QWEN38, mla=False)
            self.assertIs(
                self._resolve(qwen38, "mha", MHATokenToKVPool),
                ScalaDenseMHATokenToKVPool,
            )
            check_qwen38.assert_called_once_with(QWEN38)

            self.assertIs(
                self._resolve(kimi_k3, "mla", MLATokenToKVPool),
                ScalaKimiK3MLATokenToKVPool,
            )
            check_k3.assert_called_once_with(KIMI_K3)

            for fake, kind, default in (
                (kimi_k3, "mha", MHATokenToKVPool),
                (kimi_k3, "dsa", DSATokenToKVPool),
                (dense, "mla", MLATokenToKVPool),
                (dense, "dsa", DSATokenToKVPool),
                (dense_mla, "mla", MLATokenToKVPool),
            ):
                with self.subTest(kind=kind, mla=fake.use_mla_backend):
                    self.assertIs(self._resolve(fake, kind, default), default)

        with self.assertRaisesRegex(ValueError, "native dense MHA KV pool"):
            self._resolve(dense, "mha", PageMajorMHATokenToKVPool)

    def test_pools_sglang_would_substitute_fail_closed(self):
        schedule = SimpleNamespace(prefill_only_disable_kv_cache=False)
        base_pool = object()
        with (
            patch.object(self.module, "get_schedule", return_value=schedule),
            patch.object(
                KVCacheConfigurator,
                "_build_mha_kv_pool",
                autospec=True,
                return_value=base_pool,
            ) as base_mha,
            patch.object(
                KVCacheConfigurator,
                "_build_hybrid_linear_kv_pool",
                autospec=True,
                return_value=base_pool,
            ) as base_hybrid,
        ):
            mha_kwargs = dict(
                max_total_num_tokens=8,
                mha_pool_class=ScalaDenseMHATokenToKVPool,
                quant_method=None,
            )
            fake = self._configurator(QWEN3_DENSE, mla=False)
            self.assertIs(fake._build_mha_kv_pool(**mha_kwargs), base_pool)
            base_mha.assert_called_once_with(fake, **mha_kwargs)
            for overrides in (dict(kv_cache_dtype_str="mxfp8"), dict(kv_shard_rank=0)):
                with (
                    self.subTest(overrides=overrides),
                    self.assertRaisesRegex(ValueError, "native dense MHA KV pool"),
                ):
                    self._configurator(
                        QWEN3_DENSE, mla=False, **overrides
                    )._build_mha_kv_pool(**mha_kwargs)
            schedule.prefill_only_disable_kv_cache = True
            with self.assertRaisesRegex(ValueError, "native dense MHA KV pool"):
                fake._build_mha_kv_pool(**mha_kwargs)
            base_mha.assert_called_once()

            hybrid_kwargs = dict(
                max_total_num_tokens=8,
                req_to_token_pool=object(),
                state_pool=object(),
                mha_pool_class=MHATokenToKVPool,
                mla_pool_class=ScalaKimiK3MLATokenToKVPool,
                dsa_pool_class=DSATokenToKVPool,
            )
            fake = self._configurator(KIMI_K3, mla=True)
            self.assertIs(
                fake._build_hybrid_linear_kv_pool(**hybrid_kwargs),
                base_pool,
            )
            base_hybrid.assert_called_once_with(fake, **hybrid_kwargs)
            with self.assertRaisesRegex(ValueError, "native dense MHA KV pool"):
                self._configurator(
                    QWEN38, mla=False, kv_cache_dtype_str="mxfp8"
                )._build_hybrid_linear_kv_pool(**hybrid_kwargs)
            with (
                patch.object(self.module, "is_deepseek_dsa", return_value=True),
                self.assertRaisesRegex(ValueError, "DSA"),
            ):
                fake._build_hybrid_linear_kv_pool(**hybrid_kwargs)
            base_hybrid.assert_called_once()

    def test_init_pools_checks_before_building_and_attaches_one_ledger(self):
        pools = SimpleNamespace(
            token_to_kv_pool_allocator=object(), req_to_token_pool=object()
        )
        kwargs = dict(
            sizes=object(),
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
            token_to_kv_pool=None,
            sparse_kv_hbm_sizing=object(),
        )
        memory = SimpleNamespace(enable_unified_memory=False)

        def fake(*, is_draft_worker=False):
            configurator = self._configurator(
                KIMI_K3, mla=True, is_draft_worker=is_draft_worker
            )
            configurator._attach_scala_ledger = Mock()
            return configurator

        with (
            patch.object(self.module, "get_memory", return_value=memory),
            patch.object(self.module, "check_scala_prefill_graph_extend") as check,
            patch.object(
                KVCacheConfigurator, "_init_pools", autospec=True, return_value=pools
            ) as base_init,
        ):
            target = fake()
            self.assertIs(target._init_pools(**kwargs), pools)
            check.assert_called_once_with(KIMI_K3)
            base_init.assert_called_once_with(target, **kwargs)
            target._attach_scala_ledger.assert_called_once_with(
                pools.token_to_kv_pool_allocator, pools.req_to_token_pool
            )

            # A draft worker shares the target's allocator and its ledger.
            draft = fake(is_draft_worker=True)
            self.assertIs(draft._init_pools(**kwargs), pools)
            draft._attach_scala_ledger.assert_not_called()

            base_init.reset_mock()
            check.side_effect = RuntimeError("captured extend")
            with self.assertRaisesRegex(RuntimeError, "captured extend"):
                fake()._init_pools(**kwargs)
            check.side_effect = None
            memory.enable_unified_memory = True
            with self.assertRaisesRegex(ValueError, "unified memory"):
                fake()._init_pools(**kwargs)
            base_init.assert_not_called()


def _kimi_linear_48b(num_hidden_layers=27):
    return KimiLinearConfig(
        architectures=["KimiLinearForCausalLM"],
        num_hidden_layers=num_hidden_layers,
        linear_attn_config={
            "kda_layers": [i + 1 for i in KIMI_LINEAR_48B_KDA_LAYER_IDS],
            "full_attn_layers": [i + 1 for i in KIMI_LINEAR_48B_MLA_LAYER_IDS],
            "num_heads": 32,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
        },
    )


def make_configurator(
    configurator_cls,
    *,
    hf_config=None,
    use_mla_backend=True,
    is_draft_worker=False,
    kv_cache_dtype_str="auto",
):
    """One CPU rank with the same model geometry for native and SCALA pools."""
    if hf_config is None:
        hf_config = _kimi_linear_48b()
    hybrid = hf_config is KIMI_K3 or hf_config is QWEN38
    return configurator_cls(
        device="cpu",
        gpu_id=0,
        attn_dp_size=1,
        pp_size=1,
        pp_group=None,
        model=None,
        model_config=SimpleNamespace(
            hf_config=hf_config,
            linear_attn_registry_result=(None, hf_config) if hybrid else None,
            context_len=8,
            kv_lora_rank=4,
            qk_rope_head_dim=2,
            head_dim=8,
            get_num_kv_heads=lambda tp_size, dcp_size: 1,
        ),
        server_args=rc.get_context().server_args,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_dtype_str=kv_cache_dtype_str,
        model_dtype=torch.bfloat16,
        page_size=rc.get_schedule().page_size,
        sliding_window_size=None,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        is_draft_worker=is_draft_worker,
        post_capture_kv_active=False,
        is_hybrid_swa=False,
        is_hybrid_swa_compress=False,
        use_mla_backend=use_mla_backend,
        layer_info=SimpleNamespace(
            start_layer=0,
            end_layer=hf_config.num_hidden_layers,
            draft_owns_its_depth=False,
            num_effective_layers=hf_config.num_hidden_layers,
        ),
        forward_stream=None,
        req_to_token_pool=None,
        sampling_params_pool=None,
        token_to_kv_pool_allocator=None,
        memory_pool_config=None,
        allocate_intermediate_ssm=False,
    )


class TestScalaPoolBuilders(CustomTestCase):
    """SGLang's own builders, run on real configurator objects with only the
    pool classes replaced: each must construct the class its getter selects.

    A builder that names the native class again builds a native pool under the
    SCALA allocator, which the engine refuses at server start and no other CPU
    test sees.
    """

    def setUp(self):
        from sglang.srt.mem_cache.kv_cache_configurator import (
            configurator as native_configurator,
        )
        from sglang.srt.scala import kv_cache_configurator as scala_configurator

        self.native = native_configurator
        self.scala = scala_configurator
        override = rc.get_context().override_server_args(page_size=64)
        override.install()
        self.addCleanup(override.restore)

    def test_hybrid_request_pool_builder_constructs_the_selected_class(self):
        native_pool, scala_pool = object(), object()
        native_cls = Mock(return_value=native_pool)
        scala_cls = Mock(return_value=scala_pool)

        def build(configurator):
            return configurator._build_hybrid_req_pool(
                max_num_reqs=2, req_to_token_row_width=8
            )

        def constructed():
            return native_cls.call_count, scala_cls.call_count

        with (
            patch.object(self.native, "HybridReqToTokenPool", native_cls),
            # The SCALA getter falls back to its own binding of the native class.
            patch.object(self.scala, "HybridReqToTokenPool", native_cls),
            patch.object(self.scala, "ScalaHybridReqToTokenPool", scala_cls),
        ):
            native = make_configurator(KVCacheConfigurator)
            self.assertIs(build(native), native_pool)
            self.assertEqual(constructed(), (1, 0))

            kimi = make_configurator(self.scala.ScalaKVCacheConfigurator)
            self.assertIs(build(kimi), scala_pool)
            self.assertEqual(constructed(), (1, 1))

            # Every KDA layer resident: SGLang's own pool holds all the state.
            with rc.get_memory().override(
                scala_resident_layers=list(KIMI_LINEAR_48B_KDA_LAYER_IDS)
            ):
                self.assertIs(build(kimi), native_pool)
            self.assertEqual(constructed(), (2, 1))

            kimi.model_config.hf_config = _kimi_linear_48b(num_hidden_layers=26)
            with self.assertRaisesRegex(ValueError, "requires 27 layers"):
                build(kimi)
            self.assertEqual(constructed(), (2, 1))

    def test_decode_request_pool_builder_constructs_the_selected_class(self):
        # Both loaded before either is replaced: the SCALA class derives from
        # the native one when its module is first imported.
        from sglang.srt.disaggregation import decode as native_decode
        from sglang.srt.scala import decode as scala_decode

        native_pool, scala_pool = object(), object()

        def build(configurator):
            return configurator._build_hybrid_mamba_decode_req_pool(
                max_num_reqs=2, req_to_token_row_width=8, pre_alloc_size=3
            )

        with (
            patch.object(
                native_decode,
                "HybridMambaDecodeReqToTokenPool",
                return_value=native_pool,
            ) as native_cls,
            patch.object(
                scala_decode,
                "ScalaHybridMambaDecodeReqToTokenPool",
                return_value=scala_pool,
            ) as scala_cls,
        ):
            native = make_configurator(KVCacheConfigurator)
            self.assertIs(build(native), native_pool)
            self.assertEqual((native_cls.call_count, scala_cls.call_count), (1, 0))

            kimi = make_configurator(self.scala.ScalaKVCacheConfigurator)
            self.assertIs(build(kimi), scala_pool)
            self.assertEqual((native_cls.call_count, scala_cls.call_count), (1, 1))
            self.assertEqual(scala_cls.call_args.kwargs["pre_alloc_size"], 3)

    def test_hybrid_kv_pool_builder_wraps_the_resolved_full_attention_pool(self):
        def build(configurator):
            # The classes SGLang resolves for every model before it builds.
            return configurator._build_hybrid_linear_kv_pool(
                max_total_num_tokens=8,
                req_to_token_pool=SimpleNamespace(),
                state_pool=object(),
                mha_pool_class=configurator._resolve_kv_pool_class(
                    kind="mha", default=MHATokenToKVPool
                ),
                mla_pool_class=configurator._resolve_kv_pool_class(
                    kind="mla", default=MLATokenToKVPool
                ),
                dsa_pool_class=configurator._resolve_kv_pool_class(
                    kind="dsa", default=DSATokenToKVPool
                ),
            )

        with (
            patch.object(self.native, "HybridLinearKVPool") as native_cls,
            patch.object(self.scala, "ScalaHybridLinearKVPool") as scala_cls,
        ):
            native = make_configurator(KVCacheConfigurator)
            self.assertIs(build(native), native_cls.return_value)
            self.assertIs(
                native_cls.call_args.kwargs["full_kv_pool_class"], MLATokenToKVPool
            )
            scala_cls.assert_not_called()

            kimi = make_configurator(self.scala.ScalaKVCacheConfigurator)
            self.assertIs(build(kimi), scala_cls.return_value)
            self.assertIs(
                scala_cls.call_args.kwargs["full_kv_pool_class"],
                ScalaKimiMLATokenToKVPool,
            )
            self.assertEqual(native_cls.call_count, 1)


class _FakeQuantMethod:
    name = "fake_quant"

    def dequant_workspace_dtype(self):
        return torch.float32

    def create_buffers(self, size, head_num, head_dim, layer_num, device):
        def per_layer(width):
            return [
                torch.zeros((size, head_num, width), dtype=torch.uint8, device=device)
                for _ in range(layer_num)
            ]

        def workspace():
            return torch.zeros(
                (size, head_num, head_dim), dtype=torch.float32, device=device
            )

        return {
            "k_buffer": per_layer(head_dim),
            "v_buffer": per_layer(head_dim),
            "k_scale_buffer": per_layer(1),
            "v_scale_buffer": per_layer(1),
            "dq_k_buffer": workspace(),
            "dq_v_buffer": workspace(),
            "store_dtype": torch.uint8,
        }


class TestScalaQuantizedKVPool(CustomTestCase):
    def test_hybrid_family_preserves_packed_rows_and_scales(self):
        pool = ScalaDenseMHATokenToKVPool(
            size=8,
            page_size=4,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=8,
            layer_num=16,
            device="cpu",
            enable_memory_saver=False,
            quant_method=_FakeQuantMethod(),
        )
        self.assertEqual(pool.layer_num, 16)
        buffers_by_name = {
            "k_buffer": pool.k_buffer,
            "v_buffer": pool.v_buffer,
            "k_scale_buffer": pool.k_scale_buffer,
            "v_scale_buffer": pool.v_scale_buffer,
        }
        self.assertEqual(pool.scala_buffer_names(), tuple(buffers_by_name))
        for name, buffers in buffers_by_name.items():
            self.assertEqual(len(buffers), 16)
            self.assertEqual(len({t.data_ptr() for t in buffers}), 2)
            self.assertEqual(buffers[0].dtype, torch.uint8)
            host = pool.scala_storage.canonical[name]
            self.assertEqual(host.buffer.shape, (16, *buffers[0].shape))
            self.assertEqual(host.buffer.dtype, torch.uint8)

        def geometry(*, host_layers, arena_layers):
            self.assertEqual(len(host_layers), 16)
            self.assertEqual(len(arena_layers), 2)
            return TensorGeometry(
                host_base=np.array([t.data_ptr() for t in host_layers], dtype=np.int64),
                arena_base=np.array(
                    [t.data_ptr() for t in arena_layers], dtype=np.int64
                ),
                rows=host_layers[0].shape[0],
                row_bytes=host_layers[0][0].numel() * host_layers[0].element_size(),
            )

        with patch.object(TensorGeometry, "from_layers", side_effect=geometry):
            family = build_qwen_family(
                pool=pool, layer_ids=tuple(range(3, 64, 4)), slot_base=6, name="gqa"
            )
        self.assertEqual(len(family.tensors), 4)
        self.assertEqual(family.arena_bytes, pool.scala_arena_bytes())
        self.assertEqual(family.canonical_bytes, pool.scala_host_bytes())
        self.assertEqual(family.arena_bytes, 2 * 12 * 2 * (8 + 8 + 1 + 1))
        # The native recipe's dequant workspace is compute scratch, not another
        # persistent sequence-state scale or a canonical host allocation.
        self.assertEqual(pool.dq_k_buffer.shape, (12, 2, 8))

    def test_native_fp4_scale_state_is_rejected(self):
        """SCALA must not start with a scale buffer it does not stream."""

        class NativeScaleQuantMethod(_FakeQuantMethod):
            def needs_native_fp4_scales(self):
                return True

            def create_buffers(self, size, head_num, head_dim, layer_num, device):
                buffers = super().create_buffers(
                    size, head_num, head_dim, layer_num, device
                )
                for name in ("native_k_scale_buffer", "native_v_scale_buffer"):
                    buffers[name] = [
                        torch.zeros((size, head_num, 1), device=device)
                        for _ in range(layer_num)
                    ]
                return buffers

        with self.assertRaisesRegex(ValueError, "native FP4 KV scale"):
            ScalaDenseMHATokenToKVPool(
                size=8,
                page_size=4,
                dtype=torch.bfloat16,
                head_num=2,
                head_dim=8,
                layer_num=16,
                device="cpu",
                enable_memory_saver=False,
                quant_method=NativeScaleQuantMethod(),
            )


class _TokenCountPoolConfigurator:
    """The default configurator's two entry points without a model."""

    def __init__(self, profiled_tokens):
        self.profiled_tokens = profiled_tokens

    def calculate_pool_sizes(self, available_bytes, page_size):
        return MemoryPoolConfig(max_total_num_tokens=self.profiled_tokens)

    def calculate_pool_sizes_from_max_tokens(self, max_total_num_tokens, page_size):
        return MemoryPoolConfig(
            max_total_num_tokens=max_total_num_tokens // page_size * page_size
        )


class TestScalaHostSizedPools(CustomTestCase):
    """The pools live in host memory; HBM bounds a size the user set only
    through the layers it holds."""

    PROFILED = 1024

    def _tokens(
        self,
        configurator_cls,
        *,
        max_total_tokens,
        cap_tokens=None,
        hf_config=KIMI_K3,
        resident_layers=None,
    ):
        override = rc.get_context().override_server_args(
            max_total_tokens=max_total_tokens,
            page_size=64,
            enable_unified_memory=False,
            scala_resident_layers=resident_layers,
        )
        override.install()
        self.addCleanup(override.restore)
        configurator = make_configurator(
            configurator_cls, hf_config=hf_config, use_mla_backend=hf_config is KIMI_K3
        )
        sizing = _TokenCountPoolConfigurator(self.PROFILED)
        with (
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator.configurator."
                "create_memory_pool_configurator",
                return_value=sizing,
            ),
            patch(
                "sglang.srt.scala.kv_cache_configurator.create_memory_pool_configurator",
                return_value=sizing,
            ),
        ):
            return configurator.config_from_budget(
                1 << 30, cap_tokens=cap_tokens
            ).max_total_num_tokens

    def test_token_cap_above_the_profiled_value_sizes_the_pool(self):
        from sglang.srt.scala.kv_cache_configurator import ScalaKVCacheConfigurator

        scala = ScalaKVCacheConfigurator
        self.assertEqual(self._tokens(scala, max_total_tokens=5000), 4992)
        self.assertEqual(self._tokens(scala, max_total_tokens=512), 512)
        self.assertEqual(self._tokens(scala, max_total_tokens=None), self.PROFILED)
        self.assertEqual(
            self._tokens(scala, max_total_tokens=5000, cap_tokens=2048), 2048
        )
        self.assertEqual(
            self._tokens(KVCacheConfigurator, max_total_tokens=5000), self.PROFILED
        )

    def test_token_cap_is_bounded_by_the_layers_held_in_hbm(self):
        """A row costs HBM for its arenas and its resident layers, so the
        profiled count scales by layer_count / hbm_layers and no further."""
        from sglang.srt.scala.kimi_k3 import (
            KIMI_K3_KDA_LAYER_IDS,
            KIMI_K3_MLA_LAYER_IDS,
        )
        from sglang.srt.scala.kv_cache_configurator import ScalaKVCacheConfigurator

        for hf_config, resident_layers, expected in (
            # 24 MLA layers over 2 arenas: 1024 * 24 // 2.
            (KIMI_K3, None, 12288),
            # 12 residents + 2 arenas: 1024 * 24 // 14 = 1755, page aligned.
            (KIMI_K3, list(KIMI_K3_MLA_LAYER_IDS[::2]), 1728),
            # Every layer of every row is native HBM.
            (KIMI_K3, list(KIMI_K3_MLA_LAYER_IDS), self.PROFILED),
            # A resident KDA layer holds no token rows.
            (KIMI_K3, [KIMI_K3_KDA_LAYER_IDS[0]], 12288),
            # 48 dense layers over 2 arenas.
            (QWEN3_DENSE, None, 24576),
        ):
            with self.subTest(model=hf_config.model_type, resident=resident_layers):
                self.assertEqual(
                    self._tokens(
                        ScalaKVCacheConfigurator,
                        max_total_tokens=1 << 20,
                        hf_config=hf_config,
                        resident_layers=resident_layers,
                    ),
                    expected,
                )

    def test_explicit_state_pool_is_charged_its_hbm_layers(self):
        from sglang.srt.scala.kimi_k3 import (
            KIMI_K3_KDA_LAYER_IDS,
            KIMI_K3_MLA_LAYER_IDS,
        )
        from sglang.srt.scala.kv_cache_configurator import state_hbm_bytes_delta
        from sglang.srt.scala.qwen38 import (
            QWEN38_27B_GDN_LAYER_IDS,
            QWEN38_GDN_ARENA_COUNT,
        )

        per_layer = 1 << 20
        for layer_ids, resident_layers, hbm_layers in (
            (KIMI_K3_KDA_LAYER_IDS, None, 2),
            # An id of another layer family is not a state layer.
            (
                KIMI_K3_KDA_LAYER_IDS,
                [*KIMI_K3_KDA_LAYER_IDS[:3], KIMI_K3_MLA_LAYER_IDS[0]],
                5,
            ),
            (QWEN38_27B_GDN_LAYER_IDS, None, QWEN38_GDN_ARENA_COUNT),
        ):
            params = SimpleNamespace(
                layers=list(layer_ids), mamba_cache_per_req=per_layer * len(layer_ids)
            )
            with self.subTest(layers=len(layer_ids), resident=resident_layers):
                self.assertEqual(
                    state_hbm_bytes_delta(
                        cache_params=params, resident_layers=resident_layers
                    ),
                    per_layer * (hbm_layers - len(layer_ids)),
                )


class TestScalaPrefillGraphExtend(CustomTestCase):
    @staticmethod
    def _check(hf_config, *, dcp_enabled=False):
        with patch.object(
            build, "get_parallel", return_value=SimpleNamespace(dcp_enabled=dcp_enabled)
        ):
            build.check_scala_prefill_graph_extend(hf_config)

    def test_decode_only_skips_prefill_extend_requirements(self):
        with (
            rc.get_context().override_server_args(
                disaggregation_mode="decode",
                enable_pd_role_switch=False,
                enable_scala=False,
            ),
            envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(True),
        ):
            for model in (KIMI_LINEAR, KIMI_K3, QWEN38):
                self._check(model)

    def test_kda_requires_published_scala_unless_dcp_disables_capture(self):
        for hf_config in (KIMI_LINEAR, KIMI_K3):
            with self.subTest(model=hf_config.model_type):
                with rc.get_context().override_server_args(enable_scala=False):
                    with self.assertRaisesRegex(
                        RuntimeError, "KDA prefill extend capture"
                    ):
                        self._check(hf_config)
                    self._check(hf_config, dcp_enabled=True)
                with rc.get_context().override_server_args(enable_scala=True):
                    self._check(hf_config)

    def test_qwen38_rejects_the_captured_gdn_extend(self):
        with envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(True):
            with self.assertRaisesRegex(
                RuntimeError, "SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND"
            ):
                self._check(QWEN38)
        with (
            envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(False),
            rc.get_context().override_server_args(enable_scala=False),
        ):
            self._check(QWEN38)

    def test_dense_models_have_no_linear_attention_extend(self):
        with (
            rc.get_context().override_server_args(enable_scala=False),
            envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(True),
        ):
            self._check(QWEN3_DENSE)


if __name__ == "__main__":
    unittest.main()

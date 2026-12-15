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

import torch

from sglang.srt import runtime_context as rc
from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocator import (
    PagedTokenToKVPoolAllocator,
    TokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    MHATokenToKVPool,
    MLATokenToKVPool,
    PageMajorMHATokenToKVPool,
)
from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
from sglang.srt.scala import build
from sglang.srt.scala.dense_pool import ScalaDenseMHATokenToKVPool
from sglang.srt.scala.hybrid_pool import (
    ScalaKimiK3MLATokenToKVPool,
    ScalaKimiMLATokenToKVPool,
)
from sglang.srt.scala.kimi import (
    KIMI_LINEAR_48B_KDA_LAYER_IDS,
    KIMI_LINEAR_48B_MLA_LAYER_IDS,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

KIMI_LINEAR = SimpleNamespace(
    model_type="kimi_linear", architectures=("KimiLinearForCausalLM",)
)
KIMI_K3 = SimpleNamespace(
    model_type="kimi_k3", architectures=("KimiK3ForConditionalGeneration",)
)
QWEN38 = SimpleNamespace(
    model_type="qwen3_5",
    architectures=("Qwen3_5ForConditionalGeneration",),
    text_config=SimpleNamespace(model_type="qwen3_5_text"),
)
QWEN3_DENSE = SimpleNamespace(model_type="qwen3", architectures=("Qwen3ForCausalLM",))


class TestScalaAllocatorSelection(CustomTestCase):
    """The fake configurator is the one SGLang's own DCP layout test drives."""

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
        configurator = SimpleNamespace(
            server_args=SimpleNamespace(),
            hybrid_gdn_config=None,
            is_hybrid_swa=False,
            kv_cache_dtype=torch.bfloat16,
            device="cpu",
            is_draft_worker=is_draft_worker,
            kv_shard_size=1,
            kv_shard_spec=None,
        )
        return configurator_cls._build_token_to_kv_pool_allocator(
            configurator,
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
                # SCALA off still builds the stock class on the same fake.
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
                "sglang.srt.mem_cache.kv_cache_configurator.current_platform."
                "get_paged_allocator_cls",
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

    @staticmethod
    def _fake(hf_config, *, mla, hybrid, **overrides):
        values = dict(
            model_config=SimpleNamespace(hf_config=hf_config),
            mambaish_config=SimpleNamespace() if hybrid else None,
            use_mla_backend=mla,
            kv_cache_dtype_str="auto",
            kv_shard_rank=None,
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    def _resolve(self, fake, kind, default):
        return self.configurator_cls._resolve_kv_pool_class(
            fake, kind=kind, default=default
        )

    def test_scala_replaces_only_the_pool_the_model_builds(self):
        """SGLang resolves the mha, mla and dsa classes for every model."""
        dense = self._fake(QWEN3_DENSE, mla=False, hybrid=False)
        kimi_k3 = self._fake(KIMI_K3, mla=True, hybrid=True)
        dense_mla = self._fake(SimpleNamespace(), mla=True, hybrid=False)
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
            qwen38 = self._fake(QWEN38, mla=False, hybrid=True)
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
        dense = dict(mla=False, hybrid=False)
        schedule = SimpleNamespace(prefill_only_disable_kv_cache=False)
        base_pool = object()
        with (
            patch.object(self.module, "get_schedule", return_value=schedule),
            patch.object(
                KVCacheConfigurator, "_build_mha_kv_pool", return_value=base_pool
            ) as base_mha,
            patch.object(
                KVCacheConfigurator,
                "_build_hybrid_linear_kv_pool",
                return_value=base_pool,
            ) as base_hybrid,
        ):
            mha_kwargs = dict(
                max_total_num_tokens=8,
                mha_pool_class=ScalaDenseMHATokenToKVPool,
                quant_method=None,
            )
            fake = self._fake(QWEN3_DENSE, **dense)
            self.assertIs(
                self.configurator_cls._build_mha_kv_pool(fake, **mha_kwargs), base_pool
            )
            base_mha.assert_called_once_with(fake, **mha_kwargs)
            for overrides in (dict(kv_cache_dtype_str="mxfp8"), dict(kv_shard_rank=0)):
                with (
                    self.subTest(overrides=overrides),
                    self.assertRaisesRegex(ValueError, "native dense MHA KV pool"),
                ):
                    self.configurator_cls._build_mha_kv_pool(
                        self._fake(QWEN3_DENSE, **dense, **overrides), **mha_kwargs
                    )
            schedule.prefill_only_disable_kv_cache = True
            with self.assertRaisesRegex(ValueError, "native dense MHA KV pool"):
                self.configurator_cls._build_mha_kv_pool(fake, **mha_kwargs)
            base_mha.assert_called_once()

            hybrid_kwargs = dict(
                max_total_num_tokens=8,
                req_to_token_pool=object(),
                state_pool=object(),
                mha_pool_class=MHATokenToKVPool,
                mla_pool_class=ScalaKimiK3MLATokenToKVPool,
                dsa_pool_class=DSATokenToKVPool,
            )
            fake = self._fake(KIMI_K3, mla=True, hybrid=True)
            self.assertIs(
                self.configurator_cls._build_hybrid_linear_kv_pool(
                    fake, **hybrid_kwargs
                ),
                base_pool,
            )
            base_hybrid.assert_called_once_with(fake, **hybrid_kwargs)
            with self.assertRaisesRegex(ValueError, "native dense MHA KV pool"):
                self.configurator_cls._build_hybrid_linear_kv_pool(
                    self._fake(
                        QWEN38, mla=False, hybrid=True, kv_cache_dtype_str="mxfp8"
                    ),
                    **hybrid_kwargs,
                )
            with (
                patch.object(self.module, "is_deepseek_dsa", return_value=True),
                self.assertRaisesRegex(ValueError, "DSA"),
            ):
                self.configurator_cls._build_hybrid_linear_kv_pool(
                    fake, **hybrid_kwargs
                )
            base_hybrid.assert_called_once()

    def test_init_pools_checks_before_building_and_attaches_one_ledger(self):
        pools = SimpleNamespace(
            token_to_kv_pool_allocator=object(), req_to_token_pool=object()
        )
        kwargs = dict(
            sizes=object(),
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
            sparse_kv_hbm_sizing=object(),
        )
        memory = SimpleNamespace(enable_unified_memory=False)

        def fake(*, is_draft_worker=False):
            return SimpleNamespace(
                model_config=SimpleNamespace(hf_config=KIMI_K3),
                is_draft_worker=is_draft_worker,
                _attach_scala_ledger=Mock(),
            )

        with (
            patch.object(self.module, "get_memory", return_value=memory),
            patch.object(self.module, "check_scala_prefill_graph_extend") as check,
            patch.object(
                KVCacheConfigurator, "_init_pools", return_value=pools
            ) as base_init,
        ):
            target = fake()
            self.assertIs(self.configurator_cls._init_pools(target, **kwargs), pools)
            check.assert_called_once_with(KIMI_K3)
            base_init.assert_called_once_with(target, **kwargs)
            target._attach_scala_ledger.assert_called_once_with(
                pools.token_to_kv_pool_allocator, pools.req_to_token_pool
            )

            # A draft worker shares the target's allocator and its ledger.
            draft = fake(is_draft_worker=True)
            self.assertIs(self.configurator_cls._init_pools(draft, **kwargs), pools)
            draft._attach_scala_ledger.assert_not_called()

            base_init.reset_mock()
            check.side_effect = RuntimeError("captured extend")
            with self.assertRaisesRegex(RuntimeError, "captured extend"):
                self.configurator_cls._init_pools(fake(), **kwargs)
            check.side_effect = None
            memory.enable_unified_memory = True
            with self.assertRaisesRegex(ValueError, "unified memory"):
                self.configurator_cls._init_pools(fake(), **kwargs)
            base_init.assert_not_called()


def _kimi_linear_48b(num_hidden_layers=27):
    return SimpleNamespace(
        model_type="kimi_linear",
        architectures=("KimiLinearForCausalLM",),
        num_hidden_layers=num_hidden_layers,
        linear_layer_ids=list(KIMI_LINEAR_48B_KDA_LAYER_IDS),
        full_attention_layer_ids=list(KIMI_LINEAR_48B_MLA_LAYER_IDS),
    )


class TestScalaPoolBuilders(CustomTestCase):
    """SGLang's own builders, run on real configurator objects with only the
    pool classes replaced: each must construct the class its getter selects.

    A builder that names the native class again builds a native pool under the
    SCALA allocator, which the engine refuses at server start and no other CPU
    test sees.
    """

    def setUp(self):
        from sglang.srt.mem_cache import kv_cache_configurator as native_configurator
        from sglang.srt.scala import kv_cache_configurator as scala_configurator

        self.native = native_configurator
        self.scala = scala_configurator
        override = rc.get_context().override_server_args(page_size=64)
        override.install()
        self.addCleanup(override.restore)

    @staticmethod
    def _configurator(configurator_cls, hf_config):
        """Without ``__init__``, which sizes the pools of a loaded model."""
        configurator = configurator_cls.__new__(configurator_cls)
        configurator.model_config = SimpleNamespace(
            hf_config=hf_config,
            context_len=8,
            kv_lora_rank=4,
            qk_rope_head_dim=2,
            head_dim=8,
            get_num_kv_heads=lambda tp_size, dcp_size: 1,
        )
        configurator.mambaish_config = SimpleNamespace(
            mamba2_cache_params=SimpleNamespace(
                layers=list(KIMI_LINEAR_48B_KDA_LAYER_IDS)
            ),
            full_attention_layer_ids=list(KIMI_LINEAR_48B_MLA_LAYER_IDS),
        )
        configurator.layer_info = SimpleNamespace(start_layer=0, end_layer=27)
        configurator.device = "cpu"
        configurator.hybrid_gdn_config = None
        configurator.hybrid_kda_config = None
        configurator.allocate_intermediate_ssm = False
        configurator.use_mla_backend = True
        configurator.is_draft_worker = False
        configurator.kv_cache_dtype = torch.bfloat16
        configurator.kv_cache_dtype_str = "auto"
        configurator.post_capture_kv_active = False
        configurator.kv_shard_rank = None
        configurator.modelslim_cache_layout = None
        return configurator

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
            native = self._configurator(KVCacheConfigurator, object())
            self.assertIs(build(native), native_pool)
            self.assertEqual(constructed(), (1, 0))

            kimi = self._configurator(
                self.scala.ScalaKVCacheConfigurator, _kimi_linear_48b()
            )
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
            native = self._configurator(KVCacheConfigurator, object())
            self.assertIs(build(native), native_pool)
            self.assertEqual((native_cls.call_count, scala_cls.call_count), (1, 0))

            kimi = self._configurator(
                self.scala.ScalaKVCacheConfigurator, _kimi_linear_48b()
            )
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
            native = self._configurator(KVCacheConfigurator, object())
            self.assertIs(build(native), native_cls.return_value)
            self.assertIs(
                native_cls.call_args.kwargs["full_kv_pool_class"], MLATokenToKVPool
            )
            scala_cls.assert_not_called()

            kimi = self._configurator(
                self.scala.ScalaKVCacheConfigurator, _kimi_linear_48b()
            )
            self.assertIs(build(kimi), scala_cls.return_value)
            self.assertIs(
                scala_cls.call_args.kwargs["full_kv_pool_class"],
                ScalaKimiMLATokenToKVPool,
            )
            self.assertEqual(native_cls.call_count, 1)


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
        from sglang.srt.scala.kimi_k3 import KIMI_K3_MLA_LAYER_IDS

        override = rc.get_context().override_server_args(
            max_total_tokens=max_total_tokens,
            page_size=64,
            enable_unified_memory=False,
            scala_resident_layers=resident_layers,
        )
        override.install()
        self.addCleanup(override.restore)
        fake = SimpleNamespace(
            is_draft_worker=False,
            model_config=SimpleNamespace(hf_config=hf_config),
            mambaish_config=(
                None
                if hf_config is QWEN3_DENSE
                else SimpleNamespace(
                    full_attention_layer_ids=list(KIMI_K3_MLA_LAYER_IDS)
                )
            ),
            layer_info=SimpleNamespace(num_effective_layers=48),
        )
        fake._apply_token_constraints = lambda tokens: (
            KVCacheConfigurator._apply_token_constraints(fake, tokens)
        )
        with patch(
            "sglang.srt.model_executor.pool_configurator."
            "create_memory_pool_configurator",
            return_value=_TokenCountPoolConfigurator(self.PROFILED),
        ):
            return configurator_cls.config_from_budget(
                fake, 1 << 30, cap_tokens=cap_tokens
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

    def test_kda_models_need_the_kill_switch_unless_dcp_disables_capture(self):
        for hf_config in (KIMI_LINEAR, KIMI_K3):
            with self.subTest(model=hf_config.model_type):
                with envs.SGLANG_DISABLE_KDA_PREFILL_GRAPH_EXTEND.override(False):
                    with self.assertRaisesRegex(
                        RuntimeError, "SGLANG_DISABLE_KDA_PREFILL_GRAPH_EXTEND=1"
                    ):
                        self._check(hf_config)
                    self._check(hf_config, dcp_enabled=True)
                with envs.SGLANG_DISABLE_KDA_PREFILL_GRAPH_EXTEND.override(True):
                    self._check(hf_config)

    def test_qwen38_rejects_the_captured_gdn_extend(self):
        with envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(True):
            with self.assertRaisesRegex(
                RuntimeError, "SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND"
            ):
                self._check(QWEN38)
        with (
            envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(False),
            # The KDA switch does not concern a GDN model.
            envs.SGLANG_DISABLE_KDA_PREFILL_GRAPH_EXTEND.override(False),
        ):
            self._check(QWEN38)

    def test_dense_models_have_no_linear_attention_extend(self):
        with (
            envs.SGLANG_DISABLE_KDA_PREFILL_GRAPH_EXTEND.override(False),
            envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(True),
        ):
            self._check(QWEN3_DENSE)


if __name__ == "__main__":
    unittest.main()

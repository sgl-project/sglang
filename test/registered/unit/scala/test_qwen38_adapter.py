# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact Qwen3.8-27B topology and hybrid arena binding (CPU only)."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.arg_groups.scala_hook import (
    validate_scala_final_configuration,
    validate_scala_resident_layers,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.scala.build import build_scala_engine
from sglang.srt.scala.dense_pool import ScalaDenseMHATokenToKVPool
from sglang.srt.scala.families import Ownership, TensorGeometry, Writeback
from sglang.srt.scala.hybrid_pool import (
    ScalaHybridLinearKVPool,
    ScalaHybridReqToTokenPool,
)
from sglang.srt.scala.qwen38 import (
    QWEN38_27B_GDN_LAYER_IDS,
    QWEN38_27B_GQA_LAYER_IDS,
    build_qwen38_families,
    check_qwen38_27b_config,
    is_qwen38_27b_architecture,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def qwen38_config(**text_overrides):
    values = dict(
        model_type="qwen3_5_text",
        num_hidden_layers=64,
        full_attention_interval=4,
        hidden_size=5120,
        intermediate_size=17408,
        vocab_size=248320,
        max_position_embeddings=262144,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        num_attention_heads=24,
        num_key_value_heads=4,
        head_dim=256,
        mamba_ssm_dtype="float32",
        output_gate_type="swish",
        linear_layer_ids=QWEN38_27B_GDN_LAYER_IDS,
        full_attention_layer_ids=QWEN38_27B_GQA_LAYER_IDS,
    )
    values.update(text_overrides)
    return SimpleNamespace(
        model_type="qwen3_5",
        architectures=("Qwen3_5ForConditionalGeneration",),
        text_config=SimpleNamespace(**values),
    )


def gdn_cache_params():
    return SimpleNamespace(
        shape=SimpleNamespace(
            conv=[(12, 3)],
            temporal=(6, 4, 4),
            conv_shard_groups=(4, 4, 4),
        ),
        dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
        is_kda=False,
    )


class TestQwen38Adapter(CustomTestCase):
    def test_scala_queue_capacity_preserves_native_bootstrap(self):
        from sglang.srt.entrypoints import engine
        from sglang.srt.environ import envs
        from sglang.srt.server_args import ServerArgs

        with (
            patch.dict(os.environ),
            patch.object(engine, "set_ulimit"),
            patch.object(engine.signal, "signal"),
            patch.object(engine.mp, "set_start_method"),
            envs.SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK.override(True),
        ):
            key = "CUDA_DEVICE_MAX_CONNECTIONS"
            for initial in (None, "16", "32"):
                if initial is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = initial
                parent = initial
                for enabled in (True, False, True, False):
                    with self.subTest(initial=initial, scala=enabled):
                        engine._set_envs_and_config(
                            ServerArgs(model_path="dummy", enable_scala=enabled)
                        )
                        if not enabled and parent is None:
                            parent = "8"
                        self.assertEqual(os.environ.get(key), parent)
                        with engine._scope_scala_cuda_connections(enabled):
                            self.assertEqual(
                                os.environ[key], "32" if enabled else parent
                            )
                        self.assertEqual(os.environ.get(key), parent)

            os.environ[key] = "16"
            with self.assertRaisesRegex(RuntimeError, "launch failed"):
                with engine._scope_scala_cuda_connections(True):
                    self.assertEqual(os.environ[key], "32")
                    raise RuntimeError("launch failed")
            self.assertEqual(os.environ[key], "16")

    def test_kda_extend_capture_is_scoped_to_the_scala_launch(self):
        """Only native launches may capture KDA, even after consecutive SCALA launches."""
        from sglang.srt.entrypoints import engine
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
        from sglang.srt.layers.attention.linear.kernels.kda_triton import (
            TritonKDAKernel,
        )

        backend = SimpleNamespace(
            kernel_dispatcher=SimpleNamespace(extend_kernel=TritonKDAKernel()),
            accept_count=None,
        )
        retired = "SGLANG_DISABLE_KDA_PREFILL_GRAPH_EXTEND"
        for exported in (None, "0"):
            with (
                self.subTest(exported=exported),
                patch.dict(os.environ),
                patch.object(engine, "set_ulimit"),
                patch.object(engine.signal, "signal"),
                patch.object(engine.mp, "set_start_method"),
                envs.SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK.override(True),
            ):
                if exported is None:
                    os.environ.pop(retired, None)
                else:
                    os.environ[retired] = exported
                captured = []
                for enabled in (False, True, True, False):
                    with get_context().override_server_args(
                        enable_scala=enabled
                    ) as args:
                        engine._set_envs_and_config(args)
                        self.assertEqual(os.environ.get(retired), exported)
                        captured.append(
                            KDAAttnBackend.supports_prefill_graph_extend(backend)
                        )
                self.assertEqual(captured, [True, False, False, True])

    def test_scala_selection_and_kimi_only_residency(self):
        from test_scala_runtime_selection import TestScalaServerArgsSelection

        args = TestScalaServerArgsSelection._args(
            qwen38_config(), mamba_radix_cache_strategy="extra_buffer"
        )
        TestScalaServerArgsSelection._handle(args)
        validate_scala_final_configuration(args)
        args = TestScalaServerArgsSelection._args(
            qwen38_config(), scala_resident_layers=[0]
        )
        with self.assertRaisesRegex(ValueError, "only Kimi"):
            validate_scala_resident_layers(args)

    def test_qwen38_keeps_tp1_and_native_checkpoint_restrictions(self):
        from test_scala_runtime_selection import TestScalaServerArgsSelection

        tp2 = TestScalaServerArgsSelection._args(qwen38_config(), tp_size=2)
        with self.assertRaisesRegex(ValueError, "Qwen3.8-27B requires TP1"):
            TestScalaServerArgsSelection._handle(tp2)
        for overrides, message in (
            ({"mamba_radix_cache_strategy": "no_buffer"}, "extra_buffer"),
            ({"enable_int8_mamba_checkpoint": True}, "int8"),
            ({"enable_hierarchical_cache": True}, "hierarchical Mamba"),
        ):
            with self.subTest(overrides=overrides):
                args = TestScalaServerArgsSelection._args(
                    qwen38_config(),
                    **{"mamba_radix_cache_strategy": "extra_buffer", **overrides},
                )
                TestScalaServerArgsSelection._handle(args)
                with self.assertRaisesRegex(ValueError, message):
                    validate_scala_final_configuration(args)

    def test_exact_checkpoint_config_and_topology(self):
        config = qwen38_config()
        self.assertTrue(is_qwen38_27b_architecture(config))
        check_qwen38_27b_config(config)
        self.assertEqual(len(QWEN38_27B_GDN_LAYER_IDS), 48)
        self.assertEqual(len(QWEN38_27B_GQA_LAYER_IDS), 16)
        self.assertEqual(QWEN38_27B_GQA_LAYER_IDS, tuple(range(3, 64, 4)))

        invalid = (
            ({"num_hidden_layers": 63}, "num_hidden_layers"),
            ({"hidden_size": 4096}, "hidden_size"),
            ({"linear_num_value_heads": 32}, "linear_num_value_heads"),
            ({"mamba_ssm_dtype": "bfloat16"}, "mamba_ssm_dtype"),
            ({"full_attention_layer_ids": (3, 7)}, "GQA topology"),
        )
        for overrides, message in invalid:
            with (
                self.subTest(overrides=overrides),
                self.assertRaisesRegex(ValueError, message),
            ):
                check_qwen38_27b_config(qwen38_config(**overrides))

    def test_gqa_and_gdn_use_independent_family_local_arena_rings(self):
        size, page_size = 8, 4
        full = ScalaHybridLinearKVPool(
            size=size,
            dtype=torch.bfloat16,
            page_size=page_size,
            head_num=4,
            head_dim=8,
            full_attention_layer_ids=list(QWEN38_27B_GQA_LAYER_IDS),
            device="cpu",
            mamba_pool=SimpleNamespace(),
            use_mla=False,
            full_kv_pool_class=ScalaDenseMHATokenToKVPool,
        )
        mha = full.full_kv_pool
        key_ptrs = tuple(
            full.get_key_buffer(layer_id).data_ptr()
            for layer_id in QWEN38_27B_GQA_LAYER_IDS
        )
        value_ptrs = tuple(
            full.get_value_buffer(layer_id).data_ptr()
            for layer_id in QWEN38_27B_GQA_LAYER_IDS
        )
        self.assertIs(type(mha), ScalaDenseMHATokenToKVPool)
        self.assertEqual(len(set(key_ptrs)), 2)
        self.assertEqual(len(set(value_ptrs)), 2)
        self.assertEqual(key_ptrs, tuple(key_ptrs[i % 2] for i in range(16)))
        self.assertEqual(value_ptrs, tuple(value_ptrs[i % 2] for i in range(16)))
        # Every global GQA layer is odd; distinct pointers prove local ordinal
        # parity rather than global layer-id parity.
        self.assertNotEqual(key_ptrs[0], key_ptrs[1])
        self.assertEqual(mha.canonical_k.buffer.shape, (16, 12, 4, 8))
        self.assertEqual(mha.canonical_v.buffer.shape, (16, 12, 4, 8))

        with get_context().override_server_args(enable_int8_mamba_checkpoint=False):
            req = ScalaHybridReqToTokenPool(
                size=3,
                mamba_size=4,
                mamba_spec_state_size=3,
                row_width=16,
                device="cpu",
                enable_memory_saver=False,
                cache_params=gdn_cache_params(),
                mamba_layer_ids=list(QWEN38_27B_GDN_LAYER_IDS),
                enable_mamba_extra_buffer=False,
                enable_overlap_schedule=False,
            )
        gdn = req.mamba_pool
        self.assertEqual(gdn.num_mamba_layers, 6)
        # The map holds SGLang's native ordinals; read as the backend reads it,
        # an ordinal resolves to arena ordinal % 6.
        self.assertEqual(
            req.mamba_map,
            {
                layer_id: ordinal
                for ordinal, layer_id in enumerate(QWEN38_27B_GDN_LAYER_IDS)
            },
        )
        self.assertTrue(
            all(storage.buffer.shape[0] == 48 for storage in gdn.canonical_hosts)
        )
        for ordinal, layer_id in enumerate(QWEN38_27B_GDN_LAYER_IDS):
            arena = ordinal % 6
            for state in (
                req.mamba2_layer_cache(layer_id),
                gdn.mamba2_layer_cache(req.mamba_map[layer_id]),
            ):
                self.assertEqual(
                    state.conv[0].data_ptr(),
                    gdn.mamba_cache.conv[0][arena].data_ptr(),
                )
                self.assertEqual(
                    state.temporal.data_ptr(),
                    gdn.mamba_cache.temporal[arena].data_ptr(),
                )
        self.assertEqual(
            len({gdn.mamba_cache.temporal[arena].data_ptr() for arena in range(6)}), 6
        )

        def fake_geometry(*, host_layers, arena_layers, zero_rows=None):
            rows = host_layers[0].shape[0]
            return TensorGeometry(
                host_base=np.array(
                    [tensor.data_ptr() for tensor in host_layers], dtype=np.int64
                ),
                arena_base=np.array(
                    [tensor.data_ptr() for tensor in arena_layers], dtype=np.int64
                ),
                row_bytes=host_layers[0][0].numel() * host_layers[0].element_size(),
                rows=rows,
                zero_base=0 if zero_rows is None else 1,
            )

        with patch.object(TensorGeometry, "from_layers", side_effect=fake_geometry):
            gdn_family, gqa_family = build_qwen38_families(
                mha_pool=mha,
                gdn_arena_tensors=[
                    [tensor[arena] for arena in range(gdn.arena_count)]
                    for tensor in gdn.arena_tensors_by_state
                ],
                gdn_hosts=gdn.canonical_hosts,
                gdn_zero_rows=gdn.zero_rows,
            )
        self.assertEqual(gdn_family.name, "gdn")
        self.assertEqual(gdn_family.layer_ids, QWEN38_27B_GDN_LAYER_IDS)
        self.assertIs(gdn_family.ownership, Ownership.REQUEST_SLOTS)
        self.assertIs(gdn_family.writeback, Writeback.FULL_STATE)
        self.assertEqual(gdn_family.slots, tuple(range(6)))
        self.assertEqual(gqa_family.name, "gqa")
        self.assertEqual(gqa_family.layer_ids, QWEN38_27B_GQA_LAYER_IDS)
        self.assertIs(gqa_family.ownership, Ownership.TOKEN_PAGES)
        self.assertIs(gqa_family.writeback, Writeback.APPEND_ROWS)
        self.assertEqual(gqa_family.slots, (6, 7))
        self.assertEqual(gqa_family.page_size, page_size)

        def fake_machine(families, _device):
            slots = {
                layer_id: family.slot_of_ordinal(ordinal)
                for family in families
                for ordinal, layer_id in enumerate(family.layer_ids)
            }
            return SimpleNamespace(
                consumer_order=tuple(range(64)),
                slot_of_layer=slots,
                arena_state=torch.zeros(8, dtype=torch.uint32),
            )

        req.state.bind_routes(full.layer_router)
        with (
            patch.object(TensorGeometry, "from_layers", side_effect=fake_geometry),
            patch("sglang.srt.scala.build._machine", side_effect=fake_machine),
        ):
            engine = build_scala_engine(
                hf_config=qwen38_config(),
                token_to_kv_pool=full,
                req_to_token_pool=req,
                ledger=object(),
                capture_batch_sizes=[1, 2, 3],
                max_running_requests=3,
            )
        self.assertEqual(
            tuple(family.name for family in engine.families), ("gdn", "gqa")
        )
        self.assertEqual(engine.machine.arena_state.numel(), 8)
        self.assertEqual(engine.machine.consumer_order, tuple(range(64)))


if __name__ == "__main__":
    unittest.main()

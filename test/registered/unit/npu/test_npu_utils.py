"""Unit tests for NPU hardware backend utilities."""

import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu import utils as utils_mod
from sglang.srt.hardware_backend.npu.utils import (
    NPUACLFormat,
    _call_once,
    _is_nz_aligned,
    get_indexer_weight_stream,
    get_routed_stream,
    get_share_stream,
    init_zbal,
    is_ascend_950,
    is_npu_arch35,
    is_npu_op_supported,
    lazy_init_zbal_gva_mem,
    npu_format_cast,
    process_routed_expert,
    process_shared_expert,
    set_default_server_args,
    set_routed_stream,
    set_share_stream,
    use_npu_arch35_mxfp8_wo_a,
    wait_routed_stream,
    wait_share_stream,
)
from sglang.srt.mem_cache.pool_host import npu_host_memory as hm
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")


class TestIsNpuOpSupported(CustomTestCase):
    def _run(self, get_impl_side_effect=None):
        class _UnsupportedGenerationError(Exception):
            pass

        registry = types.ModuleType("sgl_kernel_npu.operators.utils.registry")
        setattr(registry, "UnsupportedGenerationError", _UnsupportedGenerationError)
        get_impl = MagicMock(side_effect=get_impl_side_effect)
        setattr(registry, "get_impl", get_impl)
        modules = {
            "sgl_kernel_npu": types.ModuleType("sgl_kernel_npu"),
            "sgl_kernel_npu.operators": types.ModuleType("sgl_kernel_npu.operators"),
            "sgl_kernel_npu.operators.utils": types.ModuleType(
                "sgl_kernel_npu.operators.utils"
            ),
            "sgl_kernel_npu.operators.utils.registry": registry,
        }
        op = object()
        with patch.dict(sys.modules, modules):
            supported = is_npu_op_supported(op)
        return supported, get_impl, op

    def test_returns_true_when_impl_registered(self):
        supported, get_impl, op = self._run()
        self.assertTrue(supported)
        get_impl.assert_called_once_with(op, "auto")

    def test_returns_false_on_unsupported_generation(self):
        def _raise_unsupported(op, impl):
            raise sys.modules[
                "sgl_kernel_npu.operators.utils.registry"
            ].UnsupportedGenerationError("unsupported")

        supported, get_impl, op = self._run(get_impl_side_effect=_raise_unsupported)
        self.assertFalse(supported)
        get_impl.assert_called_once_with(op, "auto")


class TestIsNpuArch35(CustomTestCase):
    def tearDown(self):
        is_npu_arch35.cache_clear()

    def test_false_off_npu(self):
        is_npu_arch35.cache_clear()
        with patch.object(utils_mod, "is_npu", MagicMock(return_value=False)):
            self.assertFalse(is_npu_arch35())

    def test_queries_acl_device_info(self):
        acl = types.ModuleType("acl")
        setattr(
            acl,
            "rt",
            SimpleNamespace(get_device_info=MagicMock(return_value=(3510, 0))),
        )
        is_npu_arch35.cache_clear()
        with (
            patch.object(utils_mod, "is_npu", MagicMock(return_value=True)),
            patch.dict(sys.modules, {"acl": acl}),
        ):
            self.assertTrue(is_npu_arch35())
        acl.rt.get_device_info.assert_called_once_with(0, 601)


class TestAscend950(CustomTestCase):
    def test_false_off_npu(self):
        with patch.object(utils_mod, "_is_npu", False):
            self.assertFalse(is_ascend_950())

    def test_compares_soc_version(self):
        backend = types.ModuleType("torch_npu.npu._backends")
        setattr(backend, "get_soc_version", MagicMock(return_value=260))
        npu_pkg = types.ModuleType("torch_npu.npu")
        setattr(npu_pkg, "_backends", backend)
        torch_npu = types.ModuleType("torch_npu")
        setattr(torch_npu, "npu", npu_pkg)
        with (
            patch.object(utils_mod, "_is_npu", True),
            patch.dict(
                sys.modules,
                {
                    "torch_npu": torch_npu,
                    "torch_npu.npu": npu_pkg,
                    "torch_npu.npu._backends": backend,
                },
            ),
        ):
            self.assertTrue(is_ascend_950())
            backend.get_soc_version.return_value = 259
            self.assertFalse(is_ascend_950())


class TestUseArch35Mxfp8(CustomTestCase):
    def _call(self, quant_config, wo_a=None, npu=True, arch35=True):
        with (
            patch.object(utils_mod, "_is_npu", npu),
            patch.object(utils_mod, "is_npu_arch35", MagicMock(return_value=arch35)),
        ):
            return use_npu_arch35_mxfp8_wo_a(quant_config, wo_a)

    def test_requires_npu_and_arch35(self):
        config = SimpleNamespace(
            is_checkpoint_fp8_serialized=True, weight_block_size=(128, 128)
        )
        self.assertFalse(self._call(config, npu=False))
        self.assertFalse(self._call(config, arch35=False))
        self.assertFalse(self._call(config, wo_a=False))

    def test_requires_serialized_fp8_and_block_size(self):
        self.assertFalse(self._call(None))
        self.assertFalse(
            self._call(SimpleNamespace(is_checkpoint_fp8_serialized=False))
        )
        self.assertFalse(
            self._call(
                SimpleNamespace(
                    is_checkpoint_fp8_serialized=True, weight_block_size=(64, 64)
                )
            )
        )

    def test_accepts_128x128(self):
        config = SimpleNamespace(
            is_checkpoint_fp8_serialized=True, weight_block_size=(128, 128)
        )
        self.assertTrue(self._call(config))


class TestSetDefaultServerArgs(CustomTestCase):
    def _run(
        self,
        *,
        npu_mem=32 * 1024,
        tp_size=8,
        page_size=None,
        chunked_prefill_size=None,
        max_bs=None,
        hierarchical=False,
        offload=False,
        disagg_mode=None,
        mem_layout="page_first",
        is_v4=False,
        is_mla=False,
    ):
        cfg = SimpleNamespace(
            page_size=page_size,
            chunked_prefill_size=chunked_prefill_size,
            tp_size=tp_size,
            cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(max_bs=max_bs)),
            enable_hierarchical_cache=hierarchical,
            disaggregation_decode_enable_offload_kvcache=offload,
            disaggregation_mode=disagg_mode,
            disaggregation_decode_retraction_backup=None,
            hicache_mem_layout=mem_layout,
        )
        declared = {}

        def _declare(args, source, **kwargs):
            declared.update(kwargs)

        with (
            patch.dict(os.environ, {}, clear=False),
            patch.object(utils_mod, "resolving_view", MagicMock(return_value=cfg)),
            patch.object(
                utils_mod, "declare_resolution", MagicMock(side_effect=_declare)
            ),
            patch.object(
                utils_mod, "get_npu_memory_capacity", MagicMock(return_value=npu_mem)
            ),
            patch.object(utils_mod, "use_mla_backend", MagicMock(return_value=is_mla)),
            patch.object(
                utils_mod, "with_phase", MagicMock(side_effect=lambda c, p, **k: k)
            ),
            patch.object(
                utils_mod,
                "model_config_of",
                MagicMock(return_value=SimpleNamespace(hf_config="hf")),
            ),
            patch(
                "sglang.srt.configs.model_config.is_deepseek_v4",
                MagicMock(return_value=is_v4),
            ),
        ):
            os.environ.pop("SGLANG_HICACHE_HOST_MEM_BACKEND", None)
            set_default_server_args(SimpleNamespace())
            env_backend = os.environ.get("SGLANG_HICACHE_HOST_MEM_BACKEND")
        return declared, env_backend

    def test_attention_backends_and_page_size(self):
        declared, _ = self._run()
        self.assertEqual(declared["attention_backend"], "ascend")
        self.assertEqual(declared["prefill_attention_backend"], "ascend")
        self.assertEqual(declared["decode_attention_backend"], "ascend")
        self.assertEqual(declared["page_size"], 128)
        self.assertTrue(declared["disable_custom_all_reduce"])

    def test_small_memory_tp_below_four(self):
        declared, _ = self._run(npu_mem=32 * 1024, tp_size=2)
        self.assertEqual(declared["chunked_prefill_size"], 4 * 1024)
        self.assertEqual(declared["cuda_graph_config"], {"max_bs": 16})

    def test_small_memory_tp_at_least_four(self):
        declared, _ = self._run(npu_mem=32 * 1024, tp_size=4)
        self.assertEqual(declared["cuda_graph_config"], {"max_bs": 64})

    def test_mid_memory_both_tp_buckets(self):
        declared, _ = self._run(npu_mem=64 * 1024, tp_size=2)
        self.assertEqual(declared["chunked_prefill_size"], 8 * 1024)
        self.assertEqual(declared["cuda_graph_config"], {"max_bs": 64})
        declared, _ = self._run(npu_mem=64 * 1024, tp_size=8)
        self.assertEqual(declared["cuda_graph_config"], {"max_bs": 256})

    def test_large_memory_keeps_user_values(self):
        declared, _ = self._run(
            npu_mem=1024 * 1024, page_size=64, chunked_prefill_size=1024, max_bs=8
        )
        self.assertNotIn("page_size", declared)
        self.assertNotIn("chunked_prefill_size", declared)
        self.assertNotIn("cuda_graph_config", declared)

    def test_hicache_disabled_skips_io_backend(self):
        declared, env_backend = self._run()
        self.assertNotIn("hicache_io_backend", declared)
        self.assertIsNone(env_backend)

    def test_hicache_deepseek_v4_layout(self):
        declared, env_backend = self._run(
            hierarchical=True, is_v4=True, mem_layout="layer_first"
        )
        self.assertEqual(declared["hicache_io_backend"], "kernel_ascend")
        self.assertEqual(declared["hicache_mem_layout"], "layer_first")
        # ACL is now the process-wide default instead of being forced via env.
        self.assertIsNone(env_backend)
        self.assertEqual(hm.host_memory_backend(), "acl")

    def test_hicache_mla_layout(self):
        declared, env_backend = self._run(
            offload=True, is_mla=True, mem_layout="layer_first_kv_split"
        )
        self.assertEqual(declared["hicache_mem_layout"], "layer_first_kv_split")
        self.assertIsNone(env_backend)
        self.assertEqual(hm.host_memory_backend(), "acl")
        declared, _ = self._run(offload=True, is_mla=True, mem_layout="other")
        self.assertEqual(declared["hicache_mem_layout"], "page_first_kv_split")

    def test_hicache_decoder_retraction_uses_page_first_direct(self):
        declared, env_backend = self._run(disagg_mode="decode")
        self.assertEqual(declared["hicache_io_backend"], "kernel_ascend")
        self.assertEqual(declared["hicache_mem_layout"], "page_first_direct")
        self.assertIsNone(env_backend)


class TestCallOnce(CustomTestCase):
    def test_wrapper_runs_once(self):
        calls = []

        @_call_once
        def fn(value):
            calls.append(value)
            return value * 2

        self.assertEqual(fn(1), 2)
        self.assertIsNone(fn(2))
        self.assertEqual(calls, [1])
        self.assertEqual(fn.__name__, "fn")


class TestInitNpuBackend(CustomTestCase):
    def setUp(self):
        self._saved = utils_mod.init_npu_backend.__wrapped__.__dict__.pop(
            "_has_been_called", None
        )

    def tearDown(self):
        inner = utils_mod.init_npu_backend.__wrapped__
        if self._saved is None:
            inner.__dict__.pop("_has_been_called", None)
        else:
            setattr(inner, "_has_been_called", self._saved)

    def _run(self, multimodal_present):
        lazy_call = MagicMock()
        npu = SimpleNamespace(
            set_compile_mode=MagicMock(),
            _lazy_call=lazy_call,
            config=SimpleNamespace(allow_internal_format=False),
        )
        torch_npu = types.ModuleType("torch_npu")
        setattr(torch_npu, "npu", npu)
        contrib = types.ModuleType("torch_npu.contrib")
        setattr(contrib, "transfer_to_npu", MagicMock())
        modules = {
            "torch_npu": torch_npu,
            "torch_npu.contrib": contrib,
            "sgl_kernel_npu": types.ModuleType("sgl_kernel_npu"),
        }
        if multimodal_present:
            modules["sglang.multimodal_gen"] = types.ModuleType("sglang.multimodal_gen")
        removed = "sglang.multimodal_gen" in sys.modules
        if removed and not multimodal_present:
            popped = sys.modules.pop("sglang.multimodal_gen")
        else:
            popped = None
        with (
            patch.object(utils_mod, "_is_npu", True),
            patch.dict(sys.modules, modules),
            patch.object(utils_mod, "is_ascend_950", MagicMock(return_value=False)),
        ):
            try:
                utils_mod.init_npu_backend()
            finally:
                if popped is not None:
                    sys.modules["sglang.multimodal_gen"] = popped
        return npu, lazy_call

    def test_initializes_and_defers_format(self):
        npu, lazy_call = self._run(multimodal_present=False)
        npu.set_compile_mode.assert_called_once_with(jit_compile=False)
        # Vendor-ops registration and the internal-format hook are both deferred.
        self.assertEqual(lazy_call.call_count, 2)
        callbacks = {
            callback.__name__: callback
            for callback in (c.args[0] for c in lazy_call.call_args_list)
        }
        self.assertIn("register_dsv41_vendor_ops", callbacks)
        # The deferred callback only flips the flag when not Ascend 950.
        with patch.object(utils_mod, "is_ascend_950", MagicMock(return_value=False)):
            callbacks["configure_internal_format"]()
        self.assertTrue(npu.config.allow_internal_format)

    def test_skips_transfer_hooks_for_multimodal(self):
        _, lazy_call = self._run(multimodal_present=True)
        # Vendor-ops registration always runs; the transfer/internal-format
        # hook is skipped for multimodal models.
        self.assertEqual(lazy_call.call_count, 1)
        self.assertEqual(
            lazy_call.call_args.args[0].__name__, "register_dsv41_vendor_ops"
        )

    def test_requires_npu(self):
        with (
            patch.object(utils_mod, "_is_npu", False),
            self.assertRaises(AssertionError),
        ):
            utils_mod.init_npu_backend()

    def test_warns_when_kernel_packages_missing(self):
        inner = utils_mod.init_npu_backend.__wrapped__
        inner.__dict__.pop("_has_been_called", None)
        npu = SimpleNamespace(
            set_compile_mode=MagicMock(),
            _lazy_call=MagicMock(),
            config=SimpleNamespace(),
        )
        torch_npu = types.ModuleType("torch_npu")
        setattr(torch_npu, "npu", npu)
        contrib = types.ModuleType("torch_npu.contrib")
        setattr(contrib, "transfer_to_npu", MagicMock())
        saved_kernel = sys.modules.pop("sgl_kernel_npu", None)
        saved_cann = sys.modules.pop("cann_ops_transformer", None)
        try:
            with (
                patch.object(utils_mod, "_is_npu", True),
                patch.dict(
                    sys.modules,
                    {"torch_npu": torch_npu, "torch_npu.contrib": contrib},
                ),
                # The CANN wheel is probed by the deferred vendor-ops hook,
                # which only runs on arch35.
                patch.object(utils_mod, "is_npu_arch35", MagicMock(return_value=True)),
                patch.object(utils_mod.logger, "warning") as warning,
            ):
                utils_mod.init_npu_backend()
                vendor_cb = next(
                    c.args[0]
                    for c in npu._lazy_call.call_args_list
                    if c.args[0].__name__ == "register_dsv41_vendor_ops"
                )
                vendor_cb()
            self.assertEqual(warning.call_count, 2)
            npu.set_compile_mode.assert_called_once_with(jit_compile=False)
        finally:
            if saved_kernel is not None:
                sys.modules["sgl_kernel_npu"] = saved_kernel
            if saved_cann is not None:
                sys.modules["cann_ops_transformer"] = saved_cann


class TestNzAligned(CustomTestCase):
    def test_bf16_rule(self):
        self.assertTrue(_is_nz_aligned(torch.zeros(16, 16, dtype=torch.bfloat16)))
        self.assertFalse(_is_nz_aligned(torch.zeros(15, 16, dtype=torch.bfloat16)))
        self.assertFalse(_is_nz_aligned(torch.zeros(16, 8, dtype=torch.bfloat16)))

    def test_fp8_rule(self):
        self.assertTrue(_is_nz_aligned(torch.zeros(16, 32, dtype=torch.int8)))
        self.assertFalse(_is_nz_aligned(torch.zeros(16, 16, dtype=torch.int8)))

    def test_packed_int4_rule(self):
        self.assertTrue(_is_nz_aligned(torch.zeros(16, 64, dtype=torch.uint8)))
        self.assertFalse(_is_nz_aligned(torch.zeros(16, 32, dtype=torch.uint8)))

    def test_unknown_dtype_and_rank(self):
        self.assertTrue(_is_nz_aligned(torch.zeros(3, 3, dtype=torch.float32)))
        self.assertFalse(_is_nz_aligned(torch.zeros(16, dtype=torch.bfloat16)))


class _FakeTensor:
    """Non-CPU/non-meta tensor stand-in for the format-cast gates."""

    def __init__(self, shape=(16, 16), dtype=torch.bfloat16, device="fake_npu"):
        self.shape = torch.Size(shape)
        self.dtype = dtype
        self.device = SimpleNamespace(type=device)

    def dim(self):
        return len(self.shape)


class TestNpuFormatCast(CustomTestCase):
    def _cast(self, tensor, **kwargs):
        op = MagicMock(return_value="cast")
        env = MagicMock()
        env.get.return_value = kwargs.pop("disabled", False)
        data_move = types.ModuleType("sgl_kernel_npu.operators.data_move")
        setattr(data_move, "format_cast", op)
        modules = {
            "sgl_kernel_npu": types.ModuleType("sgl_kernel_npu"),
            "sgl_kernel_npu.operators": types.ModuleType("sgl_kernel_npu.operators"),
            "sgl_kernel_npu.operators.data_move": data_move,
        }
        with (
            patch.object(utils_mod, "_is_npu", kwargs.pop("is_npu", True)),
            patch.object(
                utils_mod.envs.SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT, "get", env.get
            ),
            patch.dict(sys.modules, modules),
        ):
            out = npu_format_cast(tensor, **kwargs)
        return out, op

    def test_returns_input_off_npu_and_when_disabled(self):
        tensor = torch.zeros(16, 16)
        self.assertIs(self._cast(tensor, is_npu=False)[0], tensor)
        self.assertIs(self._cast(tensor, disabled=True)[0], tensor)

    def test_returns_input_for_cpu_and_meta(self):
        cpu = torch.zeros(16, 16)
        self.assertIs(self._cast(cpu)[0], cpu)
        meta = torch.empty(16, 16, device="meta")
        self.assertIs(self._cast(meta)[0], meta)

    def test_packed_fp4_passes_customize_dtype(self):
        out, op = self._cast(_FakeTensor(), customize_dtype=torch.uint8)
        self.assertEqual(out, "cast")
        self.assertEqual(op.call_args.kwargs["customize_dtype"], torch.uint8)

    def test_unaligned_falls_back_to_nd(self):
        out, op = self._cast(_FakeTensor(shape=(3, 3)))
        self.assertIsInstance(out, _FakeTensor)
        op.assert_not_called()

    def test_aligned_casts_with_nz_format(self):
        out, op = self._cast(_FakeTensor())
        self.assertEqual(out, "cast")
        self.assertEqual(op.call_args.args[1], NPUACLFormat.ACL_FORMAT_FRACTAL_NZ.value)

    def test_non_nz_format_skips_alignment_check(self):
        out, op = self._cast(
            _FakeTensor(shape=(3, 3)), acl_format=NPUACLFormat.ACL_FORMAT_ND
        )
        self.assertEqual(out, "cast")
        op.assert_called_once()


class TestStreams(CustomTestCase):
    def tearDown(self):
        set_share_stream(None)
        set_routed_stream(None)

    def test_get_set_share_stream(self):
        self.assertIsNone(get_share_stream())
        stream = object()
        set_share_stream(stream)
        self.assertIs(get_share_stream(), stream)

    def test_get_set_routed_stream(self):
        self.assertIsNone(get_routed_stream())
        stream = object()
        set_routed_stream(stream)
        self.assertIs(get_routed_stream(), stream)

    def test_wait_share_stream_is_noop_without_stream(self):
        fake = SimpleNamespace(current_stream=MagicMock())
        with patch.object(torch, "get_device_module", MagicMock(return_value=fake)):
            wait_share_stream()
        fake.current_stream.assert_not_called()

    def test_wait_share_stream_waits(self):
        current = MagicMock()
        fake = SimpleNamespace(current_stream=MagicMock(return_value=current))
        stream = SimpleNamespace(wait_stream=MagicMock())
        set_share_stream(stream)
        with patch.object(torch, "get_device_module", MagicMock(return_value=fake)):
            wait_share_stream()
        current.wait_stream.assert_called_once_with(stream)

    def test_wait_routed_stream_waits(self):
        current = MagicMock()
        fake = SimpleNamespace(current_stream=MagicMock(return_value=current))
        stream = SimpleNamespace(wait_stream=MagicMock())
        set_routed_stream(stream)
        with patch.object(torch, "get_device_module", MagicMock(return_value=fake)):
            wait_routed_stream()
        current.wait_stream.assert_called_once_with(stream)

    def test_wait_routed_stream_is_noop_without_stream(self):
        fake = SimpleNamespace(current_stream=MagicMock())
        with patch.object(torch, "get_device_module", MagicMock(return_value=fake)):
            wait_routed_stream()
        fake.current_stream.assert_not_called()

    def test_indexer_weight_stream_is_cached(self):
        saved = utils_mod.indexer_weight_stream
        utils_mod.indexer_weight_stream = None
        stream = object()
        fake_npu = SimpleNamespace(Stream=MagicMock(return_value=stream))
        try:
            with patch.object(torch, "npu", fake_npu, create=True):
                self.assertIs(get_indexer_weight_stream(), stream)
                self.assertIs(get_indexer_weight_stream(), stream)
            fake_npu.Stream.assert_called_once()
        finally:
            utils_mod.indexer_weight_stream = saved


class _FakeStreamContext:
    def __init__(self, module):
        self.module = module

    def __enter__(self):
        self.module.entered = True
        return self

    def __exit__(self, *exc):
        return False


class TestProcessExpert(CustomTestCase):
    def tearDown(self):
        set_share_stream(None)
        set_routed_stream(None)

    def test_process_shared_expert_creates_stream(self):
        stream = SimpleNamespace(wait_stream=MagicMock())
        module = SimpleNamespace(
            current_stream=MagicMock(return_value="cur"),
            Stream=MagicMock(return_value=stream),
            stream=MagicMock(),
        )
        module.stream.return_value = _FakeStreamContext(module)
        with patch.object(torch, "get_device_module", MagicMock(return_value=module)):
            out = process_shared_expert(torch.zeros(2), lambda x: "shared")
        self.assertEqual(out, "shared")
        self.assertIs(get_share_stream(), stream)
        stream.wait_stream.assert_called_once_with("cur")
        module.stream.assert_called_once_with(stream)
        self.assertTrue(module.entered)

    def test_process_routed_expert_passes_topk(self):
        stream = SimpleNamespace(wait_stream=MagicMock())
        module = SimpleNamespace(
            current_stream=MagicMock(return_value="cur"),
            Stream=MagicMock(return_value=stream),
            stream=MagicMock(),
        )
        module.stream.return_value = _FakeStreamContext(module)
        with patch.object(torch, "get_device_module", MagicMock(return_value=module)):
            out = process_routed_expert(
                torch.zeros(2), "topk", lambda x, topk: f"routed-{topk}"
            )
        self.assertEqual(out, "routed-topk")
        self.assertIs(get_routed_stream(), stream)
        stream.wait_stream.assert_called_once_with("cur")

    def test_reuses_existing_streams(self):
        stream = SimpleNamespace(wait_stream=MagicMock())
        module = SimpleNamespace(
            current_stream=MagicMock(return_value="cur"),
            Stream=MagicMock(),
            stream=MagicMock(),
        )
        module.stream.return_value = _FakeStreamContext(module)
        set_share_stream(stream)
        set_routed_stream(stream)
        with patch.object(torch, "get_device_module", MagicMock(return_value=module)):
            process_shared_expert(torch.zeros(2), lambda x: "s")
            process_routed_expert(torch.zeros(2), "t", lambda x, t: "r")
        # No new streams are allocated once one is cached.
        module.Stream.assert_not_called()


class TestZbal(CustomTestCase):
    def setUp(self):
        self._gva = utils_mod.gva_is_inited
        utils_mod.gva_is_inited = False

    def tearDown(self):
        utils_mod.gva_is_inited = self._gva

    def _zbal_module(self, mix=False, init_ret=1):
        module = types.ModuleType("zbal")
        setattr(module, "is_mix_alloc", MagicMock(return_value=mix))
        setattr(module, "switch_to_allocator", MagicMock())
        setattr(module, "zbal_init", MagicMock(return_value=init_ret))
        return module

    def test_disabled_returns_one(self):
        with patch.object(
            utils_mod.envs.SGLANG_ZBAL_LOCAL_MEM_SIZE, "get", MagicMock(return_value=0)
        ):
            self.assertEqual(init_zbal(1, 0, 0), 1)

    def test_mix_alloc_switches_allocator(self):
        module = self._zbal_module(mix=True)
        with (
            patch.object(
                utils_mod.envs.SGLANG_ZBAL_LOCAL_MEM_SIZE,
                "get",
                MagicMock(return_value=512),
            ),
            patch.dict(sys.modules, {"zbal": module}),
        ):
            self.assertEqual(init_zbal(2, 0, 0), 1)
        module.switch_to_allocator.assert_called_once()

    def test_plain_init_with_bootstrap_url(self):
        module = self._zbal_module(init_ret=1)
        with (
            patch.object(
                utils_mod.envs.SGLANG_ZBAL_LOCAL_MEM_SIZE,
                "get",
                MagicMock(return_value=512),
            ),
            patch.object(
                utils_mod.envs.SGLANG_ZBAL_BOOTSTRAP_URL,
                "get",
                MagicMock(return_value="tcp://x"),
            ),
            patch.dict(sys.modules, {"zbal": module}),
        ):
            self.assertEqual(init_zbal(2, 0, 1), 1)
        self.assertEqual(module.zbal_init.call_args.kwargs.get("ip_port"), "tcp://x")
        self.assertTrue(utils_mod.gva_is_inited)

    def test_failed_init_exits(self):
        module = self._zbal_module(init_ret=0)
        with (
            patch.object(
                utils_mod.envs.SGLANG_ZBAL_LOCAL_MEM_SIZE,
                "get",
                MagicMock(return_value=512),
            ),
            patch.object(
                utils_mod.envs.SGLANG_ZBAL_BOOTSTRAP_URL,
                "get",
                MagicMock(return_value=None),
            ),
            patch.dict(sys.modules, {"zbal": module}),
            self.assertRaises(SystemExit),
        ):
            init_zbal(2, 0, 0)

    def test_lazy_init_requires_mix_alloc(self):
        module = self._zbal_module(mix=False)
        with patch.dict(sys.modules, {"zbal": module}):
            self.assertEqual(lazy_init_zbal_gva_mem("cpu", 0, 0, 1), 1)

    def test_lazy_init_computes_and_aligns_gva(self):
        module = self._zbal_module(mix=True, init_ret=1)
        device_mod = types.ModuleType("sglang.srt.utils.device")
        setattr(device_mod, "get_available_gpu_memory", MagicMock(return_value=50.0))
        with (
            patch.dict(sys.modules, {"zbal": module}),
            patch.dict(sys.modules, {"sglang.srt.utils.device": device_mod}),
            patch.object(
                utils_mod.envs.SGLANG_ZBAL_LOCAL_MEM_SIZE,
                "get",
                MagicMock(return_value=12288),
            ),
            patch.object(
                utils_mod.envs.SGLANG_ZBAL_BOOTSTRAP_URL,
                "get",
                MagicMock(return_value=None),
            ),
        ):
            self.assertEqual(lazy_init_zbal_gva_mem("cpu", 0, 0, 1), 1)
        requested = module.zbal_init.call_args.args[3]
        self.assertEqual(requested % (128 * 1024**2), 0)
        self.assertTrue(utils_mod.gva_is_inited)

    def test_lazy_init_uses_bootstrap_url(self):
        module = self._zbal_module(mix=True, init_ret=1)
        device_mod = types.ModuleType("sglang.srt.utils.device")
        setattr(device_mod, "get_available_gpu_memory", MagicMock(return_value=50.0))
        with (
            patch.dict(sys.modules, {"zbal": module}),
            patch.dict(sys.modules, {"sglang.srt.utils.device": device_mod}),
            patch.object(
                utils_mod.envs.SGLANG_ZBAL_LOCAL_MEM_SIZE,
                "get",
                MagicMock(return_value=12288),
            ),
            patch.object(
                utils_mod.envs.SGLANG_ZBAL_BOOTSTRAP_URL,
                "get",
                MagicMock(return_value="tcp://z"),
            ),
        ):
            lazy_init_zbal_gva_mem("cpu", 0, 0, 1)
        self.assertEqual(module.zbal_init.call_args.kwargs.get("ip_port"), "tcp://z")

    def test_lazy_init_failure_exits(self):
        module = self._zbal_module(mix=True, init_ret=0)
        device_mod = types.ModuleType("sglang.srt.utils.device")
        setattr(device_mod, "get_available_gpu_memory", MagicMock(return_value=50.0))
        with (
            patch.dict(sys.modules, {"zbal": module}),
            patch.dict(sys.modules, {"sglang.srt.utils.device": device_mod}),
            patch.object(
                utils_mod.envs.SGLANG_ZBAL_LOCAL_MEM_SIZE,
                "get",
                MagicMock(return_value=12288),
            ),
            patch.object(
                utils_mod.envs.SGLANG_ZBAL_BOOTSTRAP_URL,
                "get",
                MagicMock(return_value=None),
            ),
            self.assertRaises(SystemExit),
        ):
            lazy_init_zbal_gva_mem("cpu", 0, 0, 1)
        # gva_is_inited is set before the failure exit check.
        self.assertTrue(utils_mod.gva_is_inited)

    def test_lazy_init_rejects_double_init(self):
        module = self._zbal_module(mix=True)
        device_mod = types.ModuleType("sglang.srt.utils.device")
        setattr(device_mod, "get_available_gpu_memory", MagicMock(return_value=50.0))
        utils_mod.gva_is_inited = True
        with (
            patch.dict(sys.modules, {"zbal": module}),
            patch.dict(sys.modules, {"sglang.srt.utils.device": device_mod}),
            patch.object(
                utils_mod.envs.SGLANG_ZBAL_LOCAL_MEM_SIZE,
                "get",
                MagicMock(return_value=12288),
            ),
            patch.object(
                utils_mod.envs.SGLANG_ZBAL_BOOTSTRAP_URL,
                "get",
                MagicMock(return_value=None),
            ),
            self.assertRaises(AssertionError),
        ):
            lazy_init_zbal_gva_mem("cpu", 0, 0, 1)


if __name__ == "__main__":
    unittest.main()

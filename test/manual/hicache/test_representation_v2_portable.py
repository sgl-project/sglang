"""Run without torch/GPU: python test/manual/hicache/test_representation_v2_portable.py.

Exercises real descriptor code and extracted SGLang key-building functions.
Tensor metadata and storage are test doubles; this is not an inference test.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import math
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRT = ROOT / "python/sglang/srt"
spec = importlib.util.spec_from_file_location(
    "cache_representation", SRT / "mem_cache/cache_representation.py"
)
identity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(identity)


def extract_function(path, name, env, *, strip_imports=False):
    tree = ast.parse((SRT / path).read_text(encoding="utf-8"))
    node = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name
    )
    node.decorator_list = []
    if strip_imports:
        # Replace heavy optional imports with explicit dependency doubles.
        node.body = [
            n for n in node.body if not isinstance(n, (ast.Import, ast.ImportFrom))
        ]
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__",
                names=[ast.alias(name="annotations")],
                level=0,
            ),
            node,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    exec(compile(module, path, "exec"), env)
    return env[name]


class DType:
    def __str__(self):
        return "torch.float8_e4m3fn"


class Buffer:
    def __init__(self, shape, dtype="torch.bfloat16"):
        self.shape = tuple(shape)
        self.dtype = dtype

    def stride(self):
        result = []
        n = 1
        for dim in reversed(self.shape):
            result.append(n)
            n *= max(dim, 1)
        return tuple(reversed(result))

    def item(self):
        raise AssertionError("State contents must not be read for format identity")


def pool(*, capacity=8, dtype="torch.float32", layout="page_first"):
    return types.SimpleNamespace(
        layout=layout,
        page_size=1,
        temporal_buffer=Buffer((capacity, 2, 1, 4, 8, 8), dtype),
        conv_buffer=[Buffer((capacity, 2, 1, 48, 3))],
        slot_state_buffers=[],
        temporal_state_elem_size=4 * 8 * 8,
    )


def state_descriptor(host=None, *, name="mamba", layers=(1, 3)):
    return identity.native_linear_state_descriptor(
        host or pool(), pool_name=name, layer_ids=layers
    )


def calibration(value=0.25, *, host_value=None):
    value = float(value)
    host_value = value if host_value is None else float(host_value)
    return identity.calibration_fingerprint(
        [
            {
                "layer_id": 0,
                "module": "layers.0.attn",
                "scales": [("k_scale", value.hex(), host_value.hex())],
            }
        ],
        dtype="fp8_e4m3",
    )


class DescriptorTests(unittest.TestCase):
    def test_scalar_defaults_and_validation(self):
        self.assertEqual(identity.scalar_scale(None), 1.0)
        self.assertEqual(identity.scalar_scale(0.25), 0.25)
        for value in (0, -1, math.nan, math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                identity.scalar_scale(value)

    def test_non_scalar_rejected(self):
        with self.assertRaises(ValueError):
            identity.scalar_scale(types.SimpleNamespace(numel=lambda: 2))

    def test_scalar_tensor_protocol(self):
        class Scalar:
            def numel(self):
                return 1

            def detach(self):
                return self

            def cpu(self):
                return self

            def item(self):
                return 0.5

        self.assertEqual(identity.scalar_scale(Scalar()), 0.5)

    def test_calibration_changes_on_device_or_host_value(self):
        self.assertEqual(calibration(), calibration())
        self.assertNotEqual(calibration(), calibration(0.5))
        self.assertNotEqual(calibration(), calibration(host_value=0.5))

    def test_calibration_order_is_canonical(self):
        rows = [{"layer_id": i, "module": f"layers.{i}", "scales": []} for i in (1, 0)]
        self.assertEqual(
            identity.calibration_fingerprint(rows, dtype="fp8_e4m3"),
            identity.calibration_fingerprint(reversed(rows), dtype="fp8_e4m3"),
        )
        with self.assertRaises(ValueError):
            identity.calibration_fingerprint([], dtype="fp8_e4m3")

    def test_state_capacity_is_not_identity(self):
        self.assertEqual(
            state_descriptor(pool(capacity=8)), state_descriptor(pool(capacity=1024))
        )

    def test_transfer_method_is_not_object_byte_order(self):
        self.assertEqual(
            state_descriptor(), state_descriptor(pool(layout="page_first_direct"))
        )

    def test_state_dtype_shape_layers_conv_and_extras_are_identity(self):
        original = state_descriptor()
        alternatives = []
        alternatives.append(state_descriptor(pool(dtype="torch.bfloat16")))
        alternatives.append(state_descriptor(pool(dtype="torch.float16")))
        alternatives.append(state_descriptor(layers=(2, 4)))
        alternatives.append(state_descriptor(name="other-state"))
        host = pool()
        host.temporal_buffer = Buffer((8, 2, 1, 4, 16, 8), "torch.float32")
        alternatives.append(state_descriptor(host))
        host = pool()
        host.conv_buffer = [Buffer((8, 2, 1, 48, 3), "torch.float16")]
        alternatives.append(state_descriptor(host))
        host = pool()
        host.conv_buffer.append(Buffer((8, 2, 1, 8, 3)))
        alternatives.append(state_descriptor(host))
        host = pool()
        host.slot_state_buffers = [Buffer((8, 4), "torch.int32")]
        alternatives.append(state_descriptor(host))
        for changed in alternatives:
            self.assertNotEqual(original, changed)
            self.assertNotEqual(
                identity.representation_fingerprint(None, [original]),
                identity.representation_fingerprint(None, [changed]),
            )

    def test_quantized_state_and_unknown_layout_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "not implemented"):
            state_descriptor(pool(dtype="torch.int8"))
        with self.assertRaises(ValueError):
            state_descriptor(pool(layout="layer_first"))

    def test_dense_without_calibration_preserves_namespace(self):
        self.assertIsNone(identity.representation_fingerprint(None))

    def test_combined_identity_and_canonical_pool_order(self):
        a, b = state_descriptor(), state_descriptor(name="state2")
        self.assertEqual(
            identity.representation_fingerprint(calibration(), [a, b]),
            identity.representation_fingerprint(calibration(), [b, a]),
        )
        self.assertNotEqual(
            identity.representation_fingerprint(calibration(), [a]),
            identity.representation_fingerprint(calibration(0.5), [a]),
        )
        with self.assertRaises(ValueError):
            identity.representation_fingerprint(None, [a, copy.deepcopy(a)])

    def test_topology_guard(self):
        sizes = dict(tp_size=1, pp_size=1, cp_size=1, dcp_size=1)
        identity.validate_representation_topology(**sizes)
        for axis in sizes:
            changed = {**sizes, axis: 2}
            with self.subTest(axis=axis), self.assertRaises(ValueError):
                identity.validate_representation_topology(**changed)


class CollectorWiringTests(unittest.TestCase):
    def test_real_model_collector(self):
        class Attention:
            layer_id = 0
            k_scale = 0.25
            v_scale = 0.25
            k_scale_float = 0.25
            v_scale_float = 0.25

        env = dict(
            RadixAttention=Attention,
            scalar_scale=identity.scalar_scale,
            calibration_fingerprint=identity.calibration_fingerprint,
        )
        collect = extract_function(
            "model_executor/model_runner_components/load_model_utils.py",
            "get_kv_cache_scale_fingerprint",
            env,
        )
        a, b = Attention(), Attention()
        model = lambda layer: types.SimpleNamespace(
            named_modules=lambda: [("attn", layer)]
        )
        self.assertEqual(
            collect(model(a), kv_cache_dtype="fp8_e4m3"),
            collect(model(b), kv_cache_dtype="fp8_e4m3"),
        )
        b.k_scale = b.k_scale_float = 0.5
        self.assertNotEqual(
            collect(model(a), kv_cache_dtype="fp8_e4m3"),
            collect(model(b), kv_cache_dtype="fp8_e4m3"),
        )
        self.assertIsNone(collect(model(a), kv_cache_dtype="bfloat16"))

    def controller_fixture(self):
        class NativeHost:
            pass

        class StateInfo:
            pass

        host = NativeHost()
        host.__dict__.update(pool().__dict__)
        info = types.SimpleNamespace(buffer_info=StateInfo(), layer_ids=(1, 3))
        entry = types.SimpleNamespace(
            name="mamba",
            host_pool=host,
            device_pool=types.SimpleNamespace(get_device_pool_infos=lambda: (info,)),
        )
        parallel = types.SimpleNamespace(
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_dcp_size=1,
            attn_dcp_rank=0,
        )
        env = dict(
            torch=types.SimpleNamespace(dtype=DType),
            normalize_dtype=lambda dtype: str(dtype).removeprefix("torch."),
            MambaPoolHost=NativeHost,
            MambaStateBufferInfo=StateInfo,
            native_linear_state_descriptor=identity.native_linear_state_descriptor,
            representation_fingerprint=identity.representation_fingerprint,
            validate_representation_topology=identity.validate_representation_topology,
            get_parallel=lambda: parallel,
            is_dp_attention_enabled=lambda: False,
            KVLayoutView=type("KVLayoutView", (), {}),
            MLAKVView=type("MLAKVView", (), {}),
            DeepSeekV4TokenToKVPool=type("DeepSeekV4TokenToKVPool", (), {}),
            HiCacheStorageConfig=types.SimpleNamespace,
            logger=types.SimpleNamespace(info=lambda *args: None),
        )
        source = "managers/cache_controller.py"
        extract_function(source, "storage_model_name", env)
        collect = extract_function(
            source, "_linear_state_descriptors", env, strip_imports=True
        )
        env["HiCacheController"] = types.SimpleNamespace(
            _linear_state_descriptors=collect
        )
        generate = extract_function(
            source, "_generate_storage_config", env, strip_imports=True
        )
        controller = types.SimpleNamespace(
            kv_cache_scale_fingerprint=calibration(),
            mem_pool_host=types.SimpleNamespace(entries=[entry], layout="page_first"),
            mem_pool_device=types.SimpleNamespace(dtype=DType()),
            storage_host_pool=types.SimpleNamespace(storage_format_tag=None),
            enable_storage_metrics=False,
            page_size=64,
            get_attn_cp_rank_and_size=lambda: (0, 1),
            _build_unified_plan=lambda *args: None,
        )
        return generate, controller, host, parallel

    def test_real_controller_composes_calibration_and_linear_identity(self):
        generate, controller, host, _ = self.controller_fixture()
        first = generate(controller, "same-model")
        self.assertIn(controller.cache_representation_fingerprint, first.model_name)
        self.assertEqual(
            first.model_name, generate(controller, "same-model").model_name
        )
        controller.kv_cache_scale_fingerprint = calibration(0.5)
        second = generate(controller, "same-model")
        self.assertNotEqual(first.model_name, second.model_name)
        host.temporal_buffer.dtype = "torch.bfloat16"
        third = generate(controller, "same-model")
        self.assertNotEqual(second.model_name, third.model_name)

    def test_real_controller_rejects_unsupported_topology(self):
        generate, controller, _, parallel = self.controller_fixture()
        parallel.tp_size = 2
        with self.assertRaisesRegex(ValueError, "TP=PP=CP=DCP=1"):
            generate(controller, "same-model")


class KeyIntegrationTests(unittest.TestCase):
    def setUp(self):
        env = {
            "torch": types.SimpleNamespace(dtype=DType),
            "normalize_dtype": lambda dtype: str(dtype).removeprefix("torch."),
            "DevicePoolEntry": type("DevicePoolEntry", (), {}),
            "PoolName": types.SimpleNamespace(KV="kv", MAMBA="mamba"),
        }
        self.name_fn = extract_function(
            "managers/cache_controller.py", "storage_model_name", env
        )
        backend = "mem_cache/storage/mooncake_store/mooncake_store.py"
        self.tag_fn = extract_function(backend, "_tag_keys", env)
        self.state_keys_fn = extract_function(
            backend, "_get_hybrid_page_component_keys", env
        )

    def keys(self, fingerprint):
        namespace = self.name_fn(
            "same-model",
            types.SimpleNamespace(storage_format_tag=None),
            DType(),
            cache_representation_fingerprint=fingerprint,
        )
        backend = types.SimpleNamespace(
            config_prefix=namespace,
            unified_suffixes=None,
            mha_suffix="0",
            registered_pools={"mamba": pool()},
        )
        raw, count = self.state_keys_fn(
            backend, ["same-prefix-hash"], types.SimpleNamespace(name="mamba")
        )
        self.assertEqual(count, 2)
        return self.tag_fn(backend, raw)

    def test_changed_static_scale_also_isolates_linear_objects(self):
        state = state_descriptor()
        a = self.keys(identity.representation_fingerprint(calibration(), [state]))
        b = self.keys(identity.representation_fingerprint(calibration(0.5), [state]))
        self.assertTrue(set(a).isdisjoint(b))
        self.assertTrue(any(key.endswith("_temporal") for key in a))
        self.assertTrue(any(key.endswith("_conv_0") for key in a))

    def test_real_key_functions_write_and_fresh_read_namespace(self):
        a = identity.representation_fingerprint(None, [state_descriptor()])
        b = identity.representation_fingerprint(
            None, [state_descriptor(pool(dtype="torch.bfloat16"))]
        )
        with tempfile.TemporaryDirectory() as root:
            for key in self.keys(a):
                (Path(root) / key).write_bytes(b"writer-A-state")
            for key in self.keys(a):
                self.assertEqual((Path(root) / key).read_bytes(), b"writer-A-state")
            for key in self.keys(b):
                self.assertFalse((Path(root) / key).exists())
            for key in self.keys(None):
                self.assertFalse((Path(root) / key).exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)

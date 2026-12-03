"""CPU tests of production QSA wiring with accelerator operations mocked.

Extract the named production functions so the tests do not import GPU kernels.
These tests cover orchestration, not numerical GPU parity or graph allocation.
"""

import ast
import copy
import sys
import types
import unittest
import weakref
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[4]
SRT = ROOT / "python/sglang/srt"
FP8 = "layers/quantization/fp8_utils.py"
MODEL = "models/qwen4_exp.py"
INDEXER = "layers/attention/qsa/qsa_indexer.py"
SCHEME = "layers/quantization/quark/schemes/quark_w8a8_fp8.py"


def load_function(relative, name, namespace):
    tree = ast.parse((SRT / relative).read_text(encoding="utf-8"))
    functions = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    if len(functions) != 1:
        raise ValueError(f"Expected one production function named {name}")
    function = copy.deepcopy(functions[0])
    function.decorator_list = []
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            function,
        ],
        type_ignores=[],
    )
    exec(
        compile(ast.fix_missing_locations(module), str(SRT / relative), "exec"),
        namespace,
    )
    return namespace[name]


class TestQSASharedFp8Wiring(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.ns = {"torch": torch}
        self.num_rows = load_function(FP8, "linear_input_num_rows", self.ns)
        self.narrow = load_function(FP8, "narrow_linear_input", self.ns)
        self.lora = types.SimpleNamespace(enable_lora=False, lora_paths=[])
        self.backend = types.SimpleNamespace(
            should_reuse_mtp_sparse_indices=Mock(return_value=False)
        )
        runtime = types.ModuleType("sglang.srt.runtime_context")
        runtime.get_lora = Mock(return_value=self.lora)
        glue = types.ModuleType("sglang.srt.layers.attention.qsa.glue")
        glue.resolve_qsa_sparse_backend = lambda backend: backend
        self.module_patch = patch.dict(
            sys.modules, {runtime.__name__: runtime, glue.__name__: glue}
        )
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)
        self.quantize = Mock(
            side_effect=lambda x: (
                x.to(torch.float8_e4m3fn),
                torch.ones((x.shape[0], 1)),
            )
        )
        self.capability = Mock(return_value=True)
        self.ns.update(
            accepts_prequantized_per_token_input=self.capability,
            get_attn_backend=lambda: self.backend,
            quantize_per_token_fp8_activation=self.quantize,
        )
        self.prepare = load_function(MODEL, "_prepare_shared_qsa_input", self.ns)
        self.layer = types.SimpleNamespace(
            is_qsa=True,
            _qsa_shared_fp8_enabled=True,
            _qsa_shared_fp8_ok=None,
            qkv_proj=object(),
            indexer=types.SimpleNamespace(index_qk_proj=object()),
        )
        self.x = torch.randn((4, 16), dtype=torch.bfloat16)
        self.batch = types.SimpleNamespace(
            forward_mode=types.SimpleNamespace(is_extend=lambda: True)
        )

    def test_fixed_capabilities_checked_once_after_first_forward(self):
        self.assertIsNone(self.layer._qsa_shared_fp8_ok)
        for _ in range(3):
            self.assertIsInstance(self.prepare(self.layer, self.x, self.batch), tuple)
        self.assertEqual(self.capability.call_count, 2)
        self.assertEqual(self.quantize.call_count, 3)
        self.assertEqual(self.backend.should_reuse_mtp_sparse_indices.call_count, 3)

    def test_disabled_or_non_qsa_never_quantizes(self):
        for field in ("is_qsa", "_qsa_shared_fp8_enabled"):
            with self.subTest(field=field), patch.object(self.layer, field, False):
                self.assertIs(self.prepare(self.layer, self.x, self.batch), self.x)
        self.capability.assert_not_called()
        self.quantize.assert_not_called()

    def test_unsupported_inputs_preserve_original(self):
        for x in (
            self.x.float(),
            self.x[:0],
            self.x.unsqueeze(0),
            self.x[:, ::2],
            (self.x, torch.ones((4, 1))),
        ):
            with self.subTest(shape=str(getattr(x, "shape", "tuple"))):
                self.assertIs(self.prepare(self.layer, x, self.batch), x)
        self.quantize.assert_not_called()

    def test_compiled_input_preserves_original(self):
        with patch("torch.compiler.is_compiling", return_value=True):
            self.assertIs(self.prepare(self.layer, self.x, self.batch), self.x)
        self.capability.assert_not_called()

    def test_lora_and_missing_capability_disable_sharing(self):
        for enabled, paths, capability in (
            (True, [], True),
            (False, ["adapter"], True),
            (False, [], False),
        ):
            with self.subTest(enabled=enabled, paths=paths, capability=capability):
                self.layer._qsa_shared_fp8_ok = None
                self.lora.enable_lora, self.lora.lora_paths = enabled, paths
                self.capability.return_value = capability
                self.assertIs(self.prepare(self.layer, self.x, self.batch), self.x)
        self.quantize.assert_not_called()

    def test_mtp_reuse_is_checked_for_each_batch(self):
        self.prepare(self.layer, self.x, self.batch)
        self.backend.should_reuse_mtp_sparse_indices.return_value = True
        self.assertIs(self.prepare(self.layer, self.x, self.batch), self.x)
        self.backend.should_reuse_mtp_sparse_indices.return_value = False
        self.assertIsInstance(self.prepare(self.layer, self.x, self.batch), tuple)
        self.assertEqual(self.capability.call_count, 2)
        self.assertEqual(self.quantize.call_count, 2)

    def test_row_slicing_keeps_both_storage_views(self):
        shared = self.quantize(self.x)
        for x in (self.x, shared):
            for rows in (0, 1, 4):
                narrowed = self.narrow(x, rows)
                self.assertEqual(self.num_rows(narrowed), rows)
                if isinstance(x, tuple):
                    for original, view in zip(x, narrowed):
                        self.assertEqual(
                            original.untyped_storage().data_ptr(),
                            view.untyped_storage().data_ptr(),
                        )
                else:
                    self.assertEqual(
                        x.untyped_storage().data_ptr(),
                        narrowed.untyped_storage().data_ptr(),
                    )
            for rows in (-1, 5):
                with self.assertRaises(ValueError):
                    self.narrow(x, rows)

    def test_break_bridge_uses_physical_rows_and_zeroes_padding(self):
        self.ns["get_tc_piecewise_forward_context"] = lambda: types.SimpleNamespace(
            forward_batch=self.batch
        )
        bridge = load_function(MODEL, "_breakable_qsa_indexer", self.ns)
        topk = torch.tensor([[7, 8], [9, 10]], dtype=torch.int32)
        self.layer._compute_qsa_topk_indices_eager = Mock(return_value=topk)
        self.layer._qsa_prefill_topk_bridges = []
        shared = self.quantize(self.x)
        bridge(self.layer, shared, torch.arange(4), None)
        output = self.layer._qsa_prefill_topk_bridges[0]
        self.assertEqual(output.shape, (4, 2))
        self.assertTrue(torch.equal(output[:2], topk))
        self.assertEqual(output[2:].count_nonzero(), 0)
        output.fill_(99)
        bridge(self.layer, self.narrow(shared, 3), torch.arange(3), output[:3])
        self.assertEqual(output[2].count_nonzero(), 0)

    def test_break_caller_passes_tuple_without_container(self):
        shared = self.quantize(self.x)
        self.layer._qsa_prefill_topk_bridges = [torch.zeros((8, 2), dtype=torch.int32)]
        broken = Mock()
        self.ns.update(
            is_in_breakable_cuda_graph=lambda: True,
            _current_capture_var=types.SimpleNamespace(get=lambda: None),
            _breakable_qsa_indexer=broken,
        )
        call = load_function(MODEL, "_compute_qsa_topk_indices", self.ns)
        output = call(self.layer, shared, torch.arange(4), self.batch)
        self.assertEqual(output.shape, (4, 2))
        self.assertIs(broken.call_args.kwargs["hidden_states"], shared)

    def test_indexer_trims_data_and_scales_before_projection(self):
        self.ns["is_gfx95_supported"] = lambda: False
        forward = load_function(INDEXER, "_forward_impl", self.ns)
        mode = types.SimpleNamespace(
            is_decode=lambda: True,
            is_target_verify=lambda: False,
            is_draft_extend_v2=lambda: False,
        )
        batch = types.SimpleNamespace(forward_mode=mode)
        metadata = types.SimpleNamespace(
            decode_logical_positions=torch.arange(3),
            get_token_to_batch_idx=lambda: torch.zeros(3, dtype=torch.int32),
            pending_ring_slots=torch.arange(3),
            prefill_tp_layout=None,
            token_to_kv_pool=None,
            defer_block_expansion=False,
            get_decode_mqa_inputs=lambda layer_id: (None, None, None, 16),
            get_seqlens_int32=lambda: torch.ones(3, dtype=torch.int32),
        )
        seen = []
        indexer = types.SimpleNamespace(index_n_heads=1, layer_id=0)
        indexer.project_qk = lambda x, *args, **kwargs: (
            seen.append(x) or torch.ones((3, 1, 4)),
            torch.ones((3, 1, 4)),
            False,
        )
        indexer.update_key_state_and_compress = Mock()
        selected = torch.tensor([[1], [2], [3]])
        indexer.select_decode_tokens = Mock(return_value=selected)
        for x in (self.x, self.quantize(self.x)):
            self.assertIs(
                forward(indexer, x, torch.arange(4), batch, metadata), selected
            )
            projected = seen[-1]
            self.assertEqual(self.num_rows(projected), 3)
            if isinstance(x, tuple):
                self.assertEqual(projected[1].shape, (3, 1))
                self.assertEqual(projected[0].data_ptr(), x[0].data_ptr())
            with self.assertRaisesRegex(ValueError, "shorter than the request mapping"):
                forward(indexer, self.narrow(x, 2), torch.arange(4), batch, metadata)

    def test_unquantized_query_slice_rejects_prequantized_input(self):
        class Unquantized:
            pass

        self.ns["UnquantizedLinearMethod"] = Unquantized
        project = load_function(INDEXER, "project_qk", self.ns)
        indexer = types.SimpleNamespace(
            index_n_heads=1,
            index_head_dim=4,
            index_qk_proj=types.SimpleNamespace(quant_method=Unquantized()),
        )
        with self.assertRaisesRegex(AssertionError, "ordinary tensor input"):
            project(
                indexer, self.quantize(self.x), torch.arange(4), query_slice=slice(2)
            )

    def test_context_parallel_projection_trims_both_local_views(self):
        self.ns.update(
            get_cp_strategy=lambda: types.SimpleNamespace(kind="zigzag"),
            ContextParallelStrategyKind=types.SimpleNamespace(ZIGZAG="zigzag"),
            cp_shard_position_ids=lambda x, batch: x[:3],
            cp_shard_hidden_states=lambda x, batch: x[:3],
            cp_materialize_global_token_order=lambda x, batch: x,
        )
        forward = load_function(INDEXER, "forward_cuda_cp", self.ns)
        batch = types.SimpleNamespace(
            attn_cp_metadata=types.SimpleNamespace(
                total_q_prev_tokens=2, total_q_next_tokens=1
            ),
            positions=torch.arange(6),
        )
        metadata = types.SimpleNamespace(
            get_token_to_batch_idx=lambda: torch.zeros(6, dtype=torch.int32),
            token_to_kv_pool=None,
            pending_ring_slots=torch.arange(3),
            get_prefill_mqa_inputs=lambda *args, **kwargs: (
                None,
                torch.zeros(3),
                torch.ones(3),
                torch.tensor([6]),
            ),
            prefill_max_row_keys=lambda seq_lens: 6,
        )
        seen = []
        indexer = types.SimpleNamespace(index_kv_heads=1, index_head_dim=4, layer_id=0)
        indexer.project_qk = lambda x, *args, **kwargs: (
            seen.append(x) or torch.ones((3, 1, 4)),
            torch.ones((3, 1, 4)),
            False,
        )
        indexer.update_key_state_and_compress = Mock()
        selected = object()
        indexer.select_prefill_tokens = Mock(return_value=selected)
        shared = self.quantize(self.x)
        self.assertIs(
            forward(indexer, shared, torch.arange(4), batch, metadata, torch.arange(6)),
            selected,
        )
        self.assertEqual(seen[0][0].shape[0], 3)
        self.assertEqual(seen[0][1].shape, (3, 1))
        self.assertEqual(seen[0][0].data_ptr(), shared[0].data_ptr())
        self.assertEqual(seen[0][1].data_ptr(), shared[1].data_ptr())

    def test_graph_retention_walks_tuple_instead_of_owning_container(self):
        class AcceleratorTensor:
            device = types.SimpleNamespace(type="cuda")

            def numel(self):
                return 4

        weak_module = types.ModuleType(
            "sglang.srt.model_executor.runner_backend_utils.weak_ref_tensor"
        )
        weak_module.weak_ref_tensors = weakref.ref
        namespace = {
            "torch": types.SimpleNamespace(
                is_tensor=lambda x: isinstance(x, AcceleratorTensor)
            )
        }
        retain = load_function(
            "model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py",
            "_weak_ref_if_tensor",
            namespace,
        )
        with patch.dict(sys.modules, {weak_module.__name__: weak_module}):
            # Reproduce the old Struct protocol: the replay argument owns data.
            data, scale = AcceleratorTensor(), AcceleratorTensor()
            reference = weakref.ref(data)
            container = types.SimpleNamespace(data=data, scale=scale)
            retained = retain(container)
            del container, data, scale
            self.assertIsNotNone(reference())
            del retained
            self.assertIsNone(reference())
            # The tuple is traversed and retains only weak references.
            data, scale = AcceleratorTensor(), AcceleratorTensor()
            retained = retain((data, scale))
            del data, scale
            self.assertIsNone(retained[0]())
            self.assertIsNone(retained[1]())

    def test_alternate_stream_waits_for_shared_quantization(self):
        events = []
        shared = self.quantize(self.x)
        self.ns["_prepare_shared_qsa_input"] = lambda *args: (
            events.append("quantize") or shared
        )
        self.ns.update(
            get_is_capture_mode=lambda: True,
            is_in_breakable_cuda_graph=lambda: False,
            _QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD=128,
        )
        attention = load_function(MODEL, "self_attention", self.ns)
        alt = types.SimpleNamespace(
            wait_stream=lambda stream: events.append("alt_wait")
        )
        current = types.SimpleNamespace(
            wait_stream=lambda stream: events.append("current_wait")
        )
        self.layer.alt_stream = alt
        seen = []
        self.layer._prepare_qkv_gate = lambda **kwargs: (
            seen.append(kwargs["hidden_states"]) or events.append("qkv"),
            None,
            None,
            None,
        )
        topk = Mock()
        self.layer._compute_qsa_topk_indices = lambda x, *args: (
            seen.append(x) or events.append("indexer") or topk
        )
        self.layer.attn = lambda *args, **kwargs: torch.zeros((4, 16))
        self.layer.o_proj = lambda x: (x, None)
        with (
            patch("torch.cuda.current_stream", return_value=current),
            patch("torch.cuda.stream", return_value=nullcontext()),
        ):
            attention(self.layer, torch.arange(4), self.x, self.batch)
        self.assertEqual(
            events, ["quantize", "alt_wait", "qkv", "indexer", "current_wait"]
        )
        self.assertIs(seen[0], shared)
        self.assertIs(seen[1], shared)
        topk.record_stream.assert_called_once_with(current)


class TestQuarkLoadedFp8Capability(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.ns = {
            "torch": torch,
            "Parameter": torch.nn.Parameter,
            "_is_fp8_fnuz": False,
            "_is_hip": True,
            "use_aiter_bpreshuffle_gemm": lambda width: False,
            "supports_per_token_fp8_linear": lambda: True,
        }
        self.process = load_function(SCHEME, "process_weights_after_loading", self.ns)
        self.accepts = load_function(SCHEME, "accepts_per_token_fp8", self.ns)
        self.scheme = types.SimpleNamespace(
            weight_qscheme="per_channel",
            per_token=True,
            is_static_input_scheme=False,
            out_dtype=torch.bfloat16,
            cutlass_fp8_supported=False,
        )
        self.scheme.accepts_per_token_fp8 = lambda layer, x=None: self.accepts(
            self.scheme, layer, x
        )

    def layer(self, width=16, dtype=torch.float8_e4m3fn):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(
            torch.ones((width, 16)).to(dtype), requires_grad=False
        )
        layer.weight_scale = torch.nn.Parameter(torch.ones(width), requires_grad=False)
        layer.input_scale = None
        return layer

    def test_capability_becomes_available_after_loading(self):
        layer = self.layer()
        self.assertFalse(self.accepts(self.scheme, layer))
        self.process(self.scheme, layer)
        self.assertTrue(self.accepts(self.scheme, layer))
        self.assertEqual(layer.weight_scale.shape, (16, 1))

    def test_reload_that_dequantizes_clears_capability(self):
        layer = self.layer()
        self.process(self.scheme, layer)
        self.assertTrue(self.accepts(self.scheme, layer))
        replacement = self.layer(width=3)
        layer.weight, layer.weight_scale = replacement.weight, replacement.weight_scale
        self.process(self.scheme, layer)
        self.assertIsNone(layer.weight_scale)
        self.assertFalse(self.accepts(self.scheme, layer))

    def test_unsupported_backend_or_dtype_never_enables_capability(self):
        for backend, dtype in ((False, torch.float8_e4m3fn), (True, torch.bfloat16)):
            with self.subTest(backend=backend, dtype=dtype):
                self.ns["supports_per_token_fp8_linear"] = lambda: backend
                layer = self.layer(dtype=dtype)
                self.process(self.scheme, layer)
                self.assertFalse(self.accepts(self.scheme, layer))

    def test_tuple_consumer_reuses_inputs_and_validates_scale_rows(self):
        layer = self.layer()
        self.process(self.scheme, layer)
        linear = Mock(return_value=object())
        self.ns["apply_fp8_linear"] = linear
        apply = load_function(SCHEME, "apply_weights", self.ns)
        x = torch.ones((3, 16)).to(torch.float8_e4m3fn)
        scale = torch.ones((3, 1))
        apply(self.scheme, layer, (x, scale))
        self.assertIs(linear.call_args.args[0], x)
        self.assertIs(linear.call_args.kwargs["input_scale"], scale)
        self.assertIs(linear.call_args.kwargs["pre_quant_output_dtype"], torch.bfloat16)
        for invalid in (
            torch.ones((2, 1)),
            torch.ones(3),
            torch.ones((3, 1), dtype=torch.bfloat16),
        ):
            with self.assertRaisesRegex(AssertionError, "per-row scales"):
                apply(self.scheme, layer, (x, invalid))

    def test_qkv_selector_accepts_loaded_per_token_quark_input(self):
        load_function("models/qwen3_5.py", "_linear_accepts_fp8_tuple", self.ns)
        select = load_function(
            "models/qwen3_5.py", "_select_fused_ar_input_for_linear", self.ns
        )
        layer = self.layer()
        self.process(self.scheme, layer)
        layer.scheme = self.scheme
        layer.quant_method = types.SimpleNamespace()
        shared = (torch.ones((3, 16)).to(torch.float8_e4m3fn), torch.ones((3, 1)))
        self.assertIs(select(shared, layer), shared)

    def test_qkv_selector_preserves_bf16_fallback_for_grouped_tuple(self):
        load_function("models/qwen3_5.py", "_linear_accepts_fp8_tuple", self.ns)
        select = load_function(
            "models/qwen3_5.py", "_select_fused_ar_input_for_linear", self.ns
        )
        layer = self.layer()
        self.process(self.scheme, layer)
        layer.scheme = self.scheme
        layer.quant_method = types.SimpleNamespace()
        bf16 = torch.ones((3, 16), dtype=torch.bfloat16)
        fp8 = bf16.to(torch.float8_e4m3fn)
        self.assertIs(select((bf16, fp8, torch.ones((3, 2))), layer), bf16)


if __name__ == "__main__":
    unittest.main()

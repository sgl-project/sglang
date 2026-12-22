import contextlib
import functools
import types
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

from sglang.srt.arg_groups.parallel_hook import (
    _supports_dense_dwdp,
    _validate_dwdp,
)
from sglang.srt.layers.communication.dense_dwdp.layout import UnitLayout
from sglang.srt.layers.communication.dense_dwdp.manager import (
    DenseDwdp,
    DwdpWeights,
    _block_fp8_block_size,
    _materialize_deferred_scales,
    _materialize_deferred_weight,
)
from sglang.srt.layers.communication.dense_dwdp.prefetch import SlotPrefetcher
from sglang.srt.layers.communication.dense_dwdp.store import (
    _ONLINE_UPDATE_ERROR,
    ShardStore,
)
from sglang.srt.layers.linear import LinearBase, MergedColumnParallelLinear
from sglang.srt.layers.parameter import (
    BlockQuantScaleParameter,
    ModelWeightParameter,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import (
    deepgemm_w8a8_block_fp8_linear_with_fallback,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class _FakeFp8Method(Fp8LinearMethod):
    """Lightweight subclass avoiding CUDA hardware checks during CPU unit tests."""

    def __init__(
        self,
        *,
        block_quant: bool = True,
        weight_block_size=(128, 128),
        is_checkpoint_fp8_serialized: bool = True,
        use_mxfp8: bool = False,
        block_fp8_as_mxfp8: bool = False,
        convert_mxfp8_to_block: bool = False,
        use_marlin: bool = False,
        use_npu_block_fp8: bool = False,
        w8a8_block_fp8_linear=deepgemm_w8a8_block_fp8_linear_with_fallback,
    ):
        self.block_quant = block_quant
        self.weight_block_size = list(weight_block_size) if weight_block_size else None
        self.is_checkpoint_fp8_serialized = is_checkpoint_fp8_serialized
        self.use_mxfp8 = use_mxfp8
        self.block_fp8_as_mxfp8 = block_fp8_as_mxfp8
        self.convert_mxfp8_to_block = convert_mxfp8_to_block
        self.use_marlin = use_marlin
        self.use_npu_block_fp8 = use_npu_block_fp8
        self.w8a8_block_fp8_linear = w8a8_block_fp8_linear


class _FakeUnquantMethod(UnquantizedLinearMethod):
    def __init__(self):
        pass


class _FakeLinear(LinearBase):
    """Minimal LinearBase double using real __init__ free of distributed groups."""

    def __init__(
        self,
        rows: int,
        cols: int,
        *,
        dtype: torch.dtype,
        quant_method,
        with_scale: bool = False,
        scale_block=(128, 128),
        scale_meta: bool = False,
        scale_ue8m0: bool = False,
    ):
        nn.Module.__init__(self)
        self.quant_method = quant_method
        self.weight = nn.Parameter(
            torch.zeros((rows, cols), dtype=dtype), requires_grad=False
        )
        self.tp_group = None
        self.output_size_per_partition = rows
        self.input_size_per_partition = cols
        if with_scale:
            sn = (rows + scale_block[0] - 1) // scale_block[0]
            sk = (cols + scale_block[1] - 1) // scale_block[1]
            scale_dev = "meta" if scale_meta else "cpu"
            scale = nn.Parameter(
                torch.ones((sn, sk), dtype=torch.float32, device=scale_dev),
                requires_grad=False,
            )
            scale.format_ue8m0 = scale_ue8m0
            self.weight_scale_inv = scale


class _FakeMergedColLinear(_FakeLinear, MergedColumnParallelLinear):
    def __init__(self, output_sizes, cols: int, **kwargs):
        super().__init__(sum(output_sizes), cols, **kwargs)
        self.output_sizes = list(output_sizes)
        self.output_partition_sizes = list(output_sizes)


class TestDenseDwdpBlockFp8AndGeneralization(CustomTestCase):
    def test_block_fp8_eligibility_and_alignment_checks(self):
        weights = DwdpWeights(
            "MLA",
            [0, 1],
            group=None,
            group_rank=0,
            group_size=4,
            device=torch.device("cpu"),
            dummy_load=False,
        )

        with (
            patch(
                "sglang.kernels.ops.quantization.fp8_kernel.is_fp8_fnuz",
                return_value=False,
            ),
            patch(
                "sglang.srt.model_loader.utils.should_deepgemm_weight_requant_ue8m0",
                return_value=False,
            ),
        ):
            # Valid 128-aligned [128, 128] block-FP8 projections.
            fp8_col = _FakeLinear(
                1024,
                512,
                dtype=torch.float8_e4m3fn,
                quant_method=_FakeFp8Method(),
                with_scale=True,
            )
            self.assertEqual(_block_fp8_block_size(fp8_col), (128, 128))
            self.assertEqual(weights._proj_blocks(fp8_col, "col"), 1)

            # Merged equal-block column projection: 2 blocks * 4 ranks * 128 = 1024.
            fp8_merged = _FakeMergedColLinear(
                [512, 512],
                512,
                dtype=torch.float8_e4m3fn,
                quant_method=_FakeFp8Method(),
                with_scale=True,
            )
            self.assertEqual(weights._proj_blocks(fp8_merged, "col"), 2)

            # Row projection whose rows do not divide group_size * 128 falls back to col-sharding (0).
            fp8_row_col_split = _FakeLinear(
                256,
                1024,
                dtype=torch.float8_e4m3fn,
                quant_method=_FakeFp8Method(),
                with_scale=True,
            )
            self.assertEqual(weights._proj_blocks(fp8_row_col_split, "row"), 0)

            # Row projection divisible by group_size * 128 uses 1D row-sharding (1).
            fp8_row_1d = _FakeLinear(
                1024,
                512,
                dtype=torch.float8_e4m3fn,
                quant_method=_FakeFp8Method(),
                with_scale=True,
            )
            self.assertEqual(weights._proj_blocks(fp8_row_1d, "row"), 1)

            # Misaligned shape (not divisible by group_size * 128 = 512) must be rejected.
            fp8_misaligned = _FakeLinear(
                384,
                384,
                dtype=torch.float8_e4m3fn,
                quant_method=_FakeFp8Method(),
                with_scale=True,
            )
            self.assertIsNone(weights._proj_blocks(fp8_misaligned, "col"))
            self.assertIsNone(weights._proj_blocks(fp8_misaligned, "row"))

            # Non-block FP8, MXFP8, convert_mxfp8_to_block, Marlin, NPU must be rejected.
            for bad_kwargs in (
                dict(block_quant=False),
                dict(is_checkpoint_fp8_serialized=False),
                dict(use_mxfp8=True),
                dict(convert_mxfp8_to_block=True),
                dict(use_marlin=True),
                dict(use_npu_block_fp8=True),
            ):
                bad_proj = _FakeLinear(
                    1024,
                    512,
                    dtype=torch.float8_e4m3fn,
                    quant_method=_FakeFp8Method(**bad_kwargs),
                    with_scale=True,
                )
                self.assertIsNone(_block_fp8_block_size(bad_proj), msg=str(bad_kwargs))
                self.assertIsNone(weights._proj_blocks(bad_proj, "col"))

        # Must skip when SM100 DeepGEMM would requantize non-UE8M0 scales in place,
        # but allow sharding when the active runner is Triton (not DeepGEMM).
        with (
            patch(
                "sglang.kernels.ops.quantization.fp8_kernel.is_fp8_fnuz",
                return_value=False,
            ),
            patch(
                "sglang.srt.model_loader.utils.should_deepgemm_weight_requant_ue8m0",
                return_value=True,
            ),
        ):
            fp8_non_ue8m0_deepgemm = _FakeLinear(
                1024,
                512,
                dtype=torch.float8_e4m3fn,
                quant_method=_FakeFp8Method(
                    w8a8_block_fp8_linear=functools.partial(
                        deepgemm_w8a8_block_fp8_linear_with_fallback
                    )
                ),
                with_scale=True,
                scale_ue8m0=False,
            )
            self.assertIsNone(_block_fp8_block_size(fp8_non_ue8m0_deepgemm))

            # --fp8-gemm-backend triton keeps weights in checkpoint layout even on B200.
            def _fake_triton_linear(*args, **kwargs):
                return None

            fp8_non_ue8m0_triton = _FakeLinear(
                1024,
                512,
                dtype=torch.float8_e4m3fn,
                quant_method=_FakeFp8Method(w8a8_block_fp8_linear=_fake_triton_linear),
                with_scale=True,
                scale_ue8m0=False,
            )
            self.assertEqual(_block_fp8_block_size(fp8_non_ue8m0_triton), (128, 128))

            # Already-UE8M0 scales need no in-place weight mutation -> eligible.
            fp8_ue8m0 = _FakeLinear(
                1024,
                512,
                dtype=torch.float8_e4m3fn,
                quant_method=_FakeFp8Method(),
                with_scale=True,
                scale_ue8m0=True,
            )
            self.assertEqual(_block_fp8_block_size(fp8_ue8m0), (128, 128))

        # Must skip on ROCm FNUZ normalization platforms.
        with patch(
            "sglang.kernels.ops.quantization.fp8_kernel.is_fp8_fnuz",
            return_value=True,
        ):
            fp8_proj = _FakeLinear(
                1024,
                512,
                dtype=torch.float8_e4m3fn,
                quant_method=_FakeFp8Method(),
                with_scale=True,
            )
            self.assertIsNone(_block_fp8_block_size(fp8_proj))

    def test_fp8_shard_store_load_and_rotated_gather_bit_exact(self):
        group_size = 4
        # Parameter 0: 2-block merged column [1024, 256]; Param 1: col-split row [256, 512].
        params = [((1024, 256), 2), ((256, 512), 0)]
        layout = UnitLayout(params, group_size=group_size)

        rng = torch.Generator().manual_seed(2026)
        ref_w0 = (torch.randn(1024, 256, generator=rng) * 0.5).to(torch.float8_e4m3fn)
        ref_w1 = (torch.randn(256, 512, generator=rng) * 0.5).to(torch.float8_e4m3fn)

        # Simulate each rank's ShardStore loading its own shard slice.
        shards = []
        for rank in range(group_size):
            store = ShardStore(
                unit_layers=[0],
                slot_numel=layout.slot_numel,
                num_slots=2,
                dtype=torch.float8_e4m3fn,
                device=torch.device("cpu"),
                dummy_load=False,
            )
            store.add_unit(0, layout)
            store.group_rank = rank
            store._unit_offset = [0]
            store.shard = torch.zeros(layout.shard_numel, dtype=torch.float8_e4m3fn)

            # Load merged param 0 in two halves (matching MergedColumnParallelLinear loader).
            store.load(0, 0, ref_w0[:512], row_offset=0)
            store.load(0, 0, ref_w0[512:], row_offset=512)
            # Load param 1 in one call.
            store.load(0, 1, ref_w1)
            store.check_loaded()
            shards.append(store.shard)

        # Simulate rotated peer copy_ops gathering into rank 2's slot 0.
        dst_slot = torch.zeros(layout.slot_numel, dtype=torch.float8_e4m3fn)
        for op in layout.copy_ops(rank=2):
            src = shards[op.src_rank][op.src_offset : op.src_offset + op.rows * op.cols]
            if not op.dst_pitch:
                dst_slot[op.dst_offset : op.dst_offset + op.rows * op.cols].copy_(src)
            else:
                src_2d = src.view(op.rows, op.cols)
                for row in range(op.rows):
                    dst_off = op.dst_offset + row * op.dst_pitch
                    dst_slot[dst_off : dst_off + op.cols].copy_(src_2d[row])

        s0, s1 = layout.specs[0], layout.specs[1]
        got_w0 = dst_slot[s0.slot_offset : s0.slot_offset + 1024 * 256].view(1024, 256)
        got_w1 = dst_slot[s1.slot_offset : s1.slot_offset + 256 * 512].view(256, 512)
        self.assertTrue(torch.equal(got_w0.view(torch.uint8), ref_w0.view(torch.uint8)))
        self.assertTrue(torch.equal(got_w1.view(torch.uint8), ref_w1.view(torch.uint8)))

    def test_fp8_shard_store_dummy_load_does_not_crash_on_uniform(self):
        layout = UnitLayout([((512, 256), 1)], group_size=4)
        store = ShardStore(
            unit_layers=[0],
            slot_numel=layout.slot_numel,
            num_slots=2,
            dtype=torch.float8_e4m3fn,
            device=torch.device("cpu"),
            dummy_load=True,
        )
        store.add_unit(0, layout)
        store.group = None
        store.group_rank = 0
        store._unit_offset = [0]
        store.shard = torch.zeros(layout.shard_numel, dtype=torch.float8_e4m3fn)

        with (
            patch("torch.cuda.synchronize"),
            patch("torch.distributed.barrier"),
        ):
            store.finish_load()

        vals = store.shard.float()
        self.assertTrue(torch.isfinite(vals).all())
        self.assertGreater(vals.abs().max().item(), 0.0)

    def test_process_weights_after_loading_skips_dwdp_managed_fp8_slot(self):
        qm = _FakeFp8Method()
        qm.w8a8_block_fp8_linear = lambda *a, **kw: None
        layer = _FakeLinear(
            512, 256, dtype=torch.float8_e4m3fn, quant_method=qm, with_scale=True
        )
        layer._dwdp_managed_weight = True
        layer._block_fp8_bf16_weight = torch.empty(1)
        orig_weight_ptr = layer.weight.data_ptr()
        orig_scale = layer.weight_scale_inv.clone()

        qm.process_weights_after_loading_block_quant(layer)

        self.assertFalse(layer.small_m_w8a16)
        self.assertIsNone(layer._block_fp8_bf16_weight)
        self.assertEqual(layer.weight.data_ptr(), orig_weight_ptr)
        self.assertTrue(torch.equal(layer.weight_scale_inv, orig_scale))

    def test_dense_dwdp_generic_family_registry_and_commit_marks_fp8_layers(self):
        fake_tp = types.SimpleNamespace(
            ranks=[0, 1, 2, 3], rank_in_group=0, world_size=4
        )
        fake_par = types.SimpleNamespace(tp_group=fake_tp, attn_tp_size=1)

        with (
            patch(
                "sglang.srt.layers.communication.dense_dwdp.manager.get_parallel",
                return_value=fake_par,
            ),
            patch("torch.distributed.new_group", return_value="fake_group"),
            patch("torch.cuda.current_device", return_value=0),
            patch(
                "sglang.srt.layers.communication.dense_dwdp.manager.torch.device",
                return_value=torch.device("cpu"),
            ),
            patch(
                "sglang.kernels.ops.quantization.fp8_kernel.is_fp8_fnuz",
                return_value=False,
            ),
            patch(
                "sglang.srt.model_loader.utils.should_deepgemm_weight_requant_ue8m0",
                return_value=False,
            ),
        ):
            dwdp = DenseDwdp(
                group_size=4,
                mla_layers=[0, 1],
                shared_expert_layers=[1],
                dummy_load=True,
            )
            dense_mlp = dwdp.register_family("dense_mlp", [0])
            self.assertIs(dwdp.get_family("dense_mlp"), dense_mlp)
            self.assertIn("MLA", dwdp.families)
            self.assertIn("shared experts", dwdp.families)
            self.assertIn("dense_mlp", dwdp.families)

            with self.assertRaises(ValueError):
                dwdp.register_family("dense_mlp", [0])

            # Register a block-FP8 projection on dense_mlp and commit_registered().
            proj = _FakeLinear(
                512,
                512,
                dtype=torch.float8_e4m3fn,
                quant_method=_FakeFp8Method(),
                with_scale=True,
            )
            owner = nn.Module()
            dense_mlp.register(
                0, owner=owner, projs=[("gate_up_proj", "replicated", proj)]
            )
            dense_mlp.commit_registered()

            self.assertTrue(dense_mlp.is_bound)
            self.assertTrue(getattr(proj, "_dwdp_managed_weight", False))
            self.assertTrue(getattr(proj, "keep_plain_weight_layout", False))

    def test_supports_dense_dwdp_accepts_deepseek_and_kimi_k3_only(self):
        for arch in (
            "DeepseekV2ForCausalLM",
            "DeepseekV3ForCausalLM",
            "DeepseekV32ForCausalLM",
        ):
            cfg = types.SimpleNamespace(architectures=[arch], model_type="deepseek_v3")
            self.assertTrue(_supports_dense_dwdp(cfg, flag="--dense-dwdp-size"))
            self.assertFalse(
                _supports_dense_dwdp(cfg, flag="--shared-experts-dwdp-size")
            )

        unsupported = types.SimpleNamespace(
            architectures=["LlamaForCausalLM"], model_type="llama"
        )
        self.assertFalse(_supports_dense_dwdp(unsupported, flag="--dense-dwdp-size"))

    def test_validate_dwdp_missing_or_empty_architectures_raises_value_error(self):
        fake_cfg = types.SimpleNamespace(
            disaggregation_mode="prefill",
            tp_size=8,
            pp_size=1,
            load_format="auto",
            weight_cache_mode="off",
            model_path="/tmp/fake-model",
            attn_dp_size=8,
            enable_two_batch_overlap=False,
            cuda_graph_config=None,
        )
        fake_view = types.SimpleNamespace(attn_cp_size=1, attn_dp_size=8)

        for hf_config in (
            types.SimpleNamespace(architectures=[], model_type="llama"),
            types.SimpleNamespace(architectures=None, model_type="llama"),
            types.SimpleNamespace(model_type="llama"),
        ):
            with (
                self.subTest(hf_config=hf_config),
                patch(
                    "sglang.srt.arg_groups.parallel_hook.resolving_view",
                    return_value=fake_cfg,
                ),
                patch(
                    "sglang.srt.arg_groups.parallel_hook.resolved_view",
                    return_value=fake_view,
                ),
                patch(
                    "sglang.srt.arg_groups.parallel_hook.parse_connector_type",
                    return_value=None,
                ),
                patch(
                    "sglang.srt.arg_groups.parallel_hook.model_config_of",
                    return_value=types.SimpleNamespace(hf_config=hf_config),
                ),
            ):
                with self.assertRaisesRegex(ValueError, r"got None"):
                    _validate_dwdp(object(), flag="--dense-dwdp-size", size=4)

    def test_on_attn_end_releases_mla_and_gates_wait_issued_by_num_tokens(self):
        fake_tp = types.SimpleNamespace(
            ranks=[0, 1, 2, 3], rank_in_group=0, world_size=4
        )
        fake_par = types.SimpleNamespace(tp_group=fake_tp, attn_tp_size=1)

        class _FakePrefetch:
            def __init__(self):
                self.released = []
                self.wait_issued_calls = 0

            def release(self, unit: int) -> None:
                self.released.append(unit)

            def wait_issued(self) -> None:
                self.wait_issued_calls += 1

        with (
            patch(
                "sglang.srt.layers.communication.dense_dwdp.manager.get_parallel",
                return_value=fake_par,
            ),
            patch("torch.distributed.new_group", return_value="fake_group"),
            patch("torch.cuda.current_device", return_value=0),
            patch(
                "sglang.srt.layers.communication.dense_dwdp.manager.torch.device",
                return_value=torch.device("cpu"),
            ),
        ):
            dwdp = DenseDwdp(
                group_size=4,
                mla_layers=[0, 1],
                shared_expert_layers=[0, 1],
                dummy_load=True,
            )

        mla_prefetch = _FakePrefetch()
        shared_prefetch = _FakePrefetch()
        dwdp.mla._prefetch = mla_prefetch
        dwdp.shared._prefetch = shared_prefetch
        dwdp._wait_min_tokens = 8193

        # Small batch: MLA slot still releases immediately, wait_issued is skipped.
        dwdp.mla._running = 0
        dwdp.shared._running = 0
        dwdp.on_attn_end(0, num_tokens=64)
        self.assertEqual(mla_prefetch.released, [0])
        self.assertIsNone(dwdp.mla._running)
        self.assertEqual(shared_prefetch.released, [])
        self.assertEqual(dwdp.shared._running, 0)
        self.assertEqual(mla_prefetch.wait_issued_calls, 0)
        self.assertEqual(shared_prefetch.wait_issued_calls, 0)

        # Large batch: MLA slot releases and wait_issued runs across all families.
        dwdp.mla._running = 1
        dwdp.on_attn_end(1, num_tokens=8193)
        self.assertEqual(mla_prefetch.released, [0, 1])
        self.assertIsNone(dwdp.mla._running)
        self.assertEqual(mla_prefetch.wait_issued_calls, 1)
        self.assertEqual(shared_prefetch.wait_issued_calls, 1)

        # Default num_tokens=None keeps backwards-compatible wait_issued behavior.
        dwdp.mla._running = 0
        dwdp.on_attn_end(0)
        self.assertEqual(mla_prefetch.released, [0, 1, 0])
        self.assertEqual(mla_prefetch.wait_issued_calls, 2)
        self.assertEqual(shared_prefetch.wait_issued_calls, 2)

    def test_saves_memory_breakeven_guard(self):
        # NUM_SLOTS = 2 -> need num_layers > 2 * N / (N - 1).
        self.assertFalse(DenseDwdp.saves_memory(1, 4))
        self.assertFalse(DenseDwdp.saves_memory(2, 4))
        self.assertTrue(DenseDwdp.saves_memory(3, 4))
        self.assertFalse(DenseDwdp.saves_memory(3, 2))
        self.assertFalse(DenseDwdp.saves_memory(4, 2))
        self.assertTrue(DenseDwdp.saves_memory(5, 2))
        self.assertTrue(DenseDwdp.saves_memory(61, 8))

    def test_bind_entries_overrides_readonly_model_weight_parameter_loader(self):
        def _orig_loader(param, loaded_weight):
            raise AssertionError("original loader should have been overridden")

        def _make_model_weight_proj(rows, cols, *, merged=False, meta=False):
            dev = "meta" if meta else "cpu"
            cls = _FakeMergedColLinear if merged else _FakeLinear
            args = ([rows // 2, rows // 2], cols) if merged else (rows, cols)
            proj = cls(
                *args,
                dtype=torch.float8_e4m3fn,
                quant_method=_FakeFp8Method(),
                with_scale=True,
            )
            proj.weight = ModelWeightParameter(
                data=torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=dev),
                input_dim=1,
                output_dim=0,
                weight_loader=_orig_loader,
            )
            proj.weight_scale_inv = BlockQuantScaleParameter(
                data=torch.ones((rows // 128, cols // 128), dtype=torch.float32),
                input_dim=1,
                output_dim=0,
                weight_loader=_orig_loader,
            )
            proj.weight_scale_inv.format_ue8m0 = False
            return proj

        for use_meta in (False, True):
            with (
                self.subTest(use_meta=use_meta),
                patch(
                    "sglang.kernels.ops.quantization.fp8_kernel.is_fp8_fnuz",
                    return_value=False,
                ),
                patch(
                    "sglang.srt.model_loader.utils.should_deepgemm_weight_requant_ue8m0",
                    return_value=False,
                ),
                patch(
                    "sglang.srt.layers.communication.dense_dwdp.manager.get_group_rank_size",
                    return_value=(0, 1),
                ),
            ):
                weights = DwdpWeights(
                    "MLA",
                    [0],
                    group=None,
                    group_rank=0,
                    group_size=4,
                    device=torch.device("cpu"),
                    dummy_load=False,
                )
                merged_col = _make_model_weight_proj(
                    1024, 512, merged=True, meta=use_meta
                )
                col_proj = _make_model_weight_proj(512, 512, meta=use_meta)
                row_proj = _make_model_weight_proj(512, 512, meta=use_meta)
                rep_proj = _make_model_weight_proj(512, 512, meta=use_meta)
                owner = nn.Module()
                weights.register(
                    0,
                    owner=owner,
                    projs=[
                        ("gate_up", "col", merged_col),
                        ("q_b", "col", col_proj),
                        ("o_proj", "row", row_proj),
                        ("wq_b", "replicated", rep_proj),
                    ],
                )
                weights.commit_registered()

                # Prepare CPU shard storage and verify overridden loaders actually populate it.
                store = weights._store
                store.group_rank = 0
                store._unit_offset = [0]
                store.shard = torch.zeros(
                    store.layouts[0].shard_numel, dtype=torch.float8_e4m3fn
                )

                for proj in (merged_col, col_proj, row_proj, rep_proj):
                    self.assertIsInstance(proj.weight, ModelWeightParameter)
                    self.assertFalse(proj.weight.is_meta)
                    self.assertIsNot(proj.weight.weight_loader, _orig_loader)

                w_half = torch.ones((512, 512), dtype=torch.float8_e4m3fn)
                merged_col.weight.weight_loader(merged_col.weight, w_half, 0)
                merged_col.weight.weight_loader(merged_col.weight, w_half, 1)
                col_proj.weight.weight_loader(col_proj.weight, w_half)
                row_proj.weight.weight_loader(row_proj.weight, w_half)
                rep_proj.weight.weight_loader(rep_proj.weight, w_half)
                store.check_loaded()

    def test_defer_weights_keeps_scales_materialized_and_materializes_skipped_fallbacks(
        self,
    ):
        fake_tp = types.SimpleNamespace(
            ranks=[0, 1, 2, 3], rank_in_group=0, world_size=4
        )
        fake_par = types.SimpleNamespace(tp_group=fake_tp, attn_tp_size=1)

        with (
            patch(
                "sglang.srt.layers.communication.dense_dwdp.manager.get_parallel",
                return_value=fake_par,
            ),
            patch("torch.distributed.new_group", return_value="fake_group"),
            patch("torch.cuda.current_device", return_value=0),
            patch(
                "sglang.srt.layers.communication.dense_dwdp.manager.torch.device",
                return_value=torch.device("cpu"),
            ),
            patch(
                "sglang.kernels.ops.quantization.fp8_kernel.is_fp8_fnuz",
                return_value=False,
            ),
            patch(
                "sglang.srt.model_loader.utils.should_deepgemm_weight_requant_ue8m0",
                return_value=False,
            ),
        ):
            dwdp = DenseDwdp(
                group_size=4,
                mla_layers=[0],
                shared_expert_layers=[0, 1],
                dummy_load=True,
            )

            def _dummy_loader(p, w):
                pass

            # Construct eligible + ineligible projections on meta (0 weight allocation).
            with dwdp.defer_weights(True):
                good_proj = _FakeLinear(
                    512,
                    512,
                    dtype=torch.float8_e4m3fn,
                    quant_method=_FakeFp8Method(),
                )
                good_proj.weight = ModelWeightParameter(
                    data=torch.empty(
                        (512, 512), dtype=torch.float8_e4m3fn, device="meta"
                    ),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=_dummy_loader,
                )
                good_proj.weight_scale_inv = BlockQuantScaleParameter(
                    data=torch.empty((4, 4), dtype=torch.float32, device="meta"),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=_dummy_loader,
                )
                good_proj.weight_scale_inv.format_ue8m0 = False

                # Misaligned (384 not divisible by 4 * 128) -> will be skipped at commit time.
                skipped_proj = _FakeLinear(
                    384,
                    384,
                    dtype=torch.float8_e4m3fn,
                    quant_method=_FakeFp8Method(),
                )
                skipped_proj.weight = ModelWeightParameter(
                    data=torch.empty(
                        (384, 384), dtype=torch.float8_e4m3fn, device="meta"
                    ),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=_dummy_loader,
                )
                skipped_proj.weight_scale_inv = BlockQuantScaleParameter(
                    data=torch.empty((3, 3), dtype=torch.float32, device="meta"),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=_dummy_loader,
                )
                skipped_proj.weight_scale_inv.format_ue8m0 = False

                # Family missing layer 1 -> entire shared family will be skipped.
                incomplete_proj = _FakeLinear(
                    512,
                    512,
                    dtype=torch.float8_e4m3fn,
                    quant_method=_FakeFp8Method(),
                )
                incomplete_proj.weight = ModelWeightParameter(
                    data=torch.empty(
                        (512, 512), dtype=torch.float8_e4m3fn, device="meta"
                    ),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=_dummy_loader,
                )

            dwdp.materialize_non_weights(good_proj, skipped_proj, incomplete_proj)
            # Weights stay deferred on meta; scales are materialized with finfo.min sentinel.
            self.assertTrue(good_proj.weight.is_meta)
            self.assertTrue(skipped_proj.weight.is_meta)
            self.assertFalse(good_proj.weight_scale_inv.is_meta)
            self.assertIsInstance(good_proj.weight_scale_inv, BlockQuantScaleParameter)
            self.assertEqual(
                float(good_proj.weight_scale_inv[0, 0]), torch.finfo(torch.float32).min
            )
            self.assertFalse(skipped_proj.weight_scale_inv.is_meta)

            dwdp.mla.register(
                0,
                owner=nn.Module(),
                projs=[
                    ("good", "replicated", good_proj),
                    ("bad", "replicated", skipped_proj),
                ],
            )
            dwdp.shared.register(
                0,
                owner=nn.Module(),
                projs=[("incomplete", "replicated", incomplete_proj)],
            )
            dwdp.mla.commit_registered()
            dwdp.shared.commit_registered()

            self.assertTrue(dwdp.mla.is_bound)
            self.assertFalse(dwdp.shared.is_bound)
            self.assertFalse(good_proj.weight.is_meta)
            self.assertTrue(getattr(good_proj, "_dwdp_managed_weight", False))
            # Both individually skipped and family-skipped projections are materialized.
            self.assertFalse(skipped_proj.weight.is_meta)
            self.assertIsInstance(skipped_proj.weight, ModelWeightParameter)
            self.assertFalse(getattr(skipped_proj, "_dwdp_managed_weight", False))
            self.assertFalse(incomplete_proj.weight.is_meta)
            self.assertIsInstance(incomplete_proj.weight, ModelWeightParameter)

    def test_idle_dp_rank_skips_mla_gather_and_wait_while_preserving_ffn_sync(self):
        fake_tp = types.SimpleNamespace(
            ranks=[0, 1, 2, 3], rank_in_group=0, world_size=4
        )
        fake_par = types.SimpleNamespace(tp_group=fake_tp, attn_tp_size=1)

        class _RecordingPrefetch:
            def __init__(self):
                self.waits = []
                self.issues = []
                self.releases = []
                self.wait_issued_calls = 0
                self.drop_issued_calls = 0

            def wait(self, unit: int) -> None:
                self.waits.append(unit)

            def issue(self, unit: int) -> None:
                self.issues.append(unit)

            def release(self, unit: int) -> None:
                self.releases.append(unit)

            def wait_issued(self) -> None:
                self.wait_issued_calls += 1

            def drop_issued(self) -> None:
                self.drop_issued_calls += 1

        with (
            patch(
                "sglang.srt.layers.communication.dense_dwdp.manager.get_parallel",
                return_value=fake_par,
            ),
            patch("torch.distributed.new_group", return_value="fake_group"),
            patch("torch.cuda.current_device", return_value=0),
            patch(
                "sglang.srt.layers.communication.dense_dwdp.manager.torch.device",
                return_value=torch.device("cpu"),
            ),
        ):
            dwdp = DenseDwdp(
                group_size=4,
                mla_layers=[0, 1],
                shared_expert_layers=[0, 1],
                dummy_load=True,
            )

        mla_pf = _RecordingPrefetch()
        shared_pf = _RecordingPrefetch()
        dwdp.mla._prefetch = mla_pf
        dwdp.shared._prefetch = shared_pf

        # Idle DP forward (0 local tokens): skip MLA gather/wait across all layers,
        # while shared experts still gather and synchronize before FFN/MoE.
        for layer_idx in (0, 1):
            dwdp.on_layer_start(layer_idx, skip_attn=True)
            dwdp.on_attn_end(layer_idx, num_tokens=0, skip_attn=True)

        self.assertEqual(mla_pf.waits, [])
        self.assertEqual(mla_pf.issues, [])
        self.assertEqual(mla_pf.wait_issued_calls, 0)
        self.assertEqual(shared_pf.waits, [0, 1])
        self.assertEqual(shared_pf.issues, [1, 0])
        self.assertEqual(shared_pf.wait_issued_calls, 2)

        # Next active forward: MLA seamlessly resumes gathering from layer 0.
        dwdp.on_layer_start(0, skip_attn=False)
        dwdp.on_attn_end(0, num_tokens=4, skip_attn=False)
        self.assertEqual(mla_pf.waits, [0])
        self.assertEqual(mla_pf.issues, [1])
        self.assertEqual(mla_pf.releases, [0])
        self.assertEqual(mla_pf.wait_issued_calls, 1)
        self.assertEqual(shared_pf.wait_issued_calls, 3)

    def test_heterogeneous_layers_precheck_slot_sizing_and_memory_savings(self):
        # 1. Non-saving 2-layer heterogeneous family (Layer 0=[128,128], Layer 1=[256,128],
        # group_size=2): must skip cleanly with zero partial binding and materialize meta weights.
        w_small = DwdpWeights(
            "hetero_small",
            [0, 1],
            group=None,
            group_rank=0,
            group_size=2,
            device=torch.device("cpu"),
            dummy_load=False,
        )
        p0 = _FakeLinear(
            128, 128, dtype=torch.bfloat16, quant_method=_FakeUnquantMethod()
        )
        p1 = _FakeLinear(
            256, 128, dtype=torch.bfloat16, quant_method=_FakeUnquantMethod()
        )
        p0.weight = nn.Parameter(
            torch.empty((128, 128), dtype=torch.bfloat16, device="meta"),
            requires_grad=False,
        )
        p1.weight = nn.Parameter(
            torch.empty((256, 128), dtype=torch.bfloat16, device="meta"),
            requires_grad=False,
        )
        on_bind_calls = []
        w_small.register(
            0,
            owner=nn.Module(),
            projs=[("proj", "replicated", p0)],
            on_bind=on_bind_calls.append,
        )
        w_small.register(
            1,
            owner=nn.Module(),
            projs=[("proj", "replicated", p1)],
            on_bind=on_bind_calls.append,
        )
        w_small.commit_registered()
        self.assertFalse(w_small.is_bound)
        self.assertEqual(on_bind_calls, [])
        self.assertFalse(p0.weight.is_meta)
        self.assertFalse(p1.weight.is_meta)

        # 2. Outlier heterogeneous family where count-based saves_memory(10, 2) is True,
        # yet actual max-slot HBM exceeds replication -> must also skip cleanly.
        self.assertTrue(DenseDwdp.saves_memory(10, 2))
        w_outlier = DwdpWeights(
            "hetero_outlier",
            list(range(10)),
            group=None,
            group_rank=0,
            group_size=2,
            device=torch.device("cpu"),
            dummy_load=False,
        )
        for li in range(10):
            rows = 2048 if li == 9 else 128
            proj = _FakeLinear(
                rows, 128, dtype=torch.bfloat16, quant_method=_FakeUnquantMethod()
            )
            w_outlier.register(
                li, owner=nn.Module(), projs=[("proj", "replicated", proj)]
            )
        w_outlier.commit_registered()
        self.assertFalse(w_outlier.is_bound)

        # 3. Heterogeneous FP8 family that DOES save HBM (Layer 0=[256,256],
        # Layers 1..5=[512,256], group_size=2): slots sized to max(slot_numel)=512*256,
        # all 6 layers bind, load, and gather bit-exact with scales preserved.
        with (
            patch(
                "sglang.kernels.ops.quantization.fp8_kernel.is_fp8_fnuz",
                return_value=False,
            ),
            patch(
                "sglang.srt.model_loader.utils.should_deepgemm_weight_requant_ue8m0",
                return_value=False,
            ),
        ):
            layers = list(range(6))
            shapes = [(256, 256)] + [(512, 256)] * 5
            rank_stores = []
            rank_projs = []
            rng = torch.Generator().manual_seed(99)
            refs = [
                (torch.randn(r, c, generator=rng) * 0.5).to(torch.float8_e4m3fn)
                for r, c in shapes
            ]
            ref_scales = [
                torch.rand((r // 128, c // 128), generator=rng) + 0.1 for r, c in shapes
            ]
            for rank in range(2):
                w_fp8 = DwdpWeights(
                    "hetero_fp8",
                    layers,
                    group=None,
                    group_rank=rank,
                    group_size=2,
                    device=torch.device("cpu"),
                    dummy_load=False,
                )
                projs = []
                for li, (r, c) in enumerate(shapes):
                    proj = _FakeLinear(
                        r,
                        c,
                        dtype=torch.float8_e4m3fn,
                        quant_method=_FakeFp8Method(),
                        with_scale=True,
                    )
                    proj.weight_scale_inv.data.copy_(ref_scales[li])
                    w_fp8.register(
                        li, owner=nn.Module(), projs=[("proj", "replicated", proj)]
                    )
                    projs.append(proj)
                w_fp8.commit_registered()
                self.assertTrue(w_fp8.is_bound)
                store = w_fp8._store
                self.assertEqual(store.slots.shape[1], 512 * 256)
                store.group_rank = rank
                store._unit_offset = []
                off = 0
                for lay in store.layouts:
                    store._unit_offset.append(off)
                    off += lay.shard_numel
                store.shard = torch.zeros(off, dtype=torch.float8_e4m3fn)
                for li, proj in enumerate(projs):
                    proj.weight.weight_loader(proj.weight, refs[li])
                    self.assertTrue(torch.equal(proj.weight_scale_inv, ref_scales[li]))
                store.check_loaded()
                rank_stores.append(store)
                rank_projs.append(projs)

            # Verify bit-exact rotated gather for BOTH small layer 0 and large layer 3.
            for u in (0, 3):
                lay = rank_stores[0].layouts[u]
                slot = torch.zeros(
                    rank_stores[0].slots.shape[1], dtype=torch.float8_e4m3fn
                )
                for op in lay.copy_ops(rank=1):
                    base = rank_stores[op.src_rank]._unit_offset[u]
                    src = rank_stores[op.src_rank].shard[
                        base + op.src_offset : base + op.src_offset + op.rows * op.cols
                    ]
                    slot[op.dst_offset : op.dst_offset + op.rows * op.cols].copy_(src)
                spec = lay.specs[0]
                got = slot[
                    spec.slot_offset : spec.slot_offset + spec.shape[0] * spec.shape[1]
                ].view(*spec.shape)
                self.assertTrue(
                    torch.equal(got.view(torch.uint8), refs[u].view(torch.uint8))
                )

    def test_commit_registered_is_atomic_when_later_layer_scale_is_meta(self):
        with (
            patch(
                "sglang.kernels.ops.quantization.fp8_kernel.is_fp8_fnuz",
                return_value=False,
            ),
            patch(
                "sglang.srt.model_loader.utils.should_deepgemm_weight_requant_ue8m0",
                return_value=False,
            ),
        ):
            w = DwdpWeights(
                "atomic_test",
                [0, 1],
                group=None,
                group_rank=0,
                group_size=2,
                device=torch.device("cpu"),
                dummy_load=False,
            )
            p0 = _FakeLinear(
                256,
                256,
                dtype=torch.float8_e4m3fn,
                quant_method=_FakeFp8Method(),
                with_scale=True,
                scale_meta=False,
            )
            p1 = _FakeLinear(
                256,
                256,
                dtype=torch.float8_e4m3fn,
                quant_method=_FakeFp8Method(),
                with_scale=True,
                scale_meta=True,
            )
            orig_ptr0 = p0.weight.data_ptr()
            w.register(0, owner=nn.Module(), projs=[("proj", "replicated", p0)])
            w.register(1, owner=nn.Module(), projs=[("proj", "replicated", p1)])
            with self.assertRaisesRegex(ValueError, "must be materialized"):
                w.commit_registered()
            # Layer 0 must remain completely untouched (zero partial binding).
            self.assertFalse(w.is_bound)
            self.assertEqual(p0.weight.data_ptr(), orig_ptr0)
            self.assertFalse(getattr(p0, "_dwdp_managed_weight", False))

    def test_bind_pair_heterogeneous_layers_prevalidated_atomically(self):
        # Case 1: Codex heterogeneous non-saving 2-layer family via bind_pair()
        # must NOT bind layer 0 and crash on layer 1; it skips atomically.
        w_nosave = DwdpWeights(
            "pair_nosave",
            [0, 1],
            group=None,
            group_rank=0,
            group_size=2,
            device=torch.device("cpu"),
            dummy_load=False,
        )
        qm = UnquantizedLinearMethod()
        in0 = _FakeLinear(128, 128, dtype=torch.bfloat16, quant_method=qm)
        out0 = _FakeLinear(128, 128, dtype=torch.bfloat16, quant_method=qm)
        in1 = _FakeLinear(256, 128, dtype=torch.bfloat16, quant_method=qm)
        out1 = _FakeLinear(128, 256, dtype=torch.bfloat16, quant_method=qm)
        with patch(
            "sglang.srt.layers.communication.dense_dwdp.manager.get_group_rank_size",
            return_value=(0, 1),
        ):
            w_nosave.bind_pair(0, owner=nn.Module(), in_proj=in0, out_proj=out0)
            # Staged weight storage is released to meta immediately (avoiding
            # multi-layer GPU buildup on Kimi-K3's 69 KDA pairs before build()),
            # without creating a store or binding layer 0 prematurely.
            self.assertFalse(w_nosave.is_bound)
            self.assertTrue(in0.weight.is_meta)
            self.assertTrue(out0.weight.is_meta)
            w_nosave.bind_pair(1, owner=nn.Module(), in_proj=in1, out_proj=out1)
            self.assertTrue(in1.weight.is_meta)
            self.assertTrue(out1.weight.is_meta)
            w_nosave.commit_registered()
            self.assertFalse(w_nosave.is_bound)
            # Atomic skip materializes all skipped weights back onto target device.
            for p, expected_shape in (
                (in0, (128, 128)),
                (out0, (128, 128)),
                (in1, (256, 128)),
                (out1, (128, 256)),
            ):
                self.assertFalse(p.weight.is_meta)
                self.assertEqual(p.weight.device, torch.device("cpu"))
                self.assertEqual(tuple(p.weight.shape), expected_shape)
                self.assertFalse(getattr(p, "_dwdp_managed_weight", False))

        # Case 2: Heterogeneous saving 6-layer family via bind_pair() sizes
        # ShardStore slots to the largest layer across the whole family.
        w_save = DwdpWeights(
            "pair_save",
            list(range(6)),
            group=None,
            group_rank=0,
            group_size=4,
            device=torch.device("cpu"),
            dummy_load=False,
        )
        with patch(
            "sglang.srt.layers.communication.dense_dwdp.manager.get_group_rank_size",
            return_value=(0, 1),
        ):
            for li in range(6):
                rows = 512 if li == 5 else 256
                w_save.bind_pair(
                    li,
                    owner=nn.Module(),
                    in_proj=_FakeLinear(
                        rows, 128, dtype=torch.bfloat16, quant_method=qm
                    ),
                    out_proj=_FakeLinear(
                        128, rows, dtype=torch.bfloat16, quant_method=qm
                    ),
                )
            w_save.commit_registered()
        self.assertTrue(w_save.is_bound)
        max_slot = max(lay.slot_numel for lay in w_save._store.layouts)
        self.assertEqual(w_save._store.slots.shape[1], max_slot)

    def test_deepseek_decoder_layer_skips_mla_on_idle_rank_with_deferred_global_partial(
        self,
    ):
        from sglang.srt.layers.layer_boundary.output import UnreducedOutput
        from sglang.srt.layers.layer_boundary.residual.stream import (
            Contribution,
            OwedOutput,
        )
        from sglang.srt.models.deepseek_v2 import DeepseekV2DecoderLayer

        fake_tp = types.SimpleNamespace(
            ranks=[0, 1, 2, 3], rank_in_group=0, world_size=4
        )
        fake_par = types.SimpleNamespace(tp_group=fake_tp, attn_tp_size=1)

        class _RecordingPrefetch:
            def __init__(self):
                self.waits = []
                self.issues = []
                self.releases = []
                self.wait_issued_calls = 0
                self.drop_issued_calls = 0

            def wait(self, unit: int) -> None:
                self.waits.append(unit)

            def issue(self, unit: int) -> None:
                self.issues.append(unit)

            def release(self, unit: int) -> None:
                self.releases.append(unit)

            def wait_issued(self) -> None:
                self.wait_issued_calls += 1

            def drop_issued(self) -> None:
                self.drop_issued_calls += 1

        class _StubAttn(nn.Module):
            def __init__(self):
                super().__init__()
                self.seen_rows = []

            @contextlib.contextmanager
            def maybe_use_decode_attn_tp(self, forward_batch):
                yield

            def forward(self, positions, hidden_states, **kwargs):
                self.seen_rows.append(hidden_states.shape[0])
                return hidden_states

        class _StubAttnBoundary:
            input_on_attn_tp_slices = False

            def prepare(self, hidden_states, forward_batch, **kwargs):
                # Simulates attn_boundary.prepare() completing a deferred DP
                # reduce_to_dp_local / scatter back to this rank's local rows.
                if isinstance(hidden_states, OwedOutput):
                    hidden_states = hidden_states.contribution.complete()
                elif isinstance(hidden_states, UnreducedOutput):
                    hidden_states = hidden_states.complete()
                return hidden_states

            def finish(self, hidden_states, forward_batch):
                return hidden_states

        class _StubFfnExit:
            def __enter__(self):
                return self

            def __exit__(self, *exc_info):
                return False

            def finish(self, hidden_states):
                return hidden_states

        class _StubFfnBoundary:
            def prepare(self, hidden_states, forward_batch):
                return hidden_states

            def exit(self, forward_batch):
                return _StubFfnExit()

        class _StubDeepseekLayer(DeepseekV2DecoderLayer):
            def __init__(self, dwdp: DenseDwdp, layer_id: int = 1):
                nn.Module.__init__(self)
                self.layer_id = layer_id
                self._dense_dwdp = dwdp
                self.attn_boundary = _StubAttnBoundary()
                self.ffn_boundary = _StubFfnBoundary()
                self.self_attn = _StubAttn()
                self.mlp = lambda h, fb, alloc: h
                self.prefetch_kv_after_mlp = False

            def _resolve_gfx95_quant_format(self) -> str:
                return ""

        with (
            patch(
                "sglang.srt.layers.communication.dense_dwdp.manager.get_parallel",
                return_value=fake_par,
            ),
            patch("torch.distributed.new_group", return_value="fake_group"),
            patch("torch.cuda.current_device", return_value=0),
            patch(
                "sglang.srt.layers.communication.dense_dwdp.manager.torch.device",
                return_value=torch.device("cpu"),
            ),
        ):
            dwdp = DenseDwdp(
                group_size=4,
                mla_layers=[0, 1],
                shared_expert_layers=[0, 1],
                dummy_load=True,
            )

        mla_pf = _RecordingPrefetch()
        shared_pf = _RecordingPrefetch()
        dwdp.mla._prefetch = mla_pf
        dwdp.shared._prefetch = shared_pf
        layer = _StubDeepseekLayer(dwdp, layer_id=1)

        # Eager SUM_LEN prefill on an idle DP rank: FfnExit.finish() from layer 0
        # leaves a nonempty global partial [8, 16] inside OwedOutput/UnreducedOutput,
        # which attn_boundary.prepare() scatters back to 0 local rows.
        global_partial = torch.ones((8, 16), dtype=torch.bfloat16)
        owed_global = OwedOutput(
            Contribution(
                value=global_partial,
                update=None,
                owed=UnreducedOutput(
                    partial=global_partial,
                    reduce_to_dp_local=lambda _t: torch.empty(
                        (0, 16), dtype=torch.bfloat16
                    ),
                ),
            )
        )
        fake_ctx = types.SimpleNamespace(
            input_scattered=False,
            clear_attn_inputs=lambda: None,
        )
        with (
            patch(
                "sglang.srt.models.deepseek_v2.get_attn_tp_context",
                return_value=fake_ctx,
            ),
            patch(
                "sglang.srt.models.deepseek_v2.maybe_prefetch_next_full_attention_kv"
            ),
        ):
            layer.forward(
                positions=torch.empty((0,), dtype=torch.int64),
                hidden_states=owed_global,
                forward_batch=types.SimpleNamespace(),
                zero_allocator=None,
            )

        # MLA must be skipped on the idle rank while shared_experts keeps FFN sync.
        self.assertEqual(layer.self_attn.seen_rows, [0])
        self.assertEqual(mla_pf.waits, [])
        self.assertEqual(mla_pf.issues, [])
        self.assertEqual(mla_pf.wait_issued_calls, 0)
        self.assertEqual(shared_pf.waits, [1])
        self.assertEqual(shared_pf.issues, [0])
        self.assertEqual(shared_pf.wait_issued_calls, 1)

        # When input_scattered=True (or local tokens > 0), MLA must NOT be skipped.
        fake_ctx.input_scattered = True
        with (
            patch(
                "sglang.srt.models.deepseek_v2.get_attn_tp_context",
                return_value=fake_ctx,
            ),
            patch(
                "sglang.srt.models.deepseek_v2.maybe_prefetch_next_full_attention_kv"
            ),
        ):
            layer.forward(
                positions=torch.empty((0,), dtype=torch.int64),
                hidden_states=torch.empty((0, 16), dtype=torch.bfloat16),
                forward_batch=types.SimpleNamespace(),
                zero_allocator=None,
            )
        self.assertEqual(mla_pf.waits, [1])
        self.assertEqual(mla_pf.issues, [0])
        self.assertEqual(mla_pf.wait_issued_calls, 1)

        # Active / MAX_LEN-padded rank (positions.shape[0] > 0) also gathers MLA.
        fake_ctx.input_scattered = False
        with (
            patch(
                "sglang.srt.models.deepseek_v2.get_attn_tp_context",
                return_value=fake_ctx,
            ),
            patch(
                "sglang.srt.models.deepseek_v2.maybe_prefetch_next_full_attention_kv"
            ),
        ):
            layer.forward(
                positions=torch.arange(4, dtype=torch.int64),
                hidden_states=torch.ones((4, 16), dtype=torch.bfloat16),
                forward_batch=types.SimpleNamespace(),
                zero_allocator=None,
            )
        self.assertEqual(mla_pf.waits, [1, 1])
        self.assertEqual(mla_pf.wait_issued_calls, 2)

        # When DWDP is disabled (_dense_dwdp is None), eager DeepSeek layers
        # must not read positions.shape at all on the non-DWDP path.
        class _CountingPositions:
            def __init__(self):
                self.shape_reads = 0

            @property
            def shape(self):
                self.shape_reads += 1
                return (4,)

        non_dwdp_layer = _StubDeepseekLayer(None, layer_id=1)
        pos_proxy = _CountingPositions()
        with patch(
            "sglang.srt.models.deepseek_v2.maybe_prefetch_next_full_attention_kv"
        ):
            non_dwdp_layer.forward(
                positions=pos_proxy,
                hidden_states=torch.ones((4, 16), dtype=torch.bfloat16),
                forward_batch=types.SimpleNamespace(),
                zero_allocator=None,
            )
        self.assertEqual(pos_proxy.shape_reads, 0)

    def test_block_fp8_as_mxfp8_rejected_and_dwdp_managed_sets_mxfp8_ready_false(self):
        # block_fp8_as_mxfp8 converts weight_scale_inv into a separate MXFP8 view
        # during process_weights_after_loading_block_quant; Dense DWDP must skip
        # it rather than leaving layer.block_fp8_mxfp8_ready uninitialized.
        mxfp8_view_proj = _FakeLinear(
            512,
            512,
            dtype=torch.float8_e4m3fn,
            quant_method=_FakeFp8Method(block_fp8_as_mxfp8=True),
            with_scale=True,
        )
        self.assertIsNone(_block_fp8_block_size(mxfp8_view_proj))

        # Defensively, process_weights_after_loading_block_quant must still
        # initialize layer.block_fp8_mxfp8_ready = False on _dwdp_managed_weight
        # layers so apply() never raises AttributeError.
        managed = _FakeLinear(
            512,
            512,
            dtype=torch.float8_e4m3fn,
            quant_method=_FakeFp8Method(block_fp8_as_mxfp8=True),
            with_scale=True,
        )
        managed._dwdp_managed_weight = True
        managed.quant_method.process_weights_after_loading_block_quant(managed)
        self.assertFalse(managed.small_m_w8a16)
        self.assertFalse(managed.block_fp8_mxfp8_ready)

    def test_validate_dwdp_rejects_cpu_offload_flags_upfront(self):
        hf_cfg = types.SimpleNamespace(
            architectures=["DeepseekV3ForCausalLM"], model_type="deepseek_v3"
        )
        fake_view = types.SimpleNamespace(attn_cp_size=1, attn_dp_size=4)
        for flag, offload_kwargs in (
            ("--dense-dwdp-size", {"cpu_offload_gb": 1.0, "offload_group_size": -1}),
            ("--dense-dwdp-size", {"cpu_offload_gb": 0.0, "offload_group_size": 2}),
            (
                "--shared-experts-dwdp-size",
                {"cpu_offload_gb": 1.0, "offload_group_size": -1},
            ),
        ):
            cfg_arch = (
                types.SimpleNamespace(
                    architectures=["KimiK3ForConditionalGeneration"],
                    model_type="kimi_k3",
                )
                if flag == "--shared-experts-dwdp-size"
                else hf_cfg
            )
            fake_cfg = types.SimpleNamespace(
                disaggregation_mode="prefill",
                tp_size=8,
                pp_size=1,
                load_format="auto",
                weight_cache_mode="off",
                model_path="/tmp/fake-model",
                attn_dp_size=4,
                enable_two_batch_overlap=False,
                cuda_graph_config=None,
                **offload_kwargs,
            )
            with (
                patch(
                    "sglang.srt.arg_groups.parallel_hook.resolving_view",
                    return_value=fake_cfg,
                ),
                patch(
                    "sglang.srt.arg_groups.parallel_hook.resolved_view",
                    return_value=fake_view,
                ),
                patch(
                    "sglang.srt.arg_groups.parallel_hook.model_config_of",
                    return_value=types.SimpleNamespace(hf_config=cfg_arch),
                ),
            ):
                with self.assertRaisesRegex(ValueError, "CPU weight offloading"):
                    _validate_dwdp(object(), flag=flag, size=4)

    def test_deferral_restricted_to_supported_methods_and_preserves_defaults(self):
        # Unquantized (None) without bias can defer; bias=True cannot.
        self.assertTrue(DenseDwdp.can_defer(None, ("layers.0.self_attn.o_proj",)))
        self.assertFalse(
            DenseDwdp.can_defer(None, ("layers.0.self_attn.o_proj",), has_bias=True)
        )

        # Unsupported quant configs (e.g. W4A16, NVFP4, custom methods without
        # supports_dense_dwdp_defer) must NOT defer onto meta, preserving all
        # constructor-initialized parameters and buffers natively.
        class _UnsupportedQuantConfig:
            pass

        self.assertFalse(
            DenseDwdp.can_defer(
                _UnsupportedQuantConfig(), ("layers.0.mlp.shared_experts.down_proj",)
            )
        )

        # Block-FP8 Fp8Config defers; per-tensor FP8 and MXFP8 do not, unless the
        # layer prefix is in ignored_layers (which resolves to UnquantizedLinearMethod).
        with (
            patch(
                "sglang.kernels.ops.quantization.fp8_kernel.is_fp8_fnuz",
                return_value=False,
            ),
            patch(
                "sglang.srt.layers.quantization.fp8.Fp8LinearMethod.__init__",
                lambda self, qcfg: (
                    (
                        setattr(self, "quant_config", qcfg),
                        setattr(
                            self, "block_quant", qcfg.weight_block_size is not None
                        ),
                        setattr(
                            self,
                            "is_checkpoint_fp8_serialized",
                            qcfg.is_checkpoint_fp8_serialized,
                        ),
                        setattr(self, "use_mxfp8", qcfg.use_mxfp8),
                        setattr(self, "block_fp8_as_mxfp8", False),
                        setattr(self, "convert_mxfp8_to_block", False),
                        setattr(self, "use_marlin", False),
                        setattr(self, "use_npu_block_fp8", False),
                        setattr(self, "use_xpu_w8a16", False),
                        setattr(
                            self,
                            "weight_block_size",
                            qcfg.weight_block_size,
                        ),
                        setattr(
                            self,
                            "w8a8_block_fp8_linear",
                            deepgemm_w8a8_block_fp8_linear_with_fallback,
                        ),
                    )[-1]
                    and None
                ),
            ),
        ):
            block_cfg = Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="dynamic",
                weight_block_size=[128, 128],
            )
            self.assertTrue(
                DenseDwdp.can_defer(block_cfg, ("layers.0.self_attn.o_proj",))
            )

            per_tensor_cfg = Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="dynamic",
                weight_block_size=None,
                ignored_layers=["layers.0.self_attn.o_proj"],
            )
            self.assertFalse(
                DenseDwdp.can_defer(per_tensor_cfg, ("layers.1.self_attn.o_proj",))
            )
            self.assertTrue(
                DenseDwdp.can_defer(per_tensor_cfg, ("layers.0.self_attn.o_proj",))
            )

            mxfp8_cfg = Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="dynamic",
                use_mxfp8=True,
            )
            self.assertFalse(
                DenseDwdp.can_defer(mxfp8_cfg, ("layers.0.self_attn.o_proj",))
            )

        # Any unexpected meta parameter or buffer must raise instead of silently
        # substituting uninitialized torch.empty() over constructor defaults.
        with torch.device("meta"):
            mod_with_buf = nn.Module()
            mod_with_buf.register_buffer("weight_shape", torch.tensor([64, 32]))
            mod_with_param = nn.Module()
            mod_with_param.bias = nn.Parameter(
                torch.zeros(64, dtype=torch.bfloat16), requires_grad=False
            )
        with self.assertRaisesRegex(RuntimeError, "deferred buffer 'weight_shape'"):
            _materialize_deferred_scales(mod_with_buf, torch.device("cpu"))
        with self.assertRaisesRegex(RuntimeError, "deferred parameter 'bias'"):
            _materialize_deferred_scales(mod_with_param, torch.device("cpu"))
        with self.assertRaisesRegex(RuntimeError, "deferred buffer 'weight_shape'"):
            _materialize_deferred_weight(mod_with_buf, torch.device("cpu"))
        with self.assertRaisesRegex(RuntimeError, "deferred parameter 'bias'"):
            _materialize_deferred_weight(mod_with_param, torch.device("cpu"))

    def test_fp8_shard_store_enforces_copy_with_check_dtype_rules(self):
        # Mismatched BF16 checkpoint weights must NOT silently downcast into an
        # FP8 ShardStore on any rank or any loader path (merged col, col, row 1D,
        # row 2D col-split, replicated), and must leave _loaded/shard untouched.
        params = [((1024, 256), 2), ((256, 512), 0), ((512, 256), 1)]
        layout = UnitLayout(params, group_size=4)
        for rank in (0, 3):
            with self.subTest(rank=rank):
                store = ShardStore(
                    unit_layers=[0],
                    slot_numel=layout.slot_numel,
                    num_slots=2,
                    dtype=torch.float8_e4m3fn,
                    device=torch.device("cpu"),
                    dummy_load=False,
                )
                store.add_unit(0, layout)
                store.group_rank = rank
                store._unit_offset = [0]
                store.shard = torch.zeros(layout.shard_numel, dtype=torch.float8_e4m3fn)

                # Even when rank 3 owns none of [0, 128) on param 0, BF16 -> FP8
                # must still raise ValueError before mutating _loaded or shard.
                bad_bf16_slice = torch.ones((128, 256), dtype=torch.bfloat16)
                with self.assertRaisesRegex(ValueError, "Downcasting not allowed"):
                    store.load(0, 0, bad_bf16_slice, row_offset=0)
                with self.assertRaisesRegex(ValueError, "Downcasting not allowed"):
                    store.load(0, 1, torch.ones((256, 512), dtype=torch.bfloat16))
                with self.assertRaisesRegex(ValueError, "Downcasting not allowed"):
                    store.load(0, 2, torch.ones((512, 256), dtype=torch.bfloat16))
                self.assertEqual(store._loaded[0], {})
                self.assertTrue(
                    torch.equal(
                        store.shard.view(torch.uint8),
                        torch.zeros(layout.shard_numel, dtype=torch.uint8),
                    )
                )

                # Subsequent valid FP8 loads succeed cleanly.
                fp8_w0 = torch.ones((512, 256), dtype=torch.float8_e4m3fn)
                fp8_w1 = torch.ones((256, 512), dtype=torch.float8_e4m3fn)
                fp8_w2 = torch.ones((512, 256), dtype=torch.float8_e4m3fn)
                store.load(0, 0, fp8_w0, row_offset=0)
                store.load(0, 0, fp8_w0, row_offset=512)
                store.load(0, 1, fp8_w1)
                store.load(0, 2, fp8_w2)
                store.check_loaded()

        # Respect SGLANG_QUANT_ALLOW_DOWNCASTING opt-in via copy_with_check.
        store_opt = ShardStore(
            unit_layers=[0],
            slot_numel=layout.slot_numel,
            num_slots=2,
            dtype=torch.float8_e4m3fn,
            device=torch.device("cpu"),
            dummy_load=False,
        )
        store_opt.add_unit(0, layout)
        store_opt.group_rank = 0
        store_opt._unit_offset = [0]
        store_opt.shard = torch.zeros(layout.shard_numel, dtype=torch.float8_e4m3fn)
        with patch(
            "sglang.srt.layers.parameter.envs.SGLANG_QUANT_ALLOW_DOWNCASTING.get",
            return_value=True,
        ):
            store_opt.load(0, 2, torch.ones((512, 256), dtype=torch.bfloat16))
        self.assertTrue(
            torch.equal(
                store_opt._piece(0, len(layout.pieces) - 1).float(),
                torch.ones((128, 256), dtype=torch.float32),
            )
        )

    def test_online_weight_updates_and_reloads_rejected_before_mutation(self):
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            WeightUpdater,
            _model_load_weights_direct,
        )

        fake_tp = types.SimpleNamespace(
            ranks=[0, 1, 2, 3], rank_in_group=0, world_size=4
        )
        fake_par = types.SimpleNamespace(tp_group=fake_tp, attn_tp_size=1)
        with (
            patch(
                "sglang.srt.layers.communication.dense_dwdp.manager.get_parallel",
                return_value=fake_par,
            ),
            patch("torch.distributed.new_group", return_value="fake_group"),
            patch("torch.cuda.current_device", return_value=0),
            patch(
                "sglang.srt.layers.communication.dense_dwdp.manager.torch.device",
                return_value=torch.device("cpu"),
            ),
            patch(
                "sglang.srt.layers.communication.dense_dwdp.manager.get_group_rank_size",
                return_value=(0, 1),
            ),
            patch(
                "sglang.kernels.ops.quantization.fp8_kernel.is_fp8_fnuz",
                return_value=False,
            ),
            patch(
                "sglang.srt.model_loader.utils.should_deepgemm_weight_requant_ue8m0",
                return_value=False,
            ),
        ):
            dwdp = DenseDwdp(
                group_size=4,
                mla_layers=[0],
                dummy_load=False,
            )
            model = nn.Module()
            model.sibling = nn.Linear(8, 8, bias=False)
            model.sibling.weight.data.fill_(3.0)
            model.owner = nn.Module()
            model.owner.proj = _FakeLinear(
                512,
                256,
                dtype=torch.float8_e4m3fn,
                quant_method=_FakeFp8Method(),
                with_scale=True,
            )
            dwdp.mla.register(
                0,
                owner=model.owner,
                projs=[("proj", "replicated", model.owner.proj)],
            )
            dwdp.mla.commit_registered()
            self.assertTrue(dwdp.is_bound)

            # Complete initial startup load on the backing shard store.
            store = dwdp.mla._store
            store.group = None
            store.group_rank = 0
            store._unit_offset = [0]
            store.shard = torch.zeros(store.layouts[0].shard_numel, dtype=store.dtype)
            init_w = torch.ones((512, 256), dtype=torch.float8_e4m3fn)
            model.owner.proj.weight.weight_loader(model.owner.proj.weight, init_w)
            with (
                patch("torch.cuda.synchronize"),
                patch("torch.distributed.barrier"),
            ):
                dwdp.finish_load()
            self.assertTrue(dwdp.load_complete)

        # Even if owner clears its own _derived_weight_cache_error (as Kimi-K3's
        # _merge_front_weights does), the bound projection retains the guard.
        model.owner._derived_weight_cache_error = None

        sibling_before = model.sibling.weight.detach().clone()
        slot_before = store.slots.detach().clone()
        shard_before = store.shard.detach().clone()

        updater = WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=lambda *a, **kw: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: None,
        )
        with patch(
            "sglang.srt.weight_cache.utils.get_model",
            return_value=types.SimpleNamespace(weight_cache_mode="off"),
        ):
            self.assertEqual(
                updater.load_rejection("begin_weight_update"), _ONLINE_UPDATE_ERROR
            )
            # Direct online update via WeightUpdater must reject before mutation.
            self.assertEqual(
                updater.update_weights_from_tensor(
                    [
                        ("sibling.weight", torch.zeros_like(sibling_before)),
                        (
                            "owner.proj.weight",
                            torch.zeros((512, 256), dtype=torch.float8_e4m3fn),
                        ),
                    ],
                    load_format="direct",
                ),
                (False, _ONLINE_UPDATE_ERROR),
            )
            # Standard tensor / disk / distributed / IPC updates must reject before mutation.
            self.assertEqual(
                updater.update_weights_from_tensor(
                    [("sibling.weight", torch.zeros_like(sibling_before))],
                    load_format=None,
                ),
                (False, _ONLINE_UPDATE_ERROR),
            )
            self.assertEqual(
                updater.update_weights_from_disk("/tmp/unused", "auto"),
                (False, _ONLINE_UPDATE_ERROR),
            )
            self.assertEqual(
                updater.load_weights_from_distributed(
                    [("sibling.weight", torch.zeros_like(sibling_before))]
                ),
                (False, _ONLINE_UPDATE_ERROR),
            )
            self.assertEqual(
                updater.update_weights_from_ipc(types.SimpleNamespace(zmq_handles=[])),
                (False, _ONLINE_UPDATE_ERROR),
            )

        # Direct bypass of WeightUpdater via _model_load_weights_direct must also
        # reject before mutating sibling or rotating slot storage.
        with self.assertRaisesRegex(RuntimeError, "Online weight updates"):
            _model_load_weights_direct(
                model,
                [
                    ("sibling.weight", torch.zeros_like(sibling_before)),
                    (
                        "owner.proj.weight",
                        torch.zeros((512, 256), dtype=torch.float8_e4m3fn),
                    ),
                ],
            )

        # Post-startup reload via DenseDwdp.check_can_load() or ShardStore.load()
        # must reject cleanly with _ONLINE_UPDATE_ERROR rather than mutating or
        # tripping _mark_loaded() mid-reload.
        with self.assertRaisesRegex(RuntimeError, "Online weight updates"):
            dwdp.check_can_load()
        with self.assertRaisesRegex(RuntimeError, "Online weight updates"):
            model.owner.proj.weight.weight_loader(
                model.owner.proj.weight,
                torch.zeros((512, 256), dtype=torch.float8_e4m3fn),
            )

        self.assertTrue(torch.equal(model.sibling.weight, sibling_before))
        self.assertTrue(
            torch.equal(store.slots.view(torch.uint8), slot_before.view(torch.uint8))
        )
        self.assertTrue(
            torch.equal(store.shard.view(torch.uint8), shard_before.view(torch.uint8))
        )

    def test_consolidated_commit_and_fp8_method_owns_eligibility(self):
        # DwdpWeights consolidates register() and bind_pair() into one commit path.
        self.assertFalse(hasattr(DwdpWeights, "_commit_pending_pairs"))

        # Fp8LinearMethod.dense_dwdp_block_size() is the single source of truth
        # for block-FP8 DWDP compatibility (both config-level and layer-level).
        with (
            patch(
                "sglang.kernels.ops.quantization.fp8_kernel.is_fp8_fnuz",
                return_value=False,
            ),
            patch(
                "sglang.srt.model_loader.utils.should_deepgemm_weight_requant_ue8m0",
                return_value=False,
            ),
        ):
            qm_ok = _FakeFp8Method()
            proj_ok = _FakeLinear(
                512, 512, dtype=torch.float8_e4m3fn, quant_method=qm_ok, with_scale=True
            )
            self.assertEqual(qm_ok.dense_dwdp_block_size(None), (128, 128))
            self.assertEqual(qm_ok.dense_dwdp_block_size(proj_ok), (128, 128))
            self.assertEqual(_block_fp8_block_size(proj_ok), (128, 128))

            # Static activation scheme (creates input_scale) must be rejected.
            qm_static = _FakeFp8Method()
            qm_static.quant_config = types.SimpleNamespace(activation_scheme="static")
            proj_static = _FakeLinear(
                512,
                512,
                dtype=torch.float8_e4m3fn,
                quant_method=qm_static,
                with_scale=True,
            )
            self.assertIsNone(qm_static.dense_dwdp_block_size(None))
            self.assertIsNone(_block_fp8_block_size(proj_static))

            # XPU W8A16 path must be rejected.
            qm_xpu = _FakeFp8Method()
            qm_xpu.use_xpu_w8a16 = True
            self.assertIsNone(qm_xpu.dense_dwdp_block_size(None))

    def test_deepseek_v3_dense_dwdp_excludes_first_k_dense_mlp_family(self):
        import inspect

        from sglang.srt.models.deepseek_v2 import (
            DeepseekV2DecoderLayer,
            DeepseekV2Model,
        )

        model_src = inspect.getsource(DeepseekV2Model.__init__)
        layer_src = inspect.getsource(DeepseekV2DecoderLayer.__init__)
        self.assertNotIn("dense_mlp", model_src)
        self.assertNotIn("dense_mlp", layer_src)

    def test_dwdp_managed_block32_fp8_sets_power_of_two_on_b200_deepgemm(self):
        # On B200 with DeepGEMM UE8M0 enabled, [32, 32] block-FP8 scales must
        # still set weight_scale_inv.power_of_two without touching layer.weight.
        from sglang.srt.layers import deep_gemm_wrapper

        for scale_val, expected_pot in ((0.5, True), (0.75, False)):
            with self.subTest(scale_val=scale_val):
                proj = _FakeLinear(
                    256,
                    256,
                    dtype=torch.float8_e4m3fn,
                    quant_method=_FakeFp8Method(weight_block_size=(32, 32)),
                    with_scale=True,
                    scale_block=(32, 32),
                )
                proj.weight_scale_inv.data.fill_(scale_val)
                proj._dwdp_managed_weight = True
                with patch.object(deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", True):
                    proj.quant_method.process_weights_after_loading_block_quant(proj)
                self.assertEqual(proj.weight_scale_inv.power_of_two, expected_pot)
                self.assertFalse(proj.block_fp8_mxfp8_ready)

    def test_slot_prefetcher_tracks_pending_unit_by_slot_o1(self):
        class _FakeEvent:
            def __init__(self):
                self.recorded = 0

            def record(self, _stream):
                self.recorded += 1

        class _FakeStream:
            def __init__(self):
                self.waited = []

            def wait_event(self, ev):
                self.waited.append(ev)

        copies = []
        current_stream = _FakeStream()
        copy_stream = _FakeStream()
        with (
            patch("torch.cuda.Stream", return_value=copy_stream),
            patch(
                "torch.cuda.stream",
                side_effect=lambda _s: contextlib.nullcontext(),
            ),
            patch("torch.cuda.Event", side_effect=_FakeEvent),
            patch("torch.cuda.current_stream", return_value=current_stream),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            pf = SlotPrefetcher(
                lambda u, _s: copies.append(u),
                num_slots=2,
                device=torch.device("cpu"),
            )
            # Active path: wait(0) clears _slot_unit[0], then issue(2) populates slot 0.
            pf.issue(0)
            self.assertEqual(pf._slot_unit, [0, None])
            pf.wait(0)
            self.assertEqual(pf._slot_unit, [None, None])
            pf.issue(1)
            pf.issue(2)
            self.assertEqual(pf._slot_unit, [2, 1])

            # Idle skip: unit 1 is never waited on; issuing unit 3 (same slot 1)
            # evicts stale unit 1 in O(1) via _slot_unit[1].
            pf.wait(2)
            pf.issue(3)
            self.assertNotIn(1, pf._pending)
            self.assertIn(3, pf._pending)
            self.assertEqual(pf._slot_unit, [None, 3])
            self.assertEqual(copies, [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()

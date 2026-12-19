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
)
from sglang.srt.layers.communication.dense_dwdp.store import ShardStore
from sglang.srt.layers.linear import LinearBase, MergedColumnParallelLinear
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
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
        convert_mxfp8_to_block: bool = False,
        use_marlin: bool = False,
        use_npu_block_fp8: bool = False,
    ):
        self.block_quant = block_quant
        self.weight_block_size = list(weight_block_size) if weight_block_size else None
        self.is_checkpoint_fp8_serialized = is_checkpoint_fp8_serialized
        self.use_mxfp8 = use_mxfp8
        self.convert_mxfp8_to_block = convert_mxfp8_to_block
        self.use_marlin = use_marlin
        self.use_npu_block_fp8 = use_npu_block_fp8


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

        # Must skip when SM100 DeepGEMM would requantize non-UE8M0 scales in place.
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
            fp8_non_ue8m0 = _FakeLinear(
                1024,
                512,
                dtype=torch.float8_e4m3fn,
                quant_method=_FakeFp8Method(),
                with_scale=True,
                scale_ue8m0=False,
            )
            self.assertIsNone(_block_fp8_block_size(fp8_non_ue8m0))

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


if __name__ == "__main__":
    unittest.main()

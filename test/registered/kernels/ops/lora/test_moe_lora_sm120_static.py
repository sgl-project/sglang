"""CPU-runnable static validation for SM120 MoE LoRA plans, dispatch, and SMEM budgets."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from sglang.kernels.ops.lora.moe.activation import ActivationFn
from sglang.kernels.ops.lora.moe.cutedsl.sm120_common import (
    SM120_BUFFER_ALIGN_BYTES,
    SM120_SF_ALIGN_BYTES,
    SM120_SMEM_CAPACITY_BYTES,
    SM120_TWO_CTA_SMEM_LIMIT_BYTES,
    align_up,
    compute_sm120_blockscaled_budget,
    compute_sm120_dense_ab_budget,
    sm120_header_bytes,
    sm120_lora_tile_k,
)
from sglang.srt.lora.dense.plan import (
    DenseLoraKind,
    DensePlanTable,
)
from sglang.srt.lora.dense.plan import load_plans as load_dense_plans
from sglang.srt.lora.moe.plan import (
    BFamily,
    _load_plans,
    _PlansFileModel,
    resolve_plans,
)
from sglang.srt.lora.utils import Phase, architecture_for_capability
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_REPO_ROOT = Path(__file__).resolve().parents[5]
_CUTEDSL_DIR = _REPO_ROOT / "python/sglang/kernels/ops/lora/moe/cutedsl"
_CONFIG_DIR = _REPO_ROOT / "python/sglang/srt/lora/moe/configs"


def test_architecture_for_capability_maps_sm120():
    assert architecture_for_capability(8) == "default"
    assert architecture_for_capability(9) == "sm90"
    assert architecture_for_capability(10) == "sm100"
    assert architecture_for_capability(11) == "sm100"
    assert architecture_for_capability(12) == "sm120"


def test_sm120_plans_json_passes_schema_validation():
    plans_path = _CONFIG_DIR / "sm120.plans.json"
    assert plans_path.is_file()
    raw = json.loads(plans_path.read_text())
    validated = _PlansFileModel.model_validate(raw)
    assert validated.scenarios
    assert validated.fallback
    loaded = _load_plans("sm120")
    assert loaded is not None
    assert len(loaded.scenarios) == len(validated.scenarios)
    # SM120 has no cutedsl_w4a16 kernel; ensure dead w4a16 rows stay excluded.
    for scenario in raw["scenarios"]:
        assert scenario["name"] != "decode.shared.cutedsl_w4a16"
        assert "cutedsl_w4a16" not in (scenario.get("vendor") or [])


def test_dense_lora_plan_table_handles_sm120_gracefully(tmp_path: Path):
    from sglang.srt.environ import envs

    sm120_plans = load_dense_plans("sm120")
    sm100_plans = load_dense_plans("sm100")
    assert sm120_plans is not None
    assert sm100_plans is not None
    assert sm120_plans.rows
    assert sm120_plans == sm100_plans

    sm120_table = DensePlanTable("sm120", max_rank=16)
    sm100_table = DensePlanTable("sm100", max_rank=16)
    for kind in (
        DenseLoraKind.LINEAR,
        DenseLoraKind.LM_HEAD,
        DenseLoraKind.SINK_GATE_UP,
        DenseLoraKind.SINK_DOWN,
    ):
        for phase, num_tokens in ((Phase.DECODE, 8), (Phase.PREFILL, 128)):
            assert sm120_table.plan_for(
                kind, phase, num_tokens, 2048, 2048
            ) == sm100_table.plan_for(kind, phase, num_tokens, 2048, 2048)

    override_row = {
        "rows": [
            {
                "name": "sm120.override.decode",
                "kinds": ["linear"],
                "phase": "decode",
                "spec": {
                    "a_family": "grouped",
                    "b_family": "grouped",
                    "overlap": "none",
                    "block_size": 32,
                },
            }
        ]
    }
    (tmp_path / "sm120.plans.json").write_text(json.dumps(override_row))
    load_dense_plans.cache_clear()
    try:
        with envs.SGLANG_LORA_DENSE_CONFIG_DIR.override(str(tmp_path)):
            overridden = load_dense_plans("sm120")
            assert overridden is not None
            assert [row.name for row in overridden.rows] == ["sm120.override.decode"]
            overridden_table = DensePlanTable("sm120", max_rank=16)
            assert (
                overridden_table.plan_for(
                    DenseLoraKind.LINEAR, Phase.DECODE, 8, 2048, 2048
                ).block_size
                == 32
            )
    finally:
        load_dense_plans.cache_clear()


@pytest.mark.parametrize(
    "quant_family,act_scale",
    [
        ("nvfp4", "static"),
        ("nvfp4", "per_token"),
        ("mxfp4", "static"),
        ("mxfp8", "static"),
        ("fp8", "static"),
        ("fp8_channel", "static"),
        ("bf16", "static"),
    ],
)
@pytest.mark.parametrize("is_shared_outer", [False, True])
@pytest.mark.parametrize("physical_rank", [8, 16, 32, 64, 128])
def test_sm120_plans_resolve_all_families(
    quant_family: str, act_scale: str, is_shared_outer: bool, physical_rank: int
):
    plans = resolve_plans(
        architecture="sm120",
        is_shared_outer=is_shared_outer,
        physical_rank=physical_rank,
        activation=ActivationFn.SILU,
        hidden_size=2048,
        num_local_experts=128,
        quant_family=quant_family,
        vendor="cutedsl",
        act_scale=act_scale,
    )
    assert set(plans.keys()) == {Phase.DECODE, Phase.PREFILL}
    for phase_plan in plans.values():
        assert phase_plan.base_gemm_rows in ("expert_major", "route_major")
        cfg = phase_plan.tiles.config_for(32)
        assert cfg.routing_block_size > 0

    if (
        not is_shared_outer
        and quant_family in ("nvfp4", "mxfp4", "mxfp8")
        and 8 <= physical_rank <= 64
    ):
        prefill = plans[Phase.PREFILL]
        assert prefill.name == "prefill.per_expert.cutedsl_blockscaled"
        assert prefill.plan.down_b is not None
        assert prefill.plan.down_b.family is BFamily.EPILOGUE


@pytest.mark.parametrize(
    "fmt,ab_bits,sf_vec",
    [("nvfp4", 4, 16), ("mxfp4", 4, 32), ("mxfp8", 8, 32)],
)
@pytest.mark.parametrize("tile_n", [8, 64, 128])
def test_sm120_blockscaled_smem_and_register_budgets(
    fmt: str, ab_bits: int, sf_vec: int, tile_n: int
):
    occupancy = 2 if tile_n == 8 else 1
    budget = compute_sm120_blockscaled_budget(
        tile_m=128,
        tile_n=tile_n,
        tile_k=128,
        ab_elem_bits=ab_bits,
        sf_vec_size=sf_vec,
        occupancy=occupancy,
    )
    assert budget.ab_stage >= 2, (fmt, tile_n)
    assert budget.total_smem_bytes <= SM120_SMEM_CAPACITY_BYTES
    if tile_n == 8:
        assert budget.total_smem_bytes <= SM120_TWO_CTA_SMEM_LIMIT_BYTES
        assert budget.occupancy == 2
        assert not budget.use_tma_store
        assert budget.c_bytes_total == 0
        assert budget.atom_layout_mnk == (8, 1, 1)
    else:
        assert budget.occupancy == 1
        assert budget.use_tma_store
        assert budget.atom_layout_mnk == (4, 2, 1)
    # Warpgroup-granular SM120 register file check (65,536 regs/SM).
    regs_per_cta = 256 * budget.mma_regs + 128 * budget.load_regs
    assert budget.occupancy * regs_per_cta <= 65536


@pytest.mark.parametrize("rowwise", [False, True])
@pytest.mark.parametrize("tile_n", [8, 64, 128])
def test_sm120_fp8_smem_and_register_budgets(rowwise: bool, tile_n: int):
    occupancy = 2 if tile_n == 8 else 1
    budget = compute_sm120_dense_ab_budget(
        tile_m=128,
        tile_n=tile_n,
        tile_k=128,
        ab_elem_bits=8,
        occupancy=occupancy,
        extra_header_bytes=(128 * 4) if rowwise else 0,
    )
    assert budget.ab_stage >= 2
    assert budget.total_smem_bytes <= SM120_SMEM_CAPACITY_BYTES
    expected_header = sm120_header_bytes(
        budget.ab_stage, tile_n, extra_header_bytes=(128 * 4) if rowwise else 0
    )
    assert budget.header_bytes == expected_header
    if rowwise and tile_n == 128:
        # 512 B col_scale + 512 B row_scale + stage*16 B mbarriers > 1024 B.
        assert budget.header_bytes == 2048
    else:
        assert budget.header_bytes == 1024
    if tile_n == 8:
        assert budget.total_smem_bytes <= SM120_TWO_CTA_SMEM_LIMIT_BYTES
        assert budget.occupancy == 2
    regs_per_cta = 256 * budget.mma_regs + 128 * budget.load_regs
    assert budget.occupancy * regs_per_cta <= 65536


@pytest.mark.parametrize("tile_n", [64, 128])
def test_sm120_wide_tiles_clamp_occupancy_to_one(tile_n: int):
    for ab_bits, sf_vec in ((4, 16), (4, 32), (8, 32)):
        budget = compute_sm120_blockscaled_budget(
            tile_m=128,
            tile_n=tile_n,
            tile_k=128,
            ab_elem_bits=ab_bits,
            sf_vec_size=sf_vec,
            occupancy=2,
        )
        assert budget.occupancy == 1
        assert budget.total_smem_bytes <= budget.smem_limit_bytes
    fp8_budget = compute_sm120_dense_ab_budget(
        tile_m=128,
        tile_n=tile_n,
        tile_k=128,
        ab_elem_bits=8,
        occupancy=2,
        extra_header_bytes=128 * 4,
    )
    assert fp8_budget.occupancy == 1
    bf16_budget = compute_sm120_dense_ab_budget(
        tile_m=128, tile_n=tile_n, tile_k=64, ab_elem_bits=16, occupancy=2
    )
    assert bf16_budget.occupancy == 1


@pytest.mark.parametrize(
    "ab_bits,sf_vec,tile_n",
    [(4, 16, 8), (4, 16, 64), (4, 16, 128), (4, 32, 8), (8, 32, 8), (8, 32, 128)],
)
def test_sm120_shared_storage_alignment_math_is_exact(
    ab_bits: int, sf_vec: int, tile_n: int
):
    budget = compute_sm120_blockscaled_budget(
        tile_m=128,
        tile_n=tile_n,
        tile_k=128,
        ab_elem_bits=ab_bits,
        sf_vec_size=sf_vec,
        occupancy=2 if tile_n == 8 else 1,
    )
    # Simulate exact C/CuTe SharedStorage field offsets.
    off = align_up(budget.ab_stage * 16 + tile_n * 4, SM120_BUFFER_ALIGN_BYTES)
    assert off == budget.header_bytes
    off += budget.a_bytes_total
    off = align_up(off, SM120_BUFFER_ALIGN_BYTES)
    off += budget.b_bytes_total
    off = align_up(off, SM120_SF_ALIGN_BYTES)
    off += budget.sfa_bytes_total
    off = align_up(off, SM120_SF_ALIGN_BYTES)
    off += budget.sfb_bytes_total
    if budget.use_tma_store:
        off = align_up(off, SM120_BUFFER_ALIGN_BYTES)
        off += budget.c_bytes_total
    else:
        assert budget.c_bytes_total == 0
    off = align_up(off, SM120_BUFFER_ALIGN_BYTES)
    assert off == budget.total_smem_bytes
    assert budget.total_smem_bytes % SM120_BUFFER_ALIGN_BYTES == 0
    assert budget.total_smem_bytes <= budget.smem_limit_bytes


@pytest.mark.parametrize("tile_n", [8, 64, 128])
def test_sm120_bf16_smem_and_register_budgets(tile_n: int):
    occupancy = 2 if tile_n == 8 else 1
    budget = compute_sm120_dense_ab_budget(
        tile_m=128,
        tile_n=tile_n,
        tile_k=64,
        ab_elem_bits=16,
        occupancy=occupancy,
    )
    assert budget.ab_stage >= 2
    assert budget.total_smem_bytes <= SM120_SMEM_CAPACITY_BYTES
    if tile_n == 8:
        assert budget.total_smem_bytes <= SM120_TWO_CTA_SMEM_LIMIT_BYTES
        assert budget.occupancy == 2
    regs_per_cta = 256 * budget.mma_regs + 128 * budget.load_regs
    assert budget.occupancy * regs_per_cta <= 65536


@pytest.mark.parametrize("ab_bits", [4, 8])
@pytest.mark.parametrize("lora_k", [16, 32, 48, 64, 96, 128])
def test_sm120_lora_tile_k_fits_inside_base_stage(ab_bits: int, lora_k: int):
    base_tile_k = 128
    tile_k = sm120_lora_tile_k(lora_k, base_tile_k, ab_bits)
    assert tile_k % 16 == 0
    assert lora_k % tile_k == 0
    # BF16 row bytes per LoRA stage must not exceed base A/B stage row bytes.
    assert tile_k * 2 <= (base_tile_k * ab_bits) // 8


def test_sm120_kernel_modules_parse_and_register_in_api():
    expected = {
        "bf16": ("kernel_sm120_bf16", "GroupedGemmKernelSm120Bf16"),
        "fp8": ("kernel_sm120_fp8", "GroupedGemmKernelSm120Fp8"),
        "fp8_rowwise": ("kernel_sm120_fp8", "GroupedGemmKernelSm120Fp8Rowwise"),
        "blockscaled": (
            "kernel_sm120_blockscaled",
            "GroupedGemmKernelSm120BlockScaled",
        ),
    }
    api_tree = ast.parse((_CUTEDSL_DIR / "api.py").read_text())
    kernel_classes_node = None
    for node in api_tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_KERNEL_CLASSES":
                    kernel_classes_node = node.value
    assert kernel_classes_node is not None
    kernel_classes = ast.literal_eval(kernel_classes_node)

    for family, (mod_name, cls_name) in expected.items():
        assert kernel_classes[family][12] == (mod_name, cls_name)
        mod_path = _CUTEDSL_DIR / f"{mod_name}.py"
        assert mod_path.is_file()
        mod_tree = ast.parse(mod_path.read_text())
        defined_classes = {n.name for n in mod_tree.body if isinstance(n, ast.ClassDef)}
        assert cls_name in defined_classes


def test_sm120_kernels_assign_clamped_occupancy_and_validate_smem():
    for mod_name in (
        "kernel_sm120_blockscaled",
        "kernel_sm120_fp8",
        "kernel_sm120_bf16",
    ):
        src = (_CUTEDSL_DIR / f"{mod_name}.py").read_text()
        assert "self.occupancy = budget.occupancy" in src, mod_name
        assert "def _build_shared_storage(self):" in src, mod_name
        assert "SharedStorage.size_in_bytes() <= self.smem_limit_bytes" in src, mod_name

    bs_src = (_CUTEDSL_DIR / "kernel_sm120_blockscaled.py").read_text()
    assert "not self.direct_sfb" in bs_src
    assert (
        'hasattr(\n            cute.nvgpu.warp, "MmaMXF8Op"' in bs_src
        or 'hasattr(cute.nvgpu.warp, "MmaMXF8Op")' in bs_src
    )
    assert 'hasattr(cute.nvgpu.warp, "MmaMXF4Op")' in bs_src


def test_sm120_kernels_avoid_pep563_annotations_and_fence_tma_refill():
    expected_fences = {
        "kernel_sm120_blockscaled": 2,
        "kernel_sm120_fp8": 1,
        "kernel_sm120_bf16": 1,
    }
    for mod_name, min_fences in expected_fences.items():
        src = (_CUTEDSL_DIR / f"{mod_name}.py").read_text()
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                imported = {alias.name for alias in node.names}
                assert "annotations" not in imported, (
                    f"{mod_name}.py must not use PEP 563 future annotations "
                    "(breaks @cute.struct and cutlass.Constexpr)"
                )
        fence_count = src.count("cute.arch.fence_view_async_shared()")
        assert fence_count >= min_fences, (
            f"{mod_name}.py expected >= {min_fences} fence_view_async_shared() "
            f"calls before TMA refill, found {fence_count}"
        )


def test_sm120_fp8_check_can_implement_guards_op_and_block128_k():
    fp8_src = (_CUTEDSL_DIR / "kernel_sm120_fp8.py").read_text()
    assert 'hasattr(cute.nvgpu.warp, "MmaFP8Op")' in fp8_src
    assert "not self.ROW_SCALED and k % 128 != 0" in fp8_src


def test_sm120_blockscaled_masked_provider_enables_narrow_tile():
    provider_path = (
        _REPO_ROOT
        / "python/sglang/srt/lora/moe/base_gemm_provider/cutedsl_blockscaled.py"
    )
    tree = ast.parse(provider_path.read_text())
    masked_cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "_CuteDslBlockScaledMaskedProvider"
    )
    init_fn = next(
        n
        for n in masked_cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    init_src = ast.unparse(init_fn)
    assert "drop_narrow_tile=True" not in init_src
    assert (
        "drop_narrow_tile=capability[0] != 12" in init_src
        or "drop_narrow_tile=(capability[0] != 12)" in init_src
    )


def test_sm120_kernels_omit_setmaxregister_on_nine_warp_cta():
    # SM120 9-warp (288-thread) CTAs do not divide cleanly into warpgroup
    # register reallocation pools; calling setmaxregister_decrease/increase
    # triggers illegal register allocation on silicon.
    forbidden = ("setmaxregister_decrease", "setmaxregister_increase")
    for mod_name in (
        "kernel_sm120_blockscaled",
        "kernel_sm120_fp8",
        "kernel_sm120_bf16",
    ):
        src = (_CUTEDSL_DIR / f"{mod_name}.py").read_text()
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Attribute):
                assert node.func.attr not in forbidden, (
                    f"{mod_name}.py must not call {node.func.attr} on 9-warp CTA"
                )
            elif isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden, (
                    f"{mod_name}.py must not call {node.func.id} on 9-warp CTA"
                )


def test_sm120_blockscaled_uses_k_inter_for_narrow_lora_planes():
    # For cta_n < 16 with lora_tile_k == 16, K_SW32 swizzling causes TMA and
    # ldmatrix.x2 row-swap corruption on SM120; lp_atom_kind must select K_INTER.
    bs_src = (_CUTEDSL_DIR / "kernel_sm120_blockscaled.py").read_text()
    tree = ast.parse(bs_src)
    lp_ifexp = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "lp_atom_kind" for t in node.targets
            )
            and isinstance(node.value, ast.IfExp)
        ):
            lp_ifexp = node.value
            break
    assert lp_ifexp is not None, "lp_atom_kind conditional assignment not found"
    assert isinstance(lp_ifexp.body, ast.Attribute)
    assert lp_ifexp.body.attr == "K_INTER"
    test_src = ast.unparse(lp_ifexp.test)
    assert "cta_n < 16" in test_src
    assert "self.lora_tile_k == 16" in test_src


def test_sm120_direct_store_epilogue_avoids_cutedsl_join_instability():
    # CuTeDSL 4.9 rejects branch-local tuple/scalar joins (TYPE_UNSTABLE_JOIN)
    # when coord = coord_flat[elem_i] is bound inside dynamic live_cols > 0
    # direct-store epilogue branches. Verify every live_cols > 0 direct-store
    # branch uses inline coord_flat[elem_i][0]/[1] indexing, and in
    # kernel_sm120_fp8.py also avoids binding m_base/n_base inside those
    # branches.
    for mod_name in (
        "kernel_sm120_blockscaled",
        "kernel_sm120_fp8",
        "kernel_sm120_bf16",
    ):
        src = (_CUTEDSL_DIR / f"{mod_name}.py").read_text()
        tree = ast.parse(src)
        checked_branches = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and ast.unparse(node.test) == "live_cols > 0":
                branch_src = "\n".join(ast.unparse(stmt) for stmt in node.body)
                if "directC_mnl" not in branch_src:
                    continue
                checked_branches += 1
                assert "coord = coord_flat[elem_i]" not in branch_src, mod_name
                assert "coord_flat[elem_i][0]" in branch_src, mod_name
                assert "coord_flat[elem_i][1]" in branch_src, mod_name
                if mod_name == "kernel_sm120_fp8":
                    assert "m_base =" not in branch_src
                    assert "n_base =" not in branch_src
        assert checked_branches == 2, (
            f"{mod_name}.py expected 2 direct-store live_cols > 0 branches, "
            f"found {checked_branches}"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

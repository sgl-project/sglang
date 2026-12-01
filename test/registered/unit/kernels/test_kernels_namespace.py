"""GPU-free import / registry / selector tests for ``sglang.kernels`` (RFC #29630)."""

import ast
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import sglang.kernels as K
from sglang.kernels import KernelBackend, PlatformInfo
from sglang.kernels.spec import CapabilityRequirement as Cap
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=26, suite="base-a-test-cpu")

_CPU = PlatformInfo(device_type="cpu")
_SM90 = PlatformInfo(device_type="cuda", cuda_arch_major=9, cuda_arch_minor=0)
_SM100 = PlatformInfo(device_type="cuda", cuda_arch_major=10, cuda_arch_minor=0)
_HIP = PlatformInfo(device_type="hip")
_MUSA = PlatformInfo(device_type="musa")


def test_unknown_op_or_backend_raises():
    with pytest.raises(KeyError):
        K.select_kernel("does_not.exist")
    with pytest.raises(KeyError):
        K.select_kernel("gemm.fp8_scaled_mm", backend=KernelBackend.TRITON)


@pytest.mark.parametrize(
    "req, plat, ok",
    [
        (Cap.CUDA, _CPU, False),
        (Cap.CUDA, _SM90, True),
        (Cap.CUDA, _HIP, False),
        (Cap.HIP, _HIP, True),
        (Cap.MUSA, _MUSA, True),
        (Cap.MUSA, _CPU, False),
        (Cap.MUSA, _SM90, False),
        (Cap.MUSA, _HIP, False),
        (Cap.CUDA, _MUSA, False),
        (Cap.HIP, _MUSA, False),
        (Cap.cuda(min_sm=(10, 0)), _SM90, False),
        (Cap.cuda(min_sm=(10, 0)), _SM100, True),
        (Cap.cuda(max_sm=(9, 0)), _SM100, False),
    ],
)
def test_capability_is_satisfied_by(req, plat, ok):
    assert req.is_satisfied_by(plat) is ok


@pytest.mark.parametrize(
    "musa_version, cuda_available, musa_available, expected_device",
    [
        ("4.0", True, None, "musa"),
        (None, True, None, "cuda"),
        ("4.0", False, None, "cpu"),
        ("4.0", False, True, "musa"),
    ],
)
def test_platform_detection_distinguishes_musa_cuda_alias(
    monkeypatch, musa_version, cuda_available, musa_available, expected_device
):
    """Native MUSA remains eligible before the CUDA compatibility alias is ready."""
    torch = SimpleNamespace(
        version=SimpleNamespace(hip=None, musa=musa_version),
        cuda=SimpleNamespace(
            is_available=lambda: cuda_available,
            get_device_capability=lambda: (9, 0),
        ),
    )
    if musa_available is not None:
        torch.musa = SimpleNamespace(is_available=lambda: musa_available)
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert PlatformInfo.detect(use_cache=False).device_type == expected_device


def test_capabilities_or_semantics():
    both = {Cap.CUDA, Cap.HIP}
    assert K.capabilities_satisfied(both, _SM90)
    assert K.capabilities_satisfied(both, _HIP)
    assert not K.capabilities_satisfied(both, _CPU)
    assert K.capabilities_satisfied((), _CPU)  # empty = unrestricted


def test_import_stays_metadata_only():
    # Importing the namespace must not pull in the AOT backend (sgl_kernel) or
    # the JIT compilation infra (sglang.kernels.jit), which import torch / nvcc.
    code = (
        "import sys, sglang.kernels.ops; "
        "print('DIRTY' if any(m in sys.modules for m in "
        "('sgl_kernel', 'cutlass', 'flydsl', 'aiter', "
        "'sglang.kernels.ops.gemm.kimi_k3', "
        "'sglang.kernels.ops.activation.softcap', "
        "'sglang.kernels.ops.attention.dllm_kv_pack', "
        "'sglang.kernels.ops.attention.flash_attention_v4', "
        "'sglang.kernels.ops.attention.dsv4.cute_sparse_mla_h16', "
        "'sglang.kernels.ops.attention.gemma_qkv_norm_rope', "
        "'sglang.kernels.ops.layernorm.rmsnorm_fanout', "
        "'sglang.kernels.ops.speculative.row_argmax')) or any("
        "m.startswith('sglang.kernels.jit') for m in sys.modules) else 'CLEAN')"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "CLEAN" in r.stdout


def test_minicpm_sala_package_exports_the_function_after_its_submodule():
    """Importing get_block_table from the minicpm_sala package must give the function
    even when the same-named submodule was imported first."""
    code = (
        "import sglang.kernels.ops.attention.minicpm_sala.get_block_table; "
        "from sglang.kernels.ops.attention.minicpm_sala import get_block_table; "
        "print(type(get_block_table).__name__)"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "function"


def _readme() -> str:
    return (Path(K.__file__).resolve().parent / "README.md").read_text()


def test_readme_operator_groups_match_registry():
    """The README group list is the documented contract for ``ops._GROUPS``."""
    paragraph = _readme().split("Operator groups", 1)[1].split("\n\n", 1)[0]
    documented = re.findall(r"`([a-z_0-9]+)`", paragraph)
    assert len(documented) == len(set(documented)), documented
    assert set(documented) == set(K.ops.__all__) == set(K.ops._GROUPS)


def test_readme_layout_lists_every_top_level_directory():
    """A new directory directly under ``kernels/`` must be documented first."""
    layout = _readme().split("## Layout", 1)[1].split("```", 2)[1]
    documented = set(re.findall(r"^  ([a-z_0-9]+)/", layout, re.MULTILINE))
    root = Path(K.__file__).resolve().parent
    actual = {p.name for p in root.iterdir() if p.is_dir() and p.name != "__pycache__"}
    assert documented == actual


def test_operator_and_test_groups_agree():
    """A new root-level model bundle must not bypass logical op grouping."""
    root = Path(K.__file__).resolve().parents[3]
    ops = root / "python/sglang/kernels/ops"
    groups = set(K.ops.__all__)
    assert {p.name for p in ops.glob("*.py")} == {"__init__.py"}
    assert {p.name for p in ops.iterdir() if (p / "__init__.py").is_file()} == groups
    for kind in ("ops", "benchmark"):
        tests = root / "test/registered/kernels" / kind
        actual = {p.relative_to(tests).parts[0] for p in tests.rglob("*.py")}
        assert actual <= groups, actual - groups


def test_backend_directories_register_their_backend():
    """Kernels in a backend directory are listed by backend, so the two must agree."""
    directory_backends = {
        "sglang.kernels.kda_kernels.": KernelBackend.KDA,
        "sglang.kernels.cake_kernels.": KernelBackend.CAKE,
        "sglang.kernels.plugin_kernels.": KernelBackend.PLUGIN,
    }
    for spec in K.registry.all_specs():
        expected = next(
            (b for p, b in directory_backends.items() if spec.target.startswith(p)),
            None,
        )
        if expected is not None or spec.backend in directory_backends.values():
            assert spec.backend is expected, spec


def test_tlx_kernels_register_the_tlx_backend():
    """TLX kernels need facebookexperimental/triton or uTLX, so they must not take an op's ``TRITON`` slot."""
    for spec in K.registry.all_specs():
        is_tlx = "tlx" in re.split(r"[.:_]", spec.target)
        assert (spec.backend is KernelBackend.TLX) == is_tlx, spec


def _module_file(module: str) -> Path | None:
    kernels = Path(K.__file__).resolve().parent
    package, *_ = module.split(".")
    # sgl_kernel resolves to the in-tree AOT package so the check needs no GPU build.
    root = kernels / "aot/python" if package == "sgl_kernel" else kernels.parents[1]
    path = root.joinpath(*module.split("."))
    for candidate in (path.with_suffix(".py"), path / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _module_level_names(module: str) -> dict[str, ast.AST]:
    """Names a module binds at top level, including under if/try and via `import *`."""
    names = {}
    pending = list(ast.parse(_module_file(module).read_text()).body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name):
                        names[name.id] = node
        elif isinstance(node, ast.ImportFrom) and node.names[0].name == "*":
            names.update(_module_level_names(node.module))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names[(alias.asname or alias.name).split(".")[0]] = node
        elif isinstance(node, (ast.If, ast.Try)):
            pending += node.body + node.orelse
            if isinstance(node, ast.Try):
                pending += node.finalbody
                pending += [stmt for handler in node.handlers for stmt in handler.body]
    return names


def test_inventory_targets_resolve():
    """A lazy target whose module or attribute is gone otherwise breaks only on first call."""
    for spec in K.registry.all_specs():
        module, attr = spec.target.split(":", 1)
        owner, *members = attr.split(".")
        assert _module_file(module) is not None, spec
        if _module_file(f"{module}.{owner}") is not None:
            continue
        names = _module_level_names(module)
        assert owner in names, spec
        if members and isinstance(names[owner], ast.ClassDef):
            methods = {
                node.name
                for node in names[owner].body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            assert members[0] in methods, spec


def test_reclassified_public_entry_points_are_inventoried():
    """Public compute functions in these formerly unregistered modules need metadata."""
    root = Path(K.__file__).resolve().parent / "ops"
    targets = {spec.target for spec in K.registry.all_specs()}
    modules = (
        "attention.dllm_kv_pack",
        "attention.gemma_qkv_norm_rope",
        "attention.minicpm_sala.get_block_table",
        "attention.fast_topk",
        "attention.dsa.kpool_topk_transform",
        "attention.dsa.indexer_k",
        "attention.dsv4.wo_a",
        "attention.dsv4.cute_sparse_mla_h16",
        "attention.helion.kda_replayssm",
        "attention.helion.kda_verify",
        "attention.minimax_sparse.common.index",
        "attention.minimax_sparse.decode.indexer_cp",
        "attention.minimax_sparse.decode.topk_sparse",
        "attention.minimax_sparse.prefill.gluon_prefill",
        "attention.minimax_sparse.prefill.topk_sparse",
        "embeddings.qwen4_ngram",
        "elementwise.qwen4_gate",
        "elementwise.row_scale",
        "elementwise.hc_combine_decode",
        "mamba.qwen4_short_conv",
        "mamba.lfm_short_conv",
        "mamba.kda_prefill_track",
        "gemm.dsv4_wo_a",
        "gemm.inkling_rel_proj",
        "gemm.hopper_bf16_gemv",
        "gemm.sm120_fp8_gemv",
        "gemm.fp8_blockwise_gemm",
        "gemm.gptq_marlin",
        "layernorm.rmsnorm_fanout",
        "layernorm.grouped_gemma_rmsnorm",
        "moe.dsv4",
        "activation.silu_and_mul_clamp",
        "moe.gemma4_routing",
        "moe.shared_expert_gate",
        "memory.adler32",
        "memory.row_compact",
        "kv_canary.plan.api",
        "kv_canary.write",
        "kv_canary.verify",
        "kv_canary.scatter_req_token_ids",
        "mm.process.image",
        "speculative.row_argmax",
        "sampling.topk",
    )
    for module in modules:
        tree = ast.parse(
            root.joinpath(*module.split(".")).with_suffix(".py").read_text()
        )
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            if (
                node.name.startswith(("_", "can_", "is_", "use_"))
                or node.name == "make_name"
            ):
                continue
            assert f"sglang.kernels.ops.{module}:{node.name}" in targets


def test_convrot_int8_specs_match_wrapper_capabilities():
    """The gemm group cannot import the wrapper, so this pins its three registry
    entries to the wrapper's SUPPORTED_CAPABILITIES table."""
    from sglang.kernels.ops.gemm import convrot_int8

    expected = frozenset(
        Cap.cuda(min_sm=sm, max_sm=sm) for sm in convrot_int8.SUPPORTED_CAPABILITIES
    )
    for op in (
        "gemm.convrot_rotate_quantize_activation",
        "gemm.convrot_int8_fused_linear",
        "gemm.convrot_int8_linear_prequant",
    ):
        spec = K.registry.get_backend(op, KernelBackend.JIT)
        assert spec.capabilities == expected, op


def test_deep_select_spec_matches_wrapper_architectures():
    """The group cannot import the wrapper, so this is the only link between the two SM lists."""
    from sglang.kernels.ops.attention import deep_select

    spec = K.registry.get_backend("attention.deep_select_topk", KernelBackend.JIT)
    assert spec.capabilities == frozenset(
        Cap.cuda(min_sm=sm, max_sm=sm) for sm in deep_select.SUPPORTED_CUDA_ARCHS
    )


# CuTe DSL kernels compiled in process, by file and number of `cute.compile`
# references; every process compiles them again. New kernels compile into a
# get_jit_cache() cache instead, and converting a file removes it from here.
_IN_PROCESS_CUTE_COMPILES = {
    "kernels/kda_kernels/qwen3x_nvfp4_gemm_sm120.py": 1,
    "kernels/ops/attention/cutedsl_gdn_mtp_ring.py": 2,
    "kernels/ops/attention/dsa/cutedsl_paged_mqa_logits.py": 1,
    "kernels/ops/attention/dsv4/cute_sparse_mla_h16.py": 1,
    "kernels/ops/attention/flash_attn/cute/cute_dsl_utils.py": 1,
    "kernels/ops/attention/flash_attn/cute/flash_fwd_sm100_bias_decode.py": 1,
    "kernels/ops/attention/fp8_fa_sm120/plan.py": 1,
    "kernels/ops/attention/inkling2_attn_res.py": 1,
    "kernels/ops/attention/linear/gdn_blackwell/__init__.py": 1,
    "kernels/ops/attention/linear/gdn_blackwell/kernel_h.py": 1,
    "kernels/ops/attention/linear/gdn_blackwell/kernel_kkt_inv_uw.py": 1,
    "kernels/ops/attention/linear/gdn_blackwell/kernel_o.py": 1,
    "kernels/ops/attention/linear/kda_blackwell/kernel_h.py": 1,
    "kernels/ops/attention/linear/kda_blackwell/kernel_kkt_inv_uw.py": 1,
    "kernels/ops/attention/linear/kda_blackwell/kernel_o.py": 1,
    "kernels/ops/attention/linear/kda_nvidia_prefill/chunk_fwd.py": 3,
    "kernels/ops/attention/linear/kda_nvidia_prefill/fuse_k4_only_persistent.py": 4,
    "kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py": 1,
    "kernels/ops/communication/sp_collective_gemm.py": 3,
    "kernels/ops/diffusion/norm/scale_residual_norm_cutedsl.py": 2,
    "kernels/ops/diffusion/rope/rmsnorm_interleaved_rope_cutedsl.py": 1,
    "kernels/ops/gemm/cutedsl_dsv3_fused_a_gemm.py": 1,
    "kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py": 1,
    "kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py": 1,
    "kernels/ops/gemm/nvfp4_gemm_swiglu_nvfp4_quant.py": 1,
    "kernels/ops/layernorm/inkling2_qk_l2_clip.py": 1,
    "kernels/ops/layernorm/inkling2_rms_norm.py": 1,
    "kernels/ops/layernorm/rmsnorm_fanout.py": 1,
    "kernels/ops/lora/moe/cutedsl/api.py": 1,
    "kernels/ops/mamba/cutedsl_gated_conv.py": 1,
    "srt/rocm_muse_spark/fi_trtllm_moe_finalize_with_rmsnorm_cutedsl.py": 1,
}

# Each compile here is stored into a get_jit_cache() cache, which persists it.
_PERSISTED_CUTE_COMPILES = {
    "kernels/ops/attention/flash_attention_v4.py": 1,
    "kernels/ops/attention/flash_attn/cute/interface.py": 5,
    "kernels/ops/attention/kda_decode_mtp.py": 1,
}

# Persisted only with --cuda-graph-persistence: their caches are made with
# get_jit_cache(only_with_graph_persistence=True) and filled through compile().
_PERSISTED_WITH_GRAPH_PERSISTENCE_CUTE_COMPILES = {
    "kernels/ops/attention/cutedsl_gdn.py": 1,
    "kernels/ops/attention/cutedsl_kda.py": 1,
}


def _is_cute(node: ast.AST) -> bool:
    return (isinstance(node, ast.Name) and node.id == "cute") or (
        isinstance(node, ast.Attribute) and node.attr == "cute"
    )


def _cute_compile_references(tree: ast.AST) -> int:
    # Called, subscripted (cute.compile[...]), aliased or imported all count.
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "compile":
            count += _is_cute(node.value)
        elif isinstance(node, ast.ImportFrom) and (node.module or "").endswith("cute"):
            count += any(alias.name == "compile" for alias in node.names)
    return count


def _names(tree: ast.AST) -> set[str]:
    # Imported names and module path parts count, so an import alone is seen.
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.module:
                names.update(node.module.split("."))
            for alias in node.names:
                names.update(alias.name.split("."))
    return names


def _only_with_graph_persistence(tree: ast.AST) -> bool:
    return any(
        isinstance(node, ast.keyword)
        and node.arg == "only_with_graph_persistence"
        and isinstance(node.value, ast.Constant)
        and node.value.value is True
        for node in ast.walk(tree)
    )


def test_cute_dsl_compiles_are_registered():
    """A CuTe DSL kernel compiled outside a get_jit_cache() cache is compiled again
    at every start; a new `cute.compile` site must be registered here to land."""
    package = Path(K.__file__).resolve().parents[1]
    compiles = {}
    for path in package.rglob("*.py"):
        relative = path.relative_to(package).as_posix()
        # Test kits may reset compile caches to observe what a fresh process compiles.
        if relative.startswith("test/"):
            continue
        if count := _cute_compile_references(ast.parse(path.read_text())):
            compiles[relative] = count
    assert compiles == {
        **_IN_PROCESS_CUTE_COMPILES,
        **_PERSISTED_CUTE_COMPILES,
        **_PERSISTED_WITH_GRAPH_PERSISTENCE_CUTE_COMPILES,
    }
    for relative in _PERSISTED_CUTE_COMPILES:
        tree = ast.parse((package / relative).read_text())
        assert _names(tree) & {"get_jit_cache", "_get_jit_cache"}, relative
        assert not _only_with_graph_persistence(tree), relative
    for relative in _PERSISTED_WITH_GRAPH_PERSISTENCE_CUTE_COMPILES:
        tree = ast.parse((package / relative).read_text())
        assert "get_jit_cache" in _names(tree), relative
        assert _only_with_graph_persistence(tree), relative


def test_graph_persistence_cache_stays_in_memory_without_the_flag(tmp_path):
    """Without --cuda-graph-persistence an opt-in cache must act as a plain dict:
    one compile per key and nothing written to the cache directory."""
    from sglang.kernels.jit.cute_aot_cache import get_jit_cache

    cache = get_jit_cache("t", cache_dir=tmp_path, only_with_graph_persistence=True)
    compiles = []
    for _ in range(2):
        assert cache.compile((1,), lambda: compiles.append(1) or "fn") == "fn"
    assert compiles == [1]
    assert not any(tmp_path.iterdir())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

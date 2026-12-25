#!/usr/bin/env python3
"""
Pre-commit hook: enforce the one-way dependency boundary between SGLang core
layers and `sglang.srt.speculative`.

Boundary contract:
1. Core layers (`managers`, `mem_cache`, `model_executor`, `layers`) must not
   import concrete speculative algorithm workers, helpers, configs, or
   algorithm subdirectories under `sglang.srt.speculative`.
2. Core layers enter `sglang.srt.speculative` only through two explicit gates
   plus the shared-primitives tier:
   - Gate A (pre-worker & target-side): `spec_info` (`SpeculativeAlgorithm`,
     `SpecInput`, `SpecInputType`) and `spec_registry` (`CustomSpecAlgo`).
   - Gate B (runtime control plane, `managers` only): `base_spec_worker`
     (`BaseSpecWorker` lifecycle, resource registration, weight updates,
     observability, and step dispatch).
   - Shared primitives (`sglang.srt.speculative.common.*` and the existing
     cross-algorithm primitive modules listed below).
3. Inside an algorithm implementation (and kernel plugins), code may fuse
   across stages and read raw KV/buffer views, as long as custom CUDA graphs,
   shared GPU buffers, and draft/weight runners register at Gate B.

Ratchet rules:
- Any new `(core_file, speculative_module)` import outside the allowed set
  fails lint immediately.
- Existing reverse imports live in `LEGACY_VIOLATIONS` and can only shrink:
  when a PR removes one, this hook fails until its stale entry is deleted.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "python"
SRT_ROOT = PKG_ROOT / "sglang" / "srt"
SPEC_PREFIX = "sglang.srt.speculative"

CORE_LAYERS = ("managers", "mem_cache", "model_executor", "layers")

# Gate A: pre-worker and target-side speculative contract (all core layers).
ALLOWED_GATE_A_MODULES = frozenset(
    {
        f"{SPEC_PREFIX}.spec_info",
        f"{SPEC_PREFIX}.spec_registry",
    }
)

# Gate B: live worker control plane (managers only).
ALLOWED_GATE_B_MODULES = frozenset(
    {
        f"{SPEC_PREFIX}.base_spec_worker",
    }
)

# Shared cross-algorithm primitives allowed across core layers (to be grouped
# under `sglang.srt.speculative.common.*` in follow-up directory moves).
ALLOWED_PRIMITIVE_MODULES = frozenset(
    {
        f"{SPEC_PREFIX}.adaptive_spec_params",
        f"{SPEC_PREFIX}.draft_parallel",
        f"{SPEC_PREFIX}.draft_worker_common",
        f"{SPEC_PREFIX}.pp_spec_relay",
        f"{SPEC_PREFIX}.ragged_verify",
        f"{SPEC_PREFIX}.sharded_verify",
        f"{SPEC_PREFIX}.spec_decoding_metrics",
        f"{SPEC_PREFIX}.spec_sampling_mask",
        f"{SPEC_PREFIX}.spec_utils",
        f"{SPEC_PREFIX}.verify_progress",
    }
)

# Monotonically shrinking baseline of pre-existing core -> algorithm imports.
# Do NOT add new entries here; route new capabilities through Gate A
# (`SpeculativeAlgorithm` / `CustomSpecAlgo`), Gate B (`BaseSpecWorker`), or
# `sglang.srt.speculative.common`.
LEGACY_VIOLATIONS: frozenset[tuple[str, str]] = frozenset(
    {
        (
            "layers/attention/deepseek_v4_backend.py",
            f"{SPEC_PREFIX}.eagle_utils",
        ),
        (
            "layers/attention/deepseek_v4_backend_hip_radix.py",
            f"{SPEC_PREFIX}.eagle_utils",
        ),
        (
            "layers/attention/flashattention_backend.py",
            f"{SPEC_PREFIX}.dflash_draft_ring",
        ),
        (
            "layers/attention/flashattention_backend.py",
            f"{SPEC_PREFIX}.eagle_utils",
        ),
        (
            "layers/attention/flashinfer_backend.py",
            f"{SPEC_PREFIX}.eagle_utils",
        ),
        (
            "layers/attention/hybrid_linear_attn_backend.py",
            f"{SPEC_PREFIX}.eagle_info",
        ),
        (
            "layers/attention/linear/inkling_sconv_backend.py",
            f"{SPEC_PREFIX}.eagle_info",
        ),
        (
            "layers/attention/triton_backend.py",
            f"{SPEC_PREFIX}.dflash_draft_ring",
        ),
        (
            "layers/attention/triton_backend.py",
            f"{SPEC_PREFIX}.eagle_utils",
        ),
        (
            "layers/attention/triton_backend_hip.py",
            f"{SPEC_PREFIX}.dflash_utils",
        ),
        (
            "layers/attention/triton_draft_hip.py",
            f"{SPEC_PREFIX}.dflash_draft_ring",
        ),
        (
            "layers/attention/triton_draft_hip.py",
            f"{SPEC_PREFIX}.dflash_utils",
        ),
        (
            "layers/attention/trtllm_mha_backend.py",
            f"{SPEC_PREFIX}.dflash_draft_ring",
        ),
        (
            "layers/attention/trtllm_mla_backend.py",
            f"{SPEC_PREFIX}.dflash_draft_ring",
        ),
        (
            "layers/attention/trtllm_mla_backend.py",
            f"{SPEC_PREFIX}.dflash_utils",
        ),
        (
            "layers/attention/verify_mask.py",
            f"{SPEC_PREFIX}.eagle_utils",
        ),
        (
            "layers/muse_spark/fused/glue.py",
            f"{SPEC_PREFIX}.dflash_info",
        ),
        (
            "managers/scheduler.py",
            f"{SPEC_PREFIX}.eagle_utils",
        ),
        (
            "managers/scheduler.py",
            f"{SPEC_PREFIX}.external_corpus_manager",
        ),
        (
            "managers/scheduler_pp_mixin.py",
            f"{SPEC_PREFIX}.dspark_components.dspark_draft",
        ),
        (
            "managers/scheduler_pp_mixin.py",
            f"{SPEC_PREFIX}.eagle_info",
        ),
        (
            "managers/scheduler_pp_mixin.py",
            f"{SPEC_PREFIX}.eagle_utils",
        ),
        (
            "managers/tokenizer_control_mixin.py",
            f"{SPEC_PREFIX}.cpp_ngram.external_corpus",
        ),
        (
            "managers/tokenizer_control_mixin.py",
            f"{SPEC_PREFIX}.token_frequency",
        ),
        (
            "managers/tokenizer_manager.py",
            f"{SPEC_PREFIX}.dfly_validation",
        ),
        (
            "managers/utils.py",
            f"{SPEC_PREFIX}.eagle_info",
        ),
        (
            "mem_cache/draft_kv_budget.py",
            f"{SPEC_PREFIX}.dflash_utils",
        ),
        (
            "mem_cache/kv_cache_configurator.py",
            f"{SPEC_PREFIX}.dflash_draft_ring",
        ),
        (
            "mem_cache/kv_cache_configurator.py",
            f"{SPEC_PREFIX}.dflash_utils",
        ),
        (
            "mem_cache/kv_cache_configurator.py",
            f"{SPEC_PREFIX}.dfly_utils",
        ),
        (
            "mem_cache/kv_cache_configurator.py",
            f"{SPEC_PREFIX}.dfly_validation",
        ),
        (
            "model_executor/cpu_graph_runner.py",
            f"{SPEC_PREFIX}.eagle_info",
        ),
        (
            "model_executor/model_runner.py",
            f"{SPEC_PREFIX}.dspark_components.dspark_config",
        ),
        (
            "model_executor/model_runner.py",
            f"{SPEC_PREFIX}.uno_cuda_graph_runner",
        ),
        (
            "model_executor/model_runner.py",
            f"{SPEC_PREFIX}.uno_lora",
        ),
        (
            "model_executor/model_runner_components/spec_aux_hidden_state.py",
            f"{SPEC_PREFIX}.dflash_utils",
        ),
        (
            "model_executor/model_runner_components/spec_aux_hidden_state.py",
            f"{SPEC_PREFIX}.dspark_components.dspark_config",
        ),
        (
            "model_executor/pool_configurator.py",
            f"{SPEC_PREFIX}.dflash_utils",
        ),
        (
            "model_executor/runner/decode_cuda_graph_runner.py",
            f"{SPEC_PREFIX}.dspark_components.dspark_config",
        ),
        (
            "model_executor/runner/prefill_cuda_graph_runner.py",
            f"{SPEC_PREFIX}.dfly_validation",
        ),
        (
            "model_executor/runner/prefill_cuda_graph_runner.py",
            f"{SPEC_PREFIX}.eagle_info",
        ),
        (
            "model_executor/runner/prefill_cuda_graph_runner.py",
            f"{SPEC_PREFIX}.eagle_utils",
        ),
    }
)


def _is_allowed(layer: str, module: str) -> bool:
    if module in ALLOWED_GATE_A_MODULES or module in ALLOWED_PRIMITIVE_MODULES:
        return True
    if layer == "managers" and module in ALLOWED_GATE_B_MODULES:
        return True
    common_prefix = f"{SPEC_PREFIX}.common"
    return module == common_prefix or module.startswith(f"{common_prefix}.")


def _speculative_imports(path: Path) -> set[str]:
    source = path.read_text(encoding="utf-8")
    if "speculative" not in source:
        return set()
    pkg_parts = path.relative_to(PKG_ROOT).parent.parts
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg_parts[: len(pkg_parts) - node.level + 1]
                mod = ".".join(base + ((node.module,) if node.module else ()))
            else:
                mod = node.module or ""
            if mod == SPEC_PREFIX:
                modules.extend(f"{mod}.{alias.name}" for alias in node.names)
            elif mod == "sglang.srt":
                for alias in node.names:
                    if alias.name == "speculative":
                        modules.append(SPEC_PREFIX)
            elif mod:
                modules.append(mod)
        for mod in modules:
            if mod == SPEC_PREFIX or mod.startswith(f"{SPEC_PREFIX}."):
                found.add(mod)
    return found


def _collect_violations() -> set[tuple[str, str]]:
    violations: set[tuple[str, str]] = set()
    for layer in CORE_LAYERS:
        layer_dir = SRT_ROOT / layer
        if not layer_dir.exists():
            raise RuntimeError(f"Expected core layer directory missing: {layer_dir}")
        for path in sorted(layer_dir.rglob("*.py")):
            rel = path.relative_to(SRT_ROOT).as_posix()
            for mod in _speculative_imports(path):
                if not _is_allowed(layer, mod):
                    violations.add((rel, mod))
    return violations


def main() -> int:
    violations = _collect_violations()
    new_violations = sorted(violations - LEGACY_VIOLATIONS)
    stale_entries = sorted(LEGACY_VIOLATIONS - violations)

    status = 0
    if new_violations:
        print(
            "ERROR: Core layer imports a concrete speculative algorithm module "
            "(disallowed by the speculative boundary contract):"
        )
        for rel, mod in new_violations:
            print(f"  python/sglang/srt/{rel} -> {mod}")
        print(
            "Route pre-worker/target-side hooks through SpeculativeAlgorithm / "
            "CustomSpecAlgo (spec_info.py / spec_registry.py), live worker hooks "
            "through BaseSpecWorker (base_spec_worker.py, managers only), or "
            "cross-algorithm primitives through sglang.srt.speculative.common."
        )
        status = 1

    if stale_entries:
        print(
            "ERROR: Resolved entries remain in LEGACY_VIOLATIONS in "
            "scripts/lint/check_spec_boundaries.py:"
        )
        for rel, mod in stale_entries:
            print(f"  ({rel!r}, {mod!r})")
        print("Remove resolved entries so the speculative boundary ratchet tightens.")
        status = 1

    return status


if __name__ == "__main__":
    sys.exit(main())

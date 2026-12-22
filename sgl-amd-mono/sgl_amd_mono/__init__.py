# SPDX-License-Identifier: Apache-2.0
"""Monokernels for SGLang on AMD Instinct GPUs (RFC sgl-project/sglang#43949).

Persistent kernels run most of a decoder layer, its TP collectives included, in one
or two launches. SGLang holds the interface (``sglang.kernels.plugin_kernels.amd``);
this package holds the HIP device runtime (``common``) and, per model, its specs and
their forwards (``<model>/spec.py``, ``<model>/draft.py``) and its kernels per ISA
(``<model>/<isa>/``). SGLang loads it as a general plugin (the ``sglang.srt.plugins``
entry point in ``pyproject.toml``), which registers each spec.
"""

import contextvars
import os
from typing import Any, Optional

__version__ = "0.1.0.dev0"

# the backend name every spec registers under
BACKEND = "amd"
# each spec by (HF architecture, model type), None for any model type; its module
# imports only when a server runs this backend. DeepSeek-V4-Pro and V4.1 share an
# architecture in SGLang, so their specs name their model types
SPECS = {
    ("DeepseekV4ForCausalLM", "deepseek_v4"): "sgl_amd_mono.deepseek_v4.spec:SPEC",
    ("DeepseekV4ForCausalLM", "deepseek_v41"): "sgl_amd_mono.deepseek_v41.spec:SPEC",
    (
        "DeepseekV4ForCausalLMDSpark",
        "deepseek_v41",
    ): "sgl_amd_mono.deepseek_v41.draft:SPEC",
    ("Glm5NextForConditionalGeneration", None): "sgl_amd_mono.glm53_flash.spec:SPEC",
    ("ErgoForCausalLM", None): "sgl_amd_mono.ergo.spec:SPEC",
    ("DSparkDraftModel", "qwen3"): "sgl_amd_mono.ergo.draft:SPEC",
    ("GlmMoeDsaForCausalLM", None): "sgl_amd_mono.glm53.spec:SPEC",
    ("GlmMoeDsaForCausalLMNextN", None): "sgl_amd_mono.glm53.draft:SPEC",
    # MiniMax-M3.1-Flash, under the MiniMax-M3 architecture
    ("MiniMaxM3SparseForCausalLM", None): "sgl_amd_mono.minimax_m31.spec:SPEC",
    (
        "MiniMaxM3SparseForConditionalGeneration",
        None,
    ): "sgl_amd_mono.minimax_m31.spec:SPEC",
    ("Qwen3_5MoeForCausalLM", None): "sgl_amd_mono.qwen38_a95b_mxfp4.spec:SPEC",
    ("KimiK3ForConditionalGeneration", None): "sgl_amd_mono.kimi_k3.spec:SPEC",
    ("KimiK31ForConditionalGeneration", None): "sgl_amd_mono.kimi_k31.spec:SPEC",
    (
        "Qwen3_5MoeForConditionalGeneration",
        None,
    ): "sgl_amd_mono.qwen35_a17b.spec:SPEC",
    # the MTP draft routes its own steps (qwen38_flash_next/draft.py)
    ("Qwen4ExpForCausalLMMTP", None): "sgl_amd_mono.qwen38_flash_next.draft:SPEC",
    # Qwen3.8-Flash-Next and Qwen4-35B-A3B share the architecture: the spec selects
    # the checkpoint's own (qwen4_exp/spec.py)
    ("Qwen4ExpForConditionalGeneration", None): "sgl_amd_mono.qwen4_exp.spec:SPEC",
    ("MuseSparkForConditionalGeneration", None): "sgl_amd_mono.muse_spark.spec:SPEC",
    ("DFlash2DraftModel", None): "sgl_amd_mono.muse_spark.draft:SPEC",
}

# The other implementations of a model's monokernels (another kernel language, e.g.
# Gluon), by name and then as in SPECS. ``--enable-amd-monokernel <name>`` runs one,
# a bare ``--enable-amd-monokernel`` the spec in SPECS (the model's default). An
# implementation lists its draft spec too where it has one; without it the draft
# runs SGLang's forward. Names are lowercase letters, digits and underscores.
IMPLEMENTATIONS: dict[str, dict[tuple[str, Optional[str]], str]] = {
    "tlx": {
        (
            "MuseSparkForConditionalGeneration",
            None,
        ): "sgl_amd_mono.muse_spark.muse_tlx.spec:SPEC",
    },
}


def backend_of(implementation: Any) -> str:
    """The backend SGLang looks a spec up under for ``--enable-amd-monokernel
    [IMPLEMENTATION]`` (``sglang.kernels.plugin_kernels.amd.spec.backend_of``):
    BACKEND for the bare flag, ``"<BACKEND>-<name>"`` for a named implementation.
    An SGLang whose flag takes no value only ever looks up BACKEND."""
    return BACKEND if implementation is True else f"{BACKEND}-{implementation}"


# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "register",
        "register(model_type)",
        "find_spec",
        "find_spec(model_type)",
        "name",
    ),
    "srt/kernel_plugins/amd/binding.py|srt/monokernels/binding.py": ("device_isa",),
    "srt/arg_groups/model_override_base.py": ("resolving_view", "_model_config"),
    "srt/configs/model_config.py": ("hf_config",),
    "srt/arg_groups/overrides.py": ("declare_resolution", '"_resolved_overrides"'),
    "srt/arg_groups/fields/exec_.py": (
        "cuda_graph_config",
        "disable_cuda_graph_padding",
        "enable_amd_monokernel",
    ),
    "srt/model_executor/cuda_graph_config.py": (
        "decode",
        '"decode"',
        "backend",
        '"disabled"',
        "bs",
        "max_bs",
        "with_phase",
    ),
    # Hook name may be handle_monokernel or legacy handle_amd_monokernel (#46625).
    "srt/arg_groups/resolution_hooks.py": ("register_resolution_hook",),
    "kernels/plugin_kernels/amd/ops.py": (
        "OP_API_VERSION",
        "register_op",
    ),
}

_RESOLVING_CFG: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "sgl_amd_mono_resolving_cfg", default=None
)
_MONOKERNEL_HOOK_INSTALLED = False


def resolving_config() -> Any:
    """Active ResolvingConfig inside handle_monokernel, or None outside it."""
    return _RESOLVING_CFG.get()


def _selected_spec_is_kimi(server_args: Any, implementation: Any) -> bool:
    model_config = getattr(server_args, "_model_config", None)
    if model_config is None:
        return False
    hf_config = model_config.hf_config
    archs = getattr(hf_config, "architectures", None)
    if not archs:
        return False
    model_type = getattr(hf_config, "model_type", None)
    try:
        from sglang.kernels.plugin_kernels.amd.spec import find_spec
    except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
        from sglang.srt.monokernels.spec import find_spec
    try:
        from sglang.srt.kernel_plugins.amd.binding import device_isa
    except ModuleNotFoundError:
        from sglang.srt.monokernels.binding import device_isa

    spec, _ = find_spec(
        backend=backend_of(implementation),
        architectures=archs,
        isa=device_isa(),
        model_type=model_type,
    )
    if spec is None or spec.name not in ("kimi_k3_hip", "kimi_k31_hip"):
        return False
    from sgl_amd_mono.kimi_k3 import spec as k3_spec
    from sgl_amd_mono.kimi_k31 import spec as k31_spec

    return spec is k3_spec.SPEC or spec is k31_spec.SPEC


def _restore_k3_exact_decode_graphs(
    server_args: Any,
    orig_graph: Any,
    added: Any,
    hook_name: str,
    declare_resolution: Any,
    with_phase: Any,
) -> None:
    cg_entries = [
        (src, fields["cuda_graph_config"])
        for src, fields in added
        if "cuda_graph_config" in fields
    ]
    if not cg_entries:
        return
    prev_graph = orig_graph
    last_decode_change = None
    for src, entry_graph in cg_entries:
        prev_key = (
            None
            if prev_graph is None
            else (prev_graph.decode.bs, prev_graph.decode.max_bs)
        )
        entry_key = (
            None
            if entry_graph is None
            else (entry_graph.decode.bs, entry_graph.decode.max_bs)
        )
        if entry_key != prev_key:
            last_decode_change = (src, prev_graph, entry_graph)
        prev_graph = entry_graph
    final_graph = cg_entries[-1][1]
    if (
        last_decode_change is None
        or last_decode_change[0] != hook_name
        or final_graph is None
        or final_graph.decode.backend == "disabled"
    ):
        return
    _, pre_shrink_graph, shrunk_graph = last_decode_change
    if pre_shrink_graph is None or not pre_shrink_graph.decode.bs:
        return
    pre_set = set(pre_shrink_graph.decode.bs)
    new_set = set(shrunk_graph.decode.bs or ())
    if pre_set - new_set:
        restored = sorted(pre_set | new_set)
        declare_resolution(
            server_args,
            hook_name,
            cuda_graph_config=with_phase(
                final_graph,
                "decode",
                bs=restored,
                max_bs=max(restored),
            ),
        )


def _install_monokernel_resolution_hook() -> None:
    global _MONOKERNEL_HOOK_INSTALLED
    if _MONOKERNEL_HOOK_INSTALLED:
        return
    try:
        from sglang.srt.arg_groups.model_override_base import resolving_view
        from sglang.srt.arg_groups.overrides import declare_resolution
        from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook
        from sglang.srt.model_executor.cuda_graph_config import with_phase
    except ImportError:
        return

    def _make_scope_hook(hook_name: str):
        def _scope_resolving_cfg(server_args, previous):
            cfg = resolving_view(server_args)
            orig_graph = cfg.cuda_graph_config
            before = len(getattr(server_args, "_resolved_overrides", None) or ())
            cfg_token = _RESOLVING_CFG.set(cfg)
            try:
                previous(server_args)
                # When CUDA graph padding is disabled for Kimi-K3/K3.1, SGLang
                # already generated exact batch sizes; undo any prior decode
                # size dropped by the built-in hook, preserving later
                # prefill-only overrides and other plugins' decode caps.
                if (
                    cfg.enable_amd_monokernel
                    and cfg.disable_cuda_graph_padding
                    and _selected_spec_is_kimi(server_args, cfg.enable_amd_monokernel)
                ):
                    added = (getattr(server_args, "_resolved_overrides", None) or ())[
                        before:
                    ]
                    _restore_k3_exact_decode_graphs(
                        server_args,
                        orig_graph,
                        added,
                        hook_name,
                        declare_resolution,
                        with_phase,
                    )
            finally:
                _RESOLVING_CFG.reset(cfg_token)

        return _scope_resolving_cfg

    # SGLang renamed handle_amd_monokernel -> handle_monokernel in #46625.
    for hook_name in ("handle_monokernel", "handle_amd_monokernel"):
        try:
            register_resolution_hook(hook_name)(_make_scope_hook(hook_name))
            _MONOKERNEL_HOOK_INSTALLED = True
            return
        except ValueError:
            continue


def register_specs() -> None:
    """The plugin entry point, which SGLang runs in every process."""
    try:
        from sglang.kernels.plugin_kernels.amd.spec import register
    except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
        from sglang.srt.monokernels.spec import register

    # SGLANG_AMD_MONO_MUSE_DRAFT=0: the Muse Spark DFlash2 draft is not registered, so SGLang runs the draft's own
    # forward (a stack whose draft configuration the draft kernels do not read) while the target runs the kernels
    skip = set()
    if os.environ.get("SGLANG_AMD_MONO_MUSE_DRAFT", "1") == "0":
        skip.add("sgl_amd_mono.muse_spark.draft:SPEC")
    tables = [(BACKEND, SPECS)] + [
        (backend_of(name), specs) for name, specs in IMPLEMENTATIONS.items()
    ]
    for backend, specs in tables:
        for (architecture, model_type), path in specs.items():
            if path in skip:
                continue
            register(
                backend=backend,
                architecture=architecture,
                path=path,
                model_type=model_type,
            )
    _install_monokernel_resolution_hook()
    _register_ops()

    # SGLANG_AMD_MONO_ROCM_LLVM=<llvm prefix, e.g. /opt/rocm/llvm>: compile this
    # package's kernels with that LLVM instead of FlyDSL's bundled one (common/rocm_codegen.py)
    llvm_dir = os.environ.get("SGLANG_AMD_MONO_ROCM_LLVM")
    if llvm_dir:
        from sgl_amd_mono.common import rocm_codegen

        rocm_codegen.install(llvm_dir)


def _register_ops() -> None:
    """Register standalone gfx950 FlyDSL op kernels into SGLang's op plugin registry."""
    try:
        from sglang.kernels.plugin_kernels.amd.ops import OP_API_VERSION, register_op
    except ModuleNotFoundError:  # SGLang without the op plugin contract
        return
    from sgl_amd_mono.ops.routes import OPS, SUPPORTED_ISAS

    for name, path in OPS.items():
        register_op(
            name=name,
            path=path,
            devices=SUPPORTED_ISAS,
            api_version=OP_API_VERSION,
        )

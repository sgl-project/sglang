"""Local-only CUDA JIT route_warp policy for the graph-aware build adapter."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Sequence

import torch

from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.operator_replay import (
    KernelProbe,
    prepare_kernel_operator,
)
from sglang.srt.live_update.cuda_graph.recording import (
    TensorMeta,
    _argument_signature,
    scratch_value,
)
from sglang.srt.live_update.cuda_graph.registry import GraphEntry
from sglang.srt.live_update.cuda_graph.spec import (
    GraphUpdateRefused,
    KernelCommunication,
    KernelSwap,
)

_SOURCE = "kernels/jit/csrc/moe/route_warp.cuh"


def is_local_route_warp(manifest: Any) -> bool:
    """Match the resolved build, not an architecture-specific id or a symbol prefix."""
    try:
        spec = json.loads(manifest.spec_json)
        family, *args = spec["module_args"]
        (source,) = spec["cuda_files"]
        return (
            not manifest.refusal
            and bool(manifest.spec_id)
            and tuple(manifest.exports) == ("run",)
            and family == "moe_route_warp"
            and len(args) == 11
            and 128 <= int(args[0]) <= 512
            and int(args[0]) % 32 == 0
            and 1 <= int(args[1]) <= 32
            and args[2:5] == ["1", "1", "SOFTMAX"]
            and args[5] in ("fp32_t", "bf16_t")
            and args[6:8] == ["fp32_t", "false"]
            and args[8] in ("true", "false")
            and args[9:] == ["false", "false"]
            and spec["header_only"] is True
            and not (
                spec["cpp_files"] or spec["cpp_wrappers"] or spec.get("cuda_units")
            )
            and (source == _SOURCE or source.endswith("/" + _SOURCE))
            and spec["cuda_wrappers"]
            == [["run", f"moe::route_warp::RouteWarpKernel<{', '.join(args)}>::run"]]
            and all(KernelCommunication.LOCAL.allows(p) for p, _ in manifest.deps)
            and [p for p, _ in manifest.deps if "/csrc/" in p] == [_SOURCE]
        )
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return False


def _route_call(module, args, index):
    def launch():
        module.run(*args)
        return args[index]

    return launch


class RouteWarpOperator:
    """CUDA JIT module identity and a two-output softmax router contract."""

    def __init__(self, previous, candidate, old_module, new_module, old_modules):
        if (
            not old_modules
            or not is_local_route_warp(previous)
            or not is_local_route_warp(candidate)
            or previous.spec_id != candidate.spec_id
            or previous.spec_json != candidate.spec_json
        ):
            raise GraphUpdateRefused("unverified route_warp module")
        self.key = f"cuda_jit/{previous.spec_id}/run"
        self.old_modules = frozenset(old_modules)
        self.old_module, self.new_module = old_module, new_module
        old_deps = dict(previous.deps)
        self.paths = tuple(
            path for path, digest in candidate.deps if old_deps.get(path) != digest
        )
        _, width, top_k, *rest = json.loads(previous.spec_json)["module_args"]
        self.width, self.top_k = int(width), int(top_k)
        self.dtype = torch.float32 if rest[3] == "fp32_t" else torch.bfloat16

    def identity(self, node):
        if driver.func_module(node.func) in self.old_modules:
            return int(node.node)
        return None

    def records(self, entry):
        sites = [site for site in entry.sites if site.op == self.key]
        if self.key in entry.record_errors or any(
            len(s.nodes) != 1 or s.kwargs or len(s.args) != 17 for s in sites
        ):
            raise GraphUpdateRefused("incomplete route_warp call sites")
        layouts = {}
        for site in sites:
            # Addresses are intentionally absent from the deduplication key.
            # Reject aliases before sharing any layout's scratch evidence.
            tensors = [a for a in site.args if isinstance(a, TensorMeta)]
            spans = sorted((a.ptr, a.ptr + a.span_bytes) for a in tensors)
            if any(end > start for (_, end), (start, _) in zip(spans, spans[1:])):
                raise GraphUpdateRefused("aliased route_warp arguments")
            layouts[_argument_signature(site.args)] = site.args
        return Counter(int(s.nodes[0]) for s in sites), layouts

    def probes(self, layout, meta, owners):
        if any(meta[i] is not None for i in (1, 4, 12, 13, 14, 16)) or meta[6]:
            raise GraphUpdateRefused("unsupported route_warp optional inputs")
        scores, weights, ids = meta[0], meta[2], meta[3]
        if (
            not all(isinstance(t, TensorMeta) for t in (scores, weights, ids))
            or len(scores.shape) != 2
            or scores.shape[1] != self.width
            or scores.dtype != self.dtype
            or weights.shape != (scores.shape[0], self.top_k)
            or weights.dtype != torch.float32
            or ids.shape != weights.shape
            or ids.dtype != torch.int32
        ):
            raise GraphUpdateRefused("route_warp layout does not match build")
        args = scratch_value(meta)
        scores = args[0]
        scores.copy_(
            torch.linspace(
                -1, 1, scores.shape[1], device=scores.device, dtype=scores.dtype
            )
        )
        if args[5] is not None:
            args[5].fill_(scores.shape[0])
        fresh = list(args)
        for index in (2, 3):
            fresh[index] = meta[index].make_scratch()
        owners[id(self.new_module)] = self.new_module
        for index in (2, 3):
            yield KernelProbe(
                _route_call(self.old_module, args, index),
                _route_call(self.new_module, fresh, index),
            )


def build_route_warp_swaps(
    *,
    previous: Any,
    candidate: Any,
    old_module: Any,
    new_module: Any,
    old_modules: set[int],
    entries: Sequence[GraphEntry],
    communication: KernelCommunication,
) -> list[KernelSwap]:
    """Compatibility entry point: the build adapter retains the loaded modules."""
    prepared = prepare_kernel_operator(
        RouteWarpOperator(previous, candidate, old_module, new_module, old_modules),
        entries,
        communication=communication,
    )
    return list(prepared.swaps)

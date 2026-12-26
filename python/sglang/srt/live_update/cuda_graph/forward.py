"""Map local edits to forward outputs, prepared stage inputs and logits.

The default operation is a CUDA empty node: no extra logits copy, kernel or
buffer. No model forward, staged Python code or collective runs in the probe.
"""

from __future__ import annotations

import ast
import copy
import dis
import math
from collections import Counter

import torch

from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.op_swap import verify_op_swap
from sglang.srt.live_update.cuda_graph.recording import TensorMeta
from sglang.srt.live_update.cuda_graph.registry import get_registry
from sglang.srt.live_update.cuda_graph.spec import (
    GraphUpdateRefused,
    KernelCommunication,
    OpSwap,
)

LOGITS_PATH = "srt/layers/logits_processor.py"
FORWARD = LOGITS_PATH + "::LogitsProcessor.forward"
POST_LOGITS = "sglang.forward.post_logits"
STAGE_PREPARE = "srt/layers/layer_boundary/stage.py::StageBoundary.prepare"
_SCALAR_OPS = {
    "mul_": torch.Tensor.mul_,
    "add_": torch.Tensor.add_,
    "sub_": torch.Tensor.sub_,
    "div_": torch.Tensor.div_,
    "clamp_min_": torch.Tensor.clamp_min_,
    "clamp_max_": torch.Tensor.clamp_max_,
}
_MAX_OPS = 4


def _empty(logits):
    if not torch.cuda.is_current_stream_capturing():
        return
    cu = driver.cu
    stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    _, _, graph, deps, edges, count = driver.ok(cu.cuStreamGetCaptureInfo(stream))
    if edges and any(driver.is_programmatic(e) for e in edges):
        return  # record_op treats a skipped marker as a missing site.
    node = driver.ok(cu.cuGraphAddEmptyNode(graph, deps, count))
    mode = cu.CUstreamUpdateCaptureDependencies_flags.CU_STREAM_SET_CAPTURE_DEPENDENCIES
    driver.ok(cu.cuStreamUpdateCaptureDependencies(stream, [node], None, 1, mode))
    return node


def record_post_logits(logits: torch.Tensor) -> None:
    """Run only when graph reuse is enabled, never on the eager path."""
    if logits.is_cuda:
        get_registry().record_marker(POST_LOGITS, _empty, logits)


def _post_block(tree):
    """Identify the exact call and its marker in the original forward branch."""
    call = ast.parse(
        "logits = self._get_logits(pruned_states, lm_head, logits_metadata)"
    ).body[0]
    matches = [
        node.body
        for cls in tree.body
        if isinstance(cls, ast.ClassDef) and cls.name == "LogitsProcessor"
        for fn in cls.body
        if isinstance(fn, ast.FunctionDef) and fn.name == "forward"
        for node in ast.walk(fn)
        if isinstance(node, ast.If)
        if node.body and ast.dump(node.body[0]) == ast.dump(call)
    ]
    if len(matches) != 1:
        raise GraphUpdateRefused("ambiguous logits producer")
    return matches[0]


def _scalar_op(edit, variable="logits"):
    if not isinstance(edit, ast.Expr) or not isinstance(edit.value, ast.Call):
        raise GraphUpdateRefused("expected an in-place logits edit")
    call = edit.value
    if (
        not isinstance(call.func, ast.Attribute)
        or not isinstance(call.func.value, ast.Name)
        or call.func.value.id != variable
        or call.func.attr not in _SCALAR_OPS
        or len(call.args) != 1
        or call.keywords
    ):
        raise GraphUpdateRefused("unsupported logits operation")
    arg = call.args[0]
    neg = isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub)
    literal = arg.operand if neg else arg
    if not isinstance(literal, ast.Constant) or type(literal.value) not in (float, int):
        raise GraphUpdateRefused("expected a numeric literal")
    scalar = -literal.value if neg else literal.value
    if not -65504 <= scalar <= 65504 or not math.isfinite(scalar):
        raise GraphUpdateRefused("invalid logits scalar")
    if call.func.attr == "div_" and scalar == 0:
        raise GraphUpdateRefused("division by zero")
    return _SCALAR_OPS[call.func.attr], scalar


def _extract_ops(tree):
    """Remove only a bounded, straight-line sequence adjacent to the marker."""
    block = _post_block(tree)
    if not 2 <= len(block) <= 2 + _MAX_OPS:
        raise GraphUpdateRefused("unsupported logits block")
    marker = ast.parse(
        "if envs.SGLANG_LIVE_UPDATE_CUDA_GRAPH.get():\n"
        "    from sglang.srt.live_update.cuda_graph.forward import record_post_logits\n"
        "    record_post_logits(logits)"
    ).body[0]
    if ast.dump(block[-1]) == ast.dump(marker):
        edits = block[1:-1]
        del block[1:-1]
    elif ast.dump(block[1]) == ast.dump(marker):
        edits = block[2:]
        del block[2:]
    else:
        raise GraphUpdateRefused("missing or non-adjacent post-logits marker")
    return tuple(_scalar_op(edit) for edit in edits)


def _launcher(ops):
    if not ops:
        return _empty

    def launch(logits):
        for op, scalar in ops:
            op(logits, scalar)

    return launch


def _post_edit(old: str, new: str):
    """Prove both old and new bodies are covered, without executing source."""
    before, after = ast.parse(old), ast.parse(new)
    previous, current = _extract_ops(before), _extract_ops(after)
    if not current or previous == current or ast.dump(before) != ast.dump(after):
        raise GraphUpdateRefused("expected a change confined to post-logits operations")
    return previous, current


def return_op(key):
    return "sglang.return:" + key


def prepare_op(key, member):
    # Unlike byte offsets and line numbers this survives edits to earlier sites.
    return f"sglang.prepare:{key}:{member}"


def _prepare_offsets(ops):
    """Join self.<member>.prepare and its CALL by source start position.

    Keyword arguments can contain other calls. Only match the outer CALL
    followed by a local store, including CACHE words before STORE_FAST.
    Missing debug positions and repeated receivers are not guessed.
    """
    receivers = {}
    counts = Counter()
    offsets = {}
    for i, op in enumerate(ops[:-1]):
        pos = op.positions
        if pos is None or pos.lineno is None or pos.col_offset is None:
            continue
        start = pos.lineno, pos.col_offset
        if (
            i >= 2
            and op.opname == "LOAD_ATTR"
            and op.argval == "prepare"
            and ops[i - 1].opname == "LOAD_ATTR"
            and ops[i - 2].opname == "LOAD_FAST"
            and ops[i - 2].argval == "self"
        ):
            member = ops[i - 1].argval
            receivers[start] = member
            counts[member] += 1
        elif (
            op.opname in ("CALL", "CALL_FUNCTION_EX")
            and ops[i + 1].opname == "STORE_FAST"
            and start in receivers
        ):
            member = receivers.pop(start)
            for offset in range(op.offset, ops[i + 1].offset, 2):
                offsets[offset] = member
    return {offset: name for offset, name in offsets.items() if counts[name] == 1}


class ForwardSites:
    """Per-capture direct-call map. The producer may be shared by many layers."""

    def __init__(self, record):
        self.record = record
        self.offsets = {}

    def select(self, key, code):
        if not return_candidate(key):
            return False
        if "prepare" in code.co_names:
            offsets = _prepare_offsets(list(dis.get_instructions(code)))
            if offsets:
                self.offsets[id(code)] = offsets
                # Count the parent even if its own return is a tuple.
                return True
        return select_return(key, code)

    def prepared(self, key, code, offset, value):
        member = self.offsets.get(id(code), {}).get(offset)
        if member is not None:
            self.record(prepare_op(key, member), value)


# The combined capture observer uses the same roots before entering Python.
FORWARD_ROOTS = ("srt/models/", "srt/layers/")


def return_candidate(key):
    path, _, name = key.partition("::")
    cls, _, method = name.partition(".")
    return (
        path.startswith(FORWARD_ROOTS)
        and path.endswith(".py")
        and cls.isidentifier()
        and method in ("forward", "forward_cuda", "forward_native")
        and key != FORWARD
    )


def select_return(key, code):
    """Only arm a single exit returning a local, not tuples or call results."""
    if not return_candidate(key):
        return False
    ops = list(dis.get_instructions(code))
    exits = [i for i, op in enumerate(ops) if op.opname.startswith("RETURN_")]
    return (
        len(exits) == 1
        and ops[exits[0]].opname == "RETURN_VALUE"
        and ops[exits[0] - 1].opname == "LOAD_FAST"
    )


def _forward_body(tree, key):
    cls, method = key.split("::")[1].split(".")
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls]
    if len(classes) != 1:
        raise GraphUpdateRefused("ambiguous forward class")
    methods = [
        n
        for n in classes[0].body
        if isinstance(n, ast.FunctionDef) and n.name == method
    ]
    if len(methods) != 1 or methods[0].decorator_list:
        raise GraphUpdateRefused("ambiguous or decorated forward")
    return methods[0]


def _prepare_member(call):
    if (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "prepare"
        and isinstance(call.func.value, ast.Attribute)
        and isinstance(call.func.value.value, ast.Name)
        and call.func.value.value.id == "self"
    ):
        return call.func.value.attr
    return None


def _chains(tree, key):
    """Strip only supported chains. Every other AST node must stay unchanged."""
    fn = _forward_body(tree, key)
    counts = Counter(
        _prepare_member(n) for n in ast.walk(fn) if isinstance(n, ast.Call)
    )
    single_exit = sum(isinstance(n, ast.Return) for n in ast.walk(fn)) == 1
    block = fn.body
    chains = {}
    for i, stmt in enumerate(block):
        if not (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Call)
        ):
            continue
        variable = stmt.targets[0].id
        end = i + 1
        while end < len(block) and isinstance(block[end], ast.Expr):
            end += 1
        if end == len(block) or end == i + 1:
            continue
        following = block[end]
        if (
            single_exit
            and end == len(block) - 1
            and isinstance(following, ast.Return)
            and isinstance(following.value, ast.Name)
            and following.value.id == variable
        ):
            op = return_op(key)
        else:
            call = stmt.value
            member = _prepare_member(call)
            if (
                member is None
                or counts[member] != 1
                or len(call.args) != 2
                or not all(isinstance(arg, ast.Name) for arg in call.args)
                or call.args[0].id != variable
                or isinstance(following, ast.Return)
            ):
                continue
            op = prepare_op(key, member)
        if end - i - 1 > _MAX_OPS:
            raise GraphUpdateRefused(f"{op}: too many scalar operations")
        # Retain syntax for comparison: 0.0 == -0.0 and 1 == 1.0 in Python.
        # Never mask a second edit just because its numeric values compare equal.
        statements = block[i + 1 : end]
        chains[op] = (
            tuple(ast.dump(s) for s in statements),
            tuple(_scalar_op(s, variable) for s in statements),
        )
        del block[i + 1 : end]
    return chains


def forward_swaps(key, old, new, entries):
    """Only publish coverage after every changed slot has passed verification."""
    if key == FORWARD:
        return [post_logits_swap(old, new, entries)]
    if not return_candidate(key):
        raise GraphUpdateRefused("unsupported forward source")
    return _map_method(key, ast.parse(old), ast.parse(new), entries)


def source_swaps(keys, old, new, entries):
    """Map one file atomically. Never hide a change to an unselected method."""
    keys = tuple(keys)
    if len(keys) == 1:
        return forward_swaps(keys[0], old, new, entries)
    if (
        not keys
        or len(set(keys)) != len(keys)
        or len({k.partition("::")[0] for k in keys}) != 1
        or not all(return_candidate(k) for k in keys)
    ):
        raise GraphUpdateRefused("ambiguous forward source group")
    before, after = ast.parse(old), ast.parse(new)
    # Substitute only the requested method bodies. Signatures, decorators,
    # module state and unselected methods must be identical across versions.
    bodies = {}
    for key in keys:
        fn = _forward_body(after, key)
        bodies[key] = fn.body
        fn.body = _forward_body(before, key).body
    if ast.dump(before) != ast.dump(after):
        raise GraphUpdateRefused("uncovered edit in forward source group")
    mappings = []
    for key in keys:
        # Per-method matchers remove recognized statements in place. Work on
        # isolated pairs so a successful probe cannot mask a sibling edit.
        left = _forward_body(before, key)
        right = copy.copy(left)
        right.body = bodies[key]
        trees = []
        for method in (left, right):
            cls = ast.ClassDef(
                name=key.split("::")[1].split(".")[0],
                bases=[],
                keywords=[],
                body=[method],
                decorator_list=[],
            )
            trees.append(ast.Module(body=[cls], type_ignores=[]))
        mappings.extend(_map_method(key, *trees, entries))
    return mappings


def _map_method(key, before, after, entries):
    from sglang.srt.live_update.cuda_graph.forward_region import forward_region_swaps

    regions = forward_region_swaps(
        key,
        before,
        after,
        _forward_body(before, key),
        _forward_body(after, key),
        entries,
        return_op(key),
    )
    if regions:
        return regions
    previous, current = _chains(before, key), _chains(after, key)
    if ast.dump(before) != ast.dump(after) or previous.keys() - current.keys():
        raise GraphUpdateRefused("change outside recorded boundaries or removed chain")
    changed = [op for op in current if previous.get(op) != current[op]]
    if not changed:
        raise GraphUpdateRefused("no supported forward edit")
    return [
        _boundary_swap(
            key, op, previous[op][1] if op in previous else (), current[op][1], entries
        )
        for op in changed
    ]


def post_logits_swap(old: str, new: str, entries):
    return _boundary_swap(FORWARD, POST_LOGITS, *_post_edit(old, new), entries)


def _boundary_swap(key, op, previous, current, entries):
    old_launch, launch = _launcher(previous), _launcher(current)
    layouts = {}
    total = 0
    for entry in entries:
        if op in entry.record_errors:
            raise GraphUpdateRefused(f"{op}: {entry.record_errors[op]}")
        sites = [site for site in entry.sites if site.op == op]
        total += len(sites)
        if op != POST_LOGITS and (
            entry.forward_returns is None
            or entry.forward_returns.get(op, 0) != len(sites)
            or entry.forward_returns.get(return_op(key), 0) != len(sites)
        ):
            raise GraphUpdateRefused(f"{op}: incomplete forward coverage")
        for site in sites:
            # A fresh capture executes any existing Python ops *outside* the
            # marker. Only a previous splice owns those nodes; otherwise an
            # update would silently apply both the old and the new transform.
            kind = "kernel" if previous else "empty"
            if (
                site.replaced != bool(previous)
                or len(site.nodes) != max(1, len(previous))
                or any(driver.node_kind(n) != kind for n in site.nodes)
                or len(site.args) != 1
                or site.kwargs
            ):
                raise GraphUpdateRefused(f"{op}: missing or stale boundary")
            meta = site.args[0]
            if (
                not isinstance(meta, TensorMeta)
                or len(meta.shape) != 2
                or meta.stride != (meta.shape[1], 1)
                or meta.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                or not meta.ptr
                or not all(meta.shape)
            ):
                raise GraphUpdateRefused(f"{op}: unsupported output buffer")
            layouts[meta.layout_key()] = meta
    if not layouts:
        raise GraphUpdateRefused(f"{op}: no captured calls")
    swap = OpSwap(
        op=op,
        communication=KernelCommunication.LOCAL,
        covered_functions=(key,),
        expected_sites=total,
    )
    for meta in layouts.values():
        x = meta.make_scratch()
        x.copy_(torch.linspace(-1, 1, x.shape[1], device=x.device, dtype=x.dtype))
        swap = verify_op_swap(
            swap, old_launch, launch, [((x,), {}, lambda args, kw, ret: args[0])]
        )
        if not swap.canary_verified or swap.mismatches:
            raise GraphUpdateRefused(f"{op}: replay mismatch")
    return swap, launch

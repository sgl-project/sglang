"""Infer non-aliasing tensor regions inside a forward or at its return."""

from __future__ import annotations

import ast
import dis
import functools

import torch

from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.region_swap import verify_region_swap
from sglang.srt.live_update.cuda_graph.spec import (
    GraphUpdateRefused,
    KernelCommunication,
    RegionSwap,
)

# No module lookup or execution of replacement source. Each allocating method
# has an equivalent out= implementation and a same-layout in-place variant.
_UNARY = {
    "neg": torch.neg,
    "abs": torch.abs,
    "tanh": torch.tanh,
    "sigmoid": torch.sigmoid,
}
_BINARY = {"add": torch.add, "sub": torch.sub, "mul": torch.mul}
_LIMIT = 4


def region_name(key):
    return "sglang.unary:" + key


def gate_name(key):
    return "sglang.gate:" + key


def _gate_window(code):
    """Find one contiguous gate = x.f(); y = gate.op(x); ...; z = y.g().

    CALL exposes the receiver, not the other arguments. The unchanged first
    call exposes x and the consumer exposes y. No reading Python locals or
    guessing tensor addresses from kernel arguments.
    """
    if not _BINARY.keys() & set(code.co_names):
        return None
    ops = list(dis.get_instructions(code))
    match = None
    for i in range(4, len(ops) - 8):
        op = ops[i + 1]
        if op.opname != "LOAD_ATTR" or op.argval not in _BINARY:
            continue
        x, first, start, gate, lhs, _, rhs, binary, output = ops[i - 4 : i + 5]
        if (
            x.opname != "LOAD_FAST"
            or first.opname != "LOAD_ATTR"
            or first.argval not in _UNARY
            or start.opname != "CALL"
            or start.arg != 0
            or gate.opname != "STORE_FAST"
            or gate.argval == x.argval
            or lhs.opname != "LOAD_FAST"
            or lhs.argval != gate.argval
            or rhs.opname != "LOAD_FAST"
            or rhs.argval != x.argval
            or binary.opname != "CALL"
            or binary.arg != 1
            or output.opname != "STORE_FAST"
        ):
            continue
        for n in range(_LIMIT):
            j = i + 5 + 4 * n
            if j + 4 > len(ops):
                break
            load, attr, call, store = ops[j : j + 4]
            if (
                load.opname != "LOAD_FAST"
                or load.argval != output.argval
                or attr.opname != "LOAD_ATTR"
                or call.opname != "CALL"
                or call.arg != 0
            ):
                break
            if store.opname == "STORE_FAST" and attr.argval in _UNARY:
                if match or any(s.is_jump_target for s in ops[i - 3 : j + 4]):
                    return None
                match = (
                    (start.offset, first.argval),
                    (binary.offset, op.argval),
                    (call.offset, attr.argval),
                    n + 1,
                )
                break
            if store.opname != "POP_TOP" or attr.argval not in _INPLACE:
                break
    return match


_INPLACE = {name + "_" for name in _UNARY}


def unary_calls(key, code, begin, observe_link=None):
    windows = _unary_windows(code)
    terminal = next(windows, None)
    if terminal is None:
        return {}
    consumer, receiver, count = terminal
    handlers = {consumer: functools.partial(begin, key, receiver, count)}
    if observe_link is not None:
        # A consumer's receiver closes the preceding region and starts the
        # next one. Identify each link by distance from the return, not by
        # source line or instruction offsets (both change on subsequent edits).
        for depth, (offset, method, count) in enumerate(windows, 1):
            name = link_name(key, depth)
            previous = handlers[consumer]

            def close(fn, arg, name=name, receiver=receiver, previous=previous):
                observe_link(name, receiver, 0, fn, arg)
                previous(fn, arg)

            handlers[consumer] = close
            handlers[offset] = functools.partial(observe_link, name, method, count)
            consumer, receiver = offset, method
    return handlers


def region_calls(key, code, begin, observe_gate, observe_link=None):
    handlers = unary_calls(key, code, begin, observe_link)
    window = _gate_window(code)
    if window is None:
        return handlers
    first, binary, consumer, count = window
    for phase, (offset, name) in enumerate((first, binary, consumer)):
        # The consumer may also start a separately recorded terminal region.
        previous = handlers.get(offset)
        method = getattr(torch.Tensor, name)

        def observe(fn, arg, phase=phase, method=method, previous=previous):
            observe_gate(key, phase, count, arg if fn is method else None)
            if previous is not None:
                previous(fn, arg)

        handlers[offset] = observe
    return handlers


def link_name(key, depth):
    return f"sglang.link:{key}:{depth}"


def _unary_windows(code):
    """Walk consecutive allocating calls backwards along the returned value."""
    if not _UNARY.keys() & set(code.co_names):
        return
    ops = list(dis.get_instructions(code))
    if (
        len(ops) < 6
        or ops[-1].opname != "RETURN_VALUE"
        or ops[-2].opname != "LOAD_FAST"
        or sum(op.opname.startswith("RETURN_") for op in ops) != 1
    ):
        return
    target = ops[-2].argval
    end = len(ops) - 2
    count = 1
    while end >= 4 and count <= _LIMIT:
        load, attr, call, store = ops[end - 4 : end]
        if (
            load.opname != "LOAD_FAST"
            or attr.opname != "LOAD_ATTR"
            or call.opname != "CALL"
            or call.arg != 0
        ):
            break
        if store.opname == "STORE_FAST" and store.argval == target:
            if attr.argval not in _UNARY or any(
                op.is_jump_target for op in ops[end - 3 :]
            ):
                break
            yield call.offset, getattr(torch.Tensor, attr.argval), count
            target, end, count = load.argval, end - 4, 1
            continue
        if (
            store.opname != "POP_TOP"
            or load.argval != target
            or not attr.argval.endswith("_")
            or attr.argval[:-1] not in _UNARY
        ):
            break
        end -= 4
        count += 1


def _tail(fn):
    """Describe only an unconditional, straight-line suffix of a method."""
    body = fn.body
    ret = body[-1]
    if (
        not isinstance(ret, ast.Return)
        or not isinstance(ret.value, ast.Name)
        or sum(isinstance(n, ast.Return) for n in ast.walk(fn)) != 1
    ):
        return None
    return _segment(body, len(body) - 1, ret.value.id)


def _segment(body, end, target):
    suffix = []
    for i in range(end - 1, max(-1, end - 1 - _LIMIT), -1):
        stmt = body[i]
        if not isinstance(stmt, (ast.Assign, ast.Expr)):
            break
        call = stmt.value
        if not (
            isinstance(call, ast.Call)
            and not call.args
            and not call.keywords
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
        ):
            break
        name, receiver = call.func.attr, call.func.value.id
        if isinstance(stmt, ast.Assign):
            if (
                len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == target
                and name in _UNARY
            ):
                return i, receiver, target, (name, *reversed(suffix))
            break
        if receiver != target or not name.endswith("_") or name[:-1] not in _UNARY:
            break
        suffix.append(name[:-1])
    return None


def _linear(fn):
    parts = []
    current = _tail(fn)
    while current:
        parts.append(current)
        current = _segment(fn.body, current[0], current[1])
    return parts


def _gate_body(fn):
    """Match a unique top-level gate, leaving both adjacent calls untouched."""

    def assignment(stmt):
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Call)
            and not stmt.value.keywords
            and isinstance(stmt.value.func, ast.Attribute)
            and isinstance(stmt.value.func.value, ast.Name)
        ):
            return stmt.targets[0].id, stmt.value.func.value.id, stmt.value.func.attr
        return None

    match = None
    for i in range(1, len(fn.body) - 1):
        stmt = fn.body[i]
        current = assignment(stmt)
        if not current or current[2] not in _BINARY:
            continue
        first = assignment(fn.body[i - 1])
        out, gate, op = current
        if (
            not first
            or first[2] not in _UNARY
            or fn.body[i - 1].value.args
            or first[0] != gate
            or first[1] == gate
            or len(stmt.value.args) != 1
            or not isinstance(stmt.value.args[0], ast.Name)
            or stmt.value.args[0].id != first[1]
        ):
            continue
        names = [op]
        for next_stmt in fn.body[i + 1 : i + 1 + _LIMIT]:
            consumer = assignment(next_stmt)
            if (
                consumer
                and consumer[1] == out
                and consumer[2] in _UNARY
                and not next_stmt.value.args
            ):
                if match:
                    raise GraphUpdateRefused("ambiguous gate region")
                match = i, (gate, first[1]), out, tuple(names)
                break
            if not (
                isinstance(next_stmt, ast.Expr)
                and isinstance(next_stmt.value, ast.Call)
                and not next_stmt.value.args
                and not next_stmt.value.keywords
                and isinstance(next_stmt.value.func, ast.Attribute)
                and isinstance(next_stmt.value.func.value, ast.Name)
                and next_stmt.value.func.value.id == out
                and next_stmt.value.func.attr in _INPLACE
            ):
                break
            names.append(next_stmt.value.func.attr[:-1])
    return match


def _launchers(names):
    first = getattr(torch.Tensor, names[0])
    write = _BINARY[names[0]] if names[0] in _BINARY else _UNARY[names[0]]
    rest = tuple(getattr(torch.Tensor, name + "_") for name in names[1:])

    def reference(*inputs):
        y = first(*inputs)
        for op in rest:
            op(y)
        return y

    def launch(*inputs, out):
        (y,) = out
        write(*inputs, out=y)
        for op in rest:
            op(y)

    return reference, launch


def forward_region_swaps(key, before, after, old_fn, new_fn, entries, parent):
    """Remove only proven edits, then compare everything else before probing."""
    left, right = _linear(old_fn), _linear(new_fn)
    if len(left) == len(right) and any(
        a[3] != b[3] for a, b in zip(left[1:], right[1:])
    ):
        # The links are ordered from the return towards the input. Deleting
        # from the end keeps both sets of source offsets valid.
        names = [region_name(key)] + [link_name(key, i) for i in range(1, len(left))]
        changes = []
        for name, old, new in zip(names, left, right):
            if old[1:3] != new[1:3]:
                raise GraphUpdateRefused("changed linear region boundaries")
            if old[3] != new[3]:
                changes.append((name, old[3], new[3]))
                del old_fn.body[old[0] : old[0] + len(old[3])]
                del new_fn.body[new[0] : new[0] + len(new[3])]
        if ast.dump(before) != ast.dump(after):
            raise GraphUpdateRefused("edit outside linear regions")
        for entry in entries:
            count = (entry.forward_returns or {}).get(parent, 0)
            if entry.forward_returns is None or any(
                name in entry.record_errors
                or sum(s.op == name for s in entry.sites) != count
                for name in names
            ):
                raise GraphUpdateRefused("incomplete linear region coverage")
            nodes = [int(n) for s in entry.sites if s.op in names for n in s.nodes]
            if len(nodes) != len(set(nodes)):
                raise GraphUpdateRefused("overlapping linear regions")
        for i in range(1, len(names)):
            _check_pairs(entries, names[i], names[i - 1])
        return [
            _verified_region(key, parent, entries, name, 1, old, new)
            for name, old, new in reversed(changes)
        ]
    changes = []
    for match, name, arity in (
        (_gate_body, gate_name(key), 2),
        (_tail, region_name(key), 1),
    ):
        old, new = match(old_fn), match(new_fn)
        # An earlier edit can shift an unchanged suffix.
        if old is None or new is None or old[1:] == new[1:]:
            continue
        if old[1:3] != new[1:3] or (not changes and old[0] != new[0]):
            raise GraphUpdateRefused("changed forward region boundaries")
        if changes:
            # The consumer of the gate must itself be the terminal region.
            # Check both versions independently: the gate can grow or shrink.
            for gate, tail in zip(changes[0][2:], (old, new)):
                if gate[0] + len(gate[3]) != tail[0] or gate[2] != tail[1]:
                    raise GraphUpdateRefused("non-adjacent forward regions")
        changes.append((name, arity, old, new))
    if not changes:
        return []
    for _, _, old, new in reversed(changes):
        del old_fn.body[old[0] : old[0] + len(old[3])]
        del new_fn.body[new[0] : new[0] + len(new[3])]
    if ast.dump(before) != ast.dump(after):
        raise GraphUpdateRefused("edit outside forward region")
    if len(changes) == 2:
        _check_pairs(entries, gate_name(key), region_name(key))
    return [
        _verified_region(key, parent, entries, name, arity, old[3], new[3])
        for name, arity, old, new in changes
    ]


def _check_pairs(entries, gate, tail):
    """Check the recorded data flow, not just the number of calls of each kind."""
    for entry in entries:
        sites = [s for s in entry.sites if s.op in (gate, tail)]
        claimed = set()
        if len(sites) % 2:
            raise GraphUpdateRefused("incomplete forward region pair")
        for first, last in zip(sites[::2], sites[1::2]):
            if (
                first.op != gate
                or last.op != tail
                or len(last.args) != 1
                or first.kwargs.get("out") != last.args
            ):
                raise GraphUpdateRefused("unmatched forward region buffers")
            for node in (*first.nodes, *last.nodes):
                if int(node) in claimed:
                    raise GraphUpdateRefused("overlapping forward region nodes")
                claimed.add(int(node))


def _verified_region(key, parent, entries, name, arity, old_ops, new_ops):
    layouts = {}
    signatures = []
    for entry in entries:
        sites = [s for s in entry.sites if s.op == name]
        if (
            name in entry.record_errors
            or entry.forward_returns is None
            or entry.forward_returns.get(parent, 0) != len(sites)
        ):
            raise GraphUpdateRefused(f"{name}: incomplete region coverage")
        for site in sites:
            if (
                not site.region_signature
                or len(site.args) != arity
                or len(site.nodes) != len(old_ops)
                or any(driver.node_kind(n) != "kernel" for n in site.nodes)
            ):
                raise GraphUpdateRefused(f"{name}: stale region")
            signatures.append(site.region_signature)
            layouts[site.region_signature] = site.args
    if not layouts:
        raise GraphUpdateRefused(f"{name}: no recorded region")
    samples = []
    for metas in layouts.values():
        inputs = tuple(meta.make_scratch() for meta in metas)
        for i, x in enumerate(inputs):
            x.copy_(
                torch.linspace(
                    -1 + i, 1 + i, x.shape[1], device=x.device, dtype=x.dtype
                )
            )
        samples.append(inputs)
    reference, launch = _launchers(new_ops)
    swap = verify_region_swap(
        RegionSwap(
            region=name,
            communication=KernelCommunication.LOCAL,
            covered_functions=(key,),
            expected_sites=len(signatures),
        ),
        reference,
        launch,
        samples,
    )
    if reason := swap.refusal(signatures):
        raise GraphUpdateRefused(f"{name}: {reason}")
    return swap, launch

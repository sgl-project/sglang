"""Private, eager module-boundary probe for one real stage-1 forward."""

import hashlib
import json
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import fields, is_dataclass
from pathlib import Path

import torch


def chunks(x, limit=8 << 20):
    """Logical row-major bytes. Never flatten a non-contiguous GPU operand."""
    if x.numel() * x.element_size() > limit:
        dim = next(i for i, s in enumerate(x.shape) if s > 1)
        rows = max(1, limit // (x.numel() // x.shape[dim] * x.element_size()))
        for part in x.split(rows, dim=dim):
            yield from chunks(part, limit)
    else:
        cpu = x.detach().to("cpu").contiguous().reshape(-1)
        if cpu.stride(0) != 1:
            cpu = cpu.clone(memory_format=torch.contiguous_format)
        yield memoryview(cpu.view(torch.uint8).numpy())


class Encoder:
    def __init__(self, folder, budget=3 << 30):
        self.folder = folder
        self.left = budget
        self.unknown = set()

    def describe(self, x, keep=False):
        if isinstance(x, torch.Tensor):
            if x.is_meta or x.layout != torch.strided:
                label = f"{x.device.type}/{x.layout}"
                self.unknown.add(label)
                return {"uninspected_type": label, "shape": list(x.shape)}
            n = x.numel() * x.element_size()
            save = keep and 0 < n <= min(self.left, 128 << 20)
            h = hashlib.sha256()
            with ExitStack() as stack:
                tmp = self.folder / ".pending"
                f = stack.enter_context(tmp.open("wb")) if save else None
                for chunk in chunks(x):
                    h.update(chunk)
                    if f is not None:
                        f.write(chunk)
            sha = h.hexdigest()
            if save:
                dst = self.folder / sha
                if dst.exists():
                    tmp.unlink()
                else:
                    tmp.rename(dst)
                    self.left -= n
            return dict(
                sha=sha,
                shape=list(x.shape),
                stride=list(x.stride()),
                dtype=str(x.dtype),
                device=x.device.type,
            )
        if isinstance(x, (dict, tuple, list)) or (
            is_dataclass(x) and not isinstance(x, type)
        ):
            if isinstance(x, dict):
                data = {str(k): self.describe(v, keep) for k, v in x.items()}
            elif isinstance(x, (tuple, list)):
                data = [self.describe(v, keep) for v in x]
            else:
                data = {
                    f.name: self.describe(getattr(x, f.name), keep) for f in fields(x)
                }
            return {"type": type(x).__qualname__, "items": data}
        if x is None or type(x) in (int, bool, float):
            return x
        if isinstance(x, (torch.dtype, torch.device, str)):
            return {
                "type": type(x).__name__,
                "value_sha": hashlib.sha256(str(x).encode()).hexdigest(),
            }
        name = type(x).__module__ + "." + type(x).__qualname__
        self.unknown.add(name)
        return {"uninspected_type": name}


def projection_reference(mod, args, kw, output, old, peer):
    """Independent CPU dot products at actual differing indices, for plain linear only."""
    weight = getattr(mod, "weight", None)
    x = args[0] if args else kw.get("input", kw.get("x"))
    if isinstance(output, tuple):
        if (
            not output
            or not isinstance(old, dict)
            or not isinstance(old.get("items"), list)
            or not old["items"]
        ):
            return
        output, old = output[0], old["items"][0]
    method = getattr(mod, "quant_method", None)
    if (
        not isinstance(x, torch.Tensor)
        or not isinstance(weight, torch.Tensor)
        or not isinstance(output, torch.Tensor)
        or not output.is_floating_point()
        or weight.ndim != 2
        or x.ndim < 1
        or output.ndim < 1
        or x.shape[:-1] != output.shape[:-1]
        or (x.shape[-1], output.shape[-1]) != tuple(reversed(weight.shape))
        or (method is not None and "Unquantized" not in type(method).__name__)
        or (hasattr(mod, "merged") and not (mod.merged or mod.disable_lora))
        or not isinstance(old, dict)
        or old.get("shape") != list(output.shape)
        or old.get("dtype") != str(output.dtype)
        or not (peer / old["sha"]).is_file()
    ):
        return
    import numpy as np

    prev = torch.from_file(
        str(peer / old["sha"]), size=output.numel(), dtype=output.dtype
    )
    curr = output.detach().cpu().contiguous().view(-1)
    # Include the worst coordinate and up to three other actual differences.
    delta = (curr.float() - prev.float()).abs()
    if not delta.numel() or not delta.max().isfinite() or delta.max() == 0:
        return
    idx = [delta.argmax().item()]
    for i in range(0, delta.numel(), 32768):
        hits = delta[i : i + 32768].nonzero().view(-1)
        idx.extend(i + j for j in hits[:4].tolist() if i + j not in idx)
        if len(idx) >= 4:
            break
    rows = []
    for i in idx[:4]:
        *leading, col = (int(v) for v in np.unravel_index(i, output.shape))
        # Move only two vectors; never invoke another GPU GEMM or model forward.
        ref = torch.dot(
            x[tuple(leading)].detach().cpu().double(),
            weight[col].detach().cpu().double(),
        ).item()
        bias = getattr(mod, "bias", None)
        if bias is not None and not getattr(mod, "skip_bias_add", False):
            ref += bias[col].detach().cpu().double().item()
        rows.append(
            dict(
                flat_index=i,
                old_abs_error=abs(prev[i].item() - ref),
                new_abs_error=abs(curr[i].item() - ref),
            )
        )
    return dict(
        formula="plain dot plus applied bias; selected differing coordinates only",
        quant_method=type(method).__name__,
        errors=rows,
    )


@contextmanager
def capture(root, folder, peer=None):
    folder.mkdir()
    encoder = Encoder(folder)
    counts = Counter()
    active = []
    prior = {}
    if peer is not None:
        for line in (peer / "events.jsonl").read_text().splitlines():
            name, _, kind, value = json.loads(line)
            if kind in ("input", "output"):
                prior[name, kind] = value
    pending = {}
    first_linear = None
    with (folder / "events.jsonl").open("x") as log, ExitStack() as stack:

        def emit(name, cls, kind, data, keep=False):
            value = encoder.describe(data, keep)
            log.write(
                json.dumps([name, cls, kind, value], separators=(",", ":")) + "\n"
            )
            return value

        # Read registered weights/buffers before computation, including weights used
        # by functional ops and child modules whose forward is bypassed entirely.
        for path, m in root.named_modules():
            name = path or "<dit>"
            cls = type(m).__module__ + "." + type(m).__qualname__
            state = dict(m.named_parameters(recurse=False))
            state.update(m.named_buffers(recurse=False))
            if hasattr(m, "lora_weights_list"):
                for attr in (
                    "merged",
                    "disable_lora",
                    "lora_rank",
                    "lora_alpha",
                    "lora_A",
                    "lora_B",
                    "lora_output_offset",
                ):
                    state.setdefault(attr, getattr(m, attr))
                # Slot 2 is an adapter name/path, not a numerical operand.
                state["adapters"] = [e[:2] + e[3:] for e in m.lora_weights_list]
            emit(name, cls, "state", state)

            def enter(mod, args, kw, name=name, cls=cls):
                counts[name] += 1
                key = f"{name}#{counts[name]}"
                active.append(key)
                operands = {"args": args, "kwargs": kw}
                if "Linear" in cls and isinstance(
                    getattr(mod, "weight", None), torch.Tensor
                ):
                    operands.update(weight=mod.weight, bias=getattr(mod, "bias", None))
                value = emit(key, cls, "input", operands)
                if (
                    peer is not None
                    and "weight" in operands
                    and value == prior.get((key, "input"))
                ):
                    pending[key] = (args, kw)

            def leave(mod, args, output, cls=cls):
                nonlocal first_linear
                key = active.pop()
                value = emit(key, cls, "output", output, True)
                call = pending.pop(key, None)
                old = prior.get((key, "output"))
                if (
                    first_linear is None
                    and call is not None
                    and old is not None
                    and value != old
                ):
                    ref = projection_reference(mod, *call, output, old, peer)
                    if ref is not None:
                        first_linear = dict(module=key, cls=cls, **ref)

            stack.callback(m.register_forward_pre_hook(enter, with_kwargs=True).remove)
            stack.callback(m.register_forward_hook(leave).remove)
        yield
        if active or counts["<dit>"] != 1:
            raise ValueError("expected one complete root forward")
    (folder / "complete.json").write_text(json.dumps(sorted(encoder.unknown)))
    (folder / "projection.json").write_text(json.dumps(first_linear))


def difference(a, b, path=()):
    if a == b:
        return
    if isinstance(a, dict) and isinstance(b, dict) and "sha" in a and "sha" in b:
        yield path, a, b
    elif isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        for k in a:
            yield from difference(a[k], b[k], (*path, k))
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            yield from difference(x, y, (*path, i))
    else:
        yield path, None, None


def numeric(left, right, a, b):
    if a["dtype"] != b["dtype"] or a["shape"] != b["shape"]:
        return None
    p, q = left / a["sha"], right / b["sha"]
    if not p.is_file() or not q.is_file():
        return None
    import math

    dt = getattr(torch, a["dtype"].removeprefix("torch."))
    n = math.prod(a["shape"])
    if not n or not dt.is_floating_point:
        return None
    x, y = (torch.from_file(str(f), size=n, dtype=dt) for f in (p, q))
    count, peak, squared, power = 0, 0.0, 0.0, 0.0
    for u, v in zip(x.split(131072), y.split(131072), strict=True):
        u, v = u.double(), v.double()
        err = v - u
        if not err.isfinite().all():
            return {"finite_delta": False}
        count += err.count_nonzero().item()
        peak = max(peak, err.abs().max().item())
        squared += err.square().sum().item()
        power += u.square().sum().item()
    return dict(
        n=n,
        unequal=count,
        max_abs=peak,
        rmse=math.sqrt(squared / n),
        relative_l2=math.sqrt(squared / power) if power else None,
    )


def compare(left, right):
    unknown = [
        json.loads((folder / "complete.json").read_text()) for folder in (left, right)
    ]
    result = dict(uninspected_types=unknown, events=0, different_states=0)
    inputs = {}
    state_deltas = set()
    with (left / "events.jsonl").open() as old, (right / "events.jsonl").open() as new:
        for s, t in zip(old, new, strict=True):
            *key, a = json.loads(s)
            *other, b = json.loads(t)
            if key != other:
                result["order_divergence"] = [key, other]
                break
            result["events"] += 1
            name, cls, kind = key
            if kind == "input":
                inputs[name] = a == b
            if a == b:
                continue
            if kind == "state":
                result["different_states"] += 1
                state_deltas.add(name)
            first = "first_" + kind
            if first not in result:
                path, x, y = next(difference(a, b))
                result[first] = dict(module=name, cls=cls, field=path, old=x, new=y)
                if kind == "output":
                    path = name.rsplit("#", 1)[0]
                    result[first].update(
                        recorded_inputs_equal=inputs[name],
                        registered_subtree_state_equal=not any(
                            path == "<dit>" or p == path or p.startswith(path + ".")
                            for p in state_deltas
                        ),
                        numeric=numeric(left, right, x, y) if x and y else None,
                    )
            if kind != "state":
                result.setdefault("first_execution_difference", [name, cls, kind])
    return result


def accepted(root):
    anchors = (
        "1605ff9ec16c8c38beb23b24e7724a615fadaddd31bccc1ed50519170b969946",
        "13f592e3fee87654a9cc72cac8d3cf421f9ae1537a11060cd866b8a726fefe2a",
    )
    captures = []
    for arm, expected in zip("AB", anchors, strict=True):
        folder = root / "private" / arm
        rows = [
            json.loads(x) for x in (folder / "trace.jsonl").read_text().splitlines()
        ]
        (pred,) = [
            r["native"]["sha"] for r in rows if r["key"] == "s1.dit0.0.pred.video"
        ]
        if pred != expected:
            raise ValueError(f"{arm}: historical first prediction not reproduced")
        inner = folder / "dit"
        last = json.loads((inner / "events.jsonl").read_text().splitlines()[-1])
        if (
            last[0] != "<dit>#1"
            or last[2] != "output"
            or last[3]["items"][0]["sha"] != pred
        ):
            raise ValueError(f"{arm}: wrong instrumented forward")
        captures.append(
            json.loads((root / "report" / f"driver-{arm}.json").read_text())
        )
    if not all(captures[0][k] == captures[1][k] for k in ("board_sha256", "checkout")):
        raise ValueError("source or physical GPU changed")
    if not all(
        v["match"]
        for v in (
            json.loads((root / "report" / "endpoints.json").read_text())[a]
            for a in "AB"
        )
    ):
        raise ValueError("historical media mismatch")
    report = compare(*(root / "private" / a / "dit" for a in "AB"))
    report["first_measured_equal_operand_projection"] = json.loads(
        (root / "private/B/dit/projection.json").read_text()
    )
    if not ("first_output" in report or "order_divergence" in report):
        raise ValueError("missing inner divergence")
    (root / "report" / "first-dit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    accepted(Path(sys.argv[1]))

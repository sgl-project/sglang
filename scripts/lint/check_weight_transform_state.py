"""Check direct state writes in opted-in weight transforms.

Snapshot readers install registered weights without rerunning the transform.
Declare derived slots in the constructor so the reader can restore them.
This check resolves declarations in the same class, including simple buffer
registration loops. It does not follow inherited declarations or child calls.
"""

import ast
import sys
import tokenize
import warnings
from pathlib import Path

MODELS_ROOT = Path("python/sglang/srt/models")
OPT_IN_BASES = {
    "sglang.srt.model_loader.TwoPhaseWeightLoading",
    "sglang.srt.model_loader.post_load.TwoPhaseWeightLoading",
}
TENSOR_REGISTRATIONS = {
    "torch.nn.Parameter",
    "torch.nn.Buffer",
    "torch.nn.parameter.Parameter",
    "torch.nn.parameter.Buffer",
}


def import_names(module):
    names = {}
    for node in module.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                names[alias.asname or root] = alias.name if alias.asname else root
        elif isinstance(node, ast.ImportFrom) and not node.level:
            for alias in node.names:
                names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return names


def qualified_name(node, imports):
    root, dot, tail = ast.unparse(node).partition(".")
    return imports.get(root, root) + dot + tail


def method_nodes(method):
    pending = list(reversed(method.body))
    while pending:
        node = pending.pop()
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            continue
        yield node
        pending.extend(reversed(list(ast.iter_child_nodes(node))))


def receiver_name(method):
    args = method.args.posonlyargs + method.args.args
    return args[0].arg if args else None


def receiver_field(node, receiver):
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        if node.value.id == receiver:
            return node.attr
    return None


def literal_string(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def registration_name(node, receiver):
    if isinstance(node, ast.Call) and receiver_field(node.func, receiver) in {
        "register_buffer",
        "register_parameter",
    }:
        if node.args:
            return node.args[0]
        return next((kw.value for kw in node.keywords if kw.arg == "name"), None)
    return None


def registered_slots(model, constructor, imports):
    receiver = receiver_name(constructor)
    constants = {
        target.id: node.value
        for node in model.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
        and isinstance(node.value, (ast.Tuple, ast.List))
    }
    slots = set()
    for node in method_nodes(constructor):
        name = literal_string(registration_name(node, receiver))
        if name is not None:
            slots.add(name)
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(
            node.value, ast.Call
        ):
            if qualified_name(node.value.func, imports) in TENSOR_REGISTRATIONS:
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                for target in targets:
                    field = receiver_field(target, receiver)
                    if field is not None:
                        slots.add(field)
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            sequence = constants.get(receiver_field(node.iter, receiver), node.iter)
            if not isinstance(sequence, (ast.Tuple, ast.List)):
                continue
            for statement in node.body:
                if isinstance(statement, ast.Expr):
                    name = registration_name(statement.value, receiver)
                    if isinstance(name, ast.Name) and name.id == node.target.id:
                        slots.update(filter(None, map(literal_string, sequence.elts)))
    return slots


def exported_fields(method):
    receiver = receiver_name(method)
    for node in method_nodes(method):
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict):
            for key, value in zip(node.value.keys, node.value.values):
                field = receiver_field(value, receiver)
                if literal_string(key) is not None and field is not None:
                    yield field


def written_field(node, receiver):
    if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(
        node.ctx, ast.Store
    ):
        if isinstance(node, ast.Attribute):
            return receiver_field(node, receiver)
        if receiver_field(node.value, receiver) == "__dict__":
            return literal_string(node.slice)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "setattr"
    ):
        if (
            len(node.args) == 3
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == receiver
        ):
            return literal_string(node.args[1])
    return literal_string(registration_name(node, receiver))


def check_file(path):
    try:
        with tokenize.open(path) as source:
            module = ast.parse(source.read(), filename=str(path))
    except (OSError, SyntaxError, UnicodeError) as error:
        yield f"{path}: {error}"
        return

    imports = import_names(module)
    for model in module.body:
        if not isinstance(model, ast.ClassDef) or not any(
            qualified_name(base, imports) in OPT_IN_BASES for base in model.bases
        ):
            continue
        methods = {
            node.name: node for node in model.body if isinstance(node, ast.FunctionDef)
        }
        transform = methods.get("transform_weights")
        if transform is None:
            continue

        fields = (
            registered_slots(model, methods["__init__"], imports)
            if "__init__" in methods
            else set()
        )
        if "export_state_attrs" in methods:
            fields.update(exported_fields(methods["export_state_attrs"]))
        receiver = receiver_name(transform)
        for node in method_nodes(transform):
            field = written_field(node, receiver)
            if field is not None and field not in fields:
                yield (
                    f"{path}:{node.lineno}: {model.name}.transform_weights writes "
                    f"undeclared state {field!r}. Register derived weights in __init__ "
                    "or declare metadata in export_state_attrs()."
                )


def main(argv):
    warnings.simplefilter("ignore", SyntaxWarning)
    files = [Path(name) for name in argv] if argv else sorted(MODELS_ROOT.rglob("*.py"))
    errors = [error for path in files for error in check_file(path)]
    for error in errors:
        print(error)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

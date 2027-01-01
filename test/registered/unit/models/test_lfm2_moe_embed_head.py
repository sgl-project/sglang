import ast
from pathlib import Path

import torch
from torch import nn

_METHODS = ("get_embed_and_head", "set_embed_and_head", "get_embed", "set_embed")
_SOURCE = (
    Path(__file__).resolve().parents[4]
    / "python"
    / "sglang"
    / "srt"
    / "models"
    / "lfm2_moe.py"
)


def _load_methods():
    tree = ast.parse(_SOURCE.read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Lfm2MoeForCausalLM"
    )
    namespace = {"torch": torch}
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name in _METHODS:
            exec(compile(ast.Module([node], type_ignores=[]), str(_SOURCE), "exec"), namespace)
    return namespace


def test_lfm2_moe_embed_and_head_can_be_shared():
    methods = _load_methods()
    model = nn.Module()
    model.model = nn.Module()
    model.model.embed_tokens = nn.Embedding(5, 4)
    model.lm_head = nn.Linear(4, 5, bias=False)
    model.config = type("Config", (), {"hidden_size": 4})()

    embed, head = methods["get_embed_and_head"](model)
    assert embed is model.model.embed_tokens.weight
    assert head is model.lm_head.weight

    synced = []
    original_synchronize = torch.cuda.synchronize
    torch.cuda.synchronize = lambda: synced.append(True)
    try:
        new_embed = nn.Parameter(torch.ones(5, 4))
        new_head = nn.Parameter(torch.full((5, 4), 2.0))
        methods["set_embed_and_head"](model, new_embed, new_head)
        assert model.model.embed_tokens.weight is new_embed
        assert model.lm_head.weight is new_head
        assert synced == [True]
    finally:
        torch.cuda.synchronize = original_synchronize

    model.config.target_hidden_size = 8
    kept = model.model.embed_tokens.weight
    methods["set_embed"](model, nn.Parameter(torch.zeros(5, 4)))
    assert model.model.embed_tokens.weight is kept

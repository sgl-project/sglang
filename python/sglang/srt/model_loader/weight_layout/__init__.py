# SPDX-License-Identifier: Apache-2.0
"""Load a checkpoint through a layout that the model file states as data.

A model class opts in with ``weight_layout``. Keys are modules and parameters of the
built model, values say where they come from in the checkpoint::

    weight_layout = ModelLayout(
        when={"model_type": "deepseek_v41"},
        names={"weight_scale_inv": "scale"},
        weights={
            "model.embed_tokens": "embed",
            "model.layers.{layer}": "layers.{layer}",
            "model.layers.{layer}.input_layernorm": "layers.{layer}.attn_norm",
            "model.layers.{layer}.self_attn": "layers.{layer}.attn",
            "model.layers.{layer}.self_attn.wqkv_a": Concat(
                "layers.{layer}.attn.wq_a", "layers.{layer}.attn.wkv"
            ),
        },
        ignore=["mtp.*"],
    )

``{layer}`` stands for every layer of the built model. A string is another name for the
same tensor. ``ByDtype``, ``Concat``, ``Shards``, ``Experts``, ``PackedExperts``, ``Hook``
and ``Init`` are the other sources. **The longest key that matches a parameter or a module
above it decides**, and the rest of the path stays as it is, except for what ``names``
changes. A parameter that no key matches has the same name in the checkpoint. A key ending
in ``?`` may be switched off in the model, and its tensors are then skipped.

A model whose checkpoints come in several formats sets ``weight_layout`` to a function of
the config and the checkpoint's tensor names, which returns the layout to use. It cannot
change the model: a module that only some checkpoints have must follow from the config.

These objects check their own form when the model file is imported, and ``print`` shows
them as a table. ``LoadPlan`` checks them against the built model and the checkpoint's
headers, and its ``describe`` shows where every parameter comes from. Neither can see
swapped inputs that fit each other's place, or rows in another order. A test of every new
layout should compare the loaded bytes with those of ``load_weights``. TP slices, EP
ownership and storage formats stay with the parameters' own loaders. What a model derives,
packs or binds after loading stays with its post-load hooks.

The way from a layout to the weights, one module for each step:

- ``layout``: what a model file states.
- ``sources``, ``experts``: what an entry can be. Each kind makes its own load steps.
- ``steps``: a load step, which is one call of a parameter's own loader, and the checks
  before it.
- ``table``: the layout for one built model. It finds the source of every parameter.
- ``plan``: all steps of one rank, run on the file headers first, then on the weights.

``paths`` has the names that all of them use.
"""

from sglang.srt.model_loader.weight_layout.experts import Experts, PackedExperts
from sglang.srt.model_loader.weight_layout.layout import (
    ModelLayout,
    choose_weight_layout,
    get_weight_layout,
)
from sglang.srt.model_loader.weight_layout.plan import LoadPlan
from sglang.srt.model_loader.weight_layout.sources import (
    ByDtype,
    Concat,
    Hook,
    Init,
    Shards,
    Source,
    weight_hook,
)

__all__ = [
    "ByDtype",
    "Concat",
    "Experts",
    "Hook",
    "Init",
    "LoadPlan",
    "ModelLayout",
    "PackedExperts",
    "Shards",
    "Source",
    "choose_weight_layout",
    "get_weight_layout",
    "weight_hook",
]

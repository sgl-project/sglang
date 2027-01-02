# SPDX-License-Identifier: Apache-2.0
import json

from transformers.utils import cached_file


def load_sentence_transformer_modules(model_path, revision):
    path = cached_file(
        model_path,
        "modules.json",
        revision=revision,
        _raise_exceptions_for_missing_entries=False,
    )
    if path is None:
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sentence_transformer_projection(modules):
    """Return the ordered Dense modules and whether to normalize their output."""
    types = [spec["type"].rsplit(".", 1)[-1] for spec in modules]
    if "Dense" not in types:
        return [], True
    current_modules = {
        "Transformer": "sentence_transformers.base.modules.transformer.Transformer",
        "Pooling": "sentence_transformers.sentence_transformer.modules.pooling.Pooling",
        "Dense": "sentence_transformers.base.modules.dense.Dense",
        "Normalize": "sentence_transformers.sentence_transformer.modules.normalize.Normalize",
    }
    for spec, kind in zip(modules, types):
        if kind not in current_modules or spec["type"] not in (
            f"sentence_transformers.models.{kind}",
            current_modules[kind],
        ):
            raise ValueError(
                f"Unsupported Sentence Transformers module: {spec['type']}"
            )
    normalize = types[-1] == "Normalize"
    stop = len(types) - int(normalize)
    if types[:2] != ["Transformer", "Pooling"] or any(
        kind != "Dense" for kind in types[2:stop]
    ):
        raise ValueError(
            f"Unsupported Sentence Transformers projection layout: {types}"
        )
    return modules[2:stop], normalize

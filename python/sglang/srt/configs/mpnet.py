# SPDX-License-Identifier: Apache-2.0
import json

from transformers.utils import cached_file


def configure_mpnet_embeddings(config, model_path, revision):
    """Resolve the pooling graph and usable positions of the checkpoint."""

    def read(filename, *, optional=False):
        path = cached_file(
            model_path,
            filename,
            revision=revision,
            _raise_exceptions_for_missing_entries=not optional,
        )
        if path is not None:
            with open(path, encoding="utf-8") as f:
                return json.load(f)

    modules = read("modules.json", optional=True)
    pooling, normalize = "MEAN", False
    if modules is not None:
        known = {
            "sentence_transformers.models.Transformer": "Transformer",
            "sentence_transformers.base.modules.transformer.Transformer": "Transformer",
            "sentence_transformers.models.Pooling": "Pooling",
            "sentence_transformers.sentence_transformer.modules.pooling.Pooling": "Pooling",
            "sentence_transformers.models.Normalize": "Normalize",
            "sentence_transformers.sentence_transformer.modules.normalize.Normalize": "Normalize",
        }
        types = [known.get(module["type"]) for module in modules]
        if types not in (
            ["Transformer", "Pooling"],
            ["Transformer", "Pooling", "Normalize"],
        ):
            raise ValueError(f"Unsupported MPNet sentence embedding modules: {modules}")
        pool = read(f"{modules[1]['path']}/config.json")
        modes = pool.get("pooling_mode")
        if modes is None:
            modes = [
                key.removeprefix("pooling_mode_")
                for key, value in pool.items()
                if key.startswith("pooling_mode_") and value
            ] or ["mean"]
        if isinstance(modes, str):
            modes = [modes]
        if modes in (["cls"], ["cls_token"]):
            pooling = "CLS"
        elif modes not in (["mean"], ["mean_tokens"]):
            raise ValueError(f"Unsupported MPNet pooling modes: {modes}")
        normalize = types[-1] == "Normalize"

    config.mpnet_pooling_type = pooling
    config.mpnet_normalize = normalize
    # MPNet reserves positions 0 and 1. Sentence Transformers checkpoints
    # may specify a smaller trained limit in the Transformer module.
    limit = config.max_position_embeddings - 2
    encoder = read("sentence_bert_config.json", optional=True) or {}
    config.max_sequence_length = min(limit, encoder.get("max_seq_length") or limit)

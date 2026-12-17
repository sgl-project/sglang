# SPDX-License-Identifier: Apache-2.0
"""Cookbook model index for short names such as `qwen3.8:fp8`."""

import difflib
import json
import re
from collections import defaultdict
from importlib import resources
from urllib.parse import parse_qsl

import msgspec

QUANTS = frozenset(
    ("bf16", "fp16", "fp8", "fp4", "nvfp4", "mxfp4", "mxfp8", "int4", "int8")
)
LIST_FOOTER = (
    'Launch one with "sglang serve NAME": a series, a checkpoint, '
    'or either with a quantization such as ":fp8".'
)


class Model(msgspec.Struct, frozen=True):
    path: str
    page: str
    quant: str | None
    recipes: list[dict]
    defaults: dict | None = None

    @property
    def name(self) -> str:
        return self.path.split("/", 1)[1]

    @property
    def series(self) -> str:
        return self.page.rsplit("/", 1)[1].replace("_", ".")

    @property
    def label(self) -> str:
        return self.path if self.quant is None else f"{self.path} ({self.quant})"

    @property
    def quants(self) -> set[str]:
        words = _words(self.name)
        tail = words[-1] if words else None
        return {q for q in (self.quant, tail) if q in QUANTS}

    @property
    def rank(self) -> int:
        order = self.defaults["order"] if self.defaults else ()
        return order.index(self.path) if self.path in order else len(order)

    def is_default(self, hardware: tuple[str, ...], gpus: int) -> bool:
        if self.defaults is None:
            return True
        page_default = self.defaults["order"][0]
        if gpus and hardware:
            return any(
                self.defaults.get(f"{gpus}x {hw}", page_default) == self.path
                for hw in hardware
            )
        return page_default == self.path


def load_models() -> list[Model]:
    commands = resources.files("sglang.cli") / "_commands"
    defaults_path = commands / "_defaults.json"
    defaults = json.loads(defaults_path.read_text()) if defaults_path.is_file() else {}
    models = []
    for path in commands.iterdir():
        if not path.name.endswith(".json") or path.name.startswith("_"):
            continue
        recipes = json.loads(path.read_text())
        page, _, selection = recipes[0]["url"].partition("#")
        quant = dict(parse_qsl(selection)).get("quant", "default").split("-")[0]
        models.append(
            Model(
                path=path.name.removesuffix(".json").replace("--", "/"),
                page=page,
                quant=None if quant == "default" else quant,
                recipes=recipes,
                defaults=defaults.get(page),
            )
        )
    return sorted(models, key=lambda m: (m.series.lower(), m.name.lower(), m.path))


def find(name: str, models: list[Model]) -> tuple[list[Model], str | None]:
    key, quant = _split_name(name)
    exact = [m for m in models if quant and m.name.lower() == name.lower()]
    spelled = [m for m in models if _spells(key=key, words=_words(m.name))]
    return exact or spelled, quant


def pick(
    name: str, models: list[Model], hardware: tuple[str, ...], gpus: int
) -> list[Model]:
    key, _ = _split_name(name)
    runnable = [
        m
        for m in models
        if any(r["hw"] in hardware and r["gpus"] == gpus for r in m.recipes)
    ]
    candidates = runnable or models
    return sorted(
        candidates,
        key=lambda m: (
            _squash(m.series) != key,
            not m.is_default(hardware if runnable else (), gpus if runnable else 0),
            m.rank,
        ),
    )


def suggest(name: str, models: list[Model]) -> list[str]:
    series = sorted({m.series.lower() for m in models})
    candidates = {s: s for s in series}
    for s in series:
        candidates.setdefault(s.split("-", 1)[0], s)
    matches = difflib.get_close_matches(name.lower(), sorted(candidates))
    return list(dict.fromkeys(candidates[m] for m in matches))


def list_models(keyword: str | None) -> None:
    key = _squash(keyword or "")
    by_page = defaultdict(list)
    for model in load_models():
        if key in _squash(model.path + model.series):
            by_page[model.page].append(model)
    if not by_page:
        print(f"No Cookbook model matches {keyword}.")
        return
    width = max(len(m.path) for group in by_page.values() for m in group)
    for group in by_page.values():
        print(f"{group[0].series}  {group[0].page}")
        for m in group:
            hardware = " ".join(sorted({r["hw"] for r in m.recipes}))
            print(f"  {m.path:<{width}}  {m.quant or '-':<6}  {hardware}")
    print(LIST_FOOTER)


def _split_name(name: str) -> tuple[str, str | None]:
    words = _words(name)
    quant = words.pop() if len(words) > 1 and words[-1] in QUANTS else None
    return "".join(words), quant


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _words(name: str) -> list[str]:
    return [w for w in map(_squash, re.split(r"[-_:\s]", name)) if w]


def _spells(key: str, words: list[str]) -> bool:
    return not key or any(
        key.startswith(word) and _spells(key=key[len(word) :], words=words[i + 1 :])
        for i, word in enumerate(words)
    )

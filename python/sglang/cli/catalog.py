# SPDX-License-Identifier: Apache-2.0
"""Cookbook model index for short names such as `qwen3.8:fp8`."""

import difflib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from importlib import resources
from urllib.parse import parse_qsl

LIST_FOOTER = (
    'Launch one with "sglang serve NAME": a series, a checkpoint, '
    'or either with a quantization such as ":fp8".'
)


@dataclass(frozen=True)
class Model:
    path: str
    page: str
    variant: str | None
    quant: str | None
    recipes: list[dict]
    defaults: dict | None = None

    @property
    def name(self) -> str:
        return self.path.split("/", 1)[1]

    @property
    def series(self) -> str:
        return self.page.rsplit("/", 1)[1].replace("_", ".")

    def has_recipe(self, hardware: tuple[str, ...], gpus: int) -> bool:
        return any(r["hw"] in hardware and r["gpus"] == gpus for r in self.recipes)

    def effective_quant(self, known_quants: set[str]) -> str | None:
        if self.quant is not None:
            return self.quant
        words = _words(self.name)
        return words[-1] if words and words[-1] in known_quants else None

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
        params = dict(parse_qsl(selection))
        quant = params.get("quant", "default").split("-")[0]
        models.append(
            Model(
                path=path.name.removesuffix(".json").replace("--", "/"),
                page=page,
                variant=params.get("variant"),
                quant=None if quant == "default" else quant,
                recipes=recipes,
                defaults=defaults.get(page),
            )
        )
    return sorted(models, key=lambda m: (m.series.lower(), m.name.lower(), m.path))


def known_quants(models: list[Model]) -> set[str]:
    return {m.quant for m in models if m.quant}


def find(
    name: str, models: list[Model], quants: set[str] | None = None
) -> tuple[list[Model], str | None, str]:
    raw = name.strip()
    quants = known_quants(models) if quants is None else quants
    if ":" in raw:
        if raw.count(":") > 1:
            return [], None, raw
        base_raw, _, tag_raw = raw.partition(":")
        base_raw = base_raw.strip()
        tag_words = _words(tag_raw)
        if not _words(base_raw) or not tag_words:
            return [], None, raw
        if len(tag_words) == 1 and tag_words[0] in quants:
            base_name, quant = base_raw, tag_words[0]
        elif len(tag_words) > 1 and tag_words[-1] in quants:
            base_name = f"{base_raw}-{'-'.join(tag_words[:-1])}"
            quant = tag_words[-1]
        else:
            combined_name = f"{base_raw}-{'-'.join(tag_words)}"
            combined = _match_base(combined_name, models, quants)
            if combined:
                return combined, None, combined_name
            if len(tag_words) == 1:
                base_name, quant = base_raw, tag_words[0]
            else:
                return [], None, raw
        return _match_base(base_name, models, quants), quant, base_name

    words = _words(raw)
    if not words:
        return [], None, raw
    key = "".join(words)
    exact = [m for m in models if "".join(_words(m.name)) == key]
    if exact:
        return _scope_exact(exact, words, models, quants), None, raw
    if len(words) > 1 and words[-1] in quants:
        base_name = re.sub(
            rf"[-_\s]+{re.escape(words[-1])}$", "", raw, flags=re.IGNORECASE
        )
        return _match_base(base_name, models, quants), words[-1], base_name
    return _match_base(raw, models, quants), None, raw


def pick(
    base_name: str, models: list[Model], hardware: tuple[str, ...], gpus: int
) -> list[Model]:
    key = "".join(_words(base_name))
    runnable = [m for m in models if m.has_recipe(hardware, gpus)]
    candidates = runnable or models
    return sorted(
        candidates,
        key=lambda m: (
            "".join(_words(m.series)) != key,
            not m.is_default(hardware if runnable else (), gpus if runnable else 0),
            _rank(m),
        ),
    )


def suggest(name: str, models: list[Model]) -> list[str]:
    query = name.strip().lower()
    if not _words(query):
        return []
    series = sorted({m.series.lower() for m in models})
    candidates = {s: s for s in series}
    for s in series:
        candidates.setdefault(s.split("-", 1)[0], s)
    matches = difflib.get_close_matches(query, sorted(candidates))
    return list(dict.fromkeys(candidates[m] for m in matches))


def list_models(keyword: str | None) -> None:
    key = "".join(_words(keyword or ""))
    if keyword and keyword.strip() and not key:
        print(f"No Cookbook model matches {keyword}.")
        return
    models = load_models()
    by_page = defaultdict(list)
    for model in models:
        if key in "".join(_words(model.path)) or key in "".join(_words(model.series)):
            by_page[model.page].append(model)
    if keyword and not by_page:
        for model in _match_base(keyword, models, known_quants(models)):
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


def _match_base(base_name: str, models: list[Model], quants: set[str]) -> list[Model]:
    words = _words(base_name)
    if not words:
        return []
    key = "".join(words)
    exact = [m for m in models if "".join(_words(m.name)) == key]
    if exact:
        return _scope_exact(exact, words, models, quants)
    if len(words) == 1 and words[0] in quants:
        return []
    return [
        m
        for m in models
        if _spells(key=key, words=_words(m.name))
        or _spells(key=key, words=_words(m.series))
    ]


def _scope_exact(
    exact: list[Model],
    words: list[str],
    models: list[Model],
    quants: set[str],
) -> list[Model]:
    key = "".join(words)
    series_pages = {m.page for m in exact if "".join(_words(m.series)) == key}
    if series_pages:
        return [m for m in models if m.page in series_pages]
    if any(w in quants for w in words):
        return exact
    variants = {(m.page, m.variant) for m in exact}
    return [m for m in models if (m.page, m.variant) in variants]


def _rank(model: Model) -> int:
    order = model.defaults["order"] if model.defaults else ()
    return order.index(model.path) if model.path in order else len(order)


def _words(name: str) -> list[str]:
    words = []
    for part in re.split(r"[-_:\s]+", name.lower()):
        cleaned = re.sub(r"[^a-z0-9.]", "", part).strip(".")
        if cleaned:
            words.append(cleaned)
    return words


def _spells(key: str, words: list[str]) -> bool:
    return not key or any(
        key.startswith(word) and _spells(key=key[len(word) :], words=words[i + 1 :])
        for i, word in enumerate(words)
    )

"""Offline text protocol probe. No AutoModel, custom tokenizer imports or generation."""

import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

SAMPLES = (
    [{"role": "user", "content": "Reply with the word hello."}],
    [{"role": "user", "content": "计算 17 + 25，只给出结果。"}],
    [
        {"role": "user", "content": "Remember the word cedar."},
        {"role": "assistant", "content": "cedar"},
        {"role": "user", "content": "Which word did I ask you to remember?"},
    ],
)


class GenerationBlock(Extension):
    # HF uses these blocks for assistant masks. Text-only probes need just the body.
    tags = {"generation"}

    def parse(self, parser):
        line = next(parser.stream).lineno
        return nodes.Scope(
            parser.parse_statements(("name:endgeneration",), drop_needle=True)
        ).set_lineno(line)


def select_template(files, config):
    embedded = config.get("chat_template")
    if isinstance(embedded, list):
        embedded = {item["name"]: item["template"] for item in embedded}
    if isinstance(embedded, dict):
        embedded = embedded.get("default")
    if "chat_template.jinja" in files:
        text = files["chat_template.jinja"].read_text(encoding="utf-8")
        if embedded and embedded != text:
            raise ValueError(
                "Standalone and embedded templates differ; verify the serving selection"
            )
        return "chat_template.jinja", text
    if isinstance(embedded, str) and embedded:
        return "tokenizer_config.json:chat_template", embedded
    raise ValueError("No unambiguous default text template")


def fail(message):
    raise ValueError(message)


def probe(files):
    config = {}
    for name in ("special_tokens_map.json", "tokenizer_config.json"):
        if name in files:
            config.update(json.loads(files[name].read_bytes()))
    source, template = select_template(files, config)
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols", GenerationBlock],
    )
    env.filters["tojson"] = lambda value, **kw: json.dumps(
        value, **{"ensure_ascii": False, **kw}
    )
    env.globals["raise_exception"] = fail
    render = env.from_string(template).render
    tokenizer = Tokenizer.from_file(str(files["tokenizer.json"]))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    special = {}
    for key, value in config.items():
        if key.endswith("_token"):
            token = value.get("content") if isinstance(value, dict) else value
            if isinstance(token, str):
                special[key] = token
    samples = []
    for i, messages in enumerate(SAMPLES, 1):
        text = render(
            messages=messages, add_generation_prompt=True, tools=[], **special
        )
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if not ids:
            raise ValueError(f"Empty token sequence for P{i}")
        samples.append(
            dict(
                id=f"P{i}",
                messages=messages,
                rendered_prompt=text,
                prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                token_ids=ids,
                token_count=len(ids),
                expected_output=None,
            )
        )
    return dict(
        template_source=source,
        versions={name: version(name) for name in ("tokenizers", "jinja2")},
        special_token_ids={
            name: tokenizer.token_to_id(token) for name, token in special.items()
        },
        samples=samples,
    )


if __name__ == "__main__":
    files = {key: Path(path) for key, path in json.load(sys.stdin).items()}
    print(json.dumps(probe(files)))

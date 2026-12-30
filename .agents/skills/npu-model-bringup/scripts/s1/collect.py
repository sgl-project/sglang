"""Scan a target checkpoint on CPU or import its verified evidence on the coordinator."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

# -I excludes the script directory. Import the trusted bundle, never the checkpoint.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from weights import scan_weights, unique_keys

HERE = Path(__file__).resolve().parent
CONFIGS = ("config.json", "params.json", "configuration.json")
SIDECARS = {
    "generation_config.json",
    "quantize_config.json",
    "quantization_config.json",
    "compression_config.json",
    "quant_model_description.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
}
TOKENIZER = {
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
}
FIELDS = (
    "architectures",
    "model_type",
    "num_hidden_layers",
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "intermediate_size",
    "vocab_size",
    "max_position_embeddings",
    "num_experts",
    "num_local_experts",
    "n_routed_experts",
    "num_experts_per_tok",
    "n_shared_experts",
    "hidden_act",
    "tie_word_embeddings",
    "torch_dtype",
    "dtype",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "tokenizer_class",
    "model_max_length",
    "do_sample",
    "temperature",
    "top_p",
    "quant_method",
    "bits",
    "group_size",
    "model_quant_type",
    "fa_quant_type",
    "indexer_quant_type",
    "rope_theta",
    "rotary_dim",
    "rms_norm_eps",
    "use_qk_norm",
    "use_gemma_norm",
    "scoring_func",
    "swiglu_alpha",
    "swiglu_limit",
    "sliding_window",
    "num_nextn_predict_layers",
    "num_mtp_modules",
    "q_lora_rank",
    "kv_lora_rank",
    "qk_rope_head_dim",
    "qk_nope_head_dim",
    "v_head_dim",
)


def layer_ranges(layers):
    ranges = []
    for layer in sorted(layers):
        if (
            ranges
            and ranges[-1]["last"] + 1 == layer
            and ranges[-1]["weights"] == layers[layer]
        ):
            ranges[-1]["last"] = layer
        else:
            ranges.append(dict(first=layer, last=layer, weights=layers[layer]))
    return ranges


def describe_quantization(description):
    entries, weights = Counter(), Counter()
    layers = defaultdict(lambda: defaultdict(Counter))
    for key, scheme in description.items():
        if "." not in key or not isinstance(scheme, str):
            continue
        entries[scheme] += 1
        if key.endswith(".weight"):
            weights[scheme] += 1
            if match := re.search(r"(?:^|\.)(?:layers|blocks|h)\.(\d+)\.", key):
                layers[key[: match.start()]][int(match[1])][scheme] += 1
    return dict(
        entries=entries,
        weights=weights,
        layer_ranges={k: layer_ranges(v) for k, v in layers.items()},
    )


def describe(path, data):
    fields = {k: data[k] for k in FIELDS if k in data}
    if "auto_map" in data:
        fields["auto_map"] = data["auto_map"]
    for key in ("text_config", "quantization_config", "compression_config"):
        if isinstance(data.get(key), dict):
            fields[key] = describe(path, data[key])
    for key in ("sparse_attention_config", "rope_scaling", "rope_parameters"):
        if isinstance(data.get(key), dict):
            fields[key] = {
                k: v for k, v in data[key].items() if not isinstance(v, (list, dict))
            }
    if path.name == "quant_model_description.json":
        fields.update(describe_quantization(data))
    return fields


def checkpoint_files(root):
    # Hidden hub caches and evaluation outputs are outside the checkpoint contract.
    for path in sorted(root.iterdir()):
        if path.name.startswith("."):
            continue
        if not path.is_symlink() and path.is_dir():
            yield from checkpoint_files(path)
        else:
            yield path


def metadata(root, out):
    files, manifest, facts, issues = {}, {}, {}, {}
    for path in checkpoint_files(root):
        rel = path.relative_to(root).as_posix()
        resolved = path.resolve()
        if not resolved.is_relative_to(root) or (
            path.is_symlink() and not resolved.is_file()
        ):
            issues[rel] = "Skipped external, directory or broken symlink"
            continue
        if not resolved.is_file():
            continue
        item = manifest[rel] = dict(bytes=resolved.stat().st_size)
        if path.suffix == ".safetensors":
            files[rel] = resolved
            continue
        if path.suffix not in {
            ".json",
            ".jinja",
            ".j2",
            ".model",
            ".tiktoken",
            ".txt",
            ".yaml",
            ".yml",
            ".py",
            ".md",
        }:
            continue
        if item["bytes"] > 128 * 1024**2:
            issues[rel] = "Metadata exceeds 128 MiB; inspect separately"
            continue
        files[rel] = resolved
        with resolved.open("rb") as stream:
            item["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.name in CONFIGS or path.name in SIDECARS:
            try:
                data = json.loads(resolved.read_bytes(), object_pairs_hook=unique_keys)
                if not isinstance(data, dict):
                    raise ValueError("Expected a JSON object")
                facts[rel] = describe(path, data)
            except ValueError as exc:
                issues[rel] = str(exc)
    (out / "metadata.json").write_text(
        json.dumps(dict(files=manifest, facts=facts), indent=2), encoding="utf-8"
    )
    return files, facts, issues


def probe_prompts(files, out):
    prefix = "" if "tokenizer.json" in files else "tokenizer-compat/"
    inputs = {
        key: str(files[prefix + key]) for key in TOKENIZER if prefix + key in files
    }
    if "tokenizer.json" not in inputs:
        return dict(
            status="unverified",
            reason="No fast tokenizer. Check the serving encoder; do not execute checkpoint code.",
            candidates=[
                k
                for k in files
                if "/" not in k
                and k.startswith(("tiktoken", "tokenization_", "encoding_"))
            ][:8],
        )
    try:
        probe = subprocess.run(
            [sys.executable, "-I", "-B", str(HERE / "prompts.py")],
            input=json.dumps(inputs),
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return dict(status="unverified", reason="Local tokenizer probe timed out")
    if probe.returncode:
        reason = probe.stderr.strip().splitlines()[-1:] or [
            f"Probe exit {probe.returncode}"
        ]
        return dict(status="unverified", reason=reason[0][:240])
    result = json.loads(probe.stdout)
    result["template_source"] = prefix + result["template_source"]
    result["tokenizer_source"] = prefix + "tokenizer.json"
    (out / "prompts.json").write_text(
        json.dumps(result, ensure_ascii=False), encoding="utf-8"
    )
    brief = dict(
        status="candidate" if prefix else "rendered",
        source=result["template_source"],
        tokens=[s["token_count"] for s in result["samples"]],
    )
    if prefix:
        brief["reason"] = (
            "Compare compatibility tokenizer with the native encoder before use"
        )
    return brief


def evidence_hashes(out: Path, *, prompt_status: str) -> dict[str, str]:
    names = ["metadata.json", "weights.json", "tensors.jsonl"]
    if prompt_status in {"rendered", "candidate"}:
        names.append("prompts.json")
    digests = {}
    for name in names:
        path = out / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or linked S1 evidence: {name}")
        with path.open("rb") as stream:
            digests[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return digests


def collect(root, out):
    files, facts, issues = metadata(root, out)
    weights, errors = scan_weights(files, out)
    issues.update(errors)
    for rel, report in weights["indexes"].items():
        if report["complete"] and report["extra_entries"]:
            issues[rel] = (
                "All indexed keys present; review extra entries and loader precedence in weights.json"
            )
    config = {}
    for key in CONFIGS:
        if facts.get(key):
            config = dict(source=key, **facts[key])
            break
    if not config:
        issues.setdefault(
            "config", "No recognized root config fields; check the model format"
        )
    if not weights["tensors"]:
        issues.setdefault(
            "weights", "No readable safetensors; inspect the actual storage format"
        )
    prompts = probe_prompts(files, out)
    if prompts["status"] != "rendered":
        issues["prompts"] = prompts["reason"]
    quant = facts.get("quant_model_description.json", {})
    status = "invalid" if errors else "partial" if issues else "ok"
    summary = dict(
        status=status,
        config=config,
        other_configs=[k for k in facts if k.endswith("/config.json")],
        tokenizer=facts.get("tokenizer_config.json", {}),
        generation=facts.get("generation_config.json", {}),
        weights=weights,
        quantized_weight_labels=quant.get("weights", {}),
        prompts=prompts,
        issues=issues,
        artifacts=evidence_hashes(out, prompt_status=prompts["status"]),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def save_checkpoint(run: Path, out: Path, result: dict, digest: str) -> None:
    trial = out.parent.name
    state = run / "STATE.md"
    contract = run / "MODEL_CONTRACT.md"
    if state.is_symlink() or contract.is_symlink():
        raise ValueError("Refusing linked run files")
    original = state.read_text(encoding="utf-8")
    if not re.search(r"^- stage: S1 *$", original, re.M):
        raise ValueError("Checkpoint requires an active S1 stage")
    if not re.search(
        r"^- in_flight: (?:none(?: \(E0 complete\))?|unsubmitted|-) *$", original, re.M
    ):
        raise ValueError("Reconcile in-flight jobs before updating S1")
    status = result["status"]
    if status not in {"ok", "partial", "invalid"}:
        raise ValueError("Unknown S1 status")
    evidence = f"trials/{trial}/s1/summary.json status={status} sha256={digest}"
    if evidence in original and (status == "invalid" or contract.is_file()):
        return
    action = (
        "Resolve invalid scan and retry in a fresh trial"
        if status == "invalid"
        else "Review S1 launch requirements for the text baseline in parallel where possible"
    )
    fields = {
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "current_trial": trial,
        "last_evidence": evidence,
        "next_action": action,
    }
    updated = original
    for key, value in fields.items():
        updated, count = re.subn(
            rf"^- {key}:.*$", f"- {key}: {value}", updated, flags=re.M
        )
        if count != 1:
            raise ValueError(f"Expected one {key} field in STATE.md")

    if status != "invalid":
        existing = (
            contract.read_text(encoding="utf-8")
            if contract.exists()
            else "# Model contract\n"
        )
        if evidence not in existing:
            # Only replace the empty pre-scan placeholder; preserve all reviewer decisions.
            if (
                existing.strip()
                == "# Model contract\nStatus: pending S1 collector and source/KB evidence."
            ):
                existing = "# Model contract\n"
            weights = result["weights"]
            facts = {
                k: result[k] for k in ("config", "quantized_weight_labels", "prompts")
            }
            facts["weights"] = {
                k: weights[k] for k in ("shards", "tensors", "indexes", "standalone")
            }
            facts["open_issues"] = len(result["issues"])
            block = json.dumps(facts, separators=(",", ":"))
            if len(block) > 4096:
                block = json.dumps(
                    {
                        "shards": weights["shards"],
                        "tensors": weights["tensors"],
                        "open_issues": len(result["issues"]),
                    }
                )
            draft = (
                f"\n## S1 static evidence: {trial}\n\n{evidence}\n\n"
                "Checkpoint declarations only. Runtime behavior and accuracy are unverified.\n\n"
                f"    {block}\n"
            )
            replace_run_file(contract, existing.rstrip() + "\n" + draft)
    replace_run_file(state, updated)


def replace_run_file(path: Path, text: str) -> None:
    with NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    ) as tmp:
        tmp.write(text)
    os.replace(tmp.name, path)


def import_evidence(*, run: Path, out: Path, expected: str) -> dict:
    summary = out / "summary.json"
    if summary.is_symlink() or not summary.is_file():
        raise ValueError("Missing or linked S1 summary")
    data = summary.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("S1 summary hash mismatch")
    result = json.loads(data, object_pairs_hook=unique_keys)
    artifacts = evidence_hashes(out, prompt_status=result["prompts"]["status"])
    if result["artifacts"] != artifacts:
        raise ValueError("S1 evidence hash mismatch")
    save_checkpoint(run, out, result, expected)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--weights", type=Path, help="Scan the target checkpoint on CPU")
    mode.add_argument(
        "--run", type=Path, help="Import evidence into the coordinator run"
    )
    parser.add_argument("--out", type=Path, required=True, help="S1 evidence directory")
    parser.add_argument(
        "--resume-summary-sha256", help="Original scan digest, required with --run"
    )
    args = parser.parse_args()
    out = args.out.resolve()
    digest = args.resume_summary_sha256
    if args.out.is_symlink():
        parser.error("Refusing linked S1 directory")
    if (args.run is None) != (digest is None):
        parser.error("Use --run and --resume-summary-sha256 together")
    os.umask(0o077)
    try:
        if args.run is not None:
            run = args.run.resolve()
            trial = args.out.parent.name
            if out != run / "trials" / trial / "s1" or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_.-]*", trial
            ):
                parser.error("Require <run>/trials/<trial>/s1 on the coordinator")
            result = import_evidence(run=run, out=out, expected=digest)
        else:
            root = args.weights.resolve()
            if not root.is_dir() or out.is_relative_to(root):
                parser.error(
                    "Require a checkpoint directory and an output path outside it"
                )
            out.mkdir(parents=True, exist_ok=False)
            result = collect(root, out)
            digest = hashlib.sha256((out / "summary.json").read_bytes()).hexdigest()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"S1 collection failed: {exc}")
    weights = result["weights"]
    receipt = dict(
        status=result["status"],
        summary=str(out / "summary.json"),
        summary_sha256=digest,
        shards=weights["shards"],
        tensors=weights["tensors"],
        prompts=result["prompts"]["status"],
        issues=len(result["issues"]),
    )
    print(json.dumps(receipt))
    return int(result["status"] == "invalid")


if __name__ == "__main__":
    sys.exit(main())

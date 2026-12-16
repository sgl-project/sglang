"""Prepare a local-vocabulary MiniMax-M3.1-Flash DSpark draft for a QuaRot target.

Run on CPU with torch and safetensors. Pass the original model root (including
its dspark/ subdirectory), the matching ModelSlim target and a new output path.
The draft uses its own embedding and LM head and accepts rotated target states.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PREFIX = "language_model.model.dspark."


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def member(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Invalid checkpoint member {relative!r} in {root}")
    return path


def tensor(folder, inventory, name):
    path = member(folder, inventory[name])
    with safe_open(path, framework="pt", device="cpu") as handle:
        return handle.get_tensor(name)


def bf16_rows(weight, scales):
    n, k = weight.shape
    if k % 32 or scales.shape != (n, k // 32) or scales.dtype != torch.uint8:
        raise ValueError("Expected one E8M0 scale per 32 MXFP8 elements")
    if scales.max().item() == 255:
        raise ValueError("Reserved E8M0 exponent in draft")
    values = weight.float().view(n, k // 32, 32)
    result = (values * torch.exp2(scales.float() - 127).unsqueeze(-1)).view(n, k)
    result = result.bfloat16()
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite dequantized draft tensor")
    return result


def load_draft(draft):
    inventory = read_json(draft / "model.safetensors.index.json")["weight_map"]
    weights = {}
    converted = 0
    for name in inventory:
        if name.endswith(".weight_scale_inv"):
            continue
        value = tensor(draft, inventory, name)
        if value.dtype == torch.float8_e4m3fn:
            value = bf16_rows(value, tensor(draft, inventory, name + "_scale_inv"))
            converted += 1
        elif value.dtype != torch.bfloat16:
            raise ValueError(f"Unexpected dtype for {name}: {value.dtype}")
        weights[name] = value
    print(
        f"Converted {converted} MXFP8 tensors. Kept {len(weights) - converted} BF16 tensors."
    )
    if converted != 35 or len(weights) != 62:
        raise ValueError("Unexpected MiniMax-M3.1-Flash draft layout")
    return weights


def fold_fc(fc, rotation):
    """For x_rot = x @ Q, x_rot @ (F @ Q).T recovers x @ F.T per tap."""
    width = rotation.shape[0]
    if fc.shape != (width, width * 5):
        raise ValueError("Expected five equally sized target hidden-state taps")
    folded = torch.empty_like(fc)
    for block in range(5):
        cols = slice(block * width, (block + 1) * width)
        folded[:, cols] = (fc[:, cols].float() @ rotation).to(fc.dtype)
    if not torch.isfinite(folded).all():
        raise ValueError("Non-finite folded draft FC weights")
    return folded


def check_tables(original, target, q):
    orig = read_json(original / "model.safetensors.index.json")["weight_map"]
    quant = read_json(target / "quant_model_weights.safetensors.index.json")[
        "weight_map"
    ]
    gamma = tensor(original, orig, "language_model.model.norm.weight").float() + 1
    result = {}
    for short, name in (
        ("embed_tokens", "language_model.model.embed_tokens.weight"),
        ("lm_head", "language_model.lm_head.weight"),
    ):
        u = tensor(original, orig, name)
        v = tensor(target, quant, name)
        if u.dtype != torch.bfloat16 or u.shape != v.shape or u.shape[1] != q.shape[0]:
            raise ValueError(f"Vocabulary or dtype mismatch for {name}")
        rows = torch.linspace(0, u.shape[0] - 1, 32).long()
        x = u[rows].float()
        if short == "lm_head":
            x = x * gamma
        y = v[rows].float()
        relative_error = float((x @ q - y).norm() / y.norm())
        print(f"{short} rotation check: relative L2 {relative_error:.6f}")
        if not relative_error < 0.02:
            raise ValueError(
                f"The target does not match this rotation and original {name}"
            )
        result[short] = u
    return result


@torch.inference_mode()
def prepare(original, target, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    draft = original / "dspark"
    cfg = read_json(draft / "config.json")
    if cfg["architectures"] != ["DSparkMiniMaxDraftModel"]:
        raise ValueError("Expected DSparkMiniMaxDraftModel")
    meta = read_json(target / "quant_model_description.json")
    qfile = meta["optional"]["quarot"]["rotation_map"]["global_rotation"]
    q = tensor(target, {"global_rotation": qfile}, "global_rotation").float()
    width = cfg["text_config"]["hidden_size"]
    if q.shape != (width, width):
        raise ValueError(f"Bad rotation shape {q.shape}")
    orth = (q.T @ q - torch.eye(width)).abs().max().item()
    print(f"Maximum orthogonality error {orth:.8g}")
    if not orth < 1e-4:
        raise ValueError("Rotation does not satisfy Q.T @ Q = I")
    tables = check_tables(original, target, q)
    weights = load_draft(draft)
    weights[PREFIX + "fc.weight"] = fold_fc(weights[PREFIX + "fc.weight"], q)
    for part in (cfg, cfg["text_config"]):
        part.pop("quantization_config", None)
        part["dspark_use_local_vocab"] = True
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "draft"
        stage.mkdir()
        for short, table in tables.items():
            save_file(
                {PREFIX + short + ".weight": table},
                str(stage / (short + ".safetensors")),
                metadata={"format": "pt"},
            )
        save_file(
            weights, str(stage / "projections.safetensors"), metadata={"format": "pt"}
        )
        for filename in (
            "chat_template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.json",
            "merges.txt",
        ):
            if (draft / filename).is_file():
                shutil.copyfile(draft / filename, stage / filename)
        (stage / "config.json").write_text(
            json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
        )
        stage.rename(output)
    print(f"Prepared {output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    prepare(args.original, args.target, args.output)

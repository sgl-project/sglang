"""transformers reference for HunyuanOCR, under both XD-RoPE layouts.

Layout "hf5" is what transformers 5.13+ ships: the 128 rotary dims are cut into
4 chunks of 32, one per axis. Layout "orig" is the first Tencent release and the
vLLM native model: 8 chunks of 16, axes repeating. They agree on text tokens and
differ on image tokens, so the weights can only have been trained with one.

For every case and layout this writes the greedy output and the teacher-forced
NLL of fixed target strings. The layout the weights expect gives the lower NLL.
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from PIL import Image
from transformers import AutoProcessor, HunYuanVLForConditionalGeneration, LogitsProcessor
from transformers.models.hunyuan_vl import modeling_hunyuan_vl as hf_modeling

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import score_case  # noqa: E402

LAYOUTS = ("hf5", "orig")
PENALTY = 1.08
_STOCK_RECOMPOSE = hf_modeling.HunYuanVLRotaryEmbedding.recomposition_frequencies


def _recompose(layout):
    def recomposition_frequencies(self, freq):
        freq = torch.cat((freq, freq), dim=-1)
        axes = len(self.mrope_section)
        if layout == "hf5":
            sizes = [2 * section for section in self.mrope_section]
        else:
            sizes = list(self.mrope_section) * 2
        chunks = freq.split(sizes, dim=-1)
        return torch.cat([chunk[i % axes] for i, chunk in enumerate(chunks)], dim=-1)

    return recomposition_frequencies


def set_layout(layout):
    hf_modeling.HunYuanVLRotaryEmbedding.recomposition_frequencies = _recompose(layout)


def check_layout_patch(model):
    """The "hf5" patch must reproduce the installed transformers exactly."""
    rope = model.model.language_model.rotary_emb
    axes = len(rope.mrope_section)
    freq = torch.randn(axes, 1, 7, sum(rope.mrope_section))
    stock = _STOCK_RECOMPOSE(rope, freq)
    same_hf5 = torch.equal(_recompose("hf5")(rope, freq), stock)
    same_orig = torch.equal(_recompose("orig")(rope, freq), stock)
    return {"hf5_equals_installed": same_hf5, "orig_equals_installed": same_orig}


class OutputOnlyRepetitionPenalty(LogitsProcessor):
    """sglang's rule: only generated tokens are penalized, not the prompt."""

    def __init__(self, penalty, prompt_len):
        self.penalty = penalty
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores):
        generated = input_ids[:, self.prompt_len :]
        if generated.shape[1] == 0:
            return scores
        picked = torch.gather(scores, 1, generated)
        picked = torch.where(picked < 0, picked * self.penalty, picked / self.penalty)
        return scores.scatter(1, generated, picked)


class Reference:
    def __init__(self, model_path, device, dtype):
        self.device = device
        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = (
            HunYuanVLForConditionalGeneration.from_pretrained(model_path, dtype=dtype)
            .to(device)
            .eval()
        )
        self.tokenizer = self.processor.tokenizer

    def inputs(self, case, image_dir):
        images = [Image.open(image_dir / name).convert("RGB") for name in case["images"]]
        content = [{"type": "image"} for _ in images]
        content.append({"type": "text", "text": case["prompt"]})
        messages = [{"role": "system", "content": ""}, {"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False)
        batch = self.processor(text=[text], images=images or None, return_tensors="pt")
        batch = {key: value.to(self.device) for key, value in batch.items()}
        if "pixel_values" in batch:
            batch["pixel_values"] = batch["pixel_values"].to(self.dtype)
        return batch

    @torch.inference_mode()
    def generate(self, batch, max_new_tokens, penalty_mode, max_time):
        prompt_len = batch["input_ids"].shape[1]
        kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, max_time=max_time)
        if penalty_mode == "official":
            kwargs["repetition_penalty"] = PENALTY
        else:
            kwargs["repetition_penalty"] = 1.0
        if penalty_mode == "output_only":
            kwargs["logits_processor"] = [OutputOnlyRepetitionPenalty(PENALTY, prompt_len)]
        start = time.time()
        out = self.model.generate(**batch, **kwargs)
        seconds = time.time() - start
        ids = out[0, prompt_len:].tolist()
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        if ids and ids[-1] in eos:
            finish = "stop"
        elif len(ids) >= max_new_tokens:
            finish = "length"
        else:
            finish = "time"
        return {
            "text": self.tokenizer.decode(ids, skip_special_tokens=True),
            "ids": ids,
            "prompt_tokens": prompt_len,
            "completion_tokens": len(ids),
            "seconds": round(seconds, 2),
            "finish": finish,
        }

    @torch.inference_mode()
    def nll(self, batch, target):
        """Mean and total NLL of `target` as the answer, teacher forced."""
        target_ids = self.tokenizer(target, add_special_tokens=False)["input_ids"]
        if not target_ids:
            return None
        target_ids = torch.tensor(target_ids, device=self.device)
        prompt_len = batch["input_ids"].shape[1]
        full = dict(batch)
        full["input_ids"] = torch.cat([batch["input_ids"], target_ids[None]], dim=1)
        pad = torch.zeros_like(target_ids)[None]
        full["attention_mask"] = torch.cat([batch["attention_mask"], pad + 1], dim=1)
        if "mm_token_type_ids" in batch:
            full["mm_token_type_ids"] = torch.cat([batch["mm_token_type_ids"], pad], dim=1)
        logits = self.model(**full).logits[0, prompt_len - 1 : -1].float()
        losses = F.cross_entropy(logits, target_ids, reduction="none")
        return {
            "tokens": len(target_ids),
            "mean": round(losses.mean().item(), 5),
            "sum": round(losses.sum().item(), 3),
            "top1": round((logits.argmax(-1) == target_ids).float().mean().item(), 4),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--layouts", default="hf5,orig")
    parser.add_argument("--penalty-modes", default="none,official,output_only")
    parser.add_argument("--cases", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--max-time", type=float, default=150.0)
    parser.add_argument("--max-tokens-cap", type=int, default=0)
    args = parser.parse_args()

    out_path = Path(args.out)
    image_dir = Path(args.images)
    cases = json.loads((image_dir / "manifest.json").read_text())["cases"]
    if args.cases:
        cases = [case for case in cases if case["name"] in args.cases.split(",")]
    layouts = [name for name in args.layouts.split(",") if name in LAYOUTS]
    modes = args.penalty_modes.split(",")
    result = {
        "tag": args.tag,
        "model": args.model,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "dtype": args.dtype,
        "runs": {},
        "nll": {},
        "errors": [],
    }

    def save():
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1))

    try:
        ref = Reference(args.model, args.device, getattr(torch, args.dtype))
    except Exception:
        result["errors"].append({"where": "load", "trace": traceback.format_exc()})
        save()
        print(f"[{args.tag}] load failed:\n{result['errors'][-1]['trace']}")
        return 1
    result["layout_patch"] = check_layout_patch(ref.model)
    result["eos_token_id"] = ref.model.generation_config.eos_token_id
    print(f"[{args.tag}] loaded; layout patch check {result['layout_patch']}")
    save()

    batches = {}
    for case in cases:
        try:
            batches[case["name"]] = ref.inputs(case, image_dir)
        except Exception:
            result["errors"].append(
                {"where": f"inputs/{case['name']}", "trace": traceback.format_exc()}
            )
    cases = [case for case in cases if case["name"] in batches]

    def run_pass(layout, mode):
        key = f"{layout}/{mode}"
        set_layout(layout)
        result["runs"][key] = {}
        for case in cases:
            limit = case["max_tokens"]
            if args.max_tokens_cap:
                limit = min(limit, args.max_tokens_cap)
            try:
                record = ref.generate(batches[case["name"]], limit, mode, args.max_time)
            except Exception:
                result["errors"].append(
                    {"where": f"{key}/{case['name']}", "trace": traceback.format_exc()}
                )
                continue
            record["scores"] = score_case(case, record["text"])
            result["runs"][key][case["name"]] = record
            print(
                f"[{args.tag}] {key:18s} {case['name']:15s} "
                f"{record['completion_tokens']:5d} tok {record['seconds']:6.1f}s "
                f"{record['finish']:6s} cer={record['scores']['cer']} "
                f"recall={record['scores']['line_recall']}",
                flush=True,
            )
        save()

    for layout in layouts:
        run_pass(layout, "none")

    for layout in layouts:
        set_layout(layout)
        result["nll"][layout] = {}
        for case in cases:
            targets = {"gt": case["gt_text"]}
            for other in layouts:
                record = result["runs"].get(f"{other}/none", {}).get(case["name"])
                if record:
                    targets[f"out_{other}"] = record["text"]
            try:
                result["nll"][layout][case["name"]] = {
                    name: ref.nll(batches[case["name"]], target)
                    for name, target in targets.items()
                    if target
                }
            except Exception:
                result["errors"].append(
                    {"where": f"nll/{layout}/{case['name']}", "trace": traceback.format_exc()}
                )
        save()
    for case in cases:
        row = []
        for layout in layouts:
            entry = result["nll"].get(layout, {}).get(case["name"], {}).get("gt")
            row.append(f"{layout}={entry['mean'] if entry else None}")
        print(f"[{args.tag}] nll(gt) {case['name']:15s} {' '.join(row)}", flush=True)

    for mode in modes:
        if mode == "none":
            continue
        for layout in layouts:
            run_pass(layout, mode)

    set_layout("hf5")
    save()
    print(f"[{args.tag}] done, {len(result['errors'])} error(s), wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

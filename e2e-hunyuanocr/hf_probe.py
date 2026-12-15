"""Per-step tokens and top candidates of greedy decoding in transformers.

For the cases where sglang with repetition_penalty parted from transformers in
session 1: the first step where the two token streams differ, with the top
candidates on both sides, tells a near tie from a different penalty rule.
"""

import argparse
import json
import sys
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hf_ref import (  # noqa: E402
    PENALTY,
    OutputOnlyRepetitionPenalty,
    Reference,
    set_layout,
)

TOP = 5


def top_of(scores, tokenizer):
    logprobs = torch.log_softmax(scores.float(), dim=-1)
    values, ids = logprobs.topk(TOP)
    return [
        [int(i), tokenizer.decode([int(i)]), round(float(v), 4)]
        for v, i in zip(values, ids)
    ]


@torch.inference_mode()
def trace(ref, batch, max_new_tokens, mode):
    prompt_len = batch["input_ids"].shape[1]
    kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        output_scores=True,
        output_logits=True,
        return_dict_in_generate=True,
        repetition_penalty=PENALTY if mode == "official" else 1.0,
    )
    if mode == "output_only":
        kwargs["logits_processor"] = [OutputOnlyRepetitionPenalty(PENALTY, prompt_len)]
    out = ref.model.generate(**batch, **kwargs)
    ids = out.sequences[0, prompt_len:].tolist()
    steps = []
    for i, token_id in enumerate(ids):
        steps.append(
            {
                "id": token_id,
                "token": ref.tokenizer.decode([token_id]),
                # Before and after the logits processors of this mode.
                "raw_top": top_of(out.logits[i][0], ref.tokenizer),
                "top": top_of(out.scores[i][0], ref.tokenizer),
            }
        )
    return {
        "text": ref.tokenizer.decode(ids, skip_special_tokens=True),
        "prompt_tokens": prompt_len,
        "prompt_ids": batch["input_ids"][0].tolist() if prompt_len <= 64 else None,
        "steps": steps,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cases", default="text_only,dense_page,scattered_spot")
    parser.add_argument("--modes", default="none,output_only,official")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()

    image_dir = Path(args.images)
    wanted = args.cases.split(",")
    cases = json.loads((image_dir / "manifest.json").read_text())["cases"]
    cases = [case for case in cases if case["name"] in wanted]
    result = {"model": args.model, "traces": {}, "errors": []}
    set_layout("hf5")
    ref = Reference(args.model, args.device, getattr(torch, args.dtype))
    for case in cases:
        try:
            batch = ref.inputs(case, image_dir)
            for mode in args.modes.split(","):
                record = trace(ref, batch, case["max_tokens"], mode)
                result["traces"][f"{case['name']}/{mode}"] = record
                print(
                    f"[probe] {case['name']:15s} {mode:12s} {len(record['steps']):5d} tok "
                    f"{json.dumps(record['text'][:80], ensure_ascii=False)}",
                    flush=True,
                )
        except Exception:
            result["errors"].append(
                {"where": case["name"], "trace": traceback.format_exc()}
            )
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"[probe] done, {len(result['errors'])} error(s), wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

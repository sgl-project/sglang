"""Run the public Sigma checkpoint on one visible GPU using the AIPerf HF backend."""

import argparse
import io
import json
from pathlib import Path

from hf_reference import HuggingFace, hf_generate, tokenizer_and_stops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("prompts", nargs="+", help="One user message per request")
    args = parser.parse_args()
    if len(args.prompts) > 8 or not 1 <= args.max_new_tokens <= 2016:
        parser.error("Use one to eight prompts and a valid generation cap")
    tokenizer, eos = tokenizer_and_stops(args.model)
    rows = []
    for i, prompt in enumerate(args.prompts):
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )
        if not ids or len(ids) + args.max_new_tokens + 2 > 2048:
            parser.error("Prompt and generation cap must fit context 2048")
        rows.append(
            {
                "rid": f"hf-{i}",
                "input_ids": ids,
                "sampling_params": {
                    "max_new_tokens": args.max_new_tokens,
                    "sampling_seed": args.seed + i,
                    "ignore_eos": False,
                    "stop_token_ids": sorted(eos),
                },
            }
        )
    result = hf_generate(HuggingFace(args.model), rows, io.StringIO())
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

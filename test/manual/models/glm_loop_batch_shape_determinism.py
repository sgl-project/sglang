"""Is a greedy token difference batch-shape nondeterminism or a config bug?

Sends the same prompt repeatedly on ONE server, alone and inside a batch, and
reports how many distinct greedy continuations come back. A server that
answers one prompt two different ways cannot be used as a bitwise reference
for another serving configuration.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import requests


def client():
    session = requests.Session()
    session.trust_env = False
    return session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:31000")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    prompts = [
        "Question: 1 + 1 = ?\nAnswer: 2\nQuestion: 7 + 8 = ?\nAnswer:",
        "中国的首都是",
    ]

    def payload(text):
        return dict(
            text=text,
            sampling_params=dict(temperature=0, max_new_tokens=24),
            return_logprob=True,
            top_logprobs_num=5,
        )

    report = []
    with client() as session:

        def send(text):
            response = session.post(base + "/generate", json=payload(text), timeout=240)
            response.raise_for_status()
            return response.json()

        def flush():
            session.post(base + "/flush_cache", timeout=30).raise_for_status()

        for index, text in enumerate(prompts):
            observed = Counter()
            for _ in range(args.repeats):
                flush()
                observed[tuple(send(text)["output_ids"])] += 1
            alone = len(observed)
            for _ in range(args.repeats):
                flush()
                with ThreadPoolExecutor(max_workers=args.batch) as pool:
                    for result in pool.map(send, [text] * args.batch):
                        observed[tuple(result["output_ids"])] += 1
            entry = dict(
                prompt=text,
                distinct_alone=alone,
                distinct_total=len(observed),
                counts=[
                    dict(output_ids=list(ids), seen=count)
                    for ids, count in observed.most_common()
                ],
            )
            # The first position where the variants disagree.
            variants = list(observed)
            if len(variants) > 1:
                entry["first_divergent_position"] = next(
                    position
                    for position, tokens in enumerate(zip(*variants))
                    if len(set(tokens)) > 1
                )
            report.append(entry)
            print(
                f"prompt {index}: distinct alone={alone} "
                f"distinct total={len(observed)} "
                f"first_divergent_position={entry.get('first_divergent_position')}",
                flush=True,
            )

    with open(args.output, "w") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

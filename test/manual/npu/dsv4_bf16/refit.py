"""Start a private Engine and verify a trainer update, cache flush and restore."""

import random
import sys
from pathlib import Path

from check_checkpoint import canonical_name
from safetensors import safe_open
from smoke import OUTPUT_TOKENS, check_output, compare


def read_tensor(root, target):
    for shard in sorted(root.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as f:
            for key in f.keys():  # noqa: SIM118 - safe_open is not iterable
                name = canonical_name(key).replace(".topk.tid2eid", ".gate.tid2eid")
                if name == target:
                    return key, f.get_tensor(key)
    raise ValueError(f"Missing {target}")


def refit_cases(root, last_token):
    # The third hash layer routes the last prompt token deterministically.
    # Select a live expert so the first output logprob exercises its down projection.
    _, mapping = read_tensor(root, "layers.2.ffn.gate.tid2eid")
    expert = mapping[last_token, 0].item()
    for target in (
        "layers.2.attn.wkv.weight",
        "layers.2.attn.attn_sink",
        f"layers.2.ffn.experts.{expert}.w2.weight",
    ):
        name, original = read_tensor(root, target)
        # Suppress attention with a large positive sink. Zero may already
        # be the learned value on some heads.
        replacement = original.new_full(
            original.shape, 100 if target.endswith("attn_sink") else 0
        )
        yield name, original, replacement


def update(engine, name, tensor):
    def require_success(result):
        success, message = result
        if not success:
            raise RuntimeError(message)

    require_success(engine.begin_weight_update())
    try:
        require_success(
            engine.update_weights_from_tensor([(name, tensor)], flush_cache=True)
        )
    finally:
        require_success(engine.end_weight_update())


def check(engine, root, dp_size=1):
    # One request per rank fits the 128-token prefill graph. Each prompt
    # ends in the same token so the chosen hash expert runs on every rank.
    rng = random.Random(950)
    prompts = [
        rng.choices(range(1024, 50000), k=128 if dp_size > 1 else 129)
        for _ in range(dp_size)
    ]
    for prompt in prompts:
        prompt[-1] = prompts[0][-1]

    def sample():
        out = engine.generate(
            input_ids=prompts if dp_size > 1 else prompts[0],
            sampling_params={
                "temperature": 0,
                "max_new_tokens": OUTPUT_TOKENS,
                "ignore_eos": True,
            },
            return_logprob=True,
            logprob_start_len=-1,
        )
        results = out if dp_size > 1 else [out]
        return {
            f"refit[{i}]": check_output(f"refit[{i}]", prompt, result)
            for i, (prompt, result) in enumerate(zip(prompts, results, strict=True))
        }

    before = sample()
    for name, original, replacement in refit_cases(root, prompts[0][-1]):
        try:
            update(engine, name, replacement)
            changed = sample()
        finally:
            update(engine, name, original)
        compare(sample(), before, atol=0.01)
        for label in before:
            if changed[label] == before[label]:
                raise ValueError(
                    f"Updating {name} did not change any token or log probability for {label}"
                )
        print(f"PASS BF16 refit and restore of {name}")


if __name__ == "__main__":
    import os

    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args

    load_plugins()
    args = prepare_server_args(sys.argv[1:])
    dp_size = resolving_view(args).attn_dp_size or 1
    engine = Engine(server_args=args)
    try:
        check(engine, Path(os.environ["MODEL_PATH"]), dp_size)
    finally:
        engine.shutdown()

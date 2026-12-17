"""Official Hugging Face Sigma checkpoint loader for AIPerf."""

import json
from unittest.mock import patch

SAMPLER = {
    "steps": 32,
    "block_length": 32,
    "sampler": "ddim",
    "time_schedule": "edm_sigma",
    "guidance_scale": 3.0,
    "score_temp": 0.3,
    "last_step_sampling": "argmax",
}


class HuggingFace:
    def __init__(self, model_path):
        import torch
        from safetensors import safe_open
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        self.torch = torch
        if torch.cuda.device_count() != 1:
            raise ValueError("Expected one visible GPU")
        opts = {"trust_remote_code": True, "local_files_only": True}
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, **opts)
        cfg = AutoConfig.from_pretrained(model_path, **opts)
        cfg.schedule_parameterization = "projected_bernstein"
        cfg.schedule_degree = 32
        model, diagnostics = AutoModel.from_pretrained(
            model_path,
            config=cfg,
            dtype=torch.bfloat16,
            output_loading_info=True,
            **opts,
        )
        bad = {key: list(value) for key, value in diagnostics.items() if value}
        if bad:
            raise ValueError(f"Checkpoint loading diagnostics: {bad}")
        names = ("noise_schedule.increment_values", "gamma_bounds.endpoint_values")
        index = json.loads((model_path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        for name in names:
            with safe_open(
                model_path / index[name], framework="pt", device="cpu"
            ) as shard:
                expected = shard.get_tensor(name)
            parameter = model.get_parameter(name)
            if not torch.equal(parameter.detach(), expected.to(parameter.dtype)):
                raise ValueError(f"Invalid schedule tensor: {name}")
            # Keep the checkpoint schedule precision, independent of backbone dtype.
            parameter.data = expected
        model.encoder.rotary_emb = type(model.encoder.rotary_emb)(cfg)
        if not torch.isfinite(model.encoder.rotary_emb.inv_freq).all():
            raise ValueError("Nonfinite derived RoPE frequencies")
        self.model = model.to("cuda").eval()
        self.info = {
            "loading": "strict",
            "schedule": cfg.schedule_parameterization,
            "attention": "PyTorch scaled_dot_product_attention (automatic kernel dispatch)",
            "cache": "Official request-local clean KV cache; left padding with validity mask",
            "rng": "One independent CUDA generator per row; seed matched, stream differs from native block-derived RNG",
            "model_dtype": str(model.encoder.layers[0].self_attn.q_proj.weight.dtype)
            if hasattr(model.encoder.layers[0], "self_attn")
            else str(model.dtype),
        }


def hf_generate(hf, rows, witness, *, on_commit=None, steps=8, sampler="ddim"):
    torch, model = hf.torch, hf.model
    first = rows[0]["sampling_params"]
    cap = first["max_new_tokens"]
    natural = not first["ignore_eos"]
    if any(
        row["sampling_params"]["max_new_tokens"] != cap
        or row["sampling_params"]["ignore_eos"] != first["ignore_eos"]
        or row["sampling_params"].get("stop_token_ids") != first.get("stop_token_ids")
        for row in rows
    ):
        raise ValueError("Incompatible HF cohort generation settings")
    lengths = [len(row["input_ids"]) for row in rows]
    if not natural and len(set(lengths)) != 1:
        raise ValueError("Fixed workload requires equal prompt lengths")
    width = max(lengths)
    ids = torch.tensor(
        [
            [0] * (width - length) + row["input_ids"]
            for row, length in zip(rows, lengths, strict=True)
        ],
        device="cuda",
    )
    mask = (
        torch.arange(width, device="cuda")[None, :]
        >= torch.tensor([width - length for length in lengths], device="cuda")[:, None]
    )
    eos = set(first.get("stop_token_ids", [])) if natural else set()
    finished = [False] * len(rows)
    blocks, block_events = [], []
    encode = model._encode_clean

    class AllFinished(Exception):
        pass

    def commit(tokens, start, *args, **kwargs):
        if start and natural:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            block_events.append(event)
            # W8's existing EOS detection materializes each output block.
            block = tokens.tolist()
            if on_commit is not None:
                on_commit(len(blocks) + 1)
            blocks.append(block)
            for index, row in enumerate(block):
                finished[index] |= any(token in eos for token in row)
            if all(finished):
                raise AllFinished
        return encode(tokens, start, *args, **kwargs)

    generators = [
        torch.Generator(device="cuda").manual_seed(
            r["sampling_params"]["sampling_seed"]
        )
        for r in rows
    ]
    randn = torch.randn
    shapes = []
    draws = 0
    draws_per_block = steps + 1 if sampler == "ddpm" else 1
    generation_start = None

    def noise(*shape, **kwargs):
        nonlocal draws, generation_start
        # The pinned HF DDPM transition passes z.shape as a single argument.
        dimensions = (
            tuple(shape[0])
            if len(shape) == 1 and isinstance(shape[0], (tuple, list))
            else shape
        )
        if dimensions == (len(rows), 32, model.config.embed_dim):
            if natural and draws == 0:
                generation_start = torch.cuda.Event(enable_timing=True)
                generation_start.record()
            draws += 1
            kwargs.pop("generator", None)
            return torch.cat(
                [randn(1, *dimensions[1:], generator=g, **kwargs) for g in generators]
            )
        return randn(*shape, **kwargs)

    hook = model.encoder.register_forward_pre_hook(
        lambda _, args: shapes.append(args[0].shape[0])
    )
    try:
        with (
            patch.object(torch, "randn", noise),
            patch.object(model, "_encode_clean", commit),
        ):
            try:
                result, _ = model.generate(
                    input_ids=ids,
                    attention_mask=mask,
                    max_new_tokens=cap,
                    **dict(SAMPLER, steps=steps, sampler=sampler),
                )
                if natural:
                    event = torch.cuda.Event(enable_timing=True)
                    event.record()
                    block_events.append(event)
                tails = result[:, width:].tolist()
                if natural and on_commit is not None:
                    on_commit(draws // draws_per_block)
            except AllFinished:
                tails = [
                    sum((block[i] for block in blocks), []) for i in range(len(rows))
                ]
    finally:
        hook.remove()
    block_count, extra_draws = divmod(draws, draws_per_block)
    if (
        extra_draws
        or not shapes
        or set(shapes) != {len(rows)}
        or not 0 < block_count <= cap // 32
        or any(len(tokens) != block_count * 32 for tokens in tails)
        or (not natural and block_count != cap // 32)
    ):
        raise ValueError(
            "HF length, physical batch or request-local RNG contract failed"
        )
    block_seconds = (
        [generation_start.elapsed_time(event) / 1000 for event in block_events]
        if generation_start is not None
        else []
    )
    witness.write(
        json.dumps(
            {
                "ids": [r["rid"] for r in rows],
                "forward_batch_sizes": shapes,
                "noise_draws_per_row": draws,
                "steps": steps,
                "sampler": sampler,
                "output_blocks_per_row": block_count,
                "block_completion_device_seconds": block_seconds,
            }
        )
        + "\n"
    )
    witness.flush()
    output = []
    for row, length, tokens in zip(rows, lengths, tails, strict=True):
        end = next((i + 1 for i, token in enumerate(tokens) if token in eos), None)
        tokens = tokens[:end]
        output.append(
            {
                "text": hf.tokenizer.decode(tokens, skip_special_tokens=True),
                "output_ids": tokens,
                "meta_info": {
                    "id": row["rid"],
                    "prompt_tokens": length,
                    "completion_tokens": len(tokens),
                    "finish_reason": {"type": "stop" if end is not None else "length"},
                    "seed": row["sampling_params"]["sampling_seed"],
                },
            }
        )
    return output


def tokenizer_and_stops(model):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model, trust_remote_code=True, local_files_only=True
    )
    eos = {tokenizer.eos_token_id}
    for file in ("config.json", "generation_config.json"):
        value = json.loads((model / file).read_text()).get("eos_token_id")
        eos.update(value if isinstance(value, list) else [value])
    added = tokenizer.get_added_vocab()
    eos.update(
        added[k]
        for k in ("<|eom_id|>", "<|content_model_end_sampling|>", "<|ifm|im_end|>")
        if k in added
    )
    eos.discard(None)
    return tokenizer, eos

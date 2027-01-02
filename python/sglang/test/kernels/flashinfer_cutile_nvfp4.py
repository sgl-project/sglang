"""Shared NVFP4 layer fixtures and independent cuTile reference calculations."""

import json
from dataclasses import fields, is_dataclass
from pathlib import Path
from types import ModuleType

import torch

ALPHA, BETA, LIMIT = 1.702, 1.0, 7.0
E2M1 = (0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6)


def _dequantize(packed, block_scale, global_scale):
    """Unpack two E2M1 values per byte; each E4M3 scale covers 16 values."""
    lut = torch.tensor(E2M1, device=packed.device)
    values = torch.stack((lut[(packed & 15).long()], lut[(packed >> 4).long()]), -1)
    values = values.reshape(packed.shape[0], -1)
    return values * block_scale.float().repeat_interleave(16, dim=-1) / global_scale


def _quantize_weight(weight):
    from flashinfer import fp4_quantize

    global_scale = (448 * 6 / weight.abs().amax()).float().reshape(1)
    packed, scale = fp4_quantize(weight, global_scale, 16, False, False)
    scale = scale.view(torch.float8_e4m3fn).reshape(weight.shape[0], -1)
    return packed.view(torch.uint8), scale, global_scale.squeeze(0)


def _activation_reference(values):
    """Model cuTile's NVFP4 activation quantization using independent torch ops.

    FlashInfer 0.7.4's cuTile encoder selects the smaller magnitude at exact
    E2M1 midpoints. The generic fp4_quantize API uses round-to-nearest-even,
    so it is not an interchangeable reference: e.g. at unit block scale,
    0.75 becomes 0.5 here but 1.0 with the generic quantizer. Both inputs and
    SwiGLU intermediates must use the cuTile rule to isolate integration error.
    This is a backend-specific reference, not a universal NVFP4 rounding rule.
    """
    groups = values.bfloat16().float().reshape(values.shape[0], -1, 16)
    scale = (groups.abs().amax(dim=-1) / 6).to(torch.float8_e4m3fn).float()
    # Match cuTile's minimum nonzero E4M3 divisor. Keep the original scale
    # for dequantization so a block whose scale rounds to zero stays zero.
    normalized = groups / scale.clamp_min(2**-9).unsqueeze(-1)
    codes = torch.zeros_like(normalized, dtype=torch.long)
    for midpoint in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
        codes += normalized.abs() > midpoint
    codes += (normalized < 0).long() * 8
    lut = torch.tensor(E2M1, device=values.device)
    return (lut[codes] * scale.unsqueeze(-1)).reshape_as(values)


def _layer(parameters, *, top_k):
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

    layer = torch.nn.Module()
    for name, value in parameters.items():
        layer.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
    experts, rows, packed_hidden = layer.w13_weight_packed.shape
    layer.num_experts = layer.num_local_experts = experts
    layer.hidden_size = packed_hidden * 2
    layer.intermediate_size_per_partition = rows // 2
    layer.params_dtype = torch.bfloat16
    layer.moe_ep_size = layer.moe_tp_size = 1
    layer.moe_ep_rank = layer.moe_tp_rank = 0
    layer.moe_runner_config = MoeRunnerConfig(
        num_experts=experts,
        num_local_experts=experts,
        hidden_size=layer.hidden_size,
        intermediate_size_per_partition=layer.intermediate_size_per_partition,
        top_k=top_k,
        num_fused_shared_experts=0,
        params_dtype=torch.bfloat16,
        gemm1_alpha=ALPHA,
        gemm1_beta=BETA,
        gemm1_clamp_limit=LIMIT,
        gate_up_interleaved=False,
        layer=layer,
    )
    return layer


def _synthetic_layer(
    *,
    experts=4,
    hidden_size=256,
    intermediate_size=256,
    top_k=2,
    distinct_gate_up_scales=False,
):
    w13 = (
        torch.randn(
            experts,
            2 * intermediate_size,
            hidden_size,
            device="cuda",
            dtype=torch.bfloat16,
        )
        / 4
    )
    w2 = (
        torch.randn(
            experts, hidden_size, intermediate_size, device="cuda", dtype=torch.bfloat16
        )
        / 8
    )
    if distinct_gate_up_scales:
        # Quantize the two branches independently. Equal globals can hide an
        # accidental swap of weights without their corresponding global scales.
        gate, up = w13.chunk(2, dim=1)
        up = up * 0.25
        qg, sg, gg = zip(*(_quantize_weight(weight) for weight in gate))
        qu, su, gu = zip(*(_quantize_weight(weight) for weight in up))
        q13 = [torch.cat((g, u)) for g, u in zip(qg, qu)]
        s13 = [torch.cat((g, u)) for g, u in zip(sg, su)]
        globals13 = torch.stack((torch.stack(gg), torch.stack(gu)), dim=1)
    else:
        q13, s13, g13 = zip(*(_quantize_weight(weight) for weight in w13))
        globals13 = torch.stack(g13)[:, None].repeat(1, 2)
    q2, s2, g2 = zip(*(_quantize_weight(weight) for weight in w2))
    return _layer(
        dict(
            w13_weight_packed=torch.stack(q13),
            w13_weight_scale=torch.stack(s13),
            w13_weight_global_scale=globals13,
            w13_input_global_scale=torch.ones(experts, 2, device="cuda"),
            w2_weight_packed=torch.stack(q2),
            w2_weight_scale=torch.stack(s2),
            w2_weight_global_scale=torch.stack(g2),
            w2_input_global_scale=torch.ones(experts, device="cuda"),
        ),
        top_k=top_k,
    )


def _packed_synthetic_layer(seed=0):
    """Large raw-NVFP4 fixture matching the public comparison's stress geometry.

    Generate packed codes, E4M3 scales and unequal branch globals directly;
    this complements the existing quantized-Gaussian fixture rather than
    replacing it. The generator is local so tests do not depend on run order.
    """
    generator = torch.Generator(device="cuda").manual_seed(seed)
    experts, hidden, intermediate = 16, 6144, 3072

    def packed(rows, columns):
        return torch.randint(
            0,
            256,
            (experts, rows, columns // 2),
            dtype=torch.uint8,
            device="cuda",
            generator=generator,
        )

    def scales(rows, columns):
        return (
            torch.rand(experts, rows, columns // 16, device="cuda", generator=generator)
            + 0.5
        ).to(torch.float8_e4m3fn)

    def globals_(shape):
        return torch.rand(shape, device="cuda", generator=generator) * 200 + 300

    return _layer(
        dict(
            w13_weight_packed=packed(2 * intermediate, hidden),
            w13_weight_scale=scales(2 * intermediate, hidden),
            w13_weight_global_scale=globals_((experts, 2)),
            w13_input_global_scale=torch.ones(experts, 2, device="cuda"),
            w2_weight_packed=packed(hidden, intermediate),
            w2_weight_scale=scales(hidden, intermediate),
            w2_weight_global_scale=globals_((experts,)),
            w2_input_global_scale=torch.ones(experts, device="cuda"),
        ),
        top_k=4,
    )


def _peer_dispatch(layer, tokens, *, seed, input_std=0.5, skewed=False):
    """CPU RNG and unnormalized weights; no simulated router is being timed."""
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    cfg = layer.moe_runner_config
    generator = torch.Generator().manual_seed(seed)
    x = (
        torch.randn(tokens, cfg.hidden_size, generator=generator) * input_std
    ).bfloat16()
    ids = torch.stack(
        [
            torch.randperm(cfg.num_experts, generator=generator)[: cfg.top_k]
            for _ in range(tokens)
        ]
    ).int()
    if skewed:
        ids[:] = torch.arange(cfg.top_k, dtype=torch.int32)
    weights = torch.rand(tokens, cfg.top_k, generator=generator)
    # The layer API carries full routing scores even when top-k is precomputed.
    # Build a consistent dense representation without drawing extra RNG values.
    logits = torch.zeros(tokens, cfg.num_experts).scatter_(1, ids.long(), weights)
    device = layer.w13_weight_packed.device
    return StandardDispatchOutput(
        hidden_states=x.to(device),
        hidden_states_scale=None,
        topk_output=StandardTopKOutput(
            topk_ids=ids.to(device),
            topk_weights=weights.to(device),
            router_logits=logits.to(device),
        ),
    )


def _relative_l2(actual, expected):
    return (
        (actual.float() - expected.float()).norm()
        / expected.float().norm().clamp_min(1e-8)
    ).item()


def _weight_storage_inventory(value, *, root="weight_pack"):
    """Count unique live tensor storage, not tensor aliases or allocator reserves."""
    seen, tensors, storages = set(), [], {}

    def visit(obj, path):
        if isinstance(obj, torch.Tensor):
            storage = obj.untyped_storage()
            key = (str(obj.device), storage.data_ptr(), storage.nbytes())
            storages[key] = storage.nbytes()
            tensors.append(
                dict(
                    path=path,
                    shape=list(obj.shape),
                    dtype=str(obj.dtype),
                    device=str(obj.device),
                    storage_ptr=storage.data_ptr(),
                    storage_bytes=storage.nbytes(),
                )
            )
            return
        if id(obj) in seen or isinstance(obj, (ModuleType, type)):
            return
        seen.add(id(obj))
        if is_dataclass(obj):
            for field in fields(obj):
                visit(getattr(obj, field.name), path + "." + field.name)
        elif isinstance(obj, dict):
            for key, child in obj.items():
                visit(child, path + "." + str(key))
        elif isinstance(obj, (list, tuple)):
            for index, child in enumerate(obj):
                visit(child, path + "." + str(index))
        elif hasattr(obj, "__dict__"):
            visit(vars(obj), path)

    visit(value, root)
    return dict(
        tensors=tensors,
        unique_storage_count=len(storages),
        unique_storage_bytes=sum(storages.values()),
    )


def _direct_flashinfer(layer, *, capacity):
    """Build a public-API reference without the SGLang adapter helpers."""
    from flashinfer.fused_moe import (
        BackendOptions,
        CuTileNvfp4Config,
        ExecutionConfig,
        ExpertConfig,
        MoEConfig,
        MoELayer,
        MoEWeightPack,
        QuantConfig,
        QuantFormat,
        RoutingConfig,
        SwiGLU,
    )

    cfg = layer.moe_runner_config
    gate, up = layer.w13_weight_packed.chunk(2, dim=1)
    gate_scale, up_scale = layer.w13_weight_scale.chunk(2, dim=1)
    activation = SwiGLU(alpha=ALPHA, beta=BETA, limit=LIMIT)
    view = CuTileNvfp4Config.prepare_weights(
        w1_fp4=torch.cat((up, gate), dim=1),
        w1_block_scale=torch.cat((up_scale, gate_scale), dim=1),
        w1_global_scale=layer.w13_weight_global_scale[:, [1, 0]].contiguous(),
        w2_fp4=layer.w2_weight_packed,
        w2_block_scale=layer.w2_weight_scale,
        w2_global_scale=layer.w2_weight_global_scale,
        num_local_experts=cfg.num_experts,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size_per_partition,
        activation=activation,
        source_format="compressed_tensors",
        device=torch.device("cuda", torch.cuda.current_device()),
    )
    weights = MoEWeightPack()
    weights.prepare_for("cutile_nvfp4", view)
    config = MoEConfig(
        routing=RoutingConfig(num_experts=cfg.num_experts, top_k=cfg.top_k),
        quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
        experts=ExpertConfig(intermediate_size=cfg.intermediate_size_per_partition),
        activation=activation,
        backend=BackendOptions(candidates=(CuTileNvfp4Config(),)),
        execution=ExecutionConfig(tune_max_num_tokens=capacity),
    )
    return MoELayer(config=config, device=layer.w13_weight_packed.device), weights


def _reference(
    layer,
    x,
    ids,
    weights,
    *,
    quantize_activations=True,
    return_stats=False,
    reference_mode="corrected",
    swap_gate_up=False,
    apply_clamp=True,
):
    """FP32 GEMMs with unpacked weights and either NVFP4 or BF16 activations.

    The NVFP4 path isolates integration error from intentional W4A4 loss.
    The BF16 path makes that loss visible, but is not bitwise Marlin output.
    Negative IDs represent absent routes and therefore contribute nothing.
    """
    if reference_mode not in ("corrected", "peer-diagnostic"):
        raise ValueError("unknown reference mode")
    # The peer diagnostic omits GEMM BF16 boundaries and moves encode globals
    # into dequantization. It explains report differences; it is NOT a new gate.
    rounded_gemms = quantize_activations and reference_mode == "corrected"
    xq = _activation_reference(x) if quantize_activations else x.bfloat16().float()
    output = torch.zeros_like(x, dtype=torch.float32)
    clamped = torch.zeros((), device=x.device, dtype=torch.int64)
    total = 0
    for expert in range(layer.num_experts):
        token, choice = (ids == expert).nonzero(as_tuple=True)
        if token.numel() == 0:
            continue
        qg, qu = layer.w13_weight_packed[expert].chunk(2, dim=0)
        sg, su = layer.w13_weight_scale[expert].chunk(2, dim=0)
        gg, gu = layer.w13_weight_global_scale[expert]
        if swap_gate_up:
            qg, qu, sg, su, gg, gu = qu, qg, su, sg, gu, gg
        if rounded_gemms:
            # cuTile accumulates block-scaled FP4 products in FP32, applies
            # the expert global scale, then stores BF16 before SwiGLU.
            # Moving the global scale into the GEMM or omitting this rounding
            # can change which side of an FP4 midpoint the activation lands on.
            gate = ((xq[token] @ _dequantize(qg, sg, 1.0).T) / gg).bfloat16().float()
            up = ((xq[token] @ _dequantize(qu, su, 1.0).T) / gu).bfloat16().float()
        else:
            # Preserve the separate BF16-activation quality comparison.
            gate = xq[token] @ _dequantize(qg, sg, gg).T
            up = xq[token] @ _dequantize(qu, su, gu).T
        if return_stats:
            clamped += (gate > LIMIT).sum() + (up.abs() > LIMIT).sum()
            total += gate.numel() + up.numel()
        if apply_clamp:
            gate = gate.clamp(max=LIMIT)
            up = up.clamp(-LIMIT, LIMIT)
        hidden = gate * torch.sigmoid(ALPHA * gate) * (up + BETA)
        hidden = (
            _activation_reference(hidden)
            if quantize_activations
            else hidden.bfloat16().float()
        )
        global_scale = layer.w2_weight_global_scale[expert]
        down = _dequantize(
            layer.w2_weight_packed[expert],
            layer.w2_weight_scale[expert],
            1.0 if rounded_gemms else global_scale,
        )
        expert_output = hidden @ down.T
        if rounded_gemms:
            # GEMM2 also stores BF16 before the FP32 routing-weight reduction.
            expert_output = (expert_output / global_scale).bfloat16().float()
        output.index_add_(0, token, expert_output * weights[token, choice, None])
    if return_stats:
        return output, {"clamped_fraction": clamped.item() / max(total, 1)}
    return output


def _slice_layer_for_tp(layer, *, tp_rank, tp_size):
    """Keep every expert and partition gate/up rows and down input columns."""
    intermediate = layer.intermediate_size_per_partition
    if tp_size < 1 or not 0 <= tp_rank < tp_size:
        raise ValueError("invalid TP rank/size")
    if intermediate % tp_size or (intermediate // tp_size) % 64:
        raise ValueError("each TP intermediate partition must be divisible by 64")
    width = intermediate // tp_size
    start, end = tp_rank * width, (tp_rank + 1) * width
    sliced_names = {
        "w13_weight_packed",
        "w13_weight_scale",
        "w2_weight_packed",
        "w2_weight_scale",
    }
    # Clone only the small per-expert globals here. Cloning full packed weights
    # before replacing them with slices needlessly doubles peak GPU memory.
    parameters = {
        name: value.detach().clone()
        for name, value in layer.named_parameters()
        if name not in sliced_names
    }
    for name in ("w13_weight_packed", "w13_weight_scale"):
        gate, up = getattr(layer, name).chunk(2, dim=1)
        parameters[name] = torch.cat((gate[:, start:end], up[:, start:end]), dim=1)
    # FP4 packs two columns per byte; one E4M3 block scale covers 16 columns.
    parameters["w2_weight_packed"] = layer.w2_weight_packed[
        :, :, start // 2 : end // 2
    ].contiguous()
    parameters["w2_weight_scale"] = layer.w2_weight_scale[
        :, :, start // 16 : end // 16
    ].contiguous()
    part = _layer(parameters, top_k=layer.moe_runner_config.top_k)
    part.moe_tp_rank, part.moe_tp_size = tp_rank, tp_size
    part.moe_runner_config.routed_scaling_factor = (
        layer.moe_runner_config.routed_scaling_factor
    )
    return part


def _load_checkpoint_layer(
    directory, *, experts=32, layer_index=30, tp_rank=0, tp_size=1
):
    """Load only the requested expert tensors and TP slice; never download.

    Slicing is done on CPU before transfer, so a TP rank need not fit a full
    unsliced layer on its GPU. This is tensor parallelism, not expert sharding.
    Checkpoint activation globals are preserved when present rather than
    silently replaced by ones; the adapter then validates its unit-scale rule.
    """
    from safetensors import safe_open

    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    config = config.get("text_config", config)
    if not 1 <= experts <= config["num_local_experts"]:
        raise ValueError("requested expert count is outside the checkpoint")
    if tp_size < 1 or not 0 <= tp_rank < tp_size:
        raise ValueError("invalid TP rank/size")
    for key, expected in (("swiglu_alpha", ALPHA), ("swiglu_limit", LIMIT)):
        if key in config and config[key] != expected:
            raise ValueError(f"{key}={config[key]} differs from the reference")
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    suffix = f"layers.{layer_index}.block_sparse_moe.experts.0.w1.weight_packed"
    matches = [name for name in weight_map if name.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"expected one checkpoint key ending with {suffix}")
    prefix = matches[0].rsplit(".0.w1.", 1)[0]
    tensors = {}
    intermediate = None
    for expert in range(experts):
        for projection in ("w1", "w2", "w3"):
            for field in (
                "weight_packed",
                "weight_scale",
                "weight_global_scale",
                "input_global_scale",
            ):
                name = f"{prefix}.{expert}.{projection}.{field}"
                if field == "input_global_scale" and name not in weight_map:
                    tensor = torch.ones(())
                else:
                    if name not in weight_map:
                        raise ValueError(f"checkpoint is missing {name}")
                    shard = directory / weight_map[name]
                    if not shard.is_file():
                        raise FileNotFoundError(
                            f"missing shard {shard} required by expert {expert}"
                        )
                    with safe_open(shard, framework="pt", device="cpu") as handle:
                        tensor = handle.get_tensor(name)
                if field in ("weight_packed", "weight_scale"):
                    if projection in ("w1", "w3"):
                        width = tensor.shape[0]
                        if intermediate is None:
                            intermediate = width
                        if width != intermediate:
                            raise ValueError("gate/up intermediate sizes disagree")
                        if width % tp_size or (width // tp_size) % 64:
                            raise ValueError("TP intermediate must be divisible by 64")
                        part = width // tp_size
                        tensor = tensor[tp_rank * part : (tp_rank + 1) * part]
                    else:
                        storage_width = tensor.shape[-1]
                        if storage_width % tp_size:
                            raise ValueError("down storage width cannot be TP sliced")
                        part = storage_width // tp_size
                        tensor = tensor[:, tp_rank * part : (tp_rank + 1) * part]
                if field.endswith("global_scale"):
                    if tensor.numel() != 1:
                        raise ValueError(f"expected one global scale for {name}")
                    # Checkpoints may encode scalar scales as [] or [1].
                    # Normalize them before mixing present and default fields.
                    tensor = tensor.reshape(())
                tensors[expert, projection, field] = tensor.contiguous().to("cuda")

    def stack(projection, field):
        return torch.stack([tensors[e, projection, field] for e in range(experts)])

    parameters = dict(
        w13_weight_packed=torch.cat(
            (stack("w1", "weight_packed"), stack("w3", "weight_packed")), dim=1
        ).view(torch.uint8),
        w13_weight_scale=torch.cat(
            (stack("w1", "weight_scale"), stack("w3", "weight_scale")), dim=1
        ),
        w13_weight_global_scale=torch.stack(
            (
                stack("w1", "weight_global_scale").reshape(experts),
                stack("w3", "weight_global_scale").reshape(experts),
            ),
            dim=1,
        ).float(),
        w13_input_global_scale=torch.stack(
            (
                stack("w1", "input_global_scale").reshape(experts),
                stack("w3", "input_global_scale").reshape(experts),
            ),
            dim=1,
        ).float(),
        w2_weight_packed=stack("w2", "weight_packed").view(torch.uint8),
        w2_weight_scale=stack("w2", "weight_scale"),
        w2_weight_global_scale=stack("w2", "weight_global_scale")
        .reshape(experts)
        .float(),
        w2_input_global_scale=stack("w2", "input_global_scale")
        .reshape(experts)
        .float(),
    )
    layer = _layer(parameters, top_k=config["num_experts_per_tok"])
    layer.moe_tp_rank, layer.moe_tp_size = tp_rank, tp_size
    return layer


def _dispatch(layer, tokens, *, input_std=1.0):
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    config = layer.moe_runner_config
    x = (
        torch.randn(tokens, config.hidden_size, device="cuda", dtype=torch.bfloat16)
        * input_std
    )
    ids = torch.arange(tokens * config.top_k, device="cuda", dtype=torch.int32)
    ids = ids.reshape(tokens, config.top_k) % config.num_experts
    # Deliberately not normalized: an adapter must preserve the caller's weights.
    weights = (
        torch.linspace(0.25, 1.75, config.top_k, device="cuda", dtype=torch.float32)
        .expand(tokens, -1)
        .contiguous()
    )
    return StandardDispatchOutput(
        hidden_states=x,
        hidden_states_scale=None,
        topk_output=StandardTopKOutput(
            topk_ids=ids, topk_weights=weights, router_logits=None
        ),
    )


def _reference_token_indices(tokens, limit):
    """Sample both sides of every 8192 boundary and the final row.

    Fill the remaining budget across the batch, rather than checking only a
    prefix that cannot detect a misplaced tail. Reject an insufficient budget.
    """
    if tokens < 1 or limit < 1:
        raise ValueError("tokens and reference limit must be positive")
    count = min(tokens, limit)
    required = {0, tokens - 1}
    for boundary in range(8192, tokens, 8192):
        required.update((boundary - 1, boundary))
    if len(required) > count:
        raise ValueError("reference budget cannot cover all chunk boundaries")
    # Include evenly spaced rows first, then fill any deduplicated positions.
    if count > 1:
        candidates = [i * (tokens - 1) // (count - 1) for i in range(count)]
    else:
        candidates = [0]
    for index in candidates:
        if len(required) == count:
            break
        required.add(index)
    for index in range(tokens):
        if len(required) == count:
            break
        required.add(index)
    return sorted(required)


def _select_dispatch_rows(dispatch, indices):
    """Gather activation and routing rows together, preserving optional logits."""
    indices = torch.tensor(indices, device=dispatch.hidden_states.device)
    topk = dispatch.topk_output
    logits = topk.router_logits
    return dispatch._replace(
        hidden_states=dispatch.hidden_states.index_select(0, indices),
        topk_output=topk._replace(
            topk_ids=topk.topk_ids.index_select(0, indices),
            topk_weights=topk.topk_weights.index_select(0, indices),
            router_logits=None if logits is None else logits.index_select(0, indices),
        ),
    )


def _direct_dispatch(runner, prepared, dispatch, *, chunk_size=None):
    """Independent public-API oracle: concatenate results without adapter code."""
    from flashinfer.fused_moe import MoEActivationPack
    from flashinfer.fused_moe.core import RoutingInputMode

    tokens = dispatch.hidden_states.shape[0]
    if tokens < 1:
        raise ValueError("direct oracle requires a nonempty batch")
    step = tokens if chunk_size is None else chunk_size
    outputs = []
    for start in range(0, tokens, step):
        end = min(start + step, tokens)
        ids = dispatch.topk_output.topk_ids[start:end]
        weights = dispatch.topk_output.topk_weights[start:end]
        outputs.append(
            runner(
                MoEActivationPack(
                    hidden_states_q=dispatch.hidden_states[start:end].contiguous(),
                    hidden_states_scale=None,
                    topk_ids=ids.clamp_min(0).int().contiguous(),
                    topk_weights=weights.masked_fill(ids < 0, 0).float().contiguous(),
                    routing_input_mode=RoutingInputMode.PackedPrecomputed,
                ),
                prepared,
            )
        )
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)

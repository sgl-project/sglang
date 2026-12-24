#!/usr/bin/env python3
"""Regenerate shipped FlashInfer routed-MoE tactics for Muse Spark.

Run on the target GPU architecture (SM103 / GB300 or SM107) after a FlashInfer
version bump to refresh the JSON tables under
``python/sglang/srt/layers/muse_spark/flashinfer_moe_tactics/``:

    # SM103 (GB300): default flashinfer_trtllm backend
    python3 benchmark/kernels/muse_spark/collect_flashinfer_moe_tactics.py \\
        --backend flashinfer_trtllm --route-dir /path/to/decode_routes

    # SM107: default flashinfer_prims_ts + fallback flashinfer_trtllm
    python3 benchmark/kernels/muse_spark/collect_flashinfer_moe_tactics.py \\
        --backend flashinfer_prims_ts --route-dir /path/to/decode_routes
    python3 benchmark/kernels/muse_spark/collect_flashinfer_moe_tactics.py \\
        --backend flashinfer_trtllm --route-dir /path/to/decode_routes

``--route-dir`` points to a directory of ``aiperf_*.npy`` real decode expert-ID
traces (shape ``[num_steps, num_layers * 8]``). When omitted, skewed Zipf routing
is synthesized as a fallback so the script remains runnable without internal
traces.

Tactics are timed via CUDA-graph replay with a 128 MiB cold-L2 flush across all
21 FlashInfer ``get_hybrid_num_tokens_buckets(8192)`` buckets so startup achieves
0 autotuning misses. Output JSON uses one line per entry for compact diffs.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

NUM_EXPERTS = 256
TOP_K = 8
HIDDEN_SIZE = 4096
INTERMEDIATE_SIZE = 4096

# All 21 buckets of FlashInfer's get_hybrid_num_tokens_buckets(8192):
# (bucket_M, representative_eval_Ms).
BUCKET_SPEC: list[tuple[int, list[int]]] = [
    (1, [1]),
    (2, [2]),
    (4, [4]),
    (8, [8]),
    (16, [16]),
    (32, [24]),
    (64, [40]),
    (128, [96, 128]),
    (256, [192, 224]),
    (512, [272, 384]),
    (768, [768]),
    (1024, [1024]),
    (1280, [1280]),
    (1536, [1536]),
    (1792, [1792]),
    (2048, [2048]),
    (2560, [2560]),
    (3072, [3072]),
    (3584, [3584]),
    (4096, [4096]),
    (8192, [8192]),
]


def _default_output_dir() -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    return (
        repo_root
        / "python"
        / "sglang"
        / "srt"
        / "layers"
        / "muse_spark"
        / "flashinfer_moe_tactics"
    )


def _write_compact_tactics_json(path: Path, data: dict) -> None:
    """Write one-line-per-entry JSON with ``_metadata`` first and sorted keys."""
    payload = dict(data)
    meta = payload.pop("_metadata")
    items = [("_metadata", meta)] + sorted(payload.items())
    lines = ["{"]
    for idx, (k, v) in enumerate(items):
        comma = "," if idx < len(items) - 1 else ""
        lines.append(f"  {json.dumps(k)}: {json.dumps(v, sort_keys=True)}{comma}")
    lines.append("}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def _load_real_routes(route_dir: str, window: int = 8):
    files = sorted(glob.glob(os.path.join(route_dir, "aiperf_*.npy")))
    if not files:
        raise FileNotFoundError(f"No aiperf_*.npy route files found in {route_dir}")
    rows = [np.load(f).astype(np.int32) for f in files]
    wins = [
        (r, s)
        for r, req in enumerate(rows)
        for s in range(0, req.shape[0] - window + 1, window)
    ]
    return rows, wins


def _sample_packed_routes(
    routes,
    num_tokens: int,
    layer_indices: list[int],
    ep: int,
    device: torch.device,
    window: int = 8,
    zipf_alpha: float = 1.05,
) -> list[torch.Tensor]:
    """Build 4 decode steps of packed (expert_id << 16 | bf16_weight) tensors."""
    packed_list: list[torch.Tensor] = []
    e_local = NUM_EXPERTS // ep
    zipf_probs = np.arange(1, NUM_EXPERTS + 1, dtype=np.float64) ** (-zipf_alpha)
    zipf_probs /= zipf_probs.sum()

    for step_idx, layer_idx in enumerate(layer_indices):
        rng = np.random.default_rng(1234 + step_idx * 37 + num_tokens)
        if routes is not None:
            rows, wins = routes
            n_blocks = max(1, (num_tokens + window - 1) // window)
            pick = rng.choice(len(wins), size=n_blocks, replace=len(wins) < n_blocks)
            mat = np.concatenate(
                [rows[wins[i][0]][wins[i][1] : wins[i][1] + window] for i in pick],
                axis=0,
            )[:num_tokens]
            ids_np = mat[:, layer_idx * TOP_K : (layer_idx + 1) * TOP_K].copy()
        else:
            perm = rng.permutation(NUM_EXPERTS)
            ids_np = np.stack(
                [
                    perm[rng.choice(NUM_EXPERTS, size=TOP_K, replace=False, p=zipf_probs)]
                    for _ in range(num_tokens)
                ],
                axis=0,
            ).astype(np.int32)
        rot = (step_idx % ep) * e_local
        ids_np = (ids_np - rot) % NUM_EXPERTS
        ids = torch.from_numpy(ids_np).to(device=device, dtype=torch.int32).contiguous()
        gen = torch.Generator(device=device).manual_seed(7919 * step_idx + layer_idx)
        scores = torch.rand(num_tokens, TOP_K, device=device, generator=gen) + 0.05
        scores = (scores / scores.sum(dim=1, keepdim=True)).float().contiguous()
        wb = scores.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
        packed_list.append(((ids << 16) | wb).contiguous())
    return packed_list


def _build_fp4_layer(
    ep: int,
    use_prims_ts: bool,
    localized: bool,
    device: torch.device,
    use_per_token_activation: bool = False,
):
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe import (
        MuseSparkNvFp4FusedMoEMethod,
    )

    os.environ["SGLANG_OPT_MUSE_SPARK_LOCALIZED_MOE"] = "1" if localized else "0"
    os.environ["SGLANG_OPT_MUSE_SPARK_LOCALIZED_MOE_MAX_TOKENS"] = "512"

    e_local = NUM_EXPERTS // ep
    layer = MuseSpark1xFp4Experts.__new__(MuseSpark1xFp4Experts)
    torch.nn.Module.__init__(layer)
    layer.num_experts = e_local
    layer.num_local_experts = e_local
    layer.global_num_experts = NUM_EXPERTS
    layer.local_expert_offset = 0
    layer.hidden_size = HIDDEN_SIZE
    layer.intermediate_size_per_partition = INTERMEDIATE_SIZE
    layer.top_k = TOP_K
    layer.expert_tp_size = 1
    layer.use_marlin = False
    layer.use_prims_ts = use_prims_ts
    layer.use_megamoe = False
    layer.moe_runner_backend = (
        MoeRunnerBackend.FLASHINFER_PRIMS_TS
        if use_prims_ts
        else MoeRunnerBackend.FLASHINFER_TRTLLM
    )
    layer.quant_config = SimpleNamespace(
        use_per_token_activation=use_per_token_activation, group_size=16
    )
    layer.moe_runner_config = SimpleNamespace(is_gated=True)
    layer.register_buffer("_expert_map", None, persistent=False)

    layer.register_parameter(
        "gate_up_proj",
        torch.nn.Parameter(
            torch.randint(
                0, 256, (e_local, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE // 2),
                dtype=torch.uint8, device=device,
            ),
            requires_grad=False,
        ),
    )
    layer.register_parameter(
        "down_proj",
        torch.nn.Parameter(
            torch.randint(
                0, 256, (e_local, HIDDEN_SIZE, INTERMEDIATE_SIZE // 2),
                dtype=torch.uint8, device=device,
            ),
            requires_grad=False,
        ),
    )
    layer.register_parameter(
        "gate_up_proj_weight_scale",
        torch.nn.Parameter(
            torch.ones(
                (e_local, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE // 16),
                dtype=torch.float8_e4m3fn, device=device,
            ),
            requires_grad=False,
        ),
    )
    layer.register_parameter(
        "down_proj_weight_scale",
        torch.nn.Parameter(
            torch.ones(
                (e_local, HIDDEN_SIZE, INTERMEDIATE_SIZE // 16),
                dtype=torch.float8_e4m3fn, device=device,
            ),
            requires_grad=False,
        ),
    )
    for name in (
        "gate_up_proj_weight_scale_2",
        "down_proj_weight_scale_2",
        "gate_up_proj_input_scale",
        "down_proj_input_scale",
    ):
        layer.register_parameter(
            name,
            torch.nn.Parameter(
                torch.ones((e_local,), dtype=torch.float32, device=device),
                requires_grad=False,
            ),
        )

    method = MuseSparkNvFp4FusedMoEMethod.__new__(MuseSparkNvFp4FusedMoEMethod)
    method.quant_config = layer.quant_config
    method._moe_runner_backend = layer.moe_runner_backend
    method.process_weights_after_loading(layer)
    return layer


def _build_bf16_layer(
    ep: int, use_prims_ts: bool, localized: bool, device: torch.device
):
    from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import MuseSpark1xBf16Experts

    os.environ["SGLANG_OPT_MUSE_SPARK_LOCALIZED_MOE"] = "1" if localized else "0"
    e_local = NUM_EXPERTS // ep
    layer = MuseSpark1xBf16Experts(
        num_experts=NUM_EXPERTS,
        num_local_experts=e_local,
        local_expert_offset=0,
        expert_hidden_size=HIDDEN_SIZE,
        intermediate_size=INTERMEDIATE_SIZE,
        top_k=TOP_K,
    ).to(device=device, dtype=torch.bfloat16)
    layer.use_prims_ts = use_prims_ts
    layer.use_megamoe = False
    layer.gate_up_proj.data.normal_(0.0, 0.02)
    layer.down_proj.data.normal_(0.0, 0.02)
    layer.prepare_trtllm_weights(post_expert_norm=None)
    return layer


def _make_fp4_call(layer, num_tokens: int, packed: torch.Tensor, device: torch.device):
    from flashinfer import fp4_quantize

    x = torch.randn(num_tokens, HIDDEN_SIZE, dtype=torch.bfloat16, device=device)
    hs_bytes, hsf_bytes = fp4_quantize(
        x,
        layer.w13_input_scale_quant.reshape(1),
        sf_vec_size=16,
        sf_use_ue8m0=False,
        is_sf_swizzled_layout=False,
        backend="cuda",
    )
    hs_fp4 = hs_bytes.reshape(num_tokens, HIDDEN_SIZE // 2)
    hs_scale = hsf_bytes.view(torch.float8_e4m3fn).reshape(num_tokens, HIDDEN_SIZE // 16)
    per_token_scale = (
        torch.ones(num_tokens, dtype=torch.float32, device=device)
        if layer.quant_config.use_per_token_activation
        else None
    )
    op = layer._routed_moe_op()
    loc_kw = layer._localized_moe_kwargs(num_tokens)

    def _call():
        return op(
            topk_ids=packed,
            routing_bias=None,
            hidden_states=hs_fp4,
            hidden_states_scale=hs_scale,
            gemm1_weights=layer.gate_up_proj,
            gemm1_weights_scale=layer.gate_up_proj_weight_scale.view(torch.float8_e4m3fn),
            gemm1_bias=None,
            gemm1_alpha=None,
            gemm1_beta=None,
            gemm1_clamp_limit=None,
            gemm2_weights=layer.down_proj,
            gemm2_weights_scale=layer.down_proj_weight_scale.view(torch.float8_e4m3fn),
            gemm2_bias=None,
            output1_scale_scalar=layer.g1_scale_c,
            output1_scale_gate_scalar=layer.g1_alphas,
            output2_scale_scalar=layer.g2_alphas,
            per_token_scale=per_token_scale,
            num_experts=layer.global_num_experts,
            top_k=TOP_K,
            n_group=0,
            topk_group=0,
            intermediate_size=layer.intermediate_size_per_partition,
            local_expert_offset=layer.local_expert_offset,
            local_num_experts=layer.num_local_experts,
            routed_scaling_factor=1.0,
            routing_method_type=1,
            do_finalize=False,
            activation_type=3,
            routing_metadata=None,
            **loc_kw,
        )

    return _call


def _make_bf16_call(layer, num_tokens: int, packed: torch.Tensor, device: torch.device):
    from sglang.srt.utils.triton_utils import next_power_of_2

    x = torch.randn(num_tokens, HIDDEN_SIZE, dtype=torch.bfloat16, device=device)
    op = layer._routed_moe_op()

    def _call():
        return op(
            topk_ids=packed,
            hidden_states=x,
            gemm1_weights=layer.gate_up_proj,
            gemm2_weights=layer.down_proj,
            num_experts=layer.num_experts,
            top_k=TOP_K,
            n_group=None,
            topk_group=None,
            intermediate_size=layer.intermediate_size,
            local_expert_offset=layer.local_expert_offset,
            local_num_experts=layer.num_local_experts,
            routed_scaling_factor=1.0,
            routing_method_type=1,
            do_finalize=False,
            tune_max_num_tokens=next_power_of_2(num_tokens),
            activation_type=3,
        )

    return _call


def _to_plain(t):
    if isinstance(t, (str, bytes)):
        return t
    if hasattr(t, "__iter__"):
        return [_to_plain(v) for v in t]
    try:
        return int(t)
    except (TypeError, ValueError):
        return t


def _to_hashable(t):
    p = _to_plain(t)
    return tuple(_to_hashable(v) for v in p) if isinstance(p, list) else p


def _sweep_mode(
    *,
    label: str,
    calls_by_bucket: list[tuple[int, list]],
    l2_buf: torch.Tensor,
    device: torch.device,
) -> dict:
    """Sweep all valid tactics per bucket under CUDA-graph replay with cold-L2 flush."""
    from flashinfer.autotuner import AutoTuner, _collect_metadata, autotune

    tuner = AutoTuner.get()
    orig_choose = AutoTuner.choose_one
    state: dict = {"forced": None, "valid": None, "runner_name": None, "custom_op": None}

    def hooked_choose(self, custom_op, runners, tuning_config, inputs, **kw):
        if state["valid"] is None:
            runner = runners[0]
            state["runner_name"] = runner.__class__.__name__
            state["custom_op"] = custom_op
            state["valid"] = list(runner.get_valid_tactics(inputs, None))
        if state["forced"] is not None:
            return runners[0], state["forced"]
        return orig_choose(self, custom_op, runners, tuning_config, inputs, **kw)

    stream = torch.cuda.Stream(device=device)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)

    def time_tactic(tactic, call_list, reps: int = 2) -> float:
        state["forced"] = tactic
        try:
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for fn in call_list:
                    fn()
            torch.cuda.current_stream(device).wait_stream(stream)
            torch.cuda.synchronize(device)
        except Exception:
            return float("inf")
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=stream):
                for fn in call_list:
                    fn()
            with torch.cuda.stream(stream):
                graph.replay()
            torch.cuda.synchronize(device)
            times = []
            for _ in range(reps):
                with torch.cuda.stream(stream):
                    l2_buf.zero_()
                    ev0.record(stream)
                    graph.replay()
                    ev1.record(stream)
                torch.cuda.synchronize(device)
                times.append(ev0.elapsed_time(ev1) * 1000.0 / len(call_list))
            return statistics.median(times)
        except Exception:
            return float("inf")
        finally:
            del graph

    records: dict = {}
    meta = _collect_metadata()
    records["_metadata"] = {
        k: ("*" if k != "flashinfer_version" else v) for k, v in meta.items()
    }
    saved_cache: dict | None = None

    for bucket_m, call_list in calls_by_bucket:
        t0 = time.time()
        state["valid"] = None
        state["forced"] = -1
        AutoTuner.choose_one = hooked_choose
        try:
            call_list[0]()
            torch.cuda.synchronize(device)
        finally:
            AutoTuner.choose_one = orig_choose

        valid_tactics = state["valid"]
        runner_name = state["runner_name"]
        custom_op = state["custom_op"]

        def _find_key(cache_dict: dict | None) -> list[str]:
            if not cache_dict:
                return []
            prefix = f"('{custom_op}', '{runner_name}', (({bucket_m}, 0),"
            return [k for k in cache_dict if k.startswith(prefix)]

        matches = _find_key(saved_cache)
        if len(matches) != 1:
            tuner.clear_cache()

            def _one_tactic_choose(self, c_op, runners, t_cfg, inps, **kw):
                orig = []
                for r in runners:
                    oi = r.get_valid_tactics
                    orig.append((r, oi))
                    r.get_valid_tactics = (
                        lambda inp, prof=None, _o=oi: list(_o(inp, prof))[:1]
                    )
                try:
                    return orig_choose(self, c_op, runners, t_cfg, inps, **kw)
                finally:
                    for r, oi in orig:
                        r.get_valid_tactics = oi

            AutoTuner.choose_one = _one_tactic_choose
            try:
                with autotune(True):
                    call_list[0]()
                torch.cuda.synchronize(device)
                with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                    tmp_path = tf.name
                tuner.save_configs(tmp_path)
                saved_cache = json.loads(Path(tmp_path).read_text())
                os.unlink(tmp_path)
            finally:
                AutoTuner.choose_one = orig_choose
            matches = _find_key(saved_cache)

        assert len(matches) == 1, f"Expected 1 cache key for {custom_op} M={bucket_m}, got {matches}"
        exact_key = matches[0]
        template_rec = list(saved_cache[exact_key])[:3]

        AutoTuner.choose_one = hooked_choose
        state["valid"] = valid_tactics
        screen_calls = call_list[:4]
        default_us = time_tactic(-1, call_list, reps=2)

        scored = []
        seen: dict = {}
        for tac in valid_tactics:
            hk = _to_hashable(tac)
            if hk not in seen:
                seen[hk] = time_tactic(tac, screen_calls, reps=1)
            if seen[hk] < float("inf"):
                scored.append((seen[hk], tac))
        scored.sort(key=lambda x: x[0])
        finalists = [tac for _, tac in scored[:10]]
        if -1 not in finalists:
            finalists.append(-1)

        round_times: dict[int, list[float]] = {i: [] for i in range(len(finalists))}
        for _ in range(3):
            for idx_f, tac in enumerate(finalists):
                round_times[idx_f].append(time_tactic(tac, call_list, reps=2))
        AutoTuner.choose_one = orig_choose

        ranked = sorted(
            [(statistics.median(round_times[i]), finalists[i]) for i in range(len(finalists))],
            key=lambda x: x[0],
        )
        best_us, best_tac = ranked[0]
        best_plain = _to_plain(best_tac)
        if best_plain == -1 and len(ranked) > 1:
            best_us, best_tac = ranked[1]
            best_plain = _to_plain(best_tac)

        rec = list(template_rec)
        rec[0] = runner_name
        rec[1] = best_plain
        records[exact_key] = rec
        speedup = default_us / best_us if best_us > 0 else 1.0
        print(
            f"[{label}] M={bucket_m:4d} valid={len(valid_tactics):4d} "
            f"default={default_us:7.2f}us best={best_us:7.2f}us ({speedup:.3f}x) "
            f"tactic={best_plain} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    return records


def collect(
    *,
    backend: str,
    eps: list[int],
    dtypes: list[str],
    route_dir: str | None,
    output_dir: Path,
    gpu_id: int,
) -> Path:
    torch.cuda.set_device(gpu_id)
    device = torch.device("cuda", gpu_id)
    major, minor = torch.cuda.get_device_capability(device)
    arch = f"sm{major}{minor}"
    is_sm107 = (major, minor) == (10, 7)
    use_prims_ts = backend == "flashinfer_prims_ts"

    routes = _load_real_routes(route_dir) if route_dir else None
    l2_buf = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=device)

    jobs: list[tuple[str, int, bool, bool]] = []
    for ep in eps:
        if "fp4" in dtypes:
            jobs.append(("fp4", ep, False, False))
            jobs.append(("fp4", ep, False, True))
            if is_sm107:
                jobs.append(("fp4", ep, True, False))
        if "bf16" in dtypes:
            jobs.append(("bf16", ep, False, False))
            if is_sm107 and use_prims_ts:
                jobs.append(("bf16", ep, True, False))

    merged: dict = {}
    fp4_layers = [10, 20, 30, 40]
    bf16_layers = [0, 61, 0, 61]

    for dtype_tag, ep, localized, per_tok in jobs:
        tag = "loc" if localized else ("pertok" if per_tok else "std")
        label = f"{arch}_ep{ep}_{dtype_tag}_{backend}_{tag}"
        print(f"=== Collecting {label} on GPU {gpu_id} ===", flush=True)
        layer = (
            _build_fp4_layer(ep, use_prims_ts, localized, device, use_per_token_activation=per_tok)
            if dtype_tag == "fp4"
            else _build_bf16_layer(ep, use_prims_ts, localized, device)
        )
        calls_by_bucket = []
        for bucket_m, eval_ms in BUCKET_SPEC:
            if dtype_tag == "fp4" and not use_prims_ts and localized and not (16 <= bucket_m <= 512):
                continue
            call_list = []
            for m_eval in eval_ms:
                samples = _sample_packed_routes(
                    routes,
                    m_eval,
                    fp4_layers if dtype_tag == "fp4" else bf16_layers,
                    ep,
                    device,
                )
                for packed in samples:
                    call_list.append(
                        _make_fp4_call(layer, m_eval, packed, device)
                        if dtype_tag == "fp4"
                        else _make_bf16_call(layer, m_eval, packed, device)
                    )
            calls_by_bucket.append((bucket_m, call_list))

        records = _sweep_mode(
            label=label, calls_by_bucket=calls_by_bucket, l2_buf=l2_buf, device=device
        )
        if "_metadata" not in merged:
            merged["_metadata"] = records["_metadata"]
        for k, v in records.items():
            if k != "_metadata":
                merged[k] = v
        del layer
        torch.cuda.empty_cache()

    out_path = output_dir / f"arch={arch}_{backend}.json"
    _write_compact_tactics_json(out_path, merged)
    print(f"Wrote {len(merged) - 1} tactics to {out_path}", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        required=True,
        choices=("flashinfer_trtllm", "flashinfer_prims_ts"),
    )
    parser.add_argument("--ep", default="4,8", help="Comma-separated EP sizes (default: 4,8)")
    parser.add_argument(
        "--dtypes", default="fp4,bf16", help="Comma-separated MoE dtypes (default: fp4,bf16)"
    )
    parser.add_argument(
        "--route-dir",
        default=None,
        help="Optional directory of aiperf_*.npy decode routing traces (default: Zipf fallback)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_default_output_dir(),
        help="Destination directory for arch={arch}_{backend}.json",
    )
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    collect(
        backend=args.backend,
        eps=[int(x) for x in args.ep.split(",") if x],
        dtypes=[x.strip() for x in args.dtypes.split(",") if x.strip()],
        route_dir=args.route_dir,
        output_dir=args.output_dir,
        gpu_id=args.gpu,
    )


if __name__ == "__main__":
    main()

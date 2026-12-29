"""Single-process native AFD predictor for SGLang Simulator serving.

Runs the pure-Python AFD event-graph adapter in-process using cached live
AISimulate op pricing (or an explicit callback / synthetic fixture for CPU CI),
supporting steady decode, nonuniform-KV decode, arbitrary batch sizes,
variable-length prefill, and mixed batches.
"""

from __future__ import annotations

import copy
import math
from typing import Callable

from sglang_simulator.afd.event_graph.costs import allows_zero_duration
from sglang_simulator.afd.modeling import create_adapter
from sglang_simulator.afd.modeling.cost_shapes import resolve_kv_cache_dtype
from sglang_simulator.afd.modeling.model_profiles import resolve_model_profile
from sglang_simulator.afd.native_config import NativeAFDConfig
from sglang_simulator.afd.pricing import DEFAULT_BACKEND_VERSION, LiveAICPricer
from sglang_simulator.afd.runner import run_step, simulate, step_summary
from sglang_simulator.time_predictor.base import (
    InferTimePredictor,
    ScheduleBatch,
    ScheduleRequest,
)

_BAD_PAR = ("pp_size", "dp_size", "attn_dp_size", "cp_size", "dcp_size")
_ZERO_REC = {"duration_ns": 0.0, "basis": "formula", "source": "idle_bucket"}
_WIRE_KINDS = frozenset(
    {"direct_A2F_message", "direct_F2A_message", "p2p", "dense_A2F", "dense_F2A"}
)
_STAGE_F_KINDS = frozenset(
    {
        "router_deepgemm_module",
        "routed_experts_local_combine",
        "all_gatherv",
        "reduce_scatterv",
        "ffn_all_gather",
        "ffn_reduce",
        "pack",
    }
)
_RANK_A_TAIL = frozenset(
    {"embedding", "stage_join", "final_norm", "logits_postprocess", "sampling"}
)
_GLOBAL_TAIL = frozenset({"lm_hidden_gather", "lm_head", "logits_exchange"})
_BYTE_FIELDS = (
    "bytes",
    "bytes_per_peer",
    "global_bytes",
    "per_rank_input_bytes",
    "local_bytes",
)


def ctx_attn_flops_ratio(reqs: list[ScheduleRequest]) -> float:
    if len(reqs) <= 1:
        return 1.0
    mp = sum(r.past_kv_length for r in reqs) / len(reqs)
    me = sum(r.extend_length for r in reqs) / len(reqs)
    avg = (2 * mp + me) * me * 0.5 * len(reqs)
    if avg <= 0:
        return 1.0
    act = sum(
        (2 * r.past_kv_length + r.extend_length) * r.extend_length * 0.5 for r in reqs
    )
    ratio = act / avg
    return ratio if ratio >= 0.4 else 1.0


def _extract_hf_config_dict(model) -> dict:
    hf = getattr(model, "hf_config", None)
    if hf is None:
        raise ValueError(
            "AFD_REQUEST_MODEL_PROFILE_MISMATCH: model.hf_config is required"
        )
    if isinstance(hf, dict):
        data = dict(hf)
    elif hasattr(hf, "to_dict") and callable(hf.to_dict):
        data = dict(hf.to_dict())
    else:
        data = {k: v for k, v in vars(hf).items() if not k.startswith("_")}
    for attr in ("hidden_size", "num_hidden_layers", "vocab_size"):
        val = getattr(model, attr, None)
        if val is not None:
            if data.get(attr) is None:
                data[attr] = val
            elif data[attr] != val:
                raise ValueError(
                    f"AFD_REQUEST_MODEL_PROFILE_MISMATCH: inconsistent {attr}"
                )
    for attr in ("num_attention_heads", "num_key_value_heads", "head_dim"):
        val = getattr(model, attr, None)
        if val is not None and data.get(attr) is None:
            data[attr] = val
    return data


def _rescale(base_shape: dict, rows: int, base_rows: int) -> dict:
    shape = copy.deepcopy(base_shape)
    for k in ("rows", "m", "global_rows"):
        if k in shape:
            shape[k] = rows
    if base_rows > 0 and rows != base_rows:
        ratio = rows / base_rows
        for field in _BYTE_FIELDS:
            if field in shape:
                shape[field] = max(1, round(shape[field] * ratio))
    return shape


class _DynamicStepProvider:
    """Per-(attention_rank, stage) cost provider for dynamic AFD serving steps."""

    def __init__(
        self, *, mapping, config, buckets, phase, price_op, price_ctx, synthetic
    ):
        self.mapping, self.config, self.synthetic, self.phase = (
            mapping,
            config,
            synthetic,
            phase,
        )
        self._price_op, self._price_ctx = price_op, price_ctx
        self._shapes = mapping.expected_shapes()
        self._kv_dtype = resolve_kv_cache_dtype(config, mapping.profile)
        self._layout, self._profile, self._buckets = (
            mapping.layout,
            mapping.profile,
            buckets,
        )
        self._btoks = {
            k: sum(r.extend_length for r in p + d) for k, (p, d) in buckets.items()
        }
        A, S = self._layout.attention_ranks, self._layout.stages
        self._stoks = {s: sum(self._btoks[(a, s)] for a in range(A)) for s in range(S)}
        self._ltoks = {a: sum(self._btoks[(a, s)] for s in range(S)) for a in range(A)}
        self._ttoks = sum(self._stoks.values())
        self._cache: dict[tuple, list[tuple[str, dict]]] = {}
        self.queries: list[dict] = []

    def has_cost(self, key: str) -> bool:
        return False

    def _slot(self, kind: str, meta: dict) -> list[tuple[str, dict]]:
        role, rank = meta.get("role"), meta.get("rank")
        layer, stage = meta.get("layer", 0), meta.get("stage", 0)
        ar = meta.get("A", rank if role == "A" else None)
        ck = (kind, role, rank, layer, stage, ar)
        if ck not in self._cache:
            self._cache[ck] = self._build(kind, meta, role, rank, layer, stage, ar)
        return self._cache[ck]

    def _price_attn_bucket(self, rank, layer, stage, meta):
        pre, dec = self._buckets[(rank, stage)]
        rows = self._btoks[(rank, stage)]
        if rows == 0:
            return [("idle", _ZERO_REC)]
        sr = self._layout.stage_rows
        ak = self._profile.attention_key(layer, self.mapping.attention_backend)
        out = []
        for k in self.mapping.resolve("attention_module", meta):
            if k != ak:
                out.append((k, self._price_op(k, _rescale(self._shapes[k], rows, sr))))
                continue
            if pre:
                mp = sum(r.past_kv_length for r in pre) / len(pre)
                me = sum(r.extend_length for r in pre) / len(pre)
                isl = max(1, round(mp + me))
                ctx_kw = {
                    "batch_size": len(pre),
                    "isl": isl,
                    "prefix": min(isl - 1, max(0, round(mp))),
                    "q_heads": self._profile.q_heads,
                    "kv_heads": self._profile.kv_heads,
                    "head_dim": self._profile.head_dim,
                    "kv_dtype": self._kv_dtype,
                    "imbalance_correction_scale": ctx_attn_flops_ratio(pre),
                }
                out.append(("context_attention", self._price_ctx(**ctx_kw)))
            if dec:
                sh = _rescale(self._shapes[k], len(dec), sr)
                sh["effective_kv"] = max(
                    1, round(sum(r.past_kv_length + 1 for r in dec) / len(dec))
                )
                out.append((k, self._price_op(k, sh)))
        return out

    def _build(self, kind, meta, role, rank, layer, stage, ar):
        sr, gsr = self._layout.stage_rows, self._layout.global_stage_rows
        if kind == "attention_module":
            return self._price_attn_bucket(rank, layer, stage, meta)
        if kind == "graph_replay_overhead":
            if role == "A" and self._ltoks.get(rank, 0) == 0:
                return [("idle", _ZERO_REC)]
            return [
                (k, self._price_op(k, self._shapes[k]))
                for k in self.mapping.resolve(kind, meta)
            ]
        if kind == "direct_group_startup":
            active = (
                self._btoks.get((rank, stage), 0)
                if role == "A"
                else self._stoks.get(stage, 0)
            )
            return (
                [("idle", _ZERO_REC)]
                if active == 0
                else [(kind, self._price_op(kind, self._shapes[kind]))]
            )
        if kind in _WIRE_KINDS:
            rows = self._btoks.get((ar, stage), 0)
            if rows == 0:
                return [("idle", _ZERO_REC)]
            k = f"p2p_{meta['direction']}" if kind == "p2p" else kind
            return [(k, self._price_op(k, _rescale(self._shapes[k], rows, sr)))]
        if kind in _STAGE_F_KINDS:
            toks = self._stoks.get(stage, 0)
            if toks == 0:
                return [("idle", _ZERO_REC)]
            out = []
            for k in self.mapping.resolve(kind, meta):
                br = self._shapes[k].get("rows", gsr) if k == "pack" else gsr
                tr = (
                    max(1, round(toks / self._layout.ffn_ranks))
                    if k == "pack"
                    else toks
                )
                sh = _rescale(self._shapes[k], tr, br)
                if k == "routed_experts_local_combine" and self.phase == "prefill":
                    sh["is_context"] = True
                out.append((k, self._price_op(k, sh)))
            return out
        if kind in _RANK_A_TAIL:
            toks = self._ltoks.get(rank, 0)
            if toks == 0:
                return [("idle", _ZERO_REC)]
            return [
                (
                    kind,
                    self._price_op(
                        kind,
                        _rescale(self._shapes[kind], toks, sr * self._layout.stages),
                    ),
                )
            ]
        if kind in _GLOBAL_TAIL:
            sh = _rescale(
                self._shapes[kind], max(1, self._ttoks), self._layout.batch_size
            )
            return [(kind, self._price_op(kind, sh))]
        toks = (
            self._stoks.get(stage, 0)
            if role == "F"
            else self._btoks.get((rank, stage), 0)
        )
        if toks == 0:
            return [("idle", _ZERO_REC)]
        br = gsr if role == "F" else sr
        return [
            (k, self._price_op(k, _rescale(self._shapes[k], toks, br)))
            for k in self.mapping.resolve(kind, meta)
        ]

    def quote(self, kind: str, **meta) -> int:
        recs = self._slot(kind, meta)
        self.queries.append({"kind": kind, **meta})
        return round(sum(r["duration_ns"] for _, r in recs))

    def event_components(self, event: dict) -> list[tuple[str, dict]]:
        kind, meta = self.mapping.event_call(event)
        actor = event["actor"]
        if actor.startswith(("A", "F")) and actor[1:].isdigit():
            meta["role"], meta["rank"] = actor[0], int(actor[1:])
        return self._slot(kind, meta)


class AFDTimePredictor(InferTimePredictor):
    """Single-process native AFD predictor for SGLang Simulator OFFLINE serving."""

    uses_virtual_event_time = True

    def __init__(
        self,
        model=None,
        hw=None,
        config=None,
        *,
        afd_config,
        database_path: str | None = None,
        database_mode: str = "SILICON",
        backend_version: str | None = None,
        hbm_bw_Bps: float | None = None,
        link_bw_Bps: float | None = None,
        fixture_duration_ns: float | None = None,
        write_events: bool = False,
        deployment_overrides: dict | None = None,
        pricer: LiveAICPricer | None = None,
        cost_provider: Callable[[str, dict], dict] | None = None,
        disaggregation_mode: str | None = None,
    ):
        super().__init__(model, hw, config)
        if disaggregation_mode not in (None, "null") or (
            config is not None
            and any((getattr(config, n, 1) or 1) > 1 for n in _BAD_PAR)
        ):
            raise ValueError("AFD_UNSUPPORTED_PARALLEL_SERVING_MODE")
        self.native = NativeAFDConfig.parse(afd_config)
        self.adapter = create_adapter("afd", routing=self.native.routing)
        self.write_events = bool(write_events)
        self.deployment_overrides = dict(deployment_overrides or {})
        self.hf_config = _extract_hf_config_dict(model)
        try:
            self.profile = resolve_model_profile({"model_config": self.hf_config})
        except (KeyError, ValueError) as exc:
            raise ValueError(f"AFD_REQUEST_MODEL_PROFILE_MISMATCH: {exc}") from exc
        if self.native.routing == "f-side" and not self.profile.supports_f_side:
            raise ValueError("AFD_REQUEST_MODEL_PROFILE_MISMATCH")
        if not self.profile.supports_attention_backend(self.native.attention_backend):
            raise ValueError("AFD_SIMULATOR_ATTENTION_PROFILE_UNSUPPORTED")
        if (
            self.profile.topk > self.profile.experts
            or self.profile.experts % self.native.ffn_ranks
        ):
            raise ValueError("AFD_REQUEST_EXPERT_PROFILE_MISMATCH")
        if self.profile.vocab % self.native.attention_ranks:
            raise ValueError("AFD_REQUEST_MODEL_PROFILE_MISMATCH")

        self._fixture_ns = (
            float(fixture_duration_ns) if fixture_duration_ns is not None else None
        )
        self._cost_provider, self._pricer = cost_provider, pricer
        if (
            self._pricer is None
            and self._cost_provider is None
            and self._fixture_ns is None
        ):
            if hw is None:
                raise ValueError(
                    "AFDTimePredictor requires hw, pricer, cost_provider, or fixture_duration_ns"
                )
            ver = (
                backend_version
                or getattr(config, "backend_version", None)
                or DEFAULT_BACKEND_VERSION
            )
            self._pricer = LiveAICPricer.from_system(
                hw.name,
                backend_version=ver,
                systems_paths=[database_path] if database_path else None,
                database_mode=database_mode,
                hbm_bw_Bps=hbm_bw_Bps,
                link_bw_Bps=link_bw_Bps,
            )

        self._placements: dict[str, tuple[int, int]] = {}
        self._last_offsets: dict[str, float] = {}
        self._last_summary: dict | None = None
        self.steps: list[dict] = []

    def _price_op(self, key: str, shape: dict) -> dict:
        if self._cost_provider is not None:
            return self._cost_provider(key, shape)
        if self._fixture_ns is not None:
            dur = 0.0 if allows_zero_duration(key, shape) else self._fixture_ns
            return {
                "shape": shape,
                "duration_ns": dur,
                "basis": "fixture",
                "source": "synthetic",
            }
        assert self._pricer is not None
        return self._pricer.price_op(key, shape)

    def _price_ctx(self, **kw) -> dict:
        if self._cost_provider is not None:
            return self._cost_provider("context_attention", kw)
        if self._fixture_ns is not None:
            return {
                "shape": kw,
                "duration_ns": self._fixture_ns,
                "basis": "fixture",
                "source": "synthetic",
            }
        assert self._pricer is not None
        return self._pricer.price_context_attention(**kw)

    def _deployment(self, batch_size: int, effective_kv: int) -> dict:
        cfg = self.adapter.template_config(
            batch_size=batch_size,
            effective_kv=effective_kv,
            ffn_ranks=self.native.ffn_ranks,
            attention_ranks=self.native.attention_ranks,
            stages=self.native.stages,
            attention_backend=self.native.attention_backend,
            model_config=self.hf_config,
        )
        cfg["native_config"] = copy.deepcopy(self.native.raw)
        if self._pricer is not None and self.native.routing == "direct":
            cfg["direct_link_bandwidth_Bps"] = self._pricer.link
        cfg.update(self.deployment_overrides)
        return cfg

    def _assign_buckets(self, reqs: list[ScheduleRequest], num_pre: int):
        A, S = self.native.attention_ranks, self.native.stages
        ids = [r.request_id or f"req-{i}" for i, r in enumerate(reqs)]
        active = set(ids)
        self._placements = {k: v for k, v in self._placements.items() if k in active}
        buckets = {(a, s): ([], []) for a in range(A) for s in range(S)}
        load = {(a, s): [0, 0] for a in range(A) for s in range(S)}
        pending = []
        for idx, (rid, req) in enumerate(zip(ids, reqs)):
            slot = self._placements.get(rid)
            if slot is None:
                pending.append((idx, rid, req))
                continue
            buckets[slot][0 if idx < num_pre else 1].append(req)
            load[slot][0] += max(1, req.extend_length)
            load[slot][1] += 1
        for idx, rid, req in pending:
            slot = min(load, key=lambda k: (load[k][0], load[k][1], k[0], k[1]))
            self._placements[rid] = slot
            buckets[slot][0 if idx < num_pre else 1].append(req)
            load[slot][0] += max(1, req.extend_length)
            load[slot][1] += 1
        return ids, buckets

    def predict_step(self, batches):
        if len(batches) != 1:
            raise ValueError("AFD_UNSUPPORTED_PARALLEL_SERVING_MODE")
        return 0.0 if batches[0].is_empty() else self.predict_infer_time(batches[0])

    def predict_stage_step(self, batches, *, pp_rank=0, pp_size=1):
        if pp_size > 1 or pp_rank != 0:
            raise ValueError("AFD_UNSUPPORTED_PARALLEL_SERVING_MODE")
        return self.predict_step(batches)

    def predict_infer_time(self, batch: ScheduleBatch) -> float:
        reqs = batch.reqs
        if not reqs:
            return 0.0
        phase = getattr(batch, "forward_phase", None) or (
            "decode" if batch.is_decode() else "prefill"
        )
        pc = getattr(batch, "prefill_count", None)
        num_pre = (
            (pc if pc is not None else sum(1 for r in reqs if r.extend_length > 1))
            if phase == "mixed"
            else (len(reqs) if phase == "prefill" else 0)
        )
        ids, buckets = self._assign_buckets(reqs, num_pre)
        A, S, syn = (
            self.native.attention_ranks,
            self.native.stages,
            self._fixture_ns is not None,
        )
        uniform = (
            phase == "decode"
            and len(reqs) % (A * S) == 0
            and all(r.extend_length == 1 for r in reqs)
            and len({r.past_kv_length for r in reqs}) == 1
            and len({len(dec) for _, dec in buckets.values()}) == 1
        )
        if uniform:
            cfg = self._deployment(len(reqs), reqs[0].past_kv_length + 1)
            mp = self.adapter.cost_mapping(cfg)
            doc = {
                "schema_version": 1,
                "fixture": syn,
                "deployment": cfg,
                "costs": {
                    k: self._price_op(k, s) for k, s in mp.expected_shapes().items()
                },
            }
            res, mode = simulate(doc, adapter=self.adapter), "homogeneous_decode"
        else:
            max_toks = max(
                1, max(sum(r.extend_length for r in p + d) for p, d in buckets.values())
            )
            if phase == "decode" and max_toks > self.native.stage_capacity:
                raise ValueError("AFD_DIRECT_BUFFER_CAPACITY")
            cfg = self._deployment(
                A * S * max_toks,
                max(1, max(r.past_kv_length + r.extend_length for r in reqs)),
            )
            if (
                self.native.routing == "direct"
                and max_toks > self.native.stage_capacity
            ):
                cfg["native_config"]["experimental_direct_stage_rows"] = max_toks
            prov = _DynamicStepProvider(
                mapping=self.adapter.cost_mapping(cfg),
                config=cfg,
                buckets=buckets,
                phase=phase,
                price_op=self._price_op,
                price_ctx=self._price_ctx,
                synthetic=syn,
            )
            res = run_step(
                self.adapter,
                prov,
                total_tokens=sum(r.extend_length for r in reqs),
                kind="conditional_serving_step",
            )
            mode = "dynamic_request_aware"

        samp = {
            e["actor"]: e["finish_ns"] for e in res["events"] if e["kind"] == "sampling"
        }
        end_ns = res["control_completion_ns"]
        self._last_offsets = {
            rid: samp.get(f"A{self._placements[rid][0]}", end_ns) / 1e9 for rid in ids
        }
        sm = step_summary(res, include_events=self.write_events)
        sm.update(
            phase=phase,
            execution_mode=mode,
            num_requests=len(reqs),
            total_tokens=sum(r.extend_length for r in reqs),
        )
        if self._pricer is not None:
            sm["price_cache_hits"] = self._pricer.cache_hits
            sm["price_cache_misses"] = self._pricer.cache_misses
        self._last_summary = sm
        self.steps.append({"phase": phase, "execution_mode": mode, "step_ns": end_ns})
        return end_ns / 1e9

    def completion_offsets(
        self, request_ids: list[str] | None = None, duration: float | None = None
    ) -> dict[str, float]:
        offsets = dict(self._last_offsets)
        if request_ids is not None and set(offsets) != set(request_ids):
            raise ValueError("AFD_REQUEST_COMPLETION_IDENTITIES_MISMATCH")
        if duration is not None:
            for val in offsets.values():
                if (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not math.isfinite(val)
                    or not 0 < val <= duration
                ):
                    raise ValueError("AFD_REQUEST_COMPLETION_OUTSIDE_STEP")
        return offsets

    def last_step_summary(self) -> dict | None:
        return copy.deepcopy(self._last_summary) if self._last_summary else None

    def get_metrics(self) -> dict:
        m = {
            "afd_steps": len(self.steps),
            "afd_capacity_fit": "unknown",
            "afd_service_accuracy_verified": False,
        }
        if self._pricer is not None:
            m["afd_price_cache_hits"] = self._pricer.cache_hits
            m["afd_price_cache_misses"] = self._pricer.cache_misses
        return m

    def reset_metrics(self) -> None:
        self.steps = []

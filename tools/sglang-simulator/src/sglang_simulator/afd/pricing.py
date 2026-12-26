"""Unified live AISimulate SDK boundary, cached op pricing, and analytical helpers."""

from __future__ import annotations

import importlib
import math
from collections import OrderedDict
from importlib.metadata import PackageNotFoundError, version

from sglang_simulator.spec.accelerator import AcceleratorInfo

DEFAULT_LAUNCH_NS = 3000
DEFAULT_BACKEND_VERSION = "0.5.14"
DEFAULT_CACHE_CAPACITY = 4096

_QUANT_ATTR = {
    "gemm": "GEMMQuantMode",
    "generation_attention": "KVCacheQuantMode",
    "context_attention": "KVCacheQuantMode",
    "moe": "MoEQuantMode",
}
_HOST_KEYS = frozenset(
    {"graph_replay_overhead", "ffn_step_submit", "trt_metadata", "attention_metadata"}
)
_ELEM_KEYS = frozenset(
    {
        "input_norm_first",
        "input_norm_residual",
        "post_attention_norm",
        "qk_norm_rope",
        "topk",
        "embedding",
        "final_norm",
        "logits_postprocess",
        "sampling",
        "stage_join",
    }
)
_COLL_KEYS = frozenset(
    {"lm_hidden_gather", "logits_exchange", "all_gatherv", "reduce_scatterv"}
)
_HBM_PATHS = (
    ("gpu", "mem_bw"),
    ("gpu", "hbm_bandwidth_Bps"),
    ("memory", "bandwidth_Bps"),
)
_LINK_PATHS = (
    ("node", "intra_node_bw"),
    ("node", "nvlink_bw"),
    ("interconnect", "nvlink_bandwidth_Bps"),
)


class AICSDK:
    """Lazy AISimulate SDK adapter returning unmodified latency & provenance."""

    def __init__(self, api="aisimulate"):
        if api not in ("auto", "aisimulate"):
            raise ValueError("AIC API must be 'aisimulate' (or 'auto')")
        self.api, self.package, self._handles = "aisimulate", "aisimulate", {}
        self.common = self.module("common")
        try:
            self.version = version(self.package)
        except PackageNotFoundError:
            self.version = "source checkout"

    def module(self, name):
        try:
            return importlib.import_module(f"{self.package}.sdk.{name}")
        except ModuleNotFoundError as exc:
            if exc.name == "aisimulate" or (
                exc.name and exc.name.startswith("aisimulate.")
            ):
                raise ImportError(
                    "Live AFD pricing requires optional dependency "
                    "'sglang-simulator[aisimulate]'"
                ) from exc
            raise

    def _handle(self, database, systems_path=None):
        key = (id(database), systems_path)
        if key not in self._handles:
            self._handles[key] = self.module("engine").EngineHandle.for_database(
                database, systems_path=systems_path
            )
        return self._handles[key]

    def database(self, system, backend, ver, *, systems_paths, database_mode):
        """Select an explicit store/version and an isolated mode when supported."""
        mod = self.module("perf_database")
        kw = dict(
            systems_paths=systems_paths,
            database_mode=database_mode,
            shared_layer=False,
        )
        view = getattr(mod, "get_database_view", None)
        if view is not None:
            return view(
                system,
                backend,
                ver,
                strict_provenance=True,
                allow_unlisted_version=True,
                **kw,
            )
        return mod.get_database(system, backend, ver, **kw)

    def query(self, database, kind, *, systems_path=None, **shape):
        """Return milliseconds and unmodified SDK provenance for one operation."""
        if kind not in _QUANT_ATTR:
            raise NotImplementedError(f"Unsupported AIC operation: {kind}")
        a = dict(shape)
        quant = getattr(getattr(self.common, _QUANT_ATTR[kind]), a.pop("quant"))
        lane_order = a.pop("lane_order", None)
        ops = self.module("operations")
        rt = dict(is_context=False, batch_size=1, s=1)
        if kind == "gemm":
            op = ops.GEMM(kind, 1, a.pop("n"), a.pop("k"), quant)
            rt["x"] = a.pop("m")
        elif kind in ("generation_attention", "context_attention"):
            opt = {"head_size": a.pop("head_size", 128)}
            if lane_order is not None:
                opt["lane_order"] = lane_order
            if kind == "generation_attention":
                op = ops.GenerationAttention(
                    kind, 1, a.pop("n"), a.pop("n_kv"), quant, **opt
                )
                rt.update(batch_size=a.pop("b"), s=a.pop("s"))
            else:
                fmha = getattr(
                    self.common.FMHAQuantMode, a.pop("fmha_quant", shape["quant"])
                )
                op = ops.ContextAttention(
                    kind, 1, a.pop("n"), a.pop("n_kv"), quant, fmha, **opt
                )
                rt.update(
                    is_context=True,
                    batch_size=a.pop("b"),
                    s=a.pop("s"),
                    prefix=a.pop("prefix", 0),
                    imbalance_correction_scale=a.pop("imbalance_correction_scale", 1.0),
                )
        else:
            rt["is_context"] = a.pop("is_context", False)
            op = ops.MoE(
                kind,
                1,
                a.pop("hidden_size"),
                a.pop("inter_size"),
                a.pop("topk"),
                a.pop("num_experts"),
                a.pop("moe_tp_size"),
                a.pop("moe_ep_size"),
                quant,
                a.pop("workload_distribution"),
                1,
                is_context=rt["is_context"],
                moe_backend=a.pop("moe_backend", None),
            )
            rt["x"] = a.pop("num_tokens")
        if a:
            raise NotImplementedError(f"Unsupported query options: {sorted(a)}")
        build_ops = self.module("engine").build_ops_json
        vals = self._handle(database, systems_path).evaluate_ops_json(
            build_ops([op]), **rt
        )
        if len(vals) != 1:
            raise ValueError("AIC returned an unexpected operation count")
        _, ms, _, src = vals[0]
        if not math.isfinite(ms) or ms <= 0:
            raise ValueError(f"AIC returned invalid latency: {ms}")
        return dict(
            latency_ms=ms,
            sdk_source=src,
            api=self.api,
            sdk_version=self.version,
            data_version=database.version,
            operation=kind,
            query=shape,
        )


def _nested_pos(obj, paths):
    for path in paths:
        cur = obj
        for part in path:
            cur = cur.get(part) if isinstance(cur, dict) else getattr(cur, part, None)
            if cur is None:
                break
        if isinstance(cur, (int, float)) and not isinstance(cur, bool) and cur > 0:
            return float(cur)
    return None


def resolve_system_bandwidths(db, system: str, *, hbm_bw_Bps=None, link_bw_Bps=None):
    """Resolve HBM and unidirectional link bandwidths (B/s) from SDK or spec."""
    spec = getattr(db, "system_spec", None)
    acc = AcceleratorInfo.find_by_hw_name(system)
    bw = (
        float(hbm_bw_Bps)
        if hbm_bw_Bps is not None
        else _nested_pos(spec, _HBM_PATHS) or (acc.hbm_io_bw if acc else None)
    )
    link = (
        float(link_bw_Bps)
        if link_bw_Bps is not None
        else _nested_pos(spec, _LINK_PATHS) or (acc.intra_node_bw if acc else None)
    )
    if bw is None or link is None:
        raise ValueError(
            f"Unable to resolve HBM/link bandwidth for system {system!r}; "
            "specify hbm_bw_Bps and link_bw_Bps explicitly"
        )
    return bw, link


def analytical_cost(
    key: str, s: dict, *, bw: float, link: float, launch=DEFAULT_LAUNCH_NS
):
    """Declared analytical formulas for auxiliary elementwise and transport ops."""
    if key == "direct_pack":
        pay = s["rows"] * (s["hidden"] * 2 + s["topk"] * 12)
        ns, eq = 6 * launch + 2 * pay / bw * 1e9, "6*launch + 2*payload/bw"
    elif key == "direct_combine":
        ns = 2 * launch + s["rows"] * s["hidden"] * (s["F"] * 2 + 10) / bw * 1e9
        eq = "2*launch + rows*hidden*(F*2+10)/bw"
    elif key == "pack":
        ns, eq = (
            2 * launch + 4 * s["rows"] * s["hidden"] / bw * 1e9,
            "2*launch + 2*payload/bw",
        )
    elif key == "direct_group_startup":
        ns, eq = float(s["alpha_ns"]), "alpha_ns once per grouped exchange"
    elif key in ("direct_A2F_message", "direct_F2A_message"):
        ns, eq = s["bytes"] / s["bandwidth_Bps"] * 1e9, "bytes/bandwidth_Bps*1e9"
    elif key in ("p2p_A2F", "p2p_F2A"):
        ns, eq = (
            10000.0 + s["bytes_per_peer"] / link * 1e9,
            "10000 + bytes_per_peer/link",
        )
    elif key in _COLL_KEYS:
        sz = (
            s["per_rank_input_bytes"]
            if key == "logits_exchange"
            else s["global_bytes"] / s["world"]
        )
        ns = (s["world"] - 1) * (10000.0 + sz / link * 1e9)
        eq = "(world-1)*(10000+chunk_bytes/link)"
    elif key in _HOST_KEYS:
        ns = 10000.0 if key in ("trt_metadata", "attention_metadata") else 5000.0
        eq = "declared host budget: 10000ns metadata, 5000ns replay/submit"
    elif key in _ELEM_KEYS:
        w = s.get("hidden", s.get("vocab", 0))
        ns, eq = (
            launch + s.get("rows", 1) * w * 6 / bw * 1e9,
            "launch + 6*rows*width/bw",
        )
    else:
        raise ValueError(f"No declared formula for {key}")
    return dict(
        shape=s,
        duration_ns=ns,
        basis="formula",
        equation=eq,
        source="Explicit unmeasured analytical assumption; no scale/offset fit",
    )


def _record_from_quote(shape: dict, quote: dict) -> dict:
    src = str(quote["sdk_source"]).lower()
    if src not in ("silicon", "sol", "empirical", "estimated"):
        raise ValueError(f"Unclassified SDK source: {src}")
    rec = dict(shape=shape, duration_ns=quote["latency_ms"] * 1e6, source=quote)
    if src == "silicon":
        rec.update(basis="interpolation", neighbors={"lookup": "public SDK silicon"})
    else:
        rec.update(basis="formula", equation=f"public SDK estimate ({src})")
    return rec


class LiveAICPricer:
    """Cached live AISimulate op pricer for standard MHA/GQA AFD models."""

    def __init__(
        self,
        sdk: AICSDK,
        db,
        *,
        bw: float,
        link: float,
        systems_path=None,
        max_cache=DEFAULT_CACHE_CAPACITY,
    ):
        self.sdk, self.db, self.bw, self.link = sdk, db, float(bw), float(link)
        self.systems_path, self.max_cache = systems_path, max(0, int(max_cache))
        self._cache: OrderedDict[tuple, dict] = OrderedDict()
        self.cache_hits = self.cache_misses = 0

    @classmethod
    def from_system(
        cls,
        system: str,
        *,
        backend_version: str = DEFAULT_BACKEND_VERSION,
        systems_paths=None,
        database_mode: str = "SILICON",
        hbm_bw_Bps=None,
        link_bw_Bps=None,
        sdk: AICSDK | None = None,
        max_cache: int = DEFAULT_CACHE_CAPACITY,
    ) -> LiveAICPricer:
        sdk = sdk or AICSDK()
        paths = list(systems_paths) if systems_paths else None
        if paths is None:
            fn = getattr(sdk.module("perf_database"), "get_systems_paths", None)
            paths = list(fn()) if fn is not None else None
        db = sdk.database(
            system,
            "sglang",
            backend_version,
            systems_paths=paths,
            database_mode=database_mode,
        )
        if db is None or getattr(db, "version", backend_version) != backend_version:
            raise ValueError(
                f"AFD live pricing requires SGLang data {backend_version!r} for {system!r}"
            )
        bw, link = resolve_system_bandwidths(
            db, system, hbm_bw_Bps=hbm_bw_Bps, link_bw_Bps=link_bw_Bps
        )
        return cls(
            sdk,
            db,
            bw=bw,
            link=link,
            systems_path=paths[0] if paths else None,
            max_cache=max_cache,
        )

    def _query(self, kind: str, args: dict) -> dict:
        ck = (
            kind,
            tuple(
                (k, tuple(v) if isinstance(v, list) else v)
                for k, v in sorted(args.items())
            ),
        )
        if self.max_cache > 0 and ck in self._cache:
            self.cache_hits += 1
            self._cache.move_to_end(ck)
            return self._cache[ck]
        self.cache_misses += 1
        q = self.sdk.query(self.db, kind, systems_path=self.systems_path, **args)
        if self.max_cache > 0:
            self._cache[ck] = q
            if len(self._cache) > self.max_cache:
                self._cache.popitem(last=False)
        return q

    def price_op(self, key: str, s: dict) -> dict:
        if key in ("qkv", "o", "router", "lm_head"):
            quant = (
                "bfloat16"
                if key in ("router", "lm_head") or s.get("recipe") == "BF16"
                else "fp8_static"
            )
            q = self._query(
                "gemm", {"m": s["m"], "n": s["n"], "k": s["k"], "quant": quant}
            )
        elif key in ("trtllm_decode", "fa3_decode", "triton_decode"):
            bf16 = s.get("recipe") == "BF16" or s.get("dtype") == "BF16"
            lane = "trtllm_mha" if key == "trtllm_decode" else s.get("backend", "fa3")
            args = {
                "b": s["rows"],
                "s": s["effective_kv"],
                "n": s["q_heads"],
                "n_kv": s["kv_heads"],
                "head_size": s["head_dim"],
                "quant": "bfloat16" if bf16 else "fp8",
                "lane_order": [lane],
            }
            q = self._query("generation_attention", args)
        elif key == "routed_experts_local_combine":
            bf16 = s.get("recipe") == "BF16"
            args = {
                "num_tokens": s["rows"],
                "hidden_size": s["hidden"],
                "inter_size": s["intermediate"],
                "topk": s["topk"],
                "num_experts": s["experts"],
                "moe_tp_size": 1,
                "moe_ep_size": s["ep"],
                "quant": "bfloat16" if bf16 else "fp8_block",
                "workload_distribution": "balanced",
                "is_context": bool(s.get("is_context", False)),
                "moe_backend": "TRITON" if bf16 else "DEEPGEMM",
            }
            q = self._query("moe", args)
        else:
            return analytical_cost(key, s, bw=self.bw, link=self.link)
        return _record_from_quote(s, q)

    def price_context_attention(
        self,
        *,
        batch_size: int,
        isl: int,
        prefix: int,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        kv_dtype: str,
        imbalance_correction_scale: float = 1.0,
    ) -> dict:
        quant = "bfloat16" if kv_dtype.lower() in ("bf16", "bfloat16") else "fp8"
        args = {
            "b": batch_size,
            "s": isl,
            "prefix": prefix,
            "n": q_heads,
            "n_kv": kv_heads,
            "head_size": head_dim,
            "quant": quant,
            "fmha_quant": quant,
            "imbalance_correction_scale": round(float(imbalance_correction_scale), 4),
        }
        shape = {
            "rows": batch_size,
            "isl": isl,
            "prefix": prefix,
            "dtype": kv_dtype.upper(),
        }
        return _record_from_quote(shape, self._query("context_attention", args))

    def build_cost_document(self, config: dict, adapter) -> dict:
        mapping = adapter.cost_mapping(config)
        if mapping.profile.uses_whole_attention_module:
            raise ValueError(
                "Live AISimulate AFD pricing supports standard MHA/GQA models; "
                f"whole-attention family {mapping.profile.family!r} requires explicit costs"
            )
        return {
            "schema_version": 1,
            "fixture": False,
            "deployment": config,
            "costs": {
                k: self.price_op(k, s) for k, s in mapping.expected_shapes().items()
            },
        }

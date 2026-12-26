"""Model-independent cost records with explicit invocation mapping.

The execution adapter supplies expected signatures and resolves each invocation
into non-overlapping record keys. No model, backend or rank defaults live here.
"""

import copy
import math

SINGLE_RANK_ZERO_COLLECTIVE_KEYS = frozenset(
    {
        "all_gatherv",
        "reduce_scatterv",
        "lm_hidden_gather",
        "logits_exchange",
        "ffn_all_gather",
        "ffn_reduce",
    }
)


def allows_zero_duration(key, shape):
    """Single-rank collectives (world == 1) are physical no-ops and allow 0 ns."""
    return (
        key in SINGLE_RANK_ZERO_COLLECTIVE_KEYS
        and isinstance(shape, dict)
        and shape.get("world") == 1
    )


def template(config, mapping):
    return {
        "schema_version": 1,
        "fixture": True,
        "deployment": copy.deepcopy(config),
        "costs": {
            key: {
                "shape": shape,
                "duration_ns": 10,
                "basis": "fixture",
                "source": "Synthetic control-test duration; not a benchmark",
            }
            for key, shape in mapping.expected_shapes().items()
        },
    }


class CostTable:
    def __init__(self, document, mapping):
        document = copy.deepcopy(document)
        schema = document["schema_version"]
        self.schema_version = schema
        if schema != 1 or type(document["fixture"]) is not bool:
            raise ValueError("AFD_COST_SCHEMA_UNSUPPORTED")
        self.config = document["deployment"]
        self.synthetic = document["fixture"]
        self.by = document["costs"]
        self.queries = []
        self.mapping = copy.deepcopy(mapping)
        expected = self.mapping.expected_shapes()
        optional = (
            self.mapping.optional_shapes()
            if hasattr(self.mapping, "optional_shapes")
            else {}
        )
        missing = expected.keys() - self.by.keys()
        extra = self.by.keys() - expected.keys() - optional.keys()
        if missing or extra:
            raise ValueError(
                "AFD_COST_KEYS_MISMATCH: no missing or unused costs allowed"
            )
        active = dict(expected)
        for key, shape in optional.items():
            if key in self.by:
                active[key] = shape
        self._shapes = active
        for key, shape in active.items():
            record = self.by[key]
            ns = record["duration_ns"]
            min_ns = 0 if allows_zero_duration(key, shape) else 1
            if (
                isinstance(ns, bool)
                or not isinstance(ns, (int, float))
                or not math.isfinite(ns)
                or ns < min_ns
            ):
                raise ValueError(f"AFD_COST_INVALID: {key}")
            if (
                record["shape"] != shape
                or not isinstance(record["source"], (str, dict))
                or not record["source"]
            ):
                raise ValueError(f"AFD_COST_SHAPE_OR_SOURCE_MISMATCH: {key}")
            basis = record["basis"]
            if basis not in (
                ("fixture",)
                if self.synthetic
                else ("exact", "interpolation", "formula")
            ):
                raise ValueError(f"AFD_COST_BASIS_INVALID: {key}")
            if basis == "interpolation" and not record.get("neighbors"):
                raise ValueError(f"AFD_COST_INTERPOLATION_NEIGHBORS_MISSING: {key}")
            if basis == "formula" and not record.get("equation"):
                raise ValueError(f"AFD_COST_FORMULA_MISSING: {key}")

    def has_cost(self, key: str) -> bool:
        return key in self.by

    def components(self, kind, **metadata):
        keys = list(self.mapping.resolve(kind, metadata))
        if not keys or len(set(keys)) != len(keys):
            raise ValueError(f"AFD_COST_COMPONENTS_INVALID: {kind}")
        if any(key not in self.by for key in keys):
            raise ValueError(f"AFD_COST_QUERY_MISSING: {kind}")
        return [(key, self.by[key]) for key in keys]

    def event_components(self, event):
        kind, metadata = self.mapping.event_call(event)
        return self.components(kind, **metadata)

    def quote(self, kind, **metadata):
        records = self.components(kind, **metadata)
        self.queries.append(dict(kind=kind, **metadata))
        return round(sum(record["duration_ns"] for _, record in records))

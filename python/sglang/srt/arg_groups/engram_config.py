"""Values of --engram-config; its help says what each one means. Stdlib only:
server-argument resolution imports it without torch."""

import dataclasses
from typing import Any, Dict, Optional
from urllib.parse import urlsplit


class EngramPlacement:
    GPU = "gpu"
    CPU = "cpu"
    ALL = (GPU, CPU)


class EngramReplication:
    NONE = "none"
    PER_NODE = "per_node"
    GROUP_SHARDS = "group_shards"
    ALL = (NONE, PER_NODE, GROUP_SHARDS)


class EngramLookup:
    AUTO = "auto"
    ALL_REDUCE = "all_reduce"
    REDUCE_SCATTER = "reduce_scatter"
    ALL_TO_ALL = "all_to_all"
    PEER_READ = "peer_read"
    ALL = (AUTO, ALL_REDUCE, REDUCE_SCATTER, ALL_TO_ALL, PEER_READ)
    # Read as AUTO.
    COLLECTIVE = "collective"


def cols_per_rank(columns: int, tp_size: int) -> Optional[int]:
    """Hash columns each TP rank owns when they divide evenly, else None."""
    return columns // tp_size if columns % tp_size == 0 else None


def _choice(default: str, choices: tuple):
    return dataclasses.field(default=default, metadata={"choices": choices})


@dataclasses.dataclass(frozen=True)
class EngramPoolConfig:
    store_url: str = ""
    world_size: int = 0
    contribute: bool = True
    timeout_seconds: int = 1800
    executor: str = "mte"

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "EngramPoolConfig":
        fields = {f.name: f for f in dataclasses.fields(cls)}
        if not isinstance(raw, dict) or any(
            k not in fields or type(v) is not type(fields[k].default)
            for k, v in raw.items()
        ):
            raise ValueError("--engram-config: invalid pool fields or types")
        config = cls(**raw)
        if config.executor not in ("mte", "aicpu"):
            raise ValueError("--engram-config: pool.executor must be 'mte' or 'aicpu'")
        if config.world_size < 0 or config.timeout_seconds <= 0:
            raise ValueError(
                "--engram-config: pool world_size must be nonnegative and timeout_seconds positive"
            )
        if (config.world_size or not config.contribute) and not config.store_url:
            raise ValueError(
                "--engram-config: cross-instance pools require pool.store_url"
            )
        if config.store_url:
            endpoint = urlsplit(config.store_url)
            if endpoint.scheme != "tcp" or not endpoint.hostname or not endpoint.port:
                raise ValueError(
                    "--engram-config: pool.store_url must be tcp://host:port"
                )
        return config


@dataclasses.dataclass(frozen=True)
class EngramConfig:
    placement: str = _choice(EngramPlacement.GPU, EngramPlacement.ALL)
    replication: str = _choice(EngramReplication.NONE, EngramReplication.ALL)
    lookup: str = _choice(EngramLookup.AUTO, EngramLookup.ALL)
    # Replication group_shards only: the GPU count of the servers sharing the
    # tables, and a directory all of them see, empty for each deployment.
    group_size: int = 0
    group_store: str = ""
    pool: Optional[EngramPoolConfig] = None
    # placement cpu only: back the tables with this file or dev-dax char device
    # (a DAX/CXL region) instead of anonymous host memory. The whole TP group
    # maps one file, each table at its own aligned offset.
    table_path: str = ""

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "EngramConfig":
        raw = dict(raw)
        pool = EngramPoolConfig.from_dict(raw.pop("pool")) if "pool" in raw else None
        if raw.get("lookup") == EngramLookup.COLLECTIVE:
            raw = {**raw, "lookup": EngramLookup.AUTO}
        fields = {f.name: f for f in dataclasses.fields(cls)}
        choices = {n: f.metadata["choices"] for n, f in fields.items() if f.metadata}
        invalid = [
            f"{k}={v!r}"
            for k, v in raw.items()
            if k not in fields
            or (k in choices and v not in choices[k])
            or (k not in choices and type(v) is not type(fields[k].default))
        ]
        if invalid:
            raise ValueError(
                f"--engram-config: invalid {', '.join(invalid)}; choices: {choices}"
            )
        config = cls(**raw, pool=pool)
        if pool is not None:
            if config.placement != EngramPlacement.CPU:
                raise ValueError("--engram-config: pool requires NPU host offload")
            if config.replication == EngramReplication.GROUP_SHARDS or (
                config.replication == EngramReplication.PER_NODE
                and (pool.world_size or not pool.contribute)
            ):
                raise ValueError(
                    "--engram-config: an explicit pool topology requires replication 'none'"
                )
        if config.table_path and config.replication == EngramReplication.GROUP_SHARDS:
            raise ValueError(
                "--engram-config: 'table_path' is not supported with replication "
                "'group_shards', whose slices are shared through 'group_store'."
            )
        if config.table_path and pool is not None:
            raise ValueError(
                "--engram-config: 'table_path' and 'pool' are both ways to back the "
                "tables outside local memory; choose one."
            )
        if config.replication == EngramReplication.GROUP_SHARDS:
            if config.lookup not in (EngramLookup.AUTO, EngramLookup.PEER_READ):
                raise ValueError(
                    "--engram-config: replication 'group_shards' reads the shards "
                    "in place; lookup must be 'auto' or 'peer_read'."
                )
            if config.group_size <= 0 or not config.group_store:
                raise ValueError(
                    "--engram-config: replication 'group_shards' needs 'group_size', "
                    "the GPU count of the servers sharing the tables, and "
                    "'group_store', a directory all of them see, empty for each "
                    "deployment."
                )
            return dataclasses.replace(config, lookup=EngramLookup.PEER_READ)
        if config.group_size or config.group_store:
            raise ValueError(
                "--engram-config: 'group_size' and 'group_store' apply to "
                "replication 'group_shards' only."
            )
        if config.table_path and config.placement != EngramPlacement.CPU:
            raise ValueError(
                "--engram-config: 'table_path' backs the host tables; it needs "
                "placement 'cpu'."
            )
        if (
            config.lookup == EngramLookup.PEER_READ
            and config.placement != EngramPlacement.GPU
        ):
            raise ValueError(
                "--engram-config: lookup 'peer_read' reads GPU shards; it needs "
                "placement 'gpu'."
            )
        if (
            config.replication == EngramReplication.PER_NODE
            and config.placement != EngramPlacement.CPU
        ):
            raise ValueError(
                "--engram-config: replication 'per_node' needs placement 'cpu'."
            )
        return config

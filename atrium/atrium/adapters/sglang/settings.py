# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adapter-local startup settings; imports read no environment.

atrium/service/settings.py handles the service's command line and profiles;
it is unrelated to this adapter's settings despite sharing the module name.
"""
import dataclasses
import math
import os

from atrium.mover.names import CONNECT_TIMEOUT_ENV

NIC_ENV = "ATRIUM_SGL_NIC_DEVICES"
OFF_ENV = "ATRIUM_OFF"
GATHER_ENV = "ATRIUM_SGL_HOST_COPY_GATHER"
RANK_READY_REMATCH_ENV = "ATRIUM_SGL_RANK_READY_REMATCH"


def _one(value):
    return value == "1"


def _not_zero(value):
    return value != "0"


def _positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("expected finite positive seconds")
    return seconds


def _stage_n(value):
    """``<stage>:<n>`` (n >= 1) or None."""
    if not value:
        return None
    stage, n = (int(x) for x in value.split(":"))
    if stage < 0 or n < 1:
        raise ValueError("expected <stage>:<n> with n >= 1")
    return stage, n


def _host_map(value):
    """``all``, ``off`` or ``socket`` (ATRIUM_SGL_P_TIER_HOST_MAP)."""
    if value not in ("all", "off", "socket"):
        raise ValueError("expected all, off or socket")
    return value


class _Registry:
    @classmethod
    def read(cls, name, env=None):
        return cls.parse(name, cls.raw(name, env))

    @classmethod
    def raw(cls, name, env=None):
        variable, default, _ = cls._options[name]
        return (os.environ if env is None else env).get(variable, default)

    @classmethod
    def parse(cls, name, value, convert=None):
        variable, _, parser = cls._options[name]
        try:
            return (convert or parser)(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{variable}: {value!r} is invalid") from exc

    @classmethod
    def variable(cls, name):
        return cls._options[name][0]

    @classmethod
    def default(cls, name):
        return dataclasses.field(default_factory=lambda: cls.read(name))


class _Settings(_Registry):
    """Settings whose defaults are part of the existing adapter HELLO."""


class ExecutorSettings(_Registry):
    """Executor extensions appear in the HELLO only when set."""
    _options = {"rank_ready_rematch": (RANK_READY_REMATCH_ENV, "0", _one)}


class RankSettings(_Settings):
    _options = {
        "owner_boot": ("ATRIUM_SGL_OWNER_BOOT", "0", _one),
        "admit_timeout_s": ("ATRIUM_SGL_ADMIT_TIMEOUT_S", "2.0", float),
        "service_timeout_s": ("ATRIUM_SGL_SERVICE_TIMEOUT_S", "60", float),
        "degrade_grace_s": ("ATRIUM_SGL_DEGRADE_GRACE_S", "60", float),
        "req_log": ("ATRIUM_SGL_REQ_LOG", "1", _not_zero),
        "d_req_log": ("ATRIUM_SGL_D_REQ_LOG", "0", _one),
        "stats_every_s": ("ATRIUM_SGL_STATS_S", "30", float),
        "switch_interval_us": ("ATRIUM_SGL_SWITCH_INTERVAL_US", "0", int),
        "hit_prefix": ("ATRIUM_SGL_HIT_PREFIX", "0", _one),
        "read_at_pick": ("ATRIUM_SGL_READ_AT_PICK", "0", _one),
    }


class LayoutSettings(_Settings):
    _options = {"kv_format": ("ATRIUM_SGL_KV_FORMAT", "", str)}


class DecodeSettings(_Settings):
    _options = {
        "deficit_s": ("ATRIUM_D_DEFICIT_S", "0.05", float),
        "late_ns": ("ATRIUM_D_LATE_US", "500", lambda value: int(float(value) * 1e3)),
        "loop_stats": ("ATRIUM_D_LOOP_STATS", "0", _one),
        "word_zero_stats": ("ATRIUM_D_WORD_ZERO_STATS", "0", _one),
        "clash_trace": ("ATRIUM_CLASH_TRACE", "0", _one),
        "yield": ("ATRIUM_D_YIELD", "0", _one),
        "local_room": ("ATRIUM_D_LOCAL_ROOM", "0", _one),
        "land_adopt": ("ATRIUM_D_LAND_ADOPT", "0", _one),
        "land_lend": ("ATRIUM_D_LAND_LEND", "0", _one),
        "yield_admit_wait": ("ATRIUM_D_YIELD_ADMIT_WAIT", "0", _one),
        "yield_read_end": ("ATRIUM_D_YIELD_READ_END", "0", _one),
        "room_edge": ("ATRIUM_D_ROOM_EDGE", "0", _one),
    }


class NicSettings(_Settings):
    _options = {
        "devices": (NIC_ENV, "", str),
        "arena_numa": ("ATRIUM_ARENA_NUMA", "", lambda value: int(value) if value else None),
        "gid_index": ("ATRIUM_SGL_NIC_GID_INDEX", None, lambda value: value),
        "lock": ("ATRIUM_SGL_NIC_LOCK", None, lambda value: value),
        "native_dir": ("TRTLLM_ATRIUM_NATIVE_DIR", None, lambda value: value),
        "lock_s": ("ATRIUM_SGL_NIC_LOCK_S", "120", float),
        "connect_timeout_s": (CONNECT_TIMEOUT_ENV, "",
                              lambda value: float(value.strip()) if value.strip() else None),
        "tls": ("ATRIUM_SGL_NIC_TLS", "rc,cuda_copy,self", str),
        "init_retries": ("ATRIUM_SGL_NIC_INIT_RETRIES", "2", lambda value: int(value or 0)),
        "progress_us": ("ATRIUM_SGL_NIC_PROGRESS_US", "", str),
    }


class ProbeSettings(_Settings):
    _options = {
        "connect_timeout_s": (CONNECT_TIMEOUT_ENV, "0", lambda value: float(value or 0) or 30.0),
        "reprobe_s": ("ATRIUM_SGL_NIC_REPROBE_S", "2", lambda value: float(value or 2)),
        "reprobe_total_s": ("ATRIUM_SGL_NIC_REPROBE_TOTAL_S", "10", lambda value: float(value or 0)),
    }


class SelfTestSettings(_Settings):
    _options = {
        "check_free": ("ATRIUM_DSELF_CHECK_FREE", None, _one),
        "frac": ("ATRIUM_DSELF_FRAC", "0.5", float),
        "log_s": ("ATRIUM_DSELF_LOG_S", "10", float),
        "any_mode": ("ATRIUM_DSELF_ANY_MODE", None, _one),
    }


class ConnectorSettings(_Settings):
    @staticmethod
    def executor_requested(env=None):
        """Use the engine's own opt-in syntax without adding an engine setting to the adapter HELLO."""
        value = (os.environ if env is None else env).get("SGLANG_PP_EXECUTOR_MODE", "0")
        return (value or "0").strip().lower() in ("1", "true", "yes", "on")

    _options = {
        "role": ("ATRIUM_ROLE", "", str.strip),
        "service": ("ATRIUM_SERVICE", "", str.strip),
        "service_addr_file": ("ATRIUM_SERVICE_ADDR_FILE", "", str.strip),
        "off": (OFF_ENV, "0", _one),
        "name": ("ATRIUM_NAME", None, lambda value: value),
        "model": ("ATRIUM_SGL_MODEL", None, lambda value: value),
        "arena_gib": ("ATRIUM_SGL_ARENA_GIB", "0", float),
        "arena_gib_by_rank": ("ATRIUM_SGL_ARENA_GIB_BY_RANK", "", str),
        "mover": ("ATRIUM_SGL_MOVER", "1", _not_zero),
        "export_epoch": ("ATRIUM_SGL_EXPORT_EPOCH", "0", _one),
        "grouped_regions": ("ATRIUM_SGL_GROUPED_REGIONS", "0", _one),
        "tp_gen": ("ATRIUM_SGL_TP_GEN", "0", _one),
        "d_read_pins": ("ATRIUM_SGL_D_READ_PINS", "0", _one),
        "log_dir": ("ATRIUM_LOG_DIR", "", str),
    }


class PrefillSettings(_Settings):
    _options = {
        "tp_ctx": ("ATRIUM_SGL_TP_CTX", "0", _one),
        "ascending_slots": ("ATRIUM_SGL_ASCENDING_SLOTS", "0", _one),
        "lockstep_idle_s": ("ATRIUM_SGL_LOCKSTEP_IDLE_S", "0.02", _positive_seconds),
        "load_deadline_s": ("ATRIUM_SGL_LOAD_DEADLINE_S", "30", float),
        "load_fence": ("ATRIUM_SGL_LOAD_FENCE", "1", _one),
        "wait_timing": ("ATRIUM_SGL_P_WAIT_TIMING", "1", _one),
        "gate_wait_ms": ("ATRIUM_SGL_GATE_WAIT_MS", "0", float),
        "gate_wait_queue": ("ATRIUM_SGL_GATE_WAIT_QUEUE", "4", int),
        "fast_match": ("ATRIUM_SGL_P_FAST_MATCH", "1", _one),
        "retain": ("ATRIUM_SGL_P_RETAIN", "0", _one),
        "land_thread": ("ATRIUM_SGL_P_LAND_THREAD", "0", _one),
        "native_post": ("ATRIUM_SGL_P_NATIVE_POST", "0", _one),
        "staged_admit": ("ATRIUM_SGL_P_STAGED_ADMIT", "0", _one),
        "grant_at_pick": ("ATRIUM_SGL_P_GRANT_AT_PICK", "0", _one),
        "grant_trace": ("ATRIUM_SGL_P_GRANT_TRACE", "0", _one),
        "grant_early": ("ATRIUM_SGL_P_GRANT_EARLY", "0", _one),
        "read_ahead": ("ATRIUM_SGL_P_READ_AHEAD", "0", _one),
        "lead_pick_read": ("ATRIUM_SGL_P_LEAD_PICK_READ", "0", _one),
        "lead_claim_shortfall": ("ATRIUM_SGL_P_LEAD_CLAIM_SHORTFALL", "0", _one),
        "stall_dump_ms": ("ATRIUM_SGL_P_STALL_DUMP_MS", "0", lambda value: max(0.0, float(value or 0))),
        "grant_wait_ms": ("ATRIUM_SGL_P_GRANT_WAIT_MS", "25", lambda value: max(0.0, float(value or 25))),
        "void_recompute": ("ATRIUM_SGL_P_VOID_RECOMPUTE", "0", _one),
        "load_watchdog": ("ATRIUM_SGL_P_LOAD_WATCHDOG", "0", _one),
        "fail_group_every": ("ATRIUM_SGL_P_FAIL_GROUP_EVERY", "0", lambda value: max(0, int(value or 0))),
        "fail_pick_every": ("ATRIUM_SGL_P_FAIL_PICK_EVERY", "0", lambda value: max(0, int(value or 0))),
        "checksum": ("ATRIUM_SGL_CHECKSUM", "0", lambda value: max(0, int(value or 0))),
        "checksum_corrupt": ("ATRIUM_SGL_CHECKSUM_CORRUPT", "", _stage_n),
        "checksum_d": ("ATRIUM_SGL_CHECKSUM_D", "0", _one),
        "checksum_d_corrupt": ("ATRIUM_SGL_CHECKSUM_D_CORRUPT", "0", lambda value: max(0, int(value or 0))),
        "tier": ("ATRIUM_SGL_P_TIER", "0", _one),
        "tier_floor": ("ATRIUM_SGL_P_TIER_FLOOR", "0.10", float),
        "tier_slice_mib": ("ATRIUM_SGL_P_TIER_SLICE_MIB", "32", int),
        "tier_gbs": ("ATRIUM_SGL_P_TIER_GBS", "1.0", float),
        "tier_per_pass": ("ATRIUM_SGL_P_TIER_PER_PASS", "16", int),
        "tier_peers": ("ATRIUM_SGL_P_TIER_PEERS", "0", _one),
        "tier_grant": ("ATRIUM_SGL_P_TIER_GRANT", "0", _one),
        "tier_chain": ("ATRIUM_SGL_P_TIER_CHAIN", "0", _one),
        "tier_sid_words": ("ATRIUM_SGL_P_TIER_SID_WORDS", "0", _one),
        "tier_host_map": ("ATRIUM_SGL_P_TIER_HOST_MAP", "all", _host_map),
        "pool_file_dir": ("ATRIUM_SGL_P_POOL_FILE_DIR", "", str),
    }


class MoverSettings(_Settings):
    _options = {
        "nic_rails": ("ATRIUM_SGL_NIC_RAILS", "1", lambda value: int(value or 1)),
        "gather": (GATHER_ENV, "0", _one),
        "nic_write_agent": ("ATRIUM_SGL_NIC_WRITE_AGENT", "0", _one),
        "nic_posters": ("ATRIUM_SGL_NIC_POSTERS", "1", lambda value: int(value or 1)),
        "nic_probe": ("ATRIUM_SGL_NIC_PROBE", "1", _not_zero),
        "arena_alloc": ("ATRIUM_SGL_ARENA_ALLOC", "hostalloc", str),
        "arena_populate_threads": ("ATRIUM_SGL_ARENA_POPULATE_THREADS", "16", lambda value: int(value or 0)),
        "arena_mirror": ("ATRIUM_SGL_ARENA_MIRROR", "1", _not_zero),
        "gather_mib": ("ATRIUM_SGL_HOST_COPY_GATHER_MIB", "64", int),
        "scatter_threads": ("ATRIUM_SGL_HOST_COPY_SCATTER_THREADS", "2", int),
        "gather_ctas": ("ATRIUM_SGL_HOST_COPY_GATHER_CTAS", "4", int),
    }


class DemotionSettings(_Settings):
    _options = {
        "nic_demote_gbs": ("ATRIUM_SGL_NIC_DEMOTE_GBS", "0", lambda value: float(value or 0)),
        "nic_demote_slice_mib": ("ATRIUM_SGL_NIC_DEMOTE_SLICE_MIB", "32", int),
        "nic_demote_timeout_s": ("ATRIUM_SGL_NIC_DEMOTE_TIMEOUT_S", "60", float),
        "nic_demote_overlap": ("ATRIUM_SGL_NIC_DEMOTE_OVERLAP", "0", _one),
        "host_copy_slice_mib": ("ATRIUM_SGL_HOST_COPY_SLICE_MIB", "64", int),
        "host_copy_gbs": ("ATRIUM_SGL_HOST_COPY_GBS", "0", lambda value: float(value or 0)),
    }


class NotifySettings(_Settings):
    _options = {"native": ("ATRIUM_NOTIFY_NATIVE", "1", _not_zero)}


#: the prefixes of this adapter's own variables: one set in the environment that no row here reads is reported so
OWN_PREFIXES = ("ATRIUM_SGL_", "ATRIUM_D_")


def snapshot(env=None):
    """The settings in effect in this process, for its hello's ``settings``:
    {variable: [value, source]} of every row of these registries, the environment's
    value ("env") or the row's default ("default"; None where two rows of one variable differ, or a row has none;
    an executor row only when set), and every variable of this adapter's prefixes set in the environment that no row
    reads ("unread"). A service with --profile compares them with the profile's rank values
    (service/ranksettings.py)."""
    env = os.environ if env is None else env
    defaults = {}
    for cls in _Settings.__subclasses__():
        for variable, default, _ in cls._options.values():
            defaults[variable] = default if defaults.get(variable, default) == default else None
    out = {v: [env[v], "env"] if v in env else [d, "default"] for v, d in sorted(defaults.items())}
    out.update((v, [env[v], "env"]) for v, _, _ in ExecutorSettings._options.values() if v in env)
    for v in sorted(env):
        if v.startswith(OWN_PREFIXES) and v not in out:
            out[v] = [env[v], "unread"]
    return out

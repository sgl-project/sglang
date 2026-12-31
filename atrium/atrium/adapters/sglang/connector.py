# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SGLang plugin entry point of the atrium adapter (``sglang.srt.plugins``: ``atrium = ...connector:register``), and
the only module of the adapter that imports SGLang.

Every SGLang process loads the plugin; the hooks only act in scheduler processes. ``ATRIUM_ROLE`` (per server) picks
the hook set: ``gen`` (a decode rank) -> ``decode.install``; ``ctx`` (a prefill pipeline stage) ->
``prefill.register`` plus a ``Scheduler.__init__`` AFTER hook that builds the rank and calls ``prefill.install``.
Without a service address, with ``ATRIUM_OFF=1`` or another role nothing is registered (plain SGLang).

``rank_for(scheduler)`` builds this process's one ``SglRank`` in ``Scheduler.__init__`` (heavy work is fine there):
its capability record (``caps.read``: the parallel context's reads), the KV layout from the scheduler's pools, the
mover (NIXL agent, pools registered; a decode rank's host arena), the ``RankConfig``; it starts the pool thread and
prints the ``[ATRIUM_SGL] hello`` line a launcher can count, and the capability line. A decode rank that cannot be
built leaves its process plain SGLang (the failure in the log); a prefill stage stops its server (below).

The stages of a prefill server of several start all or none. Every stage exchanges with the others twice over the
stages' CPU group (``stage_exchange``), whatever happened on it before: first its KV buffers (every stage's make the
whole block's bytes) and its GPU (stage 0's names the server), then whether it can start (rank built, prefill hooks
installed). A stage that failed fails the server's start on every stage: none says hello, so the service never has
part of a group, and no stage waits in an exchange another one does not reach. Every stage then stops the server
(``stop_server``, raising out of ``Scheduler.__init__``): a prefill configured for atrium (``enabled``) never serves as
plain SGLang, whose own radix cache would make an atrium arm partly native.

Names: a prefill stage ``<ATRIUM_NAME>.ctx<g>.pp<k>`` (``g``: the GPU of the server's stage 0, so two servers of one
node differ; the group: ``<ATRIUM_NAME>.ctx<g>``), a decode rank ``<ATRIUM_NAME>.gen.<GPU>``; ``ATRIUM_NAME`` defaults
to the host name and must differ between nodes.

Variables: ``ATRIUM_ROLE`` ctx|gen; ``ATRIUM_SERVICE`` (tcp://host:port) or ``ATRIUM_SERVICE_ADDR_FILE`` (the file
the service writes its address to); ``ATRIUM_LOG_DIR`` (a log file per rank); ``ATRIUM_OFF=1``; ``ATRIUM_NAME``
(name prefix, default the host name); ``ATRIUM_SGL_ARENA_GIB`` (a decode rank's host arena, default 0: none) and
``ATRIUM_SGL_ARENA_GIB_BY_RANK`` (``"<rank name>=GiB,..."``: these ranks' arenas instead, e.g. a node's ranks on the
socket that also runs the client); ``ATRIUM_SGL_MOVER=0`` (no mover: the directory still tracks, holds and drops, a
prefill server reads nothing); ``ATRIUM_SGL_MODEL`` / ``ATRIUM_SGL_KV_FORMAT`` (fingerprint labels, default from the
server arguments / the pool).
"""

import collections
import logging
import os
import re
import traceback
import types
from typing import List, Optional

from atrium.platform import fatal, topology

from . import caps as C
from .layout import SglKvLayout, layout_from_pools
from .layoutdocs import hello_layouts
from .localroom import LocalRoom
from .pagepool import band_pages, full_band
from .rank import LOG, RankConfig, SglRank
from .settings import OFF_ENV, ConnectorSettings, DecodeSettings, ExecutorSettings, PrefillSettings, RankSettings
from .yieldcache import engage as engage_yield

__all__ = ["build_rank", "enabled", "group_of", "install", "member_pages", "prefill_engine", "rank_for",
           "rank_name", "register", "role", "service_address", "stage_exchange", "StartFailure", "stop_server"]

_RANK: Optional[tuple] = None  # (rank or None,) once built: one scheduler per process
#: the plugin entry's refusals in this process (an SGLang without a hook target the role needs: ``install``); also the
#: process recorder's counter sglang_install_refused with metrics on, and the entry's REFUSED line
STATS = collections.Counter()
#: this process is a stage of a prefill server of several (read before anything stage-specific can fail): it takes
#: part in both start-up exchanges whatever happens on it
_STAGED = False
#: the exit code of a prefill configured for atrium whose SGLang lacks a hook target (``install``, at plugin load)
EXIT_CODE = 78


def role() -> str:
    return ConnectorSettings.read("role")


def engine_flag(name):
    from sglang.srt.environ import envs

    option = getattr(envs, name, None)
    return option is not None and option.get()


def service_address() -> str:
    """``tcp://host:port``, or ``file:<path>`` of the service's address file; "" when neither is set."""
    addr = ConnectorSettings.read("service")
    if addr:
        return addr
    path = ConnectorSettings.read("service_addr_file")
    return f"file:{path}" if path else ""


def enabled() -> bool:
    return not ConnectorSettings.read("off") and role() in ("ctx", "gen") and bool(service_address())


def _base() -> str:
    return ConnectorSettings.read("name") or topology.host_name()


def rank_name(role_: str, index: int, server: int = 0) -> str:
    """ctx stage ``index`` of the server whose stage 0 runs on GPU ``server``: ``<name>.ctx<server>.pp<index>`` (its
    group: ``group_of``, led by stage 0); gen: ``<name>.gen.<GPU>`` (``index``: the CUDA ordinal)."""
    return f"{_base()}.ctx{int(server)}.pp{int(index)}" if role_ == "ctx" else f"{_base()}.gen.{int(index)}"


def group_of(name: str) -> str:
    """The group of the pipeline stage named ``name``: its name without the stage suffix ``.pp<k>``."""
    m = re.fullmatch(r"(.*)\.pp\d+", name)
    return m.group(1) if m else f"{name}.group"


# ---- what is read from SGLang (tests replace these) ----
def _parallel():
    from sglang.srt.runtime_context import get_parallel

    return get_parallel()


def _gpu_id() -> int:
    import torch

    if torch.cuda.is_available():
        return int(torch.cuda.current_device())
    from sglang.srt.runtime_context import get_device

    return int(get_device().gpu_id or 0)


def prefill_engine():
    """What the prefill side needs of SGLang (``prefill.PrefillAgent``): its abort check, the external hit marker, the
    cache linker's base class and pool name, and the parallel context."""
    from sglang.srt.disaggregation.utils import is_aborted
    from sglang.srt.managers import scheduler as sm
    from sglang.srt.mem_cache.hicache_storage import PoolName
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import ExternalCacheHitMarker, UnifiedCacheLinker

    return types.SimpleNamespace(is_aborted=is_aborted, ExternalCacheHitMarker=ExternalCacheHitMarker,
                                 UnifiedCacheLinker=UnifiedCacheLinker, PoolName=PoolName, parallel=sm.get_parallel)


def prefill_chain_engine():
    """The selected native chain's external engine capability, loaded only at startup."""
    from .chainboot import HANDOVER

    try:
        from sglang.srt.mem_cache.unified_cache.unified_cache_handover import LOCAL_HANDOVER_CAPABILITY
    except ImportError as error:
        raise ValueError(f"native chain tier requires engine capability {HANDOVER}") from error
    import torch

    engine = prefill_engine()
    engine.local_handover_capability = LOCAL_HANDOVER_CAPABILITY
    engine.torch = torch
    return engine


def _mode(scheduler) -> str:
    mode = getattr(scheduler, "disaggregation_mode", None)
    return str(getattr(mode, "value", mode))


def _model(scheduler) -> str:
    name = ConnectorSettings.read("model")
    if name:
        return name
    args = scheduler.server_args
    return os.path.basename(str(args.model_path).rstrip("/"))


def layout_of(scheduler, stage: int, nstages: int) -> SglKvLayout:
    kv = scheduler.token_to_kv_pool_allocator.get_kvcache()
    draft = getattr(getattr(scheduler, "draft_worker", None), "primary_draft_kv_pool", None)
    return layout_from_pools(kv, draft, model=_model(scheduler), tpb=int(scheduler.page_size), stage=stage,
                             nstages=nstages, model_config=getattr(scheduler, "model_config", None))


def member_pages(scheduler, layout):
    """A context member's KV storage and each layout group's binding in it (its sub-pool: free and total pages)."""
    from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

    from .pagegroups import bind_groups

    storage = kv_storage_of(scheduler.req_to_token_pool, scheduler.token_to_kv_pool_allocator)
    return storage, bind_groups(layout, storage)


def context_member_engine(scheduler):
    """The engine's retained TP group and loaded projections, read only during opt-in startup."""
    runner = scheduler.tp_worker.model_runner
    return types.SimpleNamespace(group=C.context_group(_parallel()),
        projections=lambda: {i: layer.self_attn.qkv_proj for i, layer in enumerate(runner.model.get_layers())},
        window=lambda: runner.model.get_attention_sliding_window_size())


def engine_window(scheduler) -> int:
    """The engine's attention sliding window in tokens (the hello's window group ``window``)."""
    return int(scheduler.tp_worker.model_runner.model.get_attention_sliding_window_size())


def member_exchange(group):
    """A private CPU group; background ballots must not race the engine's request-broadcast ordering."""
    import torch
    import torch.distributed as dist

    from .memberwire import TensorExchange

    wakes = dist.new_group(ranks=list(group.ranks), backend="gloo", use_local_synchronization=True)
    bit = torch.ones(1, dtype=torch.int32, device="cpu")
    private = dist.new_group(ranks=list(group.ranks), backend="gloo", use_local_synchronization=True)
    exchange = TensorExchange(private, len(group.ranks))
    exchange({"warmup": True})
    def send(requested):
        bit.fill_(int(requested))
        dist.send(bit, dst=group.ranks[0], group=wakes)

    def receive():
        dist.recv(bit, group=wakes)
        return bool(bit[0])
    return exchange, send if group.rank_in_group else None, receive if not group.rank_in_group else None


def stage_exchange(scheduler, mine: dict) -> List[dict]:
    """Every pipeline stage's ``mine``, in stage order, over the stages' CPU group. Every stage calls it as often and
    in the same order (twice, from ``Scheduler.__init__``: module doc), whatever happened on it before."""
    return list(scheduler.pp_group.all_gather_object(dict(mine)))


def _failed(every: List[dict]) -> str:
    """The stages of an exchange that cannot start, and why ("": none)."""
    return "; ".join(f"stage {k}: {x['why']}" for k, x in enumerate(every) if x.get("why"))


def _make_mover(layout: SglKvLayout, device: int, role_: str, name: str, *, epoch=None):
    """The rank's mover, opened (NIXL agent on this GPU's rail, pools registered; gen: the host arena)."""
    from .mover import SglMover

    mover = SglMover(layout, device, role_, name=name, epoch=epoch)
    try:
        mover.open(arena_bytes=int(arena_gib(name) * (1 << 30)) if role_ == "gen" else 0)
    except Exception:
        if epoch is not None:
            mover.close(invalidate=False)
        raise
    return mover


def arena_gib(name: str) -> float:
    """A decode rank's host arena in GiB: its entry in ATRIUM_SGL_ARENA_GIB_BY_RANK, else ATRIUM_SGL_ARENA_GIB."""
    gib = ConnectorSettings.raw("arena_gib") or 0
    field = "arena_gib"
    for item in ConnectorSettings.read("arena_gib_by_rank").split(","):
        k, _, v = item.partition("=")
        if k.strip() == name:
            gib, field = v, "arena_gib_by_rank"
    return ConnectorSettings.parse(field, gib, float)


def _channel_factory(address: str, name: str, cfg: RankConfig):
    """The rank's channel to the service, made on its pool thread: the address (a file's waited for) and the
    deployment token its hello carries (``cfg.token``: the launcher's, else the one the address file names; a file
    whose token is not the launcher's is another deployment's and raises)."""
    def make():
        from atrium.service.client import ZmqChannel, env_token, resolve_service

        addr, cfg.token = resolve_service(address, token=env_token())
        return ZmqChannel(addr, name)

    return make


def build_rank(scheduler, role_: str, *, stage: int = 0, nstages: int = 1, device: int = 0, index: int = 0,
               name: Optional[str] = None, address: str = "", channel_factory=None, make_mover=None,
               start: bool = True, caps: Optional[C.Capabilities] = None, group_bufs: Optional[List[dict]] = None,
               server: Optional[int] = None, export_epoch: bool | None = None, group_pages=None, **rank_kw) -> SglRank:
    """One rank for ``scheduler`` from its pools (tests may build several ranks). A pipeline
    stage's whole block is every stage's buffers (``group_bufs``, from the first start-up exchange); ``server``: the
    GPU of its server's stage 0 (default its own). The opt-in epoch word belongs to the physical process."""
    want_epoch = ConnectorSettings.read("export_epoch") if export_epoch is None else export_epoch
    name = name or rank_name(role_, stage if role_ == "ctx" else device, device if server is None else server)
    layout = layout_of(scheduler, stage, nstages)
    grouped = len(layout.groups) > 1
    if grouped and not ConnectorSettings.read("grouped_regions"):
        raise ValueError("window KV groups require grouped page ownership before joining the service (a decode rank: "
                         f"{ConnectorSettings.variable('grouped_regions')}=1)")
    caps = caps or RankConfig(role=role_, name=name, host="", device=device, nstages=nstages).capabilities()
    if caps.gen_instance:
        raise ValueError("attention-TP decode members need the leader's claim answers and drop orders applied on "
                         "every member at one lockstep point, which is not wired yet")
    if RankSettings.read("owner_boot"):
        C.require_owner_reader(max(nstages, caps.stages))
    if want_epoch:
        C.require_epoch_reader(max(nstages, caps.stages))
    kv_logical = 0
    if role_ == "ctx" and caps.group:
        if group_bufs is None:
            raise ValueError("a stage of a prefill server of several needs every stage's buffers (group_bufs)")
        kv_logical = sum(int(b) for bufs in group_bufs for b in bufs.values())
    alloc = scheduler.token_to_kv_pool_allocator
    band = full_band(alloc)
    if role_ == "gen" and not hasattr(band, "free_page_ids"):  # the keeper returns pages by id
        raise RuntimeError(f"allocator {type(band).__name__} has no free_page_ids")
    groups = logical = None
    if grouped:  # (each group's pages from its own band: the outer allocator reports the smaller one)
        logical = {g.lg: g.page_bytes for g in layout.groups}
        documents = hello_layouts(layout, logical)
        pages = {0: int(band.available_size()) // int(alloc.page_size),
                 1: int(alloc.swa_attn_allocator.available_size()) // int(alloc.page_size)}
        win = engine_window(scheduler)
        groups = [{"lg": g.lg, "window": win if g.lg else None, "page_bytes": int(g.page_bytes),
                   "num_slots": pages[g.lg], "tpb": int(layout.tpb), "pools": []} for g in layout.groups]
        free_pages, page_bytes = pages[0], logical[0]
    else:
        documents = hello_layouts(layout, {0: kv_logical or layout.page_bytes})
        free_pages, page_bytes = int(alloc.available_size()) // int(alloc.page_size), layout.page_bytes
    mover, epoch = None, None
    use_mover = ConnectorSettings.read("mover")
    # (ATRIUM_SGL_P_TIER_PEERS: the word and hold slots of its tier's pulls, which its mover exports and checks
    # its fetches with; its linker reads unchecked, as without export epochs)
    tier = C.tier_on(caps)
    fetch = role_ == "ctx" and tier and PrefillSettings.read("tier_peers")
    chain = tier and PrefillSettings.read("tier_chain")
    if tier:
        if not (want_epoch or fetch):
            raise ValueError("ATRIUM_SGL_P_TIER=1 requires landing generations: "
                             "ATRIUM_SGL_P_TIER_PEERS=1 or ATRIUM_SGL_EXPORT_EPOCH=1")
        physical = band_pages(band, alloc.page_size)
        hold_slots = physical  # legacy pulls own at least one physical page, including pending pulls
        if chain:
            stage_pages = tuple(group_pages or (physical,))
            common = min(stage_pages)
            hold_slots = common  # (each landed or pending pull owns at least one of the common pages)
    if want_epoch or fetch:
        if not use_mover:
            v = ConnectorSettings.variable("export_epoch") if want_epoch else PrefillSettings.variable("tier_peers")
            raise ValueError(f"{v} requires the NIXL mover")
        from .exportepoch import process_epoch

        n = band_pages(band, alloc.page_size)  # (a claimed hold owns a page)
        # (read_at_pick on a decode rank: a word per page, checked per page read: PageWords)
        words = role_ == "gen" and not caps.gen_instance and RankSettings.read("read_at_pick")
        words = words or chain and C.tier_sid_words(caps)  # (a chain tier page's word holds its SID: ptierchain.py)
        epoch = process_epoch(hold_slots if tier else n, n + 2 if words else 0)
    log_dir = ConnectorSettings.read("log_dir")
    fatal.set_identity(log_dir, name)  # (before any transfer: a stop's reason goes to the rank's log directory)
    if use_mover:
        make = make_mover or _make_mover
        mover = make(layout, device, role_, name) if epoch is None else make(layout, device, role_, name, epoch=epoch)
    cfg = RankConfig(role=role_, name=name, host=topology.host_name(), device=device, address=address,
                     rank=index, stage=stage, nstages=nstages, group=group_of(name), tpb=layout.tpb,
                     page_bytes=page_bytes, kv_logical=kv_logical, num_pages=free_pages,
                     fingerprint=layout.fingerprint(), kv_bufs=layout.kv_bufs(), caps=caps, layouts=documents,
                     groups=groups, logical=logical,
                     log_path=os.path.join(log_dir, f"rank-{name}.log") if log_dir else "", report_settings=True)
    rank = SglRank(cfg, channel_factory or _channel_factory(address, name, cfg), mover=mover,
                   epoch=epoch if want_epoch else None, **rank_kw)
    if chain:
        rank.tier_stage_pages, rank.tier_common_pages = stage_pages, common
        rank.tier_lead_claim = C.lead_claim(caps)  # (ATRIUM_SGL_P_LEAD_PICK_READ: leadclaim.py, every stage)
        rank.lead_claim_shortfall = C.lead_claim_shortfall(caps)  # (ATRIUM_SGL_P_LEAD_CLAIM_SHORTFALL: stage 0)
    if fetch:
        rank.tier_export, rank.tier_fetch = epoch, True
    rank.gather_stats = getattr(mover, "gather_stats", None)  # (SglMover; the tests' movers have none)
    if role_ == "gen" and DecodeSettings.read("yield"):  # (before the hello: it declares d_yield)
        if not getattr(scheduler.tree_cache, "disable", False):  # (decode.attach leaves the keeper inert)
            raise RuntimeError(f"{DecodeSettings.variable('yield')}=1 needs the decode radix cache off "
                               "(--disable-radix-cache): with it on the keeper is inert and no demotion would start")
        rank.yields = engage_yield(alloc, rank, int(alloc.page_size), rank.say,
                                   admit_wait=DecodeSettings.read("yield_admit_wait"),
                                   read_end=DecodeSettings.read("yield_read_end"))
    if role_ == "gen" and DecodeSettings.read("local_room"):  # (its keeper's offered pages, decode.attach binds them)
        if rank.epoch is not None and not DecodeSettings.read("yield"):
            rank.local = LocalRoom(rank)
        else:
            rank.say(f"{DecodeSettings.variable('local_room')}=1 idle: it needs export epochs "
                     f"(ATRIUM_SGL_EXPORT_EPOCH=1) and {DecodeSettings.variable('yield')} off")
    if role_ == "gen" and not caps.gen_instance and DecodeSettings.read("room_edge"):  # (before decode.attach)
        rank.room_edge()
    rank.layout = layout
    if role_ == "ctx" and grouped:  # (each group's free pages from its own band; FREE carries both)
        def free_fn():
            rank.note_window_free(int(alloc.swa_attn_allocator.available_size()) // int(alloc.page_size))
            return int(band.available_size()) // int(alloc.page_size)

        rank.free_fn = free_fn
    elif role_ == "ctx":  # (a decode rank's keeper reports its pool every round; a prefill stage reads the allocator)
        rank.free_fn = lambda: int(alloc.available_size()) // int(alloc.page_size)
    arena = mover.arena if mover is not None else None
    rank.hello_line = (
        f"hello role={role_} stage={stage}/{nstages} rank={index} device={device} pages={free_pages} "
        f"page_bytes={page_bytes} block_bytes={cfg.block_bytes} bufs={len(layout.spans)} "
        f"ix={sum('ix.' in sp.key for sp in layout.spans)} layers={layout.start_layer}+{layout.layer_num} "
        f"draft={int(layout.draft)} fmt={layout.kv_format} fp={cfg.fingerprint} alloc={type(alloc).__name__} "
        f"mover={'off' if mover is None else 'on'} arena_slots={arena['slots'] if arena else 0} service={address}")
    if role_ == "gen" and RankSettings.read("hit_prefix"):
        from .genland import attach as attach_lander

        attach_lander(rank, scheduler)  # (before its first hello, which declares what SGLang took)
    if start:
        start_rank(rank)
    return rank


#: variables this adapter read under another name before (set, they are not read any more: said at start)
RENAMED = {"ATRIUM_NIC_CONNECT_TIMEOUT_S": "TRTLLM_ATRIUM_NIC_CONNECT_TIMEOUT_S",
           "ATRIUM_NATIVE_DIR": "TRTLLM_ATRIUM_NATIVE_DIR", "ATRIUM_D_FORECAST_S": "ATRIUM_D_DEFICIT_S"}


def renamed_set(env=os.environ) -> List[str]:
    """The old names among ``env``'s variables, each with the name read now."""
    return [f"{old} is not read (its name is {new})" for old, new in RENAMED.items() if old in env]


def start_rank(rank: SglRank) -> None:
    """Start the pool thread (it says hello to the service) and print the line a launcher counts, the capability
    record with the switches that engage here, and the variables set under a name this adapter no longer reads."""
    line, rank.hello_line = rank.hello_line, None
    rank.start()
    rank.say(line)
    capabilities = C.summary(rank.caps, os.environ)
    if rank.grant_at_pick and rank.epoch is not None:
        capabilities += "; declares: admit_at_pick=1,export_epoch=1,hold_slots=1"
    rank.say("capabilities: " + capabilities)
    for w in renamed_set():
        rank.say(f"WARNING: {w}")


def _build(scheduler, start: bool) -> Optional[SglRank]:
    r = role()
    want = "prefill" if r == "ctx" else "decode"
    if _mode(scheduler) != want:
        print(f"{LOG} ATRIUM_ROLE={r} on a scheduler in mode {_mode(scheduler)!r}"
              + ("" if r == "ctx" else ": plain SGLang"), flush=True)  # (a prefill stops: _after_init_ctx)
        return None
    global _STAGED
    device = _gpu_id()
    par = _parallel()
    caps, place = C.read(par, r, device)
    want_epoch = ConnectorSettings.read("export_epoch")
    if want_epoch:
        C.require_epoch_reader(C.pipeline(par)[1])
    # Parse all switches before opening resources; start_rank prints the same summary after startup.
    C.summary(caps, os.environ)
    if r == "ctx" and caps.head_slices:
        from .memberstart import build

        return build(scheduler, caps, place, device, service_address(), start=start)
    kw = dict(stage=place.stage, nstages=caps.stages, device=device, index=place.index, address=service_address(),
              caps=caps, export_epoch=want_epoch)
    if not (r == "ctx" and caps.group):
        return build_rank(scheduler, r, start=start, **kw)
    _STAGED = True
    mine = {"bufs": None, "gpu": device, "why": ""}
    try:
        mine["bufs"] = layout_of(scheduler, place.stage, caps.stages).kv_bufs()
        if C.tier_on(caps) and PrefillSettings.read("tier_chain"):
            alloc = scheduler.token_to_kv_pool_allocator
            band = full_band(alloc)
            mine["pages"] = band_pages(band, alloc.page_size)
    except Exception as e:  # noqa: BLE001 - every stage hears of it in the exchange
        mine["why"] = f"{type(e).__name__}: {e}"
    every = stage_exchange(scheduler, mine)
    bad = _failed(every)
    if bad:
        raise RuntimeError(f"the server's stages do not start atrium ({bad})")
    if C.tier_on(caps) and PrefillSettings.read("tier_chain"):
        kw["group_pages"] = [x["pages"] for x in every]
    return build_rank(scheduler, r, start=False, group_bufs=[x["bufs"] for x in every], server=every[0]["gpu"], **kw)


def rank_for(scheduler, start: bool = True) -> Optional[SglRank]:
    """This process's rank (built and started at the first call, from ``Scheduler.__init__``); None when it could not
    be built: the engine then runs natively and the failure is in the log."""
    global _RANK
    if _RANK is None:
        try:
            _RANK = (_build(scheduler, start),)
        except Exception as e:  # noqa: BLE001 - a decode runs plain SGLang, a prefill stops (_after_init_ctx)
            print(f"{LOG} rank not built ({type(e).__name__}: {e})" + ("" if role() == "ctx" else ": plain SGLang")
                  + f"\n{traceback.format_exc()}", flush=True)
            _RANK = (None,)
    return _RANK[0]


def _after_init_ctx(result, scheduler, *args, **kwargs):
    from . import prefill

    rank = rank_for(scheduler, start=False)
    if rank is not None and rank.hello_line is None:  # (started already)
        return None
    if rank is not None and rank.caps.head_slices:
        start_rank(rank)
        return
    why = "" if rank is not None else "its rank was not built"
    if rank is not None:
        try:
            if rank.cfg.owner_boot:
                prefill.install(scheduler, rank, rank.mover, owner_boot=True)
            else:
                prefill.install(scheduler, rank, rank.mover)
        except Exception as e:  # noqa: BLE001 - the server stops after the exchange
            why = f"prefill hooks not installed ({type(e).__name__}: {e})"
            rank.say(f"{why}\n{traceback.format_exc()}")
    if _STAGED:  # the server's stages start all or none (module doc)
        bad = _failed(stage_exchange(scheduler, {"why": why}))
        if bad and not why:
            why = f"another stage cannot start ({bad})"
    if why:  # (after the exchange: every stage stops, none says hello)
        stop_server(why)
    _pool_file(rank)
    start_rank(rank)
    return None


def _pool_file(rank: SglRank) -> None:
    """ATRIUM_SGL_P_POOL_FILE_DIR: this stage's KV pool exists (the scheduler is built), so the device host daemon of
    its GPU may take the GPU's free memory now: its pool file says so (platform/poolfile.py), before the hello. Nothing
    here waits for the daemon; a file that cannot be written leaves the daemon without memory."""
    directory = PrefillSettings.read("pool_file_dir")
    if not directory:
        return
    try:
        from atrium.platform import poolfile, topology
        from atrium.platform.cudart import cuda_rt, gpu_identity

        rt, device = cuda_rt(), rank.cfg.device
        uuid, bus = gpu_identity(device, rt)
        err, free, _ = rt.cudaMemGetInfo()  # (this thread's current device: the stage's)
        if err != rt.cudaError_t.cudaSuccess:
            raise RuntimeError(f"cudaMemGetInfo: {err}")
        pages = rank.mover.num_pages if rank.mover is not None else 0
        info = {"stage": int(rank.cfg.stage), "gpu_uuid": uuid, "pci_bus_id": bus, "free_bytes": int(free),
                "pool_pages": int(pages), "pid": os.getpid()}
        rank.say(f"pool file {poolfile.write(directory, topology.host_name(), rank.cfg.stage, info)}: GPU {device} "
                 f"({uuid}), {int(free) / (1 << 30):.1f} GiB free, {pages} pool pages")
    except Exception as e:  # noqa: BLE001 - the daemon of this GPU joins without memory; the stage serves
        rank.say(f"WARNING: no pool file in {directory} ({type(e).__name__}: {e}): the device host daemon of this "
                 f"GPU joins without memory")


class StartFailure(RuntimeError):
    """A prefill stage configured for atrium cannot start it (``stop_server``)."""


def stop_server(why) -> None:
    """A prefill stage configured for atrium that cannot start it: raise out of ``Scheduler.__init__``. SGLang's
    ``run_scheduler_process`` builds the scheduler inside its ``try`` and stops the server as for any failed scheduler:
    SIGQUIT to the parent it captured at start (which kills the process tree), then exit 1."""
    print(f"{LOG} CRITICAL: {why}: atrium not started on this server; stopping the server", flush=True)
    raise StartFailure(why)


class _Recorder:
    """A hook registry that only records the targets (``install``'s check before the real registration)."""

    def __init__(self):
        self.targets: List[str] = []

    def register(self, target, fn, kind) -> None:
        self.targets.append(target)


def resolves(target: str, params: tuple = ()) -> bool:
    """``target`` (``package.module.Class.attr``, or ``package.module.function``) exists in this SGLang: its longest
    importable module prefix, then the attributes; ``params`` checks leading names and keyword-only names after ``*``.
    """
    import importlib

    parts = target.split(".")
    for i in range(len(parts) - 1, 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        try:
            for p in parts[i:]:
                obj = getattr(obj, p)
        except AttributeError:
            return False
        if not callable(obj):
            return False
        if params:
            import inspect

            try:
                parameters = inspect.signature(obj).parameters
                names = tuple(parameters)
            except (TypeError, ValueError):
                return False
            split = params.index("*") if "*" in params else len(params)
            return (names[:split] == tuple(params[:split]) and all(
                name in parameters and parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
                for name in params[split + 1:]))
        return True
    return False


def missing_targets(hook_type) -> List[str]:
    """The required hook targets of this role that this SGLang lacks (the decode loop's timing targets only lose a
    measurement: not required), and on the decode side the preallocation rule its deficit count calls."""
    from .decode import LOOP_TARGETS, NEED_FORMS, PREALLOC_RULE, REQUIRED_TARGETS, SIGNATURES
    from .prefill import SIGNATURES as PREFILL_SIGNATURES
    from .prefilltier import tier_signatures
    from .chainretry import SIGNATURES as CHAIN_SIGNATURES

    rec = _Recorder()
    _install(rec, hook_type)
    signatures = SIGNATURES if role() == "gen" else {**PREFILL_SIGNATURES, **tier_signatures(resolves), **CHAIN_SIGNATURES}
    if role() == "ctx" and ExecutorSettings.read("rank_ready_rematch") and C.executor_requested():
        from . import ppreplay

        signatures = {**signatures, ppreplay.INIT: ppreplay.SIGNATURE}
    optional = set(LOOP_TARGETS.values()) - set(REQUIRED_TARGETS)
    out = set()
    for t in rec.targets:
        if t in optional:
            continue
        want = signatures.get(t, ())
        if not resolves(t, want):
            out.add(f"{t}({', '.join(want)}, ...)" if want else t)
    if role() == "gen":
        out.update(f"{t}({', '.join(p)}, ...)" for t, p in PREALLOC_RULE.items() if not resolves(t, p))
        if not any(resolves(t, p) for t, p in NEED_FORMS.items()):
            out.add(" or ".join(f"{t}({', '.join(p)}, ...)" for t, p in NEED_FORMS.items()))
    return sorted(out)


def install(registry, hook_type) -> bool:
    """Register this role's hooks on ``registry``; False (nothing registered) when atrium is not enabled here, or
    when this SGLang lacks a hook target the role needs: atrium never runs with part of its hooks (inert, or worse);
    a decode runs as plain SGLang, says why, and the service never hears from it; a prefill exits (``EXIT_CODE``)."""
    if not enabled():
        return False
    missing = missing_targets(hook_type)
    if missing:
        ctx = role() == "ctx"
        print(f"{LOG} CRITICAL: this SGLang lacks hook targets the {role()} role needs: {missing}; atrium needs an "
              f"SGLang build with the APIs its hooks use: not started, "
              + (f"stopping the server ({EXIT_CODE})" if ctx else "plain SGLang"), flush=True)
        if ctx:  # (at plugin load SGLang's loader passes a SystemExit on: the launching process exits first)
            raise SystemExit(EXIT_CODE)
        return False
    _install(registry, hook_type)
    return True


def _refuse_memory_release(orig, manager, *args, **kwargs):
    from .decode import keeper

    k = keeper()
    if k is None or k.rank is None:
        return orig(manager, *args, **kwargs)
    from sglang.srt.managers.io_struct import ReleaseMemoryOccupationReqOutput

    message = "release_memory_occupation is unsupported while Atrium export epoch validation is enabled"
    logging.getLogger("atrium.sglang.decode").warning("atrium decode: %s", message)
    return ReleaseMemoryOccupationReqOutput(success=False, message=message)


RECEIVER = "sglang.srt.managers.scheduler_components.request_receiver"


def _before_init_members(registry, hook_type, scheduler, *args, **kwargs):
    """Parallel config is published now; plugin discovery itself precedes that publication."""
    try:
        members = C.read(_parallel(), "ctx", 0)[0].head_slices
    except ValueError as exc:
        scheduler._atrium_member_refusal = str(exc)
        return
    if not members:
        return
    from . import prefill

    signatures = prefill.member_signatures()
    missing = [target for target, params in signatures.items() if not resolves(target, params)]
    if missing:
        scheduler._atrium_member_refusal = "member hook targets missing: " + ", ".join(missing)
        return
    if _rpc_ingress():
        scheduler._atrium_member_refusal = "the engine reads RPCs from a second socket the members' input poll misses"
        return
    expected = prefill.register_members(registry, hook_type)
    registry.apply_hooks()
    missing = [target for target, hook in expected if not _member_hook_applied(target, hook)]
    if missing:
        scheduler._atrium_member_refusal = "member hooks did not attach: " + ", ".join(missing)


def _rpc_ingress():
    """The engine's receiver also reads RPCs from ``recv_from_rpc``: the members' joint input poll (``memberidle``)
    watches the tokenizer socket alone, so such an engine is refused rather than left to wait outside it."""
    import importlib

    try:
        receiver = importlib.import_module(RECEIVER).SchedulerRequestReceiver
    except (ImportError, AttributeError):
        return False
    return "recv_from_rpc" in receiver._pull_raw_reqs.__code__.co_names


def _member_hook_applied(target, hook):
    """The engine skips patched targets: verify its actual wrapper chain, not just its registration list."""
    import pkgutil

    try:
        current = pkgutil.resolve_name(target)
    except (ImportError, AttributeError):
        return False
    while current is not None:
        if any(cell.cell_contents is hook for cell in (getattr(current, "__closure__", None) or ())):
            return True
        current = getattr(current, "__wrapped__", None)
    return False


def window_storage(worker):
    from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

    requests, allocator, _ = worker.get_memory_pool()
    return kv_storage_of(requests, allocator)


def _install(registry, hook_type) -> None:
    if role() == "gen":
        from . import decode

        decode.install(registry, hook_type, rank_factory=rank_for, resolve=resolves,
                       export_epoch=ConnectorSettings.read("export_epoch"), memory_release=_refuse_memory_release)
    else:
        from . import prefill

        if PrefillSettings.read("tp_ctx"):
            import functools

            registry.register("sglang.srt.managers.scheduler.Scheduler.__init__",
                              functools.partial(_before_init_members, registry, hook_type), hook_type.BEFORE)
        registry.register("sglang.srt.managers.scheduler.Scheduler.__init__", _after_init_ctx, hook_type.AFTER)
        prefill.register(registry, hook_type, resolve=resolves)
        if ExecutorSettings.read("rank_ready_rematch") and C.executor_requested():
            from . import ppreplay

            registry.register(ppreplay.INIT, ppreplay.after_init, hook_type.AFTER)


def register():
    if not enabled():
        print(f"{LOG} plugin loaded, off (ATRIUM_OFF={os.environ.get(OFF_ENV, '')!r} "
              f"ATRIUM_ROLE={role()!r} service={service_address()!r}): plain SGLang", flush=True)
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if install(HookRegistry, HookType):
        print(f"{LOG} plugin registered role={role()} pid={os.getpid()} service={service_address()}", flush=True)
        return
    STATS["install_refused"] += 1
    _count("sglang_install_refused")
    print(f"{LOG} plugin REFUSED role={role()} pid={os.getpid()} service={service_address()}: no hook registered "
          f"(install_refused={STATS['install_refused']}), plain SGLang", flush=True)


def _count(name: str) -> None:
    """Add 1 to the process recorder's counter ``name`` (metrics on: ATRIUM_METRICS >= 1; off: nothing)."""
    try:
        from atrium import metrics

        rec = metrics.get()
        if rec is not None:
            rec.count(rec.counter_id(name), 1)
    except Exception:  # noqa: BLE001 - observability only
        pass

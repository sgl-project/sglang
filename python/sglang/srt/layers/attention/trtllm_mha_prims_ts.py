# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""FlashInfer Prims-TS paged decode for trtllm_mha's fixed-length verify calls.

trtllm_mha runs speculative verify through trtllm-gen's decode kernel. Prims-TS
serves two of those call kinds (families):

- target: the target's full-attention verify (``seq_len_q=L``, causal).
- swa: the target's sliding-window layers, same shape with ``window_left``.
With SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_DRAFT the draft runner's backend (BF16
KV) serves its own DECODER verify layers the same way, with BF16 Q/KV and the
draft's split / tile / stage plan.

Each family keeps one planned ``BatchDecodePagedTSWrapper`` per (batch,
q_len). ``plan()`` takes only host integers (no sequence lengths), so it runs
once per CUDA-graph batch before capture; ``run(validate=False)`` is
capturable and reads the live lengths and page table from device metadata
updated in place. All plans of one owner share one zeroed workspace: Prims-TS
keeps its zero-at-rest control state at the buffer end and every plan and
launch happens on the owner's forward stream.

plan() has no split-count knob and its automatic choice (SMs / batch splits
per request) is as slow as trtllm-gen's default on skewed lengths, so the KV
split count is forced through ``make_decode_config`` while planning. That
module is private FlashInfer API (0.7.7 layout, trtllm_mha_prims_ts_fi), and
the whole prims_ts package is marked experimental; any failure disables the
family (logged once) and the caller falls back to trtllm-gen, or raises under
SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_STRICT.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import time
from dataclasses import dataclass
from typing import Optional

import torch

logger = logging.getLogger(__name__)

# Prims-TS decode's compute capabilities.
SUPPORTED_COMPUTE_CAPABILITIES = ((10, 0), (10, 3), (10, 7))


@dataclass(frozen=True)
class PrimsTSFamily:
    """One kind of verify attention call served by Prims-TS."""

    name: str
    mask_type: str  # FlashInfer mask type ("causal" for target / swa)
    window_left: int  # -1, or the sliding window (causal only)
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    # Forced KV splits per (request, KV head); 0 keeps Prims-TS's own choice.
    splits: int = 0
    # Planner overrides: make_decode_config's split_kv_mode ("" keeps its choice;
    # forced splits only) and FmhaDecodeConfig fields as (name, value) pairs
    # (e.g. ("kv_stages", 6)), the latter with or without forced splits.
    split_kv_mode: str = ""
    config_fields: tuple = ()
    # Q / KV dtypes of this family when they differ from the owner's (an SWA
    # family on a BF16 window sub-pool next to an FP8 full pool:
    # SGLANG_OPT_SWA_KV_CACHE_DTYPE); None keeps PrimsTSVerifyAttention's.
    q_dtype: Optional[torch.dtype] = None
    kv_dtype: Optional[torch.dtype] = None
    # make_decode_config's min_loop_iters_per_split (0 keeps FlashInfer's floor of
    # 2 KV loop iterations per split). A sliding window holds only a few KV tiles,
    # so forced splits of an SWA family need 1 to take effect.
    min_loop_iters: int = 0
    # FmhaDecodeConfig launch fields applied with or without forced splits, as
    # (name, value) pairs: ("use_pdl", True) (SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_PDL). They
    # change only how the grid is ordered against its neighbours, not the math.
    launch_fields: tuple = ()
    # SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_EARLY_TRIGGER on a FlashInfer without patch 0004:
    # plan with trtllm_mha_prims_ts_early's release after the PDL acquire.
    early_trigger: bool = False
    # Standalone split-KV reducer: "" keeps FlashInfer's; "wide[:k=v]" plans
    # with trtllm_mha_prims_ts_reducer's (SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_REDUCER).
    reducer: str = ""
    # Per-batch forced KV splits: ((max_batch, splits, fields), ...) in ascending
    # max_batch; the first entry with batch_size <= max_batch applies (splits <= 1
    # keeps one split; its FmhaDecodeConfig ``fields`` go over ``config_fields``),
    # batches above the last entry use ``splits``. The BF16 SWA family's table
    # (SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_SPLITS), planned with ``split_kv_mode``
    # (cluster_smem_reduction) and ``min_loop_iters`` 1 when it splits.
    batch_splits: tuple = ()
    # Per-batch FmhaDecodeConfig defaults under ``config_fields`` and the
    # ``batch_splits`` entry fields: ((max_batch, fields), ...) in ascending
    # max_batch; the first entry with batch_size <= max_batch applies (fields ()
    # keeps the automatic plan; batches above the last entry too), only when
    # ``config_fields`` is empty. The BF16 SWA family's kv_stages table
    # (SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_STAGES).
    batch_config_fields: tuple = ()
    # A batch_splits entry whose tile_size_q groups several verify tokens per Q CTA
    # is skipped at a q_len that does not fill those tiles (GB300 L0);
    # True applies it at every q_len (VR L0: 5 splits tile_q 16 at q_len 7 B5-8
    # 5.17-5.28 us vs 6.22-6.28 skipped; the "vts" table only).
    split_entries_any_q_len: bool = False

    def uses_pdl(self) -> bool:
        return any(k == "use_pdl" and v for k, v in self.launch_fields)

    def _split_entry(self, batch_size: int, q_len: int = 0):
        """The ``batch_splits`` entry for ``batch_size``, or None. An entry whose
        ``tile_size_q`` groups several verify tokens per Q CTA applies only when
        ``q_len`` fills those tiles (q_len 0: unknown, applies)."""
        for max_batch, splits, split_fields in self.batch_splits:
            if batch_size <= max_batch:
                tile_q = dict(split_fields).get("tile_size_q", 0)
                heads = max(1, self.num_qo_heads // max(1, self.num_kv_heads))
                tokens = tile_q // heads if tile_q > heads else 1
                if (
                    q_len > 0
                    and tokens > 1
                    and q_len % tokens
                    and not self.split_entries_any_q_len
                ):
                    return None
                return (max_batch, splits, split_fields)
        return None

    def fields_for(self, batch_size: int, q_len: int = 0) -> tuple:
        base = self.config_fields
        if not base:
            for max_batch, stage_fields in self.batch_config_fields:
                if batch_size <= max_batch:
                    base = tuple(stage_fields)
                    break
        entry = self._split_entry(batch_size, q_len)
        if entry is None or not entry[2]:
            return base
        merged = dict(base)
        merged.update(entry[2])
        return tuple(merged.items())

    def splits_for(self, batch_size: int, q_len: int = 0) -> int:
        if any(batch_size <= max_batch for max_batch, _, _ in self.batch_splits):
            entry = self._split_entry(batch_size, q_len)
            if entry is None:
                return 0
            return entry[1] if entry[1] > 1 else 0
        return self.splits

    def per_batch(self) -> bool:
        """Whether the plan (and its scratch) depends on the batch beyond its size."""
        return bool(self.batch_splits or self.batch_config_fields)


_BOOL_CONFIG_FIELDS = frozenset(
    {"use_keeps_mma_ab", "groups_tokens_heads_q", "use_pdl", "early_launch_dependents"}
)


def parse_config_fields(spec: str) -> tuple:
    """``"tile_size_q=16,use_keeps_mma_ab=1"`` -> (("tile_size_q", 16),
    ("use_keeps_mma_ab", True)): FmhaDecodeConfig overrides (integers; the
    boolean fields take 0/1)."""
    fields = []
    for item in (spec or "").replace(" ", "").split(","):
        if not item:
            continue
        name, sep, value = item.partition("=")
        if not sep or not name.isidentifier():
            raise ValueError(f"Prims-TS config field {item!r}: want name=int")
        number = int(value)
        fields.append((name, bool(number) if name in _BOOL_CONFIG_FIELDS else number))
    return tuple(fields)


def parse_batch_kv_stages(spec: str) -> tuple:
    """``"16:6,96:0,100000:3"`` -> ((16, (("kv_stages", 6),)), (96, ()),
    (100000, (("kv_stages", 3),))): PrimsTSFamily.batch_config_fields
    (stages 0 keeps the automatic plan). Ascending max_batch required."""
    table, last = [], 0
    for item in (spec or "").replace(" ", "").split(","):
        if not item:
            continue
        max_batch, sep, stages = item.partition(":")
        if not sep:
            raise ValueError(
                f"Prims-TS per-batch kv_stages {item!r}: want max_batch:stages"
            )
        max_batch, stages = int(max_batch), int(stages)
        if max_batch <= last or stages < 0:
            raise ValueError(
                f"Prims-TS per-batch kv_stages {spec!r}: max_batch must ascend, stages >= 0"
            )
        last = max_batch
        table.append((max_batch, (("kv_stages", stages),) if stages else ()))
    return tuple(table)


def parse_batch_splits(spec: str) -> tuple:
    """``"3:5:num_insts_kv=1,8:0"`` -> ((3, 5, (("num_insts_kv", 1),)), (8, 0, ())):
    PrimsTSFamily.batch_splits, entries ``max_batch:splits[:field=int[+field=int...]]``
    (splits 0 or 1 keeps one split; the fields are FmhaDecodeConfig overrides for
    those batches). Ascending max_batch required."""
    table, last = [], 0
    for item in (spec or "").replace(" ", "").split(","):
        if not item:
            continue
        parts = item.split(":", 2)
        if len(parts) < 2:
            raise ValueError(
                f"Prims-TS per-batch splits {item!r}: want max_batch:splits[:fields]"
            )
        max_batch, splits = int(parts[0]), int(parts[1])
        fields = (
            parse_config_fields(parts[2].replace("+", ",")) if len(parts) > 2 else ()
        )
        if max_batch <= last or splits < 0:
            raise ValueError(
                f"Prims-TS per-batch splits {spec!r}: max_batch must ascend, splits >= 0"
            )
        last = max_batch
        table.append((max_batch, splits, fields))
    return tuple(table)


def prims_ts_window_split_supported() -> bool:
    """Whether the installed FlashInfer plans a forced sliding-window split with
    the cluster SMEM reducer and PDL (FlashInfer patch 0005: window-span split
    fanout, cluster split PDL). Stock FlashInfer 0.7.7 does not."""
    from sglang.srt.layers.attention import trtllm_mha_prims_ts_fi as pts_fi

    try:
        return hasattr(pts_fi.module("config"), "_max_sliding_window_span_kv")
    except Exception:  # noqa: BLE001 - experimental API
        return False


# FmhaDecodeConfig fields that fix a launch's Q/MMA geometry (what FlashInfer's
# joint grouped-Q selector chooses). See forced_kv_splits: a PDL split plan keeps
# the geometry the same plan has without PDL.
_PDL_PINNED_GEOMETRY_FIELDS = (
    "use_keeps_mma_ab",
    "tile_size_q",
    "groups_tokens_heads_q",
    "tile_size_kv",
)


def _config_sources_set(source, name: str) -> bool:
    """Whether a make_decode_config ``args`` source (nested tuples / lists of
    dicts or objects) sets ``name`` explicitly."""
    if source is None:
        return False
    if isinstance(source, (tuple, list)):
        return any(_config_sources_set(s, name) for s in source)
    if isinstance(source, dict):
        return name in source
    return False  # arch args / config objects: not a caller override


def pdl_split_geometry(cfg) -> dict:
    """The geometry fields of a planned no-PDL config ``cfg`` to pin on its PDL
    re-plan, or {} when ``cfg`` is not a launch PDL can keep (FlashInfer: split
    PDL needs a nonpersistent attention grid with the standalone GMEM reducer)."""
    if not (
        getattr(cfg, "use_split_kv", False)
        and getattr(cfg, "use_separate_reduction_kernel", False)
        and not getattr(cfg, "use_cluster_smem_reduction", False)
        and not getattr(cfg, "use_persistent_scheduler", False)
    ):
        return {}
    return {
        name: getattr(cfg, name)
        for name in _PDL_PINNED_GEOMETRY_FIELDS
        if hasattr(cfg, name)
    }


@contextlib.contextmanager
def forced_kv_splits(
    splits: int,
    split_kv_mode: str = "",
    config_fields: tuple = (),
    min_loop_iters: int = 0,
    launch_fields: tuple = (),
):
    """Make Prims-TS decode planning use ``splits`` KV splits per (request,
    KV head): wrap the private make_decode_config the planner calls and drop
    its memoized launch specs on entry and exit. ``split_kv_mode`` is forced with
    ``splits``; ``config_fields`` and ``launch_fields`` (FmhaDecodeConfig
    (name, value) pairs) with or without them. ``min_loop_iters`` (> 0) lowers
    the per-split KV loop floor (forced splits only).

    A split launch with ``use_pdl`` must name the standalone GMEM reducer mode,
    and FlashInfer skips its joint grouped-Q/MMA selection for an explicit mode,
    leaving the default TileQ8, which the standalone reducer rejects at a
    verify length > 1. So the wrapper first resolves the same call without PDL
    and an automatic mode, and when that launch already uses the standalone
    reducer, pins its Q/MMA geometry on the PDL call: same kernel geometry and
    fanout, PDL added."""
    if splits <= 0 and not config_fields and not launch_fields:
        yield
        return
    from sglang.srt.layers.attention import trtllm_mha_prims_ts_fi as pts_fi

    # The planner imports make_decode_config lazily from kernel.selection and
    # memoizes resolve_decode_launch_spec (functools.cache).
    selection = pts_fi.module("selection")
    launch_spec = pts_fi.module("launch").resolve_decode_launch_spec
    original = selection.make_decode_config
    fields = dict(config_fields)
    fields.update(launch_fields)
    auto_mode = not split_kv_mode
    # A split launch with use_pdl must use the standalone GMEM reducer; the
    # planner's automatic split-mode search rejects (raises on) the other modes
    # instead of skipping them, so name the mode it ends up with anyway.
    if splits > 0 and auto_mode and fields.get("use_pdl"):
        split_kv_mode = "gmem_reduction_with_separate_kernel"
    pin_pdl_geometry = (
        splits > 0
        and auto_mode
        and bool(fields.get("use_pdl"))
        and not any(name in fields for name in _PDL_PINNED_GEOMETRY_FIELDS)
    )
    no_pdl_fields = dict(fields, use_pdl=False)

    def make_decode_config(*args, **kwargs):
        caller_args = kwargs.get("args")
        if splits > 0:
            kwargs["splits_kv"] = splits
            kwargs["max_splits_kv"] = splits
            if min_loop_iters > 0:
                kwargs["min_loop_iters_per_split"] = min_loop_iters
        pinned = {}
        if pin_pdl_geometry and not any(
            _config_sources_set(caller_args, name)
            for name in _PDL_PINNED_GEOMETRY_FIELDS
        ):
            # The no-PDL resolution of this very call (automatic mode).
            try:
                pinned = pdl_split_geometry(
                    original(*args, **dict(kwargs, args=(caller_args, no_pdl_fields)))
                )
            except Exception:  # noqa: BLE001 - keep the unpinned PDL attempt
                pinned = {}
        if splits > 0 and split_kv_mode:
            kwargs["split_kv_mode"] = split_kv_mode
        if fields or pinned:
            # A later config source overrides an earlier one field by field.
            kwargs["args"] = (
                (caller_args, fields, pinned) if pinned else (caller_args, fields)
            )
        return original(*args, **kwargs)

    launch_spec.cache_clear()
    selection.make_decode_config = make_decode_config
    try:
        yield
    finally:
        selection.make_decode_config = original
        launch_spec.cache_clear()


@contextlib.contextmanager
def _stacked(*contexts):
    with contextlib.ExitStack() as stack:
        for context in contexts:
            stack.enter_context(context)
        yield


class PrimsTSVerifyAttention:
    """Planned Prims-TS wrappers for one attention backend instance.

    ``prepare`` plans every family for a (batch, q_len) outside graph capture;
    ``run`` launches one family's call or returns None, in which case the
    caller runs its trtllm-gen path. A family that fails to plan or to
    validate is disabled for the rest of the process.
    """

    def __init__(
        self,
        families: list[PrimsTSFamily],
        *,
        device: torch.device,
        page_size: int,
        max_kv_len: int,
        q_dtype: torch.dtype,
        kv_dtype: torch.dtype,
        out_dtype: torch.dtype,
        strict: bool = False,
        padded_rows: bool = False,
    ) -> None:
        from flashinfer.attention import prims_ts

        self._prims_ts = prims_ts
        self.families: dict[str, PrimsTSFamily] = {f.name: f for f in families}
        # SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_STRICT: a family that would fall back to
        # trtllm-gen (plan / run failure, an uncovered call, a graph captured
        # without a plan) raises instead.
        self.strict = strict
        # SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_PADDED_ROWS: a call whose Q has trailing pad
        # rows past batch * q_len (the eager MLP-sync padding) runs its real rows;
        # the pad rows of the output are zero.
        self.padded_rows = padded_rows
        self.device = torch.device(device)
        self.page_size = page_size
        self.max_kv_len = max_kv_len
        self.q_dtype = q_dtype
        self.kv_dtype = kv_dtype
        self.out_dtype = out_dtype
        self._wrappers: dict[tuple[str, int, int], object] = {}
        self._workspace: Optional[torch.Tensor] = None
        self._workspace_bound = False
        self._validated: set[str] = set()
        self._logged: set = set()

    # ------------------------------------------------------------------ state
    def active(self, family: str) -> bool:
        return family in self.families

    def _dtypes(self, fam: PrimsTSFamily) -> tuple[torch.dtype, torch.dtype]:
        """(q dtype, kv dtype) of ``fam``'s calls."""
        return (fam.q_dtype or self.q_dtype, fam.kv_dtype or self.kv_dtype)

    def _fallback(self, family: str, reason: str) -> None:
        if self.strict:
            raise RuntimeError(
                f"Prims-TS {family} verify attention would fall back to trtllm-gen "
                f"(SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_STRICT): {reason}"
            )

    def disable(self, family: str, reason: str) -> None:
        self._fallback(family, reason)
        if self.families.pop(family, None) is not None:
            logger.warning(
                "Prims-TS %s verify attention disabled, falling back to trtllm-gen: %s",
                family,
                reason,
            )

    def _retry_plan(self, family: str, error: Exception) -> bool:
        """After a planning failure with use_pdl (SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_PDL),
        plan ``family`` without it from now on (raises under STRICT); False when
        it had none (the caller then disables the family)."""
        fam = self.families.get(family)
        if fam is None or not fam.launch_fields:
            return False
        self._fallback(family, f"planning with use_pdl failed: {error!r}")
        logger.warning(
            "Prims-TS %s verify attention: planning with %s failed (%r); planning it "
            "without them.",
            family,
            dict(fam.launch_fields),
            error,
        )
        self.families[family] = dataclasses.replace(fam, launch_fields=())
        return True

    def _log_once(self, key, msg: str, *args) -> None:
        if key not in self._logged:
            self._logged.add(key)
            logger.info(msg, *args)

    def _forced(self, fam: PrimsTSFamily, batch_size: int, q_len: int = 0):
        forced = forced_kv_splits(
            fam.splits_for(batch_size, q_len),
            fam.split_kv_mode,
            fam.fields_for(batch_size, q_len),
            fam.min_loop_iters,
            fam.launch_fields,
        )
        contexts = [forced]
        if fam.early_trigger and fam.uses_pdl():
            from sglang.srt.layers.attention.trtllm_mha_prims_ts_early import (
                early_release,
            )

            contexts.append(early_release())
        if fam.reducer:
            from sglang.srt.layers.attention.trtllm_mha_prims_ts_reducer import (
                parse_reducer_mode,
                wide_reducer,
            )

            contexts.append(
                wide_reducer(
                    parse_reducer_mode(fam.reducer),
                    fam.splits_for(batch_size, q_len),
                )
            )
        return forced if len(contexts) == 1 else _stacked(*contexts)

    def _plan_note(self, wrapper, fam: PrimsTSFamily) -> str:
        """Extra text for a family's first plan line: the planned config's own
        use_pdl when PDL was requested (a plan may drop it)."""
        if not any(f.launch_fields for f in self.families.values()):
            return ""
        try:
            cfg = wrapper.plan_state.config
            early = (
                str(bool(cfg.early_launch_dependents))
                if hasattr(cfg, "early_launch_dependents")
                else ("sglang" if fam.early_trigger and cfg.use_pdl else "False")
            )
            return f"; planned use_pdl={bool(cfg.use_pdl)} early_release={early}"
        except Exception:  # noqa: BLE001 - private field
            return "; planned launch fields ?"

    # -------------------------------------------------------------- workspace
    def _workspace_size(self, fam: PrimsTSFamily, batch_size: int, q_len: int) -> int:
        q_dtype, kv_dtype = self._dtypes(fam)
        return int(
            self._prims_ts.get_prims_ts_batch_decode_workspace_size(
                batch_size,
                fam.num_qo_heads,
                fam.num_kv_heads,
                fam.head_dim,
                self.page_size,
                self.max_kv_len,
                seq_len_q=q_len,
                q_dtype=q_dtype,
                kv_dtype=kv_dtype,
                out_dtype=self.out_dtype,
                mask_type=fam.mask_type,
                window_left=fam.window_left,
                device=self.device,
            )
        )

    def reserve_workspace(self, max_batch_size: int, q_len: int) -> None:
        """Size the shared workspace for every family at batch sizes up to
        ``max_batch_size`` (before any plan binds it)."""
        if self._workspace_bound or max_batch_size < 1 or q_len < 1:
            return
        sizes = [0]
        for name, fam in list(self.families.items()):
            if not self._family_fits(fam, q_len):
                continue
            # Scratch grows with batch * splits; a per-batch plan can peak below
            # the largest batch.
            batches = (
                range(1, max_batch_size + 1) if fam.per_batch() else (max_batch_size,)
            )
            for attempt in range(3):
                try:
                    for bs in batches:
                        with self._forced(fam, bs, q_len):
                            sizes.append(self._workspace_size(fam, bs, q_len))
                    break
                except Exception as e:  # noqa: BLE001 - experimental API
                    if attempt < 2 and self._retry_plan(name, e):
                        fam = self.families[name]
                        continue
                    self.disable(name, f"workspace sizing failed: {e!r}")
                    break
        workspace = self._ensure_workspace(max(sizes))
        if workspace is not None:
            self._log_once(
                ("reserve", max_batch_size, q_len),
                "Prims-TS verify attention: %d B shared workspace for batch <= %d, "
                "q_len %d.",
                workspace.numel(),
                max_batch_size,
                q_len,
            )

    def _ensure_workspace(self, nbytes: int) -> Optional[torch.Tensor]:
        """The shared workspace if it holds ``nbytes``, growing it while no
        plan is bound yet; None means "use a private workspace"."""
        if nbytes <= 0:
            return self._workspace
        if self._workspace is not None and self._workspace.numel() >= nbytes:
            return self._workspace
        if self._workspace_bound:
            return None
        # Some slack keeps a smaller later plan from needing its own buffer.
        nbytes = (nbytes * 9 // 8 + 4095) // 4096 * 4096
        self._workspace = torch.zeros(nbytes, dtype=torch.uint8, device=self.device)
        return self._workspace

    # ------------------------------------------------------------------- plan
    def _family_fits(self, fam: PrimsTSFamily, q_len: int) -> bool:
        # Causal decode needs every request's KV to cover its queries, which
        # verify guarantees (the new tokens are already in the cache).
        return q_len >= 1 and (fam.window_left < 0 or fam.mask_type == "causal")

    def prepare(self, batch_size: int, q_len: int) -> None:
        """Plan every family for (batch_size, q_len); call outside capture."""
        # Before the first plan binds the shared workspace, size it for every
        # family at this batch (CUDA graphs are planned largest batch first,
        # and init_cuda_graph_state has already reserved for them), so a family
        # planned later in an eager-only run still fits in it.
        self.reserve_workspace(batch_size, q_len)
        for name in list(self.families):
            self._plan(name, batch_size, q_len)

    def _plan(self, name: str, batch_size: int, q_len: int):
        key = (name, batch_size, q_len)
        wrapper = self._wrappers.get(key)
        if wrapper is not None:
            return wrapper
        fam = self.families.get(name)
        if fam is None or not self._family_fits(fam, q_len):
            return None
        if torch.cuda.is_current_stream_capturing():
            self._fallback(
                name, f"no plan for batch {batch_size}, q_len {q_len} in graph capture"
            )
            if ("capture", key) not in self._logged:
                self._logged.add(("capture", key))
                logger.warning(
                    "Prims-TS %s verify attention has no plan for batch %d, q_len %d "
                    "during graph capture; this graph uses trtllm-gen.",
                    name,
                    batch_size,
                    q_len,
                )
            return None
        splits = fam.splits_for(batch_size, q_len)
        q_dtype, kv_dtype = self._dtypes(fam)
        t0 = time.perf_counter()
        try:
            wrapper = self._prims_ts.BatchDecodePagedTSWrapper("HND")
            with self._forced(fam, batch_size, q_len):
                workspace = self._ensure_workspace(
                    self._workspace_size(fam, batch_size, q_len)
                )
                wrapper.plan(
                    self.device,
                    batch_size,
                    fam.num_qo_heads,
                    fam.num_kv_heads,
                    fam.head_dim,
                    self.page_size,
                    self.max_kv_len,
                    max_q_len=q_len,
                    q_dtype=q_dtype,
                    kv_dtype=kv_dtype,
                    out_dtype=self.out_dtype,
                    mask_type=fam.mask_type,
                    window_left=fam.window_left,
                    workspace_buffer=workspace,
                )
            if workspace is not None:
                self._workspace_bound = True
        except Exception as e:  # noqa: BLE001 - experimental API
            if self._retry_plan(name, e):
                return self._plan(name, batch_size, q_len)
            self.disable(name, f"plan(batch={batch_size}, q_len={q_len}) failed: {e!r}")
            return None
        self._wrappers[key] = wrapper
        try:
            policy = dict(wrapper.policy)
            policy_str = (
                f"splits={policy.get('splits_kv')} "
                f"{policy.get('mma_variant')} tq{policy.get('tile_size_q')} "
                f"tkv{policy.get('tile_size_kv')} "
                f"separate_reduce={policy.get('use_separate_reduction_kernel')}"
                + (f" reducer={fam.reducer}" if fam.reducer else "")
            )
        except Exception:  # noqa: BLE001 - private field
            policy_str = "?"
        if fam.batch_splits:
            self._log_once(
                ("batch_splits", name, q_len, splits),
                "Prims-TS %s verify attention: per-batch window splits %s (%s) from "
                "batch %d (table %s).",
                name,
                splits or 1,
                fam.split_kv_mode or "automatic mode",
                batch_size,
                fam.batch_splits,
            )
        if fam.batch_config_fields:
            fields = fam.fields_for(batch_size, q_len)
            self._log_once(
                ("batch_fields", name, q_len, fields),
                "Prims-TS %s verify attention: per-batch plan fields %s from batch %d "
                "(table %s).",
                name,
                dict(fields) or "automatic",
                batch_size,
                fam.batch_config_fields,
            )
        self._log_once(
            (
                "plan",
                name,
                q_len,
                q_dtype,
                kv_dtype,
                fam.fields_for(batch_size, q_len) if fam.per_batch() else None,
            ),
            "Prims-TS %s verify attention: q_len %d, q %s, kv %s, mask %s, "
            "window_left %d, forced splits %s at batch %d (%s%s); first plan %.2f s, "
            "workspace %s B.",
            name,
            q_len,
            q_dtype,
            kv_dtype,
            fam.mask_type,
            fam.window_left,
            splits or "auto",
            batch_size,
            policy_str,
            self._plan_note(wrapper, fam),
            time.perf_counter() - t0,
            "private" if workspace is None else self._workspace.numel(),
        )
        return wrapper

    # -------------------------------------------------------------------- run
    def _covers_rows(self, rows: int, q_rows: int) -> bool:
        """Whether a Q of ``q_rows`` rows serves a batch * q_len of ``rows``."""
        return q_rows == rows or (self.padded_rows and q_rows > rows)

    def run(
        self,
        name: str,
        q: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor],
        seq_lens: torch.Tensor,
        page_table: torch.Tensor,
        *,
        q_len: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        window_left: int,
        softmax_scale,
        output_scale,
    ) -> Optional[torch.Tensor]:
        """Attention output [batch * q_len, heads, head_dim], or None when
        this call is not served (the caller then runs trtllm-gen)."""
        fam = self.families.get(name)
        if fam is None:
            return None
        batch_size = int(seq_lens.shape[0])
        q_dtype, kv_dtype = self._dtypes(fam)
        rows = batch_size * q_len
        pad_rows = int(q.shape[0]) - rows
        if (
            q.dtype != q_dtype
            or kv_cache[0].dtype != kv_dtype
            or (num_qo_heads, num_kv_heads, head_dim)
            != (fam.num_qo_heads, fam.num_kv_heads, fam.head_dim)
            or window_left != fam.window_left
            or not self._covers_rows(rows, int(q.shape[0]))
            or not isinstance(softmax_scale, (int, float))
            or not isinstance(output_scale, (int, float))
            or seq_lens.dtype != torch.int32
            or page_table.dtype != torch.int32
        ):
            self._fallback(
                name,
                f"uncovered call (q {q.dtype}, kv {kv_cache[0].dtype}, family q "
                f"{q_dtype} / kv {kv_dtype}, window_left {window_left}; q rows "
                f"{int(q.shape[0])} vs batch {batch_size} x q_len {q_len}, "
                f"seq_lens {seq_lens.dtype}, page_table {page_table.dtype}, scales "
                f"{type(softmax_scale).__name__}/{type(output_scale).__name__})",
            )
            self._log_once(
                ("skip", name, q.dtype, kv_cache[0].dtype, window_left, num_qo_heads),
                "Prims-TS %s verify attention skips a call it does not cover "
                "(q %s %s, kv %s, window_left %d, heads %d/%d, dim %d); trtllm-gen "
                "runs it.",
                name,
                q.dtype,
                tuple(q.shape),
                kv_cache[0].dtype,
                window_left,
                num_qo_heads,
                num_kv_heads,
                head_dim,
            )
            return None
        wrapper = self._plan(name, batch_size, q_len)
        if wrapper is None:
            return None
        capturing = torch.cuda.is_current_stream_capturing()
        # Validate the first eager launch of each family once (it reads the
        # metadata back to the host): bindings, strides and lengths.
        validate = not capturing and name not in self._validated
        full_out = None
        if pad_rows:
            full_out = self._padded_output(
                name, q, rows, pad_rows, batch_size, q_len, num_qo_heads, head_dim
            )
            q = q[:rows]
        q = q.reshape(batch_size, q_len, num_qo_heads, head_dim)
        if not q.is_contiguous():
            q = q.contiguous()
        out = (
            torch.empty(q.shape, dtype=self.out_dtype, device=q.device)
            if full_out is None
            else full_out[:rows].view(q.shape)
        )
        try:
            wrapper.run(
                q,
                kv_cache,
                seq_lens,
                page_table,
                softmax_scale=float(softmax_scale),
                output_scale=float(output_scale),
                out=out,
                validate=validate,
            )
        except Exception as e:  # noqa: BLE001 - experimental API
            if capturing:
                raise
            self.disable(name, f"run(batch={batch_size}, q_len={q_len}) failed: {e!r}")
            return None
        if validate:
            self._validated.add(name)
        if full_out is not None:
            return full_out
        return out.view(-1, num_qo_heads, head_dim)

    def _padded_output(self, name, q, rows, pad_rows, batch_size, q_len, heads, dim):
        """A [rows + pad_rows, heads, dim] output whose pad rows are zero; the real
        rows are written in place (PADDED_ROWS)."""
        self._log_once(
            ("pad", name, q_len),
            "Prims-TS %s verify attention: Q with %d pad rows past batch %d x "
            "q_len %d (eager MLP-sync padding) runs its real rows; pad rows are "
            "zero (SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_PADDED_ROWS, first such call).",
            name,
            pad_rows,
            batch_size,
            q_len,
        )
        full_out = torch.empty(
            (rows + pad_rows, heads, dim), dtype=self.out_dtype, device=q.device
        )
        full_out[rows:].zero_()
        return full_out

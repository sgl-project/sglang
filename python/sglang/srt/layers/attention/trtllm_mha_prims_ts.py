"""FlashInfer Prims-TS paged decode for trtllm_mha's fixed-length verify calls.

trtllm_mha runs speculative verify through trtllm-gen's decode kernel. Prims-TS
serves two of those call kinds (families):

- target: the target's verify (``seq_len_q=L``, causal).
- swa: the target's sliding-window layers, same shape with ``window_left``.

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
module is private FlashInfer API, and the whole prims_ts package is marked
experimental; any failure disables the family (logged once) and the caller
falls back to trtllm-gen.
"""

from __future__ import annotations

import contextlib
import logging
import time
from typing import Optional

import msgspec
import torch

logger = logging.getLogger(__name__)

# Prims-TS decode's compute capabilities (flashinfer 0.7.4).
SUPPORTED_COMPUTE_CAPABILITIES = ((10, 0), (10, 3), (10, 7))


class PrimsTSFamily(msgspec.Struct, frozen=True):
    """One kind of verify attention call served by Prims-TS."""

    name: str
    mask_type: str  # FlashInfer mask type ("causal" for target / swa)
    window_left: int  # -1, or the sliding window (causal only)
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    # Forced KV splits per (request, KV head); 0 keeps Prims-TS's own choice.
    splits: int = 0
    # When > 0, the split count is split_ctas // (batch * kv_heads), clamped
    # to [2, SMs]; it overrides ``splits``.
    split_ctas: int = 0

    def splits_for(self, batch_size: int, sm_count: int) -> int:
        if self.split_ctas > 0:
            per_request = self.split_ctas // (batch_size * self.num_kv_heads)
            return max(2, min(per_request, sm_count))
        return self.splits


@contextlib.contextmanager
def forced_kv_splits(splits: int):
    """Make Prims-TS decode planning use ``splits`` KV splits per (request,
    KV head): wrap the private make_decode_config the planner calls and drop
    its memoized policies on entry and exit."""
    if splits <= 0:
        yield
        return
    import flashinfer.attention.prims_ts.decode as pts_decode
    import flashinfer.attention.prims_ts.kernels.fmha_decode.fmha_decode_config as fdc

    original = fdc.make_decode_config

    def make_decode_config(*args, **kwargs):
        kwargs["splits_kv"] = splits
        kwargs["max_splits_kv"] = splits
        return original(*args, **kwargs)

    pts_decode._resolve_decode_launch_spec.cache_clear()
    fdc.make_decode_config = make_decode_config
    try:
        yield
    finally:
        fdc.make_decode_config = original
        pts_decode._resolve_decode_launch_spec.cache_clear()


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
    ) -> None:
        from flashinfer.attention import prims_ts

        self._prims_ts = prims_ts
        self.families: dict[str, PrimsTSFamily] = {f.name: f for f in families}
        self.device = torch.device(device)
        self.page_size = page_size
        self.max_kv_len = max_kv_len
        self.q_dtype = q_dtype
        self.kv_dtype = kv_dtype
        self.out_dtype = out_dtype
        self.sm_count = torch.cuda.get_device_properties(
            self.device
        ).multi_processor_count
        self._wrappers: dict[tuple[str, int, int], object] = {}
        self._workspace: Optional[torch.Tensor] = None
        self._workspace_bound = False
        self._validated: set[str] = set()
        self._logged: set = set()

    # ------------------------------------------------------------------ state
    def active(self, family: str) -> bool:
        return family in self.families

    def disable(self, family: str, reason: str) -> None:
        if self.families.pop(family, None) is not None:
            logger.warning(
                "Prims-TS %s verify attention disabled, falling back to trtllm-gen: %s",
                family,
                reason,
            )

    def _log_once(self, key, msg: str, *args) -> None:
        if key not in self._logged:
            self._logged.add(key)
            logger.info(msg, *args)

    # -------------------------------------------------------------- workspace
    def _workspace_size(self, fam: PrimsTSFamily, batch_size: int, q_len: int) -> int:
        return int(
            self._prims_ts.get_prims_ts_batch_decode_workspace_size(
                batch_size,
                fam.num_qo_heads,
                fam.num_kv_heads,
                fam.head_dim,
                self.page_size,
                self.max_kv_len,
                seq_len_q=q_len,
                q_dtype=self.q_dtype,
                kv_dtype=self.kv_dtype,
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
            # Scratch grows with batch * splits; a per-batch split rule can
            # peak below the largest batch.
            batches = (
                range(1, max_batch_size + 1)
                if fam.split_ctas > 0
                else (max_batch_size,)
            )
            try:
                for bs in batches:
                    with forced_kv_splits(fam.splits_for(bs, self.sm_count)):
                        sizes.append(self._workspace_size(fam, bs, q_len))
            except Exception as e:  # noqa: BLE001 - experimental API
                self.disable(name, f"workspace sizing failed: {e!r}")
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
            self._log_once(
                ("capture", key),
                "Prims-TS %s verify attention has no plan for batch %d, q_len %d "
                "during graph capture; this graph uses trtllm-gen.",
                name,
                batch_size,
                q_len,
            )
            return None
        splits = fam.splits_for(batch_size, self.sm_count)
        t0 = time.perf_counter()
        try:
            wrapper = self._prims_ts.BatchDecodePagedTSWrapper("HND")
            with forced_kv_splits(splits):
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
                    q_dtype=self.q_dtype,
                    kv_dtype=self.kv_dtype,
                    out_dtype=self.out_dtype,
                    mask_type=fam.mask_type,
                    window_left=fam.window_left,
                    workspace_buffer=workspace,
                )
            if workspace is not None:
                self._workspace_bound = True
        except Exception as e:  # noqa: BLE001 - experimental API
            self.disable(name, f"plan(batch={batch_size}, q_len={q_len}) failed: {e!r}")
            return None
        self._wrappers[key] = wrapper
        try:
            policy = dict(wrapper._policy)
            policy_str = (
                f"splits={policy.get('splits_kv')} "
                f"{policy.get('mma_variant')} tq{policy.get('tile_size_q')} "
                f"tkv{policy.get('tile_size_kv')} "
                f"separate_reduce={policy.get('use_separate_reduction_kernel')}"
            )
        except Exception:  # noqa: BLE001 - private field
            policy_str = "?"
        self._log_once(
            ("plan", name, q_len),
            "Prims-TS %s verify attention: q_len %d, mask %s, window_left %d, "
            "forced splits %s at batch %d (%s); first plan %.2f s, workspace %s B.",
            name,
            q_len,
            fam.mask_type,
            fam.window_left,
            splits or "auto",
            batch_size,
            policy_str,
            time.perf_counter() - t0,
            "private" if workspace is None else self._workspace.numel(),
        )
        return wrapper

    # -------------------------------------------------------------------- run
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
        if (
            q.dtype != self.q_dtype
            or kv_cache[0].dtype != self.kv_dtype
            or (num_qo_heads, num_kv_heads, head_dim)
            != (fam.num_qo_heads, fam.num_kv_heads, fam.head_dim)
            or window_left != fam.window_left
            or q.shape[0] != batch_size * q_len
            or not isinstance(softmax_scale, (int, float))
            or not isinstance(output_scale, (int, float))
            or seq_lens.dtype != torch.int32
            or page_table.dtype != torch.int32
        ):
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
        q = q.reshape(batch_size, q_len, num_qo_heads, head_dim)
        if not q.is_contiguous():
            q = q.contiguous()
        out = torch.empty(q.shape, dtype=self.out_dtype, device=q.device)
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
        return out.view(-1, num_qo_heads, head_dim)

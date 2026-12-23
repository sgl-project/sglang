from __future__ import annotations

import inspect
import logging
import time
from typing import Optional

import msgspec
import torch

logger = logging.getLogger(__name__)

SUPPORTED_COMPUTE_CAPABILITIES = ((10, 0), (10, 3), (10, 7))
_UNSET = object()


class PrimsTSFamily(msgspec.Struct, frozen=True):
    name: str
    mask_type: str
    window_left: int
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    min_batch_size: int = 1
    max_batch_size: Optional[int] = None


class PrimsTSVerifyAttention:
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
        workspace_buffer: Optional[torch.Tensor] = None,
    ) -> None:
        from flashinfer.attention import prims_ts

        if not all(
            callable(getattr(prims_ts, name, None))
            for name in (
                "BatchDecodePagedTSWrapper",
                "get_prims_ts_batch_decode_workspace_size",
            )
        ):
            raise ValueError("FlashInfer Prims-TS paged decode API is unavailable")
        for method, keywords in (
            (
                "plan",
                (
                    "max_q_len",
                    "q_dtype",
                    "kv_dtype",
                    "out_dtype",
                    "mask_type",
                    "window_left",
                    "workspace_buffer",
                ),
            ),
            ("run", ("softmax_scale", "output_scale", "out", "validate")),
        ):
            parameters = inspect.signature(
                getattr(prims_ts.BatchDecodePagedTSWrapper, method)
            ).parameters
            if not any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()
            ) and not all(name in parameters for name in keywords):
                raise ValueError(f"FlashInfer Prims-TS {method} API is incompatible")
        self._prims_ts = prims_ts
        self.families: dict[str, PrimsTSFamily] = {f.name: f for f in families}
        self.device = torch.device(device)
        self.page_size = page_size
        self.max_kv_len = max_kv_len
        self.q_dtype = q_dtype
        self.kv_dtype = kv_dtype
        self.out_dtype = out_dtype
        self._wrappers: dict[tuple[str, int, int], Optional[object]] = {}
        self._workspace = workspace_buffer
        self._workspace_bound = workspace_buffer is not None
        self._validated: set[str] = set()
        self._logged: set = set()

    def active(self, family: str) -> bool:
        return family in self.families

    def _fallback(self, key: tuple[str, int, int], reason: str) -> None:
        self._wrappers[key] = None
        log_key = ("fallback", key)
        if log_key not in self._logged:
            self._logged.add(log_key)
            name, batch_size, q_len = key
            logger.warning(
                "Prims-TS %s verify attention falling back to trtllm-gen for "
                "batch %d, q_len %d: %s",
                name,
                batch_size,
                q_len,
                reason,
            )

    def _log_once(self, key, msg: str, *args) -> None:
        if key not in self._logged:
            self._logged.add(key)
            logger.info(msg, *args)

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
        if self._workspace_bound or max_batch_size < 1 or q_len < 1:
            return
        sizes = [0]
        for name, fam in list(self.families.items()):
            fam_max_bs = (
                min(max_batch_size, fam.max_batch_size)
                if fam.max_batch_size is not None
                else max_batch_size
            )
            if not self._family_fits(fam, fam_max_bs, q_len):
                continue
            try:
                sizes.append(self._workspace_size(fam, fam_max_bs, q_len))
            except Exception as e:  # noqa: BLE001 - experimental API
                self._fallback(
                    (name, fam_max_bs, q_len), f"workspace sizing failed: {e!r}"
                )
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
        if nbytes <= 0:
            return self._workspace
        if self._workspace is not None and self._workspace.numel() >= nbytes:
            return self._workspace
        if self._workspace_bound:
            return None
        nbytes = (nbytes * 9 // 8 + 4095) // 4096 * 4096
        self._workspace = torch.zeros(nbytes, dtype=torch.uint8, device=self.device)
        return self._workspace

    def _family_fits(self, fam: PrimsTSFamily, batch_size: int, q_len: int) -> bool:
        return (
            batch_size >= max(1, fam.min_batch_size)
            and q_len >= 1
            and (fam.max_batch_size is None or batch_size <= fam.max_batch_size)
            and (fam.window_left < 0 or fam.mask_type == "causal")
        )

    def prepare(self, batch_size: int, q_len: int) -> None:
        self.reserve_workspace(batch_size, q_len)
        for name in list(self.families):
            self._plan(name, batch_size, q_len)

    def _plan(self, name: str, batch_size: int, q_len: int):
        key = (name, batch_size, q_len)
        if key in self._wrappers:
            return self._wrappers[key]
        fam = self.families.get(name)
        if fam is None or not self._family_fits(fam, batch_size, q_len):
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
        t0 = time.perf_counter()
        try:
            required = self._workspace_size(fam, batch_size, q_len)
            workspace = self._ensure_workspace(required)
            if workspace is None:
                avail = 0 if self._workspace is None else self._workspace.numel()
                self._fallback(
                    key,
                    f"workspace {avail} B < required {required} B",
                )
                return None
            wrapper = self._prims_ts.BatchDecodePagedTSWrapper("HND")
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
            self._workspace_bound = True
        except Exception as e:  # noqa: BLE001 - experimental API
            self._fallback(key, f"plan failed: {e!r}")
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
            "Prims-TS %s verify attention: q_len %d, mask %s, window_left %d "
            "at batch %d (%s); first plan %.2f s, workspace %d B.",
            name,
            q_len,
            fam.mask_type,
            fam.window_left,
            batch_size,
            policy_str,
            time.perf_counter() - t0,
            workspace.numel(),
        )
        return wrapper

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
        fam = self.families.get(name)
        if fam is None or seq_lens.ndim != 1 or q_len < 1:
            return None
        batch_size = int(seq_lens.shape[0])
        if not self._family_fits(fam, batch_size, q_len):
            return None
        key = (name, batch_size, q_len)
        wrapper = self._wrappers.get(key, _UNSET)
        if wrapper is None:
            return None
        if (
            not q.is_cuda
            or torch.version.hip
            or not isinstance(kv_cache, (tuple, list))
            or len(kv_cache) != 2
            or q.numel() != batch_size * q_len * num_qo_heads * head_dim
            or page_table.ndim != 2
            or page_table.shape[0] != batch_size
            or not all(
                cache.ndim == 4
                and cache.shape[1:] == (num_kv_heads, self.page_size, head_dim)
                and cache.dtype == self.kv_dtype
                and cache.is_contiguous()
                and cache.device == q.device
                for cache in kv_cache
            )
            or seq_lens.device != q.device
            or page_table.device != q.device
        ):
            return None
        if (
            q.dtype != self.q_dtype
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
        if wrapper is _UNSET:
            wrapper = self._plan(name, batch_size, q_len)
            if wrapper is None:
                return None
        capturing = torch.cuda.is_current_stream_capturing()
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
            self._fallback(key, f"run failed: {e!r}")
            return None
        if validate:
            self._validated.add(name)
        return out.view(-1, num_qo_heads, head_dim)

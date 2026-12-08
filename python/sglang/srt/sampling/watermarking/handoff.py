"""Request state at the split prefill/decode boundary."""

from __future__ import annotations

import hashlib
import json
import struct
from typing import TYPE_CHECKING, Sequence

from .config import ALGORITHM_CONFIG_FIELDS

if TYPE_CHECKING:
    from sglang.srt.arg_groups.fields.exec_ import ExecFeatures
    from sglang.srt.managers.req import Req
    from sglang.srt.sampling.watermarking.interface import (
        WatermarkAdapter,
        WatermarkEngine,
    )


class WatermarkHandoffError(ValueError):
    pass


class WatermarkHandoff:
    def __init__(
        self,
        features: ExecFeatures,
        engine: WatermarkEngine,
        adapter: WatermarkAdapter,
        context_budget: int,
    ):
        self.features = features
        self.engine = engine
        self.adapter = adapter
        algorithm = features.watermark_algorithm
        settings = {
            field: getattr(features, f"watermark_{field}")
            for field in ALGORITHM_CONFIG_FIELDS[algorithm]
        }
        policy = json.dumps(
            [algorithm, settings, context_budget], sort_keys=True
        ).encode()
        self._policy = hashlib.blake2b(policy, person=b"sglang-pd-wm-v1", digest_size=8)

    def _signature(self, req: Req) -> tuple[int, int] | None:
        active, values = self.adapter.pool_values(req, features=self.features)
        if not active:
            return None
        # Validate both the deployment policy and per-request overrides without
        # sending key material. Bind the signature to this handoff room.
        sig = self._policy.copy()
        sig.update(str((req.bootstrap_room, tuple(values))).encode())
        return struct.unpack("<ii", sig.digest())

    def encode(self, req: Req) -> tuple[int, int, int, int, int]:
        signature = self._signature(req)
        if signature is None:
            return (0, 0, 0, 0, 0)
        # Prefill sampled once. Only an admitted Gumbel context needs sending;
        # both algorithms can rebuild their token tail from the request.
        history = self.engine.snapshot_history(req)
        if len(history) > 1:
            raise WatermarkHandoffError("watermark handoff expected one prefill sample")
        return (1, *signature, len(history), history[0] if history else 0)

    @staticmethod
    def receive(
        req: Req,
        handoff: WatermarkHandoff | None,
        header: list[int],
        *,
        rebootstrap: bool,
    ) -> None:
        active, lo, hi, count, context = header
        try:
            expected = handoff._signature(req) if handoff is not None else None
        except ValueError as exc:
            raise WatermarkHandoffError(str(exc)) from exc
        if not active and expected is None:
            return
        if active != 1 or (lo, hi) != expected or count not in (0, 1):
            raise WatermarkHandoffError(
                "watermark handoff does not match the decode request policy"
            )
        # Rebootstrap discards the new prefill sample. Check its policy but
        # keep the already committed history saved when releasing the old slot.
        if not rebootstrap:
            req.pd_watermark_history = [context] if count else []

    def restore(self, reqs: Sequence[Req]) -> None:
        marked = [req for req in reqs if req.pd_watermark_history is not None]
        if marked:
            self.engine.restore_handoff(marked)
            for req in marked:
                req.pd_watermark_seeded = True

    def save_for_retraction(self, req: Req) -> None:
        # A transferred waiter owns a KV slot before prebuilt admission has
        # seeded its watermark row. Its validated host history is authoritative.
        if req.pd_watermark_seeded:
            req.pd_watermark_history = self.engine.snapshot_history(req)
            req.pd_watermark_seeded = False

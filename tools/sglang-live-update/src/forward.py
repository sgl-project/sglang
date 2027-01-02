"""One reversible, rank-local Model Forward edit on an idle development engine."""

from __future__ import annotations

import hashlib
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Literal

import msgspec

from sglang.srt.live_update.lifecycle import ProcessRole

from . import monitor, swap
from .kernels import TritonKernelAdapter
from .plan import FileChange, plan
from .records import has_complete_coverage
from .source_tree import validate_rel_path
from .transactions import LiveUpdateReply


class ForwardEdit(
    msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True
):
    operation: Literal["check", "apply", "undo", "seal"]
    files: dict[str, str | None] = {}
    capability_epoch: str = ""
    tx_id: str = ""


def _layout(model):
    return tuple(
        (name, p.data_ptr(), p.storage_offset(), p.shape, p.stride(), p.dtype)
        for name, p in model.named_parameters()
    )


def _resolve(path):
    # Only consider modules already loaded by this rank.
    return sys.modules["sglang." + path[:-3].replace("/", ".")]


class ForwardUpdater:
    """One baseline and a single active undo journal owned by the scheduler."""

    def __init__(self, scheduler):
        import sglang

        self.scheduler = scheduler
        self.runner = scheduler.tp_worker.model_runner
        self.active = None
        self.record = None
        self.baseline = {}
        root = Path(sglang.__file__).resolve().parent
        for path in monitor.snapshot().loaded_files:
            if path.startswith(
                ("srt/models/", "srt/layers/", "kernels/ops/")
            ) and path.endswith(".py"):
                file = root / path
                if file.is_file() and file.resolve().is_relative_to(root):
                    self.baseline[path] = file.read_text(encoding="utf-8")

        self.base_digest = hashlib.sha256(
            msgspec.json.Encoder(order="sorted").encode(self.baseline)
        ).hexdigest()
        self.capability_epoch = uuid.uuid4().hex
        monitor.bind_revision(self.base_digest, self.capability_epoch)

    def _preflight(self):
        from sglang.srt.utils.foundry_adapter import get_foundry_adapter

        if get_foundry_adapter().enabled:
            raise ValueError("Persistent graph archives are unsupported")
        if not self.scheduler.spec_algorithm.is_none():
            raise ValueError("Draft graph recapture is unsupported")
        if self.runner.prefill_cuda_graph_runner not in (
            None,
            self.runner.eager_runner,
        ):
            raise ValueError("Launch with eager prefill for Model Forward trials")
        if not self.runner.decode_cuda_graph_capture_bs:
            raise ValueError("Model Forward trials require captured decode graphs")

    def execute(self, edit: ForwardEdit) -> LiveUpdateReply:
        """Replan on the rank at apply time. Only the active trial can be undone."""
        if not self.scheduler.is_fully_idle():
            return LiveUpdateReply(
                success=False, error_code="busy", message="Scheduler is busy"
            )
        self._preflight()
        if edit.operation == "undo":
            if edit.files or not self.active or self.active[0] != edit.tx_id:
                raise ValueError("Expected the active Model Forward transaction ID")
            return self._undo()
        if self.active:
            raise ValueError("Undo the active trial before starting another")
        if edit.capability_epoch and edit.capability_epoch != self.capability_epoch:
            return LiveUpdateReply(
                success=False,
                error_code="stale_capability",
                message="Engine epoch changed",
            )
        if edit.operation == "seal" and edit.files:
            raise ValueError("Sealing warmup takes no edits")
        changes = []
        for path, text in sorted(edit.files.items()):
            validate_rel_path(path)
            if path not in self.baseline:
                raise ValueError(f"Outside the loaded Model Forward sources: {path}")
            changes.append(FileChange(path=path, old=self.baseline[path], new=text))
        # Every trial starts from the same baseline. Never authorize an edit
        # using observations collected while a different candidate was installed.
        if self.record is None:
            self.record = monitor.serving_snapshot()
        if edit.operation == "seal":
            complete = has_complete_coverage(
                self.record,
                base_digest=self.base_digest,
                capability_epoch=self.capability_epoch,
            )
            return LiveUpdateReply(
                success=complete,
                message="" if complete else "Incomplete warmup coverage",
            )
        preview = plan(
            changes,
            [self.record],
            expected_processes=[(ProcessRole.RANK, 0, os.getpid(), 0)],
            kernels=(TritonKernelAdapter(),),
            backend_certified=True,
            base_digest=self.base_digest,
            capability_epoch=self.capability_epoch,
        )
        if not preview.live_eligible:
            return LiveUpdateReply(
                success=False, plan=preview, message=", ".join(preview.refused)
            )
        if edit.operation == "check":
            return LiveUpdateReply(
                success=True,
                plan=preview,
                tree_digest=self.base_digest,
                capabilities={"capability_epoch": self.capability_epoch},
            )
        if not edit.tx_id:
            raise ValueError("Missing transaction ID")
        return self._apply(edit, preview)

    def _flush(self):
        import torch

        if not self.scheduler.flush_cache():
            raise RuntimeError("Scheduler refused KV cache flush")
        torch.cuda.synchronize()

    def _recapture(self, layout, sizes):
        import torch

        with monitor.capture_scope():
            self.runner.recapture_decode_cuda_graph()
        torch.cuda.synchronize()
        if tuple(self.runner.decode_cuda_graph_capture_bs) != sizes:
            raise RuntimeError("The recaptured decode shapes differ from the baseline")
        if _layout(self.runner.model) != layout:
            raise RuntimeError("Parameter storage or layout changed")

    def _apply(self, edit, preview):
        start = time.monotonic()
        layout = _layout(self.runner.model)
        sizes = tuple(self.runner.decode_cuda_graph_capture_bs)
        digest = hashlib.sha256(
            msgspec.json.Encoder(order="sorted").encode(edit.files)
        ).hexdigest()
        self._flush()
        entries = swap.apply_files(
            preview.semantic_files, self.baseline, edit.files, _resolve
        )
        self.active = (edit.tx_id, entries, layout, sizes)
        try:
            self._recapture(layout, sizes)
            swap.verify_entries(entries, _resolve)
        except Exception:
            self._undo()
            raise
        return LiveUpdateReply(
            success=True,
            tx_id=edit.tx_id,
            plan=preview,
            graph_action="recapture",
            capabilities={
                "candidate_digest": digest,
                "pid": os.getpid(),
                "decode_bs": list(sizes),
            },
            seconds={"apply": time.monotonic() - start},
        )

    def _undo(self):
        start = time.monotonic()
        tx_id, entries, layout, sizes = self.active
        try:
            self._flush()
            swap.verify_entries(entries, _resolve)
            restored = swap.revert(entries)
            self._recapture(layout, sizes)
            swap.verify_entries(restored, _resolve)
        except Exception as exc:
            # A rank without a verified original graph cannot resume generation.
            raise SystemExit(f"Failed to restore Model Forward: {exc}") from exc
        self.active = None
        return LiveUpdateReply(
            success=True,
            tx_id=tx_id,
            graph_action="recapture",
            capabilities={"pid": os.getpid(), "decode_bs": list(sizes)},
            seconds={"undo": time.monotonic() - start},
        )

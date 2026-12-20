"""Synchronous engine snapshots. No CUDA calls on crash."""

import logging

from .config import capture_config, check_scope
from .state import DecodeCheckpoint, capture, cpu_copy, outputs, route, validate_pool
from .storage import Store, atomic_write

logger = logging.getLogger(__name__)


class Recorder:
    def __init__(self, args, runner):
        config = capture_config(args)
        check_scope(config["resolved"])
        validate_pool(runner)
        self.runner = runner
        self.checkpoint = DecodeCheckpoint(args.engine_snapshot_kv_interval)
        self.store = Store(args.engine_snapshot_dir, args.engine_snapshot_steps, config)
        logger.warning("Recording sensitive engine snapshots in %s", self.store.run)

    def before_forward(self, batch):
        try:
            metadata, tensors = capture(self.runner, batch, self.checkpoint)
        except NotImplementedError as exc:
            self.checkpoint.reset()
            logger.warning("Skipping unsupported engine snapshot: %s", exc)
            return None
        self.step = self.store.commit(metadata, tensors)
        batch.snapshot_dispatch = self.dispatch
        return self

    def dispatch(self, kind, key):
        atomic_write(self.step / "route.json", route(kind, key))

    def before_sample(self, logits_output):
        # Sampling can modify logits in place.
        self.reference = outputs(logits_output)

    def finish(self, ids):
        if ids is not None:
            self.reference["tokens"] = cpu_copy(ids)
        atomic_write(self.step / "reference.safetensors", self.reference)
        self.reference = None

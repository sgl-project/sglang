# SPDX-License-Identifier: Apache-2.0
"""Scheduler mixin wiring multi-robot fleet action scheduling into Scheduler."""

from __future__ import annotations

import time
from typing import Any

import zmq

from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.runtime.distributed.utils import broadcast_pyobj
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.vla.fleet_scheduler.policy import (
    ActionFleetSchedulerConfig,
    FleetCandidate,
    select_fleet_batch,
)
from sglang.multimodal_gen.runtime.vla.fleet_scheduler.predictor import GpuTimePredictor

logger = init_logger(__name__)


class ActionFleetSchedulerMixin:
    """Opt-in multi-robot fleet scheduler across all DataType.ACTION policies."""

    def _init_fleet_scheduler(self) -> None:
        self._fleet_config = ActionFleetSchedulerConfig(
            policy=self.server_args.action_fleet_scheduling_policy,
            drop_expired=bool(self.server_args.action_fleet_drop_expired),
            initial_gpu_time_ms=float(
                self.server_args.action_fleet_initial_gpu_time_ms
            ),
        )
        self._fleet_predictor = GpuTimePredictor(
            initial_ms=self._fleet_config.initial_gpu_time_ms,
            ema_alpha=self._fleet_config.ema_alpha,
        )
        self._fleet_sequence = 0
        self._fleet_arrivals: dict[int, tuple[float, int]] = {}
        self._fleet_hold_wait_s: float | None = None

    def _fleet_scheduler_enabled(self) -> bool:
        if hasattr(self, "_fleet_config"):
            return self._fleet_config.policy != "fifo"
        if hasattr(self, "server_args") and hasattr(
            self.server_args, "action_fleet_scheduling_policy"
        ):
            return self.server_args.action_fleet_scheduling_policy != "fifo"
        return False

    @staticmethod
    def _is_fleet_action_request(req: Any) -> bool:
        if not isinstance(req, Req) or req.is_warmup:
            return False
        if req.num_outputs_per_prompt != 1:
            return False
        if req.realtime_session_id is not None or req.session is not None:
            return False
        sp = req.sampling_params
        if sp is None:
            return False
        if sp.data_type == DataType.ACTION:
            return True
        return "vla" in (req.extra or {})

    def _fleet_queue_signature(self) -> list[tuple[Any, ...]]:
        return [
            (
                type(req).__name__,
                req.request_id if isinstance(req, Req) else None,
                req.num_inference_steps if self._is_fleet_action_request(req) else None,
            )
            for _, req, _ in self.waiting_queue
        ]

    def _select_fleet_packet(self) -> dict[str, Any]:
        q = self.waiting_queue
        if not q:
            return {"indices": [], "expired": [], "hold": False}

        # Preserve arrival ordering across control/warmup/session barriers.
        first_req = q[0][1]
        if not self._is_fleet_action_request(first_req):
            return {"indices": [0], "expired": [], "hold": False}

        candidates: list[FleetCandidate] = []
        for idx, (_, req, enqueued) in enumerate(q):
            if not self._is_fleet_action_request(req):
                break
            if id(req) not in self._fleet_arrivals:
                self._fleet_arrivals[id(req)] = (enqueued, self._fleet_sequence)
                self._fleet_sequence += 1
            arrival_s, seq = self._fleet_arrivals[id(req)]
            sp = req.sampling_params
            steps = max(1, int(req.num_inference_steps or 1))
            candidates.append(
                FleetCandidate(
                    queue_index=idx,
                    arrival_s=arrival_s,
                    sequence=seq,
                    num_inference_steps=steps,
                    deadline_ms=sp.deadline_ms if hasattr(sp, "deadline_ms") else None,
                    buffer_remaining_ms=(
                        sp.buffer_remaining_ms
                        if hasattr(sp, "buffer_remaining_ms")
                        else None
                    ),
                )
            )

        now_s = time.monotonic()
        dyn = self._dynamic_batching_enabled()
        decision = select_fleet_batch(
            candidates,
            now_s=now_s,
            policy=self._fleet_config.policy,
            predictor=self._fleet_predictor,
            drop_expired=self._fleet_config.drop_expired,
            dynamic_batching_enabled=dyn,
            max_batch_size=self._batching_max_size,
            batch_delay_s=self._batching_delay_s,
            can_batch=lambda i, j: self._can_dynamic_batch(q[i][1], q[j][1]),
            can_admit=lambda sel, idx: (
                self._batch_admission.reject_reason_for_candidate(
                    [q[k][1] for k in sel], q[idx][1]
                )
                is None
            ),
            is_batch_full=lambda sel: self._batch_admission.batch_is_full(
                [q[k][1] for k in sel]
            ),
        )
        return {
            "indices": list(decision.selected_indices),
            "expired": list(decision.expired_indices),
            "hold": decision.hold_for_batch,
            "hold_wait_s": decision.hold_wait_s,
        }

    def _drop_expired_fleet_requests(
        self, entries: list[tuple[bytes | None, Req, float]]
    ) -> None:
        for identity, req, _ in entries:
            self._fleet_arrivals.pop(id(req), None)
            sp = req.sampling_params
            buf = sp.buffer_remaining_ms if hasattr(sp, "buffer_remaining_ms") else None
            dl = sp.deadline_ms if hasattr(sp, "deadline_ms") else None
            if buf is not None and (dl is None or buf <= dl):
                msg = f"Action buffer of {buf:g} ms expired before launch"
            elif dl is not None:
                msg = f"Action deadline of {dl:g} ms expired before launch"
            else:
                msg = "Action request expired before launch"
            output = OutputBatch(error=msg, deadline_expired=True)
            try:
                self._return_item_result((identity, req), output)
            except zmq.ZMQError as exc:
                logger.error(
                    "ZMQ error returning expired fleet action request: %s", exc
                )

    def _broadcast_fleet_packet(self, packet: dict[str, Any] | None) -> dict[str, Any]:
        # Follow the exact replica-internal sp/cfg/tp/pp relay used by recv_reqs.
        if self.server_args.sp_degree != 1:
            packet = broadcast_pyobj(
                packet,
                self.worker.sp_group.rank,
                self.worker.sp_cpu_group,
                src=self.worker.sp_group.ranks[0],
            )
        if self.server_args.enable_cfg_parallel:
            packet = broadcast_pyobj(
                packet,
                self.worker.cfg_group.rank,
                self.worker.cfg_cpu_group,
                src=self.worker.cfg_group.ranks[0],
            )
        if self.server_args.tp_size > 1:
            packet = broadcast_pyobj(
                packet,
                self.worker.tp_group.rank,
                self.worker.tp_cpu_group,
                src=self.worker.tp_group.ranks[0],
            )
        if self.server_args.pp_size > 1:
            packet = broadcast_pyobj(
                packet,
                self.worker.pp_group.rank,
                self.worker.pp_cpu_group,
                src=self.worker.pp_group.ranks[0],
            )
        assert packet is not None
        return packet

    def _is_fleet_replica_leader(self) -> bool:
        multi_rank = (
            self.server_args.sp_degree != 1
            or self.server_args.enable_cfg_parallel
            or self.server_args.tp_size > 1
            or self.server_args.pp_size > 1
        )
        if not multi_rank:
            return True
        return self.receiver is not None

    def _get_next_fleet_action_batch(self) -> list[tuple[bytes | None, Any]] | None:
        self._fleet_hold_wait_s = None
        if not self.waiting_queue:
            return None
        packet: dict[str, Any] | None = None
        if self._is_fleet_replica_leader():
            try:
                packet = self._select_fleet_packet()
                packet["signature"] = self._fleet_queue_signature()
            except Exception as exc:
                packet = {"error": str(exc)}
        packet = self._broadcast_fleet_packet(packet)
        if "error" in packet:
            raise RuntimeError(packet["error"])
        if packet["signature"] != self._fleet_queue_signature():
            raise RuntimeError("Fleet action queue differs between parallel ranks")

        expired = [self.waiting_queue[i] for i in packet["expired"]]
        selected = [
            (self.waiting_queue[i][0], self.waiting_queue[i][1])
            for i in packet["indices"]
        ]
        enqueue_times = [self.waiting_queue[i][2] for i in packet["indices"]]
        for i in sorted(packet["indices"] + packet["expired"], reverse=True):
            _, req, _ = self.waiting_queue[i]
            self._fleet_arrivals.pop(id(req), None)
            del self.waiting_queue[i]

        self._drop_expired_fleet_requests(expired)
        if not selected:
            self._fleet_hold_wait_s = packet.get("hold_wait_s")
            return None

        if isinstance(selected[0][1], Req):
            reqs = [req for _, req in selected]
            output_count = sum(
                max(1, int(req.num_outputs_per_prompt or 1)) for req in reqs
            )
            action = self._is_fleet_action_request(reqs[0])
            self._record_batch_dispatch_metrics(
                request_count=len(reqs),
                output_count=output_count,
                queue_wait_ms=(time.monotonic() - min(enqueue_times)) * 1000.0,
                effective_max_output_count=(
                    self._batch_admission.max_admissible_batch_size(reqs[0])
                    if action
                    else output_count
                ),
                stop_reason=(
                    f"fleet_{self._fleet_config.policy}"
                    if action
                    else "head_ineligible"
                ),
            )
        return selected

    def _observe_fleet_batch_time(
        self,
        items: list[tuple[bytes | None, Any]],
        elapsed_ms: float,
        handler_result: Any,
    ) -> None:
        if not self._fleet_scheduler_enabled() or not items:
            return
        if isinstance(handler_result, OutputBatch):
            outputs = [handler_result]
        elif (
            isinstance(handler_result, list)
            and len(handler_result) == len(items)
            and all(isinstance(out, OutputBatch) for out in handler_result)
        ):
            outputs = handler_result
        else:
            return
        if any(
            out.error is not None or out.cancelled or out.deadline_expired
            for out in outputs
        ):
            return
        reqs = [req for _, req in items if self._is_fleet_action_request(req)]
        if len(reqs) != len(items):
            return
        steps = max(1, max(int(req.num_inference_steps or 1) for req in reqs))
        self._fleet_predictor.observe(len(reqs), steps, elapsed_ms)

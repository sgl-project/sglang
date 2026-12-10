# SPDX-License-Identifier: Apache-2.0
"""Pi0.5 stages used when Context and Action run on separate CUDA streams."""

from __future__ import annotations

import time
from contextlib import contextmanager

import torch

from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.vla import (
    VLAActionDenoisingStage,
    VLAPrefixEncodingStage,
    vla_options,
    vla_state,
    vla_timings,
)
from sglang.multimodal_gen.runtime.vla.pi05_segment import advance_pi05_segment


@contextmanager
def _time_stage(batches: list[Req], name: str):
    if not any(vla_options(req).get("return_timing", True) for req in batches):
        yield
        return
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    yield
    end.record()
    for req in batches:
        vla_state(req).setdefault("timing_events", {})[name] = (start, end)


def _copy_actions_to_host(actions: torch.Tensor, action_dim: int) -> torch.Tensor:
    host = torch.empty_like(actions, dtype=torch.float32, device="cpu", pin_memory=True)
    host.copy_(actions, non_blocking=True)
    return host[..., :action_dim]


def _resolve_vla_timing_events(batch: Req, timings: dict) -> None:
    state = vla_state(batch)
    for name, (start, end) in state.pop("timing_events", {}).items():
        elapsed = start.elapsed_time(end)
        if name == "action_denoise_ms" and "pi05_segment_length" in state:
            elapsed += timings.get(name, 0.0)
        timings[name] = elapsed


class Pi05OverlapPrefixEncodingStage(VLAPrefixEncodingStage):
    def _encode_prefix(self, batches, observation, **kwargs):
        if "action_stream" not in vla_state(batches[0]):
            return super()._encode_prefix(batches, observation, **kwargs)
        with _time_stage(batches, "prefix_ms"):
            return super()._encode_prefix(batches, observation, **kwargs)


class Pi05OverlapActionDenoisingStage(VLAActionDenoisingStage):
    def _run_actions(self, batches, observation, prefix_context, server_args):
        stream = vla_state(batches[0]).get("action_stream")
        if stream is None:
            return super()._run_actions(
                batches, observation, prefix_context, server_args
            )
        stream.wait_stream(torch.cuda.current_stream(stream.device))
        with torch.cuda.stream(stream):
            with _time_stage(batches, "action_denoise_ms"):
                actions = self._sample_actions(batches, observation, prefix_context)
            host = _copy_actions_to_host(
                actions, server_args.pipeline_config.output_action_dim
            )
        if len(batches) == 1:
            vla_state(batches[0])["actions_output"] = host[0]
        return host

    def _run_segmented_requests(self, batches, server_args):
        stream = vla_state(batches[0]).get("action_stream")
        if stream is None:
            return super()._run_segmented_requests(batches, server_args)
        model = self.policy_model
        action_dim = server_args.pipeline_config.output_action_dim
        stream.wait_stream(torch.cuda.current_stream(stream.device))
        with torch.cuda.stream(stream):
            for group in self._group_segments(batches, server_args, non_blocking=True):
                flows = [vla_state(batch)["pi05_flow"] for batch in group]
                with _time_stage(group, "action_denoise_ms"):
                    advance_pi05_segment(
                        model, flows, vla_state(group[0])["pi05_segment_length"]
                    )
                    for flow in flows:
                        if flow.remaining:
                            flow.compact()
                for batch, flow in zip(group, flows):
                    state = vla_state(batch)
                    if not flow.remaining:
                        state["actions_output"] = _copy_actions_to_host(
                            flow.x_t, action_dim
                        )[0]
                    state["parallel"] = model.action_parallel_info(flow.prefix)
                    timings = vla_timings(batch)
                    timings["actual_nfe"] = flow.steps_done
                    timings["segment_count"] = timings.get("segment_count", 0) + 1

        # A parked row may resume on a different stream. Finish compacting it
        # before releasing its original Context tensors or requeuing it.
        if any(vla_state(b)["pi05_flow"].remaining for b in batches):
            stream.synchronize()
        for batch in batches:
            state = vla_state(batch)
            flow = state["pi05_flow"]
            if not flow.remaining:
                continue  # The finalizer owns these buffers through the D2H copy.
            _resolve_vla_timing_events(batch, vla_timings(batch))
            state.pop("action_stream")
            state["prefix_context"] = flow.prefix
            state["actions"] = flow.x_t
            for key in (
                "prefix_context_group",
                "observation_group",
                "observation_batch",
            ):
                state.pop(key, None)
        return batches


def finish_vla_action_output(batch: Req, output: OutputBatch) -> None:
    """Materialize a pinned action chunk after the batch's copy event has completed."""
    started = time.perf_counter()
    payload = output.output[0]
    actions = payload["actions"].numpy()
    output_format = str(vla_options(batch).get("output_format") or "list").lower()
    payload["actions"] = actions if output_format == "numpy" else actions.tolist()
    if "timings" in payload:
        _resolve_vla_timing_events(batch, payload["timings"])
        payload["timings"]["postprocess_ms"] += (time.perf_counter() - started) * 1000

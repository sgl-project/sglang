# SPDX-License-Identifier: Apache-2.0
import time
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.multimodal_gen.configs.pipeline_configs.lingbot_va import (
    LingBotVALiberoConfig,
)
from sglang.multimodal_gen.configs.sample.lingbot_va import LingBotVASamplingParams
from sglang.multimodal_gen.runtime.managers.dynamic_batch_admission import (
    BatchAdmissionController,
)
from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
from sglang.multimodal_gen.runtime.managers.scheduler import Scheduler
from sglang.multimodal_gen.runtime.models.dits.lingbot_va import LingBotVATransformer
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.lingbot_va import (
    LingBotVAStage,
    LingBotVAState,
    PreparedChunk,
)
from sglang.multimodal_gen.runtime.realtime.action_chunk import ActionChunkConflict
from sglang.multimodal_gen.runtime.realtime.session import RealtimeSessionCache


@torch.inference_mode()
def test_grouped_flow_preserves_row_ownership_and_uses_the_prefix():
    config = LingBotVALiberoConfig(
        latent_shape=(2, 2),
        frame_chunk_size=2,
        action_per_frame=2,
        action_horizon=4,
        video_steps=1,
    )
    torch.manual_seed(42)
    transformer = LingBotVATransformer(
        num_attention_heads=1,
        attention_head_dim=12,
        text_dim=8,
        freq_dim=8,
        ffn_dim=24,
        num_layers=1,
    )
    # the real checkpoint provides these tables; the toy model has no loader
    for block in transformer.blocks:
        block.scale_shift_table.normal_(std=0.1)
    stage = LingBotVAStage(
        {
            "transformer": transformer,
            "vae": Mock(),
            "tokenizer": None,
            "text_encoder": None,
        },
        config,
    )

    def chunk(seed, prefix=None):
        rng = torch.Generator().manual_seed(seed)

        def noise(*shape):
            return torch.randn(shape, generator=rng)

        request = SimpleNamespace(
            num_inference_steps=2, extra={"vla": {}, "action_realtime": {}}
        )
        if prefix is not None:
            request.extra["action_realtime"]["action_prefix"] = prefix.T.numpy()
        return PreparedChunk(
            request=request,
            state=LingBotVAState(),
            prompt=str(seed),
            frame=0,
            text=noise(2, 4, 8),
            anchor=noise(1, 48, 1, 2, 2),
            history=[],
            cache=[],
            visual=noise(1, 48, 2, 2, 2),
            actions=noise(1, 30, 2, 2, 1),
            prefix=prefix,
        )

    left, right = chunk(1), chunk(2)
    stage.denoise([left, right], check_deadline=False)

    def output(row):
        return row.request.extra["vla"]["actions"]

    for row, seed in ((left, 1), (right, 2)):
        single = chunk(seed)
        stage.denoise([single])
        torch.testing.assert_close(output(row), output(single), atol=1e-5, rtol=1e-5)
        assert row.request.extra["vla"]["extras"]["policy_batch_size"] == 2

    prefix = torch.ones(7, 1)
    conditioned = chunk(1, prefix)
    prefix_inputs = []
    noise = conditioned.actions[0, :7, 1, 0, 0].clone()

    def observe_action_input(module, args, kwargs):
        if kwargs.get("action"):
            latents, timestep = args[:2]
            prefix_inputs.append(
                (latents[0, :7, 1, 0, 0].clone(), timestep[0, 1] / 1000)
            )

    with transformer.register_forward_pre_hook(observe_action_input, with_kwargs=True):
        stage.denoise([conditioned])
    torch.testing.assert_close(output(conditioned)[0, :1], prefix.T)
    assert len(prefix_inputs) == 2
    midway, sigma = prefix_inputs[1]
    assert 0 < sigma < 1
    torch.testing.assert_close(midway, prefix[:, 0] * (1 - sigma) + noise * sigma)


def test_dynamic_batch_skips_a_duplicate_non_head_session():
    args = SimpleNamespace(
        pipeline_config=LingBotVALiberoConfig(),
        model_path="lingbot-va",
        batching_mode="dynamic",
        batching_max_size=3,
        batching_config=None,
        batching_delay_ms=0,
        has_layerwise_offload_components=lambda: False,
    )
    scheduler = object.__new__(Scheduler)
    scheduler.server_args = args
    scheduler._batch_admission = BatchAdmissionController(args, gpu_id=0)
    scheduler._batch_metrics_enabled = False
    scheduler._batching_max_size = 3
    scheduler._batching_delay_s = 0
    scheduler.waiting_queue = deque()
    for i, name in enumerate(("a", "b", "b", "c")):
        sp = LingBotVASamplingParams(prompt="test", observation={"session_id": name})
        req = Req(request_id=str(i), sampling_params=sp)
        sp.apply_request_extra(req)
        scheduler.waiting_queue.append((None, req, time.monotonic()))
    assert [r.request_id for _, r in scheduler.get_next_batch_to_run()] == [
        "0",
        "1",
        "3",
    ]
    assert [r.request_id for _, r in scheduler.get_next_batch_to_run()] == ["2"]


def test_grouped_deadline_reports_only_committed_actions(monkeypatch):
    now_ms = 1000
    monkeypatch.setattr(time, "time_ns", lambda: now_ms * 1_000_000)
    worker = object.__new__(GPUWorker)
    cache = worker._realtime_sessions = RealtimeSessionCache()
    requests = []
    for name, deadline in (("a", 1001), ("b", 1000), ("c", 1002)):
        sp = LingBotVASamplingParams(prompt="test", observation={"session_id": name})
        req = Req(request_id=name, sampling_params=sp)
        sp.apply_request_extra(req)
        req.extra["action_realtime"] = {"start_step": 7, "deadline_unix_ms": deadline}
        cache.attach(req)
        requests.append(req)

    batch = OutputBatch(output=["first", "expired", "last"])
    worker._commit_action_batch(requests, batch)
    now_ms = 1003
    scheduler = object.__new__(Scheduler)
    scheduler.server_args = SimpleNamespace(pipeline_config=LingBotVALiberoConfig())
    scheduler.worker = Mock()
    scheduler.worker.execute_forward.return_value = batch
    scheduler._batching_max_size = 3
    scheduler._batching_delay_s = 0
    first, expired, last = scheduler._execute_generation_grouped(requests)
    assert first.output == ["first"] and first.error is None
    assert last.output == ["last"] and last.error is None
    assert expired.error == "action_deadline_exceeded" and expired.output is None
    scheduler.worker.execute_forward.assert_called_once_with(requests)

    for req in (requests[0], requests[2]):
        with pytest.raises(ActionChunkConflict):
            cache.attach(req)
    cache.attach(requests[1])

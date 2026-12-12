# SPDX-License-Identifier: Apache-2.0

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

import sglang.multimodal_gen.runtime.pipelines_core.stages.vla as vla
from sglang.multimodal_gen.configs.pipeline_configs.pi05 import Pi05PipelineConfig
from sglang.multimodal_gen.runtime.managers.pi05_overlap_scheduler import (
    Pi05OverlapScheduler,
)
from sglang.multimodal_gen.runtime.managers.scheduler import Scheduler
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.pi05_overlap import (
    Pi05OverlapActionDenoisingStage,
    Pi05OverlapPrefixEncodingStage,
)
from sglang.multimodal_gen.runtime.vla.prefix_cache import (
    PrefixContext,
    VLADensePrefixCache,
    slice_prefix_context,
)


class Model:
    device = torch.device("cpu")
    config = SimpleNamespace(action_horizon=3)

    def __init__(self):
        self.prefix_calls = self.noise_calls = self.native_calls = 0
        self.core_model = SimpleNamespace(prepare_denoise_layout=lambda *a, **kw: None)

    def _offload_action_expert_between_requests(self):
        return False

    def _can_use_action_sequence_parallel(self, *args):
        return False

    def ragged_actions_supported(self, prefix):
        return False

    def action_parallel_info(self, prefix):
        return {"action_sequence_parallel": False}

    def encode_prefix(self, observation, **kwargs):
        self.prefix_calls += 1
        self.last_prefix_graph = kwargs["use_cuda_graph"]
        n = observation.length
        kv = torch.ones(1, 1, n, 4, device=self.device)
        return PrefixContext(
            VLADensePrefixCache([(kv, kv.clone(), None)]),
            torch.ones(1, n, dtype=torch.bool, device=self.device),
            n,
            {"full_attention": True},
        )

    def sample_noise(self, size, generator=None):
        self.noise_calls += 1
        return torch.ones(size, 3, 4, device=self.device)

    def denoise_step(self, pc, x, t, **kwargs):
        return 0.2 * x.sin() + t[:, None, None] * 0.1

    def sample_actions(self, observation, pc, **kwargs):
        self.native_calls += 1
        return torch.zeros(1, 3, 4)


def request(name, steps, length):
    return SimpleNamespace(
        request_id=name,
        num_inference_steps=steps,
        is_warmup=False,
        generator=None,
        prompt="task",
        metrics=None,
        extra={
            "vla": {
                "observation": {"length": length},
                "options": {"enable_cuda_graph": False},
            }
        },
    )


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(vla, "get_vla_split_group", lambda: None)
    model = Model()
    calls = []

    def preprocess(raw):
        calls.append(raw)
        return SimpleNamespace(length=raw["length"], batch_size=1, noise=None)

    args = SimpleNamespace(
        disable_conditioning_cache=True,
        pipeline_config=Pi05PipelineConfig(
            enable_segmented_actions=True,
            empty_cache_after_prefix=False,
            output_action_dim=4,
        ),
    )
    return (
        model,
        calls,
        args,
        vla.VLAObservationPreprocessStage(preprocess),
        vla.VLAPrefixEncodingStage(model, None),
        vla.VLAActionDenoisingStage(model),
        vla.VLAActionPostprocessStage(),
    )


def test_stage_resume_skips_preprocessing_prefix_and_noise(setup):
    model, calls, args, prep, prefix, action, post = setup
    a, b, c = request("a", 3, 2), request("b", 5, 5), request("c", 4, 3)

    def run(reqs, length):
        for req in reqs:
            vla.vla_state(req)["pi05_segment_length"] = length
            prep.forward(req, args)
            prefix.forward(req, args)
        action.run_grouped_requests(reqs, args)
        return [post.forward(req, args) for req in reqs]

    results = run([a, b], 3)
    assert "actions" in results[0].output[0]
    assert results[1].output == [None]
    original_prefix = vla.vla_state(b)["prefix_context"]
    results = run([b, c], 2)
    assert results[0].output[0]["parameters"]["num_inference_steps"] == 5
    assert results[1].output == [None]
    assert model.prefix_calls == model.noise_calls == len(calls) == 3
    assert model.native_calls == 0
    assert model.last_prefix_graph is False
    assert vla.vla_state(b)["prefix_context"] is original_prefix
    assert vla.vla_state(c)["pi05_flow"].remaining == 2


def test_unmarked_request_uses_existing_whole_trajectory_path(setup):
    model, calls, args, prep, prefix, action, post = setup
    args.pipeline_config.enable_segmented_actions = False
    req = request("native", 5, 3)
    prep.forward(req, args)
    prefix.forward(req, args)
    action.forward(req, args)
    result = post.forward(req, args)
    assert model.native_calls == 1 and model.noise_calls == 0
    assert "pi05_flow" not in vla.vla_state(req)
    assert result.output[0]["parameters"] == {"num_inference_steps": 5}
    assert result.output[0]["actions"] == [[0.0] * 4] * 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA streams")
def test_segmented_overlap_replies_when_each_request_finishes(setup):
    model, _, args, prep, prefix, action, post = setup
    model.device = torch.device("cuda")
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.server_args = args
    scheduler.waiting_queue = deque()
    scheduler._pi05_arrivals = {}
    scheduler._inflight_finalizes = deque()
    replies = {}

    def dispatch(items):
        reqs = [req for _, req in items]
        for req in reqs:
            prep.forward(req, args)
            prefix.forward(req, args)
        action.run_grouped_requests(reqs, args)
        return [post.forward(req, args) for req in reqs]

    def reply(item, output):
        assert output.error is None
        assert {"pi05_flow", "pi05_segment_length", "prefix_context"}.isdisjoint(
            vla.vla_state(item[1])
        )
        replies[item[0]] = output.output[0]

    scheduler._dispatch_items = dispatch
    scheduler._return_item_result = reply
    reference = request("reference", 10, 3)
    vla.vla_state(reference)["pi05_segment_length"] = 10
    expected = dispatch([(None, reference)])[0].output[0]["actions"]
    args.pipeline_config.enable_context_action_overlap = True
    prefix = Pi05OverlapPrefixEncodingStage(model, None)
    action = Pi05OverlapActionDenoisingStage(model)
    short, long = request("short", 3, 3), request("long", 10, 3)
    overlap = Pi05OverlapScheduler.__new__(Pi05OverlapScheduler)
    overlap.scheduler = scheduler
    overlap.context_stream, overlap.action_stream = (
        torch.cuda.Stream(),
        torch.cuda.Stream(),
    )
    return_actions = overlap._return_actions

    def finalize(items, outputs, done, start):
        for _, req in items:
            state = vla.vla_state(req)
            assert state["pi05_flow"].remaining == 0
            assert state["prefix_context"] is not None
        return_actions(items, outputs, done, start)

    overlap._return_actions = finalize
    with ThreadPoolExecutor(1) as scheduler._finalize_executor:
        overlap._dispatch([(b"a", short), (b"b", long)])
        scheduler._inflight_finalizes.popleft().result(timeout=30)
        assert set(replies) == {b"a"}
        assert replies[b"a"]["timings"]["actual_nfe"] == 3
        client, survivor, _ = scheduler.waiting_queue.popleft()
        assert survivor is long and vla.vla_state(long)["pi05_flow"].remaining == 7
        first_segment_ms = vla.vla_timings(survivor)["action_denoise_ms"]
        overlap._dispatch([(client, survivor)])
        scheduler._inflight_finalizes.popleft().result(timeout=30)
    assert not scheduler.waiting_queue
    assert replies[b"b"]["actions"] == expected
    timings = replies[b"b"]["timings"]
    assert timings["segment_count"] == 2 and timings["actual_nfe"] == 10
    assert 0 < first_segment_ms < timings["action_denoise_ms"]


def test_parked_request_releases_retired_cohort_storage(setup):
    """A survivor must not retain the original batched prefix or observations."""
    _, _, args, prep, _, action, post = setup
    a, b = request("short", 3, 5), request("long", 5, 5)
    kv = torch.ones(2, 1, 5, 4)
    group = PrefixContext(
        VLADensePrefixCache([(kv, kv.clone(), None)]),
        torch.ones(2, 5, dtype=torch.bool),
        5,
        {"full_attention": True},
    )
    for i, req in enumerate((a, b)):
        prep.forward(req, args)
        vla.vla_state(req).update(
            pi05_segment_length=3,
            prefix_context=slice_prefix_context(group, i),
            prefix_context_group=group,
            observation_group=object(),
        )
    action.run_grouped_requests([a, b], args)
    state = vla.vla_state(b)
    flow = state["pi05_flow"]
    assert flow.remaining == 2
    assert (
        not {"prefix_context_group", "observation_group", "observation_batch"}
        & state.keys()
    )
    compact = state["prefix_context"]
    assert compact is flow.prefix
    tensors = [compact.prefix_pad_masks, flow.x_t]
    tensors.extend(compact.past_key_values[0][:2])
    for tensor in tensors:
        assert (
            tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
        )
    torch.testing.assert_close(compact.past_key_values[0][0], kv[1:])
    # Repeated parking is zero-copy for an already compact prefix.
    latent = flow.x_t
    flow.compact()
    assert flow.prefix is compact
    assert flow.x_t is latent
    state["pi05_segment_length"] = 2
    action.forward(b, args)
    resumed = post.forward(b, args).output[0]["actions"]
    native = request("reference", 5, 5)
    prep.forward(native, args)
    vla.vla_state(native).update(
        pi05_segment_length=5, prefix_context=slice_prefix_context(group, 1)
    )
    action.forward(native, args)
    assert resumed == post.forward(native, args).output[0]["actions"]


def test_marked_request_requires_opt_in(setup):
    _, _, args, prep, prefix, action, _ = setup
    args.pipeline_config.enable_segmented_actions = False
    req = request("a", 3, 3)
    vla.vla_state(req)["pi05_segment_length"] = 3
    prep.forward(req, args)
    prefix.forward(req, args)
    with pytest.raises(RuntimeError, match="not enabled"):
        action.forward(req, args)


def test_runtime_rejects_split_execution(setup, monkeypatch):
    _, _, args, _, _, action, _ = setup
    req = request("a", 3, 3)
    vla.vla_state(req)["pi05_segment_length"] = 3
    monkeypatch.setattr(vla, "get_vla_split_group", lambda: object())
    with pytest.raises(RuntimeError, match="split VLA"):
        action.forward(req, args)


def test_segment_disables_mutable_prefix_graph_output(setup):
    _, _, args, prep, prefix, _, _ = setup
    req = request("a", 3, 3)
    vla.vla_state(req)["options"]["enable_cuda_graph"] = True
    assert vla._cuda_graph_enabled(req) is True
    vla.vla_state(req)["pi05_segment_length"] = 3
    assert vla._cuda_graph_enabled(req) is False

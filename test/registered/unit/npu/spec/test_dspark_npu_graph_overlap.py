"""CPU contracts for token-keyed NPU graphs and overlapped confidence relay."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.overlap_utils import (
    CONFIDENCE_RELAY_RING_DEPTH,
    CONFIDENCE_RELAY_RING_LAG,
    ConfidenceRelay,
)
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")


def test_npu_compact_verify_leaves_replay_metadata_to_graph_loader():
    from sglang.srt.hardware_backend.npu.dsv4 import dsv4_common_hooks
    from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
        NPUCudaGraphBackend,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.speculative import dflash_info, spec_utils
    from sglang.srt.speculative.dspark_components import dspark_verify

    runner = SimpleNamespace(
        device="cpu", decode_cuda_graph_runner=Mock(ragged_verify_mode=True)
    )
    # Use the real readiness flag; mock batch allocation and NPU operations only.
    forward_batch = ForwardBatch.__new__(ForwardBatch)
    forward_batch.forward_metadata_ready = False
    backend = NPUCudaGraphBackend.__new__(NPUCudaGraphBackend)
    backend._decode_runner = runner.decode_cuda_graph_runner
    target = Mock(model_runner=runner)
    executor = dspark_verify.TargetVerifyExecutor.__new__(
        dspark_verify.TargetVerifyExecutor
    )
    executor.model_runner = runner
    executor.target_worker = target
    executor.verify_epilogue = None
    executor.verify_num_draft_tokens = 9
    executor._target_is_dsv41 = False
    layout = RaggedVerifyLayout.from_verify_lens_device(
        verify_lens=torch.tensor([3]), graph_num_tokens=8
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        seq_lens_cpu=torch.tensor([7]),
        seq_lens_sum=7,
    )
    with (
        patch.object(ForwardBatch, "init_new", return_value=forward_batch) as init,
        patch.object(dflash_info, "_is_npu", True),
        patch.object(dspark_verify, "_is_npu", True),
        patch.object(dsv4_common_hooks, "maybe_build_dsv4_verify_bundle"),
        patch.object(spec_utils, "prepare_mamba_track_for_verify"),
    ):
        executor._run_ragged(
            batch=batch,
            layout=layout,
            ragged_window=SimpleNamespace(
                verify_ids=torch.arange(8),
                positions=torch.arange(8),
                verify_cache_loc=torch.arange(8),
                window_index=torch.arange(8),
            ),
            iteration_ids=None,
        )

    target.forward_batch_generation.assert_called_once_with(
        batch=None, forward_batch=forward_batch, is_verify=True
    )
    assert init.call_args.kwargs["ragged_verify_layout"] is layout
    runner.decode_cuda_graph_runner.load_batch.assert_not_called()
    assert forward_batch.needs_forward_metadata_init()
    assert not backend.prepare_replay(forward_batch)


def test_confidence_relay_lag_generation_and_source_fence():
    events = [Mock() for _ in range(CONFIDENCE_RELAY_RING_DEPTH)]
    relay = ConfidenceRelay(
        device=torch.device("cpu"),
        req_pool_size=3,
        pool=SimpleNamespace(req_generation=torch.tensor([2, 3, 4])),
    )
    relay.initialized = True
    relay.confidence_buf = torch.zeros(3, 2)
    relay.conf_ring = torch.zeros(CONFIDENCE_RELAY_RING_DEPTH, 3, 2)
    relay.gen_ring = torch.zeros(CONFIDENCE_RELAY_RING_DEPTH, 3, dtype=torch.int64)
    relay.copy_done = events
    stream, ready = Mock(), Mock()
    module = SimpleNamespace(
        stream=lambda s: nullcontext(), current_stream=Mock(return_value=stream)
    )
    batch = SimpleNamespace(
        spec_info=SimpleNamespace(future_indices=torch.tensor([1])),
        req_pool_indices_cpu=torch.tensor([1]),
    )
    with patch("torch.get_device_module", return_value=module):
        for i in range(CONFIDENCE_RELAY_RING_LAG):
            relay.scatter(torch.tensor([1]), torch.tensor([[0.1 + i * 0.1, 0.5]]))
            relay.issue_ring_copy(stream=stream, publish_ready=ready)
            if i + 1 < CONFIDENCE_RELAY_RING_LAG:
                assert relay.resolve(batch, stream=stream, publish_ready=ready) is None
        resolved = relay.resolve(batch, stream=stream, publish_ready=ready)
        events[0].synchronize.assert_called_once_with()
        assert resolved.generation.tolist() == [3]
        torch.testing.assert_close(resolved.confidence, torch.tensor([[0.1, 0.5]]))
        with patch("sglang.srt.managers.overlap_utils._is_npu", True):
            relay.scatter(torch.tensor([1]), torch.tensor([[0.8, 0.9]]))
        stream.wait_event.assert_called_with(
            events[(relay.ring_pos - 1) % CONFIDENCE_RELAY_RING_DEPTH]
        )


def test_ragged_verify_keeps_existing_cpu_length_contract():
    from sglang.srt.speculative.dspark_components import dspark_verify

    executor = dspark_verify.TargetVerifyExecutor.__new__(
        dspark_verify.TargetVerifyExecutor
    )
    executor.verify_num_draft_tokens = 8
    executor._forward_prepared_verify = Mock(return_value="launched")
    prefix = torch.tensor([7, 15])
    batch = SimpleNamespace(seq_lens_cpu=prefix, seq_lens_sum=22)
    layout = RaggedVerifyLayout.from_verify_lens_device(
        verify_lens=torch.tensor([2, 4]), graph_num_tokens=8
    )
    window = SimpleNamespace(
        verify_ids=torch.arange(8),
        positions=torch.arange(8),
        verify_cache_loc=torch.arange(8),
        window_index=torch.arange(8),
    )
    with patch.object(dspark_verify, "_is_npu", True):
        result = executor._run_ragged(
            batch=batch,
            layout=layout,
            ragged_window=window,
            iteration_ids=None,
        )
    assert result == "launched"
    assert batch.seq_lens_cpu.tolist() == [9, 19]
    assert batch.seq_lens_sum == 28


@pytest.mark.parametrize("model_type", ["deepseek_v41", "deepseek_v41_text"])
def test_ragged_verify_dsv41_uses_upper_bound_without_verify_lens_d2h(model_type):
    from sglang.srt.speculative.dspark_components import dspark_verify

    target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type=model_type)
            )
        ),
        random_seed=0,
    )
    executor = dspark_verify.TargetVerifyExecutor(
        target_worker=target_worker,
        gamma=7,
        verify_num_draft_tokens=8,
        model_runner=target_worker.model_runner,
        tp_sync=SimpleNamespace(),
    )
    executor._forward_prepared_verify = Mock(return_value="launched")

    prefix = torch.tensor([7, 15])
    batch = SimpleNamespace(seq_lens_cpu=prefix, seq_lens_sum=22)

    class _NoD2HTensor:
        def cpu(self):
            raise AssertionError("unexpected D2H sync on layout.verify_lens")

    layout = SimpleNamespace(verify_lens=_NoD2HTensor(), verify_lens_cpu=None)
    window = SimpleNamespace(
        verify_ids=torch.arange(8),
        positions=torch.arange(8),
        verify_cache_loc=torch.arange(8),
        window_index=torch.arange(8),
    )
    with patch.object(dspark_verify, "_is_npu", True):
        result = executor._run_ragged(
            batch=batch,
            layout=layout,
            ragged_window=window,
            iteration_ids=None,
        )
    assert result == "launched"
    assert batch.seq_lens_cpu.tolist() == [15, 23]
    assert batch.seq_lens_sum == 38

    # When verify_lens_cpu is already available on host, keep exact lengths.
    batch_exact = SimpleNamespace(seq_lens_cpu=prefix, seq_lens_sum=22)
    layout_exact = SimpleNamespace(verify_lens=_NoD2HTensor(), verify_lens_cpu=[2, 4])
    with patch.object(dspark_verify, "_is_npu", True):
        executor._run_ragged(
            batch=batch_exact,
            layout=layout_exact,
            ragged_window=window,
            iteration_ids=None,
        )
    assert batch_exact.seq_lens_cpu.tolist() == [9, 19]
    assert batch_exact.seq_lens_sum == 28


@pytest.mark.parametrize(
    ("backend", "needs_confidence_relay", "expected_d2h_syncs"),
    [
        ("cpu", True, 0),
        ("hip", True, 0),
        ("npu", False, 2),
        ("cuda", False, 2),
    ],
)
def test_future_map_resolves_cpu_seq_lens(
    backend, needs_confidence_relay, expected_d2h_syncs
):
    from sglang.srt.managers import overlap_utils
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    pool = SimpleNamespace(req_to_token=torch.arange(128).reshape(4, 32))
    indices = torch.tensor([1])
    mixed_indices = torch.tensor([3])
    batch = SimpleNamespace(
        spec_info=SimpleNamespace(future_indices=indices),
        req_pool_indices_cpu=indices,
        mix_running_indices=mixed_indices,
        mix_running_indices_cpu=mixed_indices,
        out_cache_loc=torch.zeros(1, dtype=torch.int64),
        prefix_lens=[0],
    )
    stream = Mock()
    empty = torch.empty

    def cpu_empty(*args, pin_memory=False, **kwargs):
        return empty(*args, **kwargs)

    with (
        envs.SGLANG_PLB_STREAM_PRIORITY.override(-1),
        patch.object(overlap_utils, "_is_cuda", backend == "cuda"),
        patch.object(overlap_utils, "_is_hip", backend == "hip"),
        patch.object(overlap_utils, "_is_npu", backend == "npu"),
        patch.object(torch.cpu, "Stream", return_value=stream) as create_stream,
        patch.object(torch.cpu, "stream", return_value=nullcontext()),
    ):
        with patch.object(torch, "empty", side_effect=cpu_empty):
            future = overlap_utils.FutureMap(
                "cpu",
                SpeculativeAlgorithm.DSPARK,
                pool,
                needs_confidence_relay=needs_confidence_relay,
            )
        future.publish(indices, torch.tensor([7]))
        future.resolve_seq_lens_cpu(batch)
        assert batch.seq_lens_cpu.tolist() == [7]
        assert batch.seq_lens_sum == 7

        future.publish(mixed_indices, torch.tensor([9]))
        future.resolve_mixed_spec_tails(batch)
        assert batch.seq_lens_cpu.tolist() == [10]
        assert batch.prefix_lens == [9]
        assert batch.out_cache_loc.tolist() == [pool.req_to_token[3, 9].item()]
        assert stream.synchronize.call_count == expected_d2h_syncs
        if expected_d2h_syncs:
            create_stream.assert_called_once_with(priority=-1)
        else:
            create_stream.assert_not_called()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

"""CPU tests for accelerator feature offload and readiness before re-upload."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import mm_schedule, mm_utils

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _tensor(device, order, name, numel=6):
    tensor = Mock(spec=torch.Tensor)
    tensor.device = torch.device(device)
    tensor.is_cpu = tensor.device.type == "cpu"
    tensor.is_cuda = tensor.device.type == "cuda"
    tensor.numel.return_value = numel
    tensor.element_size.return_value = 4
    tensor.record_stream.side_effect = lambda stream: order.append((name, "record"))
    host = Mock(spec=torch.Tensor)
    host.device = torch.device("cpu")
    host.is_cpu = True
    tensor.to.side_effect = lambda *args, **kwargs: order.append((name, "copy")) or host
    return tensor, host


def _item(feature=None, precomputed=None, keep=False):
    return SimpleNamespace(
        feature=feature,
        precomputed_embeddings=precomputed,
        keep_device_embedding=keep,
        offsets=[(0, 1)],
    )


@pytest.mark.parametrize("accelerator", ["cuda:0", "xpu:0"])
def test_offload_records_source_before_copy_and_reuses_event(accelerator):
    device = accelerator
    order = []
    feature, host = _tensor(device, order, "feature")
    cpu = torch.ones(2)
    item = _item(feature)
    requests = [None, SimpleNamespace(mm_items=[item, _item(cpu), _item("proxy")])]
    stream = Mock()
    event = Mock()
    event.record.side_effect = lambda stream: order.append(("event", "record"))
    module = SimpleNamespace(
        current_stream=Mock(return_value=stream), Event=Mock(return_value=event)
    )
    with (
        patch.object(mm_schedule, "host_offload_event", None),
        patch.object(torch, "get_device_module", return_value=module) as get_module,
    ):
        assert mm_schedule.offload_mm_features(requests, torch.device(device)) == 24
        assert item.feature is host
        assert requests[1].mm_items[1].feature is cpu
        feature.record_stream.assert_called_once_with(stream)
        feature.to.assert_called_once_with("cpu", non_blocking=True)
        assert order == [
            ("feature", "record"),
            ("feature", "copy"),
            ("event", "record"),
        ]
        assert mm_schedule.host_offload_event is event
        module.current_stream.assert_called_with(torch.device(device))
        assert all(
            call.args == (torch.device(device),) for call in get_module.call_args_list
        )
        # Even a zero-length device tensor queues a copy and needs a readiness event.
        empty, _ = _tensor(device, order, "empty", numel=0)
        item.feature = empty
        assert mm_schedule.offload_mm_features(requests, torch.device(device)) == 0
        assert event.record.call_count == 2
        module.Event.assert_called_once_with()
        assert mm_schedule.offload_mm_features(requests, torch.device(device)) == 0
        assert event.record.call_count == 2


@pytest.mark.parametrize(
    "language_only,keep", [(False, False), (True, False), (True, True)]
)
def test_precomputed_offload_respects_language_only_and_retention(language_only, keep):
    order = []
    precomputed, host = _tensor("xpu:0", order, "embedding")
    item = _item(precomputed=precomputed, keep=keep)
    stream, event = Mock(), Mock()
    module = SimpleNamespace(
        current_stream=Mock(return_value=stream), Event=Mock(return_value=event)
    )
    with (
        patch.object(mm_schedule, "host_offload_event", None),
        patch.object(torch, "get_device_module", return_value=module),
    ):
        nbytes = mm_schedule.offload_mm_features(
            [SimpleNamespace(mm_items=[item])],
            torch.device("xpu:0"),
            language_only=language_only,
        )
        if language_only and not keep:
            assert nbytes == 24
            assert item.precomputed_embeddings is host
            precomputed.record_stream.assert_called_once_with(stream)
            precomputed.to.assert_called_once_with("cpu", non_blocking=True)
            event.record.assert_called_once_with(stream)
        else:
            assert nbytes == 0
            assert item.precomputed_embeddings is precomputed
            precomputed.to.assert_not_called()
            module.Event.assert_not_called()


def test_cpu_worker_and_empty_requests_do_not_offload():
    order = []
    feature, _ = _tensor("xpu:0", order, "feature")
    item = _item(feature)
    with patch.object(torch, "get_device_module") as get_module:
        assert (
            mm_schedule.offload_mm_features(
                [SimpleNamespace(mm_items=[item])], torch.device("cpu")
            )
            == 0
        )
        assert mm_schedule.offload_mm_features([], torch.device("xpu:0")) == 0
    assert item.feature is feature
    feature.to.assert_not_called()
    get_module.assert_not_called()


def test_backend_without_stream_or_event_support_does_not_offload():
    for module in (
        SimpleNamespace(),
        SimpleNamespace(current_stream=Mock()),
        SimpleNamespace(Event=Mock()),
    ):
        host = torch.ones(2)
        feature, _ = _tensor("mps", [], "feature")
        precomputed, _ = _tensor("mps", [], "embedding")
        item = _item(feature, precomputed)
        requests = [SimpleNamespace(mm_items=[_item(host), item])]
        with (
            patch.object(mm_schedule, "host_offload_event", None),
            patch.object(torch, "get_device_module", return_value=module),
        ):
            # Host-only batches must also avoid unsupported stream lookups.
            assert (
                mm_schedule.offload_mm_features(
                    [SimpleNamespace(mm_items=[_item(host)])], torch.device("mps")
                )
                == 0
            )
            assert (
                mm_schedule.offload_mm_features(
                    requests, torch.device("mps"), language_only=True
                )
                == 0
            )
            assert mm_schedule.host_offload_event is None
        assert item.feature is feature
        assert item.precomputed_embeddings is precomputed
        feature.to.assert_not_called()
        precomputed.to.assert_not_called()
        for function in vars(module).values():
            function.assert_not_called()


def test_offload_leaves_other_accelerator_features_alone():
    feature, _ = _tensor("cuda:0", [], "feature")
    item = _item(feature)
    module = SimpleNamespace(current_stream=Mock(), Event=Mock())
    with (
        patch.object(mm_schedule, "host_offload_event", None),
        patch.object(torch, "get_device_module", return_value=module),
    ):
        assert (
            mm_schedule.offload_mm_features(
                [SimpleNamespace(mm_items=[item])], torch.device("xpu:0")
            )
            == 0
        )
    assert item.feature is feature
    feature.to.assert_not_called()
    module.Event.assert_not_called()
    module.current_stream.assert_not_called()


@pytest.mark.parametrize("accelerator", ["cuda:0", "xpu:0"])
def test_upload_waits_on_device_stream_before_copy(accelerator):
    device = accelerator
    order = []
    feature, uploaded = _tensor("cpu", order, "feature")
    item = _item(feature)
    event, stream = Mock(), Mock()
    stream.wait_event.side_effect = lambda event: order.append(("event", "wait"))
    module = SimpleNamespace(current_stream=Mock(return_value=stream))
    with (
        patch.object(mm_schedule, "host_offload_event", event),
        patch.object(torch, "get_device_module", return_value=module) as get_module,
    ):
        mm_schedule._move_items_to_device(
            [item], torch.device(device), lambda items: None
        )
    assert order == [("event", "wait"), ("feature", "copy")]
    assert item.feature is uploaded
    get_module.assert_called_once_with(torch.device(device))
    module.current_stream.assert_called_once_with(torch.device(device))
    stream.wait_event.assert_called_once_with(event)
    feature.to.assert_called_once_with(torch.device(device), non_blocking=True)
    event.synchronize.assert_not_called()


def test_cpu_consumer_synchronizes_before_host_use():
    feature = torch.ones(2)
    event = Mock()
    with (
        patch.object(mm_schedule, "host_offload_event", event),
        patch.object(torch, "get_device_module") as get_module,
    ):
        mm_schedule._move_items_to_device(
            [_item(feature)], torch.device("cpu"), lambda items: None
        )
    event.synchronize.assert_called_once_with()
    get_module.assert_not_called()


def test_deferred_encoder_synchronizes_without_eager_upload():
    feature, _ = _tensor("cpu", [], "feature")
    event = Mock()
    with (
        patch.object(mm_schedule, "host_offload_event", event),
        patch.object(
            mm_schedule, "_can_skip_pre_embed_feature_move", return_value=True
        ),
        patch.object(torch, "get_device_module") as get_module,
    ):
        mm_schedule._move_items_to_device(
            [_item(feature)], torch.device("xpu:0"), lambda items: None
        )
    event.synchronize.assert_called_once_with()
    feature.to.assert_not_called()
    get_module.assert_not_called()


def test_precomputed_host_read_synchronizes_generic_event():
    embedding = torch.zeros(2, 3)
    event = Mock()
    event.synchronize.side_effect = lambda: embedding.fill_(7)
    with patch.object(mm_schedule, "host_offload_event", event):
        result = mm_schedule._get_precomputed_embedding(
            [_item(precomputed=embedding)], [0, 1], [0], [2], [[(0, 1)]]
        )
    event.synchronize.assert_called_once_with()
    torch.testing.assert_close(result, torch.full((2, 3), 7.0))


@pytest.mark.parametrize("accelerator", ["cuda:0", "xpu:0", "cpu"])
def test_prepare_mm_inputs_calls_shared_offload(accelerator):
    device = accelerator
    embed_tokens = Mock()
    model = SimpleNamespace(get_input_embeddings=lambda: embed_tokens)
    request = SimpleNamespace(mm_items=[])
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_decode=lambda: False, is_target_verify=lambda: False
        ),
        contains_mm_inputs=lambda: True,
        mm_inputs=[request],
        extend_prefix_lens_cpu=[0],
        extend_seq_lens_cpu=[2],
        spec_algorithm=None,
        input_embeds=None,
    )
    embeddings = Mock(spec=torch.Tensor)
    embeddings.device = torch.device(device)
    with (
        patch.object(mm_utils, "embed_mm_inputs", return_value=(embeddings, {})),
        patch.object(mm_utils, "get_server_args", return_value=None),
        patch.object(
            mm_utils, "get_disagg", return_value=SimpleNamespace(language_only=True)
        ),
        patch.object(mm_utils, "offload_mm_features") as offload,
    ):
        result = mm_utils.prepare_mm_inputs(torch.tensor([1, 2]), batch, model, {})
    if device == "cpu":
        offload.assert_not_called()
    else:
        offload.assert_called_once_with(
            [request], torch.device(device), language_only=True
        )
    assert result is embeddings
    assert batch.mm_inputs is None
    assert batch.mm_input_embeds is embeddings


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))

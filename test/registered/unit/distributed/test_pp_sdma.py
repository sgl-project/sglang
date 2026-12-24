# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for the PP SDMA slot protocol and tensor-dict integration."""

import unittest
from collections import deque
from contextlib import nullcontext
from unittest.mock import Mock, call, patch

import torch
from sglang.srt.distributed.device_communicators.pp_sdma import PipelineSDMA
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _channel(rank):
    channel = object.__new__(PipelineSDMA)
    channel.rank = rank
    channel.capacity = 512
    channel.minimum = 16
    channel.slots = 1
    channel.split_ready = channel.timing = False
    channel.aux_stream = None
    channel._pending = deque()
    channel.device = torch.device("cuda", rank)
    channel.peers = {1 - rank: 4096 * (2 - rank)}
    channel.buffer = Mock()
    channel.buffer.data_ptr.return_value = 4096 * (rank + 1)
    channel.hip = Mock()
    channel.hip.hipStreamWaitValue32.return_value = 0
    channel.hip.hipStreamWriteValue32.return_value = 0
    channel.stream = Mock(cuda_stream=42)
    channel._copy = Mock()
    channel.sent = channel.received = 0
    return channel


def _proxy(rank, address, size):
    tensor = Mock(device=torch.device("cuda", rank), nbytes=size)
    tensor.is_contiguous.return_value = True
    tensor.is_conj.return_value = tensor.is_neg.return_value = False
    tensor.data_ptr.return_value = address
    return tensor


class TestPPDMASlot(unittest.TestCase):
    def test_send_and_receive_obey_ticket_order_and_wrap(self):
        source, target = _channel(0), _channel(1)
        src = [_proxy(0, 100, 16), _proxy(0, 200, 4), _proxy(0, 300, 256)]
        dst = [_proxy(1, 400, 16), _proxy(1, 500, 256)]
        source.hip.attach_mock(source._copy, "copy")
        target.hip.attach_mock(target._copy, "copy")
        current = Mock(cuda_stream=55)
        mask = (1 << 32) - 1
        for previous in [0, 1, mask]:
            source.sent = target.received = previous
            source.hip.reset_mock()
            target.hip.reset_mock()
            with patch.object(torch.cuda, "current_stream", return_value=current):
                offsets, seq, event = source.send(1, src)
                self.assertEqual(offsets, {0: 0, 2: 256})
                self.assertEqual(seq, (previous + 1) & mask)
                self.assertIs(event, source.stream.record_event.return_value)
                source.stream.wait_stream.assert_called_with(current)
                src[0].record_stream.assert_called_with(source.stream)
                src[1].record_stream.assert_not_called()
                target.receive(0, [(dst[0], seq, 0), (dst[1], seq, 256)])
            self.assertEqual(
                source.hip.mock_calls,
                [
                    call.hipStreamWaitValue32(42, 4096 + 128, previous, 1, mask),
                    call.copy(42, 8192 + 512, 100, 16),
                    call.copy(42, 8192 + 768, 300, 256),
                    call.hipStreamWriteValue32(42, 8192, seq, 0),
                ],
            )
            self.assertEqual(
                target.hip.mock_calls,
                [
                    call.hipStreamWaitValue32(55, 8192, seq, 1, mask),
                    call.copy(55, 400, 8192 + 512, 16),
                    call.copy(55, 500, 8192 + 768, 256),
                    call.hipStreamWriteValue32(55, 4096 + 128, seq, 0),
                ],
            )
            self.assertEqual(target.received, previous + 1)
            self.assertEqual(source.sent, previous + 1)

    def test_fallback_does_not_touch_stream_or_advance_ticket(self):
        source = _channel(0)
        strided = _proxy(0, 100, 64)
        strided.is_contiguous.return_value = False
        self.assertIsNone(source.send(2, [_proxy(0, 100, 64)]))
        self.assertIsNone(source.send(1, [torch.zeros(512), strided]))
        self.assertIsNone(source.send(1, [_proxy(1, 100, 64)]))
        self.assertIsNone(source.send(1, [_proxy(0, 100, 15)]))
        self.assertIsNone(source.send(1, [_proxy(0, 100, 513)]))
        self.assertIsNone(source.send(1, [_proxy(0, 100, 257), _proxy(0, 500, 16)]))
        self.assertEqual(source.sent, 0)
        source.stream.wait_stream.assert_not_called()

    def test_bad_metadata_fails_before_wait(self):
        target = _channel(1)
        for src, rank, seq, offset in [
            (2, 1, 1, 0),
            (0, 0, 1, 0),
            (0, 1, 2, 0),
            (0, 1, 1, -1),
            (0, 1, 1, 511),
        ]:
            with self.assertRaises(RuntimeError):
                target.receive(src, [(_proxy(rank, 400, 16), seq, offset)])
        target.hip.hipStreamWaitValue32.assert_not_called()
        self.assertEqual(target.received, 0)

    def test_missing_or_incompatible_peer_disables_pipeline(self):
        def setup(channel, group, device):
            channel.handle = b"local"
            channel.capacity = 512
            channel.minimum = 16
            channel.slots = 1
            channel.split_ready = channel.timing = False
            channel.rank = 0

        for other in (
            None,
            (b"peer", 256, 16, 1, False, False),
            (b"peer", 512, 32, 1, False, False),
            (b"peer", 512, 16, 3, False, False),
            (b"peer", 512, 16, 1, True, False),
            (b"peer", 512, 16, 1, False, True),
        ):

            def exchange(peers, handle, group, other=other):
                peers[:] = [handle, other]

            with (
                patch.object(torch.cuda, "device", return_value=nullcontext()),
                patch.object(PipelineSDMA, "__init__", setup),
                patch.object(PipelineSDMA, "_map") as map_peer,
                patch.object(torch.distributed, "get_world_size", return_value=2),
                patch.object(torch.distributed, "all_gather_object", exchange),
            ):
                self.assertIsNone(PipelineSDMA.create(object(), torch.device("cpu")))
                map_peer.assert_not_called()


class TestPPDMAWire(unittest.TestCase):
    def test_mixed_dictionary_with_and_without_host_receive(self):
        for split in (False, True):
            with self.subTest(split=split):
                self._round_trip(split)

    def test_dspark_aux_tensor_ordinal_vs_filtered_entry_index(self):
        for split in (False, True):
            for defer in (False, True):
                with self.subTest(split_host=split, defer_aux=defer):
                    self._round_trip(split, with_aux=True, defer=defer)

    def _round_trip(self, split, with_aux=False, defer=False):
        wire = deque()
        for_rank = []
        for rank in (0, 1):
            stage = object.__new__(GroupCoordinator)
            stage.rank_in_group = rank
            stage.ranks = [0, 1]
            stage.world_size = 2
            stage.cpu_group, stage.device_group = "cpu", "device"
            stage.pp_sdma = Mock(split_ready=with_aux)
            for_rank.append(stage)
        sender, receiver = for_rank
        msg = {
            "__msg_type__": "proxy",
            "input_ids": torch.arange(3),
            "states": torch.arange(8.0),
            "empty": torch.empty(0),
            "other": "literal",
            "residual": torch.arange(4.0) + 9,
        }
        done, aux_ready = Mock(), Mock()
        offsets = {1: 0, 3: 256}
        keys = ["states", "residual"]
        if with_aux:
            # Raw dict key 6, tensor ordinal 4, filtered SDMA entry 2.
            msg["dspark_hidden_states"] = torch.arange(16.0) + 99
            offsets[4] = 512
            keys.append("dspark_hidden_states")
        sender.pp_sdma.send.return_value = (offsets, 7, done)

        def pull(src, entries, *, aux_index=None):
            self.assertEqual(src, 0)
            self.assertEqual(aux_index, 2 if with_aux else None)
            self.assertEqual(
                [(n, off) for _, n, off in entries],
                [(7, off) for off in offsets.values()],
            )
            for (tensor, _, _), key in zip(entries, keys):
                tensor.copy_(msg[key])
            return aux_ready if with_aux else None

        receiver.pp_sdma.receive.side_effect = pull

        def send(tensor, dst, group, tag=0):
            wire.append(tensor.clone())
            return Mock()

        def recv(tensor, src, group, tag=0):
            tensor.copy_(wire.popleft())
            return Mock()

        with patch.multiple(
            torch.distributed, is_initialized=lambda: True, isend=send, irecv=recv
        ):
            work = sender.send_tensor_dict(msg, async_send=True)
            if with_aux:
                self.assertEqual(sender.pp_sdma.send.call_args.kwargs["aux_ordinal"], 4)
            for item in work:
                item.wait()
            done.wait.assert_called_once_with()
            # Size, pickled metadata and a single CPU tensor. SDMA tensors
            # must never also be sent through the ordinary process groups.
            self.assertEqual(len(wire), 3)
            host = receiver.recv_tensor_dict_host_part() if split else None
            if split:
                self.assertEqual(list(host.cpu_tensors), ["input_ids"])
                self.assertFalse(wire)
            if defer:
                result = receiver.recv_tensor_dict(host_part=host, defer_sdma_aux=True)
                self.assertIs(result.sdma_aux_ready, aux_ready)
                aux_ready.wait.assert_not_called()
            else:
                result = receiver.recv_tensor_dict(host_part=host)
                self.assertIs(type(result), dict)
                if with_aux:
                    aux_ready.wait.assert_called_once_with()
        self.assertFalse(wire)
        receiver.pp_sdma.receive.assert_called_once()
        self.assertEqual(list(msg), list(result))
        for key, value in msg.items():
            if torch.is_tensor(value):
                torch.testing.assert_close(result[key], value)
            else:
                self.assertEqual(result[key], value)


if __name__ == "__main__":
    unittest.main()

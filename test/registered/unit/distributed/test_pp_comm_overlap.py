import pickle
import unittest
from collections import defaultdict, deque
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.distributed.parallel_state import GroupCoordinator, _split_tensor_dict
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers import scheduler_pp_mixin as pp_mod
from sglang.srt.managers import utils as managers_utils
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.logprob_result_processor import (
    SchedulerLogprobResultProcessor,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.managers.utils import GenerationBatchResult, create_pp_comm_stream
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_scheduler(**attrs):
    scheduler = object.__new__(SchedulerPPMixin)
    scheduler.__dict__.update(attrs)
    return scheduler


def _holds_tensor(value):
    if torch.is_tensor(value):
        return True
    if isinstance(value, (list, tuple)):
        return any(_holds_tensor(item) for item in value)
    if isinstance(value, dict):
        return any(_holds_tensor(item) for item in value.values())
    return False


class TestPPCommOverlap(CustomTestCase):
    def _send_last_stage_output(self, tensor_dict):
        """Send one queued output message from the last stage; returns the message as
        sent and the order of host waits and sends."""
        ops, sent = [], []

        def send_tensor_dict(tensor_dict, all_gather_group, async_send):
            ops.append("send")
            sent.append(dict(tensor_dict))
            return []

        scheduler = _make_scheduler(
            pp_group=SimpleNamespace(
                is_last_rank=True, send_tensor_dict=send_tensor_dict
            ),
            pp_comm_stream_ctx=nullcontext(),
            attn_tp_group=None,
            device_module=SimpleNamespace(
                current_stream=lambda: SimpleNamespace(wait_event=lambda event: None)
            ),
            mb_metadata=[pp_mod.PPBatchMetadata(can_run_cuda_graph=False)],
        )
        rows_ready = SimpleNamespace(synchronize=lambda: ops.append("synchronize"))
        target = SimpleNamespace(forward_mode=pp_mod.ForwardMode.EXTEND)
        scheduler._pp_send_output_to_next_stage(
            0,
            [target],
            deque([(rows_ready, pp_mod.PPProxyTensors(tensor_dict))]),
            None,
        )
        return sent[0], ops

    def test_output_rows_reach_the_pickled_metadata_as_lists(self):
        """The output message pickles its per-request logprob rows: a device tensor
        there is rebuilt on the sender's device index by the receiver, and a host view
        pickles the whole buffer it shares with the other rows."""
        num_reqs, k = 256, 20
        message = {
            "next_token_ids": torch.zeros(num_reqs, dtype=torch.long),
            "next_token_top_logprobs_val": [
                torch.empty(k, device="meta") for _ in range(num_reqs)
            ],
            "next_token_top_logprobs_idx": [
                torch.empty(k, dtype=torch.long, device="meta") for _ in range(num_reqs)
            ],
            "next_token_token_ids_logprobs_idx": [[1, 2]] * num_reqs,
            "input_top_logprobs_val": None,
        }

        def to_host(tensor):
            return torch.arange(tensor.numel(), dtype=tensor.dtype)

        with patch.object(managers_utils, "_async_d2h", side_effect=to_host):
            self.assertTrue(pp_mod.pp_output_rows_to_host(message))
        sent, ops = self._send_last_stage_output(message)

        self.assertEqual(ops, ["synchronize", "send"])
        metadata, tensors = _split_tensor_dict(sent)
        self.assertEqual(len(tensors), 1)
        self.assertFalse(_holds_tensor([value for _, value in metadata]))
        self.assertEqual(sent["next_token_top_logprobs_idx"][1], list(range(k, 2 * k)))
        payload = num_reqs * k * (4 + 8)
        self.assertLess(len(pickle.dumps(metadata)), 3 * payload)

    def test_output_without_logprob_rows_sends_without_a_host_wait(self):
        token_ids = [[1, 2]]
        message = {
            "next_token_ids": torch.zeros(1, dtype=torch.long),
            "next_token_token_ids_logprobs_idx": token_ids,
        }
        self.assertFalse(pp_mod.pp_output_rows_to_host(message))
        sent, ops = self._send_last_stage_output(message)
        self.assertEqual(ops, ["send"])
        self.assertIs(sent["next_token_token_ids_logprobs_idx"], token_ids)

    def test_first_stage_processes_logprob_rows_received_as_lists(self):
        """The first stage builds its LogitsProcessorOutput from the received
        message, whose logprob rows are lists; prefill and decode result
        processing must take them as they take host tensor rows."""
        top_val = [torch.tensor([-0.5, -1.5]), torch.tensor([-0.25, -2.0])]
        top_idx = [torch.tensor([7, 3]), torch.tensor([1, 9])]
        ids_val = [torch.tensor([-3.0, -4.0]), torch.tensor([-5.0, -6.0])]
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None,
                next_token_logprobs=torch.tensor([-0.5, -0.25]),
                next_token_top_logprobs_val=top_val,
                next_token_top_logprobs_idx=top_idx,
                next_token_token_ids_logprobs_val=ids_val,
                next_token_token_ids_logprobs_idx=[[5, 6], [5, 6]],
            ),
            next_token_ids=torch.tensor([7, 1]),
        )
        message = managers_utils.get_logprob_dict_from_result(result)
        pp_mod.pp_output_rows_to_lists(
            message, SimpleNamespace(synchronize=lambda: None)
        )
        received = pickle.loads(pickle.dumps(message))
        processor = object.__new__(SchedulerBatchResultProcessor)
        object.__setattr__(
            processor, "logprob_result_processor", SchedulerLogprobResultProcessor
        )
        object.__setattr__(processor, "still_in_batch", lambda req: True)
        batch = SimpleNamespace(
            reqs=[SimpleNamespace(grammar=None), SimpleNamespace(grammar=None)],
            forward_mode=ForwardMode.DECODE,
            return_logprob=True,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
        )

        prefill_output, _, _ = managers_utils.get_logprob_from_pp_outputs(
            pp_mod.PPProxyTensors(dict(received))
        )
        processor.move_logprobs_to_cpu(batch=batch, logits_output=prefill_output)
        self.assertEqual(prefill_output.next_token_top_logprobs_idx, [[7, 3], [1, 9]])
        self.assertEqual(
            prefill_output.next_token_token_ids_logprobs_val,
            [[-3.0, -4.0], [-5.0, -6.0]],
        )

        decode_output, _, _ = managers_utils.get_logprob_from_pp_outputs(
            pp_mod.PPProxyTensors(dict(received))
        )
        output_ids, next_token_logprobs = processor._normalize_decode_outputs(
            batch=batch,
            result=result,
            still_in_batch_rows=[True, True],
            logits_output=decode_output,
        )
        logprob = SimpleNamespace(
            top_logprobs_num=2,
            token_ids_logprob=[5, 6],
            output_token_logprobs_val=[],
            output_token_logprobs_idx=[],
            output_top_logprobs_val=[],
            output_top_logprobs_idx=[],
            output_token_ids_logprobs_val=[],
            output_token_ids_logprobs_idx=[],
        )
        processor._apply_decode_logprobs(
            req=SimpleNamespace(logprob=logprob),
            i=1,
            batch=batch,
            row_output_ids=output_ids[1],
            next_token_logprobs=next_token_logprobs,
            logits_output=decode_output,
        )
        self.assertEqual(logprob.output_token_logprobs_val, [-0.25])
        self.assertEqual(logprob.output_top_logprobs_val, [[-0.25, -2.0]])
        self.assertEqual(logprob.output_top_logprobs_idx, [[1, 9]])
        self.assertEqual(logprob.output_token_ids_logprobs_val, [[-5.0, -6.0]])

    def test_recv_tensor_dict_host_part_matches_a_plain_receive(self):
        """The host half takes only the CPU-group messages (metadata, CPU tensors);
        the device half then receives the device tensors and returns the same dict
        a single recv_tensor_dict would."""
        for tp_size in (1, 2):
            with self.subTest(tp_size=tp_size):
                self._check_host_part(tp_size)

    def _check_host_part(self, tp_size):
        mailboxes = defaultdict(deque)
        work = SimpleNamespace(wait=lambda: None)
        cpu_group, device_group = object(), object()
        active = {"rank": 0}

        def send(tensor, dst, group=None, tag=0):
            mailboxes[active["rank"], dst, group].append(tensor.clone())
            return work

        def recv(tensor, src, group=None, tag=0):
            sent = mailboxes[src, active["rank"], group].popleft()
            self.assertEqual((tensor.shape, tensor.dtype), (sent.shape, sent.dtype))
            tensor.copy_(sent)
            return work

        groups = []
        for rank in (0, 1):
            group = object.__new__(GroupCoordinator)
            group.__dict__.update(
                rank=rank,
                rank_in_group=rank,
                ranks=[0, 1],
                world_size=2,
                cpu_group=cpu_group,
                device_group=device_group,
            )
            groups.append(group)
        all_gather_group = SimpleNamespace(
            world_size=tp_size,
            rank_in_group=0,
            all_gather=lambda tensor, dim=0: tensor.repeat(tp_size),
        )
        message = {
            "__msg_type__": "proxy",
            "seq_lens": torch.arange(4),
            "empty": torch.empty(0, dtype=torch.int32),
            "hidden_states": torch.empty(4, 8, device="meta"),
            # Not divisible by tp_size 2, so it is sent whole.
            "odd": torch.arange(10, 13),
            "flag": True,
        }
        with patch.multiple(
            torch.distributed, is_initialized=lambda: True, isend=send, irecv=recv
        ):
            received = []
            for split in (False, True):
                active["rank"] = 0
                groups[0].send_tensor_dict(
                    dict(message), all_gather_group=all_gather_group, async_send=True
                )
                active["rank"] = 1
                host_part = None
                if split:
                    host_part = groups[1].recv_tensor_dict_host_part(
                        all_gather_group=all_gather_group
                    )
                    self.assertEqual(list(host_part.cpu_tensors), ["seq_lens", "odd"])
                    # Only the device tensor is left, on the device group.
                    pending = {k[2] for k, q in mailboxes.items() if q}
                    self.assertEqual(pending, {device_group})
                received.append(
                    groups[1].recv_tensor_dict(
                        all_gather_group=all_gather_group, host_part=host_part
                    )
                )
                self.assertTrue(all(not q for q in mailboxes.values()))

        plain, split = received
        self.assertEqual(list(plain), list(split))
        for key, value in plain.items():
            if isinstance(value, torch.Tensor):
                self.assertEqual(
                    (value.shape, value.dtype, value.device),
                    (split[key].shape, split[key].dtype, split[key].device),
                )
                if value.device.type == "cpu":
                    torch.testing.assert_close(value, split[key])
            else:
                self.assertEqual(value, split[key])
        # This rank's slice gathered with the fake's copy of it.
        torch.testing.assert_close(
            split["seq_lens"], torch.arange(4 // tp_size).repeat(tp_size)
        )
        torch.testing.assert_close(split["odd"], torch.arange(10, 13))

    def test_output_messages_skip_tp_allgather_across_demux_and_batch_p2p(self):
        """Scheduler sends outputs whole and proxies sliced; receivers obey
        TensorMetadata.sliced across demux, host_part, and paired exchange."""
        q, gathered, active = defaultdict(deque), [], [0]
        work, cpu_g, dev_g = SimpleNamespace(wait=lambda: None), object(), object()

        def send(t, dst, group=None, tag=0):
            q[active[0], dst, group].append(t.clone())
            return work

        def recv(t, src, group=None, tag=0):
            sent = q[src, active[0], group].popleft()
            self.assertEqual((t.shape, t.dtype), (sent.shape, sent.dtype))
            t.copy_(sent)
            return work

        class _StubGroup(GroupCoordinator):
            def __init__(self, r):
                self.rank = self.rank_in_group = r
                self.ranks, self.world_size = [0, 1], 2
                self.cpu_group, self.device_group = cpu_g, dev_g

        g0, g1 = _StubGroup(0), _StubGroup(1)
        big = torch.empty(128, 256, dtype=torch.float16, device="meta")
        tp = SimpleNamespace(
            world_size=2,
            rank_in_group=0,
            all_gather=lambda t, dim=0: gathered.append(tuple(t.shape)) or t.repeat(2),
        )
        tx, rx = SchedulerPPMixin(), SchedulerPPMixin()
        tx.pp_group, tx.attn_tp_group, rx.pp_group, rx.attn_tp_group = g0, tp, g1, tp
        rx._pp_tensor_dict_inbox = defaultdict(deque)
        with patch.multiple(
            torch.distributed,
            is_initialized=lambda: True,
            isend=send,
            irecv=recv,
            P2POp=lambda op, t, p, group=None: (op, t, p, group),
            batch_isend_irecv=lambda ops: (
                [fn(t, p, g) for fn in (send, recv) for op, t, p, g in ops if op is fn]
                and [work]
            ),
        ):
            recv_for = {
                "proxy": lambda: rx._pp_recv_typed_dict("proxy", all_gather_group=tp)[
                    0
                ],
                "output": lambda: rx._pp_recv_dict_from_prev_stage()[0],
            }
            for first, second in (("output", "proxy"), ("proxy", "output")):
                active[0] = 0
                for kind in (first, second):
                    tx._pp_send_dict_to_next_stage(
                        {"h": big}, async_send=True, msg_type=kind
                    )
                active[0] = 1
                got = [recv_for[second](), recv_for[first]()]
                self.assertEqual([d["h"].shape for d in got], [big.shape] * 2)
                self.assertEqual(gathered, [(16384,)])
                gathered.clear()
            active[0] = 0
            tx._pp_send_dict_to_next_stage(
                {"h": big, "ids": torch.arange(4)}, async_send=True, msg_type="output"
            )
            active[0] = 1
            hp = g1.recv_tensor_dict_host_part(all_gather_group=tp)
            got_s = g1.recv_tensor_dict(all_gather_group=tp, host_part=hp)
            active[0] = 0
            got_b = g0.send_recv_tensor_dict({"h": big}, 0, 0, None, tp)
            self.assertEqual([got_s["h"].shape, got_b["h"].shape], [big.shape] * 2)
            torch.testing.assert_close(got_s["ids"], torch.arange(4))
            self.assertEqual(gathered, [])
            got_sym = g0.send_recv_tensor_dict({"h": big}, 0, 0, tp, tp)
            self.assertEqual(got_sym["h"].shape, big.shape)
            self.assertEqual(gathered, [(16384,)])
            tx._pp_send_dict_to_next_stage(
                {"h": big}, async_send=True, msg_type="proxy"
            )
            active[0] = 1
            with self.assertRaises(AssertionError):
                g1.recv_tensor_dict(all_gather_group=None)

    def test_pp_tp_cuda_prewarms_nccl_groups(self):
        from sglang.srt.distributed import bootstrap

        self.addCleanup(bootstrap.reset_parallel_initialised)

        def noop(*_args, **_kwargs):
            return None

        exec_ctx = SimpleNamespace(
            comm=SimpleNamespace(pre_warm_nccl=False),
            moe=SimpleNamespace(enable_eplb=False, elastic_ep_backend=None),
        )
        base_patches = {
            "_resolve_backend": lambda device: "nccl",
            "_resolve_dist_init_method": lambda dist_port: "env://",
            "_set_all_reduce_flags": noop,
            "_init_parallel_groups": noop,
            "_bind_threads_if_cpu": noop,
            "_init_cpu_threads_env": noop,
            "maybe_init_shared_mooncake_transfer_engine": noop,
            "is_npu": lambda: False,
            "lm_head_vp_spans_replicas": lambda: False,
            "get_exec": lambda: exec_ctx,
            "get_device": lambda: SimpleNamespace(gpu_id=0),
            "get_foundry_adapter": lambda: SimpleNamespace(before_parallel_init=noop),
        }
        with (
            patch.multiple(bootstrap, **base_patches),
            patch.object(bootstrap.current_platform, "is_rocm", return_value=False),
            patch.object(
                torch,
                "get_device_module",
                return_value=SimpleNamespace(set_device=noop),
            ),
            patch.object(bootstrap, "_prewarm_nccl") as prewarm,
        ):
            for pp, tp, dev, is_cuda, disagg, flag, expect in (
                (2, 2, "cuda", True, "null", False, 1),
                (2, 2, "cuda", True, "prefill", False, 1),
                (2, 2, "cuda", True, "decode", False, 0),
                (2, 2, "cuda", False, "prefill", False, 0),  # ROCm uses device="cuda"
                (2, 2, "cuda", False, "prefill", True, 1),  # explicit --pre-warm-nccl
                (1, 2, "cuda", True, "null", False, 0),
                (2, 1, "cuda", True, "null", False, 0),
                (2, 2, "cpu", True, "null", False, 0),
            ):
                bootstrap.reset_parallel_initialised()
                prewarm.reset_mock()
                exec_ctx.comm.pre_warm_nccl = flag
                par = SimpleNamespace(
                    pp_size=pp,
                    tp_size=tp,
                    moe_ep_size=1,
                    enable_p2p_check=True,
                    enable_tp_lm_head_all_to_all=False,
                )
                with (
                    patch.object(
                        bootstrap.current_platform, "is_cuda", return_value=is_cuda
                    ),
                    patch.object(bootstrap, "get_parallel", return_value=par),
                    patch.object(
                        bootstrap,
                        "get_disagg",
                        return_value=SimpleNamespace(disaggregation_mode=disagg),
                    ),
                ):
                    bootstrap.init_parallel_runtime(
                        server_args=None, device=dev, dist_port=1
                    )
                self.assertEqual(prewarm.call_count, expect)

        tp_g = SimpleNamespace(device_group="tp_pg", world_size=4)
        for attn_g, expected in (
            (
                SimpleNamespace(device_group="attn_pg", world_size=2),
                ["tp_pg", "attn_pg"],
            ),
            (tp_g, ["tp_pg"]),
            (SimpleNamespace(device_group="attn_1", world_size=1), ["tp_pg"]),
        ):
            seen = []
            with (
                patch.multiple(
                    bootstrap,
                    get_parallel=lambda: SimpleNamespace(
                        tp_size=4, pp_size=2, moe_ep_size=1
                    ),
                    get_tp_group=lambda: tp_g,
                    get_attn_tp_group=lambda: attn_g,
                ),
                patch.object(torch.cuda, "current_device", return_value="cpu"),
                patch.object(
                    bootstrap.dist,
                    "all_reduce",
                    side_effect=lambda t, group: seen.append(group),
                ),
                patch.object(bootstrap.current_platform, "synchronize"),
            ):
                bootstrap._prewarm_nccl()
            self.assertEqual(seen, expected)


class _StreamIdOnlyStream:
    """Like torch.xpu.Stream: names its pool slot by ``stream_id``, has no ``cuda_stream``."""

    def __init__(self, stream_id):
        self.stream_id = stream_id


class _RoundRobinStreamPool:
    """Device module whose ``Stream()`` cycles through a fixed pool, as CUDA and XPU do."""

    def __init__(self, size):
        self._size = size
        self._next = 0

    def Stream(self, priority=0):
        stream = _StreamIdOnlyStream(self._next % self._size)
        self._next += 1
        return stream


class TestPPCommStream(CustomTestCase):
    def test_xpu_comm_stream_skips_pool_slots_the_scheduler_holds(self):
        taken = [_StreamIdOnlyStream(slot) for slot in (0, 1, 2)]
        stream = create_pp_comm_stream(
            device="xpu:0",
            device_module=_RoundRobinStreamPool(size=4),
            avoid_streams=taken,
        )
        self.assertEqual(stream.stream_id, 3)

    def test_unsupported_device_ignores_the_flag_with_a_warning(self):
        with self.assertLogs(managers_utils.logger, "WARNING"):
            stream = create_pp_comm_stream(
                device="npu:0", device_module=None, avoid_streams=()
            )
        self.assertIsNone(stream)


if __name__ == "__main__":
    unittest.main()

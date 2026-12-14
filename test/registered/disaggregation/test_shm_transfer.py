"""Exercise real SHM workers, sockets and GPU copies without loading a model."""

import sys
import time
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common import conn as common
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.shm import conn
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="extra-b", runner_config="4-gpu-h100")


def _rank(device, mode, rank=0, tp=1):
    parallel = SimpleNamespace(
        attn_tp_size=tp,
        attn_tp_rank=rank,
        attn_dp_size=1,
        attn_dp_rank=0,
        attn_cp_size=1,
        attn_cp_rank=0,
        attn_dcp_size=1,
        attn_dcp_rank=0,
        nnodes=1,
        pp_size=1,
        pp_group=None,
        dp_size=1,
        num_dp_ranks=1,
        dist_init_addr=None,
        enable_cp_tp_group_sharing=False,
        enable_kv_cache_sharding=False,
        enable_dsa_cache_layer_split=False,
    )
    config = SimpleNamespace(
        disaggregation_transfer_backend="shm",
        disaggregation_bootstrap_port=0,
        disaggregation_decode_allocation_policy="early",
        disaggregation_decode_enable_radix_cache=False,
        disaggregation_max_top_logprobs_num=128,
        enable_pd_role_switch=False,
        enable_hisparse=False,
    )
    with torch.cuda.device(device), ExitStack() as stack:
        # Substitute only process-level configuration and HTTP discovery.
        for module in (conn, common):
            stack.enter_context(
                patch.object(module, "get_parallel", return_value=parallel)
            )
        for method, value in dict(
            get_disagg=config,
            get_serving=SimpleNamespace(host="127.0.0.1"),
            get_spec_kv_layout={},
            get_local_ip_auto="127.0.0.1",
            linear_attn_tp_size=tp,
        ).items():
            stack.enter_context(patch.object(common, method, return_value=value))
        stack.enter_context(
            patch.object(common.CommonKVManager, "register_to_bootstrap")
        )
        shape = (160, 16, 8 // tp, 128)
        pools = [
            torch.empty(shape, dtype=torch.bfloat16, device="cuda") for _ in range(6)
        ]
        aux = np.zeros((3, 16), dtype=np.int32)
        args = SimpleNamespace(
            gpu_id=device,
            engine_rank=rank,
            pp_rank=0,
            system_dp_rank=0,
            kv_cache_dtype_str="bfloat16",
            kv_layout=None,
            kv_data_ptrs=[x.data_ptr() for x in pools],
            kv_data_lens=[x.nbytes for x in pools],
            kv_item_lens=[x[0].nbytes for x in pools],
            page_size=16,
            kv_head_num=8 // tp,
            total_kv_head_num=8,
            aux_data_ptrs=[aux.ctypes.data],
            aux_data_lens=[aux.nbytes],
            aux_item_lens=[aux.strides[0]],
            state_item_lens=[],
            num_draft_entries=0,
            state_types=[],
        )
        mgr = conn.ShmKVManager(args, mode, config)
    return mgr, pools, aux


def _wait(mgr, room, wanted):
    until = time.monotonic() + 15
    while mgr.check_status(room) != wanted:
        assert mgr.check_status(room) != KVPoll.Failed and time.monotonic() < until, (
            mgr.failure_records
        )
        time.sleep(0.002)


@pytest.mark.parametrize(
    "p_tp,d_tp,replicas", [(1, 1, 1), (2, 1, 1), (1, 2, 1), (2, 2, 1), (2, 1, 2)]
)
def test_real_workers(p_tp, d_tp, replicas):
    with ExitStack() as stack:

        def start(device, mode, rank, tp):
            triple = _rank(device, mode, rank, tp)
            stack.callback(triple[0].teardown)
            return triple

        prefill = [start(i, DisaggregationMode.PREFILL, i, p_tp) for i in range(p_tp)]
        decode = [
            [
                start(p_tp + r * d_tp + j, DisaggregationMode.DECODE, j, d_tp)
                for j in range(d_tp)
            ]
            for r in range(replicas)
        ]
        stack.callback(conn.ShmKVReceiver.close_all_sockets)
        for i, (_, src, aux) in enumerate(prefill):
            for x in src:
                x.normal_()
            # Distinct values detect a second writer overwriting rank zero's aux.
            aux[1] = np.arange(16) + 100 * i
        for group in decode:
            for _, dst, _ in group:
                for y in dst:
                    y.fill_(-17)
        for i in range(p_tp + replicas * d_tp):
            torch.cuda.synchronize(i)
        for count in (139, 0):
            pending = []
            indices = np.arange(count, dtype=np.int32)
            for r, group in enumerate(decode):
                room = 901 + count + r
                with patch.object(
                    common, "get_parallel", return_value=SimpleNamespace(num_dp_ranks=1)
                ):
                    senders = [
                        conn.ShmKVSender(p, "127.0.0.1:0", room) for p, _, _ in prefill
                    ]
                receivers = []
                for d, _, _ in group:
                    info = SimpleNamespace(
                        header_ver=1,
                        transport_ver=2,
                        attn_tp_size=p_tp,
                        attn_cp_size=1,
                        pp_size=1,
                        enable_kv_cache_sharding=False,
                    )
                    d._resolve_rank_mapping(info)
                    receiver = conn.ShmKVReceiver(d, "127.0.0.1:0", room)
                    receiver.prefill_info = info
                    receiver.bootstrap_infos = [
                        dict(rank_ip=p.local_ip, rank_port=p.rank_port, is_dummy=False)
                        for i, (p, _, _) in enumerate(prefill)
                        if i in info.target_tp_ranks
                    ]
                    receiver.required_dst_info_num = info.required_dst_info_num
                    d.required_prefill_response_num_table[room] = (
                        info.required_prefill_response_num
                    )
                    d.update_status(room, KVPoll.WaitingForInput)
                    assert receiver._register_kv_args()
                    receiver.send_metadata(
                        indices[::-1].copy(), 2, [], decode_prefix_len=16
                    )
                    receivers.append(receiver)
                for i, sender in enumerate(senders):
                    _wait(prefill[i][0], room, KVPoll.WaitingForInput)
                    assert sender.pop_decode_prefix_len() == 16
                    sender.init(count, aux_index=1)
                    with torch.cuda.device(i):
                        if count:
                            sender.send(indices[:13])
                        sender.send(indices[13:])
                pending.append((room, group, senders, receivers))

            for room, group, senders, receivers in pending:
                for p, _, _ in prefill:
                    _wait(p, room, KVPoll.Success)
                for j, (d, dst, aux) in enumerate(group):
                    _wait(d, room, KVPoll.Success)
                    np.testing.assert_array_equal(
                        aux[2], prefill[j * p_tp // d_tp][2][1]
                    )
                    aux[2] = 0
                    if count:
                        for layer, y in enumerate(dst):
                            full = torch.cat(
                                [src[layer][:count].cpu() for _, src, _ in prefill],
                                dim=2,
                            )
                            assert torch.equal(
                                y[:count].cpu(), full.chunk(d_tp, dim=2)[j].flip(0)
                            )
                            assert torch.all(y[count:] == -17)
                for endpoint in receivers + senders:
                    endpoint.clear()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

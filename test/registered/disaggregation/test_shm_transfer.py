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

register_cuda_ci(est_time=30, stage="base-b", runner_config="2-gpu-large")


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


def test_real_workers():
    with ExitStack() as stack:
        p, src, a = _rank(0, DisaggregationMode.PREFILL)
        stack.callback(p.teardown)
        d, dst, b = _rank(1, DisaggregationMode.DECODE)
        stack.callback(d.teardown)
        stack.callback(conn.ShmKVReceiver.close_all_sockets)
        for x, y in zip(src, dst):
            x.normal_()
            y.fill_(-17)
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        a[1] = np.arange(16)
        for room, count in [(901, 139), (902, 0)]:
            with patch.object(
                common, "get_parallel", return_value=SimpleNamespace(num_dp_ranks=1)
            ):
                sender = conn.ShmKVSender(p, "127.0.0.1:0", room)
            receiver = conn.ShmKVReceiver(d, "127.0.0.1:0", room)
            receiver.prefill_info = SimpleNamespace(header_ver=1, transport_ver=1)
            receiver.bootstrap_infos = [
                dict(rank_ip=p.local_ip, rank_port=p.rank_port, is_dummy=False)
            ]
            receiver.required_dst_info_num = 1
            d.required_prefill_response_num_table[room] = 1
            d.update_status(room, KVPoll.WaitingForInput)
            assert receiver._register_kv_args()
            indices = np.arange(count, dtype=np.int32)
            receiver.send_metadata(indices[::-1].copy(), 2, [], decode_prefix_len=16)
            _wait(p, room, KVPoll.WaitingForInput)
            assert sender.pop_decode_prefix_len() == 16
            sender.init(count, aux_index=1)
            with torch.cuda.device(0):
                if count:
                    sender.send(indices[:13])
                sender.send(indices[13:])
            _wait(d, room, KVPoll.Success)
            _wait(p, room, KVPoll.Success)
            np.testing.assert_array_equal(b[2], a[1])
            b[2] = 0
            if count:
                for x, y in zip(src, dst):
                    assert torch.equal(y[:count].cpu(), x[:count].cpu().flip(0))
                    assert torch.all(y[count:] == -17)
            receiver.clear()
            sender.clear()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

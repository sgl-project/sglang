"""CPU byte-copy coverage of Mooncake GLM CP layer split and attention DP."""

import copy
import ctypes
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.mooncake import conn, mtp
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "prefill_cp,split", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("dst_tp", [1, 2, 4, 8])
def test_tp8_cp8_reassembles_target_and_draft_without_duplicate_writes(
    dst_tp, prefill_cp, split
):
    """Replicated KV has one writer; all KDA shards and layer owners still send."""
    whole = np.arange(3 * 64 * 6, dtype=np.int32).reshape(3, 64, 6)
    kv = np.arange(9 * 8 * 32, dtype=np.uint8).reshape(9, 8, 32)
    aux = np.arange(4 * 16, dtype=np.uint8).reshape(4, 16)
    index = np.arange(9 * 8 * 16, dtype=np.uint8).reshape(9, 8, 16)
    # K tails, score tails, then one native draft K/score pair.
    tails = np.arange(18 * 4 * 8 * 2, dtype=np.int32).reshape(18, 4, 8, 2)
    tail_ids = list(range(8)) * 2 + [48, 48]
    for dst_rank in range(dst_tp):
        width = 64 // dst_tp
        target = np.zeros((4, 3, width, 6), dtype=np.int32)
        target_kv = np.zeros_like(kv)
        target_aux = np.zeros_like(aux)
        target_index = np.zeros_like(index)
        target_tail = np.zeros_like(tails)
        writes = []

        def transfer_bytes(session, blocks):
            for sp, dp, size in blocks:
                ctypes.memmove(int(dp), int(sp), int(size))
                writes.append((int(dp), int(size)))
            return 0

        ranks = (
            range(8)
            if split
            else range(dst_rank * (8 // dst_tp), (dst_rank + 1) * (8 // dst_tp))
        )
        for rank in ranks:
            source = np.zeros((4, 3, 8, 6), dtype=np.int32)
            source[1] = whole[:, rank * 8 : (rank + 1) * 8]
            m = conn.MooncakeKVManager.__new__(conn.MooncakeKVManager)
            m.exchange_aux_item_lens = True
            m.customized_info_enabled = False
            m.enable_kv_packing = False
            m.kv_shard_state_peer_only = False
            m._transfer_data = transfer_bytes
            m.enable_custom_mem_pool = False
            m.max_transfer_batch_indices = 0
            m.state_strides_validated = {"cpu"}
            m.pp_size, m.state_tp_size, m.attn_tp_size = 1, 8, (1 if prefill_cp else 8)
            m.attn_cp_size = 8 if prefill_cp else 1
            m.request_status = {1: conn.KVPoll.WaitingForInput}
            m.attn_cp_rank = rank
            m.is_mla_backend, m.is_hybrid_mla_backend = True, True
            ids = (
                ([rank] + ([48] if rank == 7 else []))
                if split
                else list(range(8)) + [48]
            )
            positions = (
                ([rank] + ([8] if rank == 7 else [])) if split else list(range(9))
            )
            local_tail = tails if (rank == 7 or not split) else tails[:16]
            m.kv_args = SimpleNamespace(
                engine_rank=rank,
                gpu_id=rank,
                kv_data_ptrs=[kv[i].ctypes.data for i in positions],
                kv_item_lens=[32] * len(ids),
                kv_layer_ids=ids,
                aux_data_ptrs=[aux.ctypes.data],
                aux_item_lens=[16],
                glm_mtp_schema={"version": 2},
                glm_mtp_layer_split=split,
                glm_mtp_target_layers=48,
                state_types=[StateType.MAMBA, StateType.DSA, StateType.DSA_TAIL],
                state_data_ptrs=[
                    [source.ctypes.data],
                    [index[i].ctypes.data for i in positions],
                    [a.ctypes.data for a in local_tail],
                ],
                state_item_lens=[
                    [source[0].nbytes],
                    [16] * len(ids),
                    [tails[0, 0].nbytes] * len(local_tail),
                ],
                state_dim_per_tensor=[[8], [], []],
                state_slice_outer_counts=[[3], [], []],
                state_layer_ids=[[0], ids, tail_ids[: len(local_tail)]],
            )
            m.kv_args.draft_rows_dcp_collapsed = False
            m.kv_args.glm_mtp_schema = getattr(m.kv_args, "glm_mtp_schema", None)
            peer = SimpleNamespace(
                dst_tp_rank=dst_rank,
                dst_attn_tp_size=dst_tp,
                dst_kv_ptrs=[a.ctypes.data for a in target_kv],
                dst_kv_layer_ids=list(range(8)) + [48],
                requires_dcp_relayout=False,
                dst_aux_ptrs=[target_aux.ctypes.data],
                dst_state_data_ptrs=[
                    [target.ctypes.data],
                    [a.ctypes.data for a in target_index],
                    [a.ctypes.data for a in target_tail],
                ],
                dst_state_item_lens=[
                    [target[0].nbytes],
                    [16] * 9,
                    [tails[0, 0].nbytes] * 18,
                ],
                dst_state_dim_per_tensor=[[width], [], []],
                dst_state_layer_ids=[[0], list(range(8)) + [48], tail_ids],
            )
            req = SimpleNamespace(
                mooncake_session_id="cpu",
                room=1,
                dst_aux_index=2,
                dst_state_indices=[[2], [5, 2, 0], [2, 4, 3, 0, 0, 8]],
            )
            with (
                get_context().override_server_args(
                    tp_size=8,
                    attn_cp_size=m.attn_cp_size,
                    enable_cp_tp_group_sharing=prefill_cp,
                    enable_dsa_cache_layer_split=split,
                    enable_kv_cache_sharding=False,
                ),
                conn.envs.SGLANG_MOONCAKE_SEND_AUX_TCP.override(False),
                ThreadPoolExecutor(max_workers=1) as executor,
            ):
                skip_kv, skip_state = m._get_dsa_cache_transfer_skip_flags(peer)
                assert not skip_state  # Every connected rank contributes KDA.
                if not skip_kv:
                    assert (
                        m.send_kvcache(
                            "cpu",
                            np.array([3, 1, 6], dtype=np.int32),
                            peer.dst_kv_ptrs,
                            np.array([5, 2, 0], dtype=np.int32),
                            executor,
                            dst_layer_ids=peer.dst_kv_layer_ids,
                        )
                        == 0
                    )
                assert (
                    m.maybe_send_extra(
                        req,
                        [[1], [3, 1, 6], [1, 2, 3, 0, 0, 8]],
                        executor,
                        peer,
                    )
                    == 0
                )
                if m._should_send_mtp_aux(peer):
                    assert m.send_aux(req, 1, peer.dst_aux_ptrs, [16]) == 0
            if split:
                assert m._get_dsa_cache_transfer_skip_flags(peer) == (False, False)
            assert m._should_send_mtp_aux(peer) == (
                rank == (7 if split else ranks.start)
            )
        np.testing.assert_array_equal(
            target[2], whole[:, dst_rank * width : (dst_rank + 1) * width]
        )
        np.testing.assert_array_equal(target_kv[:, [5, 2, 0]], kv[:, [3, 1, 6]])
        np.testing.assert_array_equal(target_aux[2], aux[1])
        np.testing.assert_array_equal(target_index[:, [5, 2, 0]], index[:, [3, 1, 6]])
        np.testing.assert_array_equal(target_tail[:, 2, 4:7], tails[:, 1, 2:5])
        for array, expected in (
            (target, target[2].nbytes),
            (target_kv, 9 * 3 * 32),
            (target_aux, 16),
            (target_index, 9 * 3 * 16),
            (target_tail, 18 * 3 * 2 * 4),
        ):
            lo, hi = array.ctypes.data, array.ctypes.data + array.nbytes
            covered = [p + i for p, n in writes if lo <= p < hi for i in range(n)]
            assert len(covered) == len(set(covered)) == expected


def split_schema_pair():
    types = [StateType.MAMBA, StateType.DSA, StateType.DSA_TAIL]
    schema = dict(
        version=2,
        mode="symmetric-mtp",
        types=[s.value for s in types],
        dtype="bf16_fp32",
        tail_size=8,
        outer=[[3], [], []],
        spec=[5, 1, 6],
    )
    local = SimpleNamespace(
        glm_mtp_schema=schema,
        state_types=types,
        kv_layer_ids=[7, 48],
        kv_item_lens=[32, 32],
        state_data_ptrs=[[100], [200, 300], [400, 500]],
        state_item_lens=[[192], [32, 32], [64, 64]],
        state_layer_ids=[[0], [7, 48], [48, 48]],
        state_dim_per_tensor=[[8], [], []],
        state_slice_outer_counts=[[3], [], []],
    )
    peer = SimpleNamespace(
        dst_glm_mtp_schema=copy.deepcopy(schema),
        decode_tp_size=2,
        dst_kv_layer_ids=list(range(8)) + [48],
        dst_kv_item_lens=[32] * 9,
        dst_state_data_ptrs=[[1000], [2000, 3000], [4000, 5000]],
        dst_state_data_lens=[[768 * 4], [128, 128], [256, 256]],
        dst_state_item_lens=[[768], [32, 32], [64, 64]],
        dst_state_dim_per_tensor=[[32], [], []],
        dst_state_layer_ids=[[0], [7, 48], [48, 48]],
    )
    return local, peer


@pytest.mark.parametrize(
    "broken", [None, "mode", "spec", "dtype", "geometry", "ids", "kv"]
)
def test_mooncake_split_handshake(broken):
    local, peer = split_schema_pair()
    local.aux_item_lens = [8, 32]
    local.state_data_lens = [[768], [128, 128], [256, 256]]
    spec = SimpleNamespace(
        speculative_algorithm="EAGLE",
        speculative_num_steps=5,
        speculative_eagle_topk=1,
        speculative_num_draft_tokens=6,
    )
    peer.dst_attn_tp_size = peer.decode_tp_size
    peer.dst_aux_ptrs = [100, 200]
    with patch("sglang.srt.runtime_context.get_spec", return_value=spec):
        peer.dst_mtp_metadata = mtp.build_metadata(local)
        peer.dst_mtp_metadata["state_data_lens"] = peer.dst_state_data_lens
        peer.dst_mtp_metadata["schema"] = copy.deepcopy(peer.dst_glm_mtp_schema)
        if broken in ("mode", "spec", "dtype"):
            peer.dst_mtp_metadata["schema"][broken] = "incompatible"
        elif broken == "geometry":
            peer.dst_state_dim_per_tensor[0] = [31]
        elif broken == "ids":
            peer.dst_state_layer_ids[1] = [7]
        elif broken == "kv":
            peer.dst_kv_item_lens[-1] = 31
        if broken:
            with pytest.raises(ValueError):
                mtp.validate_peer_metadata(local, peer, 8)
        else:
            mtp.validate_peer_metadata(local, peer, 8)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

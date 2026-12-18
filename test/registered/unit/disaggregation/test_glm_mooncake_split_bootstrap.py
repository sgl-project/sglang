"""CPU byte-copy coverage of Mooncake GLM CP layer split and attention DP."""

import copy
import ctypes
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from sglang.srt.disaggregation import native_mtp
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.mooncake import conn, mtp
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def runtime():
    with get_context().override_server_args(speculative_algorithm=None):
        yield


@pytest.mark.parametrize(
    "prefill_cp,split", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("dst_tp", [1, 2, 4, 8])
def test_target_only_state_reassembly(dst_tp, prefill_cp, split):
    """Replicated KV has one writer; all KDA shards and layer owners still send."""
    whole = np.arange(3 * 64 * 6, dtype=np.int32).reshape(3, 64, 6)
    kv = np.arange(8 * 8 * 32, dtype=np.uint8).reshape(8, 8, 32)
    aux = np.arange(4 * 16, dtype=np.uint8).reshape(4, 16)
    index = np.arange(8 * 8 * 16, dtype=np.uint8).reshape(8, 8, 16)
    # Target K tails and score tails; decode bootstraps its own draft state.
    tails = np.arange(16 * 4 * 8 * 2, dtype=np.int32).reshape(16, 4, 8, 2)
    tail_ids = list(range(8)) * 2
    # Canonical D storage combines hidden and encoder embedding in each token row.
    hidden = np.arange(8 * 48, dtype=np.uint8).reshape(8, 48)
    for dst_rank in range(dst_tp):
        width = 64 // dst_tp
        target = np.zeros((4, 3, width, 6), dtype=np.int32)
        target_kv = np.zeros_like(kv)
        target_aux = np.zeros_like(aux)
        target_index = np.zeros_like(index)
        target_tail = np.zeros_like(tails)
        target_hidden = np.zeros_like(hidden)
        writes = []

        def transfer_bytes(session, blocks):
            for sp, dp, size in blocks:
                ctypes.memmove(int(dp), int(sp), int(size))
                writes.append((int(dp), int(size)))
            return 0

        ranks = (
            range(8)
            if prefill_cp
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
            ids = [rank] if split else list(range(8))
            positions = ids
            local_tail = tails
            local_hidden = (
                hidden[:, rank * 6 : (rank + 1) * 6] if prefill_cp else hidden
            ).copy()
            m.kv_args = SimpleNamespace(
                engine_rank=rank,
                gpu_id=rank,
                kv_data_ptrs=[kv[i].ctypes.data for i in positions],
                kv_item_lens=[32] * len(ids),
                kv_layer_ids=ids,
                aux_data_ptrs=[aux.ctypes.data],
                aux_item_lens=[16],
                native_mtp_dtype_signature="int32-uint8",
                native_mtp_layer_split=split,
                native_mtp_hidden_row_bytes=48,
                native_mtp_hidden_shard_size=8 if prefill_cp else 1,
                native_mtp_hidden_shard_rank=rank if prefill_cp else 0,
                page_size=1,
                state_types=[
                    StateType.MAMBA,
                    StateType.DSA,
                    StateType.DSA_TAIL,
                    StateType.PD_MTP_HIDDEN,
                ],
                state_data_ptrs=[
                    [source.ctypes.data],
                    [index[i].ctypes.data for i in positions],
                    [a.ctypes.data for a in local_tail],
                    [local_hidden.ctypes.data],
                ],
                state_item_lens=[
                    [source[0].nbytes],
                    [16] * len(ids),
                    [tails[0, 0].nbytes] * len(local_tail),
                    [local_hidden[0].nbytes],
                ],
                state_dim_per_tensor=[[8], [], [], []],
                state_slice_outer_counts=[[3], [], [], []],
                state_layer_ids=[[0], ids, tail_ids, [0]],
            )
            m.kv_args.draft_rows_dcp_collapsed = False
            m.kv_args.glm_mtp_schema = getattr(m.kv_args, "glm_mtp_schema", None)
            peer = SimpleNamespace(
                dst_tp_rank=dst_rank,
                dst_attn_tp_size=dst_tp,
                dst_kv_ptrs=[a.ctypes.data for a in target_kv],
                dst_kv_layer_ids=list(range(8)),
                requires_dcp_relayout=False,
                dst_aux_ptrs=[target_aux.ctypes.data],
                dst_state_data_ptrs=[
                    [target.ctypes.data],
                    [a.ctypes.data for a in target_index],
                    [a.ctypes.data for a in target_tail],
                    [target_hidden.ctypes.data],
                ],
                dst_state_item_lens=[
                    [target[0].nbytes],
                    [16] * 8,
                    [tails[0, 0].nbytes] * 16,
                    [48],
                ],
                dst_state_dim_per_tensor=[[width], [], [], []],
                dst_state_layer_ids=[[0], list(range(8)), tail_ids, [0]],
            )
            req = SimpleNamespace(
                mooncake_session_id="cpu",
                room=1,
                dst_aux_index=2,
                dst_state_indices=[[2], [5, 2, 0], [2, 4, 3, 0, 0, 8], [5, 2, 0]],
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
                        [[1], [3, 1, 6], [1, 2, 3, 0, 0, 8], [3, 1, 6]],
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
                rank == (0 if prefill_cp else ranks.start)
            )
        np.testing.assert_array_equal(
            target[2], whole[:, dst_rank * width : (dst_rank + 1) * width]
        )
        np.testing.assert_array_equal(target_kv[:, [5, 2, 0]], kv[:, [3, 1, 6]])
        np.testing.assert_array_equal(target_aux[2], aux[1])
        np.testing.assert_array_equal(target_index[:, [5, 2, 0]], index[:, [3, 1, 6]])
        np.testing.assert_array_equal(target_tail[:, 2, 4:7], tails[:, 1, 2:5])
        np.testing.assert_array_equal(target_hidden[[5, 2, 0]], hidden[[3, 1, 6]])
        for array, expected in (
            (target, target[2].nbytes),
            (target_kv, 8 * 3 * 32),
            (target_aux, 16),
            (target_hidden, 3 * 48),
            (target_index, 8 * 3 * 16),
            (target_tail, 16 * 3 * 2 * 4),
        ):
            lo, hi = array.ctypes.data, array.ctypes.data + array.nbytes
            covered = [p + i for p, n in writes if lo <= p < hi for i in range(n)]
            assert len(covered) == len(set(covered)) == expected


@pytest.mark.parametrize(
    "broken", [None, "mode", "dtype", "hidden", "aux", "kv", "algorithm"]
)
@pytest.mark.parametrize("cp_size", [1, 8])
def test_target_only_wire_handshake(broken, cp_size):
    local = SimpleNamespace(
        state_types=[StateType.PD_MTP_HIDDEN, StateType.MAMBA, StateType.DSA],
        state_data_ptrs=[[100], [200], [300]],
        state_data_lens=[[320], [640], [160]],
        state_item_lens=[[32], [64], [16]],
        state_layer_ids=[[0], [1], [2]],
        state_dim_per_tensor=[[], [8], []],
        state_slice_outer_counts=[[], [1], []],
        native_mtp_dtype_signature="bf16-fp32",
        native_mtp_tail_size=0,
        native_mtp_hidden_row_bytes=32,
        native_mtp_hidden_shard_size=1,
        native_mtp_hidden_shard_rank=0,
        page_size=1,
        aux_data_ptrs=[400],
        aux_item_lens=[8],
        kv_data_ptrs=[500],
        kv_layer_ids=[2],
        kv_item_lens=[16],
        engine_rank=0,
    )
    spec = SimpleNamespace(
        speculative_algorithm="EAGLE",
        speculative_num_steps=5,
        speculative_eagle_topk=1,
        speculative_num_draft_tokens=6,
    )
    receiver = conn.MooncakeKVManager.__new__(conn.MooncakeKVManager)
    receiver.exchange_aux_item_lens = True
    receiver.customized_info_enabled = False
    receiver.enable_kv_packing = False
    receiver.kv_shard_state_peer_only = False
    receiver.kv_args = copy.deepcopy(local)
    receiver.kv_args.draft_rows_dcp_collapsed = False
    receiver.kv_args.glm_mtp_schema = getattr(receiver.kv_args, "glm_mtp_schema", None)
    receiver.kv_args.state_data_lens[1] = [2560]
    receiver.kv_args.state_item_lens[1] = [256]
    receiver.kv_args.state_dim_per_tensor[1] = [32]
    # D advertises full rows; P may register just one CP slice of each row.
    local.native_mtp_hidden_shard_size = cp_size
    local.state_data_lens[0] = [320 // cp_size]
    local.state_item_lens[0] = [32 // cp_size]
    receiver.local_ip, receiver.rank_port = "127.0.0.1", 9000
    receiver.attn_tp_size, receiver.dcp_size, receiver.dcp_rank = 2, 1, 0
    receiver.enable_staging = False
    receiver.get_session_id = lambda: "cpu"
    with patch("sglang.srt.runtime_context.get_spec", return_value=spec):
        peer = conn.KVArgsRegisterInfo.from_zmq(
            receiver.build_receiver_registration_message()
        )
        spec.speculative_algorithm = None
        if broken in ("mode", "dtype"):
            peer.dst_mtp_metadata["schema"][broken] = "bad"
        elif broken == "hidden":
            peer.dst_state_item_lens[0] = [16]
        elif broken == "aux":
            peer.dst_mtp_metadata["aux_item_lens"] = [16]
        elif broken == "kv":
            peer.dst_kv_item_lens = [32]
        elif broken == "algorithm":
            peer.dst_mtp_metadata["algorithm"] = "NONE"
        if broken:
            with pytest.raises(ValueError):
                mtp.validate_peer_metadata(local, peer, 8)
        else:
            mtp.validate_peer_metadata(local, peer, 8)
            sender = conn.MooncakeKVManager.__new__(conn.MooncakeKVManager)
            sender.exchange_aux_item_lens = True
            sender.customized_info_enabled = False
            sender.enable_kv_packing = False
            sender.kv_shard_state_peer_only = False
            sender.kv_args, sender.state_tp_size, sender.attn_tp_size = local, 8, 1
            sender.is_mla_backend = sender.is_hybrid_mla_backend = True
            sender.pp_size = 1
            # The outer Mooncake registration check must not reapply equal
            # page strides after the native protocol validated CP slices.
            assert sender._validate_peer_state_layout(peer) == (True, None)


def bootstrap_config(**updates):
    values = dict(
        disaggregation_transfer_backend="mooncake",
        disaggregation_mode="prefill",
        pp_size=1,
        dcp_size=1,
        dp_size=1,
        attn_dp_size=1,
        attn_cp_size=1,
        tp_size=8,
        ep_size=8,
        enable_prefill_cp=False,
        enable_dsa_cache_layer_split=False,
        cp_strategy="interleave",
        language_model_only=True,
        encoder_only=False,
        speculative_algorithm=None,
        speculative_draft_model_path=None,
        model_path="GLM",
        speculative_eagle_topk=1,
        enable_multi_layer_eagle=False,
        disaggregation_decode_host_receive_threshold=1,
        speculative_draft_model_quantization=None,
        dwdp_size=1,
        disaggregation_decode_allocation_policy="early",
    )
    for flag in (
        "disaggregation_enable_kv_checksum",
        "disaggregation_decode_enable_offload_kvcache",
        "enable_pd_role_switch",
        "enable_unified_memory",
        "enable_hisparse",
        "enable_unified_cache_external_linker",
        "enable_two_batch_overlap",
        "enable_single_batch_overlap",
        "enable_dp_attention_local_control_broadcast",
        "enable_pdmux",
        "enable_kv_cache_sharding",
        "enable_lora",
        "enable_session_radix_cache",
    ):
        values[flag] = False
    values.update(updates)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    "backend,split", [("mooncake", False), ("mooncake", True), ("nixl", True)]
)
def test_target_only_config(backend, split):
    cfg = bootstrap_config(
        disaggregation_transfer_backend=backend,
        enable_prefill_cp=split,
        enable_dsa_cache_layer_split=split,
        attn_cp_size=8 if split else 1,
    )
    model = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["Glm5NextForConditionalGeneration"])
    )
    native_mtp.validate_native_mtp_bootstrap(cfg, model)
    cfg.language_model_only = False
    native_mtp.validate_native_mtp_bootstrap(cfg, model)
    cfg.language_model_only = True
    cfg.speculative_algorithm = "EAGLE"
    with pytest.raises(ValueError, match="prefill must not"):
        native_mtp.validate_native_mtp_bootstrap(cfg, model)


@pytest.mark.parametrize("dp", [1, 2, 4, 8])
def test_target_only_decode_config(dp):
    cfg = bootstrap_config(
        disaggregation_mode="decode", speculative_algorithm="EAGLE", attn_dp_size=dp
    )
    model = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["Glm5NextForConditionalGeneration"])
    )
    native_mtp.validate_native_mtp_bootstrap(cfg, model)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

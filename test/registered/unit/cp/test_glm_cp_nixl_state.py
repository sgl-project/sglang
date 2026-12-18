"""CPU regression checks for GLM CP recurrent-state transfer contracts."""

import copy
import ctypes
import sys
import threading
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from sglang.srt.disaggregation import glm_mtp_pd
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.nixl import conn
from sglang.srt.disaggregation.utils import setup_state_kv_args
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, HybridLinearKVPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def default_runtime():
    with get_context().override_server_args(disaggregation_native_mtp_bootstrap=False):
        yield


def manager():
    m = conn.NixlKVManager.__new__(conn.NixlKVManager)
    m.exchange_aux_item_lens = True
    m.customized_info_enabled = False
    m.enable_kv_packing = False
    m.kv_shard_state_peer_only = False
    m._state_layout_rejections = {}
    m._prepared_state_plans = {}
    m.kv_args = SimpleNamespace(
        state_types=[StateType.MAMBA],
        state_data_ptrs=[[100]],
        state_item_lens=[[128]],
        state_dim_per_tensor=[[1]],
        state_layer_ids=[[3]],
    )
    m.kv_args.draft_rows_dcp_collapsed = False
    m.kv_args.glm_mtp_schema = getattr(m.kv_args, "glm_mtp_schema", None)
    m.is_hybrid_mla_backend = True
    m.state_tp_size = 4
    m.attn_cp_rank = 2
    m.pp_size = 1
    m._send_mamba_state = MagicMock(return_value="state-handle")
    return m


def transfer(m, **updates):
    kwargs = dict(
        peer_name="peer",
        prefill_state_indices=[[0]],
        dst_state_data_ptrs=[[200, 300]],
        dst_state_indices=[[1]],
        dst_gpu_id=6,
        decode_tp_size=4,
        decode_tp_rank=2,
        dst_state_item_lens=[[128, 256]],
        dst_state_dim_per_tensor=[[1, 1]],
        dst_state_layer_ids=[[3, 45]],
    )
    kwargs.update(updates)
    with patch.object(
        conn,
        "get_parallel",
        return_value=SimpleNamespace(enable_cp_tp_group_sharing=True),
    ):
        return list(m.maybe_send_extra(**kwargs))


def test_matching_shard_ignores_extra_decode_state_layer():
    m = manager()
    assert transfer(m) == ["state-handle"]
    m._send_mamba_state.assert_called_once()


@pytest.mark.parametrize(
    "updates",
    [
        {"decode_tp_size": 2},
        {"decode_tp_rank": 1},
        {"dst_state_item_lens": [[256, 256]]},
        {"dst_state_dim_per_tensor": [[2, 1]]},
    ],
)
@pytest.mark.parametrize("prepared", [False, True])
def test_incompatible_state_fails_before_transfer(updates, prepared):
    m = manager()
    m._send_prepared_states = MagicMock(return_value=iter(()))
    if prepared:
        m._prepared_state_plans["peer"] = SimpleNamespace(components={0: object()})
    with pytest.raises(RuntimeError):
        transfer(m, **updates)
    m._send_mamba_state.assert_not_called()
    m._send_prepared_states.assert_not_called()


def test_matching_prepared_shard_is_transferred():
    m = manager()
    m._prepared_state_plans["peer"] = SimpleNamespace(components={0: object()})
    m._send_prepared_states = MagicMock(return_value=iter(["prepared-handle"]))
    assert transfer(m) == ["prepared-handle"]
    m._send_prepared_states.assert_called_once()
    m._send_mamba_state.assert_not_called()


@pytest.mark.parametrize("with_draft", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_hybrid_target_registers_native_mtp_index_and_tail(with_draft, compressed):
    target = object.__new__(HybridLinearKVPool)
    dsa = object.__new__(DSATokenToKVPool)
    dsa.start_layer = 0
    dsa.index_kpool = 4
    draft = object.__new__(DSATokenToKVPool)
    draft.start_layer = 0
    draft.index_kpool = 4
    target.use_dsa = True
    target.use_mla = True
    target.full_attention_layer_id_mapping = {4: 0}
    target.full_kv_pool = dsa
    draft.layer_num = 1
    draft.end_layer = 1
    dsa.kpool_use_compress = compressed
    draft.kpool_use_compress = compressed
    target.get_state_buf_infos = lambda: ([100], [1024], [128])
    target.get_state_dim_per_tensor = lambda: [1]
    target.get_state_conv_shard_groups = lambda: [None]
    target.get_state_slice_outer_counts = lambda: [1]
    target.get_state_layer_ids = lambda: [3]
    dsa.get_state_buf_infos = lambda: ([200], [2048], [256])
    dsa.get_compress_tail_buf_infos = lambda: ([300, 400], [512, 256], [64, 32])
    draft.get_state_buf_infos = lambda: ([500], [2048], [256])
    draft.get_compress_tail_buf_infos = lambda: ([600, 700], [512, 256], [64, 32])
    if not compressed:
        dsa.get_compress_tail_buf_infos = lambda: ([], [], [])
        draft.get_compress_tail_buf_infos = lambda: ([], [], [])
    args = SimpleNamespace()
    storage = StaticKVStorage(
        None,
        SimpleNamespace(state=None, get_kvcache=lambda: target),
        draft_token_to_kv_pool=draft if with_draft else None,
        num_hidden_layers=48,
    )
    setup_state_kv_args(
        args, storage, draft if with_draft else None, total_kv_layers=48
    )
    types = [StateType.MAMBA, StateType.DSA]
    ptrs = [[100], [200, 500] if with_draft else [200]]
    lens = [[1024], [2048] * (2 if with_draft else 1)]
    item_lens = [[128], [256] * (2 if with_draft else 1)]
    if compressed:
        types.append(StateType.DSA_TAIL)
        ptrs.append([300, 400, 600, 700] if with_draft else [300, 400])
        lens.append([512, 256] * (2 if with_draft else 1))
        item_lens.append([64, 32] * (2 if with_draft else 1))
    assert args.state_types == types
    assert args.state_data_ptrs == ptrs
    assert args.state_data_lens == lens
    assert args.state_item_lens == item_lens
    state_layer_ids = [[3], [4, 48] if with_draft else [4]]
    if compressed:
        state_layer_ids.append([4, 4, 48, 48] if with_draft else [4, 4])
    assert args.state_layer_ids == state_layer_ids


@pytest.mark.parametrize("rank", range(8))
def test_cp8_recurrent_state_descriptor_uses_matching_tp8_slot(rank):
    m = manager()
    del m._send_mamba_state  # Exercise the real address builder.
    m.state_tp_size = 8
    m.attn_cp_rank = rank
    m.kv_args.gpu_id = rank
    m.agent = MagicMock()
    m.agent.get_xfer_descs.side_effect = lambda addresses, kind: addresses
    m.agent.initialize_xfer.return_value = "state-handle"
    m._post_xfer = MagicMock()
    assert transfer(
        m,
        decode_tp_size=8,
        decode_tp_rank=rank,
        dst_gpu_id=rank,
        prefill_state_indices=[[2]],
        dst_state_indices=[[5]],
    ) == ["state-handle"]
    args = m.agent.initialize_xfer.call_args.args
    assert args == (
        "WRITE",
        [(100 + 2 * 128, 128, rank)],
        [(200 + 5 * 128, 128, rank)],
        "peer",
    )


@pytest.mark.parametrize(
    "local_spec,remote_spec", [("NONE", "EAGLE"), ("EAGLE", "NONE"), ("EAGLE", None)]
)
def test_cp_pd_rejects_missing_or_asymmetric_mtp_seed(local_spec, remote_spec):
    m = manager()
    m.kv_args.aux_item_lens = [64, 8192, 64]
    peer = SimpleNamespace(
        dst_speculative_algorithm=remote_spec,
        dst_aux_item_lens=[64, 8192, 64],
        dst_aux_ptrs=[1000, 2000, 3000],
    )
    with (
        patch.object(
            conn,
            "get_parallel",
            return_value=SimpleNamespace(enable_cp_tp_group_sharing=True),
        ),
        patch.object(
            conn,
            "get_spec",
            return_value=SimpleNamespace(speculative_algorithm=local_spec),
        ),
        pytest.raises(ValueError, match="GLM CP NIXL"),
    ):
        m._validate_peer_metadata(peer)


@pytest.mark.parametrize("remote_lens", [[64, 64, 64], [64, 8192], None])
def test_cp_pd_rejects_metadata_stride_or_count_mismatch(remote_lens):
    m = manager()
    m.kv_args.aux_item_lens = [64, 8192, 64]
    peer = SimpleNamespace(
        dst_speculative_algorithm="EAGLE",
        dst_aux_item_lens=remote_lens,
        dst_aux_ptrs=[1000, 2000, 3000],
    )
    with (
        patch.object(
            conn,
            "get_parallel",
            return_value=SimpleNamespace(enable_cp_tp_group_sharing=True),
        ),
        patch.object(
            conn,
            "get_spec",
            return_value=SimpleNamespace(speculative_algorithm="EAGLE"),
        ),
        pytest.raises(ValueError, match="metadata"),
    ):
        m._validate_peer_metadata(peer)


def test_matching_mtp_metadata_uses_destination_slot_stride():
    m = manager()
    m.kv_args.aux_data_ptrs = [1000, 2000, 3000]
    m.kv_args.aux_item_lens = [64, 8192, 64]
    peer = SimpleNamespace(
        dst_speculative_algorithm="EAGLE",
        dst_aux_item_lens=[64, 8192, 64],
        dst_aux_ptrs=[100000, 200000, 300000],
    )
    m.agent = MagicMock()
    m.agent.get_xfer_descs.side_effect = lambda addresses, kind: addresses
    m.agent.initialize_xfer.return_value = "aux-handle"
    m._post_xfer = MagicMock()
    with (
        patch.object(
            conn,
            "get_parallel",
            return_value=SimpleNamespace(enable_cp_tp_group_sharing=True),
        ),
        patch.object(
            conn,
            "get_spec",
            return_value=SimpleNamespace(speculative_algorithm="EAGLE"),
        ),
    ):
        m._validate_peer_metadata(peer)
    assert (
        m.send_aux("peer", 2, peer.dst_aux_ptrs, peer.dst_aux_item_lens, 5)
        == "aux-handle"
    )
    assert m.agent.initialize_xfer.call_args.args == (
        "WRITE",
        [(1128, 64, 0), (18384, 8192, 0), (3128, 64, 0)],
        [(100320, 64, 0), (240960, 8192, 0), (300320, 64, 0)],
        "peer",
    )


@pytest.mark.parametrize("spec", [None, "EAGLE"])
def test_registration_roundtrip_and_legacy_metadata_schema(spec):
    m = manager()
    m.local_ip = "127.0.0.1"
    m.rank_port = 5555
    m.attn_tp_size = 8
    m.dcp_size, m.dcp_rank = 1, 0
    m.enable_staging = False
    m.agent = SimpleNamespace(name="decode", get_agent_metadata=lambda: b"metadata")
    m.kv_args = SimpleNamespace(
        draft_rows_dcp_collapsed=False,
        glm_mtp_schema=None,
        kv_data_ptrs=[1000],
        kv_data_lens=[4096],
        kv_item_lens=[256],
        kv_data_mem_kinds=["VRAM"],
        kv_layer_ids=[2],
        aux_data_ptrs=[2000, 3000],
        aux_item_lens=[64, 8192],
        state_data_ptrs=[[4000]],
        state_data_lens=[[1024]],
        state_item_lens=[[128]],
        state_dim_per_tensor=[[1]],
        state_layer_ids=[[3]],
        gpu_id=2,
        engine_rank=2,
    )
    m.kv_args.draft_rows_dcp_collapsed = False
    m.kv_args.glm_mtp_schema = getattr(m.kv_args, "glm_mtp_schema", None)
    with patch.object(
        conn, "get_spec", return_value=SimpleNamespace(speculative_algorithm=spec)
    ):
        wire = m.build_receiver_registration_message()
    assert wire[0] == conn.GUARD
    peer = conn.KVArgsRegisterInfo.from_zmq(wire[1:])
    assert peer.dst_aux_item_lens == [64, 8192]
    assert peer.dst_speculative_algorithm == (spec or "NONE")
    assert peer.dst_state_data_lens == [[1024]]
    assert peer.dst_state_layer_ids == [[3]]
    assert peer.dst_kv_layer_ids == [2]
    prior = conn.KVArgsRegisterInfo.from_zmq(wire[1:28])
    assert not prior.dst_native_mtp_bootstrap
    assert prior.dst_speculative_algorithm == (spec or "NONE")
    legacy = conn.KVArgsRegisterInfo.from_zmq(wire[1:27])
    assert legacy.dst_aux_item_lens == [64, 8192]
    assert legacy.dst_speculative_algorithm is None
    assert legacy.dst_state_data_lens == [[1024]]
    with patch.object(
        conn,
        "get_parallel",
        return_value=SimpleNamespace(enable_cp_tp_group_sharing=False),
    ):
        m._validate_peer_metadata(legacy)


def test_bad_peer_registration_preserves_control_plane_without_nixl_import():
    m = manager()
    m.decode_kv_args_table = {}
    m.requires_dcp_relayout = lambda *args: False
    m.kv_args.aux_item_lens = [64, 8192, 64]
    m.agent = MagicMock()
    peer = SimpleNamespace(
        agent_name="bad-peer",
        dst_dcp_size=1,
        dst_dcp_rank=0,
        dst_speculative_algorithm="NONE",
        dst_aux_item_lens=[64, 64, 64],
        dst_aux_ptrs=[1000, 2000, 3000],
    )
    with (
        patch.object(
            conn,
            "get_parallel",
            return_value=SimpleNamespace(enable_cp_tp_group_sharing=True),
        ),
        patch.object(
            conn,
            "get_spec",
            return_value=SimpleNamespace(speculative_algorithm="EAGLE"),
        ),
    ):
        m._add_remote_peer(peer)
    assert m.decode_kv_args_table["bad-peer"] is peer
    assert "same speculative algorithm" in peer.layout_error
    m.agent.add_remote_agent.assert_not_called()


class CopyAgent:
    """Substitute only RDMA: production code builds every byte descriptor."""

    def __init__(self):
        self.writes = []

    def get_xfer_descs(self, blocks, kind):
        return [(int(p), int(n), int(g)) for p, n, g in blocks]

    def initialize_xfer(self, mode, src, dst, peer):
        for (sp, sn, _), (dp, dn, _) in zip(src, dst, strict=True):
            assert sn == dn
            ctypes.memmove(dp, sp, sn)
            self.writes.append((dp, sn))
        return object()

    def prep_xfer_dlist(self, peer, runs, kind):
        return [
            (int(p + stride * i), int(n), int(g))
            for p, n, g, stride, count in runs
            for i in range(int(count))
        ]

    def make_prepped_xfer(self, mode, src, src_indices, dst, dst_indices):
        return self.initialize_xfer(
            mode, [src[i] for i in src_indices], [dst[i] for i in dst_indices], "cpu"
        )

    def transfer(self, handle):
        return "DONE"

    def check_xfer_state(self, handle):
        return "DONE"

    def check_remote_metadata(self, peer):
        return True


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
    "role,dp",
    [("prefill", 1), ("decode", 1), ("decode", 2), ("decode", 4), ("decode", 8)],
)
@pytest.mark.parametrize("local_control", [False, True])
def test_symmetric_mtp_config_keeps_split_and_attention_dp(role, dp, local_control):
    """Local control delivery must not reject native MTP's NIXL state layout."""
    cfg = SimpleNamespace(
        model_path="glm",
        disaggregation_mode=role,
        disaggregation_transfer_backend="nixl",
        speculative_algorithm="EAGLE",
        speculative_draft_model_path=None,
        speculative_eagle_topk=1,
        speculative_draft_model_quantization=None,
        tp_size=8,
        attn_dp_size=dp,
        attn_cp_size=8 if role == "prefill" else 1,
        pp_size=1,
        dcp_size=1,
        dp_size=1,
        dwdp_size=1,
        enable_prefill_cp=role == "prefill",
        enable_dsa_cache_layer_split=role == "prefill",
        cp_strategy="interleave",
        disaggregation_decode_host_receive_threshold=1,
        disaggregation_decode_allocation_policy="early",
    )
    for flag in (
        "enable_multi_layer_eagle",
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
        setattr(cfg, flag, False)
    cfg.enable_dp_attention_local_control_broadcast = local_control
    model = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["Glm5NextForConditionalGeneration"])
    )
    assert glm_mtp_pd.is_native_mtp_config(cfg, model)
    glm_mtp_pd.validate_config(cfg)
    # Local control delivery does not relax the independent execution/layout gates.
    for flag in ("enable_pd_role_switch", "enable_two_batch_overlap", "enable_lora"):
        setattr(cfg, flag, True)
        with pytest.raises(ValueError, match="requires static device KV"):
            glm_mtp_pd.validate_config(cfg)
        setattr(cfg, flag, False)
    cfg.speculative_algorithm = None
    assert not glm_mtp_pd.is_native_mtp_config(cfg, model)
    cfg.speculative_algorithm = "EAGLE"
    cfg.speculative_draft_model_path = "external"
    assert not glm_mtp_pd.is_native_mtp_config(cfg, model)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("dst_tp", [1, 2, 4, 8])
def test_split_cp8_reassembles_kda_target_and_draft_without_duplicate_writes(
    dst_tp, split
):
    """CP shards must aggregate without layer split; replicated bytes have one writer.

    Exercise the worker, byte descriptors and completion messages, including
    split owners outside the KDA overlap and each independent decode DP group.
    """
    whole = np.arange(3 * 64 * 6, dtype=np.int32).reshape(3, 64, 6)
    index = np.arange(9 * 8 * 16, dtype=np.uint8).reshape(9, 8, 16)
    kv = index + 1
    seed = np.arange(4 * 32, dtype=np.int64).reshape(4, 32)
    replicated_state = np.arange(4 * 8, dtype=np.int32).reshape(4, 8)
    # K tails, score tails, then one native draft K/score pair.
    tails = np.arange(18 * 4 * 8 * 2, dtype=np.int32).reshape(18, 4, 8, 2)
    tail_ids = list(range(8)) * 2 + [48, 48]
    for engine_rank in range(8):
        dst_rank = engine_rank % dst_tp
        width = 64 // dst_tp
        target = np.zeros((4, 3, width, 6), dtype=np.int32)
        target_index = np.zeros_like(index)
        target_tail = np.zeros_like(tails)
        target_kv = np.zeros_like(kv)
        target_seed = np.zeros_like(seed)
        target_replicated = np.zeros_like(replicated_state)
        agent = CopyAgent()
        receiver = conn.NixlKVManager.__new__(conn.NixlKVManager)
        receiver.exchange_aux_item_lens = True
        receiver.customized_info_enabled = False
        receiver.enable_kv_packing = False
        receiver.kv_shard_state_peer_only = False
        receiver.is_mla_backend, receiver.is_hybrid_mla_backend = False, True
        receiver.attn_tp_size, receiver.attn_cp_size = dst_tp, 1
        receiver.attn_cp_rank, receiver.pp_size, receiver.pp_rank = 0, 1, 0
        receiver.kv_args = SimpleNamespace(engine_rank=engine_rank)
        receiver.kv_args.draft_rows_dcp_collapsed = False
        receiver.kv_args.glm_mtp_schema = getattr(
            receiver.kv_args, "glm_mtp_schema", None
        )
        info = SimpleNamespace(
            enable_dsa_cache_layer_split=split,
            enable_kv_cache_sharding=False,
            attn_cp_size=1,
            attn_tp_size=8,
            pp_size=1,
        )
        receiver._resolve_rank_mapping(info)
        ranks = list(
            range(8)
            if split
            else range(dst_rank * (8 // dst_tp), (dst_rank + 1) * (8 // dst_tp))
        )
        assert info.target_tp_ranks == ranks
        assert info.required_prefill_response_num == len(ranks)
        room = engine_rank + 100
        receiver.request_status = {room: conn.KVPoll.Transferring}
        receiver.prefill_response_tracker = {room: set()}
        receiver.required_prefill_response_num_table = {room: len(ranks)}
        receiver.enable_staging = False
        receiver.failure_lock, receiver.failure_records = threading.Lock(), {}
        receiver.deferred_bootstrap = None
        statuses = []

        def receive_status(
            endpoint, parts, *, receiver=receiver, statuses=statuses, **kwargs
        ):
            msg_room, status, prefill_rank, reason = receiver.parse_kv_status_message(
                parts
            )
            statuses.append((prefill_rank, status))
            receiver.apply_prefill_status(
                bootstrap_room=msg_room,
                status=status,
                prefill_rank=prefill_rank,
                failure_reason=reason,
            )

        for rank in ranks:
            source = np.zeros((4, 3, 8, 6), dtype=np.int32)
            source[1] = whole[:, rank * 8 : (rank + 1) * 8]
            m = conn.NixlKVManager.__new__(conn.NixlKVManager)
            m.exchange_aux_item_lens = True
            m.customized_info_enabled = False
            m.enable_kv_packing = False
            m.kv_shard_state_peer_only = False
            m.agent = agent
            m._state_layout_rejections, m._prepared_state_plans = {}, {}
            m.prep_handles, m.pp_size, m.state_tp_size = {}, 1, 8
            m.attn_cp_size, m.attn_cp_rank = 8, rank
            m.attn_tp_size, m.attn_tp_rank, m.pp_rank = 1, 0, 0
            m.is_mla_backend, m.is_hybrid_mla_backend = False, True
            ids = (
                ([rank] + ([48] if rank == 7 else []))
                if split
                else list(range(8)) + [48]
            )
            positions = (
                ([rank] + ([8] if rank == 7 else [])) if split else list(range(9))
            )
            local_tail = tails if rank == 7 or not split else tails[:16]
            m.kv_args = SimpleNamespace(
                engine_rank=rank,
                gpu_id=rank,
                kv_data_ptrs=[kv[i].ctypes.data for i in positions],
                kv_data_lens=[kv[0].nbytes] * len(ids),
                kv_item_lens=[16] * len(ids),
                kv_data_mem_kinds=["VRAM"] * len(ids),
                kv_layer_ids=ids,
                aux_data_ptrs=[seed.ctypes.data],
                aux_item_lens=[seed[0].nbytes],
                glm_mtp_schema={
                    "version": 2,
                    "mode": "symmetric-mtp",
                    "types": ["mamba", "dsa", "dsa_tail"],
                    "dtype": "test_int32_uint8",
                    "tail_size": 8,
                    "outer": [[3, 1], [], []],
                    "spec": [5, 1, 6],
                },
                glm_mtp_layer_split=split,
                glm_mtp_target_layers=48,
                state_types=[StateType.MAMBA, StateType.DSA, StateType.DSA_TAIL],
                state_data_ptrs=[
                    [source.ctypes.data, replicated_state.ctypes.data],
                    [index[i].ctypes.data for i in positions],
                    [a.ctypes.data for a in local_tail],
                ],
                state_item_lens=[
                    [source[0].nbytes, replicated_state[0].nbytes],
                    [16] * len(ids),
                    [tails[0, 0].nbytes] * len(local_tail),
                ],
                state_dim_per_tensor=[[8, 0], [], []],
                state_slice_outer_counts=[[3, 1], [], []],
                state_layer_ids=[[0, 0], ids, tail_ids[: len(local_tail)]],
            )
            m.kv_args.draft_rows_dcp_collapsed = False
            m.kv_args.glm_mtp_schema = getattr(m.kv_args, "glm_mtp_schema", None)
            peer = SimpleNamespace(
                agent_name="cpu",
                decode_tp_size=dst_tp,
                decode_tp_rank=dst_rank,
                dst_state_data_ptrs=[
                    [target.ctypes.data, target_replicated.ctypes.data],
                    [a.ctypes.data for a in target_index],
                    [a.ctypes.data for a in target_tail],
                ],
                dst_state_item_lens=[
                    [target[0].nbytes, target_replicated[0].nbytes],
                    [16] * 9,
                    [tails[0, 0].nbytes] * 18,
                ],
                dst_state_data_lens=[
                    [target.nbytes, target_replicated.nbytes],
                    [a.nbytes for a in target_index],
                    [a.nbytes for a in target_tail],
                ],
                dst_state_dim_per_tensor=[[width, 0], [], []],
                dst_state_layer_ids=[[0, 0], list(range(8)) + [48], tail_ids],
                dst_kv_ptrs=[a.ctypes.data for a in target_kv],
                dst_kv_item_lens=[16] * 9,
                dst_kv_layer_ids=list(range(8)) + [48],
                dst_kv_mem_kinds=["VRAM"] * 9,
                dst_aux_ptrs=[target_seed.ctypes.data],
                dst_aux_item_lens=[seed[0].nbytes],
                dst_speculative_algorithm="EAGLE",
                dst_glm_mtp_schema=copy.deepcopy(m.kv_args.glm_mtp_schema),
                dst_num_slots=8,
                requires_dcp_relayout=False,
                gpu_id=engine_rank,
                kv_xfer_segments=None,
            )
            m.decode_kv_args_table = {"cpu": peer}
            m.src_mem_kind, m._num_slots_src = "VRAM", 8
            m.request_status = {room: conn.KVPoll.WaitingForInput}
            m.transfer_infos = {
                room: {
                    "cpu": conn.TransferInfo(
                        room=room,
                        endpoint="127.0.0.1",
                        dst_port=5555,
                        agent_name="cpu",
                        dst_kv_indices=np.array([5, 2, 0], dtype=np.int32),
                        dst_aux_index=2,
                        required_dst_info_num=info.required_dst_info_num,
                        dst_state_indices=[[2], [5, 2, 0], [2, 4, 3, 0, 0, 8]],
                    )
                }
            }
            m.req_to_decode_prefix_len = {}
            m._staging_outstanding = defaultdict(int)
            m.enable_staging = m.enable_deferred_decode_kv_release = False
            m.deferred_bootstrap = None
            m.failure_lock, m.failure_records = threading.Lock(), {}
            m._send_multipart_locked = receive_status
            chunks = [
                conn.TransferKVChunk(
                    room=room,
                    prefill_kv_indices=np.array([3, 1, 6][a:b], dtype=np.int32),
                    index_slice=slice(a, b),
                    is_last_chunk=last,
                    prefill_aux_index=1 if last else None,
                    state_indices=[[1], [3, 1, 6], [1, 2, 3, 0, 0, 8]]
                    if last
                    else None,
                )
                for a, b, last in ((0, 1, False), (1, 3, True))
            ]
            queue = SimpleNamespace(get=MagicMock(side_effect=[*chunks, SystemExit()]))
            with (
                patch.object(
                    conn,
                    "get_parallel",
                    return_value=SimpleNamespace(enable_cp_tp_group_sharing=True),
                ),
                patch.object(
                    conn,
                    "get_spec",
                    return_value=SimpleNamespace(speculative_algorithm="EAGLE"),
                ),
            ):
                m._validate_peer_metadata(peer)
                m._prepare_payload_xfer(peer)
                with pytest.raises(SystemExit):
                    m.transfer_worker(queue)
            assert not m.failure_records
            assert m.request_status[room] == conn.KVPoll.Success
            assert receiver.request_status[room] == (
                conn.KVPoll.Success if rank == ranks[-1] else conn.KVPoll.Transferring
            )
        assert statuses == [(r, conn.KVPoll.Success) for r in ranks]
        np.testing.assert_array_equal(
            target[2], whole[:, dst_rank * width : (dst_rank + 1) * width]
        )
        np.testing.assert_array_equal(target_index[:, [5, 2, 0]], index[:, [3, 1, 6]])
        np.testing.assert_array_equal(target_tail[:, 2, 4:7], tails[:, 1, 2:5])
        np.testing.assert_array_equal(target_kv[:, [5, 2, 0]], kv[:, [3, 1, 6]])
        np.testing.assert_array_equal(target_seed[2], seed[1])
        np.testing.assert_array_equal(target_replicated[2], replicated_state[1])
        for array, expected in (
            (target, target[2].nbytes),
            (target_index, 9 * 3 * 16),
            (target_tail, 18 * 3 * 2 * 4),
            (target_kv, 9 * 3 * 16),
            (target_seed, seed[0].nbytes),
            (target_replicated, replicated_state[0].nbytes),
        ):
            lo, hi = array.ctypes.data, array.ctypes.data + array.nbytes
            covered = [p + i for p, n in agent.writes if lo <= p < hi for i in range(n)]
            assert len(covered) == len(set(covered)) == expected


def test_symmetric_mtp_namespaces_separate_roles_and_head_layouts():
    names = {
        glm_mtp_pd.storage_namespace(
            "GLM",
            role="prefill",
            tp_size=1,
            cp_size=8,
            tp_rank=0,
            cp_rank=r,
            layer_split=True,
            dtype="bf16_fp32",
        )
        for r in range(8)
    }
    names.update(
        glm_mtp_pd.storage_namespace(
            "GLM",
            role="decode",
            tp_size=tp,
            cp_size=1,
            tp_rank=r,
            cp_rank=0,
            layer_split=False,
            dtype="bf16_fp32",
        )
        for tp in (1, 2, 4, 8)
        for r in range(tp)
    )
    assert len(names) == 23


def test_hybrid_owned_layer_ids_match_compact_transfer_entries():
    pool = object.__new__(HybridLinearKVPool)
    pool.use_mla = True
    pool.full_attention_layer_id_mapping = {3: 0, 7: 1, 11: 2, 15: 3}
    pool.full_kv_pool = SimpleNamespace(
        layer_shard_enabled=True, _is_layer_owned=lambda i: i == 2
    )
    assert pool.get_kv_layer_ids() == [11]


def test_missing_layer_registration_preserves_control_plane():
    local, peer = split_schema_pair()
    peer.dst_kv_layer_ids[-1] = 49  # Missing the native draft layer, ID 48.
    peer.agent_name = "missing-draft-layer"
    peer.dst_dcp_size = 1
    peer.dst_dcp_rank = 0
    m = manager()
    m.kv_args = local
    m.kv_args.draft_rows_dcp_collapsed = False
    m.kv_args.glm_mtp_schema = getattr(m.kv_args, "glm_mtp_schema", None)
    local.draft_rows_dcp_collapsed = False
    local.glm_mtp_schema = getattr(local, "glm_mtp_schema", None)
    m.state_tp_size = 8
    m.decode_kv_args_table = {}
    m.requires_dcp_relayout = lambda *args: False
    m.agent = MagicMock()

    m._add_remote_peer(peer)

    assert m.decode_kv_args_table[peer.agent_name] is peer
    assert "missing a transfer entry for model layer 48" in peer.layout_error
    m.agent.add_remote_agent.assert_not_called()


def test_empty_layer_owner_can_still_send_recurrent_state():
    m = manager()
    m.kv_args.kv_data_ptrs = []
    m.kv_args.kv_item_lens = []
    peer = SimpleNamespace(dst_kv_item_lens=[16], dst_homogeneous_mem_kind=None)
    m._prepare_payload_xfer(peer)
    assert peer.dst_homogeneous_mem_kind == "VRAM"
    assert m.send_kvcache("peer", np.array([0]), [1000], np.array([1]), 0) is None


@pytest.mark.parametrize(
    "broken", [None, "mode", "spec", "dtype", "geometry", "ids", "kv", "schema"]
)
def test_split_handshake_rejects_incompatible_peer_before_transfer(broken):
    local, peer = split_schema_pair()
    if broken in ("mode", "spec", "dtype"):
        peer.dst_glm_mtp_schema[broken] = "incompatible"
    elif broken == "geometry":
        peer.dst_state_dim_per_tensor[0] = [31]
    elif broken == "ids":
        peer.dst_state_layer_ids[1] = [7]
    elif broken == "kv":
        peer.dst_kv_item_lens[-1] = 64
    elif broken == "schema":
        peer.dst_glm_mtp_schema = ["invalid"]
    if broken:
        with pytest.raises((ValueError, RuntimeError)):
            glm_mtp_pd.validate_peer_state(local, peer, 8)
    else:
        glm_mtp_pd.validate_peer_state(local, peer, 8)


@pytest.mark.parametrize("dst_tp", [1, 2, 4, 8])
def test_attention_dp_receives_every_cp_layer_owner(dst_tp):
    for engine_rank in range(8):
        m = SimpleNamespace(
            is_hybrid_mla_backend=True,
            attn_tp_size=dst_tp,
            attn_cp_size=1,
            attn_cp_rank=0,
            pp_size=1,
            pp_rank=0,
            kv_args=SimpleNamespace(engine_rank=engine_rank),
        )
        info = SimpleNamespace(
            enable_dsa_cache_layer_split=True,
            attn_cp_size=1,
            attn_tp_size=8,
            pp_size=1,
        )
        CommonKVManager._resolve_rank_mapping(m, info)
        assert info.target_tp_rank is None
        assert info.target_tp_ranks == list(range(8))
        assert info.required_dst_info_num == dst_tp
        assert info.required_prefill_response_num == 8


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

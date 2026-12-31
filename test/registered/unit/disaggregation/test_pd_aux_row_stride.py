from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.disaggregation.common.conn import CommonKVReceiver, PrefillServerInfo
from sglang.srt.disaggregation.common.header import TransportId, WireCodec
from sglang.srt.disaggregation.common.negotiation import LEGACY_WIRE, WireVersion
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.mooncake.wire import legacy as mooncake_legacy
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.srt.disaggregation.nixl.wire import legacy as nixl_legacy
from sglang.srt.disaggregation.utils import MetadataBuffers
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context
from sglang.test.mooncake_utils import attach_mooncake_transport
from sglang.test.nixl_utils import attach_nixl_transport
from sglang.test.test_utils import CustomTestCase

HV1_TV1 = WireVersion(header_ver=1, transport_ver=1)
PREFILL_SLOT = 3
DECODE_SLOT = 1


def metadata(hidden_size, dtype):
    """Pointers and row sizes of a default-settings metadata layout."""
    ptrs, _, lens = MetadataBuffers(4, hidden_size, dtype, 0).get_buf_infos()
    return ptrs, lens


TRANSPORTS = {MooncakeKVManager: TransportId.MOONCAKE, NixlKVManager: TransportId.NIXL}


def wire_codec(manager_class):
    return WireCodec(
        transport=TRANSPORTS[manager_class],
        versions=manager_class.supported_versions,
        bodies=manager_class.wire_bodies,
    )


def decode_manager(manager_class, aux_ptrs, aux_lens):
    class Decode(manager_class):
        """A decode rank's registration state, without its transfer engine."""

        def __init__(self):
            self.kv_args = SimpleNamespace(
                kv_data_ptrs=[0x1000],
                kv_data_lens=[256],
                kv_item_lens=[16],
                dsa_kv_format=None,
                kv_layer_ids=[7],
                aux_data_ptrs=aux_ptrs,
                aux_item_lens=aux_lens,
                state_data_ptrs=[[0x3000]],
                state_data_lens=[[512]],
                state_item_lens=[[32]],
                state_dim_per_tensor=[[4]],
                state_layer_ids=[[7]],
                engine_rank=0,
                gpu_id=0,
                draft_rows_dcp_collapsed=False,
                num_draft_entries=0,
            )
            self.exchange_aux_item_lens = False
            self.customized_info_enabled = False
            self.decode_enable_radix_cache = False
            self.enable_staging = False
            self.local_ip = "10.0.0.2"
            self.rank_port = 7000
            self.attn_tp_size = 1
            self.dcp_size, self.dcp_rank = 1, 0
            self.wire_codec = wire_codec(manager_class)

    decode = Decode()
    if manager_class is MooncakeKVManager:
        attach = attach_mooncake_transport
        engine = Mock(get_session_id=Mock(return_value="10.0.0.2:16000"))
        peers = {"sessions": ()}
    else:
        attach = attach_nixl_transport
        engine = Mock(get_agent_metadata=Mock(return_value=b"agent"))
        engine.name = "decode"
        peers = {}
    attach(
        decode,
        engine,
        kv=decode.kv_args.kv_data_ptrs,
        aux=decode.kv_args.aux_data_ptrs,
        state=decode.kv_args.state_data_ptrs,
        **peers,
    )
    return decode


def prefill_manager(manager_class, aux_ptrs, aux_lens, copies):
    class Prefill(manager_class):
        """A prefill rank whose aux copies are recorded in `copies`, without its
        transfer engine."""

        def __init__(self):
            self.kv_args = SimpleNamespace(
                aux_data_ptrs=aux_ptrs, aux_item_lens=aux_lens
            )
            self.exchange_aux_item_lens = False
            self.customized_info_enabled = False
            self.enable_custom_mem_pool = False
            self.enable_staging = False
            self.wire_codec = wire_codec(manager_class)
            self._peer_sessions = {}
            self._peer_agents = {}
            self._local_keys = SimpleNamespace(aux=[("prefill", i) for i in aux_ptrs])
            self._transfer_copies = lambda _peer, batch: copies.extend(batch) or []

    return Prefill()


def register(manager, prefill_aux_lens, version=LEGACY_WIRE):
    """The REGISTER that `manager` sends to a prefill which published
    `prefill_aux_lens` on /route (None for a prefill that predates them)."""
    sent = []

    class Registering(CommonKVReceiver):
        """A decode receiver at its REGISTER step, without a bootstrap room."""

        def __init__(self):
            self.kv_mgr = manager
            self.prefill_info = PrefillServerInfo(
                attn_tp_size=1,
                attn_cp_size=1,
                dp_size=1,
                pp_size=1,
                page_size=16,
                kv_cache_dtype="bf16",
                follow_bootstrap_room=True,
                aux_item_lens=prefill_aux_lens,
                header_ver=version.header_ver,
                transport_ver=version.transport_ver,
            )
            self.bootstrap_infos = [{"rank_ip": "10.0.0.1", "rank_port": 6000}]
            self._connect_to_bootstrap_server = lambda _info: (
                SimpleNamespace(send_multipart=sent.append),
                threading.Lock(),
            )

    receiver = Registering()
    assert receiver._register_kv_args()
    (frames,) = sent
    return frames


def peer(info):
    """The registered decode as a send path of prefill reads it."""
    return SimpleNamespace(
        keys=SimpleNamespace(aux=[("decode", key) for key in info.keys.aux]),
        layout=info.layout,
    )


class TestDefaultLayoutAuxRowStride(CustomTestCase):
    """Prefill without speculative decoding, decode with a draft model, every
    metadata setting at its default: decode's hidden-states row (64 bf16) is
    twice prefill's (16 fp32), every other row is the same size."""

    def setUp(self):
        config = get_context().override_server_args(
            disaggregation_enable_kv_checksum=False
        )
        config.install()
        self.addCleanup(config.restore)
        self.prefill_ptrs, self.prefill_lens = metadata(16, torch.float32)
        self.decode_ptrs, self.decode_lens = metadata(64, torch.bfloat16)
        self.assertNotEqual(self.prefill_lens, self.decode_lens)

    def assert_rows_at_decode_stride(self, copies):
        self.assertEqual(
            [copy.ranges.tolist() for copy in copies],
            [
                [[src * PREFILL_SLOT, dst * DECODE_SLOT, src]]
                for src, dst in zip(self.prefill_lens, self.decode_lens)
            ],
        )

    def test_mooncake_prefill_writes_each_row_at_decode_stride(self):
        for version in (LEGACY_WIRE, HV1_TV1):
            with self.subTest(version=version):
                decode = decode_manager(
                    MooncakeKVManager, self.decode_ptrs, self.decode_lens
                )
                # The per-request layout check on decode admits this pair.
                decode.validate_prefill_aux_buffers(self.prefill_lens)
                frames = register(decode, self.prefill_lens, version)
                copies = []
                prefill = prefill_manager(
                    MooncakeKVManager, self.prefill_ptrs, self.prefill_lens, copies
                )
                info = prefill._parse_prefill_inbound(frames)
                self.assertEqual(info.layout.aux_item_lens, self.decode_lens)
                prefill.validate_aux_buffers_by_count(
                    len(info.keys.aux), info.layout.aux_item_lens
                )
                req = SimpleNamespace(dst_aux_index=DECODE_SLOT)
                with patch.object(
                    envs.SGLANG_MOONCAKE_SEND_AUX_TCP, "get", return_value=False
                ):
                    prefill.send_aux(req, peer(info), PREFILL_SLOT)
                self.assert_rows_at_decode_stride(copies)

    def test_nixl_prefill_writes_each_row_at_decode_stride(self):
        for version in (LEGACY_WIRE, HV1_TV1):
            with self.subTest(version=version):
                decode = decode_manager(
                    NixlKVManager, self.decode_ptrs, self.decode_lens
                )
                frames = register(decode, self.prefill_lens, version)
                copies = []
                prefill = prefill_manager(
                    NixlKVManager, self.prefill_ptrs, self.prefill_lens, copies
                )
                info = prefill._parse_prefill_inbound(frames)
                self.assertEqual(info.layout.aux_item_lens, self.decode_lens)
                prefill.send_aux(peer(info), PREFILL_SLOT, DECODE_SLOT)
                self.assert_rows_at_decode_stride(copies)

    def test_decode_sends_no_sizes_to_a_prefill_that_publishes_none(self):
        """A prefill that predates published row sizes gets the registration
        it got before, so its layout check stays off at default settings."""
        parsers = {
            MooncakeKVManager: mooncake_legacy.parse_register,
            NixlKVManager: lambda frames: nixl_legacy.parse_register(frames[1:]),
        }
        for manager_class, parse in parsers.items():
            with self.subTest(backend=manager_class.__name__):
                decode = decode_manager(
                    manager_class, self.decode_ptrs, self.decode_lens
                )
                info = parse(register(decode, None))
                self.assertIsNone(info.layout.aux_item_lens)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

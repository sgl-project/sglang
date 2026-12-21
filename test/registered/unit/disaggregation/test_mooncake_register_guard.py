"""Unit tests verifying MooncakeKVManager._on_register guards the control loop
against incompatible decode peer registrations."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_manager(*, dcp_size: int = 1, dcp_rank: int = 0) -> MooncakeKVManager:
    mgr = MooncakeKVManager.__new__(MooncakeKVManager)
    mgr._stopped = False
    mgr.dcp_size = dcp_size
    mgr.dcp_rank = dcp_rank
    mgr.is_mla_backend = True
    mgr.is_hybrid_mla_backend = False
    mgr.kv_args = SimpleNamespace(
        page_size=64,
        kv_item_lens=[64 * 16],
        kv_layer_ids=[],
        num_draft_entries=0,
    )
    mgr._init_dcp_pack_buffers_once = Mock()
    mgr._publish_peer_registration = Mock(return_value=None)
    return mgr


def _register_info(
    session_id: str,
    *,
    dst_dcp_size: int = 1,
    dst_dcp_rank: int = 0,
    dst_kv_item_len: int = 64 * 16,
):
    return SimpleNamespace(
        mooncake_session_id=session_id,
        dst_dcp_size=dst_dcp_size,
        dst_dcp_rank=dst_dcp_rank,
        dst_kv_item_len=dst_kv_item_len,
        dst_kv_item_lens=None,
        dst_kv_layer_ids=None,
        dst_draft_rows_dcp_collapsed=False,
        requires_dcp_relayout=False,
        dcp_token_item_lens=None,
    )


class TestMooncakeRegisterGuard(CustomTestCase):
    def test_incompatible_dcp_topology_does_not_kill_control_loop(self):
        """A decode peer with an unsupported DCP topology must be rejected
        without killing _serve_control_messages so healthy peers still register."""
        mgr = _make_manager(dcp_size=2, dcp_rank=0)
        bad_peer = _register_info("bad-decode:15000", dst_dcp_size=4, dst_dcp_rank=0)
        good_peer = _register_info("good-decode:15000", dst_dcp_size=2, dst_dcp_rank=0)

        inbox = [bad_peer, good_peer]

        def recv():
            if not inbox:
                mgr._stopped = True
                return None
            return inbox.pop(0)

        with self.assertLogs(
            "sglang.srt.disaggregation.mooncake.conn", level="ERROR"
        ) as cm:
            mgr._serve_control_messages(
                recv=recv,
                parse=lambda msg: msg,
                handle=mgr._on_register,
            )

        self.assertTrue(
            any("bad-decode:15000" in line for line in cm.output), cm.output
        )
        mgr._publish_peer_registration.assert_called_once_with(
            "good-decode:15000", good_peer
        )

    def test_mismatched_dcp_geometry_is_rejected_without_publishing(self):
        """A decode peer with mismatched DCP KV entry geometry must be rejected
        before initializing pack buffers or publishing the registration."""
        mgr = _make_manager(dcp_size=1, dcp_rank=0)
        bad_peer = _register_info(
            "bad-geom:15000",
            dst_dcp_size=2,
            dst_dcp_rank=0,
            dst_kv_item_len=64 * 8,  # src expects 64 * 16
        )

        with self.assertLogs(
            "sglang.srt.disaggregation.mooncake.conn", level="ERROR"
        ) as cm:
            mgr._on_register(bad_peer)

        self.assertTrue(any("bad-geom:15000" in line for line in cm.output), cm.output)
        mgr._init_dcp_pack_buffers_once.assert_not_called()
        mgr._publish_peer_registration.assert_not_called()


if __name__ == "__main__":
    unittest.main()

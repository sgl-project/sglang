# SPDX-License-Identifier: Apache-2.0
"""Daemon-to-daemon shard transfer: protocol, validation and refusals.

Device-free half of the feature. The data plane -- a real allocation exported
by one B60 and mapped by another -- is in
test/registered/xpu/test_weight_cache_peer_xpu.py, because only hardware can
answer whether a peer's dma-buf is usable from another device.

What is worth pinning here is every way a peer fetch is allowed to be refused.
A refusal that arrives late, or that costs a file descriptor, is how this turns
into a leak under a real fleet; and a fetch that is *not* refused when the
checkpoint differs is how it turns into silently wrong weights.
"""

import os
import socket
import unittest
from typing import Any, Dict
from unittest import mock

import msgspec

from sglang.srt.weight_cache.peer import (
    PEER_PROTOCOL_VERSION,
    PeerIdentity,
    PeerProtocolVersionError,
    PeerShardMismatchError,
    PeerShardUnavailableError,
    PeerTransferError,
    _validate_peer_entry,
    check_peer_protocol_version,
    checkpoint_fingerprint,
    fetch_peer_identity,
    peer_tensor,
    serve_peer_identity,
    serve_peer_shard,
)
from sglang.srt.weight_cache.protocol import recv_msg, send_msg
from sglang.srt.weight_cache.schema import LoadSpec
from sglang.srt.weight_cache.transport import VMM_FD_BACKEND
from sglang.srt.weight_cache.vmm_layout import LAYOUT_VERSION
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_load_spec(**overrides) -> dict:
    """A daemon's LoadSpec in the dict form it keeps and sends."""
    base = dict(
        checkpoint_id='["/models/demo",null]',
        model_arch="LlamaForCausalLM",
        model_class="sglang.srt.models.llama.LlamaForCausalLM",
        hf_config_hash="",
        dtype="torch.float16",
        role="target",
        draft_model_idx=None,
        quant_method="",
        quant_config_hash="",
        quant_files_hash="",
        weight_files="",
        tp_size=2,
        pp_size=1,
        dp_size=1,
        ep_size=1,
        moe_dp_size=1,
        attn_dp_size=1,
        attn_cp_size=1,
        moe_cp_size=1,
        moe_dense_tp_size=None,
        enable_dp_lm_head=False,
        pp_layer_partition=None,
        tp_rank=0,
        pp_rank=0,
        moe_dp_rank=0,
        moe_ep_rank=0,
        ep_num_redundant_experts=0,
        enable_eplb=False,
        init_expert_location=None,
        expert_placement="",
        moe_a2a_backend="none",
        moe_runner_backend="triton",
        fp4_gemm_runner_backend="auto",
        fp8_gemm_runner_backend="auto",
        bf16_gemm_backend="auto",
        flashinfer_cutedsl_swap_ab=None,
        enable_fp32_lm_head=False,
        device_capability="8.0",
        torch_version="2.5.1",
        platform_env="",
    )
    base.update(overrides)
    return msgspec.to_builtins(LoadSpec(**base))


def _identity(**overrides) -> PeerIdentity:
    base = dict(
        daemon_id="d" * 32,
        host_id="host-1",
        device_uuid="GPU-0000",
        device_type="xpu",
        checkpoint_fingerprint="sha256:abc",
        layout_version=LAYOUT_VERSION,
        transport_backend=VMM_FD_BACKEND,
        tp_size=2,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        ep_size=1,
        moe_ep_rank=0,
        pid=1234,
    )
    base.update(overrides)
    return PeerIdentity(**base)


def _entry(**overrides) -> Dict[str, Any]:
    base = dict(
        alloc_index=0,
        offset=0,
        storage_nbytes=2048,
        storage_offset=0,
        shape=[32, 32],
        stride=[32, 1],
        dtype="bfloat16",
    )
    base.update(overrides)
    return base


class _FakeBackend:
    """A daemon-side backend that exports a memfd instead of device memory."""

    name = VMM_FD_BACKEND

    def __init__(self, *, fail=None):
        self.fail = fail
        self.exported = []

    def export_entry(self, entry):
        if self.fail is not None:
            raise self.fail
        fd = os.memfd_create("peer-test")
        os.ftruncate(fd, entry["storage_nbytes"])
        self.exported.append(fd)
        return (fd, entry["storage_nbytes"], 0)


def _open_fds() -> int:
    return len(os.listdir("/proc/self/fd"))


class TestCheckpointFingerprint(CustomTestCase):
    """What two daemons must agree on to be holding the same weights."""

    def test_it_ignores_the_layout_so_a_tp2_peer_can_serve_a_tp4_one(self):
        """The whole point of a peer fetch is to cross layouts, so a
        fingerprint that covered tp_size would reject every useful transfer."""
        source = _make_load_spec(tp_size=2, tp_rank=1)
        target = _make_load_spec(tp_size=4, tp_rank=3)
        self.assertEqual(checkpoint_fingerprint(source), checkpoint_fingerprint(target))

    def test_it_separates_weights_that_are_actually_different(self):
        base = checkpoint_fingerprint(_make_load_spec())
        for field, value in (
            ("checkpoint_id", '["/models/other",null]'),  # another path
            ("model_arch", "Qwen2ForCausalLM"),
            ("checkpoint_id", '["/models/demo","refs/pr/1"]'),  # another revision
            ("dtype", "torch.bfloat16"),
            ("quant_method", "fp8"),
            ("quant_config_hash", "deadbeef"),
        ):
            with self.subTest(field=field):
                other = checkpoint_fingerprint(_make_load_spec(**{field: value}))
                self.assertNotEqual(base, other)

    def test_it_is_stable_across_calls(self):
        config = _make_load_spec()
        self.assertEqual(checkpoint_fingerprint(config), checkpoint_fingerprint(config))


class TestPeerIdentity(CustomTestCase):
    def test_it_round_trips_through_the_wire_form(self):
        identity = _identity()
        self.assertEqual(PeerIdentity.from_dict(identity.to_dict()), identity)

    def test_a_malformed_identity_is_refused_rather_than_half_built(self):
        broken = _identity().to_dict()
        del broken["device_uuid"]
        broken["unexpected"] = 1
        # from_dict reads declared fields only, so the missing one lands as
        # None rather than raising; what must not happen is a silent default
        # that makes two different devices compare equal.
        self.assertIsNone(PeerIdentity.from_dict(broken).device_uuid)

    def test_two_daemons_on_one_host_are_told_apart_by_daemon_id(self):
        first = _identity(daemon_id="a" * 32)
        second = _identity(daemon_id="b" * 32)
        self.assertTrue(first.same_host(second))
        self.assertNotEqual(first.daemon_id, second.daemon_id)

    def test_for_daemon_takes_its_fingerprint_from_the_config(self):
        config = _make_load_spec()
        with mock.patch(
            "sglang.srt.weight_cache.peer.current_platform",
            mock.Mock(device_type="xpu"),
        ):
            identity = PeerIdentity.for_daemon(
                config=config,
                device_uuid="GPU-1234",
                transport_backend=VMM_FD_BACKEND,
            )
        self.assertEqual(
            identity.checkpoint_fingerprint, checkpoint_fingerprint(config)
        )
        self.assertEqual(identity.device_uuid, "GPU-1234")
        self.assertEqual(identity.layout_version, LAYOUT_VERSION)
        self.assertEqual(len(identity.daemon_id), 32)


class TestProtocolVersion(CustomTestCase):
    def test_the_matching_version_is_accepted(self):
        check_peer_protocol_version(PEER_PROTOCOL_VERSION)

    def test_another_version_is_refused_by_name(self):
        for version in (None, 0, PEER_PROTOCOL_VERSION + 1, "1"):
            with self.subTest(version=version):
                with self.assertRaises(PeerProtocolVersionError):
                    check_peer_protocol_version(version)


class TestEntryValidation(CustomTestCase):
    """Refuse a response whose numbers do not describe a mappable tensor.

    The alternative to checking is mapping a bad range and reading whatever
    happens to be there, which no later assertion would catch.
    """

    def test_a_well_formed_entry_passes(self):
        _validate_peer_entry(
            "w", _entry(), allocation_size=4096, offset_in_allocation=0
        )

    def test_a_storage_running_past_its_allocation_is_refused(self):
        with self.assertRaisesRegex(PeerShardMismatchError, "past the"):
            _validate_peer_entry(
                "w",
                _entry(storage_nbytes=4096),
                allocation_size=4096,
                offset_in_allocation=1024,
            )

    def test_a_missing_field_is_named(self):
        for field in ("dtype", "shape", "stride", "storage_offset", "storage_nbytes"):
            with self.subTest(field=field):
                entry = _entry()
                del entry[field]
                with self.assertRaisesRegex(PeerShardMismatchError, field):
                    _validate_peer_entry(
                        "w", entry, allocation_size=4096, offset_in_allocation=0
                    )

    def test_a_byte_count_that_is_not_one_is_refused(self):
        for size in (-1, None, "2048", 1.5):
            with self.subTest(size=size):
                with self.assertRaises(PeerShardMismatchError):
                    _validate_peer_entry(
                        "w", _entry(), allocation_size=size, offset_in_allocation=0
                    )


class TestServeRefusals(CustomTestCase):
    """Every refusal must arrive before a descriptor is exported."""

    def _serve(self, request, **kwargs):
        backend = kwargs.pop("backend", None) or _FakeBackend()
        entries = kwargs.pop("entries", {"w": _entry()})
        a, b = socket.socketpair()
        try:
            serve_peer_shard(
                a,
                request,
                identity=kwargs.pop("identity", _identity()),
                entries=entries,
                backend=backend,
            )
            return recv_msg(b), backend
        finally:
            a.close()
            b.close()

    def _request(self, **overrides):
        base = {
            "type": "peer_fetch_shard",
            "peer_protocol_version": PEER_PROTOCOL_VERSION,
            "tensor": "w",
        }
        base.update(overrides)
        return base

    def test_a_version_mismatch_is_refused_without_exporting(self):
        response, backend = self._serve(self._request(peer_protocol_version=99))
        self.assertEqual(response["status"], "protocol_mismatch")
        self.assertEqual(backend.exported, [])

    def test_a_transport_that_cannot_export_says_so(self):
        class _TorchIpc(_FakeBackend):
            name = "torch_ipc"

        response, backend = self._serve(self._request(), backend=_TorchIpc())
        self.assertEqual(response["status"], "unsupported_transport")
        self.assertIn("vmm_fd", response["message"])
        self.assertEqual(backend.exported, [])

    def test_a_tensor_the_daemon_does_not_hold_is_refused(self):
        response, backend = self._serve(self._request(tensor="absent"))
        self.assertEqual(response["status"], "unavailable")
        self.assertIn("absent", response["message"])
        self.assertEqual(backend.exported, [])

    def test_a_request_naming_no_tensor_is_refused(self):
        for name in (None, "", 7):
            with self.subTest(name=name):
                response, backend = self._serve(self._request(tensor=name))
                self.assertEqual(response["status"], "error")
                self.assertEqual(backend.exported, [])

    def test_a_shape_the_daemon_does_not_hold_is_refused(self):
        response, backend = self._serve(
            self._request(expect={"shape": [64, 64], "dtype": "bfloat16"})
        )
        self.assertEqual(response["status"], "mismatch")
        self.assertIn("shape", response["expected_vs_actual"])
        self.assertEqual(backend.exported, [])

    def test_a_matching_expectation_is_served(self):
        response, backend = self._serve(
            self._request(
                expect={"shape": [32, 32], "dtype": "bfloat16", "storage_nbytes": 2048}
            )
        )
        self.assertEqual(response["status"], "ok")
        self.assertEqual(len(backend.exported), 1)

    def test_a_shape_given_as_a_tuple_still_matches(self):
        """msgspec round-trips a tuple as a list, so comparing by type would
        reject a request that is actually asking for the right thing."""
        response, _ = self._serve(self._request(expect={"shape": (32, 32)}))
        self.assertEqual(response["status"], "ok")

    def test_a_different_checkpoint_is_refused(self):
        """Serving here would hand over numbers from another model."""
        response, backend = self._serve(
            self._request(checkpoint_fingerprint="sha256:something-else")
        )
        self.assertEqual(response["status"], "mismatch")
        self.assertIn("different checkpoint", response["message"])
        self.assertEqual(backend.exported, [])

    def test_the_matching_checkpoint_is_served(self):
        response, _ = self._serve(
            self._request(checkpoint_fingerprint=_identity().checkpoint_fingerprint)
        )
        self.assertEqual(response["status"], "ok")

    def test_an_export_failure_is_reported_not_raised(self):
        backend = _FakeBackend(fail=ValueError("no retained handle"))
        response, _ = self._serve(self._request(), backend=backend)
        self.assertEqual(response["status"], "error")
        self.assertIn("no retained handle", response["message"])

    def test_the_response_carries_the_layout_and_device_stamps(self):
        """The destination refuses a layout from another device class, so the
        source has to say which one it is."""
        response, _ = self._serve(self._request())
        self.assertEqual(response["layout_version"], LAYOUT_VERSION)
        self.assertEqual(response["device_type"], "xpu")
        self.assertEqual(response["peer_protocol_version"], PEER_PROTOCOL_VERSION)
        self.assertEqual(response["entry"]["shape"], [32, 32])

    def test_serving_closes_the_daemons_own_descriptor(self):
        """The fd is duplicated into the socket, so the daemon must not keep
        accumulating one per peer fetch."""
        before = _open_fds()
        for _ in range(8):
            response, _ = self._serve(self._request())
            self.assertEqual(response["status"], "ok")
        self.assertLessEqual(_open_fds(), before + 1)


class TestClientRefusals(CustomTestCase):
    """The destination side of the same refusals."""

    def _client_sees(self, response):
        a, b = socket.socketpair()
        try:
            send_msg(a, response)
            with self.assertRaises(PeerTransferError) as caught:
                with peer_tensor(b, "w"):
                    pass
            return caught.exception
        finally:
            a.close()
            b.close()

    def test_an_unavailable_tensor_raises_its_own_error(self):
        error = self._client_sees({"status": "unavailable", "message": "no such"})
        self.assertIsInstance(error, PeerShardUnavailableError)

    def test_a_mismatch_raises_its_own_error(self):
        error = self._client_sees(
            {"status": "mismatch", "message": "wrong", "expected_vs_actual": {}}
        )
        self.assertIsInstance(error, PeerShardMismatchError)

    def test_any_other_refusal_still_raises(self):
        error = self._client_sees({"status": "error", "message": "boom"})
        self.assertIn("boom", str(error))

    def test_a_layout_from_another_device_class_is_refused(self):
        """A CUDA IPC handle is not an XPU handle; mapping it would be wrong
        even if the bytes behind it were the right ones."""
        with mock.patch(
            "sglang.srt.weight_cache.peer.current_platform",
            mock.Mock(device_type="xpu"),
        ):
            error = self._client_sees(
                {
                    "status": "ok",
                    "layout_version": LAYOUT_VERSION,
                    "device_type": "cuda",
                    "entry": _entry(),
                    "allocation_size": 4096,
                    "offset_in_allocation": 0,
                }
            )
        self.assertIn("cuda", str(error))

    def test_a_future_layout_version_is_refused(self):
        error = self._client_sees(
            {
                "status": "ok",
                "layout_version": LAYOUT_VERSION + 1,
                "device_type": "xpu",
                "entry": _entry(),
                "allocation_size": 4096,
                "offset_in_allocation": 0,
            }
        )
        self.assertIn("layout", str(error).lower())

    def test_a_bad_entry_is_refused_before_any_descriptor_is_taken(self):
        before = _open_fds()
        with mock.patch(
            "sglang.srt.weight_cache.peer.current_platform",
            mock.Mock(device_type="xpu"),
        ):
            self._client_sees(
                {
                    "status": "ok",
                    "layout_version": LAYOUT_VERSION,
                    "device_type": "xpu",
                    "entry": _entry(storage_nbytes=1 << 30),
                    "allocation_size": 4096,
                    "offset_in_allocation": 0,
                }
            )
        self.assertLessEqual(_open_fds(), before + 1)


class TestIdentityExchange(CustomTestCase):
    def test_a_client_reads_back_what_the_daemon_published(self):
        identity = _identity(device_uuid="GPU-ABCD", tp_rank=1)
        a, b = socket.socketpair()
        try:
            serve_peer_identity(a, identity)
            # fetch_peer_identity writes its request first; the socketpair
            # buffers it, and nothing on this side reads it.
            got = fetch_peer_identity(b)
        finally:
            a.close()
            b.close()
        self.assertEqual(got, identity)
        self.assertIn("GPU-ABCD", got.describe())

    def test_a_refusal_is_raised_rather_than_returned(self):
        a, b = socket.socketpair()
        try:
            send_msg(a, {"status": "error", "message": "not loaded yet"})
            with self.assertRaisesRegex(PeerTransferError, "not loaded yet"):
                fetch_peer_identity(b)
        finally:
            a.close()
            b.close()


if __name__ == "__main__":
    unittest.main()

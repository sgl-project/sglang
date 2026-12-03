import ctypes
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.distributed.device_communicators import custom_all_reduce_utils
from sglang.srt.utils import cuda_vmm_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_CLUSTER_UUID = bytes.fromhex("00a100c3b2a1908f7e6d005c4b3a2918")
_CLIQUE_ID = 37


class _CharFabricInfo(ctypes.Structure):
    _fields_ = [
        ("clusterUuid", ctypes.c_char * 16),
        ("status", ctypes.c_int),
        ("partitionId", ctypes.c_uint32),
        ("state", ctypes.c_uint),
    ]


class _LegacyFabricInfo(ctypes.Structure):
    # nvidia-ml-py 12.575.51 uses an 80-byte buffer and names the ID cliqueId.
    _fields_ = [
        ("clusterUuid", ctypes.c_char * 80),
        ("status", ctypes.c_uint),
        ("cliqueId", ctypes.c_uint32),
        ("state", ctypes.c_uint),
    ]


class _UbyteFabricInfo(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("clusterUuid", ctypes.c_ubyte * 16),
        ("status", ctypes.c_int),
        ("cliqueId", ctypes.c_uint32),
        ("state", ctypes.c_uint),
    ]


def _fabric_info(fabric_type, *, cluster_uuid=_CLUSTER_UUID, state=3, status=0):
    fabric = fabric_type()
    fabric.state = state
    fabric.status = status
    if hasattr(fabric, "cliqueId"):
        fabric.cliqueId = _CLIQUE_ID
    else:
        fabric.partitionId = _CLIQUE_ID
    ctypes.memmove(
        ctypes.addressof(fabric) + fabric_type.clusterUuid.offset,
        cluster_uuid,
        len(cluster_uuid),
    )
    return fabric


def _query_fabric(fabric, query):
    pynvml = Mock()
    pynvml.NVML_SUCCESS = 0
    pynvml.c_nvmlGpuFabricInfo_t = lambda: fabric
    use_v3 = isinstance(fabric, _UbyteFabricInfo)
    with (
        patch.object(cuda_vmm_utils, "pynvml", pynvml),
        patch.object(cuda_vmm_utils.ctypes, "byref", lambda value: value),
        patch.object(
            cuda_vmm_utils,
            "_NVML_GPU_FABRIC_INFO_V3_TYPE",
            (lambda: fabric) if use_v3 else None,
        ),
        patch.object(
            cuda_vmm_utils,
            "_NVML_GPU_FABRIC_INFO_V3_VERSION",
            1 if use_v3 else None,
        ),
        patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}),
    ):
        return query()


def _query_clique(fabric):
    return _query_fabric(
        fabric,
        lambda: cuda_vmm_utils._gpu_fabric_clique(SimpleNamespace(index=0)),
    )


def _query_readiness(fabric):
    return _query_fabric(
        fabric,
        lambda: cuda_vmm_utils.is_gpu_fabric_ready(SimpleNamespace(index=0)),
    )


def _one_clique_query(local_clique, peer_cliques, *, local_hostname=None):
    if local_hostname is None:
        gethostname = Mock(
            side_effect=AssertionError("populated UUID must not use a hostname")
        )
    else:
        gethostname = Mock(return_value=local_hostname)

    def all_gather_object(gathered, local, *, group):
        gathered[0] = local
        gathered[1:] = peer_cliques

    with (
        patch.object(custom_all_reduce_utils, "_is_hip", False),
        patch.object(custom_all_reduce_utils, "pynvml", Mock(), create=True),
        patch.object(
            custom_all_reduce_utils, "_gpu_fabric_clique", return_value=local_clique
        ),
        patch.object(
            custom_all_reduce_utils.dist,
            "get_world_size",
            return_value=1 + len(peer_cliques),
        ),
        patch.object(
            custom_all_reduce_utils.dist,
            "all_gather_object",
            side_effect=all_gather_object,
        ) as gather,
        patch.object(custom_all_reduce_utils.socket, "gethostname", gethostname),
    ):
        result = custom_all_reduce_utils.is_one_nvlink_clique(
            SimpleNamespace(), SimpleNamespace(index=0)
        )
    return result, gethostname, gather


class TestGpuFabricClique(CustomTestCase):
    def test_legacy_clique_id_and_visible_device_mapping(self):
        fabric = _fabric_info(_LegacyFabricInfo)
        with patch.object(cuda_vmm_utils, "_nvml_handle_for_device") as resolve:
            self.assertEqual(_query_clique(fabric), (_CLUSTER_UUID, _CLIQUE_ID))
            resolve.assert_called_once_with(SimpleNamespace(index=0))

    def test_binary_uuid_preserves_all_bytes(self):
        """c_char UUID access must not truncate at leading or interior NULs."""
        for fabric_type in (_CharFabricInfo, _UbyteFabricInfo):
            with self.subTest(fabric_type=fabric_type.__name__):
                fabric = _fabric_info(fabric_type)
                if fabric_type is _CharFabricInfo:
                    self.assertEqual(fabric.clusterUuid, b"")
                self.assertEqual(_query_clique(fabric), (_CLUSTER_UUID, _CLIQUE_ID))

    def test_populated_uuid_does_not_use_hostname_across_hosts(self):
        """A raw16 UUID stays rack-wide even when its first bytes are NUL."""
        for fabric_type in (_CharFabricInfo, _UbyteFabricInfo):
            with self.subTest(fabric_type=fabric_type.__name__):
                clique = _query_clique(_fabric_info(fabric_type))
                self.assertEqual(clique, (_CLUSTER_UUID, _CLIQUE_ID))
                result, gethostname, gather = _one_clique_query(
                    clique, [(_CLUSTER_UUID, _CLIQUE_ID)]
                )
                self.assertTrue(result)
                gethostname.assert_not_called()
                self.assertEqual(gather.call_args.args[1], clique)

    def test_zero_uuid_clique_is_host_scoped(self):
        """A repeated zero-UUID clique ID must not join distinct HGX hosts."""
        for fabric_type in (_CharFabricInfo, _UbyteFabricInfo):
            for peer_hostname, expected in (("node-a", True), ("node-b", False)):
                with self.subTest(
                    fabric_type=fabric_type.__name__, peer_hostname=peer_hostname
                ):
                    clique = _query_clique(
                        _fabric_info(fabric_type, cluster_uuid=bytes(16))
                    )
                    self.assertEqual(clique, (bytes(16), _CLIQUE_ID))
                    result, gethostname, gather = _one_clique_query(
                        clique,
                        [(bytes(16), _CLIQUE_ID, peer_hostname)],
                        local_hostname="node-a",
                    )
                    self.assertIs(result, expected)
                    gethostname.assert_called_once_with()
                    self.assertEqual(
                        gather.call_args.args[1],
                        (bytes(16), _CLIQUE_ID, "node-a"),
                    )

    def test_failed_local_query_still_gathers_peer_results(self):
        """Every rank gathers independently, and one missing clique vetoes a group."""
        result, gethostname, gather = _one_clique_query(
            None, [(_CLUSTER_UUID, _CLIQUE_ID)], local_hostname="node-a"
        )
        self.assertFalse(result)
        gethostname.assert_not_called()
        gather.assert_called_once()
        self.assertEqual(
            gather.call_args.args[:2],
            ([None, (_CLUSTER_UUID, _CLIQUE_ID)], None),
        )

    def test_noncompleted_state_returns_none(self):
        for fabric_type in (_CharFabricInfo, _UbyteFabricInfo):
            with self.subTest(fabric_type=fabric_type.__name__):
                fabric = _fabric_info(fabric_type, state=2)
                self.assertIsNone(_query_clique(fabric))

    def test_nvml_error_status_returns_none(self):
        for fabric_type in (_CharFabricInfo, _UbyteFabricInfo):
            with self.subTest(fabric_type=fabric_type.__name__):
                fabric = _fabric_info(fabric_type, status=1)
                self.assertIsNone(_query_clique(fabric))

    def test_simple_mock_uses_bytes_fallback(self):
        fabric = SimpleNamespace(
            clusterUuid=_CLUSTER_UUID,
            status=0,
            partitionId=_CLIQUE_ID,
            state=3,
        )
        self.assertEqual(_query_clique(fabric), (_CLUSTER_UUID, _CLIQUE_ID))

    def test_invalid_uuid_length_returns_none(self):
        fabric = SimpleNamespace(
            clusterUuid=b"\x00",
            status=0,
            partitionId=_CLIQUE_ID,
            state=3,
        )
        self.assertIsNone(_query_clique(fabric))


class TestGpuFabricReadiness(CustomTestCase):
    def test_readiness_separates_mnnvl_from_local_zero_uuid_fabric(self):
        cases = (
            (_CLUSTER_UUID, 3, 0, True),
            (bytes(16), 3, 0, False),
            (_CLUSTER_UUID, 2, 0, False),
            (_CLUSTER_UUID, 3, 1, False),
        )
        for fabric_type in (_CharFabricInfo, _UbyteFabricInfo):
            for cluster_uuid, state, status, expected in cases:
                with self.subTest(
                    fabric_type=fabric_type.__name__,
                    cluster_uuid=cluster_uuid,
                    state=state,
                    status=status,
                ):
                    fabric = _fabric_info(
                        fabric_type,
                        cluster_uuid=cluster_uuid,
                        state=state,
                        status=status,
                    )
                    self.assertIs(_query_readiness(fabric), expected)

    def test_readiness_is_false_when_nvml_is_unavailable(self):
        with patch.object(cuda_vmm_utils, "pynvml", None):
            self.assertFalse(
                cuda_vmm_utils.is_gpu_fabric_ready(SimpleNamespace(index=0))
            )

    def test_readiness_is_false_when_nvml_init_fails(self):
        pynvml = Mock()
        pynvml.nvmlInit.side_effect = RuntimeError("NVML unavailable")
        with patch.object(cuda_vmm_utils, "pynvml", pynvml):
            self.assertFalse(
                cuda_vmm_utils.is_gpu_fabric_ready(SimpleNamespace(index=0))
            )
        pynvml.nvmlShutdown.assert_not_called()


if __name__ == "__main__":
    unittest.main()

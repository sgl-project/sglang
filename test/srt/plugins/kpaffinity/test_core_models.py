# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
from __future__ import annotations

import unittest

from sglang.srt.plugins.kpaffinity.core.errors import PluginContractError
from sglang.srt.plugins.kpaffinity.core.identity import affinity_snapshot_fingerprint
from sglang.srt.plugins.kpaffinity.core.models import (
    BatchAffinityResult,
    BatchStatus,
    DeviceContext,
    DeviceMapping,
    DeviceResolution,
    ProbeResult,
    ProbeStatus,
)
from sglang.srt.plugins.kpaffinity.topology.models import AffinityResult, ResultStatus


def _resolution(bindable: bool = True) -> DeviceResolution:
    context = DeviceContext(framework="sglang", logical_device_id=0)
    mapping = DeviceMapping(logical_device_id=0, pci_bdf="0000:c1:00.0", source="test")
    affinity = AffinityResult(
        input_bdf="0000:c1:00.0",
        normalized_bdf="0000:c1:00.0",
        device_mapping_source="test",
        status=ResultStatus.SUCCESS if bindable else ResultStatus.FAILED,
        numa_node=6,
        target_cpus=frozenset({1, 2}) if bindable else frozenset(),
    )
    return DeviceResolution(context=context, mapping=mapping, affinity=affinity)


class ProbeResultDefaultsTest(unittest.TestCase):
    def test_default_probe_status_is_no_match(self) -> None:
        result = ProbeResult(provider="test")

        self.assertIs(result.status, ProbeStatus.NO_MATCH)
        self.assertIs(result.supported, False)

    def test_explicit_match_status_sets_supported(self) -> None:
        result = ProbeResult(provider="test", status=ProbeStatus.MATCH)

        self.assertIs(result.supported, True)


class ResolutionModelTest(unittest.TestCase):
    def test_device_resolution_bindable_follows_affinity(self) -> None:
        self.assertTrue(_resolution().bindable)
        self.assertFalse(_resolution(bindable=False).bindable)

    def test_batch_result_rejects_more_results_than_devices(self) -> None:
        with self.assertRaises(PluginContractError) as captured:
            BatchAffinityResult(
                ordered_results=(_resolution(), _resolution()),
                expected_device_count=1,
                visibility_fingerprint="fp",
                committable=False,
                status=BatchStatus.MAPPING_FAILED,
            )

        self.assertEqual(captured.exception.code, "BATCH_RESULT_INVALID")

    def test_batch_result_bindable_and_serializable(self) -> None:
        result = BatchAffinityResult(
            ordered_results=(_resolution(),),
            expected_device_count=1,
            visibility_fingerprint="fp",
            committable=True,
        )

        self.assertTrue(result.bindable)
        payload = result.to_dict()
        self.assertEqual(payload["status"], "committable")
        mapping = payload["ordered_results"][0]["mapping"]
        self.assertEqual(mapping["pci_bdf"], "0000:c1:00.0")


class SnapshotFingerprintTest(unittest.TestCase):
    def test_fingerprint_covers_mapping_and_affinity_evidence(self) -> None:
        mapping = _resolution().mapping
        resolutions = (_resolution(),)

        first = affinity_snapshot_fingerprint((mapping,), resolutions)
        second = affinity_snapshot_fingerprint(
            (mapping,), resolutions, metadata={"phase": "commit"}
        )

        self.assertRegex(first, r"^[0-9a-f]{64}$")
        self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()

"""DeepEP SM10.0 intranode topology gating and collective short-circuit tests. CPU only."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.layers.moe.token_dispatcher import deepep
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeGroup:
    def __init__(self, world_size: int):
        self._world_size = world_size

    def size(self) -> int:
        return self._world_size


def _make_config(explicit: bool = False) -> deepep.DeepEPConfig:
    cfg = deepep.DeepEPConfig.__new__(deepep.DeepEPConfig)
    cfg.explicit = explicit
    cfg.normal_dispatch_config = "explicit_d" if explicit else None
    cfg.normal_combine_config = "explicit_c" if explicit else None
    cfg.num_sms = 24 if explicit else 20
    return cfg


class TestDeepEPSM100Topology(CustomTestCase):
    def setUp(self):
        deepep._SINGLE_HOST_B200_TP_GROUPS.clear()

    def tearDown(self):
        deepep._SINGLE_HOST_B200_TP_GROUPS.clear()

    def _run_resolve(
        self,
        *,
        group_size: int = 8,
        enable_normal: bool = True,
        major: int = 10,
        minor: int = 0,
        sm_count: int = 148,
        tbo: bool = False,
        explicit: bool = False,
        is_npu: bool = False,
        is_hip: bool = False,
        host: tuple[str, str] = ("host0", "boot0"),
        entries: list[object] | None = None,
        cfg: deepep.DeepEPConfig | None = None,
    ):
        cfg = cfg if cfg is not None else _make_config(explicit=explicit)
        group = _FakeGroup(group_size)
        props = SimpleNamespace(
            major=major, minor=minor, multi_processor_count=sm_count
        )
        captured: list[object] = []

        def fake_gather(out, obj, group=None):
            captured.append(obj)
            fill = entries if entries is not None else [obj] * group_size
            for idx, item in enumerate(fill):
                out[idx] = item

        with (
            patch.object(deepep, "_is_npu", is_npu),
            patch.object(deepep, "is_hip", return_value=is_hip),
            patch.object(deepep, "is_tbo_enabled", return_value=tbo),
            patch.object(deepep, "_host_identity", return_value=host),
            patch.object(deepep.torch.cuda, "current_device", return_value=0),
            patch.object(
                deepep.torch.cuda,
                "get_device_properties",
                return_value=props,
            ),
            patch.object(
                deepep,
                "Config",
                create=True,
                side_effect=lambda *args: ("cfg", args),
            ),
            patch.object(deepep.dist, "get_rank", return_value=0),
            patch.object(
                deepep.dist, "all_gather_object", side_effect=fake_gather
            ) as gather,
        ):
            cfg.resolve_topology(group, enable_normal=enable_normal)
        return cfg, gather, captured

    def test_group_wide_ineligible_cases_skip_all_gather(self):
        cases = (
            ("tp4", dict(group_size=4)),
            ("low_latency_only", dict(enable_normal=False)),
            ("tbo_enabled", dict(tbo=True)),
            ("explicit_config", dict(explicit=True)),
            ("npu", dict(is_npu=True)),
            ("hip", dict(is_hip=True)),
        )
        for name, kwargs in cases:
            with self.subTest(name=name):
                cfg, gather, _ = self._run_resolve(**kwargs)
                gather.assert_not_called()
                expected_sms = 24 if kwargs.get("explicit") else 20
                self.assertEqual(cfg.num_sms, expected_sms)

    def test_local_device_ineligible_cases_still_participate_in_gather(self):
        cases = (
            ("hopper_sm90", dict(major=9, minor=0)),
            ("sm120_blackwell_pcie", dict(major=12, minor=0)),
            ("too_few_sms_sm100", dict(major=10, minor=0, sm_count=108)),
            ("too_few_sms_sm103", dict(major=10, minor=3, sm_count=108)),
        )
        for name, kwargs in cases:
            with self.subTest(name=name):
                cfg, gather, captured = self._run_resolve(**kwargs)
                gather.assert_called_once()
                self.assertEqual(captured, [(("host0", "boot0"), None)])
                self.assertEqual(cfg.num_sms, 20)
                self.assertIsNone(cfg.normal_dispatch_config)
                self.assertIsNone(cfg.normal_combine_config)

    def test_sm103_single_host_selects_80_sms_with_64_slot_nvl_buffer(self):
        cfg, gather, captured = self._run_resolve(major=10, minor=3, sm_count=148)
        gather.assert_called_once()
        self.assertEqual(captured, [(("host0", "boot0"), (10, 3))])
        self.assertEqual(cfg.num_sms, 80)
        self.assertEqual(cfg.normal_dispatch_config, ("cfg", (80, 12, 64, 6, 128)))
        self.assertEqual(cfg.normal_combine_config, ("cfg", (80, 6, 64, 6, 128)))

    def test_heterogeneous_b200_and_b300_tp8_group_all_ranks_gather_and_fallback(self):
        cases = (
            (
                "split_hosts_b200_b300",
                [dict(host=("h0", "b0"), major=10, minor=0, sm_count=148)] * 4
                + [dict(host=("h1", "b1"), major=10, minor=3, sm_count=148)] * 4,
            ),
            (
                "same_host_mixed_gpus",
                [dict(host=("h0", "b0"), major=10, minor=0, sm_count=148)] * 4
                + [dict(host=("h0", "b0"), major=10, minor=3, sm_count=148)] * 4,
            ),
        )
        for name, rank_specs in cases:
            with self.subTest(name=name):
                local_entries: list[object] = []
                for spec in rank_specs:
                    deepep._SINGLE_HOST_B200_TP_GROUPS.clear()
                    _, gather, captured = self._run_resolve(**spec)
                    gather.assert_called_once()
                    local_entries.append(captured[0])
                self.assertEqual(
                    [entry[1] for entry in local_entries],
                    [(10, 0)] * 4 + [(10, 3)] * 4,
                )

                for spec in rank_specs:
                    deepep._SINGLE_HOST_B200_TP_GROUPS.clear()
                    cfg, gather, _ = self._run_resolve(entries=local_entries, **spec)
                    gather.assert_called_once()
                    self.assertEqual(cfg.num_sms, 20)
                    self.assertIsNone(cfg.normal_dispatch_config)
                    self.assertIsNone(cfg.normal_combine_config)

    def test_low_latency_first_does_not_block_later_normal_resolve(self):
        cfg = _make_config()
        _, gather_ll, _ = self._run_resolve(cfg=cfg, enable_normal=False)
        gather_ll.assert_not_called()
        self.assertEqual(cfg.num_sms, 20)

        _, gather_normal, captured = self._run_resolve(cfg=cfg, enable_normal=True)
        gather_normal.assert_called_once()
        self.assertEqual(captured, [(("host0", "boot0"), (10, 0))])
        self.assertEqual(cfg.num_sms, 64)

    def test_sm100_single_vs_multi_host_and_missing_boot_id(self):
        cfg_ok, gather_ok, _ = self._run_resolve()
        gather_ok.assert_called_once()
        self.assertEqual(cfg_ok.num_sms, 64)

        deepep._SINGLE_HOST_B200_TP_GROUPS.clear()
        cfg_multi, gather_multi, _ = self._run_resolve(
            entries=[(("h0", "b0"), (10, 0))] * 4 + [(("h1", "b1"), (10, 0))] * 4
        )
        gather_multi.assert_called_once()
        self.assertEqual(cfg_multi.num_sms, 20)
        self.assertIsNone(cfg_multi.normal_dispatch_config)

        deepep._SINGLE_HOST_B200_TP_GROUPS.clear()
        cfg_noboot, gather_noboot, _ = self._run_resolve(host=("h0", ""))
        gather_noboot.assert_called_once()
        self.assertEqual(cfg_noboot.num_sms, 20)

        deepep._SINGLE_HOST_B200_TP_GROUPS.clear()
        cfg_malformed, gather_malformed, _ = self._run_resolve(
            entries=[(("h0", "b0"), (10, 0))] * 7 + [("bad-entry",)]
        )
        gather_malformed.assert_called_once()
        self.assertEqual(cfg_malformed.num_sms, 20)
        self.assertIsNone(cfg_malformed.normal_dispatch_config)


if __name__ == "__main__":
    unittest.main()

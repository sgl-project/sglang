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
        deepep._SINGLE_HOST_TP_GROUPS.clear()

    def tearDown(self):
        deepep._SINGLE_HOST_TP_GROUPS.clear()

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
        hosts: list[tuple[str, str]] | None = None,
        cfg: deepep.DeepEPConfig | None = None,
    ):
        cfg = cfg if cfg is not None else _make_config(explicit=explicit)
        group = _FakeGroup(group_size)
        props = SimpleNamespace(
            major=major, minor=minor, multi_processor_count=sm_count
        )
        host_list = hosts if hosts is not None else [("host0", "boot0")] * group_size

        def fake_gather(out, _obj, group=None):
            for idx, item in enumerate(host_list):
                out[idx] = item

        with (
            patch.object(deepep, "_is_npu", False),
            patch.object(deepep, "is_hip", return_value=False),
            patch.object(deepep, "is_tbo_enabled", return_value=tbo),
            patch.object(deepep.torch.cuda, "current_device", return_value=0),
            patch.object(
                deepep.torch.cuda,
                "get_device_properties",
                return_value=props,
            ),
            patch.object(
                deepep,
                "Config",
                side_effect=lambda *args: ("cfg", args),
            ),
            patch.object(deepep.dist, "get_rank", return_value=0),
            patch.object(
                deepep.dist, "all_gather_object", side_effect=fake_gather
            ) as gather,
        ):
            cfg.resolve_topology(group, enable_normal=enable_normal)
        return cfg, gather

    def test_ineligible_cases_skip_all_gather(self):
        cases = (
            ("tp4", dict(group_size=4)),
            ("low_latency_only", dict(enable_normal=False)),
            ("b300_sm103", dict(major=10, minor=3)),
            ("hopper_sm90", dict(major=9, minor=0)),
            ("tbo_enabled", dict(tbo=True)),
            ("explicit_config", dict(explicit=True)),
            ("too_few_sms", dict(sm_count=108)),
        )
        for name, kwargs in cases:
            with self.subTest(name=name):
                cfg, gather = self._run_resolve(**kwargs)
                gather.assert_not_called()
                expected_sms = 24 if kwargs.get("explicit") else 20
                self.assertEqual(cfg.num_sms, expected_sms)

    def test_low_latency_first_does_not_block_later_normal_resolve(self):
        cfg = _make_config()
        _, gather_ll = self._run_resolve(cfg=cfg, enable_normal=False)
        gather_ll.assert_not_called()
        self.assertEqual(cfg.num_sms, 20)

        _, gather_normal = self._run_resolve(cfg=cfg, enable_normal=True)
        gather_normal.assert_called_once()
        self.assertEqual(cfg.num_sms, 64)

    def test_sm100_single_vs_multi_host_and_missing_boot_id(self):
        cfg_ok, gather_ok = self._run_resolve()
        gather_ok.assert_called_once()
        self.assertEqual(cfg_ok.num_sms, 64)

        cfg_multi, gather_multi = self._run_resolve(
            hosts=[("h0", "b0")] * 4 + [("h1", "b1")] * 4
        )
        gather_multi.assert_called_once()
        self.assertEqual(cfg_multi.num_sms, 20)
        self.assertIsNone(cfg_multi.normal_dispatch_config)

        cfg_noboot, gather_noboot = self._run_resolve(hosts=[("h0", "")] * 8)
        gather_noboot.assert_called_once()
        self.assertEqual(cfg_noboot.num_sms, 20)


if __name__ == "__main__":
    unittest.main()

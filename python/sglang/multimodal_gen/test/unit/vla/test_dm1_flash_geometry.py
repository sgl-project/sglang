# SPDX-License-Identifier: Apache-2.0
"""DM1-Flash kinematics, TCP restoration, damped-LS IK parity, and Numba consistency."""

import importlib.util
import math
import sys

import numpy as np
import pytest

from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import DM1_FLASH_ROBOTS
from sglang.multimodal_gen.runtime.models.vlas import (
    dm1_flash_geometry,
    dm1_flash_ik,
)
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_geometry import (
    ACTION_OFFSETS,
    ACTION_WIDTH,
    CHUNK_SIZE,
    RobotObservation,
    calibration_digest,
    robot_metadata,
)

_SO101_CALIBRATION = {
    "shoulder_pan": {"drive_mode": 0, "range_min": 702, "range_max": 3256},
    "shoulder_lift": {"drive_mode": 0, "range_min": 850, "range_max": 3241},
    "elbow_flex": {"drive_mode": 0, "range_min": 842, "range_max": 3055},
    "wrist_flex": {"drive_mode": 0, "range_min": 989, "range_max": 3188},
    "wrist_roll": {"drive_mode": 0, "range_min": 0, "range_max": 4095},
    "gripper": {"drive_mode": 0, "range_min": 1359, "range_max": 3523},
}
_SO101_CAL_SHA256 = "730dee3ec50c78fbae1a7c5d1e446c59f98cfc1fd397906fd6c9af68534dcca4"

_SAMPLE_JOINTS = {
    "dosw1": (
        "radians",
        [0, -1, 1.25, 0, 0.45, 0.1, 0.035, 0, -1, 1.25, 0, 0.45, 0.1, 0.035],
    ),
    "aloha": (
        "radians",
        [0, 0.9, -1, 0.1, 0.25, -0.1, 0.05, 0, 0.9, -1, 0.1, 0.25, -0.1, 0.05],
    ),
    "yam": (
        "radians",
        [0.1, 1.2, 1.5, 0.2, 0.3, -0.2, 0.4, -0.2, 0.9, 1.3, -0.1, -0.2, 0.3, 0.7],
    ),
    "nexarm": ("radians", [0, 0.2, -0.5, 0.6, 0, 0.5]),
    "franka": ("radians", [0, -0.785, 0, -2.356, 0, 1.57, 0.785, 0.5]),
    "so101_nexarm": (
        "mixed",
        [0, -10, 15, 10, 5, 30, 0, 0.2, -0.5, 0.6, 0, 0.5],
    ),
    "so101": ("lerobot_degrees", [40.0, -21.0, 45.0, 79.0, -38.0, 40.0]),
    "arx5": (
        "radians",
        [
            0.21,
            1.24,
            1.27,
            0.15,
            0.31,
            -0.25,
            0.033,
            -0.1,
            1.05,
            1.33,
            0.18,
            0.21,
            -0.33,
            0.048,
        ],
    ),
    "piperx": (
        "radians",
        [
            0.0,
            0.82,
            -1.25,
            0.17,
            0.3,
            -0.15,
            0.023,
            0.1,
            0.92,
            -1.3,
            0.14,
            0.23,
            -0.1,
            0.037,
        ],
    ),
}

# Pinned FK anchor and step-50 IK targets against Dexinf Rust for key arm topologies.
_GOLDEN_TCP = {
    "piperx": [
        0.291176916598,
        -0.052377983363,
        0.592792869919,
        -0.095343144184,
        -0.321341185822,
        -0.322037002223,
        0.023,
        0.329742920808,
        -0.007524948985,
        0.592989013321,
        -0.045227883819,
        -0.316021241340,
        -0.144809054469,
        0.037,
    ],
    "franka": [
        0.306727526100,
        0.0,
        0.405181704291,
        -1.759490867688,
        0.729123391779,
        1.761251238888,
        0.5,
    ],
    "so101_nexarm": [
        0.363862090608,
        -0.000698528124,
        0.176917618154,
        -1.599308329312,
        0.202568012113,
        0.210555836176,
        0.3,
        0.271783066068,
        -1e-6,
        0.156983946220,
        0.0,
        0.3,
        0.0,
        0.5,
    ],
    "arx5": [
        0.408134724894,
        0.033426234193,
        0.455122182406,
        -0.202875815356,
        -0.160493704688,
        -0.120838555058,
        0.033,
        0.315775880970,
        -0.067342485306,
        0.556208491936,
        -0.296158758324,
        -0.406364205339,
        -0.377507498646,
        0.048,
    ],
}


def _relative_actions(scale: float = 1.0) -> list[list[float]]:
    deltas = (
        (0.003, -0.0033, 0.0051, 0.009, -0.003, 0.01, 0.08),
        (-0.008, 0.003, 0.0032, -0.012, -0.008, 0.0033, -0.075),
    )
    rows = []
    for step in range(1, CHUNK_SIZE + 1):
        ratio = scale * float(step) / float(CHUNK_SIZE)
        row = [0.0] * ACTION_WIDTH
        for offset, vec in zip(ACTION_OFFSETS, deltas):
            for k, val in enumerate(vec):
                row[offset + k] = float(np.float32(val * ratio))
        rows.append(row)
    return rows


@pytest.mark.parametrize("robot", DM1_FLASH_ROBOTS)
def test_all_nine_robots_fk_tcp_and_ik_round_trip(robot):
    units, joints = _SAMPLE_JOINTS[robot]
    obs = RobotObservation(robot, joints, "joint", "joint", joint_units=units)
    if robot in _GOLDEN_TCP:
        assert obs.tcp_anchor() == pytest.approx(_GOLDEN_TCP[robot], abs=1e-10)

    tcp = obs.restore_tcp(_relative_actions(1.0))
    plan = obs.plan_joint(tcp)
    assert plan.hold_steps == 0
    assert plan.policy_steps == 50.0
    reached = RobotObservation(
        robot, plan.response[49], "joint", "joint", joint_units=units
    ).tcp_anchor()
    for idx, arm in enumerate(obs.arms):
        pos_err = math.dist(
            reached[idx * 7 : idx * 7 + 3], tcp[49][idx * 7 : idx * 7 + 3]
        )
        assert pos_err <= arm.model.position_tolerance_m
    assert robot_metadata(robot)["robot"] == robot


def test_franka_rpy_yam_grasp_site_arx5_eef_and_so101_calibration():
    franka_rpy = [
        0.30691252606944747,
        0.0,
        0.5901816117913069,
        9.424071135470376,
        0.0007073882102643925,
        -7.068185557179549,
        0.5,
    ]
    eef_out = RobotObservation(
        "franka", franka_rpy, "eef", "eef", franka_rpy=True
    ).restore(_relative_actions(1.0))
    assert eef_out[49] == pytest.approx(
        [
            0.30733865540953303,
            0.0068478902004204655,
            0.5871711017907435,
            9.41405138872032,
            0.00365589690207746,
            -7.07720254035358,
            0.5799999982118607,
        ],
        abs=1e-10,
    )

    yam_joints = _SAMPLE_JOINTS["yam"][1]
    yam_eef = [
        0.3621233241995033,
        -0.017886550292030328,
        0.6082030690688277,
        -0.7925744604925377,
        0.9683202676587849,
        -1.6388364319147715,
        0.4,
        0.3008925664970441,
        -0.02403314673121293,
        0.5455599451823957,
        -0.8469920729336334,
        1.0677079117099169,
        -1.1281019062144035,
        0.7,
    ]
    obs_yam = RobotObservation(
        "yam", yam_eef, "eef", "eef", yam_joint_values=yam_joints
    )
    assert obs_yam.eef_frame() == ["i2rt_grasp_site", "i2rt_grasp_site"]
    bad_yam = list(yam_eef)
    bad_yam[0] += 0.005
    with pytest.raises(ValueError, match="disagree"):
        RobotObservation("yam", bad_yam, "eef", "eef", yam_joint_values=yam_joints)

    arx_eef = [
        0.4065961929957331,
        0.03358799696765914,
        0.45485450274327227,
        -0.20287581535561292,
        -0.16049370468806387,
        -0.12083855505776608,
        0.033,
        0.3144395289469968,
        -0.06687948888089595,
        0.5555268046318584,
        -0.2961587583236317,
        -0.40636420533874595,
        -0.3775074986460031,
        0.048,
    ]
    assert RobotObservation(
        "arx5", arx_eef, "eef", "tcp"
    ).tcp_anchor() == pytest.approx(_GOLDEN_TCP["arx5"], abs=1e-10)

    assert calibration_digest(_SO101_CALIBRATION) == _SO101_CAL_SHA256
    obs_so = RobotObservation(
        "so101",
        [40.0, -21.0, 45.0, 79.0, -38.0, 40.0],
        "joint",
        "joint",
        joint_units="lerobot_normalized",
        calibration=_SO101_CALIBRATION,
    )
    assert obs_so.calibration_sha256 == _SO101_CAL_SHA256
    plan_so = obs_so.plan_joint(obs_so.restore_tcp(_relative_actions(1.0)))
    assert plan_so.response[49] == pytest.approx(
        [40.618149, -17.638191, 43.508368, 76.857945, -37.906270, 48.0], abs=1e-5
    )


def test_piperx_ik_hold_steps_and_invalid_state_rejections():
    obs = RobotObservation("piperx", _SAMPLE_JOINTS["piperx"][1], "joint", "joint")
    big_deltas = (
        (0.030, -0.033, 0.051, 0.09, -0.03, 0.1, 1.2),
        (-0.08, 0.03, 0.032, -0.12, -0.08, 0.033, -0.75),
    )
    rows = []
    for i in range(1, CHUNK_SIZE + 1):
        p = float(i) / float(CHUNK_SIZE)
        row = [0.0] * ACTION_WIDTH
        for offset, vec in zip(ACTION_OFFSETS, big_deltas):
            for k, val in enumerate(vec):
                row[offset + k] = float(np.float32(p * val) * np.float32(10.0))
        rows.append(row)
    hold = obs.plan_joint(obs.restore_tcp(rows))
    assert hold.hold_steps == 20
    assert hold.policy_steps == 11.78125
    assert all(r == hold.response[49] for r in hold.response[30:])

    bad_nan = list(_SAMPLE_JOINTS["piperx"][1])
    bad_nan[1] = math.nan
    with pytest.raises(ValueError):
        RobotObservation("piperx", bad_nan, "joint", "joint")
    with pytest.raises(ValueError):
        RobotObservation("piperx", [30.0] + _GOLDEN_TCP["piperx"][1:], "tcp", "tcp")


def test_joint_plan_without_numba_matches_compiled_plan(monkeypatch):
    """Joint planning must return the same plan where Numba is not installed."""
    obs = RobotObservation("piperx", _SAMPLE_JOINTS["piperx"][1], "joint", "joint")
    # A hundred times the golden motion makes the planner back off to partial steps.
    tcp = obs.restore_tcp(_relative_actions(100.0))
    compiled = obs.plan_joint(tcp)

    monkeypatch.setitem(sys.modules, "numba", None)
    spec = importlib.util.spec_from_file_location(
        "dm1_flash_ik_interpreted", dm1_flash_ik.__file__
    )
    interpreted = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(interpreted)
    assert interpreted.njit is None
    monkeypatch.setattr(
        dm1_flash_geometry, "solve_joint_plan", interpreted.solve_joint_plan
    )
    plan = obs.plan_joint(tcp)

    assert 0.0 < compiled.policy_steps < 50.0
    assert plan.policy_indices == compiled.policy_indices
    for row, expected in zip(plan.response, compiled.response):
        assert row == pytest.approx(expected, abs=1e-6)

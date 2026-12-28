# Copied and adapted from: https://github.com/dexmal/dexinf
# (runtime/crates/dexinf-runtime/src/adapters/dm1/geometry.rs and
# geometry/profiles.rs, Apache-2.0, ported from Rust to Python for SGLang).
# SPDX-License-Identifier: Apache-2.0
"""Robot kinematics, pose algebra, TCP restoration, and damped-LS IK for DM1-Flash.

Ported from dexmal/dexinf (Apache-2.0) to Python for SGLang. Fixed robot
kinematics parameters originate from dexbotic-open pinned URDF data and
DM1-Flash training tool-frame definitions across all nine robot profiles.
Distances are in metres, angles in radians, and quaternions in (w, x, y, z).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from typing import Any

import msgspec

from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    DM1_FLASH_SO101_MOTORS,
    DM1_FLASH_SO101_NEXARM_CALIBRATION_SHA256,
    dm1_flash_robot_cameras,
    dm1_flash_robot_width,
)
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_ik import (
    compose,
    conjugate,
    multiply,
    rotate,
    solve_joint_plan,
)

CHUNK_SIZE = 50
ACTION_WIDTH = 64
ACTION_OFFSETS = (7, 21)
CONTACT_FRAME = "canonical_contact_in_each_arm_base"
_COMPOSITE_SO101_SPANS = (2554.0, 2391.0, 2213.0, 2199.0, 4095.0)
_IK_ADVANCE_LEVELS = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)

ROBOT_SOURCES: dict[str, str] = {
    "dosw1": "dm05_dosw1_normal",
    "aloha": "dm05_aloha_normal",
    "yam": "molmoact2_bimanual_yam_real",
    "nexarm": "nexarm_real_1125",
    "franka": "roboarena_self_collection_v2",
    "so101_nexarm": "dm05_armnet_bimanual_so101_human",
    "so101": "dm05_so101_self_collection",
    "arx5": "simulation_robodojo_real_arx_x5",
    "piperx": "simulation_robodojo_real_piper_x",
}


def canonical_robot_name(name: str) -> str:
    lowered = name.strip().lower()
    aliases = {
        "dm05_dosw1": "dosw1",
        "dos_w1": "dosw1",
        "dos w1": "dosw1",
        "dm05_aloha": "aloha",
        "dm05_so101": "so101",
    }
    return aliases.get(lowered, lowered)


# Position xyz then rotation wxyz.
Pose = tuple[float, float, float, float, float, float, float]

_X, _Y, _Z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
_IDENTITY = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)


def _norm(vec: Sequence[float]) -> float:
    return math.hypot(vec[0], math.hypot(vec[1], vec[2]))


def _scale(vec: Sequence[float], factor: float) -> tuple[float, float, float]:
    return (vec[0] * factor, vec[1] * factor, vec[2] * factor)


def _axis_angle(axis: Sequence[float], angle: float) -> tuple[float, ...]:
    return (math.cos(0.5 * angle), *_scale(axis, math.sin(0.5 * angle)))


def _from_vector(vec: Sequence[float]) -> tuple[float, ...]:
    angle = _norm(vec)
    if angle < 1e-8:
        a2 = angle * angle
        return (1.0 - a2 / 8.0, *_scale(vec, 0.5 - a2 / 48.0))
    return _axis_angle(_scale(vec, 1.0 / angle), angle)


def _from_rpy(rpy: Sequence[float]) -> tuple[float, ...]:
    roll, pitch, yaw = rpy
    return multiply(
        multiply(_axis_angle(_Z, yaw), _axis_angle(_Y, pitch)), _axis_angle(_X, roll)
    )


def _rotation_vector(rotation: Sequence[float]) -> tuple[float, float, float]:
    w, *vec = rotation
    # Pick the principal rotation with a deterministic sign at exactly pi.
    leading = w or next((comp for comp in vec if comp), 0.0)
    sign = -1.0 if leading < 0.0 else 1.0
    length = _norm(vec)
    if length < 1e-8:
        return _scale(vec, 2.0 * sign)
    return _scale(vec, sign * 2.0 * math.atan2(length, abs(w)) / length)


def _nearest_rpy(
    rotation: Sequence[float], previous: Sequence[float]
) -> tuple[float, float, float]:
    r0, r1, r2 = (rotate(rotation, axis) for axis in (_X, _Y, _Z))
    horizontal = math.hypot(r0[0], r0[1])
    pitch = math.atan2(-r0[2], horizontal)
    sign_p = 1.0 if pitch >= 0.0 else -1.0
    if horizontal < 1e-7:
        principal = (math.atan2(r1[0], r1[1]) * sign_p, pitch, 0.0)
    else:
        principal = (math.atan2(r1[2], r2[2]), pitch, math.atan2(r0[1], r0[0]))

    def lift(branch: Sequence[float]) -> tuple[float, ...]:
        return tuple(
            angle + math.tau * round((prior - angle) / math.tau)
            for angle, prior in zip(branch, previous)
        )

    def score(angles: Sequence[float]) -> float:
        a, b, c = (angle - prior for angle, prior in zip(angles, previous))
        return a**2 + b**2 + c**2

    a = lift(principal)
    b = lift((principal[0] + math.pi, math.pi - principal[1], principal[2] + math.pi))
    result = a if score(a) <= score(b) else b
    if abs(math.cos(pitch)) < 1e-10:
        prior = previous[0] - sign_p * previous[2]
        inv = principal[0] + math.tau * round((prior - principal[0]) / math.tau)
        adjust = (inv - prior) * 0.5
        c = (previous[0] + adjust, a[1], previous[2] - sign_p * adjust)
        if score(c) < score(result):
            result = c
    return result


def _values(target: Sequence[float], opening_range: float) -> list[float]:
    # A pose row ends in the gripper opening.
    return [*target[:3], *_rotation_vector(target[3:7]), target[7] * opening_range]


def _chain(
    links: Sequence[Sequence[float]], angles: Sequence[float], *tail: Pose
) -> Pose:
    position, rotation = _IDENTITY[:3], _IDENTITY[3:]
    for link, angle in zip(links, angles):
        position, rotation = compose(position, rotation, link)
        rotation = multiply(rotation, _axis_angle(link[7:10], angle))
    for pose in tail:
        position, rotation = compose(position, rotation, pose)
    return (*position, *rotation)


def _pose(
    pos: tuple[float, float, float], quat: tuple[float, float, float, float]
) -> Pose:
    return (*pos, *quat)


def _j(
    pos: tuple[float, float, float],
    quat: tuple[float, float, float, float],
    axis: tuple[float, float, float],
    bounds: tuple[float, float],
) -> tuple[float, ...]:
    return (*pos, *quat, *axis, *bounds)


class ArmModel(msgspec.Struct, frozen=True, kw_only=True):
    name: str
    # Rows of origin xyz, origin wxyz, axis xyz, lower and upper limit.
    joints: tuple[tuple[float, ...], ...]
    end_from_joint: Pose = _IDENTITY
    flange_from_contact: Pose
    native_link: str
    base_link: str = "base_link"
    frame_key: str
    calibration_kind: str | None = None
    axis_convention: str | None = None
    # A range of 1.0 is a unitless opening fraction, any other range is metres.
    tcp_gripper_max: float = 1.0
    joint_step_rad: float = 0.08
    position_tolerance_m: float = 0.003
    rotation_tolerance_rad: float = 0.05

    @property
    def tcp_gripper_unit(self) -> str:
        return "fraction" if self.tcp_gripper_max == 1.0 else "metres"


_DOSW1 = ArmModel(
    name="dosw1",
    joints=(
        _j(
            (0.0, 0.0, 0.1127), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (-3.1416, 2.0944)
        ),
        _j(
            (0.0, 0.0, 0.0),
            (
                -0.13586653143107544,
                -0.1358711302557462,
                0.6939313632833967,
                -0.6939298124821854,
            ),
            (0.0, 0.0, 1.0),
            (-2.9671, 0.17453),
        ),
        _j(
            (0.27009, 0.0, 0.0),
            (0.55806023303518, 0.0, 0.0, 0.829800443663849),
            (0.0, 0.0, 1.0),
            (-0.087266, 3.1416),
        ),
        _j(
            (0.0, 0.29015, 0.0),
            (
                -0.49999816339744835,
                0.4999999999966268,
                0.4999999999966268,
                0.5000018366025517,
            ),
            (0.0, 0.0, 1.0),
            (-3.0107, 3.0107),
        ),
        _j(
            (0.0, 0.0, 0.0),
            (0.7071054825112363, 0.7071080798594735, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (-1.7628, 1.7628),
        ),
        _j(
            (0.0, 0.0, 0.0),
            (-0.7071054825112363, 0.7071080798594735, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (-3.0107, 3.0107),
        ),
    ),
    end_from_joint=_pose(
        (0.0, 0.0, 0.2466),
        (
            0.49999816339744835,
            0.4999999999966268,
            -0.4999999999966268,
            0.5000018366025517,
        ),
    ),
    flange_from_contact=_pose((0.0049, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    native_link="end_link",
    frame_key="dosw1_play_g2",
    calibration_kind="nominal_mesh_geometry",
    tcp_gripper_max=0.07,
)

_ALOHA = ArmModel(
    name="aloha",
    joints=(
        _j((0.0, 0.0, 0.123), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (-2.618, 2.168)),
        _j(
            (0.0, 0.0, 0.0),
            (
                -0.04800843665857239,
                0.04801344301314855,
                0.7054761009125181,
                0.7054738622662738,
            ),
            (0.0, 0.0, 1.0),
            (0.0, 3.14),
        ),
        _j(
            (0.28503, 0.0, 0.0),
            (-0.6239962203797329, 0.0, 0.0, 0.7814273587172438),
            (0.0, 0.0, 1.0),
            (-2.967, 0.0),
        ),
        _j(
            (-0.021984, -0.25075, 0.0),
            (0.7071054825112363, 0.7071080798594735, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (-1.745, 1.745),
        ),
        _j(
            (0.0, 0.0, 0.0),
            (-0.7071054825112363, 0.7071080798594735, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (-1.22, 1.22),
        ),
        _j(
            (8.8259e-05, -0.091, 0.0),
            (0.7071054825112363, 0.7071080798594735, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (-2.0944, 2.0944),
        ),
    ),
    flange_from_contact=_pose(
        (0.0, 0.0, 0.1358),
        (-0.7071067811865475, 0.0, 0.7071067811865475, 0.0),
    ),
    native_link="link6",
    frame_key="piper_virtual",
    tcp_gripper_max=0.1,
)

_YAM = ArmModel(
    name="yam",
    joints=(
        _j(
            (-3.55271e-18, -1.05495e-18, 0.0631),
            (0.7071054825112363, 0.0, 0.0, 0.7071080798594735),
            (0.0, 0.0, 1.0),
            (-2.61799, 3.13),
        ),
        _j(
            (2.5e-05, -0.02, 0.0409),
            (
                0.49999816339744835,
                0.4999999999966268,
                0.5000018366025517,
                0.4999999999966268,
            ),
            (0.0, 0.0, 1.0),
            (0.0, 3.65),
        ),
        _j(
            (0.264, 0.0, 6.77626e-21),
            (
                -1.3267948966775328e-06,
                0.9999999999991198,
                3.944221267297394e-31,
                -6.31090052332282e-30,
            ),
            (0.0, 0.0, 1.0),
            (0.0, 3.13),
        ),
        _j(
            (-0.245, -0.0600003, -1.9984e-15),
            (1.0, -2.827355e-31, -5.7535e-14, 1.308588130075e-43),
            (0.0, 0.0, 1.0),
            (-1.5708, 1.5708),
        ),
        _j(
            (-0.0739968, -0.0395003, 2.44738e-05),
            (
                0.49999816339744835,
                -0.4999999999966268,
                0.4999999999966268,
                0.5000018366025517,
            ),
            (0.0, 0.0, 1.0),
            (-1.5708, 1.5708),
        ),
        _j(
            (-4.0742e-16, 0.0353, 0.0395),
            (
                -0.7071054825112363,
                0.7071080798594735,
                1.5217610767635065e-15,
                -1.7916145162751454e-15,
            ),
            (0.0, 0.0, 1.0),
            (-2.0944, 2.0944),
        ),
    ),
    flange_from_contact=_pose(
        (-3.8898e-05, -9.681e-05, 0.14707299999999998),
        (-0.5, 0.5, 0.5, 0.5),
    ),
    native_link="link_6",
    frame_key="yam_collection_linear4310",
    calibration_kind="nominal_linear4310_mesh_transfer",
    joint_step_rad=0.06,
)

_NEXARM = ArmModel(
    name="nexarm",
    joints=(
        _j(
            (0.00042383, 0.0, 0.071003),
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, -1.0),
            (-2.0943951024, 2.0933724484),
        ),
        _j(
            (-0.00041844, 0.03728, 0.039446),
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (-3.1400586728, 3.1415926536),
        ),
        _j(
            (0.0348, -0.01893, 0.22535),
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (-4.4442722382, 1.8378317024),
        ),
        _j(
            (0.027316, 0.0, -0.14239),
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (-1.8998350192, 4.3830492838),
        ),
        _j(
            (0.049832, -0.018351, -0.00031098),
            (1.0, 0.0, 0.0, 0.0),
            (0.9999816706801926, 0.0, -0.006054610115502604),
            (-2.0933724484, 2.0943951024),
        ),
    ),
    end_from_joint=_pose((0.035032, 0.0, -0.00022027), (1.0, 0.0, 0.0, 0.0)),
    flange_from_contact=_pose((0.04595012, 0.0, -0.00029905), (1.0, 0.0, 0.0, 0.0)),
    native_link="gripper_link",
    frame_key="nexarm_gripper_contact",
    calibration_kind="nominal_mesh_geometry",
    joint_step_rad=0.15,
    position_tolerance_m=0.005,
    rotation_tolerance_rad=0.35,
)

_FRANKA = ArmModel(
    name="franka",
    joints=(
        _j((0.0, 0.0, 0.333), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (-2.8973, 2.8973)),
        _j(
            (0.0, 0.0, 0.0),
            (0.7071067811865477, -0.7071067811865475, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (-1.7628, 1.7628),
        ),
        _j(
            (0.0, -0.316, 0.0),
            (0.7071067811865477, 0.7071067811865475, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (-2.8973, 2.8973),
        ),
        _j(
            (0.0825, 0.0, 0.0),
            (0.7071067811865477, 0.7071067811865475, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (-3.0718, -0.0698),
        ),
        _j(
            (-0.0825, 0.384, 0.0),
            (0.7071067811865477, -0.7071067811865475, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (-2.8973, 2.8973),
        ),
        _j(
            (0.0, 0.0, 0.0),
            (0.7071067811865477, 0.7071067811865475, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (-0.0175, 3.7525),
        ),
        _j(
            (0.088, 0.0, 0.0),
            (0.7071067811865477, 0.7071067811865475, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (-2.8973, 2.8973),
        ),
    ),
    end_from_joint=_pose((0.0, 0.0, 0.107), (1.0, 0.0, 0.0, 0.0)),
    flange_from_contact=_pose(
        (0.0, 0.0, 0.185),
        (-0.7071067811865475, 0.0, 0.7071067811865475, 0.0),
    ),
    native_link="panda_link8",
    base_link="panda_link0",
    frame_key="franka_robotiq_droid_axes",
    calibration_kind="estimated_mounting_geometry",
)

_PIPERX = ArmModel(
    name="piperx",
    joints=(
        _j(
            (0.0, 0.0, 0.123),
            (2.6794896585028633e-08, 0.0, 0.0, 0.9999999999999997),
            (0.0, 0.0, 1.0),
            (-2.6179938, 2.6179938),
        ),
        _j(
            (0.0, 0.0, 0.0),
            (
                0.7054776906589412,
                0.7054777121328968,
                -0.04797093868020739,
                0.04797097777198833,
            ),
            (0.0, 0.0, 1.0),
            (0.0, 3.1415926),
        ),
        _j(
            (0.28503, 0.0, 0.0),
            (0.15117460508505787, 0.0, 0.0, 0.9885070757346033),
            (0.0, 0.0, 1.0),
            (-2.9670597, 0.0),
        ),
        _j(
            (0.27364, 0.0, 0.0),
            (0.9991873758073309, 0.0, 0.0, 0.040306178524634466),
            (0.0, 0.0, 1.0),
            (-1.553343, 1.553343),
        ),
        _j(
            (0.07466, 0.0, 0.0),
            (
                0.5000000133974483,
                -0.4999999999999998,
                0.4999999999999998,
                0.49999998660255174,
            ),
            (0.0, 0.0, 1.0),
            (-1.553343, 1.553343),
        ),
        _j(
            (0.0, -0.035, 0.0),
            (0.7071067906599741, 0.707106771713121, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (-2.8797932657906435, 2.8797932657906435),
        ),
    ),
    flange_from_contact=_pose(
        (0.0, 0.0, 0.14223999999999998),
        (0.5, 0.5, -0.5, 0.5),
    ),
    native_link="link6",
    frame_key="piper_x_virtual",
    calibration_kind="estimated_mounting_geometry",
    tcp_gripper_max=0.07,
)

_ARX5 = ArmModel(
    name="arx5",
    joints=(
        _j((0.0, 0.0, 0.0603), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (-3.14, 2.618)),
        _j((0.02, 0.0, 0.0402), (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 3.14)),
        _j(
            (-0.264, 0.0, 0.0),
            (3.6732051033465744e-06, 0.9999999999932538, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 3.14),
        ),
        _j(
            (0.245, 0.0, -0.056),
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (-1.57079632679, 1.55),
        ),
        _j(
            (0.06575, -0.001, -0.0825),
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (-1.57, 1.57),
        ),
        _j(
            (0.02845, 0.0, 0.0825),
            (3.6732051033465744e-06, 0.9999999999932538, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (-1.57, 1.57),
        ),
    ),
    flange_from_contact=_pose((0.14657, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    native_link="link6",
    frame_key="robodojo_arx_x5_virtual",
    tcp_gripper_max=0.088,
)

_SO101 = ArmModel(
    name="so101",
    joints=(
        _j(
            (0.0388353, -8.97657e-09, 0.0624),
            (
                -1.760363785199545e-12,
                -1.326794896676365e-06,
                0.9999999999982396,
                1.326794896676365e-06,
            ),
            (0.0, 0.0, 1.0),
            (-1.91986, 1.91986),
        ),
        _j(
            (-0.0303992, -0.0182778, -0.0542),
            (
                -0.49999816339744835,
                0.4999999999966268,
                0.4999999999966268,
                0.5000018366025517,
            ),
            (0.0, 0.0, 1.0),
            (-1.74533, 1.74533),
        ),
        _j(
            (-0.11257, -0.028, 1.73763e-16),
            (
                0.7071054825112363,
                -4.376672558070816e-16,
                1.8055643788175648e-16,
                0.7071080798594735,
            ),
            (0.0, 0.0, 1.0),
            (-1.69, 1.69),
        ),
        _j(
            (-0.1349, 0.0052, 3.62355e-17),
            (
                -0.7071054825112363,
                -1.7295535595292473e-15,
                1.1162412341786658e-15,
                0.7071080798594735,
            ),
            (0.0, 0.0, 1.0),
            (-1.65806, 1.65806),
        ),
        _j(
            (5.55112e-17, -0.0611, 0.0181),
            (
                0.01721007249293119,
                -0.017208133464804664,
                0.7068986593349474,
                0.7068960170901372,
            ),
            (0.0, 0.0, 1.0),
            (-2.74385, 2.84121),
        ),
    ),
    flange_from_contact=_pose(
        (-0.0079, -0.000218121, -0.0981274),
        (-0.5, 0.5, -0.5, -0.5),
    ),
    native_link="gripper_link",
    frame_key="so_follower_gripper_frame",
    calibration_kind="nominal_manufacturer_gripper_frame",
    axis_convention="approach_fixed_jaw_up_v2",
    joint_step_rad=0.06,
    position_tolerance_m=0.005,
    rotation_tolerance_rad=0.35,
)

_ARX5_SITE_FROM_CONTACT = _pose((0.0015700000000000158, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))

_HALF_SQRT2 = math.sqrt(0.5)
# Origin xyz, origin wxyz, and axis xyz of each joint.
_YAM_SITE_LINKS = (
    (0.0, 0.0, 0.068, 0.0, _HALF_SQRT2, 0.0, -_HALF_SQRT2, -1.0, 0.0, 0.0),
    (-0.0455, -0.0339, -0.02, 0.0, 0.0, 0.0, 1.0, *_Y),
    (0.0, -0.0688, 0.264, 0.0, 0.0, 0.0, 1.0, *_Y),
    (-0.0600003, -0.0688, -0.244999, 1.0, 0.0, 0.0, 0.0, *_Y),
    (-0.0405003, 0.0338995, -0.0739989, 1.0, 0.0, 0.0, 0.0, *_X),
    (0.0404996, 0.0, -0.0356, 0.0, _HALF_SQRT2, _HALF_SQRT2, 0.0, *_Z),
)
_YAM_GRASP_SITE = _pose((0.000038898, 0.00009681, 0.146773), (1.0, 0.0, 0.0, 0.0))

_ROBOT_ARMS: dict[str, tuple[ArmModel, ...]] = {
    "dosw1": (_DOSW1, _DOSW1),
    "aloha": (_ALOHA, _ALOHA),
    "yam": (_YAM, _YAM),
    "nexarm": (_NEXARM,),
    "franka": (_FRANKA,),
    "so101_nexarm": (_SO101, _NEXARM),
    "so101": (_SO101,),
    "arx5": (_ARX5, _ARX5),
    "piperx": (_PIPERX, _PIPERX),
}


def _encoder_scale(span: float) -> float:
    return span * math.tau / 4095.0 / 200.0


def _calibration_scales(calibration: dict[str, Any]) -> list[float]:
    return [
        _encoder_scale(
            float(calibration[motor]["range_max"] - calibration[motor]["range_min"])
        )
        * (1.0 if calibration[motor]["drive_mode"] == 0 else -1.0)
        for motor in DM1_FLASH_SO101_MOTORS[:5]
    ]


def calibration_digest(calibration: dict[str, Any]) -> str:
    canonical = json.dumps(calibration, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class _Arm:
    def __init__(
        self,
        model: ArmModel,
        units: str,
        calibration: dict[str, Any] | None,
        composite: bool,
    ) -> None:
        self.model = model
        self.units = units
        n = len(model.joints)
        self.scales = [1.0] * n
        self.joint_gripper_max = model.tcp_gripper_max
        self.limits = [list(joint[10:]) for joint in model.joints]
        if model.name != "so101":
            return
        spans: list[float] | None = None
        if composite:
            spans = [_encoder_scale(s) for s in _COMPOSITE_SO101_SPANS]
        elif calibration is not None:
            spans = _calibration_scales(calibration)
        if spans is not None:
            for i in range(n):
                radius = 100.0 * abs(spans[i])
                self.limits[i] = [
                    max(self.limits[i][0], -radius),
                    min(self.limits[i][1], radius),
                ]
        if units == "lerobot_normalized":
            for i in range(n):
                self.scales[i] = spans[i]
            self.joint_gripper_max = 100.0
        elif units == "lerobot_degrees":
            deg_to_rad = math.pi / 180.0
            for i in range(n):
                self.scales[i] = deg_to_rad
            self.joint_gripper_max = 100.0

    def decode_joints(self, observed: list[float]) -> list[float]:
        """Return the joint angles followed by the gripper opening."""
        *q, grip = observed
        joints = [value * scale for value, scale in zip(q, self.scales)]
        joints.append(grip / self.joint_gripper_max)
        if not all(math.isfinite(v) for v in joints):
            raise ValueError("Invalid joint observation")
        return joints

    def encode_joints(
        self, joints: list[float], opening: float, output: list[float]
    ) -> None:
        for joint, scale in zip(joints, self.scales):
            val = joint / scale
            if self.units == "lerobot_normalized":
                val = max(-100.0, min(100.0, val))
            output.append(val)
        output.append(opening * self.joint_gripper_max)

    def ik_links(self) -> list[list[float]]:
        return [
            [*joint[:10], *limits]
            for joint, limits in zip(self.model.joints, self.limits)
        ]

    def ik_settings(self) -> list[float]:
        model = self.model
        return [
            model.joint_step_rad,
            model.position_tolerance_m,
            model.rotation_tolerance_rad,
            model.position_tolerance_m**-2,
            model.rotation_tolerance_rad**-2,
            *model.end_from_joint,
            *model.flange_from_contact,
        ]

    def contact_from_joints(self, joints: list[float]) -> list[float]:
        """Return the contact pose row, which ends in the gripper opening."""
        model = self.model
        pose = _chain(
            model.joints, joints, model.end_from_joint, model.flange_from_contact
        )
        return [*pose, joints[-1]]


def _read_pose(observed: list[float], rpy: bool, gripper_range: float) -> list[float]:
    *position, a, b, c, grip = observed
    if not all(abs(v) <= 4.0 for v in position):
        raise ValueError("Invalid position units: coordinates must be within +/- 4.0 m")
    vec = (a, b, c)
    opening = grip / gripper_range
    if not (math.isfinite(_norm(vec)) and math.isfinite(opening)):
        raise ValueError("Invalid pose feedback")
    return [*position, *(_from_rpy(vec) if rpy else _from_vector(vec)), opening]


class JointPlan(msgspec.Struct):
    response: list[list[float]]
    hold_steps: int
    policy_steps: float
    policy_indices: list[float]
    verified_errors: list[dict[str, float]]
    command_tcp: list[list[float]]


class RobotObservation:
    """Kinematic anchor and action-restoration context for one DM1-Flash request."""

    def __init__(
        self,
        robot: str,
        state_values: list[float],
        state_space: str,
        control: str,
        *,
        joint_units: str = "radians",
        calibration: dict[str, Any] | None = None,
        franka_rpy: bool = False,
        yam_joint_values: list[float] | None = None,
    ) -> None:
        if len(state_values) != dm1_flash_robot_width(robot, state_space) or not all(
            math.isfinite(v) for v in state_values
        ):
            raise ValueError("Invalid measured state")
        if control == "joint" and state_space != "joint":
            raise ValueError("Joint output requires measured joint input")
        if control == "eef" and state_space != "eef":
            raise ValueError("EEF output requires measured flange poses")
        if franka_rpy and not (robot == "franka" and control == "eef"):
            raise ValueError(
                "franka_rpy is only supported for robot 'franka' with control 'eef'"
            )

        self.robot = robot
        self.arms: list[_Arm] = []
        for idx, model in enumerate(_ROBOT_ARMS[robot]):
            composite = robot == "so101_nexarm" and idx == 0
            if composite or (robot == "so101" and state_space != "joint"):
                units = "lerobot_degrees"
            elif robot == "so101":
                units = joint_units
            else:
                units = "radians"
            self.arms.append(_Arm(model, units, calibration, composite))

        # Rows of contact position xyz, rotation wxyz, and gripper opening.
        self.anchors: list[list[float]] = []
        self.joints: list[list[float]] | None = None
        self._franka_rpy: tuple[float, ...] | None = None
        self._yam_sites: list[list[float]] | None = None

        if state_space == "joint":
            offset = 0
            self.joints = []
            for arm in self.arms:
                width = len(arm.model.joints) + 1
                joints = arm.decode_joints(state_values[offset : offset + width])
                self.joints.append(joints)
                self.anchors.append(arm.contact_from_joints(joints))
                offset += width
        else:
            for idx, arm in enumerate(self.arms):
                target = _read_pose(
                    state_values[idx * 7 : (idx + 1) * 7],
                    franka_rpy,
                    arm.model.tcp_gripper_max,
                )
                if robot == "arx5" and state_space == "eef" and control == "tcp":
                    contact = _ARX5_SITE_FROM_CONTACT
                elif state_space == "eef":
                    contact = arm.model.flange_from_contact
                else:
                    contact = _IDENTITY
                position, rotation = compose(target[:3], target[3:7], contact)
                self.anchors.append([*position, *rotation, target[7]])
            if franka_rpy:
                self._franka_rpy = tuple(state_values[3:6])
            if yam_joint_values is not None:
                if robot != "yam" or len(yam_joint_values) != 14:
                    raise ValueError("Invalid YAM joint feedback")
                self._yam_sites = []
                for idx, arm in enumerate(self.arms):
                    joints = arm.decode_joints(
                        yam_joint_values[idx * 7 : (idx + 1) * 7]
                    )
                    observed = _read_pose(
                        state_values[idx * 7 : (idx + 1) * 7], False, 1.0
                    )
                    site = _chain(_YAM_SITE_LINKS, joints, _YAM_GRASP_SITE)
                    turn = multiply(conjugate(site[3:]), observed[3:7])
                    if (
                        _norm([a - b for a, b in zip(site[:3], observed)]) > 0.001
                        or abs(observed[7] - joints[-1]) > 1e-4
                        or _norm(_rotation_vector(turn)) >= 0.001
                    ):
                        raise ValueError("YAM grasp_site and joint feedback disagree")
                    self._yam_sites.append(observed)
                    self.anchors[idx] = arm.contact_from_joints(joints)

        self.calibration_sha256 = (
            None if calibration is None else calibration_digest(calibration)
        )

    def eef_frame(self) -> list[str]:
        if self._yam_sites is not None:
            return ["i2rt_grasp_site"] * len(self.arms)
        return [arm.model.native_link for arm in self.arms]

    def tcp_anchor(self) -> list[float]:
        out: list[float] = []
        for (*pose, opening), arm in zip(self.anchors, self.arms):
            clamped = [*pose, max(0.0, min(1.0, opening))]
            out.extend(_values(clamped, arm.model.tcp_gripper_max))
        return out

    def restore(self, actions: list[list[float]], *, eef: bool) -> list[list[float]]:
        rpy = self._franka_rpy if eef else None
        result: list[list[float]] = []
        for row in actions:
            out_row: list[float] = []
            for idx, (arm, anchor, start) in enumerate(
                zip(self.arms, self.anchors, ACTION_OFFSETS)
            ):
                *delta, grip = map(float, row[start : start + 7])
                position, rotation = compose(
                    anchor[:3], anchor[3:7], (*delta[:3], *_from_vector(delta[3:]))
                )
                opening = max(0.0, min(1.0, anchor[7] + grip))
                if eef and self._yam_sites is not None:
                    site = self._yam_sites[idx]
                    position = [p + (s - a) for p, s, a in zip(position, site, anchor)]
                    rotation = multiply(
                        multiply(rotation, conjugate(anchor[3:7])), site[3:7]
                    )
                elif eef:
                    flange = arm.model.flange_from_contact
                    inverse = conjugate(flange[3:])
                    position, rotation = compose(
                        position,
                        rotation,
                        (*rotate(inverse, _scale(flange, -1.0)), *inverse),
                    )
                vals = _values(
                    [*position, *rotation, opening], arm.model.tcp_gripper_max
                )
                if rpy is not None:
                    rpy = _nearest_rpy(rotation, rpy)
                    turn = multiply(_from_rpy(rpy), conjugate(rotation))
                    if _norm(_rotation_vector(turn)) > 5e-7:
                        raise ValueError("Invalid equivalent EEF rotation")
                    vals[3:6] = rpy
                out_row.extend(vals)
            result.append(out_row)
        return result

    def plan_joint(self, tcp: list[list[float]]) -> JointPlan:
        if self.joints is None:
            raise ValueError("Joint output requires measured joint input")
        waypoints = [self.anchors]
        for row in tcp:
            waypoints.append(
                [
                    [
                        *row[idx * 7 : idx * 7 + 3],
                        *_from_vector(row[idx * 7 + 3 : idx * 7 + 6]),
                        row[idx * 7 + 6] / arm.model.tcp_gripper_max,
                    ]
                    for idx, arm in enumerate(self.arms)
                ]
            )

        solution = solve_joint_plan(
            links=[arm.ik_links() for arm in self.arms],
            arms=[arm.ik_settings() for arm in self.arms],
            levels=_IK_ADVANCE_LEVELS,
            waypoints=waypoints,
            joints=self.joints,
            poses=[_values(anchor, 1.0)[:6] for anchor in self.anchors],
            steps=CHUNK_SIZE,
        )
        response: list[list[float]] = []
        command_tcp: list[list[float]] = []
        # Row 0 is the measured state and is emitted only when no step is solved.
        for row in range(min(1, solution.steps), solution.steps + 1):
            step_out: list[float] = []
            reached: list[float] = []
            for idx, arm in enumerate(self.arms):
                *q, opening = solution.joints[row][idx]
                if self.robot == "so101_nexarm" and idx == 0:
                    opening = min(opening, 0.5)
                arm.encode_joints(q, opening, step_out)
                reached.extend(solution.poses[row][idx])
                reached.append(opening * arm.model.tcp_gripper_max)
            response.append(step_out)
            command_tcp.append(reached)

        hold_steps = CHUNK_SIZE - solution.steps
        policy_steps = solution.at[solution.steps]
        policy_indices = solution.at[1 : solution.steps + 1]
        policy_indices.extend([policy_steps] * hold_steps)
        while len(response) < CHUNK_SIZE:
            response.append(list(response[-1]))
            command_tcp.append(list(command_tcp[-1]))
        solved_errors = solution.errors[: solution.steps + 1]
        verified_errors = [
            {
                "position_m": max(row[idx][0] for row in solved_errors),
                "rotation_rad": max(row[idx][1] for row in solved_errors),
            }
            for idx in range(len(self.arms) if solution.steps else 0)
        ]

        return JointPlan(
            response=response,
            hold_steps=hold_steps,
            policy_steps=policy_steps,
            policy_indices=policy_indices,
            verified_errors=verified_errors,
            command_tcp=command_tcp,
        )


def compile_joint_planner() -> None:
    """Compile the planner at startup, because the first call takes seconds."""
    observation = RobotObservation("franka", [0.0] * 8, "joint", "joint")
    observation.plan_joint([observation.tcp_anchor()] * CHUNK_SIZE)


def robot_metadata(robot: str) -> dict[str, Any]:
    """Return the Dexinf-compatible GET /{robot}/metadata description."""
    models = _ROBOT_ARMS[robot]
    arms_info = []
    for idx, model in enumerate(models):
        composite = robot == "so101_nexarm" and idx == 0
        units = "lerobot_degrees" if model.name == "so101" else "radians"
        arm = _Arm(model, units, None, composite)
        n = len(model.joints)
        joint_limits = [
            [arm.limits[i][0] / arm.scales[i], arm.limits[i][1] / arm.scales[i]]
            for i in range(n)
        ]
        tool: dict[str, Any] = {
            "translation_native_from_canonical": list(model.flange_from_contact[:3]),
            "rotation_native_from_canonical": [
                [round(value) for value in row]
                for row in zip(
                    *(
                        rotate(model.flange_from_contact[3:], axis)
                        for axis in (_X, _Y, _Z)
                    )
                )
            ],
        }
        if model.calibration_kind is not None:
            tool["calibration_kind"] = model.calibration_kind
        if model.axis_convention is not None:
            tool["axis_convention"] = model.axis_convention
        arms_info.append(
            {
                "tcp_gripper_unit": model.tcp_gripper_unit,
                "tcp_gripper_max": model.tcp_gripper_max,
                "tcp_target_gripper_max": model.tcp_gripper_max,
                "model": model.name,
                "base": model.base_link,
                "native": model.native_link,
                "tool": tool,
                "frame_key": model.frame_key,
                "joint_unit": units,
                "joint_limits": joint_limits,
                "gripper_max": arm.joint_gripper_max,
                "gripper_command_max": arm.joint_gripper_max,
                "gripper_unit": "percent"
                if model.name == "so101"
                else model.tcp_gripper_unit,
                "step_rad": model.joint_step_rad,
                "position_tolerance_m": model.position_tolerance_m,
                "rotation_tolerance_rad": model.rotation_tolerance_rad,
            }
        )
    cams = list(dm1_flash_robot_cameras(robot))
    return {
        "robot": robot,
        "images": cams,
        "model_keys": cams,
        "source": ROBOT_SOURCES[robot],
        "composite": robot == "so101_nexarm",
        "order": ["left", "right"] if len(models) == 2 else ["single"],
        "arms": arms_info,
        "tcp_rotation": "rotvec_rad",
        "tcp_position": "metres",
        "reference": "each_arm_base",
        "joint_shape": [CHUNK_SIZE, dm1_flash_robot_width(robot, "joint")],
        "tcp_shape": [CHUNK_SIZE, dm1_flash_robot_width(robot, "tcp")],
        "calibration_sha256": (
            {"left": DM1_FLASH_SO101_NEXARM_CALIBRATION_SHA256}
            if robot == "so101_nexarm"
            else None
        ),
        "clock_hz": 30,
    }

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
from typing import Any

import msgspec

from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    DM1_FLASH_SO101_MOTORS as SO101_MOTORS,
)
from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    DM1_FLASH_SO101_NEXARM_CALIBRATION_SHA256 as SO101_NEXARM_CALIBRATION_SHA256,
)
from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    dm1_flash_robot_cameras as robot_cameras,
)
from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    dm1_flash_robot_width as robot_width,
)
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_ik import solve_joint_plan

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


def robot_source(robot: str) -> str:
    if robot not in ROBOT_SOURCES:
        raise ValueError(f"Unknown DM1-Flash robot: {robot!r}")
    return ROBOT_SOURCES[robot]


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


class Vec3(msgspec.Struct, frozen=True):
    x: float
    y: float
    z: float

    def as_list(self) -> list[float]:
        return [self.x, self.y, self.z]

    def add(self, other: Vec3) -> Vec3:
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def sub(self, other: Vec3) -> Vec3:
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def scale(self, factor: float) -> Vec3:
        return Vec3(self.x * factor, self.y * factor, self.z * factor)

    def dot(self, other: Vec3) -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: Vec3) -> Vec3:
        return Vec3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def magnitude(self) -> float:
        return math.hypot(self.x, math.hypot(self.y, self.z))


VEC3_ZERO = Vec3(0.0, 0.0, 0.0)
VEC3_X = Vec3(1.0, 0.0, 0.0)
VEC3_Y = Vec3(0.0, 1.0, 0.0)
VEC3_Z = Vec3(0.0, 0.0, 1.0)


class Rotation(msgspec.Struct, frozen=True):
    w: float
    v: Vec3

    @classmethod
    def identity(cls) -> Rotation:
        return cls(1.0, VEC3_ZERO)

    @classmethod
    def axis_angle(cls, axis: Vec3, angle: float) -> Rotation:
        half = 0.5 * angle
        return cls(math.cos(half), axis.scale(math.sin(half)))

    @classmethod
    def from_vector(cls, vec: Vec3) -> Rotation:
        angle = vec.magnitude()
        if angle < 1e-8:
            a2 = angle * angle
            return cls(1.0 - a2 / 8.0, vec.scale(0.5 - a2 / 48.0))
        return cls.axis_angle(vec.scale(1.0 / angle), angle)

    @classmethod
    def from_rpy(cls, rpy: tuple[float, float, float]) -> Rotation:
        roll, pitch, yaw = rpy
        return (
            cls.axis_angle(VEC3_Z, yaw)
            .compose(cls.axis_angle(VEC3_Y, pitch))
            .compose(cls.axis_angle(VEC3_X, roll))
        )

    def compose(self, other: Rotation) -> Rotation:
        return Rotation(
            self.w * other.w - self.v.dot(other.v),
            other.v.scale(self.w).add(self.v.scale(other.w)).add(self.v.cross(other.v)),
        )

    def inverse(self) -> Rotation:
        return Rotation(self.w, self.v.scale(-1.0))

    def apply(self, vec: Vec3) -> Vec3:
        twice_cross = self.v.cross(vec).scale(2.0)
        return vec.add(twice_cross.scale(self.w)).add(self.v.cross(twice_cross))

    def vector(self) -> Vec3:
        # Pick the principal rotation with a deterministic sign at exactly pi.
        sign = 1.0
        if self.w < 0.0:
            sign = -1.0
        elif self.w == 0.0:
            for comp in (self.v.x, self.v.y, self.v.z):
                if comp != 0.0:
                    if comp < 0.0:
                        sign = -1.0
                    break
        length = self.v.magnitude()
        if length < 1e-8:
            return self.v.scale(2.0 * sign)
        return self.v.scale(sign * 2.0 * math.atan2(length, abs(self.w)) / length)

    def nearest_rpy(
        self, previous: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        r0 = self.apply(VEC3_X)
        r1 = self.apply(VEC3_Y)
        r2 = self.apply(VEC3_Z)
        horizontal = math.hypot(r0.x, r0.y)
        pitch = math.atan2(-r0.z, horizontal)
        if horizontal < 1e-7:
            sign_p = 1.0 if pitch >= 0.0 else -1.0
            principal = (math.atan2(r1.x, r1.y) * sign_p, pitch, 0.0)
        else:
            principal = (math.atan2(r1.z, r2.z), pitch, math.atan2(r0.y, r0.x))

        def lift(branch: tuple[float, float, float]) -> tuple[float, float, float]:
            return (
                branch[0] + math.tau * round((previous[0] - branch[0]) / math.tau),
                branch[1] + math.tau * round((previous[1] - branch[1]) / math.tau),
                branch[2] + math.tau * round((previous[2] - branch[2]) / math.tau),
            )

        def score(angles: tuple[float, float, float]) -> float:
            return (
                (angles[0] - previous[0]) ** 2
                + (angles[1] - previous[1]) ** 2
                + (angles[2] - previous[2]) ** 2
            )

        a = lift(principal)
        b = lift(
            (principal[0] + math.pi, math.pi - principal[1], principal[2] + math.pi)
        )
        result = a if score(a) <= score(b) else b
        if abs(math.cos(pitch)) < 1e-10:
            sign_p = 1.0 if pitch >= 0.0 else -1.0
            prior = previous[0] - sign_p * previous[2]
            inv = principal[0] + math.tau * round((prior - principal[0]) / math.tau)
            adjust = (inv - prior) * 0.5
            c = (previous[0] + adjust, a[1], previous[2] - sign_p * adjust)
            if score(c) < score(result):
                result = c
        return result


class Pose(msgspec.Struct, frozen=True):
    position: Vec3
    rotation: Rotation

    @classmethod
    def identity(cls) -> Pose:
        return cls(VEC3_ZERO, Rotation.identity())

    @classmethod
    def from_quaternion(
        cls, pos: tuple[float, float, float], quat: tuple[float, float, float, float]
    ) -> Pose:
        return cls(Vec3(*pos), Rotation(quat[0], Vec3(quat[1], quat[2], quat[3])))

    @classmethod
    def from_values(cls, vals: tuple[float, ...]) -> Pose:
        return cls(
            Vec3(vals[0], vals[1], vals[2]),
            Rotation.from_vector(Vec3(vals[3], vals[4], vals[5])),
        )

    def compose(self, other: Pose) -> Pose:
        return Pose(
            self.position.add(self.rotation.apply(other.position)),
            self.rotation.compose(other.rotation),
        )

    def inverse(self) -> Pose:
        inv_rot = self.rotation.inverse()
        return Pose(inv_rot.apply(self.position.scale(-1.0)), inv_rot)


class Target(msgspec.Struct, frozen=True):
    pose: Pose
    opening: float

    def values(self, opening_range: float) -> list[float]:
        rotvec = self.pose.rotation.vector()
        return [
            self.pose.position.x,
            self.pose.position.y,
            self.pose.position.z,
            rotvec.x,
            rotvec.y,
            rotvec.z,
            self.opening * opening_range,
        ]

    def interpolate(self, nxt: Target, fraction: float) -> Target:
        rel_rot = self.pose.rotation.inverse().compose(nxt.pose.rotation).vector()
        return Target(
            pose=Pose(
                position=self.pose.position.add(
                    nxt.pose.position.sub(self.pose.position).scale(fraction)
                ),
                rotation=self.pose.rotation.compose(
                    Rotation.from_vector(rel_rot.scale(fraction))
                ),
            ),
            opening=self.opening + (nxt.opening - self.opening) * fraction,
        )


class JointDef(msgspec.Struct, frozen=True):
    origin: Pose
    axis: Vec3
    bounds: tuple[float, float]


def _j(
    pos: tuple[float, float, float],
    quat: tuple[float, float, float, float],
    axis: tuple[float, float, float],
    bounds: tuple[float, float],
) -> JointDef:
    return JointDef(Pose.from_quaternion(pos, quat), Vec3(*axis), bounds)


class ArmModel(msgspec.Struct, frozen=True):
    name: str
    joints: tuple[JointDef, ...]
    end_from_joint: Pose
    flange_from_contact: Pose
    native_link: str
    base_link: str
    frame_key: str
    tool_rotation: tuple[tuple[int, int, int], ...]
    calibration_kind: str | None
    axis_convention: str | None
    tcp_gripper_max: float
    tcp_gripper_unit: str
    joint_step_rad: float
    position_tolerance_m: float
    rotation_tolerance_rad: float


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
    end_from_joint=Pose.from_quaternion(
        (0.0, 0.0, 0.2466),
        (
            0.49999816339744835,
            0.4999999999966268,
            -0.4999999999966268,
            0.5000018366025517,
        ),
    ),
    flange_from_contact=Pose.from_quaternion((0.0049, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    native_link="end_link",
    base_link="base_link",
    frame_key="dosw1_play_g2",
    tool_rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    calibration_kind="nominal_mesh_geometry",
    axis_convention=None,
    tcp_gripper_max=0.07,
    tcp_gripper_unit="metres",
    joint_step_rad=0.08,
    position_tolerance_m=0.003,
    rotation_tolerance_rad=0.05,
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
    end_from_joint=Pose.from_quaternion((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    flange_from_contact=Pose.from_quaternion(
        (0.0, 0.0, 0.1358),
        (-0.7071067811865475, 0.0, 0.7071067811865475, 0.0),
    ),
    native_link="link6",
    base_link="base_link",
    frame_key="piper_virtual",
    tool_rotation=((0, 0, -1), (0, 1, 0), (1, 0, 0)),
    calibration_kind=None,
    axis_convention=None,
    tcp_gripper_max=0.1,
    tcp_gripper_unit="metres",
    joint_step_rad=0.08,
    position_tolerance_m=0.003,
    rotation_tolerance_rad=0.05,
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
    end_from_joint=Pose.from_quaternion((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    flange_from_contact=Pose.from_quaternion(
        (-3.8898e-05, -9.681e-05, 0.14707299999999998),
        (-0.5, 0.5, 0.5, 0.5),
    ),
    native_link="link_6",
    base_link="base_link",
    frame_key="yam_collection_linear4310",
    tool_rotation=((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    calibration_kind="nominal_linear4310_mesh_transfer",
    axis_convention=None,
    tcp_gripper_max=1.0,
    tcp_gripper_unit="fraction",
    joint_step_rad=0.06,
    position_tolerance_m=0.003,
    rotation_tolerance_rad=0.05,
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
    end_from_joint=Pose.from_quaternion(
        (0.035032, 0.0, -0.00022027), (1.0, 0.0, 0.0, 0.0)
    ),
    flange_from_contact=Pose.from_quaternion(
        (0.04595012, 0.0, -0.00029905), (1.0, 0.0, 0.0, 0.0)
    ),
    native_link="gripper_link",
    base_link="base_link",
    frame_key="nexarm_gripper_contact",
    tool_rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    calibration_kind="nominal_mesh_geometry",
    axis_convention=None,
    tcp_gripper_max=1.0,
    tcp_gripper_unit="fraction",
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
    end_from_joint=Pose.from_quaternion((0.0, 0.0, 0.107), (1.0, 0.0, 0.0, 0.0)),
    flange_from_contact=Pose.from_quaternion(
        (0.0, 0.0, 0.185),
        (-0.7071067811865475, 0.0, 0.7071067811865475, 0.0),
    ),
    native_link="panda_link8",
    base_link="panda_link0",
    frame_key="franka_robotiq_droid_axes",
    tool_rotation=((0, 0, -1), (0, 1, 0), (1, 0, 0)),
    calibration_kind="estimated_mounting_geometry",
    axis_convention=None,
    tcp_gripper_max=1.0,
    tcp_gripper_unit="fraction",
    joint_step_rad=0.08,
    position_tolerance_m=0.003,
    rotation_tolerance_rad=0.05,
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
    end_from_joint=Pose.from_quaternion((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    flange_from_contact=Pose.from_quaternion(
        (0.0, 0.0, 0.14223999999999998),
        (0.5, 0.5, -0.5, 0.5),
    ),
    native_link="link6",
    base_link="base_link",
    frame_key="piper_x_virtual",
    tool_rotation=((0, -1, 0), (0, 0, -1), (1, 0, 0)),
    calibration_kind="estimated_mounting_geometry",
    axis_convention=None,
    tcp_gripper_max=0.07,
    tcp_gripper_unit="metres",
    joint_step_rad=0.08,
    position_tolerance_m=0.003,
    rotation_tolerance_rad=0.05,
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
    end_from_joint=Pose.from_quaternion((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    flange_from_contact=Pose.from_quaternion((0.14657, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    native_link="link6",
    base_link="base_link",
    frame_key="robodojo_arx_x5_virtual",
    tool_rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    calibration_kind=None,
    axis_convention=None,
    tcp_gripper_max=0.088,
    tcp_gripper_unit="metres",
    joint_step_rad=0.08,
    position_tolerance_m=0.003,
    rotation_tolerance_rad=0.05,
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
    end_from_joint=Pose.from_quaternion((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    flange_from_contact=Pose.from_quaternion(
        (-0.0079, -0.000218121, -0.0981274),
        (-0.5, 0.5, -0.5, -0.5),
    ),
    native_link="gripper_link",
    base_link="base_link",
    frame_key="so_follower_gripper_frame",
    tool_rotation=((0, -1, 0), (0, 0, 1), (-1, 0, 0)),
    calibration_kind="nominal_manufacturer_gripper_frame",
    axis_convention="approach_fixed_jaw_up_v2",
    tcp_gripper_max=1.0,
    tcp_gripper_unit="fraction",
    joint_step_rad=0.06,
    position_tolerance_m=0.005,
    rotation_tolerance_rad=0.35,
)

_ARX5_SITE_FROM_CONTACT = Pose.from_quaternion(
    (0.0015700000000000158, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
)

_HALF_SQRT2 = math.sqrt(0.5)
_YAM_SITE_ORIGINS = (
    (
        Pose.from_quaternion((0.0, 0.0, 0.068), (0.0, _HALF_SQRT2, 0.0, -_HALF_SQRT2)),
        Vec3(-1.0, 0.0, 0.0),
    ),
    (Pose.from_quaternion((-0.0455, -0.0339, -0.02), (0.0, 0.0, 0.0, 1.0)), VEC3_Y),
    (Pose.from_quaternion((0.0, -0.0688, 0.264), (0.0, 0.0, 0.0, 1.0)), VEC3_Y),
    (
        Pose.from_quaternion((-0.0600003, -0.0688, -0.244999), (1.0, 0.0, 0.0, 0.0)),
        VEC3_Y,
    ),
    (
        Pose.from_quaternion((-0.0405003, 0.0338995, -0.0739989), (1.0, 0.0, 0.0, 0.0)),
        VEC3_X,
    ),
    (
        Pose.from_quaternion(
            (0.0404996, 0.0, -0.0356), (0.0, _HALF_SQRT2, _HALF_SQRT2, 0.0)
        ),
        VEC3_Z,
    ),
)
_YAM_GRASP_SITE = Pose.from_quaternion(
    (0.000038898, 0.00009681, 0.146773), (1.0, 0.0, 0.0, 0.0)
)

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


def yam_site(joints: list[float]) -> Pose:
    pose = Pose.identity()
    for (origin, axis), angle in zip(_YAM_SITE_ORIGINS, joints):
        pose = pose.compose(origin)
        pose = Pose(
            pose.position, pose.rotation.compose(Rotation.axis_angle(axis, angle))
        )
    return pose.compose(_YAM_GRASP_SITE)


def _encoder_scale(span: float) -> float:
    return span * math.tau / 4095.0 / 200.0


def _calibration_scales(calibration: dict[str, Any]) -> list[float]:
    scales: list[float] = []
    for idx, motor in enumerate(SO101_MOTORS):
        row = calibration.get(motor)
        if not isinstance(row, dict):
            raise ValueError(f"Incomplete SO101 calibration for {motor}")
        rmin = row.get("range_min")
        rmax = row.get("range_max")
        drive = row.get("drive_mode")
        if (
            isinstance(rmin, bool)
            or isinstance(rmax, bool)
            or isinstance(drive, bool)
            or not isinstance(rmin, int)
            or not isinstance(rmax, int)
            or not isinstance(drive, int)
        ):
            raise ValueError(f"Incomplete SO101 calibration for {motor}")
        if not (0 <= rmin < rmax <= 4095 and drive in (0, 1)):
            raise ValueError(f"Invalid SO101 encoder calibration for {motor}")
        if idx < 5:
            direction = 1.0 if drive == 0 else -1.0
            scales.append(_encoder_scale(float(rmax - rmin)) * direction)
    return scales


def calibration_digest(calibration: dict[str, Any]) -> str:
    canonical = json.dumps(calibration, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class JointAngles(msgspec.Struct):
    q: list[float]
    opening: float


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
        self.scales = [1.0] * 7
        self.joint_gripper_max = model.tcp_gripper_max
        self.limits = [
            list(model.joints[i].bounds) if i < n else [0.0, 0.0] for i in range(7)
        ]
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
            if spans is None:
                raise ValueError("Normalized SO101 state requires calibration")
            for i in range(n):
                self.scales[i] = spans[i]
            self.joint_gripper_max = 100.0
        elif units == "lerobot_degrees":
            deg_to_rad = math.pi / 180.0
            for i in range(n):
                self.scales[i] = deg_to_rad
            self.joint_gripper_max = 100.0
        elif units not in ("urdf_radians", "radians"):
            raise ValueError(f"Unsupported SO101 joint_units: {units!r}")

    def decode_joints(self, observed: list[float]) -> JointAngles:
        n = len(self.model.joints)
        q = [observed[i] * self.scales[i] if i < n else 0.0 for i in range(7)]
        opening = observed[n] / self.joint_gripper_max
        if not (all(math.isfinite(v) for v in q) and math.isfinite(opening)):
            raise ValueError("Invalid joint observation")
        return JointAngles(q=q, opening=opening)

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
            [
                *_pose_values(joint.origin),
                *joint.axis.as_list(),
                *limits,
            ]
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
            *_pose_values(model.end_from_joint),
            *_pose_values(model.flange_from_contact),
        ]

    def contact_from_joints(self, joints: list[float]) -> Pose:
        pose = Pose.identity()
        for joint, angle in zip(self.model.joints, joints):
            pose = pose.compose(joint.origin)
            pose = Pose(
                pose.position,
                pose.rotation.compose(Rotation.axis_angle(joint.axis, angle)),
            )
        return pose.compose(self.model.end_from_joint).compose(
            self.model.flange_from_contact
        )


def _pose_values(pose: Pose) -> list[float]:
    return [
        *pose.position.as_list(),
        pose.rotation.w,
        *pose.rotation.v.as_list(),
    ]


def _read_pose(observed: list[float], rpy: bool, gripper_range: float) -> Target:
    x, y, z, a, b, c, grip = observed
    if not all(abs(v) <= 4.0 for v in (x, y, z)):
        raise ValueError("Invalid position units: coordinates must be within +/- 4.0 m")
    vec = Vec3(a, b, c)
    opening = grip / gripper_range
    if not (math.isfinite(vec.magnitude()) and math.isfinite(opening)):
        raise ValueError("Invalid pose feedback")
    rot = Rotation.from_rpy((a, b, c)) if rpy else Rotation.from_vector(vec)
    return Target(pose=Pose(Vec3(x, y, z), rot), opening=opening)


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
        if len(state_values) != robot_width(robot, state_space) or not all(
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
        self.control = control
        self.state_space = state_space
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

        self.anchors: list[Target] = []
        self.joints: list[JointAngles] | None = None
        self._franka_rpy: tuple[float, float, float] | None = None
        self._yam_sites: list[Pose] | None = None

        if state_space == "joint":
            offset = 0
            decoded: list[JointAngles] = []
            for arm in self.arms:
                width = len(arm.model.joints) + 1
                q = arm.decode_joints(state_values[offset : offset + width])
                pose = arm.contact_from_joints(q.q)
                self.anchors.append(Target(pose=pose, opening=q.opening))
                decoded.append(q)
                offset += width
            self.joints = decoded
        else:
            for idx, arm in enumerate(self.arms):
                chunk = state_values[idx * 7 : (idx + 1) * 7]
                target = _read_pose(chunk, franka_rpy, arm.model.tcp_gripper_max)
                if robot == "arx5" and state_space == "eef" and control == "tcp":
                    contact = _ARX5_SITE_FROM_CONTACT
                elif state_space == "eef":
                    contact = arm.model.flange_from_contact
                else:
                    contact = Pose.identity()
                self.anchors.append(
                    Target(pose=target.pose.compose(contact), opening=target.opening)
                )
            if franka_rpy:
                self._franka_rpy = (
                    state_values[3],
                    state_values[4],
                    state_values[5],
                )
            if yam_joint_values is not None:
                if robot != "yam" or len(yam_joint_values) != 14:
                    raise ValueError("Invalid YAM joint feedback")
                sites: list[Pose] = []
                for idx, arm in enumerate(self.arms):
                    q = arm.decode_joints(yam_joint_values[idx * 7 : (idx + 1) * 7])
                    obs_pose = _read_pose(
                        state_values[idx * 7 : (idx + 1) * 7], False, 1.0
                    )
                    site = yam_site(q.q)
                    if (
                        site.position.sub(obs_pose.pose.position).magnitude() > 0.001
                        or abs(obs_pose.opening - q.opening) > 1e-4
                        or site.rotation.inverse()
                        .compose(obs_pose.pose.rotation)
                        .vector()
                        .magnitude()
                        >= 0.001
                    ):
                        raise ValueError("YAM grasp_site and joint feedback disagree")
                    sites.append(obs_pose.pose)
                    anchor_pose = arm.contact_from_joints(q.q)
                    self.anchors[idx] = Target(pose=anchor_pose, opening=q.opening)
                self._yam_sites = sites

        if robot == "so101_nexarm":
            self.calibration_sha256: Any = {"left": SO101_NEXARM_CALIBRATION_SHA256}
        elif calibration is not None:
            self.calibration_sha256 = calibration_digest(calibration)
        else:
            self.calibration_sha256 = None

    def eef_frame(self) -> list[str]:
        if self._yam_sites is not None:
            return ["i2rt_grasp_site"] * len(self.arms)
        return [arm.model.native_link for arm in self.arms]

    def tcp_anchor(self) -> list[float]:
        out: list[float] = []
        for target, arm in zip(self.anchors, self.arms):
            clamped = Target(
                pose=target.pose, opening=max(0.0, min(1.0, target.opening))
            )
            out.extend(clamped.values(arm.model.tcp_gripper_max))
        return out

    def restore_tcp(self, actions: list[list[float]]) -> list[list[float]]:
        return self._restore(actions, eef=False)

    def restore(self, actions: list[list[float]]) -> list[list[float]]:
        return self._restore(actions, eef=self.control == "eef")

    def _restore(self, actions: list[list[float]], *, eef: bool) -> list[list[float]]:
        if len(actions) != CHUNK_SIZE:
            raise ValueError(f"Expected {CHUNK_SIZE} DM1 action steps")
        rpy = self._franka_rpy if eef else None
        result: list[list[float]] = []
        for row in actions:
            if len(row) != ACTION_WIDTH or not all(math.isfinite(v) for v in row):
                raise ValueError("Expected 64 finite DM1 action values")
            out_row: list[float] = []
            for idx, (arm, anchor, start) in enumerate(
                zip(self.arms, self.anchors, ACTION_OFFSETS)
            ):
                delta = tuple(float(row[start + k]) for k in range(6))
                target_pose = anchor.pose.compose(Pose.from_values(delta))
                opening = max(0.0, min(1.0, anchor.opening + float(row[start + 6])))
                if eef:
                    if self._yam_sites is not None:
                        site = self._yam_sites[idx]
                        target_pose = Pose(
                            position=target_pose.position.add(
                                site.position.sub(anchor.pose.position)
                            ),
                            rotation=target_pose.rotation.compose(
                                anchor.pose.rotation.inverse()
                            ).compose(site.rotation),
                        )
                    else:
                        target_pose = target_pose.compose(
                            arm.model.flange_from_contact.inverse()
                        )
                vals = Target(pose=target_pose, opening=opening).values(
                    arm.model.tcp_gripper_max
                )
                if rpy is not None:
                    rpy = target_pose.rotation.nearest_rpy(rpy)
                    err = (
                        Rotation.from_rpy(rpy)
                        .compose(target_pose.rotation.inverse())
                        .vector()
                        .magnitude()
                    )
                    if err > 5e-7:
                        raise ValueError("Invalid equivalent EEF rotation")
                    vals[3], vals[4], vals[5] = rpy
                out_row.extend(vals)
            result.append(out_row)
        return result

    def plan_joint(self, tcp: list[list[float]]) -> JointPlan:
        if self.joints is None:
            raise ValueError("Joint output requires measured joint input")
        if len(tcp) != CHUNK_SIZE:
            raise ValueError(f"Expected {CHUNK_SIZE} TCP targets")
        waypoints = [
            [[*_pose_values(anchor.pose), anchor.opening] for anchor in self.anchors]
        ]
        for row in tcp:
            if len(row) != len(self.arms) * 7 or not all(math.isfinite(v) for v in row):
                raise ValueError("Invalid TCP targets")
            waypoints.append(
                [
                    [
                        *_pose_values(
                            Pose.from_values(tuple(row[idx * 7 : idx * 7 + 6]))
                        ),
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
            joints=[
                [*state.q[: len(arm.model.joints)], state.opening]
                for arm, state in zip(self.arms, self.joints)
            ],
            poses=[
                [
                    *anchor.pose.position.as_list(),
                    *anchor.pose.rotation.vector().as_list(),
                ]
                for anchor in self.anchors
            ],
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
            "translation_native_from_canonical": model.flange_from_contact.position.as_list(),
            "rotation_native_from_canonical": [list(r) for r in model.tool_rotation],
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
    cams = list(robot_cameras(robot))
    return {
        "robot": robot,
        "images": cams,
        "model_keys": cams,
        "source": robot_source(robot),
        "composite": robot == "so101_nexarm",
        "order": ["left", "right"] if len(models) == 2 else ["single"],
        "arms": arms_info,
        "tcp_rotation": "rotvec_rad",
        "tcp_position": "metres",
        "reference": "each_arm_base",
        "joint_shape": [CHUNK_SIZE, robot_width(robot, "joint")],
        "tcp_shape": [CHUNK_SIZE, robot_width(robot, "tcp")],
        "calibration_sha256": (
            {"left": SO101_NEXARM_CALIBRATION_SHA256}
            if robot == "so101_nexarm"
            else None
        ),
        "clock_hz": 30,
    }

# Copied and adapted from: https://github.com/dexmal/dexinf
# (runtime/crates/dexinf-runtime/src/adapters/dm1/geometry.rs, Apache-2.0,
# ported from Rust to Python for SGLang).
# SPDX-License-Identifier: Apache-2.0
"""Damped least-squares joint planning for DM1-Flash.

``_plan`` and its helpers stay inside the Numba nopython subset. Numba compiles
them when it is installed, and the interpreter runs the same source on nested
lists otherwise. Positions are in metres, angles in radians, and quaternions in
(w, x, y, z).

A stalled solve compares costs that differ only by rounding, and the outcome
selects a different joint solution. The operation order, ``_hypot``, ``_add``,
and ``_half_angles`` therefore reproduce CPython float results bit for bit.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import msgspec
import numpy as np

try:
    from numba import njit
    from numba.extending import register_jitable
except ImportError:
    njit = None

_MAX_ITERATIONS = 30
_MIN_ROTATION_W = math.sqrt(0.005)
_OPENING_STEP = 0.05


def _jitable(function: Callable[..., Any]) -> Callable[..., Any]:
    # A direct call runs in the interpreter. Numba compiles calls from _plan.
    return function if njit is None else register_jitable(function)


def _compile(function: Callable[..., Any]) -> Callable[..., Any]:
    # The Numba disk cache stays off because a failed cache write raises from the first call.
    return function if njit is None else njit(function)


@_jitable
def _square(x):
    # (x * x, its rounding error)
    split = 134217729.0 * x
    high = split - (split - x)
    low = x - high
    product = x * x
    return product, ((high * high - product) + 2.0 * high * low) + low * low


@_jitable
def _hypot(x, y):
    # The scaled and corrected algorithm of CPython math.hypot.
    largest = max(abs(x), abs(y))
    if largest == 0.0 or not math.isfinite(largest):
        return largest
    exponent = math.frexp(largest)[1]
    if exponent < -1021:
        return largest
    scale = math.ldexp(1.0, -exponent)
    total, error = 1.0, 0.0
    carry = 0.0
    for value in (x, y):
        product, low = _square(value * scale)
        following = total + product
        carry += (total - following) + product
        error += low
        total = following
    root = math.sqrt(total - 1.0 + (error + carry))
    product, low = _square(root)
    following = total - product
    carry += (total - following) - product
    error -= low
    root += (following - 1.0 + (error + carry)) / (2.0 * root)
    return root / scale


@_jitable
def _norm(vec):
    return _hypot(vec[0], _hypot(vec[1], vec[2]))


@_jitable
def _add(total, carry, value):
    # The Neumaier carry that sum() applies to floats since CPython 3.12.
    following = total + value
    if abs(total) >= abs(value):
        carry += (total - following) + value
    else:
        carry += (value - following) + total
    return following, carry


@_jitable
def _half_angles(angles, count, terms):
    # terms holds (cos, sin) of half of each angle.
    # Separate cos and sin loops keep LLVM from emitting sincos, which rounds differently.
    for i in range(count):
        terms[i][0] = math.cos(0.5 * angles[i])
    for i in range(count):
        terms[i][1] = math.sin(0.5 * angles[i])


@_jitable
def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


@_jitable
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@_jitable
def multiply(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - (ax * bx + ay * by + az * bz),
        bx * aw + ax * bw + (ay * bz - az * by),
        by * aw + ay * bw + (az * bx - ax * bz),
        bz * aw + az * bw + (ax * by - ay * bx),
    )


@_jitable
def conjugate(q):
    return (q[0], -q[1], -q[2], -q[3])


@_jitable
def rotate(q, vec):
    w, x, y, z = q
    a, b, c = vec
    tx = 2.0 * (y * c - z * b)
    ty = 2.0 * (z * a - x * c)
    tz = 2.0 * (x * b - y * a)
    return (
        a + tx * w + (y * tz - z * ty),
        b + ty * w + (z * tx - x * tz),
        c + tz * w + (x * ty - y * tx),
    )


@_jitable
def _rotation_vector(q):
    w, x, y, z = q
    # At exactly pi the first nonzero component is made positive.
    sign = 1.0
    if w < 0.0:
        sign = -1.0
    elif w == 0.0:
        leading = x if x != 0.0 else (y if y != 0.0 else z)
        if leading < 0.0:
            sign = -1.0
    length = _norm((x, y, z))
    if length < 1e-8:
        scale = 2.0 * sign
    else:
        scale = sign * 2.0 * math.atan2(length, abs(w)) / length
    return (x * scale, y * scale, z * scale)


@_jitable
def compose(position, rotation, pose):
    # Poses are xyz then wxyz.
    x, y, z = rotate(rotation, (pose[0], pose[1], pose[2]))
    return (
        (position[0] + x, position[1] + y, position[2] + z),
        multiply(rotation, (pose[3], pose[4], pose[5], pose[6])),
    )


@_jitable
def _forward_kinematics(links, arm, q, terms, jacobian):
    # jacobian rows are (linear, angular).
    n = len(links)
    _half_angles(q, n, terms)
    position = (0.0, 0.0, 0.0)
    rotation = (1.0, 0.0, 0.0, 0.0)
    for i in range(n):
        link = links[i]
        position, rotation = compose(position, rotation, link)
        row = jacobian[i]
        row[0], row[1], row[2] = position
        row[3], row[4], row[5] = rotate(rotation, (link[7], link[8], link[9]))
        c, s = terms[i][0], terms[i][1]
        rotation = multiply(rotation, (c, link[7] * s, link[8] * s, link[9] * s))
    position, rotation = compose(position, rotation, arm[5:12])
    position, rotation = compose(position, rotation, arm[12:19])
    for i in range(n):
        row = jacobian[i]
        row[0], row[1], row[2] = _cross(
            (row[3], row[4], row[5]),
            (position[0] - row[0], position[1] - row[1], position[2] - row[2]),
        )
    return position, rotation


@_jitable
def _fill_normal_equations(jacobian, arm, p, r, damping, equation):
    # The last column holds the right side.
    position_weight, rotation_weight = arm[3], arm[4]
    n = len(jacobian)
    for i in range(n):
        a = jacobian[i]
        linear = (a[0], a[1], a[2])
        angular = (a[3], a[4], a[5])
        row = equation[i]
        for j in range(n):
            b = jacobian[j]
            row[j] = position_weight * _dot(linear, b) + rotation_weight * (
                angular[0] * b[3] + angular[1] * b[4] + angular[2] * b[5]
            )
        row[i] += 1.0 + damping
        row[n] = position_weight * _dot(linear, p) + rotation_weight * _dot(angular, r)


@_jitable
def _solve_normal_equations(equation, n, delta):
    # No pivoting. False means a pivot below 1e-14 or a non-finite value.
    for i in range(n):
        row = equation[i]
        pivot = row[i]
        if pivot < 1e-14 or not math.isfinite(pivot):
            return False
        for r in range(i + 1, n):
            lower = equation[r]
            factor = lower[i] / pivot
            for j in range(i + 1, n + 1):
                lower[j] -= factor * row[j]
    for i in range(n - 1, -1, -1):
        row = equation[i]
        known, carry = 0.0, 0.0
        for j in range(i + 1, n):
            known, carry = _add(known, carry, row[j] * delta[j])
        delta[i] = (row[n] - (known + carry)) / row[i]
    for i in range(n):
        if not math.isfinite(delta[i]):
            return False
    return True


@_jitable
def _solve_arm(
    links, arm, previous, target, equation, jacobian, terms, work, joints, pose
):
    # Returns (position error, rotation error), both negative on failure.
    failed = (-1.0, -1.0)
    n = len(links)
    step_rad, position_tolerance, rotation_tolerance = arm[0], arm[1], arm[2]
    q, start, lower, upper, delta = work[0], work[1], work[2], work[3], work[4]
    for i in range(n):
        lower[i] = max(links[i][10], previous[i] - step_rad)
        upper[i] = min(links[i][11], previous[i] + step_rad)
        if lower[i] > upper[i]:
            return failed
        start[i] = max(lower[i], min(upper[i], previous[i]))
        q[i] = start[i]
    goal = (target[0], target[1], target[2])
    goal_rotation = (target[3], target[4], target[5], target[6])
    position_weight, rotation_weight = arm[3], arm[4]
    best_cost = math.inf
    best_position = (0.0, 0.0, 0.0)
    best_rotation = (1.0, 0.0, 0.0, 0.0)
    damping = 0.0

    for _ in range(_MAX_ITERATIONS):
        position, rotation = _forward_kinematics(links, arm, q, terms, jacobian)
        p = (goal[0] - position[0], goal[1] - position[1], goal[2] - position[2])
        residual = multiply(goal_rotation, conjugate(rotation))
        if abs(residual[0]) < _MIN_ROTATION_W:
            return failed
        r = _rotation_vector(residual)
        moved, carry = 0.0, 0.0
        for i in range(n):
            moved, carry = _add(moved, carry, (start[i] - q[i]) * (start[i] - q[i]))
        cost = (
            position_weight * _dot(p, p)
            + rotation_weight * _dot(r, r)
            + (moved + carry)
        )
        if not math.isfinite(cost):
            return failed
        if cost > best_cost:
            damping = max(damping * 10.0, 0.1)
            for i in range(n):
                q[i] = joints[i]
            continue
        for i in range(n):
            joints[i] = q[i]
        best_position = position
        best_rotation = rotation
        if cost < 1e-15 or (
            math.isfinite(best_cost)
            and best_cost > cost
            and best_cost - cost < 1e-10 * (1.0 + cost)
        ):
            break
        best_cost = cost

        _fill_normal_equations(jacobian, arm, p, r, damping, equation)
        for i in range(n):
            equation[i][n] += start[i] - q[i]
        if not _solve_normal_equations(equation, n, delta):
            return failed
        largest = 0.0
        for i in range(n):
            largest = max(largest, abs(delta[i]))
        if largest < 1e-9:
            break
        for i in range(n):
            q[i] = max(lower[i], min(upper[i], q[i] + delta[i]))

    position_error = _norm(
        (
            best_position[0] - goal[0],
            best_position[1] - goal[1],
            best_position[2] - goal[2],
        )
    )
    rotation_error = _norm(
        _rotation_vector(multiply(goal_rotation, conjugate(best_rotation)))
    )
    if position_error > position_tolerance or rotation_error > rotation_tolerance:
        return failed
    joints[n] = min(
        1.0,
        max(previous[n] - _OPENING_STEP, min(previous[n] + _OPENING_STEP, target[7])),
    )
    pose[0], pose[1], pose[2] = best_position
    pose[3], pose[4], pose[5] = _rotation_vector(best_rotation)
    return position_error, rotation_error


@_jitable
def _interpolate(current, following, fraction, terms, angles, targets):
    arms = len(current)
    for i in range(arms):
        a, b, target = current[i], following[i], targets[i]
        for k in range(8):
            target[k] = a[k] + (b[k] - a[k]) * fraction
        x, y, z = _rotation_vector(
            multiply((a[3], -a[4], -a[5], -a[6]), (b[3], b[4], b[5], b[6]))
        )
        target[4], target[5], target[6] = x * fraction, y * fraction, z * fraction
        angles[i] = _norm((target[4], target[5], target[6]))
    _half_angles(angles, arms, terms)
    for i in range(arms):
        a, target, angle = current[i], targets[i], angles[i]
        if angle < 1e-8:
            w = 1.0 - angle * angle / 8.0
            unit, s = 1.0, 0.5 - angle * angle / 48.0
        else:
            w = terms[i][0]
            unit, s = 1.0 / angle, terms[i][1]
        target[3], target[4], target[5], target[6] = multiply(
            (a[3], a[4], a[5], a[6]),
            (
                w,
                target[4] * unit * s,
                target[5] * unit * s,
                target[6] * unit * s,
            ),
        )


@_compile
def _plan(
    links,
    arms,
    levels,
    waypoints,
    equation,
    jacobian,
    terms,
    work,
    targets,
    joints,
    poses,
    errors,
    at,
):
    # Row 0 of joints, poses, and at holds the measured state.
    # A step counts once every arm reaches its target.
    for step in range(len(joints) - 1):
        solved = False
        for level in range(len(levels)):
            time = at[step] + levels[level]
            base = int(time)
            goals = waypoints[base]
            if time > base:
                _interpolate(
                    goals, waypoints[base + 1], time - base, terms, work[0], targets
                )
                goals = targets
            solved = True
            for i in range(len(arms)):
                error = _solve_arm(
                    links[i],
                    arms[i],
                    joints[step][i],
                    goals[i],
                    equation,
                    jacobian,
                    terms,
                    work,
                    joints[step + 1][i],
                    poses[step + 1][i],
                )
                if error[0] < 0.0:
                    solved = False
                    break
                errors[step + 1][i][0], errors[step + 1][i][1] = error
            if solved:
                at[step + 1] = time
                break
        if not solved:
            return step
    return len(joints) - 1


class JointSolution(msgspec.Struct, frozen=True):
    """Solved steps. Row 0 holds the measured state, with zero errors."""

    steps: int
    joints: list[list[list[float]]]
    poses: list[list[list[float]]]
    errors: list[list[list[float]]]
    at: list[float]


def solve_joint_plan(
    *,
    links: list[list[list[float]]],
    arms: list[list[float]],
    levels: tuple[float, ...],
    waypoints: list[list[list[float]]],
    joints: list[list[float]],
    poses: list[list[float]],
    steps: int,
) -> JointSolution:
    """Plan steps of joint motion from the measured joints and contact poses.

    links is [arm, joint, 12]: origin xyz, origin wxyz, axis xyz, lower and upper
    limit. arms is [arm, 19]: joint step, position and rotation tolerance, their
    cost weights, then the end and contact poses. waypoints is [index, arm, 8]:
    xyz, wxyz, opening. joints is [arm, joint + 1] and ends with the opening.
    poses is [arm, 6]: xyz and rotation vector.
    """
    n = len(links[0])
    inputs = [links, arms, levels, waypoints]
    scratch = [
        _zeros(n, n + 1),
        _zeros(n, 6),
        _zeros(n, 2),
        _zeros(5, n),
        _zeros(len(arms), 8),
    ]
    outputs = [
        [joints, *(_zeros(len(arms), n + 1) for _ in range(steps))],
        [poses, *(_zeros(len(arms), 6) for _ in range(steps))],
        [_zeros(len(arms), 2) for _ in range(steps + 1)],
        [0.0] * (steps + 1),
    ]
    if njit is None:
        solved = _plan(*inputs, *scratch, *outputs)
    else:
        arrays = [np.array(value, dtype=np.float64) for value in outputs]
        solved = _plan(
            *(np.array(value, dtype=np.float64) for value in (*inputs, *scratch)),
            *arrays,
        )
        outputs = [value.tolist() for value in arrays]
    return JointSolution(solved, *outputs)


def _zeros(rows: int, columns: int) -> list[list[float]]:
    return [[0.0] * columns for _ in range(rows)]

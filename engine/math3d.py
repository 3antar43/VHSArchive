"""Lightweight 3D matrix and vector helpers using NumPy (row-major, uploaded with GL_TRUE)."""

import math
import numpy as np


def perspective_matrix(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    return np.array([
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, (far + near) / (near - far), (2.0 * far * near) / (near - far)],
        [0.0, 0.0, -1.0, 0.0],
    ], dtype=np.float32)


def look_at_matrix(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    fn = np.linalg.norm(f)
    if fn > 1e-6:
        f = f / fn
    r = np.cross(f, up)
    rn = np.linalg.norm(r)
    if rn > 1e-6:
        r = r / rn
    u = np.cross(r, f)

    mat = np.eye(4, dtype=np.float32)
    mat[0, :3] = r
    mat[1, :3] = u
    mat[2, :3] = -f
    mat[0, 3] = -float(np.dot(r, eye))
    mat[1, 3] = -float(np.dot(u, eye))
    mat[2, 3] = float(np.dot(f, eye))
    return mat


def identity_matrix() -> np.ndarray:
    return np.eye(4, dtype=np.float32)


def model_matrix_trs(pos, yaw: float = 0.0, scale=(1.0, 1.0, 1.0), pitch: float = 0.0) -> np.ndarray:
    """Build T * Ry(yaw) * Rx(pitch) * S matrix (row-major)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    sx, sy_s, sz = scale

    # R = Ry * Rx
    r00 = cy
    r01 = sy * sp
    r02 = sy * cp
    r10 = 0.0
    r11 = cp
    r12 = -sp
    r20 = -sy
    r21 = cy * sp
    r22 = cy * cp

    return np.array([
        [r00 * sx, r01 * sy_s, r02 * sz, pos[0]],
        [r10 * sx, r11 * sy_s, r12 * sz, pos[1]],
        [r20 * sx, r21 * sy_s, r22 * sz, pos[2]],
        [0.0,      0.0,        0.0,      1.0],
    ], dtype=np.float32)

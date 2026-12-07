"""PS1 Dark Woods survival horror (Slender: The Eight Pages / Joy of Creation: Forest / Silent Hill style)."""

from dataclasses import dataclass
import math
import random
import numpy as np
import pygame
from OpenGL.GL import *

from engine.audio import SoundBank
from engine.gl_core import (
    AppSettings,
    DisplayManager,
    Mesh,
    PostProcessor,
    compile_shader_program,
    create_texture_array,
    is_fullscreen_shortcut,
)
from engine.pause_menu import PauseMenu
from engine.math3d import identity_matrix, look_at_matrix, model_matrix_trs, perspective_matrix
from engine.mesh_primitives import push_bevel_box, push_cylinder, push_ellipsoid, push_tube
from engine.shaders import FOREST_FRAG_SRC, WORLD_VERT_SRC
from engine.textures import (
    FOR_BARK,
    FOR_BEACON,
    FOR_CONCRETE,
    FOR_ENTITY_BODY,
    FOR_ENTITY_HEAD,
    FOR_FENCE,
    FOR_GROUND,
    FOR_PAGE_BASE,
    FOR_PINE_FOLIAGE,
    FOR_RUST_METAL,
    FOR_TRAIL,
    FOR_TRUCK,
    FOR_WASH_TILE,
    FOR_WOOD_PLANK,
    build_forest_textures,
)

WORLD_HALF = 74.0     # Player playable half-extent inside chain-link perimeter
FENCE_HALF = 75.5
GROUND_HALF = 96.0
EYE_HEIGHT = 1.68

# 8 Landmarks: (name, x, z, clear_radius, page_quote)
LANDMARK_SPECS = [
    ("ABANDONED SHACK",   28.0, -26.0, 9.5,  "ALWAYS WATCHES — NO EYES"),
    ("CONCRETE WASHHOUSE", -32.0, -28.0, 10.5, "DON'T LOOK... OR IT TAKES YOU"),
    ("RUSTED OIL SILOS",   4.0, -52.0, 10.0, "NO NO NO NO NO NO"),
    ("STANDING STONES",  -52.0,   4.0, 10.0, "IT FOLLOWS"),
    ("ABANDONED TRUCK",  -34.0,  42.0, 9.0,  "CAN'T RUN"),
    ("WOOD WATCHTOWER",    8.0,  50.0, 9.5,  "LEAVE ME ALONE"),
    ("THE DEAD GIANT",    48.0,  12.0, 9.0,  "HELP ME — IT IS HERE"),
    ("RADIO PYLON",       44.0,  46.0, 10.5, "LOOK BEHIND YOU"),
]

# Winding dirt paths connecting spawn clearing (0,0) and the 8 landmarks
TRAIL_SEGMENTS = [
    ((0.0, 0.0), (28.0, -20.0)),
    ((0.0, 0.0), (-26.0, -22.0)),
    ((0.0, 0.0), (-30.0, 36.0)),
    ((0.0, 0.0), (42.0, 12.0)),
    ((28.0, -20.0), (4.0, -46.0)),
    ((4.0, -46.0), (-26.0, -22.0)),
    ((-26.0, -22.0), (-46.0, 4.0)),
    ((-46.0, 4.0), (-30.0, 36.0)),
    ((-30.0, 36.0), (8.0, 44.0)),
    ((8.0, 44.0), (38.0, 44.0)),
    ((38.0, 44.0), (42.0, 12.0)),
    ((42.0, 12.0), (28.0, -20.0)),
]


@dataclass
class PageItem:
    index: int
    pos: np.ndarray
    normal: np.ndarray
    landmark_name: str
    quote: str
    collected: bool = False
    mesh: Mesh | None = None


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def terrain_height(x: float, z: float) -> float:
    """Gentle rolling forest hills, smoothly flattened at spawn & all 8 landmarks."""
    raw = (
        1.15 * math.sin(x * 0.044) * math.cos(z * 0.039)
        + 0.72 * math.sin((x + z) * 0.062)
        + 0.42 * math.cos(x * 0.085 - z * 0.058)
    )
    # Flatten spawn clearing
    flat = _smoothstep(6.0, 15.0, math.hypot(x, z))
    # Flatten each landmark footprint so cabins/ruins/silos sit level
    for _, lx, lz, rad, _ in LANDMARK_SPECS:
        d = math.hypot(x - lx, z - lz)
        flat = min(flat, _smoothstep(rad * 0.65, rad * 1.45, d))
    return raw * flat


def _dist_to_segment(px: float, pz: float, a: tuple[float, float], b: tuple[float, float]) -> float:
    ax, az = a
    bx, bz = b
    vx, vz = bx - ax, bz - az
    l2 = vx * vx + vz * vz
    if l2 < 1e-6:
        return math.hypot(px - ax, pz - az)
    t = max(0.0, min(1.0, ((px - ax) * vx + (pz - az) * vz) / l2))
    return math.hypot(px - (ax + t * vx), pz - (az + t * vz))


def _near_trail(x: float, z: float, width: float = 2.5) -> bool:
    for a, b in TRAIL_SEGMENTS:
        if _dist_to_segment(x, z, a, b) < width:
            return True
    return False


def _push_tri(verts: list[float], p0, p1, p2, n, uv0, uv1, uv2, tex: float, mat_kind: float = 0.0, emissive: float = 0.0):
    for p, uv in ((p0, uv0), (p1, uv1), (p2, uv2)):
        verts.extend((
            p[0], p[1], p[2],
            n[0], n[1], n[2],
            uv[0], uv[1],
            tex, mat_kind, emissive,
        ))


def _push_quad(verts: list[float], p0, p1, p2, p3, n, uv0, uv1, uv2, uv3, tex: float, mat_kind: float = 0.0, emissive: float = 0.0):
    _push_tri(verts, p0, p1, p2, n, uv0, uv1, uv2, tex, mat_kind, emissive)
    _push_tri(verts, p0, p2, p3, n, uv0, uv2, uv3, tex, mat_kind, emissive)


def _push_box(
    verts: list[float],
    x0: float, y0: float, z0: float,
    x1: float, y1: float, z1: float,
    tex_side: float, tex_top: float | None = None,
    uv_scale: float = 0.5, mat_kind: float = 0.0, emissive: float = 0.0,
    colliders: list[tuple[float, float, float, float]] | None = None,
    include_bottom: bool = False,
):
    if tex_top is None:
        tex_top = tex_side
    w = max(0.25, (x1 - x0) * uv_scale)
    d = max(0.25, (z1 - z0) * uv_scale)
    h = max(0.25, (y1 - y0) * uv_scale)
    # Top
    _push_quad(verts, (x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1),
               (0, 1, 0), (0, 0), (w, 0), (w, d), (0, d), tex_top, mat_kind, emissive)
    if include_bottom:
        _push_quad(verts, (x0, y0, z0), (x0, y0, z1), (x1, y0, z1), (x1, y0, z0),
                   (0, -1, 0), (0, 0), (0, d), (w, d), (w, 0), tex_top, mat_kind, emissive)
    # -Z
    _push_quad(verts, (x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0),
               (0, 0, -1), (0, 0), (w, 0), (w, h), (0, h), tex_side, mat_kind, emissive)
    # +Z
    _push_quad(verts, (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
               (0, 0, 1), (0, 0), (w, 0), (w, h), (0, h), tex_side, mat_kind, emissive)
    # -X
    _push_quad(verts, (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0),
               (-1, 0, 0), (0, 0), (d, 0), (d, h), (0, h), tex_side, mat_kind, emissive)
    # +X
    _push_quad(verts, (x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1),
               (1, 0, 0), (0, 0), (d, 0), (d, h), (0, h), tex_side, mat_kind, emissive)
    if colliders is not None:
        colliders.append((x0, z0, x1, z1))


def _push_cylinder(
    verts: list[float],
    cx: float, y0: float, cz: float,
    r_bot: float, r_top: float, height: float,
    sides: int, tex: float, mat_kind: float = 0.0,
    uv_x_rep: float = 2.0, uv_y_rep: float = 2.0, cap_top: bool = False,
):
    y1 = y0 + height
    for i in range(sides):
        a0 = (i / sides) * math.tau
        a1 = ((i + 1) / sides) * math.tau
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        nx, nz = math.cos((a0 + a1) * 0.5), math.sin((a0 + a1) * 0.5)
        u0 = (i / sides) * uv_x_rep
        u1 = ((i + 1) / sides) * uv_x_rep

        p0 = (cx + c0 * r_bot, y0, cz + s0 * r_bot)
        p1 = (cx + c1 * r_bot, y0, cz + s1 * r_bot)
        p2 = (cx + c1 * r_top, y1, cz + s1 * r_top)
        p3 = (cx + c0 * r_top, y1, cz + s0 * r_top)
        _push_quad(verts, p0, p1, p2, p3, (nx, 0.15, nz),
                   (u0, 0.0), (u1, 0.0), (u1, uv_y_rep), (u0, uv_y_rep), tex, mat_kind)
        if cap_top and r_top > 0.02:
            _push_tri(verts, (cx, y1, cz), p3, p2, (0, 1, 0),
                      (0.5, 0.5), (0.5 + c0 * 0.5, 0.5 + s0 * 0.5), (0.5 + c1 * 0.5, 0.5 + s1 * 0.5), tex, mat_kind)


def _make_page_mesh(pos: np.ndarray, normal: np.ndarray, page_idx: int) -> Mesh:
    """Create a double-checked right-side-up 3D quad for a collectible cursed page."""
    nx, _, nz = float(normal[0]), 0.0, float(normal[2])
    nlen = max(math.hypot(nx, nz), 1e-6)
    nx /= nlen
    nz /= nlen
    # Viewer's right axis along wall face: R = (nz, 0, -nx)
    rx, rz = nz, -nx
    hw, hh = 0.24, 0.30
    cx, cy, cz = float(pos[0]), float(pos[1]), float(pos[2])

    p0 = (cx - rx * hw, cy - hh, cz - rz * hw)
    p1 = (cx + rx * hw, cy - hh, cz + rz * hw)
    p2 = (cx + rx * hw, cy + hh, cz + rz * hw)
    p3 = (cx - rx * hw, cy + hh, cz - rz * hw)

    verts: list[float] = []
    _push_quad(
        verts, p0, p1, p2, p3, (nx, 0.0, nz),
        (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
        float(FOR_PAGE_BASE + page_idx), 1.0, 0.0,
    )
    return Mesh(np.array(verts, dtype=np.float32))


def build_stalker_mesh(detailed: bool = True) -> Mesh:
    """Build a towering 2.85m gaunt Slender figure centered at (0,0,0) facing +Z."""
    v: list[float] = []
    if detailed:
        # Tapered gaunt suited legs & arms + smooth oval pale featureless head + curved tendrils!
        push_cylinder(v, -0.13, 0.0, 0.0, 1.32, 0.065, 0.085, float(FOR_ENTITY_BODY), segments=8, mat=2.0)
        push_cylinder(v,  0.13, 0.0, 0.0, 1.32, 0.065, 0.085, float(FOR_ENTITY_BODY), segments=8, mat=2.0)
        push_bevel_box(v, -0.27, 1.28, -0.13, 0.27, 2.34, 0.13, float(FOR_ENTITY_BODY), bevel=0.05, uv_scale=0.95, mat=2.0)
        push_tube(v, (-0.31, 2.26, 0.0), (-0.36, 0.84, 0.04), 0.072, 0.044, float(FOR_ENTITY_BODY), segments=7, mat=2.0)
        push_tube(v, ( 0.31, 2.26, 0.0), ( 0.36, 0.84, 0.04), 0.072, 0.044, float(FOR_ENTITY_BODY), segments=7, mat=2.0)
        push_cylinder(v, 0.0, 2.32, 0.0, 2.48, 0.065, 0.060, float(FOR_ENTITY_HEAD), segments=8, mat=4.0)
        push_ellipsoid(v, 0.0, 2.68, 0.02, 0.16, 0.24, 0.18, float(FOR_ENTITY_HEAD), rings=7, sectors=12, mat=4.0)
        for sx, sy, sz, ex, ey, ez in (
            (-0.22, 2.25, -0.14, -1.20, 2.98, -0.46),
            ( 0.22, 2.25, -0.14,  1.20, 2.98, -0.46),
            (-0.20, 1.95, -0.14, -1.08, 1.52, -0.44),
            ( 0.20, 1.95, -0.14,  1.08, 1.52, -0.44),
        ):
            mx, my, mz = (sx + ex) * 0.5, (sy + ey) * 0.5 + 0.18, (sz + ez) * 0.5 - 0.12
            push_tube(v, (sx, sy, sz), (mx, my, mz), 0.052, 0.034, float(FOR_ENTITY_BODY), segments=6, mat=2.0)
            push_tube(v, (mx, my, mz), (ex, ey, ez), 0.034, 0.008, float(FOR_ENTITY_BODY), segments=6, mat=2.0)
    else:
        _push_box(v, -0.22, 0.0, -0.10, -0.05, 1.32, 0.10, float(FOR_ENTITY_BODY), uv_scale=1.0, mat_kind=2.0)
        _push_box(v,  0.05, 0.0, -0.10,  0.22, 1.32, 0.10, float(FOR_ENTITY_BODY), uv_scale=1.0, mat_kind=2.0)
        _push_box(v, -0.28, 1.28, -0.14, 0.28, 2.34, 0.14, float(FOR_ENTITY_BODY), uv_scale=0.95, mat_kind=2.0)
        _push_box(v, -0.42, 0.86, -0.08, -0.28, 2.28, 0.08, float(FOR_ENTITY_BODY), uv_scale=1.0, mat_kind=2.0)
        _push_box(v,  0.28, 0.86, -0.08,  0.42, 2.28, 0.08, float(FOR_ENTITY_BODY), uv_scale=1.0, mat_kind=2.0)
        _push_box(v, -0.07, 2.34, -0.07, 0.07, 2.46, 0.07, float(FOR_ENTITY_HEAD), uv_scale=1.0, mat_kind=4.0)
        hx0, hy0, hz0, hx1, hy1, hz1 = -0.17, 2.44, -0.16, 0.17, 2.88, 0.18
        _push_quad(v, (hx0, hy0, hz1), (hx1, hy0, hz1), (hx1, hy1, hz1), (hx0, hy1, hz1), (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(FOR_ENTITY_HEAD), 4.0)
        _push_quad(v, (hx1, hy0, hz0), (hx0, hy0, hz0), (hx0, hy1, hz0), (hx1, hy1, hz0), (0, 0, -1), (0, 0), (1, 0), (1, 1), (0, 1), float(FOR_ENTITY_HEAD), 4.0)
        _push_quad(v, (hx0, hy0, hz0), (hx0, hy0, hz1), (hx0, hy1, hz1), (hx0, hy1, hz0), (-1, 0, 0), (0, 0), (1, 0), (1, 1), (0, 1), float(FOR_ENTITY_HEAD), 4.0)
        _push_quad(v, (hx1, hy0, hz1), (hx1, hy0, hz0), (hx1, hy1, hz0), (hx1, hy1, hz1), (1, 0, 0), (0, 0), (1, 0), (1, 1), (0, 1), float(FOR_ENTITY_HEAD), 4.0)
        _push_quad(v, (hx0, hy1, hz0), (hx1, hy1, hz0), (hx1, hy1, hz1), (hx0, hy1, hz1), (0, 1, 0), (0, 0), (1, 0), (1, 1), (0, 1), float(FOR_ENTITY_HEAD), 4.0)
        for sx, sy, sz, ex, ey, ez in (
            (-0.22, 2.25, -0.14, -1.15, 2.95, -0.45),
            ( 0.22, 2.25, -0.14,  1.15, 2.95, -0.45),
            (-0.20, 1.95, -0.14, -1.05, 1.55, -0.42),
            ( 0.20, 1.95, -0.14,  1.05, 1.55, -0.42),
        ):
            mx, my, mz = (sx + ex) * 0.5, (sy + ey) * 0.5 + 0.18, (sz + ez) * 0.5 - 0.12
            t_w = 0.055
            _push_quad(v, (sx, sy - t_w, sz), (mx, my - t_w * 0.7, mz), (mx, my + t_w * 0.7, mz), (sx, sy + t_w, sz), (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(FOR_ENTITY_BODY), 2.0)
            _push_tri(v, (mx, my - t_w * 0.7, mz), (ex, ey, ez), (mx, my + t_w * 0.7, mz), (0, 0, 1), (0, 0), (1, 0.5), (0, 1), float(FOR_ENTITY_BODY), 2.0)
    return Mesh(np.array(v, dtype=np.float32))


def build_forest_world(detailed: bool = True) -> tuple[Mesh, list[tuple[float, float, float, float]], list[tuple[float, float, float]], list[PageItem], np.ndarray]:
    """Build static PS1 forest terrain, fence, ~310 trees, 8 iconic landmarks, colliders, and 8 pages.

    Returns:
        world_mesh: Static Mesh for the entire forest environment
        box_colliders: list of (x0, z0, x1, z1) AABB colliders
        cyl_colliders: list of (cx, cz, radius) cylinder colliders (trees, silos, stones)
        pages: list of 8 PageItem objects (each with its own removable Mesh)
        beacon_pos: vec3 world position of the Radio Pylon pulsing red beacon
    """
    verts: list[float] = []
    box_colliders: list[tuple[float, float, float, float]] = []
    cyl_colliders: list[tuple[float, float, float]] = []
    page_specs: list[tuple[np.ndarray, np.ndarray]] = []  # (pos, normal)

    # ------------------------------------------------------------------
    # 1. Rolling Terrain Grid (64x64 cells covering -96..+96)
    # ------------------------------------------------------------------
    grid_n = 64
    step = (GROUND_HALF * 2.0) / grid_n

    def t_norm(x: float, z: float) -> tuple[float, float, float]:
        eps = 0.5
        hx = terrain_height(x + eps, z) - terrain_height(x - eps, z)
        hz = terrain_height(x, z + eps) - terrain_height(x, z - eps)
        nx, ny, nz = -hx / (2.0 * eps), 1.0, -hz / (2.0 * eps)
        inv = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz)
        return (nx * inv, ny * inv, nz * inv)

    for gz in range(grid_n):
        z0 = -GROUND_HALF + gz * step
        z1 = z0 + step
        for gx in range(grid_n):
            x0 = -GROUND_HALF + gx * step
            x1 = x0 + step
            cx, cz = (x0 + x1) * 0.5, (z0 + z1) * 0.5
            # Subtle, broken sparse gravel footpath (NOT an obvious glowing highway!)
            is_sparse_gravel = _near_trail(cx, cz, 1.65) and (((gx * 19 + gz * 37) % 5) != 0)
            tex = float(FOR_TRAIL) if is_sparse_gravel else float(FOR_GROUND)

            p0 = (x0, terrain_height(x0, z0), z0)
            p1 = (x1, terrain_height(x1, z0), z0)
            p2 = (x1, terrain_height(x1, z1), z1)
            p3 = (x0, terrain_height(x0, z1), z1)
            n = t_norm(cx, cz)
            _push_quad(verts, p0, p1, p2, p3, n, (0, 0), (1, 0), (1, 1), (0, 1), tex, 0.0)

    # ------------------------------------------------------------------
    # 2. Rusted Chain-Link Perimeter Fence around ±FENCE_HALF
    # ------------------------------------------------------------------
    f_seg = 3.0
    f_count = int((FENCE_HALF * 2.0) / f_seg)
    fh = 2.65
    for i in range(f_count):
        t0 = -FENCE_HALF + i * f_seg
        t1 = t0 + f_seg
        # North (-Z), South (+Z), West (-X), East (+X)
        edges = [
            ((t0, -FENCE_HALF), (t1, -FENCE_HALF), (0, 0, 1)),
            ((t1,  FENCE_HALF), (t0,  FENCE_HALF), (0, 0, -1)),
            ((-FENCE_HALF, t1), (-FENCE_HALF, t0), (1, 0, 0)),
            (( FENCE_HALF, t0), ( FENCE_HALF, t1), (-1, 0, 0)),
        ]
        for (ax, az), (bx, bz), norm in edges:
            ya = terrain_height(ax, az) - 0.1
            yb = terrain_height(bx, bz) - 0.1
            _push_quad(verts, (ax, ya, az), (bx, yb, bz), (bx, yb + fh, bz), (ax, ya + fh, az),
                       norm, (0, 0), (1, 0), (1, 1), (0, 1), float(FOR_FENCE), 3.0)

    # ------------------------------------------------------------------
    # 3. Eight Iconic Landmarks + Exact Page Placements
    # ------------------------------------------------------------------
    # Landmark 0: Abandoned Wood Shack (28, -26) — enterable from +Z south door
    lx, lz = LANDMARK_SPECS[0][1], LANDMARK_SPECS[0][2]
    ly = terrain_height(lx, lz)
    _push_box(verts, lx - 3.0, ly - 0.15, lz - 2.6, lx + 3.0, ly + 0.08, lz + 2.6,
              float(FOR_WOOD_PLANK), uv_scale=0.6)  # Floorboards
    # Back north wall, west wall, east wall, front split doorway wall
    _push_box(verts, lx - 3.0, ly, lz - 2.6, lx + 3.0, ly + 3.1, lz - 2.35, float(FOR_WOOD_PLANK), colliders=box_colliders)
    _push_box(verts, lx - 3.0, ly, lz - 2.35, lx - 2.75, ly + 3.1, lz + 2.6, float(FOR_WOOD_PLANK), colliders=box_colliders)
    _push_box(verts, lx + 2.75, ly, lz - 2.35, lx + 3.0, ly + 3.1, lz + 2.6, float(FOR_WOOD_PLANK), colliders=box_colliders)
    _push_box(verts, lx - 2.75, ly, lz + 2.35, lx - 0.75, ly + 3.1, lz + 2.6, float(FOR_WOOD_PLANK), colliders=box_colliders)
    _push_box(verts, lx + 0.75, ly, lz + 2.35, lx + 2.75, ly + 3.1, lz + 2.6, float(FOR_WOOD_PLANK), colliders=box_colliders)
    _push_box(verts, lx - 0.75, ly + 2.25, lz + 2.35, lx + 0.75, ly + 3.1, lz + 2.6, float(FOR_WOOD_PLANK))
    # Overhanging roof slab
    _push_box(verts, lx - 3.4, ly + 3.05, lz - 3.0, lx + 3.4, ly + 3.35, lz + 3.0, float(FOR_RUST_METAL), include_bottom=True)
    page_specs.append((np.array([lx, ly + 1.55, lz - 2.30], dtype=np.float32), np.array([0.0, 0.0, 1.0], dtype=np.float32)))

    # Landmark 1: Concrete Washhouse / Restroom Block (-32, -28) — classic Slender tiled interior!
    lx, lz = LANDMARK_SPECS[1][1], LANDMARK_SPECS[1][2]
    ly = terrain_height(lx, lz)
    _push_box(verts, lx - 4.0, ly - 0.15, lz - 3.5, lx + 4.0, ly + 0.06, lz + 3.5, float(FOR_WASH_TILE))
    _push_box(verts, lx - 4.0, ly, lz - 3.5, lx + 4.0, ly + 3.1, lz - 3.2, float(FOR_CONCRETE), colliders=box_colliders)
    _push_box(verts, lx - 4.0, ly, lz - 3.2, lx - 3.7, ly + 3.1, lz + 3.5, float(FOR_CONCRETE), colliders=box_colliders)
    _push_box(verts, lx + 3.7, ly, lz - 3.2, lx + 4.0, ly + 3.1, lz + 3.5, float(FOR_CONCRETE), colliders=box_colliders)
    # South wall with wide doorway in middle
    _push_box(verts, lx - 3.7, ly, lz + 3.2, lx - 1.1, ly + 3.1, lz + 3.5, float(FOR_CONCRETE), colliders=box_colliders)
    _push_box(verts, lx + 1.1, ly, lz + 3.2, lx + 3.7, ly + 3.1, lz + 3.5, float(FOR_CONCRETE), colliders=box_colliders)
    # Creepy tiled interior baffle walls (classic Slender bathroom maze feel!)
    _push_box(verts, lx - 1.5, ly, lz - 0.3, lx + 2.4, ly + 2.8, lz + 0.0, float(FOR_WASH_TILE), colliders=box_colliders)
    _push_box(verts, lx - 2.2, ly, lz - 2.0, lx - 1.9, ly + 2.6, lz + 1.4, float(FOR_WASH_TILE), colliders=box_colliders)
    # Roof slab
    _push_box(verts, lx - 4.2, ly + 3.05, lz - 3.7, lx + 4.2, ly + 3.4, lz + 3.7, float(FOR_CONCRETE), include_bottom=True)
    # Page pinned on the north side of the tiled inner wall
    page_specs.append((np.array([lx + 0.4, ly + 1.55, lz - 0.35], dtype=np.float32), np.array([0.0, 0.0, -1.0], dtype=np.float32)))

    # Landmark 2: Twin Rusted Oil Silos (4, -52)
    lx, lz = LANDMARK_SPECS[2][1], LANDMARK_SPECS[2][2]
    ly = terrain_height(lx, lz)
    _push_cylinder(verts, lx - 2.6, ly - 0.2, lz, 2.0, 2.0, 7.6, 10, float(FOR_RUST_METAL), uv_x_rep=3.0, uv_y_rep=3.0, cap_top=True)
    _push_cylinder(verts, lx + 2.6, ly - 0.2, lz, 2.0, 2.0, 6.8, 10, float(FOR_RUST_METAL), uv_x_rep=3.0, uv_y_rep=3.0, cap_top=True)
    _push_box(verts, lx - 2.6, ly + 4.6, lz - 0.35, lx + 2.6, ly + 5.1, lz + 0.35, float(FOR_RUST_METAL), include_bottom=True)
    cyl_colliders.append((lx - 2.6, lz, 2.15))
    cyl_colliders.append((lx + 2.6, lz, 2.15))
    page_specs.append((np.array([lx - 2.6, ly + 1.65, lz + 2.06], dtype=np.float32), np.array([0.0, 0.0, 1.0], dtype=np.float32)))

    # Landmark 3: Standing Stone Pillars (-52, 4)
    lx, lz = LANDMARK_SPECS[3][1], LANDMARK_SPECS[3][2]
    ly = terrain_height(lx, lz)
    for i in range(6):
        ang = (i / 6.0) * math.tau
        px = lx + math.cos(ang) * 5.2
        pz = lz + math.sin(ang) * 5.2
        ph = 3.4 + (i % 3) * 0.7
        _push_box(verts, px - 0.55, ly - 0.2, pz - 0.55, px + 0.55, ly + ph, pz + 0.55,
                  float(FOR_CONCRETE), colliders=box_colliders)
    # Central stone obelisk
    _push_box(verts, lx - 0.75, ly - 0.2, lz - 0.75, lx + 0.75, ly + 3.0, lz + 0.75,
              float(FOR_CONCRETE), colliders=box_colliders)
    page_specs.append((np.array([lx + 0.80, ly + 1.60, lz], dtype=np.float32), np.array([1.0, 0.0, 0.0], dtype=np.float32)))

    # Landmark 4: Abandoned Rusted Truck (-34, 42)
    lx, lz = LANDMARK_SPECS[4][1], LANDMARK_SPECS[4][2]
    ly = terrain_height(lx, lz)
    # Cargo box + cab + hood + dark wheels
    _push_box(verts, lx - 2.6, ly + 0.65, lz - 1.15, lx + 0.8, ly + 2.75, lz + 1.15,
              float(FOR_TRUCK), colliders=box_colliders, include_bottom=True)
    _push_box(verts, lx + 0.8, ly + 0.60, lz - 1.05, lx + 2.2, ly + 2.30, lz + 1.05,
              float(FOR_TRUCK), colliders=box_colliders, include_bottom=True)
    _push_box(verts, lx + 2.2, ly + 0.55, lz - 1.00, lx + 3.2, ly + 1.50, lz + 1.00,
              float(FOR_RUST_METAL), colliders=box_colliders, include_bottom=True)
    for wx in (lx - 1.7, lx + 2.1):
        for wz in (lz - 1.18, lz + 1.18):
            _push_box(verts, wx - 0.42, ly, wz - 0.16, wx + 0.42, ly + 0.82, wz + 0.16, float(FOR_ENTITY_BODY))
    page_specs.append((np.array([lx - 0.9, ly + 1.65, lz - 1.20], dtype=np.float32), np.array([0.0, 0.0, -1.0], dtype=np.float32)))

    # Landmark 5: Wooden Watchtower (8, 50)
    lx, lz = LANDMARK_SPECS[5][1], LANDMARK_SPECS[5][2]
    ly = terrain_height(lx, lz)
    for sx in (-2.0, 2.0):
        for sz in (-2.0, 2.0):
            _push_box(verts, lx + sx - 0.24, ly - 0.2, lz + sz - 0.24, lx + sx + 0.24, ly + 6.4, lz + sz + 0.24,
                      float(FOR_WOOD_PLANK), colliders=box_colliders)
    # Elevated wooden lookout platform & upper walls
    _push_box(verts, lx - 2.6, ly + 6.2, lz - 2.6, lx + 2.6, ly + 6.55, lz + 2.6, float(FOR_WOOD_PLANK), include_bottom=True)
    _push_box(verts, lx - 2.4, ly + 6.55, lz - 2.4, lx + 2.4, ly + 8.7, lz + 2.4, float(FOR_WOOD_PLANK))
    _push_box(verts, lx - 2.9, ly + 8.65, lz - 2.9, lx + 2.9, ly + 9.05, lz + 2.9, float(FOR_RUST_METAL), include_bottom=True)
    page_specs.append((np.array([lx - 2.0, ly + 1.65, lz - 2.29], dtype=np.float32), np.array([0.0, 0.0, -1.0], dtype=np.float32)))

    # Landmark 6: The Dead Giant & Trail Signpost (48, 12)
    lx, lz = LANDMARK_SPECS[6][1], LANDMARK_SPECS[6][2]
    ly = terrain_height(lx, lz)
    _push_cylinder(verts, lx, ly - 0.3, lz, 1.35, 0.72, 9.2, 7, float(FOR_BARK), uv_x_rep=3.0, uv_y_rep=4.0, cap_top=True)
    cyl_colliders.append((lx, lz, 1.4))
    # Weathered wooden trail sign nearby facing west toward player trails
    sx, sz = lx - 3.0, lz + 0.8
    sy = terrain_height(sx, sz)
    _push_box(verts, sx - 0.12, sy - 0.1, sz - 0.12, sx + 0.12, sy + 2.25, sz + 0.12, float(FOR_WOOD_PLANK), colliders=box_colliders)
    _push_box(verts, sx - 0.18, sy + 1.25, sz - 0.65, sx + 0.18, sy + 2.15, sz + 0.65, float(FOR_WOOD_PLANK))
    page_specs.append((np.array([sx - 0.23, sy + 1.68, sz], dtype=np.float32), np.array([-1.0, 0.0, 0.0], dtype=np.float32)))

    # Landmark 7: Radio Pylon & Generator Shed (44, 46) — pulsing red beacon visible across the woods!
    lx, lz = LANDMARK_SPECS[7][1], LANDMARK_SPECS[7][2]
    ly = terrain_height(lx, lz)
    # Corrugated metal generator shed
    _push_box(verts, lx - 2.2, ly - 0.1, lz - 1.6, lx + 1.4, ly + 2.6, lz + 1.6,
              float(FOR_RUST_METAL), colliders=box_colliders)
    # Tall steel pylon legs rising to 13m
    px, pz = lx + 3.4, lz
    for ox in (-0.9, 0.9):
        for oz in (-0.9, 0.9):
            _push_box(verts, px + ox - 0.12, ly - 0.2, pz + oz - 0.12, px + ox + 0.12, ly + 12.6, pz + oz + 0.12,
                      float(FOR_RUST_METAL))
    cyl_colliders.append((px, pz, 1.2))
    # Horizontal tower cross-braces
    for bh in (3.0, 6.0, 9.0, 12.2):
        _push_box(verts, px - 1.0, ly + bh, pz - 1.0, px + 1.0, ly + bh + 0.22, pz + 1.0, float(FOR_RUST_METAL), include_bottom=True)
    # Glowing pulsing red beacon lamp at top of tower
    beacon_pos = np.array([px, ly + 12.95, pz], dtype=np.float32)
    _push_box(verts, px - 0.32, ly + 12.55, pz - 0.32, px + 0.32, ly + 13.25, pz + 0.32,
              float(FOR_BEACON), float(FOR_BEACON), uv_scale=1.0, mat_kind=0.0, emissive=1.0)
    page_specs.append((np.array([lx - 2.25, ly + 1.58, lz], dtype=np.float32), np.array([-1.0, 0.0, 0.0], dtype=np.float32)))

    # Build individual removable meshes for all 8 pages
    pages: list[PageItem] = []
    for idx, (pos, norm) in enumerate(page_specs):
        name = LANDMARK_SPECS[idx][0]
        quote = LANDMARK_SPECS[idx][4]
        pages.append(PageItem(
            index=idx,
            pos=pos,
            normal=norm,
            landmark_name=name,
            quote=quote,
            collected=False,
            mesh=_make_page_mesh(pos, norm, idx),
        ))

    # ------------------------------------------------------------------
    # 4. Dense Low-Poly PS1 Pine & Dead Forest (~310 trees)
    # ------------------------------------------------------------------
    rng = random.Random(19991031)
    placed_trees: list[tuple[float, float]] = []

    def can_place_tree(tx: float, tz: float) -> bool:
        if math.hypot(tx, tz) < 8.5:
            return False
        if _near_trail(tx, tz, 3.1):
            return False
        for _, lx0, lz0, rad, _ in LANDMARK_SPECS:
            if math.hypot(tx - lx0, tz - lz0) < rad:
                return False
        # Avoid hugging fence line too closely inside
        if abs(abs(tx) - FENCE_HALF) < 2.2 or abs(abs(tz) - FENCE_HALF) < 2.2:
            return False
        for px0, pz0 in placed_trees:
            if (tx - px0) ** 2 + (tz - pz0) ** 2 < 12.5:
                return False
        return True

    attempts = 0
    while len(placed_trees) < 310 and attempts < 4500:
        attempts += 1
        tx = rng.uniform(-89.0, 89.0)
        tz = rng.uniform(-89.0, 89.0)
        if not can_place_tree(tx, tz):
            continue
        placed_trees.append((tx, tz))
        ty = terrain_height(tx, tz) - 0.30
        scale_h = rng.uniform(0.82, 1.38)
        trunk_h = 8.5 * scale_h
        trunk_r = rng.uniform(0.28, 0.44)
        is_dead = rng.random() < 0.14

        # Tapered pine bark trunk & layered drooping evergreen canopies (richer 8-sided trunks in Detailed mode!)
        tree_sides = 8 if detailed else 5
        _push_cylinder(verts, tx, ty, tz, trunk_r, trunk_r * 0.25, trunk_h, tree_sides, float(FOR_BARK), uv_x_rep=1.5, uv_y_rep=3.0)
        if not is_dead:
            for tier, (y_frac, r_bot, h_tier) in enumerate((
                (0.28, 2.35 * scale_h, 3.2 * scale_h),
                (0.54, 1.85 * scale_h, 2.9 * scale_h),
                (0.76, 1.25 * scale_h, 2.5 * scale_h),
            )):
                _push_cylinder(
                    verts, tx, ty + trunk_h * y_frac, tz,
                    r_bot, 0.08, h_tier, tree_sides, float(FOR_PINE_FOLIAGE),
                    mat_kind=3.0, uv_x_rep=2.0, uv_y_rep=1.0,
                )

        if abs(tx) < WORLD_HALF + 1.0 and abs(tz) < WORLD_HALF + 1.0:
            cyl_colliders.append((tx, tz, trunk_r + 0.18))

    return Mesh(np.array(verts, dtype=np.float32)), box_colliders, cyl_colliders, pages, beacon_pos


def _draw_forest_osd(
    surf: pygame.Surface,
    elapsed: float,
    settings: AppSettings,
    pages_found: int,
    stamina: float,
    battery: float,
    flashlight_on: bool,
    near_page: PageItem | None,
    banner_text: str,
    banner_timer: float,
    state: str,
    show_help: bool,
    fonts: dict,
    static_level: float,
    debug_fly: bool = False,
    debug_bright: bool = False,
    player_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    debug_info: str = "",
    fps: float = 60.0,
) -> None:
    surf.fill((0, 0, 0, 0))
    w, h = surf.get_size()
    f_xl, f_lg, f_md, f_sm = fonts["xl"], fonts["lg"], fonts["md"], fonts["sm"]

    white = (238, 240, 234)
    dim = (192, 198, 194)
    red = (238, 52, 46)
    pale_yellow = (242, 228, 154)
    cyan = (115, 240, 225)
    shadow = (6, 8, 10)

    def draw_txt(font, text: str, x: int, y: int, col):
        surf.blit(font.render(text, False, shadow), (x + 1, y + 1))
        surf.blit(font.render(text, False, col), (x, y))

    # Full-screen End States (Caught / Victory)
    if state == "dead":
        overlay_bg = pygame.Surface((w, h), pygame.SRCALPHA)
        overlay_bg.fill((12, 14, 26, 215))
        surf.blit(overlay_bg, (0, 0))
        t1 = "NO SIGNAL // TAPE CORRUPTED"
        t2 = f"PAGES RECOVERED: {pages_found} / 8    TIME: {int(elapsed // 60):02d}:{int(elapsed % 60):02d}"
        t3 = "[R] REWIND & TRY AGAIN       [ESC] RETURN TO BEDROOM"
        draw_txt(f_xl, t1, (w - f_xl.size(t1)[0]) // 2, h // 2 - 42, red)
        draw_txt(f_md, t2, (w - f_md.size(t2)[0]) // 2, h // 2 + 4, white)
        draw_txt(f_md, t3, (w - f_md.size(t3)[0]) // 2, h // 2 + 38, pale_yellow)
        return

    if state == "won":
        overlay_bg = pygame.Surface((w, h), pygame.SRCALPHA)
        overlay_bg.fill((12, 18, 16, 195))
        surf.blit(overlay_bg, (0, 0))
        t1 = "8 / 8 PAGES RECOVERED"
        t2 = f"YOU SURVIVED PINEWOODS    TIME: {int(elapsed // 60):02d}:{int(elapsed % 60):02d}"
        t3 = "[R] PLAY AGAIN       [ESC] RETURN TO BEDROOM"
        draw_txt(f_xl, t1, (w - f_xl.size(t1)[0]) // 2, h // 2 - 42, (175, 240, 175))
        draw_txt(f_md, t2, (w - f_md.size(t2)[0]) // 2, h // 2 + 4, white)
        draw_txt(f_md, t3, (w - f_md.size(t3)[0]) // 2, h // 2 + 38, pale_yellow)
        return

    # Very Minimalistic Slender HUD (pure tension, zero clutter!)
    if banner_timer > 0.0 or elapsed < 4.5 or debug_fly:
        pg_col = pale_yellow if pages_found > 0 else dim
        draw_txt(f_md, f"PAGES {pages_found}/8", 24, 20, pg_col)

    if debug_fly:
        btag = "ON" if debug_bright else "OFF"
        draw_txt(f_md, f"[DEBUG FLY]  BRIGHT(B): {btag}  FPS: {int(fps)}", 24, 40, cyan)
        draw_txt(f_sm, f"POS: ({player_pos[0]:.1f}, {player_pos[1]:.1f}, {player_pos[2]:.1f})", 24, 56, white)
        if debug_info:
            draw_txt(f_sm, debug_info, 24, 70, pale_yellow)

    # Tiny reticle prompt ONLY when aiming directly at a page
    if state == "playing" and near_page is not None:
        pygame.draw.rect(surf, (235, 235, 225, 165), (w // 2 - 1, h // 2 - 1, 2, 2))
        pr = "[E] TAKE PAGE"
        draw_txt(f_md, pr, (w - f_md.size(pr)[0]) // 2, h // 2 + 18, pale_yellow)

    # Brief fading page pickup quote
    if banner_timer > 0.0 and banner_text:
        alpha = int(min(1.0, banner_timer / 0.8) * 235)
        b_sh = f_md.render(banner_text, False, shadow)
        b_sh.set_alpha(alpha)
        b_surf = f_md.render(banner_text, False, (242, 238, 224))
        b_surf.set_alpha(alpha)
        bx_c = (w - b_surf.get_width()) // 2
        surf.blit(b_sh, (bx_c + 1, h - 63))
        surf.blit(b_surf, (bx_c, h - 64))

    # Aggressive flashing warning when staring static spikes
    if static_level > 0.40 and int(elapsed * 16.0) % 2 == 0 and state == "playing" and not debug_fly:
        warn = "DON'T LOOK AT IT"
        draw_txt(f_lg, warn, (w - f_lg.size(warn)[0]) // 2, 64, red)

    # Razor-thin stamina sliver ONLY when sprinting/draining (completely hidden at full stamina!)
    if stamina < 98.0 and state == "playing":
        sx, sy = 24, h - 22
        pygame.draw.rect(surf, (8, 10, 12, 160), (sx - 1, sy - 1, 84, 6))
        st_w = int(82 * max(0.0, min(1.0, stamina / 100.0)))
        st_col = (228, 92, 72, 230) if stamina < 25.0 else (206, 218, 206, 195)
        if st_w > 0:
            pygame.draw.rect(surf, st_col, (sx, sy, st_w, 4))


def run_forest(
    display: DisplayManager,
    post: PostProcessor,
    settings: AppSettings,
    audio: SoundBank,
) -> str:
    """Run the PS1 Dark Woods (Slender / Joy of Creation: Forest) game. Returns 'launcher' or 'quit'."""
    settings.apply_game_default_filter(2)  # Signature Silent Hill 35mm Film filter!
    pygame.display.set_caption("TAPE 02: PINEWOODS")
    pygame.mouse.set_visible(False)
    pygame.event.set_grab(True)
    pygame.mouse.get_rel()

    # Build textures, world geometry, 8 pages, and Stalker entity mesh
    tex_layers = build_forest_textures()
    tex_array = create_texture_array(tex_layers)
    world_mesh, box_colliders, cyl_colliders, pages, beacon_pos = build_forest_world(detailed=settings.detailed_models)
    stalker_mesh = build_stalker_mesh(detailed=settings.detailed_models)
    shader = compile_shader_program(WORLD_VERT_SRC, FOREST_FRAG_SRC)

    glUseProgram(shader)
    glUniform1i(glGetUniformLocation(shader, "uTexArray"), 0)
    u_model = glGetUniformLocation(shader, "uModel")
    u_view = glGetUniformLocation(shader, "uView")
    u_proj = glGetUniformLocation(shader, "uProj")
    u_snap = glGetUniformLocation(shader, "uVertexSnap")
    u_snap_res = glGetUniformLocation(shader, "uSnapRes")
    u_jitter = glGetUniformLocation(shader, "uJitterAmt")
    u_time = glGetUniformLocation(shader, "uTime")
    u_cam = glGetUniformLocation(shader, "uCamPos")
    u_fog_col = glGetUniformLocation(shader, "uFogColor")
    u_fog_den = glGetUniformLocation(shader, "uFogDensity")
    u_fl_on = glGetUniformLocation(shader, "uFlashlightOn")
    u_fl_pow = glGetUniformLocation(shader, "uFlashPower")
    u_fl_pos = glGetUniformLocation(shader, "uFlashPos")
    u_fl_dir = glGetUniformLocation(shader, "uFlashDir")
    u_beacon_pos = glGetUniformLocation(shader, "uBeaconPos")
    u_beacon_pulse = glGetUniformLocation(shader, "uBeaconPulse")
    u_dither = glGetUniformLocation(shader, "uDitherLevels")
    u_amb_boost = glGetUniformLocation(shader, "uAmbientBoost")

    ident = identity_matrix()
    glUniform3fv(u_beacon_pos, 1, beacon_pos)

    # Nocturnal forest audio: crickets chorus + canopy air (NO beach waves!) + dynamic Slender layers
    audio.stop_all()
    audio.start_loop("forest_night_bed", volume=0.95, muted=settings.muted)
    audio.start_loop("slender_1", volume=0.0, muted=settings.muted)
    audio.start_loop("slender_2", volume=0.0, muted=settings.muted)
    audio.start_loop("slender_3", volume=0.0, muted=settings.muted)
    audio.start_loop("vhs_static", volume=0.0, muted=settings.muted)

    fonts = {
        "xl": pygame.font.SysFont("consolas", 24, bold=True),
        "lg": pygame.font.SysFont("consolas", 18, bold=True),
        "md": pygame.font.SysFont("consolas", 13, bold=True),
        "sm": pygame.font.SysFont("consolas", 11, bold=False),
    }

    def can_move_to(x: float, z: float, radius: float = 0.45) -> bool:
        if abs(x) > WORLD_HALF or abs(z) > WORLD_HALF:
            return False
        for x0, z0, x1, z1 in box_colliders:
            if (x + radius > x0) and (x - radius < x1) and (z + radius > z0) and (z - radius < z1):
                return False
        for cx, cz, cr in cyl_colliders:
            if (x - cx) ** 2 + (z - cz) ** 2 < (radius + cr) ** 2:
                return False
        return True

    def snap_to_safe_ground(x: float, z: float) -> tuple[float, float]:
        x = max(-WORLD_HALF + 1.0, min(WORLD_HALF - 1.0, x))
        z = max(-WORLD_HALF + 1.0, min(WORLD_HALF - 1.0, z))
        if can_move_to(x, z):
            return x, z
        for rad in (1.5, 3.0, 5.0, 8.0):
            for deg in range(0, 360, 30):
                tx = x + math.cos(math.radians(deg)) * rad
                tz = z + math.sin(math.radians(deg)) * rad
                if can_move_to(tx, tz):
                    return tx, tz
        return 0.0, 2.0

    def is_valid_entity_spot(x: float, z: float) -> bool:
        if abs(x) > WORLD_HALF - 3.0 or abs(z) > WORLD_HALF - 3.0:
            return False
        for x0, z0, x1, z1 in box_colliders:
            if (x + 1.0 > x0) and (x - 1.0 < x1) and (z + 1.0 > z0) and (z - 1.0 < z1):
                return False
        return True

    # Resettable game state
    rng = random.Random()
    px, pz = 0.0, 2.0
    py = terrain_height(px, pz) + EYE_HEIGHT
    yaw, pitch = -math.pi * 0.5, 0.0
    bob_phase = 0.0
    step_accum = 0.0
    stamina = 100.0
    exhausted = False
    battery = 100.0
    flashlight_on = True
    flash_dir_smooth = np.array([0.0, 0.0, -1.0], dtype=np.float32)

    pages_found = 0
    banner_text = "COLLECT ALL 8 PAGES — FOLLOW THE TRAILS"
    banner_timer = 5.5
    show_help = False
    debug_fly = False
    debug_bright = False

    # Stalker AI state
    entity_active = False
    entity_pos = np.array([0.0, 0.0, -45.0], dtype=np.float32)
    entity_yaw = 0.0
    teleport_timer = 18.0
    rush_timer = 0.0
    exposure = 0.0
    heartbeat_cd = 0.0
    glitch_burst = 0.60

    state = "playing"   # "playing" | "jumpscare" | "dead" | "won"
    jumpscare_timer = 0.0
    amb_boost = 0.0

    def reset_run() -> None:
        nonlocal px, py, pz, yaw, pitch, bob_phase, step_accum, stamina, exhausted, battery, flashlight_on
        nonlocal flash_dir_smooth, pages_found, banner_text, banner_timer, entity_active, entity_pos
        nonlocal teleport_timer, rush_timer, exposure, heartbeat_cd, glitch_burst, state, jumpscare_timer, amb_boost
        nonlocal debug_fly, debug_bright
        for p in pages:
            p.collected = False
        px, pz = 0.0, 2.0
        py = terrain_height(px, pz) + EYE_HEIGHT
        yaw, pitch = -math.pi * 0.5, 0.0
        bob_phase = 0.0
        step_accum = 0.0
        stamina = 100.0
        exhausted = False
        battery = 100.0
        flashlight_on = True
        flash_dir_smooth = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        pages_found = 0
        banner_text = "FIND ALL 8 PAGES IN THE DARK"
        banner_timer = 5.5
        debug_fly = False
        debug_bright = False
        entity_active = False
        entity_pos = np.array([0.0, 0.0, -45.0], dtype=np.float32)
        teleport_timer = 18.0
        rush_timer = 0.0
        exposure = 0.0
        heartbeat_cd = 0.0
        glitch_burst = 0.55
        state = "playing"
        jumpscare_timer = 0.0
        amb_boost = 0.0
        pygame.mouse.set_visible(False)
        pygame.event.set_grab(True)
        pygame.mouse.get_rel()

    def teleport_entity(player_x: float, player_z: float, player_yaw: float, p_count: int) -> None:
        nonlocal entity_active, entity_pos
        min_d = max(11.0, 20.0 - p_count * 1.4)
        max_d = max(17.5, 29.0 - p_count * 1.8)
        for _ in range(28):
            offset_ang = rng.uniform(math.pi * 0.45, math.pi * 1.55)
            ang = player_yaw + offset_ang
            dist = rng.uniform(min_d, max_d)
            ex = player_x + math.cos(ang) * dist
            ez = player_z + math.sin(ang) * dist
            if is_valid_entity_spot(ex, ez):
                entity_pos = np.array([ex, terrain_height(ex, ez), ez], dtype=np.float32)
                entity_active = True
                return

    clock = pygame.time.Clock()
    elapsed = 0.0
    outcome = "launcher"
    running = True

    # Randomized nocturnal woodland event timers (owls, dry leaf rustles, distant twig snaps)
    owl_timer = rng.uniform(8.0, 16.0)
    leaf_timer = rng.uniform(3.5, 8.5)
    twig_timer = rng.uniform(14.0, 24.0)

    pause_menu = PauseMenu(
        "TAPE 02: PINEWOODS",
        [
            ("WASD", "Move"),
            ("MOUSE", "Look Around"),
            ("SHIFT", "Sprint"),
            ("E / LMB", "Collect Page"),
            ("F / RMB", "Toggle Flashlight"),
            ("F11 / ALT+ENT", "Fullscreen / Windowed"),
            ("M", "Mute Audio"),
            ("ESC", "Pause Menu"),
        ],
        dev_controls=[
            ("V / P", "Cycle Filter / Resolution"),
            ("N / F3", "Toggle Noclip Fly"),
            ("B", "Toggle Bright Vision"),
        ],
    )

    def toggle_debug_fly() -> None:
        nonlocal debug_fly, debug_bright, px, py, pz, exposure
        debug_fly = not debug_fly
        if not debug_fly:
            debug_bright = False
            px, pz = snap_to_safe_ground(px, pz)
            py = terrain_height(px, pz) + EYE_HEIGHT
        else:
            exposure = 0.0

    try:
        while running:
            dt = min(clock.tick(60) / 1000.0, 0.05)

            if pause_menu.active:
                for event in pygame.event.get():
                    act = pause_menu.handle_event(event, display, settings, audio, (post.overlay.w, post.overlay.h))
                    if act == "resume":
                        pause_menu.close(grab_mouse=(state == "playing"))
                    elif act == "toggle_debug" and state == "playing":
                        toggle_debug_fly()
                    elif act == "eject":
                        outcome = "launcher"
                        running = False
                    elif act == "quit":
                        outcome = "quit"
                        running = False
                audio.duck_all_loops(0.15, settings.muted)
                win_w, win_h = display.size
                _draw_forest_osd(
                    post.overlay.surface, elapsed, settings, pages_found,
                    stamina, battery, flashlight_on, None,
                    "", 0.0, state, False, fonts, 0.0,
                    debug_fly=debug_fly, debug_bright=debug_bright,
                    player_pos=(px, py, pz), debug_info="", fps=clock.get_fps(),
                )
                pause_menu.draw(post.overlay.surface, display, settings, debug_fly)
                post.present(win_w, win_h, elapsed, settings, static_intensity=0.0, glitch_burst=0.0, overlay_only=False)
                pygame.display.flip()
                continue

            elapsed += dt
            glitch_burst = max(0.0, glitch_burst - dt * 1.7)
            banner_timer = max(0.0, banner_timer - dt)

            interact_pressed = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    outcome = "quit"
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    display.handle_resize(event.w, event.h)
                elif is_fullscreen_shortcut(event):
                    display.toggle_fullscreen()
                    pygame.mouse.get_rel()
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        if state in ("dead", "won"):
                            outcome = "launcher"
                            running = False
                        else:
                            pause_menu.open()
                    elif event.key == pygame.K_m:
                        settings.muted = not settings.muted
                    elif settings.dev_mode and event.key == pygame.K_v:
                        settings.cycle_filter()
                        glitch_burst = 0.28
                    elif settings.dev_mode and event.key == pygame.K_p:
                        settings.cycle_resolution()
                    elif settings.dev_mode and event.key in (pygame.K_n, pygame.K_F3) and state == "playing":
                        audio.play_oneshot("menu_select", 0.7, settings.muted)
                        toggle_debug_fly()
                    elif settings.dev_mode and event.key == pygame.K_b and debug_fly and state == "playing":
                        debug_bright = not debug_bright
                        audio.play_oneshot("menu_move", 0.6, settings.muted)
                    elif event.key == pygame.K_f and state == "playing":
                        flashlight_on = not flashlight_on
                        audio.play_oneshot("flash_click", 0.9, settings.muted)
                    elif event.key == pygame.K_e and state == "playing":
                        interact_pressed = True
                    elif event.key == pygame.K_r and state in ("dead", "won"):
                        audio.play_oneshot("tape_insert", 0.85, settings.muted)
                        elapsed = 0.0
                        reset_run()
                elif event.type == pygame.MOUSEBUTTONDOWN and state == "playing":
                    if event.button == 1:
                        interact_pressed = True
                    elif event.button == 3:
                        flashlight_on = not flashlight_on
                        audio.play_oneshot("flash_click", 0.9, settings.muted)

            # Organic stereo-panned woodland sounds (owls, dry leaf rustles, twig snaps)
            if state == "playing":
                owl_timer -= dt
                if owl_timer <= 0.0:
                    pan = rng.uniform(0.15, 0.85)
                    dist_g = rng.uniform(0.45, 0.85)
                    audio.play_panned(f"owl_{rng.randint(0, 1)}", dist_g * (1.0 - pan * 0.65), dist_g * (0.35 + pan * 0.65), settings.muted)
                    owl_timer = rng.uniform(15.0, 29.0)
                leaf_timer -= dt
                if leaf_timer <= 0.0:
                    pan = rng.uniform(0.1, 0.9)
                    dist_g = rng.uniform(0.40, 0.85)
                    audio.play_panned(f"leaves_{rng.randint(0, 1)}", dist_g * (1.0 - pan * 0.7), dist_g * (0.3 + pan * 0.7), settings.muted)
                    leaf_timer = rng.uniform(5.0, 12.5)
                twig_timer -= dt
                if twig_timer <= 0.0:
                    pan = rng.uniform(0.1, 0.9)
                    dist_g = rng.uniform(0.35, 0.80)
                    audio.play_panned("twig_snap", dist_g * (1.0 - pan * 0.75), dist_g * (0.25 + pan * 0.75), settings.muted)
                    twig_timer = max(8.0, rng.uniform(18.0, 32.0) - pages_found * 1.5)

            win_w, win_h = display.size

            look_dir = np.array([
                math.cos(pitch) * math.cos(yaw),
                math.sin(pitch),
                math.cos(pitch) * math.sin(yaw),
            ], dtype=np.float32)

            near_page: PageItem | None = None
            static_level = 0.0
            entity_jitter = 0.0

            if state == "playing":
                dx, dy = pygame.mouse.get_rel()
                yaw += dx * 0.0022
                pitch = max(-1.45, min(1.45, pitch - dy * 0.0022))

                look_dir = np.array([
                    math.cos(pitch) * math.cos(yaw),
                    math.sin(pitch),
                    math.cos(pitch) * math.sin(yaw),
                ], dtype=np.float32)

                keys = pygame.key.get_pressed()
                wants_sprint = bool(keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT])
                right_x, right_z = -math.sin(yaw), math.cos(yaw)

                if debug_fly:
                    # Fast 3D noclip free-flight over & through the woods
                    fly_speed = (28.0 if wants_sprint else 12.0) * dt
                    vx = vy = vz = 0.0
                    if keys[pygame.K_w]:
                        vx += float(look_dir[0]); vy += float(look_dir[1]); vz += float(look_dir[2])
                    if keys[pygame.K_s]:
                        vx -= float(look_dir[0]); vy -= float(look_dir[1]); vz -= float(look_dir[2])
                    if keys[pygame.K_d]:
                        vx += right_x; vz += right_z
                    if keys[pygame.K_a]:
                        vx -= right_x; vz -= right_z
                    if keys[pygame.K_SPACE]:
                        vy += 1.0
                    if keys[pygame.K_LCTRL] or keys[pygame.K_RCTRL] or keys[pygame.K_c]:
                        vy -= 1.0
                    vlen = math.sqrt(vx * vx + vy * vy + vz * vz)
                    if vlen > 1e-5:
                        px += (vx / vlen) * fly_speed
                        py += (vy / vlen) * fly_speed
                        pz += (vz / vlen) * fly_speed
                    stamina = 100.0
                    exhausted = False
                    battery = 100.0
                    eye_y_now = py
                else:
                    fwd_x, fwd_z = math.cos(yaw), math.sin(yaw)
                    mx = mz = 0.0
                    if keys[pygame.K_w]:
                        mx += fwd_x; mz += fwd_z
                    if keys[pygame.K_s]:
                        mx -= fwd_x; mz -= fwd_z
                    if keys[pygame.K_d]:
                        mx += right_x; mz += right_z
                    if keys[pygame.K_a]:
                        mx -= right_x; mz -= right_z

                    mlen = math.hypot(mx, mz)
                    sprinting = wants_sprint and (mlen > 0.0) and (not exhausted) and (stamina > 0.0)
                    if sprinting:
                        stamina = max(0.0, stamina - 21.0 * dt)
                        if stamina <= 0.0:
                            exhausted = True
                    else:
                        stamina = min(100.0, stamina + (12.5 if mlen > 0 else 17.0) * dt)
                        if exhausted and stamina >= 22.0:
                            exhausted = False

                    speed = (5.7 if sprinting else 3.25) * dt
                    if mlen > 0.0:
                        vx = (mx / mlen) * speed
                        vz = (mz / mlen) * speed
                        moved = False
                        if can_move_to(px + vx, pz):
                            px += vx
                            moved = True
                        if can_move_to(px, pz + vz):
                            pz += vz
                            moved = True
                        if moved:
                            bob_phase += dt * (12.0 if sprinting else 7.8)
                            step_accum += dt * (2.85 if sprinting else 1.80)
                            if step_accum >= 1.0:
                                step_accum -= 1.0
                                audio.play_oneshot("step_forest", 0.78 if sprinting else 0.58, settings.muted)

                    if flashlight_on:
                        battery = max(12.0, battery - 0.36 * dt)
                    else:
                        battery = min(100.0, battery + 1.8 * dt)
                    py = terrain_height(px, pz) + EYE_HEIGHT
                    eye_y_now = py

                # Check nearest collectible page within interaction cone
                best_d = 4.5 if debug_fly else 3.5
                for p in pages:
                    if p.collected:
                        continue
                    to_p = p.pos - np.array([px, eye_y_now, pz], dtype=np.float32)
                    pd = float(np.linalg.norm(to_p))
                    if pd < best_d:
                        dot_p = float(np.dot(look_dir, to_p / max(pd, 1e-5)))
                        if dot_p > 0.62:
                            best_d = pd
                            near_page = p

                if interact_pressed and near_page is not None:
                    near_page.collected = True
                    pages_found += 1
                    banner_text = f"PAGE {pages_found}/8 — \"{near_page.quote}\""
                    banner_timer = 4.2
                    glitch_burst = 0.42
                    audio.play_oneshot("page_pickup", 0.95, settings.muted)
                    if pages_found >= 8:
                        state = "won"
                        entity_active = False
                        exposure = 0.0
                        glitch_burst = 0.75
                        pygame.event.set_grab(False)
                        pygame.mouse.set_visible(True)
                    else:
                        teleport_timer = min(teleport_timer, max(2.2, 5.5 - pages_found * 0.4))

                # Stalker Entity AI (paused from killing player while Debug Fly is ON)
                if state == "playing":
                    teleport_timer -= dt
                    rush_timer = max(0.0, rush_timer - dt)

                    dist_to_ent = float(math.hypot(entity_pos[0] - px, entity_pos[2] - pz)) if entity_active else 999.0
                    looking_at_ent = False
                    if entity_active:
                        ent_head = np.array([entity_pos[0], entity_pos[1] + 2.35, entity_pos[2]], dtype=np.float32)
                        to_ent = ent_head - np.array([px, eye_y_now, pz], dtype=np.float32)
                        ent_d3 = float(np.linalg.norm(to_ent))
                        look_dot = float(np.dot(look_dir, to_ent / max(ent_d3, 1e-5)))
                        looking_at_ent = (look_dot > 0.78 and ent_d3 < 35.0)

                    if pages_found == 0:
                        if teleport_timer <= 0.0:
                            teleport_entity(px, pz, yaw, 0)
                            teleport_timer = rng.uniform(18.0, 26.0)
                    else:
                        if (not entity_active) or (teleport_timer <= 0.0 and not looking_at_ent) or (dist_to_ent > 52.0):
                            teleport_entity(px, pz, yaw, pages_found)
                            base_cd = max(5.8, 15.5 - pages_found * 1.45)
                            teleport_timer = rng.uniform(base_cd * 0.85, base_cd * 1.25)

                    if entity_active:
                        dx_p = px - float(entity_pos[0])
                        dz_p = pz - float(entity_pos[2])
                        entity_yaw = math.atan2(dx_p, dz_p)

                        if not debug_fly:
                            if pages_found >= 3 and rush_timer <= 0.0 and dist_to_ent < 15.5 and (looking_at_ent or dist_to_ent < 9.5):
                                if rng.random() < dt * (0.25 + pages_found * 0.06):
                                    rush_timer = rng.uniform(1.6, 2.8)
                                    glitch_burst = max(glitch_burst, 0.35)

                            if pages_found >= 1:
                                creep = (1.35 + pages_found * 0.30) * (0.68 if not flashlight_on else 1.0)
                                if looking_at_ent and rush_timer <= 0.0:
                                    creep *= 0.25
                                if rush_timer > 0.0:
                                    creep += 2.35
                                inv_d = 1.0 / max(dist_to_ent, 1e-4)
                                nx = float(entity_pos[0]) + dx_p * inv_d * creep * dt
                                nz = float(entity_pos[2]) + dz_p * inv_d * creep * dt
                                entity_pos[0] = nx
                                entity_pos[2] = nz
                                entity_pos[1] = terrain_height(nx, nz)

                            dist_to_ent = float(math.hypot(entity_pos[0] - px, entity_pos[2] - pz))
                            vis_gain = 0.0
                            closeness = max(0.0, 1.0 - dist_to_ent / 36.0)
                            if looking_at_ent:
                                vis_gain = (0.34 + 0.85 * closeness) * (1.25 if flashlight_on else 0.85)
                            if dist_to_ent < 8.5 and pages_found >= 1:
                                vis_gain += 0.45 * (1.0 - dist_to_ent / 8.5)
                            if rush_timer > 0.0 and dist_to_ent < 14.0:
                                vis_gain += 0.30

                            if vis_gain > 0.0:
                                exposure = min(1.0, exposure + vis_gain * dt)
                            else:
                                exposure = max(0.0, exposure - 0.28 * dt)

                            # Gradual, atmospheric staring static (readable — Slenderman stays visible instead of blinding you!)
                            if looking_at_ent:
                                static_level = min(0.68, exposure * 0.56 + 0.12 * closeness)
                            else:
                                static_level = min(0.55, exposure * 0.42 + (0.08 * max(0.0, 1.0 - dist_to_ent / 10.0)))
                            entity_jitter = 0.014 + static_level * 0.055 + (0.035 if rush_timer > 0.0 else 0.0)

                            if (pages_found >= 1 and dist_to_ent < 1.70) or exposure >= 1.0:
                                state = "jumpscare"
                                jumpscare_timer = 1.35
                                audio.play_oneshot("jumpscare", 1.0, settings.muted)
                                fx, fz = math.cos(yaw), math.sin(yaw)
                                entity_pos = np.array([px + fx * 1.45, terrain_height(px, pz) - 0.78, pz + fz * 1.45], dtype=np.float32)
                                entity_yaw = math.atan2(px - entity_pos[0], pz - entity_pos[2])
                        else:
                            exposure = 0.0
                            static_level = 0.0
                            entity_jitter = 0.015

                heartbeat_cd -= dt
                if not debug_fly and (stamina < 24.0 or static_level > 0.38) and heartbeat_cd <= 0.0:
                    audio.play_oneshot("heartbeat", 0.55 + static_level * 0.45, settings.muted)
                    heartbeat_cd = max(0.46, 0.95 - static_level * 0.45)

            elif state == "jumpscare":
                jumpscare_timer -= dt
                static_level = 0.72 + 0.25 * math.sin(elapsed * 45.0)
                glitch_burst = 0.85
                entity_jitter = 0.11
                target_pt = np.array([entity_pos[0], entity_pos[1] + 2.55, entity_pos[2]], dtype=np.float32)
                eye_pt = np.array([px, terrain_height(px, pz) + EYE_HEIGHT, pz], dtype=np.float32)
                to_face = target_pt - eye_pt
                yaw = math.atan2(float(to_face[2]), float(to_face[0])) + math.sin(elapsed * 65.0) * 0.09
                pitch = math.atan2(float(to_face[1]), max(math.hypot(float(to_face[0]), float(to_face[2])), 0.01)) + math.cos(elapsed * 58.0) * 0.07
                look_dir = np.array([
                    math.cos(pitch) * math.cos(yaw),
                    math.sin(pitch),
                    math.cos(pitch) * math.sin(yaw),
                ], dtype=np.float32)
                if jumpscare_timer <= 0.0:
                    state = "dead"
                    pygame.event.set_grab(False)
                    pygame.mouse.set_visible(True)

            elif state == "dead":
                static_level = 0.48
                pygame.mouse.get_rel()
            elif state == "won":
                amb_boost = min(1.8, amb_boost + dt * 0.6)
                static_level = 0.0
                pygame.mouse.get_rel()

            # Update Forest layered audio volumes cleanly through SoundBank
            audio.set_loop_volume("forest_night_bed", 0.45 if state == "dead" else 0.95, settings.muted)
            v1 = 0.0 if (state != "playing" or pages_found < 1) else min(0.85, 0.35 + pages_found * 0.08)
            v2 = 0.0 if (state != "playing" or pages_found < 3) else min(0.85, 0.30 + (pages_found - 2) * 0.12)
            v3 = 0.0 if (state != "playing" or pages_found < 6) else 0.85
            sv = 0.28 if state == "dead" else min(0.95, static_level * 0.95)
            audio.set_loop_volume("slender_1", v1, settings.muted)
            audio.set_loop_volume("slender_2", v2, settings.muted)
            audio.set_loop_volume("slender_3", v3, settings.muted)
            audio.set_loop_volume("vhs_static", sv, settings.muted)

            # Camera & spring-lagged flashlight beam
            eye_y = py if debug_fly else (terrain_height(px, pz) + EYE_HEIGHT + math.sin(bob_phase) * (0.048 if state == "playing" else 0.0))
            cam_pos = np.array([px, eye_y, pz], dtype=np.float32)
            flash_dir_smooth = flash_dir_smooth + (look_dir - flash_dir_smooth) * min(1.0, dt * 13.0)
            fn = float(np.linalg.norm(flash_dir_smooth))
            if fn > 1e-5:
                flash_dir_smooth /= fn
            right_v = np.array([-math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float32)
            flash_pos = cam_pos + right_v * 0.18 + np.array([0.0, -0.14 + (0.0 if debug_fly else math.cos(bob_phase) * 0.02), 0.0], dtype=np.float32)

            flash_power = 0.38 + 0.62 * (battery / 100.0)
            if static_level > 0.30 and state == "playing" and not debug_fly:
                if math.sin(elapsed * 37.0) * math.sin(elapsed * 13.0) > 0.45:
                    flash_power *= 0.35

            view = look_at_matrix(cam_pos, cam_pos + look_dir, np.array([0.0, 1.0, 0.0], dtype=np.float32))
            proj = perspective_matrix(70.0, win_w / max(float(win_h), 1.0), 0.1, 180.0 if debug_fly else 80.0)
            beacon_pulse = 0.15 + 0.85 * max(0.0, math.sin(elapsed * 2.8)) ** 4

            eff_amb = amb_boost + (3.2 if (debug_fly and debug_bright) else 0.0)
            # Near pitch-black peripheral fog (mainly the flashlight beam guides you!)
            fog_col = np.array([
                0.008 + min(eff_amb, 2.2) * 0.07,
                0.010 + min(eff_amb, 2.2) * 0.08,
                0.015 + min(eff_amb, 2.2) * 0.09,
            ], dtype=np.float32)
            fog_den = 0.014 if (debug_fly and debug_bright) else max(0.032, 0.064 - amb_boost * 0.016)

            # Debug info string showing nearest uncollected landmark & Stalker distance
            dbg_info = ""
            if debug_fly:
                rem = [(math.hypot(float(p.pos[0]) - px, float(p.pos[2]) - pz), p.landmark_name) for p in pages if not p.collected]
                nearest_txt = f"NEXT PAGE: {min(rem)[1]} ({min(rem)[0]:.0f}m)" if rem else "ALL PAGES COLLECTED"
                ent_txt = f"STALKER: {math.hypot(float(entity_pos[0]) - px, float(entity_pos[2]) - pz):.0f}m" if entity_active else "STALKER: DORMANT"
                dbg_info = f"{nearest_txt}  |  {ent_txt}"

            # 1. Render 3D scene into PS1 / Native FBO
            post.begin_scene(settings, win_w, win_h)
            glClearColor(float(fog_col[0]), float(fog_col[1]), float(fog_col[2]), 1.0)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

            glUseProgram(shader)
            glUniformMatrix4fv(u_proj, 1, GL_TRUE, proj)
            glUniformMatrix4fv(u_view, 1, GL_TRUE, view)
            glUniform3fv(u_cam, 1, cam_pos)
            glUniform1f(u_time, elapsed)
            glUniform1f(u_snap, 1.0 if settings.vertex_snap else 0.0)
            sx, sy = settings.snap_res()
            glUniform2f(u_snap_res, sx, sy)
            glUniform3fv(u_fog_col, 1, fog_col)
            glUniform1f(u_fog_den, float(fog_den))
            glUniform1f(u_fl_on, 1.0 if flashlight_on else 0.0)
            glUniform1f(u_fl_pow, float(flash_power))
            glUniform3fv(u_fl_pos, 1, flash_pos)
            glUniform3fv(u_fl_dir, 1, flash_dir_smooth)
            glUniform1f(u_beacon_pulse, float(beacon_pulse))
            glUniform1f(u_dither, settings.dither_levels())
            glUniform1f(u_amb_boost, float(eff_amb))

            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D_ARRAY, tex_array)

            glUniformMatrix4fv(u_model, 1, GL_TRUE, ident)
            glUniform1f(u_jitter, 0.0)
            world_mesh.draw()

            for p in pages:
                if not p.collected and p.mesh is not None:
                    p.mesh.draw()

            if entity_active and state in ("playing", "jumpscare"):
                ent_model = model_matrix_trs(entity_pos, yaw=entity_yaw)
                glUniformMatrix4fv(u_model, 1, GL_TRUE, ent_model)
                glUniform1f(u_jitter, float(entity_jitter))
                stalker_mesh.draw()

            # 2. Render VHS / Bodycam OSD and present through VHS filter
            _draw_forest_osd(
                post.overlay.surface, elapsed, settings, pages_found,
                stamina, battery, flashlight_on, near_page,
                banner_text, banner_timer, state, show_help, fonts, static_level,
                debug_fly=debug_fly, debug_bright=debug_bright,
                player_pos=(px, eye_y, pz), debug_info=dbg_info, fps=clock.get_fps(),
            )
            post.present(
                win_w, win_h, elapsed, settings,
                static_intensity=static_level,
                glitch_burst=glitch_burst,
                vignette_extra=min(0.82, 0.34 + static_level * 0.50 + (0.18 if exhausted else 0.0)),
                overlay_only=False,
            )
            pygame.display.flip()
    finally:
        audio.stop_all()
        world_mesh.delete()
        stalker_mesh.delete()
        for p in pages:
            if p.mesh is not None:
                p.mesh.delete()
        glDeleteTextures(1, [tex_array])
        glDeleteProgram(shader)
        pygame.event.set_grab(False)
        pygame.mouse.set_visible(True)

    return outcome

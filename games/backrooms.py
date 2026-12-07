"""Compact multi-zone PS1 / VHS Backrooms Escape with Flash Camera, DbD Exit Gate & It Steals Stalker."""

from collections import deque
import heapq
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
from engine.math3d import identity_matrix, look_at_matrix, perspective_matrix
from engine.mesh_primitives import push_bevel_box, push_cylinder, push_ellipsoid, push_tube
from engine.nav3d import lerp_angle
from engine.pause_menu import PauseMenu
from engine.shaders import BACKROOMS_FRAG_SRC, WORLD_VERT_SRC
from engine.textures import (
    BR_ARROW_LEFT,
    BR_ARROW_RIGHT,
    BR_CAMERA_BODY,
    BR_CARPET,
    BR_CEILING_TILE,
    BR_CONCRETE_CEIL,
    BR_CONCRETE_FLOOR,
    BR_CONCRETE_WALL,
    BR_EXIT_GATE,
    BR_EXIT_SIGN,
    BR_GATE_SWITCH,
    BR_LIGHT_PANEL,
    BR_METAL_DOOR,
    BR_OFFICE_CARPET,
    BR_OFFICE_CUBICLE,
    BR_OFFICE_WALL,
    BR_PROP_WOOD,
    BR_RED_CARPET,
    BR_RED_WALL,
    BR_STALKER_DARK,
    BR_TILE_FLOOR,
    BR_TILE_WALL,
    BR_WALLPAPER,
    build_backrooms_textures,
)

# Expanded airy 36x36 multi-zone grid (108m x 108m) — longer suspenseful exploration without cramped choke-tubes!
MAP_W = 36
MAP_H = 36
CELL_SIZE = 3.0
EYE_HEIGHT = 1.65

# Solid codes
OPEN = 0
WALL = 1
PILLAR = 2
CUBICLE = 3       # 1.42m half-height office partition (see over it!)
METAL_DOOR = 4    # Solid rusted utility bulkhead door

# Zone codes
Z_CLASSIC = 1
Z_PILLARS = 2
Z_MAINT = 3
Z_OFFICE = 4
Z_TILES = 5
Z_RED = 6

ZONE_HEIGHT = {
    Z_CLASSIC: 3.15,
    Z_PILLARS: 4.50,
    Z_MAINT: 2.70,
    Z_OFFICE: 3.15,
    Z_TILES: 3.60,
    Z_RED: 3.00,
}

ZONE_NAMES = {
    Z_CLASSIC: "SECTOR 00 // YELLOW MAZE",
    Z_PILLARS: "SECTOR 01 // PILLAR HALL",
    Z_MAINT: "SECTOR 02 // UTILITY WING",
    Z_OFFICE: "SECTOR 03 // OFFICE ANNEX",
    Z_TILES: "SECTOR 04 // DAMP BASINS",
    Z_RED: "ERR://LEVEL_! // CORRIDOR",
}

ZONE_FOG_COLOR = {
    Z_CLASSIC: np.array([0.36, 0.33, 0.20], dtype=np.float32),
    Z_PILLARS: np.array([0.34, 0.31, 0.19], dtype=np.float32),
    Z_MAINT:   np.array([0.19, 0.24, 0.21], dtype=np.float32),
    Z_OFFICE:  np.array([0.27, 0.29, 0.27], dtype=np.float32),
    Z_TILES:   np.array([0.17, 0.29, 0.30], dtype=np.float32),
    Z_RED:     np.array([0.26, 0.06, 0.05], dtype=np.float32),
}

ZONE_FOG_DENSITY = {
    Z_CLASSIC: 0.048,
    Z_PILLARS: 0.042,
    Z_MAINT:   0.056,
    Z_OFFICE:  0.048,
    Z_TILES:   0.050,
    Z_RED:     0.058,
}

# Exact measured per-zone 3-surface camouflage palettes (FLOOR, WALL, CEILING) matching build_backrooms_textures()!
# Index: 0 = FLOOR, 1 = WALL, 2 = CEILING
ZONE_SURFACE_CAMO = {
    Z_CLASSIC: (
        np.array([0.470, 0.411, 0.207], dtype=np.float32),
        np.array([0.649, 0.579, 0.261], dtype=np.float32),
        np.array([0.581, 0.541, 0.364], dtype=np.float32),
    ),
    Z_PILLARS: (
        np.array([0.470, 0.411, 0.207], dtype=np.float32),
        np.array([0.649, 0.579, 0.261], dtype=np.float32),
        np.array([0.581, 0.541, 0.364], dtype=np.float32),
    ),
    Z_MAINT: (
        np.array([0.294, 0.320, 0.301], dtype=np.float32),
        np.array([0.349, 0.371, 0.325], dtype=np.float32),
        np.array([0.250, 0.267, 0.248], dtype=np.float32),
    ),
    Z_OFFICE: (
        np.array([0.200, 0.258, 0.268], dtype=np.float32),
        np.array([0.614, 0.605, 0.522], dtype=np.float32),
        np.array([0.581, 0.541, 0.364], dtype=np.float32),
    ),
    Z_TILES: (
        np.array([0.468, 0.558, 0.523], dtype=np.float32),
        np.array([0.534, 0.590, 0.522], dtype=np.float32),
        np.array([0.250, 0.267, 0.248], dtype=np.float32),
    ),
    Z_RED: (
        np.array([0.324, 0.096, 0.076], dtype=np.float32),
        np.array([0.476, 0.086, 0.054], dtype=np.float32),
        np.array([0.250, 0.267, 0.248], dtype=np.float32),
    ),
}
ZONE_CAMO_TINT = {z: pal[0] for z, pal in ZONE_SURFACE_CAMO.items()}


def _zone_textures(zone: int) -> tuple[int, int, int]:
    """Return (floor_tex, wall_tex, ceil_tex) for a given zone."""
    if zone == Z_MAINT:
        return BR_CONCRETE_FLOOR, BR_CONCRETE_WALL, BR_CONCRETE_CEIL
    if zone == Z_OFFICE:
        return BR_OFFICE_CARPET, BR_OFFICE_WALL, BR_CEILING_TILE
    if zone == Z_TILES:
        return BR_TILE_FLOOR, BR_TILE_WALL, BR_CONCRETE_CEIL
    if zone == Z_RED:
        return BR_RED_CARPET, BR_RED_WALL, BR_CONCRETE_CEIL
    return BR_CARPET, BR_WALLPAPER, BR_CEILING_TILE


def _bfs_field(
    solid: np.ndarray,
    prop_cells: set[tuple[int, int]],
    target: tuple[int, int],
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], tuple[int, int]]]:
    """Compute shortest-path distances and next-step parents toward `target` on OPEN cells."""
    dist: dict[tuple[int, int], int] = {target: 0}
    parent: dict[tuple[int, int], tuple[int, int]] = {target: target}
    q = deque([target])
    while q:
        cx, cz = q.popleft()
        cd = dist[(cx, cz)]
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, nz = cx + dx, cz + dz
            if 1 <= nx < MAP_W - 1 and 1 <= nz < MAP_H - 1:
                if solid[nz, nx] == OPEN and (nx, nz) not in prop_cells and (nx, nz) not in dist:
                    dist[(nx, nz)] = cd + 1
                    parent[(nx, nz)] = (cx, cz)
                    q.append((nx, nz))
    return dist, parent


def generate_backrooms_run(seed: int | None = None) -> dict:
    """Generate a compact, airy 26x26 multi-zone Backrooms map with random Spawn & random DbD Exit Gate.

    Also computes true BFS shortest-path directional EXIT arrow murals pointing toward the real Exit!
    """
    if seed is None:
        seed = random.SystemRandom().randint(1, 999_999_999)
    rng = random.Random(seed)

    solid = np.ones((MAP_H, MAP_W), dtype=np.int32)
    zones = np.full((MAP_H, MAP_W), Z_CLASSIC, dtype=np.int32)

    # ------------------------------------------------------------------
    # 1. Assign 6 Architectural Zones across the expanded 36x36 footprint
    # ------------------------------------------------------------------
    for gz in range(MAP_H):
        for gx in range(MAP_W):
            if 16 <= gx <= 26 and 1 <= gz <= 16:
                zones[gz, gx] = Z_PILLARS
            elif 27 <= gx <= 34 and 1 <= gz <= 21:
                zones[gz, gx] = Z_MAINT
            elif 1 <= gx <= 15 and 18 <= gz <= 34:
                zones[gz, gx] = Z_OFFICE
            elif 16 <= gx <= 26 and 17 <= gz <= 34:
                zones[gz, gx] = Z_TILES
            elif 27 <= gx <= 34 and 22 <= gz <= 34:
                zones[gz, gx] = Z_RED
            else:
                zones[gz, gx] = Z_CLASSIC

    def carve_rect(x0: int, z0: int, x1: int, z1: int, val: int = OPEN) -> None:
        for z in range(max(1, z0), min(MAP_H - 1, z1 + 1)):
            for x in range(max(1, x0), min(MAP_W - 1, x1 + 1)):
                solid[z, x] = val

    # ------------------------------------------------------------------
    # 2. ZONE 1: Classic Level 0 Yellow Maze (NW 1..15 x 1..17, airy winding loops!)
    # ------------------------------------------------------------------
    carve_rect(2, 2, 14, 16, OPEN)
    for wx, wz in [
        (4, 3), (4, 4), (4, 5), (4, 6),
        (7, 2), (7, 3), (7, 4),
        (9, 6), (10, 6), (11, 6),
        (13, 3), (13, 4), (13, 5),
        (3, 9), (4, 9), (5, 9), (6, 9),
        (8, 9), (8, 10), (8, 11), (8, 12),
        (11, 9), (11, 10), (11, 11),
        (13, 10), (13, 11), (13, 12),
        (3, 13), (4, 13), (5, 13),
        (6, 14), (6, 15),
        (10, 14), (11, 14), (12, 14),
    ]:
        solid[wz, wx] = WALL
    for px0, pz0 in ((6, 6), (10, 3), (3, 11), (12, 8)):
        solid[pz0, px0] = PILLAR
    for cand in [(4, 5), (8, 11), (11, 6), (4, 9), (11, 14), (13, 4)]:
        if rng.random() < 0.42:
            solid[cand[1], cand[0]] = OPEN

    # ------------------------------------------------------------------
    # 3. ZONE 2: Grand Open Pillar Hall (North-Central 17..25 x 2..15, 4.5m tall ceiling)
    # ------------------------------------------------------------------
    carve_rect(17, 2, 25, 15, OPEN)
    for pz in (4, 8, 12):
        for px in (19, 23):
            solid[pz, px] = PILLAR
    solid[6, 21] = WALL
    solid[7, 21] = WALL
    solid[10, 21] = WALL
    solid[1:17, 16] = WALL
    carve_rect(14, 3, 17, 4, OPEN)
    carve_rect(14, 8, 17, 9, OPEN)
    carve_rect(14, 13, 17, 14, OPEN)

    # ------------------------------------------------------------------
    # 4. ZONE 3: Maintenance & Utility Wing (East 28..34 x 2..20, low 2.7m beams)
    # ------------------------------------------------------------------
    carve_rect(28, 2, 34, 20, OPEN)
    for wy0 in (5, 6, 10, 11, 15, 16):
        solid[wy0, 30] = WALL
    for wy0 in (3, 4, 8, 9, 13, 14, 18):
        solid[wy0, 32] = WALL
    solid[1:22, 27] = WALL
    carve_rect(25, 3, 28, 4, OPEN)
    carve_rect(25, 10, 28, 11, OPEN)
    carve_rect(25, 17, 28, 18, OPEN)

    # ------------------------------------------------------------------
    # 5. ZONE 4: Abandoned Office Annex (SW 2..14 x 19..34, half-height cubicles!)
    # ------------------------------------------------------------------
    carve_rect(2, 19, 14, 34, OPEN)
    solid[17, 1:16] = WALL
    carve_rect(3, 16, 4, 19, OPEN)
    carve_rect(9, 16, 10, 19, OPEN)
    for cx, cz in [
        (3, 21), (4, 21), (7, 21), (8, 21), (11, 21), (12, 21),
        (3, 25), (4, 25), (7, 25), (8, 25), (11, 25), (12, 25),
        (3, 29), (4, 29), (7, 29), (8, 29), (11, 29), (12, 29),
        (5, 32), (6, 32), (10, 32), (11, 32),
    ]:
        solid[cz, cx] = CUBICLE
    solid[23, 6] = PILLAR
    solid[27, 10] = PILLAR
    solid[31, 3] = PILLAR

    # ------------------------------------------------------------------
    # 6. ZONE 5: Damp Flooded Tile Hall (South-Central 17..25 x 18..34, 3.6m tall cyan tiles)
    # ------------------------------------------------------------------
    carve_rect(17, 18, 25, 34, OPEN)
    solid[16, 16:27] = WALL
    carve_rect(19, 15, 23, 18, OPEN)  # Grand 5-cell opening Pillar Hall <-> Damp Basins!
    solid[17:35, 16] = WALL
    carve_rect(14, 21, 17, 22, OPEN)
    carve_rect(14, 27, 17, 28, OPEN)
    carve_rect(14, 32, 17, 33, OPEN)
    for px, pz in [(19, 20), (23, 20), (19, 26), (23, 26), (19, 32), (23, 32)]:
        solid[pz, px] = PILLAR
    solid[23, 20] = WALL
    solid[23, 21] = WALL
    solid[23, 22] = WALL
    solid[29, 20] = WALL
    solid[29, 21] = WALL

    # ------------------------------------------------------------------
    # 7. ZONE 6: Red Corridor (SE 28..34 x 23..34, ominous pulsing crimson loops!)
    # ------------------------------------------------------------------
    carve_rect(28, 23, 34, 34, OPEN)
    solid[22, 27:35] = WALL
    solid[22:35, 27] = WALL
    for rz0 in (25, 26, 27, 30, 31):
        solid[rz0, 30] = WALL
    for rz0 in (24, 25, 28, 29, 32):
        solid[rz0, 32] = WALL
    carve_rect(28, 20, 29, 23, OPEN)
    carve_rect(25, 25, 28, 26, OPEN)
    carve_rect(25, 32, 28, 33, OPEN)

    # Outer impenetrable boundary walls
    solid[0, :] = WALL
    solid[MAP_H - 1, :] = WALL
    solid[:, 0] = WALL
    solid[:, MAP_W - 1] = WALL

    for mx, mz in [(35, 4), (35, 13), (35, 28), (35, 33)]:
        solid[mz, mx] = METAL_DOOR

    raw_props = [(2, 33), (13, 33), (34, 6), (34, 16), (2, 27), (14, 2)]
    props = [(gx, gz) for (gx, gz) in raw_props if solid[gz, gx] == OPEN]
    prop_cells = set(props)

    # ------------------------------------------------------------------
    # 8. Verify 100% Connectivity via BFS
    # ------------------------------------------------------------------
    anchor = (3, 3)
    solid[anchor[1], anchor[0]] = OPEN
    reach_dist, _ = _bfs_field(solid, prop_cells, anchor)
    for gz in range(1, MAP_H - 1):
        for gx in range(1, MAP_W - 1):
            if solid[gz, gx] == OPEN and (gx, gz) not in reach_dist and (gx, gz) not in prop_cells:
                solid[gz, gx] = WALL

    open_cells = [c for c in reach_dist.keys() if c not in prop_cells]

    # ------------------------------------------------------------------
    # 9. Random Player Spawn & Random Distant Dead-by-Daylight Exit Gate
    # ------------------------------------------------------------------
    # Prefer spawning in a cell with at least 2 open neighbors so spawn never feels cramped
    spawn_candidates = []
    for gx, gz in open_cells:
        open_n = sum(1 for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)) if solid[gz + dz, gx + dx] == OPEN)
        if open_n >= 2:
            spawn_candidates.append((gx, gz))
    spawn_cell = rng.choice(spawn_candidates if spawn_candidates else open_cells)

    dist_from_spawn, _ = _bfs_field(solid, prop_cells, spawn_cell)

    # Find distant cells (24+ BFS steps away!) adjacent to a flat solid WALL to mount the DbD Exit Gate
    exit_candidates: list[tuple[int, tuple[int, int], tuple[int, int]]] = []
    for (gx, gz), d in dist_from_spawn.items():
        if d < 24 or (gx, gz) in prop_cells:
            continue
        for dx, dz in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            wx, wz = gx + dx, gz + dz
            if 0 <= wx < MAP_W and 0 <= wz < MAP_H and solid[wz, wx] in (WALL, METAL_DOOR):
                exit_candidates.append((d, (gx, gz), (wx, wz)))

    if not exit_candidates:
        # Fallback: farthest cell with any adjacent wall
        for (gx, gz), d in sorted(dist_from_spawn.items(), key=lambda kv: -kv[1]):
            for dx, dz in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                wx, wz = gx + dx, gz + dz
                if 0 <= wx < MAP_W and 0 <= wz < MAP_H and solid[wz, wx] in (WALL, METAL_DOOR):
                    exit_candidates.append((d, (gx, gz), (wx, wz)))
            if exit_candidates:
                break

    exit_candidates.sort(key=lambda item: -item[0])
    top_pool = exit_candidates[: max(6, len(exit_candidates) // 4)]
    _, exit_cell, exit_wall = rng.choice(top_pool)
    solid[exit_wall[1], exit_wall[0]] = WALL  # Guarantee clean full wall behind the DbD Exit Gate

    # Compute exact BFS distance field & shortest-path step toward the chosen Exit Gate!
    dist_to_exit, next_to_exit = _bfs_field(solid, prop_cells, exit_cell)

    # ------------------------------------------------------------------
    # 10. No Directional Exit Arrows (Harder Maze: rely on landmarks & faint DbD Hatch Hum!)
    # ------------------------------------------------------------------
    arrow_faces: dict[tuple[int, int, int, int], int] = {}

    # Single glowing EXIT sign mounted exclusively directly above the real DbD Exit Gate!
    ex, ez = exit_cell
    ewx, ewz = exit_wall
    exit_zone = int(zones[ez, ex])
    exit_h = ZONE_HEIGHT[exit_zone]
    fdx, fdz = ex - ewx, ez - ewz  # unit normal pointing from Exit Gate wall into the open room
    gate_cx = (ex + 0.5 - fdx * 0.44) * CELL_SIZE
    gate_cz = (ez + 0.5 - fdz * 0.44) * CELL_SIZE
    gate_yaw = math.atan2(fdx, fdz)

    side_x, side_z = -fdz, fdx
    switch_cx = gate_cx + side_x * 1.15 + fdx * 0.24
    switch_cz = gate_cz + side_z * 1.15 + fdz * 0.24

    exit_signs: list[tuple[float, float, float, float]] = [
        (gate_cx + fdx * 0.28, min(exit_h - 0.30, 2.75), gate_cz + fdz * 0.28, gate_yaw),
    ]

    return {
        "seed": seed,
        "solid": solid,
        "zones": zones,
        "props": props,
        "prop_cells": prop_cells,
        "spawn_cell": spawn_cell,
        "exit_cell": exit_cell,
        "exit_wall": exit_wall,
        "exit_normal": (fdx, fdz),
        "gate_pos": np.array([gate_cx, 1.35, gate_cz], dtype=np.float32),
        "switch_pos": np.array([switch_cx, 1.30, switch_cz], dtype=np.float32),
        "arrow_faces": arrow_faces,
        "exit_signs": exit_signs,
        "dist_to_exit": dist_to_exit,
        "next_to_exit": next_to_exit,
        "open_cells": open_cells,
    }


def _push_quad(verts: list[float], p0, p1, p2, p3, n, uv0, uv1, uv2, uv3, tex_layer: float, zone_val: float, emissive: float = 0.0) -> None:
    for p, uv in ((p0, uv0), (p1, uv1), (p2, uv2), (p0, uv0), (p2, uv2), (p3, uv3)):
        verts.extend((
            p[0], p[1], p[2],
            n[0], n[1], n[2],
            uv[0], uv[1],
            tex_layer, zone_val, emissive,
        ))


def _push_box(verts: list[float], x0, y0, z0, x1, y1, z1, tex_side, tex_top, zone_val, uv_scale=0.5, emissive=0.0, uv_full=False) -> None:
    if uv_full:
        uvs_t = ((0, 0), (1, 0), (1, 1), (0, 1))
        uvs_s = uvs_t
        uvs_d = uvs_t
    else:
        w = max(0.2, (x1 - x0) * uv_scale)
        d = max(0.2, (z1 - z0) * uv_scale)
        h = max(0.2, (y1 - y0) * uv_scale)
        uvs_t = ((0, 0), (w, 0), (w, d), (0, d))
        uvs_s = ((0, 0), (w, 0), (w, h), (0, h))
        uvs_d = ((0, 0), (d, 0), (d, h), (0, h))
    # Top & Bottom
    _push_quad(verts, (x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1), (0, 1, 0), *uvs_t, tex_top, zone_val, emissive)
    _push_quad(verts, (x0, y0, z1), (x1, y0, z1), (x1, y0, z0), (x0, y0, z0), (0, -1, 0), *uvs_t, tex_top, zone_val, emissive)
    # North / South / West / East
    _push_quad(verts, (x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (0, 0, -1), *uvs_s, tex_side, zone_val, emissive)
    _push_quad(verts, (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), (0, 0, 1), *uvs_s, tex_side, zone_val, emissive)
    _push_quad(verts, (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0), (-1, 0, 0), *uvs_d, tex_side, zone_val, emissive)
    _push_quad(verts, (x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (1, 0, 0), *uvs_d, tex_side, zone_val, emissive)


def build_backrooms_mesh(run_data: dict) -> np.ndarray:
    """Build single batched 11-float vertex mesh for the compact Backrooms map + DbD Exit Gate."""
    solid = run_data["solid"]
    zones = run_data["zones"]
    exit_signs = run_data["exit_signs"]
    props = run_data["props"]
    arrow_faces = run_data["arrow_faces"]
    exit_cell = run_data["exit_cell"]
    exit_wall = run_data["exit_wall"]

    verts: list[float] = []

    def is_full_solid(gx: int, gz: int) -> bool:
        if gz < 0 or gz >= MAP_H or gx < 0 or gx >= MAP_W:
            return True
        return solid[gz, gx] in (WALL, PILLAR, METAL_DOOR)

    for gz in range(MAP_H):
        for gx in range(MAP_W):
            code = int(solid[gz, gx])
            if code not in (OPEN, CUBICLE):
                continue

            zone = int(zones[gz, gx])
            h = ZONE_HEIGHT[zone]
            floor_tex, wall_tex, ceil_tex = _zone_textures(zone)
            x0, x1 = gx * CELL_SIZE, (gx + 1) * CELL_SIZE
            z0, z1 = gz * CELL_SIZE, (gz + 1) * CELL_SIZE

            # Floor
            _push_quad(
                verts, (x0, 0.0, z0), (x1, 0.0, z0), (x1, 0.0, z1), (x0, 0.0, z1),
                (0, 1, 0), (0, 0), (1.5, 0), (1.5, 1.5), (0, 1.5),
                float(floor_tex), float(zone), 0.0,
            )
            # Ceiling (zone + 10.0 flags ceiling bounce in shader)
            _push_quad(
                verts, (x0, h, z0), (x0, h, z1), (x1, h, z1), (x1, h, z0),
                (0, -1, 0), (0, 0), (0, 1.5), (1.5, 1.5), (1.5, 0),
                float(ceil_tex), float(zone + 10), 0.0,
            )

            # Recessed fluorescent light panel on odd cells (matches LIGHT_SPACING=6.0)
            if (gx % 2 == 1) and (gz % 2 == 1):
                cx = (gx + 0.5) * CELL_SIZE
                cz = (gz + 0.5) * CELL_SIZE
                lw, ld = 0.72, 0.36
                ly = h - 0.02
                _push_quad(
                    verts,
                    (cx - lw, ly, cz - ld), (cx - lw, ly, cz + ld),
                    (cx + lw, ly, cz + ld), (cx + lw, ly, cz - ld),
                    (0, -1, 0), (0, 0), (0, 1), (1, 1), (1, 0),
                    float(BR_LIGHT_PANEL), float(zone + 10), 1.0,
                )

            # Maintenance industrial ceiling crossbeams
            if zone == Z_MAINT and (gx + gz) % 2 == 0:
                _push_box(verts, x0 + 0.1, h - 0.24, z0 + 1.32, x1 - 0.1, h - 0.01, z0 + 1.68,
                          float(BR_CONCRETE_CEIL), float(BR_CONCRETE_CEIL), float(zone), uv_scale=0.5)

            # Half-height office cubicle partition
            if code == CUBICLE:
                _push_box(verts, x0 + 0.08, 0.0, z0 + 0.08, x1 - 0.08, 1.42, z1 - 0.08,
                          float(BR_OFFICE_CUBICLE), float(BR_OFFICE_CUBICLE), float(zone), uv_scale=0.45)

            # Adjacent walls or ceiling-height transition soffits
            neighbors = [
                (gx, gz - 1, (x0, 0.0, z0), (x1, 0.0, z0), (0, 0, 1)),   # North wall face
                (gx, gz + 1, (x1, 0.0, z1), (x0, 0.0, z1), (0, 0, -1)),  # South wall face
                (gx - 1, gz, (x0, 0.0, z1), (x0, 0.0, z0), (1, 0, 0)),   # West wall face
                (gx + 1, gz, (x1, 0.0, z0), (x1, 0.0, z1), (-1, 0, 0)),  # East wall face
            ]
            for nx, nz, b0, b1, norm in neighbors:
                if is_full_solid(nx, nz):
                    is_exit_gate = ((gx, gz) == exit_cell and (nx, nz) == exit_wall)
                    if is_exit_gate:
                        wt = BR_EXIT_GATE
                        uv_x = 1.0
                    elif (gx, gz, nx, nz) in arrow_faces:
                        wt = arrow_faces[(gx, gz, nx, nz)]
                        uv_x = 1.0
                    elif 0 <= nz < MAP_H and 0 <= nx < MAP_W and int(solid[nz, nx]) == METAL_DOOR:
                        wt = BR_METAL_DOOR
                        uv_x = 1.0
                    else:
                        wt = wall_tex
                        uv_x = 1.5

                    _push_quad(
                        verts,
                        (b0[0], 0.0, b0[2]), (b1[0], 0.0, b1[2]),
                        (b1[0], h, b1[2]), (b0[0], h, b0[2]),
                        norm, (0, 0), (uv_x, 0), (uv_x, 1.0), (0, 1.0),
                        float(wt), float(zone), 0.0,
                    )
                else:
                    n_zone = int(zones[nz, nx])
                    nh = ZONE_HEIGHT[n_zone]
                    if h > nh + 0.01:
                        _push_quad(
                            verts,
                            (b0[0], nh, b0[2]), (b1[0], nh, b1[2]),
                            (b1[0], h, b1[2]), (b0[0], h, b0[2]),
                            norm, (0, 0), (1.5, 0), (1.5, 0.45), (0, 0.45),
                            float(wall_tex), float(zone), 0.0,
                        )

    # Dead by Daylight Exit Gate Switch Lever Box with glowing crimson indicator bulbs!
    sw = run_data["switch_pos"]
    sx, sy, sz = float(sw[0]), float(sw[1]), float(sw[2])
    _push_box(verts, sx - 0.18, 0.0, sz - 0.18, sx + 0.18, 1.68, sz + 0.18,
              float(BR_CONCRETE_WALL), float(BR_CONCRETE_WALL), float(Z_MAINT), uv_scale=0.6)
    _push_box(verts, sx - 0.22, 1.02, sz - 0.22, sx + 0.22, 1.66, sz + 0.22,
              float(BR_GATE_SWITCH), float(BR_CONCRETE_WALL), float(Z_RED), emissive=2.0, uv_full=True)

    # Low-poly PS1 props
    for gx, gz in props:
        zone = int(zones[gz, gx])
        cx = (gx + 0.5) * CELL_SIZE
        cz = (gz + 0.5) * CELL_SIZE
        if zone == Z_OFFICE:
            _push_box(verts, cx - 0.72, 0.0, cz - 0.40, cx + 0.72, 0.78, cz + 0.40,
                      float(BR_PROP_WOOD), float(BR_PROP_WOOD), float(zone), uv_scale=0.6)
        else:
            _push_box(verts, cx - 0.52, 0.0, cz - 0.52, cx + 0.52, 0.90, cz + 0.52,
                      float(BR_PROP_WOOD), float(BR_PROP_WOOD), float(zone), uv_scale=0.8)
            _push_box(verts, cx - 0.32, 0.90, cz - 0.32, cx + 0.32, 1.44, cz + 0.32,
                      float(BR_METAL_DOOR), float(BR_PROP_WOOD), float(zone), uv_scale=0.8)

    # Glowing overhead EXIT signs (real Exit Gate + subtle sector transitions)
    for wx, wy, wz, yaw in exit_signs:
        hw, hh, hd = 0.46, 0.21, 0.06
        cy, sy_r = math.cos(yaw), math.sin(yaw)

        def rot(lx: float, ly: float, lz: float):
            return (wx + lx * cy - lz * sy_r, wy + ly, wz + lx * sy_r + lz * cy)

        n_f = (-sy_r, 0.0, cy)
        _push_quad(verts, rot(-hw, -hh, hd), rot(hw, -hh, hd), rot(hw, hh, hd), rot(-hw, hh, hd),
                   n_f, (0, 0), (1, 0), (1, 1), (0, 1), float(BR_EXIT_SIGN), float(Z_RED), 2.0)
        n_b = (sy_r, 0.0, -cy)
        _push_quad(verts, rot(hw, -hh, -hd), rot(-hw, -hh, -hd), rot(-hw, hh, -hd), rot(hw, hh, -hd),
                   n_b, (0, 0), (1, 0), (1, 1), (0, 1), float(BR_EXIT_SIGN), float(Z_RED), 2.0)

    return np.array(verts, dtype=np.float32)


def build_flash_camera_mesh(detailed: bool = True) -> Mesh:
    """Foreground 3D 90s 35mm Handheld Flash Camera viewmodel (vZone = 9.0, rear LED em = 3.0)."""
    v: list[float] = []
    if detailed:
        push_bevel_box(v, -0.095, -0.055, -0.036, 0.095, 0.055, 0.038, float(BR_CAMERA_BODY), bevel=0.008, mat=9.0)
        push_bevel_box(v, -0.042, 0.055, -0.024, 0.042, 0.080, 0.026, float(BR_CAMERA_BODY), bevel=0.006, mat=9.0)
        push_cylinder(v, 0.064, 0.055, 0.0, 0.072, 0.012, 0.011, float(BR_CONCRETE_WALL), segments=10, mat=9.0)
        # Cylindrical sculpted 35mm lens barrel (+Z)
        push_tube(v, (0.0, 0.0, 0.036), (0.0, 0.0, 0.094), 0.038, 0.034, float(BR_STALKER_DARK), segments=12, mat=9.0)
        push_tube(v, (0.0, 0.0, 0.078), (0.0, 0.0, 0.096), 0.036, 0.035, float(BR_CAMERA_BODY), segments=12, mat=9.0)
    else:
        _push_box(v, -0.095, -0.055, -0.036, 0.095, 0.055, 0.038, float(BR_CAMERA_BODY), float(BR_CAMERA_BODY), 9.0, uv_full=True)
        _push_box(v, -0.042, 0.055, -0.024, 0.042, 0.080, 0.026, float(BR_CAMERA_BODY), float(BR_CAMERA_BODY), 9.0, uv_full=True)
        _push_box(v, 0.052, 0.055, -0.014, 0.076, 0.070, 0.012, float(BR_CONCRETE_WALL), float(BR_CONCRETE_WALL), 9.0, uv_full=True)
        _push_box(v, -0.038, -0.036, 0.038, 0.038, 0.036, 0.092, float(BR_STALKER_DARK), float(BR_CAMERA_BODY), 9.0, uv_scale=1.0)
    # Top-right rectangular xenon flash reflector window (+Z)
    _push_quad(v, (0.042, 0.024, 0.040), (0.086, 0.024, 0.040), (0.086, 0.048, 0.040), (0.042, 0.048, 0.040),
               (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(BR_LIGHT_PANEL), 9.0, 2.0)
    # Rear Camera Flash Charge Status LED (facing player eye at -Z! Green ready / Red charging)
    _push_quad(v, (0.068, 0.024, -0.039), (0.052, 0.024, -0.039), (0.052, 0.040, -0.039), (0.068, 0.040, -0.039),
               (0, 0, -1), (0, 0), (1, 0), (1, 1), (0, 1), float(BR_LIGHT_PANEL), 9.0, 3.0)
    return Mesh(np.array(v, dtype=np.float32))


def build_backrooms_stalker_mesh(detailed: bool = True) -> Mesh:
    """Monstrous low-slung 8-legged arachnid/spider-like Backrooms entity built for wall & ceiling crawling!"""
    v: list[float] = []
    tex = float(BR_STALKER_DARK)
    if detailed:
        # Bulbous ridged rear abdomen + hunched armored cephalothorax (pure beast, zero human silhouette!)
        push_ellipsoid(v, 0.0, 0.56, -0.36, 0.24, 0.22, 0.34, tex, rings=6, sectors=10, mat=8.0)
        push_ellipsoid(v, 0.0, 0.48,  0.10, 0.19, 0.16, 0.22, tex, rings=5, sectors=10, mat=8.0)
        # Sharp forward chelicerae mandibles / fangs (+Z)
        push_tube(v, (-0.09, 0.42, 0.24), (-0.05, 0.28, 0.44), 0.042, 0.008, tex, segments=6, mat=8.0)
        push_tube(v, ( 0.09, 0.42, 0.24), ( 0.05, 0.28, 0.44), 0.042, 0.008, tex, segments=6, mat=8.0)
        # 8 Articulated two-segment jagged arachnid legs (4 per side: femur arches HIGH, tibia spears DOWN to claw!)
        leg_specs = [
            # (root_z, knee_x, knee_y, knee_z, foot_x, foot_z)
            ( 0.20, 0.42, 0.96,  0.40, 0.68,  0.54),
            ( 0.08, 0.50, 1.04,  0.14, 0.76,  0.16),
            (-0.06, 0.48, 1.00, -0.16, 0.74, -0.24),
            (-0.20, 0.40, 0.92, -0.46, 0.64, -0.64),
        ]
        for side in (-1.0, 1.0):
            for rz, kx, ky, kz, fx, fz in leg_specs:
                p_root = (side * 0.14, 0.46, rz)
                p_knee = (side * kx, ky, kz)
                p_foot = (side * fx, 0.0, fz)
                push_tube(v, p_root, p_knee, 0.046, 0.030, tex, segments=6, mat=8.0)
                push_tube(v, p_knee, p_foot, 0.030, 0.009, tex, segments=6, mat=8.0)
    else:
        # Angular PS1 geometric arachnid silhouette (8 spindly jointed legs + crouched beast torso)
        _push_box(v, -0.22, 0.36, -0.62, 0.22, 0.74, -0.06, tex, tex, 8.0, uv_scale=0.35)
        _push_box(v, -0.18, 0.34, -0.08, 0.18, 0.62,  0.30, tex, tex, 8.0, uv_scale=0.35)
        for side in (-1.0, 1.0):
            for rz, kx, ky, kz, fx, fz in (
                ( 0.18, 0.42, 0.94,  0.38, 0.66,  0.50),
                ( 0.06, 0.50, 1.02,  0.12, 0.74,  0.14),
                (-0.08, 0.48, 0.98, -0.16, 0.72, -0.22),
                (-0.22, 0.40, 0.90, -0.44, 0.62, -0.60),
            ):
                push_tube(v, (side * 0.14, 0.46, rz), (side * kx, ky, kz), 0.040, 0.028, tex, segments=4, mat=8.0)
                push_tube(v, (side * kx, ky, kz), (side * fx, 0.0, fz), 0.028, 0.010, tex, segments=4, mat=8.0)

    # Cluster of 6 tiny asymmetric glinting arachnid eyes facing +Z (subtle under camo, flares white under Xenon flash!)
    for ex, ey, er in ((-0.09, 0.52, 0.020), (-0.04, 0.56, 0.024), (0.04, 0.56, 0.024),
                       ( 0.09, 0.52, 0.020), (-0.06, 0.47, 0.016), (0.06, 0.47, 0.016)):
        _push_quad(v, (ex - er, ey - er, 0.33), (ex + er, ey - er, 0.33), (ex + er, ey + er, 0.33), (ex - er, ey + er, 0.33),
                   (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(BR_LIGHT_PANEL), 8.0, 0.0)
    return Mesh(np.array(v, dtype=np.float32))


def has_grid_los(solid: np.ndarray, p0: tuple[float, float], p1: tuple[float, float]) -> bool:
    """2D raymarch across Backrooms grid — returns True if no full WALL/PILLAR/METAL_DOOR blocks sight."""
    x0, z0 = p0
    x1, z1 = p1
    dist = math.hypot(x1 - x0, z1 - z0)
    steps = max(2, int(dist / 0.35))
    for i in range(1, steps):
        u = i / float(steps)
        gx = int((x0 + (x1 - x0) * u) // CELL_SIZE)
        gz = int((z0 + (z1 - z0) * u) // CELL_SIZE)
        if gz < 0 or gz >= MAP_H or gx < 0 or gx >= MAP_W:
            return False
        if solid[gz, gx] in (WALL, PILLAR, METAL_DOOR):
            return False
    return True


def _camera_model_matrix(
    cam_pos: np.ndarray,
    look_dir: np.ndarray,
    bob_phase: float,
    moving: bool,
    recoil: float,
) -> np.ndarray:
    """Attach the 3D Flash Camera cleanly in lower-right foreground view."""
    fwd = look_dir / max(float(np.linalg.norm(look_dir)), 1e-5)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, world_up)
    rn = float(np.linalg.norm(right))
    right = right / rn if rn > 1e-5 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    up = np.cross(right, fwd)

    bob_x = math.cos(bob_phase * 0.5) * (0.010 if moving else 0.002)
    bob_y = abs(math.sin(bob_phase * 0.5)) * (0.012 if moving else 0.002)
    pos = (
        cam_pos
        + fwd * (0.40 - recoil * 0.045)
        + right * (0.205 + bob_x)
        + up * (-0.172 - bob_y + recoil * 0.018)
    )

    # Slight ergonomic tilt toward center-left
    ang = -0.14
    ca, sa = math.cos(ang), math.sin(ang)
    r2 = right * ca - fwd * sa
    f2 = right * sa + fwd * ca

    m = np.eye(4, dtype=np.float32)
    m[0:3, 0] = r2
    m[0:3, 1] = up
    m[0:3, 2] = f2
    m[0:3, 3] = pos
    return m


def _stalker_model_matrix(
    x: float,
    y: float,
    z: float,
    yaw: float,
    roll: float = 0.0,
    ceiling_inverted: bool = False,
) -> np.ndarray:
    """Row-major model matrix for the Backrooms Shadow Stalker (upright, corner-leaning, or ceiling-inverted!)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    # Local +Z faces (sin(yaw), 0, cos(yaw))
    rz = np.array([
        [cy, 0.0, sy],
        [0.0, 1.0, 0.0],
        [-sy, 0.0, cy],
    ], dtype=np.float32)
    total_roll = (math.pi if ceiling_inverted else 0.0) + roll
    cr, sr = math.cos(total_roll), math.sin(total_roll)
    rr = np.array([
        [cr, -sr, 0.0],
        [sr, cr, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)
    rot = rz @ rr
    m = np.eye(4, dtype=np.float32)
    m[0:3, 0:3] = rot
    m[0:3, 3] = np.array([x, y, z], dtype=np.float32)
    return m


class BackroomsStalker:
    """Chameleon It Steals entity: blends with zone walls, charges unseen with a sound cue, scurries rapidly on floors/walls/ceilings when flashed!"""

    def __init__(self, run_data: dict, rng: random.Random):
        self.rng = rng
        self.solid = run_data["solid"]
        self.zones = run_data["zones"]
        self.prop_cells = run_data["prop_cells"]
        self.open_cells = run_data["open_cells"]
        self.state = "STALK_FAR"   # STALK_FAR | PEEK_CORNER | CEILING_CRAWL | CHARGE | STUNNED | FLEE
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.yaw = 0.0
        self.roll = 0.0
        self.ceiling_inverted = False
        self.flee_surface = "FLOOR"  # FLOOR | CEILING | WALL_L | WALL_R
        self.state_timer = 0.0
        self.unspotted_timer = 0.0
        self.peek_anchor = (0.0, 0.0)
        self.peek_lean = 0.0
        self.flee_target = (3, 3)
        self.skitter_timer = 1.6
        self.step_timer = 0.5
        self.stun_count = 0
        self.camo_amount = 0.91
        self._path_pts: list[tuple[float, float]] = []
        self._path_target: tuple[int, int] | None = None
        self._repath_cd = 0.0
        self.place_far_from(run_data["spawn_cell"], min_steps=14)

    def place_far_from(self, player_cell: tuple[int, int], min_steps: int = 14) -> None:
        dist_p, _ = _bfs_field(self.solid, self.prop_cells, player_cell)
        cands = [c for c, d in dist_p.items() if d >= min_steps]
        if not cands:
            cands = sorted(dist_p.keys(), key=lambda c: -dist_p[c])[:5]
        cx, cz = self.rng.choice(cands)
        self.x = (cx + 0.5) * CELL_SIZE
        self.z = (cz + 0.5) * CELL_SIZE
        self.y = 0.0
        self.ceiling_inverted = False
        self.roll = 0.0
        self._path_pts.clear()

    def _current_cell(self) -> tuple[int, int]:
        return (
            max(1, min(MAP_W - 2, int(self.x // CELL_SIZE))),
            max(1, min(MAP_H - 2, int(self.z // CELL_SIZE))),
        )

    def current_zone(self) -> int:
        cx, cz = self._current_cell()
        return int(self.zones[cz, cx])

    def surface_kind(self) -> int:
        """Return 0=FLOOR, 1=WALL, 2=CEILING matching the exact surface the arachnid is clinging to!"""
        if self.ceiling_inverted or self.state == "CEILING_CRAWL":
            return 2
        if self.state == "PEEK_CORNER" or (self.state == "FLEE_SCURRY" and self.flee_surface in ("WALL_L", "WALL_R")):
            return 1
        return 0

    def surface_camo_tint(self) -> np.ndarray:
        """Return the exact measured RGB palette for the current zone AND surface (floor vs wall vs ceiling)."""
        pal = ZONE_SURFACE_CAMO.get(self.current_zone(), ZONE_SURFACE_CAMO[Z_CLASSIC])
        return pal[self.surface_kind()]

    def target_world_pos(self) -> np.ndarray:
        if self.ceiling_inverted:
            return np.array([self.x, self.y - 0.52, self.z], dtype=np.float32)
        return np.array([self.x, self.y + 0.55, self.z], dtype=np.float32)

    def _cell_open(self, gx: int, gz: int) -> bool:
        return (1 <= gx < MAP_W - 1 and 1 <= gz < MAP_H - 1
                and self.solid[gz, gx] == OPEN and (gx, gz) not in self.prop_cells)

    def _compute_smooth_path(self, goal_cell: tuple[int, int]) -> list[tuple[float, float]]:
        """Cached 8-way corner-safe A* + LOS string-pulling (smooth arachnid skittering, zero Roomba grid steps!)."""
        start = self._current_cell()
        if start == goal_cell:
            return [((goal_cell[0] + 0.5) * CELL_SIZE, (goal_cell[1] + 0.5) * CELL_SIZE)]
        pq: list[tuple[float, int, tuple[int, int]]] = [(0.0, 0, start)]
        g_sc: dict[tuple[int, int], float] = {start: 0.0}
        par: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        tie = 0
        raw_cells: list[tuple[int, int]] = []
        while pq:
            _, _, cur = heapq.heappop(pq)
            if cur == goal_cell:
                while cur is not None:
                    raw_cells.append(cur)
                    cur = par[cur]
                raw_cells.reverse()
                break
            cx, cz = cur
            cg = g_sc[cur]
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                nx, nz = cx + dx, cz + dz
                if not self._cell_open(nx, nz):
                    continue
                if dx != 0 and dz != 0:
                    if not (self._cell_open(cx + dx, cz) and self._cell_open(cx, cz + dz)):
                        continue
                cost = 1.4142 if (dx != 0 and dz != 0) else 1.0
                ng = cg + cost
                if ng < g_sc.get((nx, nz), 1e9):
                    g_sc[(nx, nz)] = ng
                    par[(nx, nz)] = cur
                    tie += 1
                    heapq.heappush(pq, (ng + math.hypot(nx - goal_cell[0], nz - goal_cell[1]), tie, (nx, nz)))
        if not raw_cells:
            return [((goal_cell[0] + 0.5) * CELL_SIZE, (goal_cell[1] + 0.5) * CELL_SIZE)]
        pts = [(self.x, self.z)] + [((c[0] + 0.5) * CELL_SIZE, (c[1] + 0.5) * CELL_SIZE) for c in raw_cells[1:]]
        # Greedy LOS string-pulling!
        out: list[tuple[float, float]] = []
        idx = 0
        while idx < len(pts) - 1:
            far = idx + 1
            for cand in range(len(pts) - 1, idx + 1, -1):
                if has_grid_los(self.solid, pts[idx], pts[cand]):
                    far = cand
                    break
            out.append(pts[far])
            idx = far
        return out

    def _move_toward_bfs(self, target_cell: tuple[int, int], speed: float, dt: float) -> None:
        self._repath_cd = max(0.0, self._repath_cd - dt)
        if (not self._path_pts) or (target_cell != self._path_target and self._repath_cd <= 0.0):
            self._path_pts = self._compute_smooth_path(target_cell)
            self._path_target = target_cell
            self._repath_cd = 0.28
        if not self._path_pts:
            return
        tx, tz = self._path_pts[0]
        dx, dz = tx - self.x, tz - self.z
        d = math.hypot(dx, dz)
        if d < 0.35:
            self._path_pts.pop(0)
            if not self._path_pts:
                return
            tx, tz = self._path_pts[0]
            dx, dz = tx - self.x, tz - self.z
            d = math.hypot(dx, dz)
        if d > 1e-4:
            step = min(d, speed * dt)
            self.x += (dx / d) * step
            self.z += (dz / d) * step
            self.yaw = lerp_angle(self.yaw, math.atan2(dx, dz), 9.5 * dt)

    def check_flash_stun(
        self,
        cam_pos: np.ndarray,
        look_dir: np.ndarray,
        player_cell: tuple[int, int],
    ) -> bool:
        """Return True and launch erratic high-speed floor/wall/ceiling scurry flee when flashed with LOS."""
        if self.state in ("STUNNED", "FLEE"):
            return False
        target = self.target_world_pos()
        to_s = target - cam_pos
        dist = float(np.linalg.norm(to_s))
        if dist > 18.5:
            return False
        dir_to = to_s / max(dist, 1e-5)
        cos_ang = float(np.dot(look_dir, dir_to))
        if cos_ang < 0.54:
            return False
        if not has_grid_los(self.solid, (float(cam_pos[0]), float(cam_pos[2])), (self.x, self.z)):
            return False

        # Flash stun hit! Brief shudder -> frantic 14.5 m/s random-direction wall/ceiling/floor scurry!
        self.state = "STUNNED"
        self.state_timer = 0.28
        self.unspotted_timer = 0.0
        self.stun_count += 1
        self.camo_amount = 0.08
        # Pick a truly random direction / distant cell (NOT predictable) & random scurry surface!
        dist_p, _ = _bfs_field(self.solid, self.prop_cells, player_cell)
        far = [c for c, d in dist_p.items() if d >= 10]
        if not far:
            far = sorted(dist_p.keys(), key=lambda c: -dist_p[c])[:6]
        self.rng.shuffle(far)
        self.flee_target = far[0]
        self.flee_surface = self.rng.choice(["CEILING", "WALL_L", "WALL_R", "FLOOR", "CEILING"])
        return True

    def update(
        self,
        dt: float,
        px: float,
        pz: float,
        yaw_p: float,
        look_dir: np.ndarray,
        cam_pos: np.ndarray,
        audio: SoundBank,
        muted: bool,
        debug_fly: bool,
    ) -> tuple[bool, float]:
        """Update Chameleon Stalker AI. Returns (caught_player, dread_intensity_0_to_1)."""
        p_cell = (max(1, min(MAP_W - 2, int(px // CELL_SIZE))), max(1, min(MAP_H - 2, int(pz // CELL_SIZE))))
        dx_p, dz_p = px - self.x, pz - self.z
        dist_p = math.hypot(dx_p, dz_p)
        has_los = dist_p < 20.0 and has_grid_los(self.solid, (px, pz), (self.x, self.z))

        # Check if the player actually has the Stalker inside their central vision cone
        to_me = self.target_world_pos() - cam_pos
        d3 = max(float(np.linalg.norm(to_me)), 1e-4)
        player_sees_me = has_los and dist_p < 13.5 and (float(np.dot(look_dir, to_me / d3)) > 0.62)

        right_x, right_z = -math.sin(yaw_p), math.cos(yaw_p)
        pan = max(-1.0, min(1.0, ((self.x - px) * right_x + (self.z - pz) * right_z) / max(dist_p, 1.0)))

        cur_c = self._current_cell()
        cur_z = int(self.zones[cur_c[1], cur_c[0]])
        ceil_h = ZONE_HEIGHT[cur_z]

        if self.state == "STUNNED":
            self.state_timer -= dt
            self.camo_amount = 0.08
            self.roll = math.sin(self.state_timer * 55.0) * 0.24
            if self.state_timer <= 0.0:
                self.state = "FLEE"
                self.state_timer = 3.2
                self.skitter_timer = 0.05
            # ZERO accidental kill while stunned!
            return False, 0.30

        if self.state == "FLEE":
            self.state_timer -= dt
            self.camo_amount = 0.22
            # Lightning-fast frantic scurry (14.5 m/s) across walls, ceilings, or floor!
            self._move_toward_bfs(self.flee_target, 14.5, dt)
            if self.flee_surface == "CEILING":
                self.ceiling_inverted = True
                self.y = ceil_h - 0.05
                self.roll = math.sin(self.state_timer * 24.0) * 0.14
            elif self.flee_surface == "WALL_L":
                self.ceiling_inverted = False
                self.y = min(ceil_h - 0.8, 1.55)
                self.roll = math.pi * 0.48 + math.sin(self.state_timer * 26.0) * 0.12
            elif self.flee_surface == "WALL_R":
                self.ceiling_inverted = False
                self.y = min(ceil_h - 0.8, 1.55)
                self.roll = -math.pi * 0.48 + math.sin(self.state_timer * 26.0) * 0.12
            else:
                self.ceiling_inverted = False
                self.y = 0.0
                self.roll = math.sin(self.state_timer * 22.0) * 0.12

            self.skitter_timer -= dt
            if self.skitter_timer <= 0.0 and dist_p < 22.0:
                self.skitter_timer = 0.38
                vol = max(0.18, min(0.95, 1.0 - dist_p / 22.0))
                audio.play_panned("ceiling_skitter", vol * (0.5 - 0.38 * pan), vol * (0.5 + 0.38 * pan), muted)

            if self._current_cell() == self.flee_target or self.state_timer <= 0.0:
                self.state = "STALK_FAR"
                self.state_timer = 3.6
                self.unspotted_timer = 0.0
                self.ceiling_inverted = False
                self.y = 0.0
                self.roll = 0.0
            # ZERO accidental kill even if he scurries straight past you!
            return False, 0.06

        # High stealth chameleon camouflage & unseen-charge pressure timer!
        if self.state in ("STALK_FAR", "PEEK_CORNER", "CEILING_CRAWL"):
            self.camo_amount = 0.92 if not player_sees_me else 0.80
            if not debug_fly and dist_p < 14.5 and not player_sees_me:
                self.unspotted_timer += dt
            else:
                self.unspotted_timer = max(0.0, self.unspotted_timer - dt * 1.5)

            # Unspotted charge trigger with chilling directional sound cue!
            if not debug_fly and ((self.unspotted_timer >= 2.4 and dist_p < 14.5) or (dist_p < 5.4 and not player_sees_me)):
                self.state = "CHARGE"
                self.state_timer = 6.0
                self.unspotted_timer = 0.0
                self.ceiling_inverted = False
                self.y = 0.0
                self.roll = 0.0
                self.camo_amount = 0.18
                vol_c = max(0.45, min(1.0, 1.15 - dist_p / 18.0))
                audio.play_panned("backrooms_charge_cue", vol_c * (0.58 - 0.40 * pan), vol_c * (0.58 + 0.40 * pan), muted)

        if self.state == "STALK_FAR":
            self.ceiling_inverted = False
            self.y = 0.0
            self.roll = 0.0
            self.state_timer = max(0.0, self.state_timer - dt)

            spd = 0.95 if (player_sees_me and dist_p > 7.5) else 3.35
            self._move_toward_bfs(p_cell, spd, dt)
            self.yaw = math.atan2(dx_p, dz_p) if has_los else self.yaw

            if self.state_timer <= 0.0 and 5.5 <= dist_p <= 15.5:
                roll_choice = self.rng.random()
                if roll_choice < 0.46:
                    for wdx, wdz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        wx, wz = cur_c[0] + wdx, cur_c[1] + wdz
                        if 0 <= wx < MAP_W and 0 <= wz < MAP_H and self.solid[wz, wx] in (WALL, PILLAR):
                            self.state = "PEEK_CORNER"
                            self.state_timer = 4.6
                            self.peek_anchor = (
                                (cur_c[0] + 0.5 + wdx * 0.34) * CELL_SIZE,
                                (cur_c[1] + 0.5 + wdz * 0.34) * CELL_SIZE,
                            )
                            self.peek_lean = 0.36 if (wdx + wdz) > 0 else -0.36
                            break
                if self.state == "STALK_FAR" and roll_choice >= 0.42:
                    self.state = "CEILING_CRAWL"
                    self.state_timer = 8.0
                    self.ceiling_inverted = True
                    self.y = ceil_h - 0.04
                    self.skitter_timer = 0.4

        elif self.state == "PEEK_CORNER":
            self.ceiling_inverted = False
            self.y = 0.0
            self.state_timer -= dt
            ax, az = self.peek_anchor
            self.x += (ax - self.x) * min(1.0, dt * 4.5)
            self.z += (az - self.z) * min(1.0, dt * 4.5)
            self.yaw = math.atan2(dx_p, dz_p)
            self.roll = self.peek_lean + math.sin(self.state_timer * 2.5) * 0.04
            if (has_los and dist_p < 6.4) or self.state_timer <= 0.0:
                self.state = "CHARGE" if dist_p < 12.5 else "STALK_FAR"
                if self.state == "CHARGE":
                    audio.play_panned("backrooms_charge_cue", 0.85 * (0.58 - 0.40 * pan), 0.85 * (0.58 + 0.40 * pan), muted)
                self.state_timer = 6.0
                self.roll = 0.0

        elif self.state == "CEILING_CRAWL":
            self.state_timer -= dt
            self.ceiling_inverted = True
            self.y = ceil_h - 0.04
            self.roll = math.sin(self.state_timer * 8.0) * 0.09
            self._move_toward_bfs(p_cell, 3.65, dt)
            self.yaw = math.atan2(dx_p, dz_p)
            self.skitter_timer -= dt
            if self.skitter_timer <= 0.0 and dist_p < 18.0:
                self.skitter_timer = self.rng.uniform(1.4, 2.3)
                vol = max(0.16, min(0.90, 1.0 - dist_p / 19.0))
                audio.play_panned("ceiling_skitter", vol * (0.5 - 0.35 * pan), vol * (0.5 + 0.35 * pan), muted)
            if dist_p < 3.9 or self.state_timer <= 0.0:
                self.ceiling_inverted = False
                self.y = 0.0
                self.roll = 0.0
                self.state = "CHARGE" if dist_p < 10.5 else "STALK_FAR"
                if self.state == "CHARGE":
                    audio.play_panned("backrooms_charge_cue", 0.90 * (0.58 - 0.40 * pan), 0.90 * (0.58 + 0.40 * pan), muted)
                self.state_timer = 5.8

        elif self.state == "CHARGE":
            self.ceiling_inverted = False
            self.y = 0.0
            self.camo_amount = 0.16
            self.roll = math.sin(self.state_timer * 17.0) * 0.09
            self.state_timer -= dt
            charge_spd = 6.05
            if has_los and dist_p > 0.4:
                step = min(dist_p, charge_spd * dt)
                nx = self.x + (dx_p / dist_p) * step
                nz = self.z + (dz_p / dist_p) * step
                ngx, ngz = int(nx // CELL_SIZE), int(nz // CELL_SIZE)
                if 0 <= ngx < MAP_W and 0 <= ngz < MAP_H and self.solid[ngz, ngx] == OPEN:
                    self.x, self.z = nx, nz
                else:
                    self._move_toward_bfs(p_cell, charge_spd, dt)
                self.yaw = math.atan2(dx_p, dz_p)
            else:
                self._move_toward_bfs(p_cell, 5.45, dt)

            self.step_timer -= dt
            if self.step_timer <= 0.0 and dist_p < 16.0:
                self.step_timer = 0.28
                vol = max(0.18, min(0.95, 1.0 - dist_p / 16.0))
                audio.play_panned("step_concrete", vol * (0.5 - 0.38 * pan), vol * (0.5 + 0.38 * pan), muted)

            if self.state_timer <= 0.0 and not has_los:
                self.state = "STALK_FAR"
                self.state_timer = 2.6

        # Strict catch check — NEVER catches while stunned/fleeing or in debug_fly!
        caught = (
            (not debug_fly)
            and (self.state not in ("STUNNED", "FLEE"))
            and (not self.ceiling_inverted)
            and dist_p < 1.02
            and has_los
        )
        dread = max(0.0, min(1.0, (13.0 - dist_p) / 11.5))
        if self.state == "CHARGE":
            dread = max(dread, 0.78)
        elif self.state == "CEILING_CRAWL" and dist_p < 9.5:
            dread = max(dread, 0.55)
        return caught, dread


def _draw_bodycam_osd(
    surf: pygame.Surface,
    elapsed: float,
    zone: int,
    settings: AppSettings,
    flash_ready: bool,
    flash_cd: float,
    flash_max_cd: float,
    status_msg: str,
    prompt_msg: str,
    fonts: dict,
    debug_fly: bool = False,
    debug_bright: bool = False,
    player_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    exit_dist: float = 0.0,
    stalker_info: str = "",
    fps: float = 60.0,
) -> None:
    surf.fill((0, 0, 0, 0))
    w, h = surf.get_size()
    f_lg, f_md, f_sm = fonts["lg"], fonts["md"], fonts["sm"]

    white = (238, 238, 230)
    dim = (205, 208, 198)
    red = (240, 52, 46)
    amber = (242, 206, 104)
    green = (128, 238, 146)
    cyan = (115, 240, 225)
    shadow = (8, 9, 8)

    def draw_txt(font, text: str, x: int, y: int, col):
        surf.blit(font.render(text, False, shadow), (x + 1, y + 1))
        surf.blit(font.render(text, False, col), (x, y))

    # Pure Bodycam / Recording Overlay ONLY (no extraneous game HUD bars or clutter!)
    br_col = (224, 228, 218, 155)
    m, L = 16, 18
    pygame.draw.lines(surf, br_col, False, [(m, m + L), (m, m), (m + L, m)], 1)
    pygame.draw.lines(surf, br_col, False, [(w - m - L, m), (w - m, m), (w - m, m + L)], 1)
    pygame.draw.lines(surf, br_col, False, [(m, h - m - L), (m, h - m), (m + L, h - m)], 1)
    pygame.draw.lines(surf, br_col, False, [(w - m - L, h - m), (w - m, h - m), (w - m, h - m - L)], 1)

    # Top-left: Blinking REC dot + Cam Serial
    if int(elapsed * 2.0) % 2 == 0:
        pygame.draw.circle(surf, shadow, (33, 29), 4)
        pygame.draw.circle(surf, red, (32, 28), 4)
    draw_txt(f_md, "REC", 42, 22, white)
    draw_txt(f_sm, "AXON-B4", 26, 38, dim)

    # Debug Noclip HUD (only when Debug Fly is toggled on)
    if debug_fly:
        bright_tag = "ON" if debug_bright else "OFF"
        draw_txt(f_md, f"[DEBUG FLY]  BRIGHT(B): {bright_tag}  EXIT: {exit_dist:.1f}m  FPS: {int(fps)}", 26, 56, cyan)
        draw_txt(f_sm, f"POS: ({player_pos[0]:.1f},{player_pos[1]:.1f},{player_pos[2]:.1f})  {stalker_info}", 26, 72, white)

    # Top-right: 1998 Bodycam Date & Timecode only (Flash charge LED lives diegetically on the 3D camera!)
    sec_total = int(elapsed) + 2 * 3600 + 14 * 60 + 7
    tc = f"NOV 20 1998  {(sec_total // 3600) % 24:02d}:{(sec_total // 60) % 60:02d}:{sec_total % 60:02d}"
    draw_txt(f_md, tc, w - f_md.size(tc)[0] - 26, 22, white)

    # Minimal contextual Exit Gate interaction prompt only when standing right next to switch
    if prompt_msg:
        draw_txt(f_md, prompt_msg, (w - f_md.size(prompt_msg)[0]) // 2, h // 2 + 20, amber)


def _find_nearest_open_cell(solid: np.ndarray, gx: int, gz: int) -> tuple[float, float]:
    best = (3.5 * CELL_SIZE, 3.5 * CELL_SIZE)
    best_d2 = 1e9
    for z in range(1, MAP_H - 1):
        for x in range(1, MAP_W - 1):
            if solid[z, x] == OPEN:
                d2 = (x - gx) ** 2 + (z - gz) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best = ((x + 0.5) * CELL_SIZE, (z + 0.5) * CELL_SIZE)
    return best


def run_backrooms(
    display: DisplayManager,
    post: PostProcessor,
    settings: AppSettings,
    audio: SoundBank,
) -> str:
    """Run the compact Backrooms Escape with Flash Camera, DbD Exit Gate & Shadow Stalker."""
    settings.apply_game_default_filter(0)  # Signature Bodycam VHS filter
    pygame.display.set_caption("TAPE 01: THE BACKROOMS")
    pygame.mouse.set_visible(False)
    pygame.event.set_grab(True)
    pygame.mouse.get_rel()

    tex_layers = build_backrooms_textures()
    tex_array = create_texture_array(tex_layers)
    camera_mesh = build_flash_camera_mesh(detailed=settings.detailed_models)
    stalker_mesh = build_backrooms_stalker_mesh(detailed=settings.detailed_models)
    shader = compile_shader_program(WORLD_VERT_SRC, BACKROOMS_FRAG_SRC)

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
    u_flash_burst = glGetUniformLocation(shader, "uFlashBurst")
    u_fl_pos = glGetUniformLocation(shader, "uFlashPos")
    u_fl_dir = glGetUniformLocation(shader, "uFlashDir")
    u_dither = glGetUniformLocation(shader, "uDitherLevels")
    u_amb_boost = glGetUniformLocation(shader, "uAmbientBoost")
    u_led_col = glGetUniformLocation(shader, "uLedColor")
    u_st_camo = glGetUniformLocation(shader, "uStalkerCamo")
    u_st_tint = glGetUniformLocation(shader, "uStalkerTint")
    u_st_surf = glGetUniformLocation(shader, "uStalkerSurface")
    ident = identity_matrix()

    fonts = {
        "xl": pygame.font.SysFont("consolas", 26, bold=True),
        "lg": pygame.font.SysFont("consolas", 18, bold=True),
        "md": pygame.font.SysFont("consolas", 13, bold=True),
        "sm": pygame.font.SysFont("consolas", 11, bold=False),
    }

    world_mesh: Mesh | None = None
    run_data: dict = {}
    stalker: BackroomsStalker | None = None
    px = py = pz = 0.0
    yaw = pitch = 0.0
    bob_phase = step_accum = 0.0
    flash_burst = 0.0
    flash_cooldown = 0.0
    FLASH_MAX_CD = 2.4
    cam_recoil = 0.0
    debug_fly = False
    debug_bright = False
    cur_fog_col = ZONE_FOG_COLOR[Z_CLASSIC].copy()
    cur_fog_den = ZONE_FOG_DENSITY[Z_CLASSIC]
    cur_dread_vol = 0.0
    glitch_burst = 0.55
    status_msg = ""
    status_timer = 0.0
    game_state = "playing"   # playing | escaped | caught
    end_timer = 0.0
    elapsed = 0.0

    def reset_run() -> None:
        nonlocal world_mesh, run_data, stalker, px, py, pz, yaw, pitch
        nonlocal bob_phase, step_accum, flash_burst, flash_cooldown, cam_recoil
        nonlocal cur_fog_col, cur_fog_den, cur_dread_vol, glitch_burst
        nonlocal status_msg, status_timer, game_state, end_timer, elapsed
        if world_mesh is not None:
            world_mesh.delete()
        run_data = generate_backrooms_run(seed=None)
        world_mesh = Mesh(build_backrooms_mesh(run_data))
        stalker = BackroomsStalker(run_data, random.Random(run_data["seed"] ^ 0x5A3C))

        sx, sz = run_data["spawn_cell"]
        px, py, pz = (sx + 0.5) * CELL_SIZE, EYE_HEIGHT, (sz + 0.5) * CELL_SIZE
        # Face player smoothly toward their first open corridor direction
        yaw, pitch = 0.0, 0.0
        nxt = run_data["next_to_exit"].get((sx, sz))
        if nxt is not None:
            yaw = math.atan2(nxt[1] - sz, nxt[0] - sx)
        bob_phase = step_accum = 0.0
        flash_burst = flash_cooldown = cam_recoil = 0.0
        cur_z0 = int(run_data["zones"][sz, sx])
        cur_fog_col = ZONE_FOG_COLOR[cur_z0].copy()
        cur_fog_den = ZONE_FOG_DENSITY[cur_z0]
        cur_dread_vol = 0.0
        glitch_burst = 0.55
        status_msg = "FIND THE EXIT GATE  //  FLASH THE STALKER"
        status_timer = 3.8
        game_state = "playing"
        end_timer = 0.0
        elapsed = 0.0

        audio.stop_all()
        audio.start_loop("backrooms_hum", volume=1.0, muted=settings.muted)
        audio.start_loop("backrooms_dread", volume=0.0, muted=settings.muted)
        audio.start_loop("backrooms_exit_hum", volume=0.0, muted=settings.muted)
        pygame.mouse.set_visible(False)
        pygame.event.set_grab(True)
        pygame.mouse.get_rel()

    reset_run()

    def can_move_to(x: float, z: float, radius: float = 0.44) -> bool:
        solid = run_data["solid"]
        prop_cells = run_data["prop_cells"]
        for ox, oz in ((-radius, -radius), (radius, -radius), (-radius, radius), (radius, radius)):
            gx = int((x + ox) // CELL_SIZE)
            gz = int((z + oz) // CELL_SIZE)
            if gz < 0 or gz >= MAP_H or gx < 0 or gx >= MAP_W:
                return False
            if solid[gz, gx] != OPEN:
                return False
            if (gx, gz) in prop_cells:
                cx = (gx + 0.5) * CELL_SIZE
                cz = (gz + 0.5) * CELL_SIZE
                if abs((x + ox) - cx) < 0.72 and abs((z + oz) - cz) < 0.60:
                    return False
        return True

    pause_menu = PauseMenu(
        "TAPE 01: THE BACKROOMS",
        [
            ("WASD", "Move"),
            ("MOUSE", "Look Around"),
            ("SHIFT", "Sprint"),
            ("F / CLICK", "Camera Flash"),
            ("E", "Interact"),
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
        nonlocal debug_fly, debug_bright, px, py, pz
        debug_fly = not debug_fly
        if not debug_fly:
            debug_bright = False
            py = EYE_HEIGHT
            if not can_move_to(px, pz):
                gx0 = max(0, min(MAP_W - 1, int(px // CELL_SIZE)))
                gz0 = max(0, min(MAP_H - 1, int(pz // CELL_SIZE)))
                px, pz = _find_nearest_open_cell(run_data["solid"], gx0, gz0)

    clock = pygame.time.Clock()
    outcome = "launcher"
    running = True

    try:
        while running:
            dt = min(clock.tick(60) / 1000.0, 0.05)

            if pause_menu.active:
                for event in pygame.event.get():
                    act = pause_menu.handle_event(event, display, settings, audio, (post.overlay.w, post.overlay.h))
                    if act == "resume":
                        pause_menu.close(grab_mouse=True)
                    elif act == "toggle_debug":
                        toggle_debug_fly()
                    elif act == "eject":
                        outcome = "launcher"
                        running = False
                    elif act == "quit":
                        outcome = "quit"
                        running = False
                audio.duck_all_loops(0.16, settings.muted)
                win_w, win_h = display.size
                pause_menu.draw(post.overlay.surface, display, settings, debug_fly)
                post.present(win_w, win_h, elapsed, settings, static_intensity=0.0, glitch_burst=0.0, overlay_only=False)
                pygame.display.flip()
                continue

            elapsed += dt
            glitch_burst = max(0.0, glitch_burst - dt * 1.8)
            flash_burst = max(0.0, flash_burst - dt * 2.4)
            flash_cooldown = max(0.0, flash_cooldown - dt)
            cam_recoil = max(0.0, cam_recoil - dt * 4.2)
            status_timer = max(0.0, status_timer - dt)
            if status_timer <= 0.0:
                status_msg = ""

            want_flash = False
            want_interact = False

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
                        if game_state != "playing":
                            outcome = "launcher"
                            running = False
                        else:
                            pause_menu.open()
                    elif game_state != "playing" and event.key == pygame.K_r:
                        reset_run()
                    elif event.key == pygame.K_f and game_state == "playing":
                        want_flash = True
                    elif event.key == pygame.K_e and game_state == "playing":
                        want_interact = True
                    elif event.key == pygame.K_m:
                        settings.muted = not settings.muted
                    elif settings.dev_mode and event.key == pygame.K_v:
                        settings.cycle_filter()
                        glitch_burst = 0.35
                    elif settings.dev_mode and event.key == pygame.K_p:
                        settings.cycle_resolution()
                    elif settings.dev_mode and event.key in (pygame.K_n, pygame.K_F3) and game_state == "playing":
                        toggle_debug_fly()
                    elif settings.dev_mode and event.key == pygame.K_b and debug_fly:
                        debug_bright = not debug_bright
                elif event.type == pygame.MOUSEBUTTONDOWN and game_state == "playing":
                    if event.button in (1, 3):
                        want_flash = True

            if not running:
                break

            solid = run_data["solid"]
            zones = run_data["zones"]
            gate_pos = run_data["gate_pos"]
            switch_pos = run_data["switch_pos"]

            # Player Movement & Look
            moving = False
            if game_state == "playing":
                dx_m, dy_m = pygame.mouse.get_rel()
                yaw += dx_m * 0.0022
                pitch = max(-1.42, min(1.42, pitch - dy_m * 0.0022))

                keys = pygame.key.get_pressed()
                fwd_x, fwd_z = math.cos(yaw), math.sin(yaw)
                right_x, right_z = -math.sin(yaw), math.cos(yaw)
                mx_i = mz_i = 0.0
                if keys[pygame.K_w]:
                    mx_i += fwd_x; mz_i += fwd_z
                if keys[pygame.K_s]:
                    mx_i -= fwd_x; mz_i -= fwd_z
                if keys[pygame.K_d]:
                    mx_i += right_x; mz_i += right_z
                if keys[pygame.K_a]:
                    mx_i -= right_x; mz_i -= right_z

                if debug_fly:
                    fly_spd = (19.0 if keys[pygame.K_LSHIFT] else 10.5) * dt
                    mlen = math.hypot(mx_i, mz_i)
                    if mlen > 0.0:
                        px += (mx_i / mlen) * fly_spd
                        pz += (mz_i / mlen) * fly_spd
                    if keys[pygame.K_SPACE]:
                        py += fly_spd
                    if keys[pygame.K_LCTRL] or keys[pygame.K_c]:
                        py -= fly_spd
                    px = max(1.0, min(MAP_W * CELL_SIZE - 1.0, px))
                    pz = max(1.0, min(MAP_H * CELL_SIZE - 1.0, pz))
                    py = max(0.35, min(16.0, py))
                else:
                    sprinting = bool(keys[pygame.K_LSHIFT])
                    speed = (5.35 if sprinting else 3.40) * dt
                    mlen = math.hypot(mx_i, mz_i)
                    if mlen > 0.0:
                        vx, vz = (mx_i / mlen) * speed, (mz_i / mlen) * speed
                        if can_move_to(px + vx, pz):
                            px += vx
                            moving = True
                        if can_move_to(px, pz + vz):
                            pz += vz
                            moving = True
                    py = EYE_HEIGHT
                    if moving:
                        bob_phase += dt * (11.2 if sprinting else 7.8)
                        step_accum += dt * (2.55 if sprinting else 1.75)
                        if step_accum >= 1.0:
                            step_accum -= 1.0
                            gz_c = max(0, min(MAP_H - 1, int(pz // CELL_SIZE)))
                            gx_c = max(0, min(MAP_W - 1, int(px // CELL_SIZE)))
                            z_step = int(zones[gz_c, gx_c])
                            s_key = "step_water" if z_step == Z_TILES else ("step_concrete" if z_step == Z_MAINT else "step_carpet")
                            audio.play_oneshot(s_key, 0.58 if sprinting else 0.42, settings.muted)
            else:
                end_timer += dt

            bob_y = (math.sin(bob_phase) * 0.048) if (moving and not debug_fly) else 0.0
            cam_pos = np.array([px, py + bob_y, pz], dtype=np.float32)
            look_dir = np.array([
                math.cos(pitch) * math.cos(yaw),
                math.sin(pitch),
                math.cos(pitch) * math.sin(yaw),
            ], dtype=np.float32)
            look_dir /= max(float(np.linalg.norm(look_dir)), 1e-5)

            gx_cur = max(0, min(MAP_W - 1, int(px // CELL_SIZE)))
            gz_cur = max(0, min(MAP_H - 1, int(pz // CELL_SIZE)))
            cur_zone = int(zones[gz_cur, gx_cur])

            # Check Exit Gate Interaction!
            dist_to_gate = float(math.hypot(px - float(gate_pos[0]), pz - float(gate_pos[2])))
            dist_to_switch = float(math.hypot(px - float(switch_pos[0]), pz - float(switch_pos[2])))
            near_exit = min(dist_to_gate, dist_to_switch) < 2.65
            prompt_msg = ""
            if game_state == "playing" and near_exit:
                prompt_msg = "[E] PULL EXIT GATE LEVER"
                if want_interact:
                    game_state = "escaped"
                    end_timer = 0.0
                    audio.stop_all()
                    audio.play_oneshot("gate_open", 0.95, settings.muted)
                    glitch_burst = 0.65

            # Camera Flash Action (Stuns Backrooms Shadow Stalker!)
            if game_state == "playing" and want_flash and flash_cooldown <= 0.0:
                flash_burst = 1.0
                flash_cooldown = FLASH_MAX_CD
                cam_recoil = 1.0
                audio.play_oneshot("camera_flash", 0.92, settings.muted)
                if stalker is not None and stalker.check_flash_stun(cam_pos, look_dir, (gx_cur, gz_cur)):
                    audio.play_oneshot("stalker_stun", 0.95, settings.muted)
                    glitch_burst = 0.55
                    status_msg = "ENTITY BLINDED // IT RETREATS INTO THE MAZE!"
                    status_timer = 2.6

            # Stalker AI Update (Chameleon camouflage + unseen charge cue + wall/ceiling flee!)
            dread = 0.0
            if game_state == "playing" and stalker is not None:
                caught, dread = stalker.update(dt, px, pz, yaw, look_dir, cam_pos, audio, settings.muted, debug_fly)
                if caught:
                    game_state = "caught"
                    end_timer = 0.0
                    audio.stop_all()
                    audio.play_oneshot("jumpscare", 0.98, settings.muted)
                    glitch_burst = 1.0

            # Smooth Fog & Spatial Audio Mixing (Fluorescent Hum + Dread + DbD Exit Gate Hatch Hum!)
            if game_state == "playing":
                target_fog = ZONE_FOG_COLOR[cur_zone]
                target_den = ZONE_FOG_DENSITY[cur_zone]
                cur_fog_col += (target_fog - cur_fog_col) * min(1.0, dt * 2.5)
                cur_fog_den += (target_den - cur_fog_den) * min(1.0, dt * 2.5)

                target_dread = max(dread, 0.72 if cur_zone == Z_RED else (0.35 if cur_zone in (Z_MAINT, Z_TILES) else 0.0))
                cur_dread_vol += (target_dread - cur_dread_vol) * min(1.0, dt * 2.5)
                audio.set_loop_volume("backrooms_hum", 0.96, settings.muted)
                audio.set_loop_volume("backrooms_dread", cur_dread_vol * 0.85, settings.muted)

                # Stereo-panned gentle Dead-by-Daylight Hatch hum radiating from the random Exit Gate!
                if dist_to_gate < 28.0:
                    eg_vol = ((1.0 - dist_to_gate / 28.0) ** 1.45) * 0.92
                    right_x, right_z = -math.sin(yaw), math.cos(yaw)
                    ep = max(-1.0, min(1.0, ((float(gate_pos[0]) - px) * right_x + (float(gate_pos[2]) - pz) * right_z) / max(dist_to_gate, 1.0)))
                    audio.set_loop_pan("backrooms_exit_hum", eg_vol * (0.55 - 0.42 * ep), eg_vol * (0.55 + 0.42 * ep), settings.muted)
                else:
                    audio.set_loop_pan("backrooms_exit_hum", 0.0, 0.0, settings.muted)

            # Render 3D Scene
            win_w, win_h = display.size
            post.begin_scene(settings, win_w, win_h)
            glClearColor(float(cur_fog_col[0]), float(cur_fog_col[1]), float(cur_fog_col[2]), 1.0)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

            if game_state == "caught" and stalker is not None:
                # Dramatic close-up face lunge
                face_t = stalker.target_world_pos()
                cam_render = face_t + np.array([math.sin(stalker.yaw) * 0.78, 0.06, math.cos(stalker.yaw) * 0.78], dtype=np.float32)
                view = look_at_matrix(cam_render, face_t, np.array([0.0, 1.0, 0.0], dtype=np.float32))
            else:
                view = look_at_matrix(cam_pos, cam_pos + look_dir, np.array([0.0, 1.0, 0.0], dtype=np.float32))
            proj = perspective_matrix(72.0, win_w / max(float(win_h), 1.0), 0.05, 78.0)

            glUseProgram(shader)
            glUniformMatrix4fv(u_proj, 1, GL_TRUE, proj)
            glUniformMatrix4fv(u_view, 1, GL_TRUE, view)
            glUniform3fv(u_cam, 1, cam_pos)
            glUniform1f(u_time, elapsed)
            glUniform1f(u_snap, 1.0 if settings.vertex_snap else 0.0)
            sx_r, sy_r = settings.snap_res()
            glUniform2f(u_snap_res, sx_r, sy_r)
            glUniform3fv(u_fog_col, 1, cur_fog_col)
            glUniform1f(u_fog_den, 0.012 if (debug_fly and debug_bright) else cur_fog_den)
            glUniform1f(u_flash_burst, flash_burst)
            glUniform3fv(u_fl_pos, 1, cam_pos)
            glUniform3fv(u_fl_dir, 1, look_dir)
            glUniform1f(u_dither, settings.dither_levels())
            glUniform1f(u_amb_boost, 1.0 if (debug_fly and debug_bright) else 0.0)

            ready_led = (0.16, 0.96, 0.34) if flash_cooldown <= 0.0 else (0.96, 0.22, 0.14)
            glUniform3f(u_led_col, *ready_led)

            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D_ARRAY, tex_array)

            # 1. Backrooms World Mesh
            glUniformMatrix4fv(u_model, 1, GL_TRUE, ident)
            glUniform1f(u_jitter, 0.0)
            if world_mesh is not None:
                world_mesh.draw()

            # 2. Chameleon Shadow Stalker Mesh (dynamically matches FLOOR, WALL, or CEILING surface palette!)
            if stalker is not None:
                sm = _stalker_model_matrix(
                    stalker.x, stalker.y, stalker.z, stalker.yaw,
                    roll=stalker.roll, ceiling_inverted=stalker.ceiling_inverted,
                )
                st_surf = stalker.surface_kind()
                st_tint = stalker.surface_camo_tint()
                glUniform1f(u_st_camo, 0.0 if (debug_fly and debug_bright) else stalker.camo_amount)
                glUniform3fv(u_st_tint, 1, st_tint)
                glUniform1i(u_st_surf, st_surf)
                glUniformMatrix4fv(u_model, 1, GL_TRUE, sm)
                glUniform1f(u_jitter, 0.085 if stalker.state == "STUNNED" else (0.032 if stalker.state == "CHARGE" else 0.008))
                stalker_mesh.draw()

            # 3. Foreground 3D Flash Camera Viewmodel (depth-cleared so it never clips walls!)
            if game_state == "playing":
                glClear(GL_DEPTH_BUFFER_BIT)
                cm = _camera_model_matrix(cam_pos, look_dir, bob_phase, moving and not debug_fly, cam_recoil)
                glUniformMatrix4fv(u_model, 1, GL_TRUE, cm)
                glUniform1f(u_jitter, 0.0)
                camera_mesh.draw()

            # 4. OSD / End-Screen Overlay
            st_info = f"STALKER: {stalker.state} ({math.hypot(stalker.x - px, stalker.z - pz):.1f}m)" if stalker else ""
            _draw_bodycam_osd(
                post.overlay.surface, elapsed, cur_zone, settings,
                flash_cooldown <= 0.0, flash_cooldown, FLASH_MAX_CD,
                status_msg, prompt_msg, fonts,
                debug_fly=debug_fly, debug_bright=debug_bright,
                player_pos=(px, py, pz), exit_dist=dist_to_gate,
                stalker_info=st_info, fps=clock.get_fps(),
            )

            if game_state != "playing":
                ov = post.overlay.surface
                ow, oh = ov.get_size()
                veil = pygame.Surface((ow, oh), pygame.SRCALPHA)
                veil.fill((8, 16, 12, 180) if game_state == "escaped" else (24, 6, 6, 195))
                ov.blit(veil, (0, 0))
                title = "GATE OPENED // ESCAPED LEVEL 0" if game_state == "escaped" else "SIGNAL LOST // CAUGHT IN THE MAZE"
                tcol = (145, 240, 165) if game_state == "escaped" else (244, 72, 62)
                t_s = fonts["xl"].render(title, False, tcol)
                ov.blit(t_s, ((ow - t_s.get_width()) // 2, oh // 2 - 42))
                sub = f"TIME: {int(elapsed // 60):02d}:{int(elapsed % 60):02d}  |  FLASH STUNS: {stalker.stun_count if stalker else 0}"
                s_s = fonts["md"].render(sub, False, (230, 232, 224))
                ov.blit(s_s, ((ow - s_s.get_width()) // 2, oh // 2 + 2))
                act_s = fonts["md"].render("[R] PLAY AGAIN   |   [ESC] RETURN TO BEDROOM", False, (244, 212, 118))
                ov.blit(act_s, ((ow - act_s.get_width()) // 2, oh // 2 + 34))

            static_amt = 0.35 if game_state == "caught" else (dread * 0.24 + (0.04 if cur_zone == Z_RED else 0.0))
            post.present(
                win_w, win_h, elapsed, settings,
                static_intensity=static_amt,
                glitch_burst=glitch_burst,
                vignette_extra=0.08 if cur_zone == Z_RED else (dread * 0.14),
                overlay_only=False,
            )
            pygame.display.flip()
    finally:
        audio.stop_all()
        if world_mesh is not None:
            world_mesh.delete()
        camera_mesh.delete()
        stalker_mesh.delete()
        glDeleteTextures(1, [tex_array])
        glDeleteProgram(shader)
        pygame.event.set_grab(False)
        pygame.mouse.set_visible(True)

    return outcome

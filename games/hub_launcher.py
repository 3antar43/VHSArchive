"""3D Interactive Bedroom Hub with 3 Selectable Styles (Classic Menu, VHS Box, Realism HD),
Global Asset Detail Toggle, Canonical 5-Tape Hover Hues, CRT Zoom & Hub Settings."""

from __future__ import annotations

import math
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
from engine.math3d import identity_matrix, look_at_matrix, model_matrix_trs, perspective_matrix
from engine.mesh_primitives import (
    push_bevel_box,
    push_cylinder,
    push_ellipsoid,
    push_lathed_lamp,
    push_potted_plant,
    push_sculpted_couch,
    push_sculpted_table,
    push_tube,
)
from engine.pause_menu import PauseMenu
from engine.shaders import HUB_FRAG_SRC, HUB_REALISM_FRAG_SRC, WORLD_VERT_SRC
from engine.textures import (
    HUB_CARPET,
    HUB_CEIL,
    HUB_COUCH,
    HUB_LAWN_LAMP,
    HUB_NEIGHBOR_WALL,
    HUB_POSTER_1,
    HUB_POSTER_2,
    HUB_QUILT,
    HUB_ROOF_ROAD,
    HUB_RUG,
    HUB_SKY_DUSK,
    HUB_TAPE_BR,
    HUB_TAPE_CV,
    HUB_TAPE_FR,
    HUB_TAPE_HS,
    HUB_TAPE_ND,
    HUB_TV_CASE,
    HUB_TV_SCREEN,
    HUB_VHS_BOX,
    HUB_WALL,
    HUB_WINDOW_GLASS,
    HUB_WOOD,
    build_hub_textures,
    build_realism_hub_textures,
)

ROOM_W = 5.8
ROOM_D = 5.0
ROOM_H = 2.85
STAND_EYE = 1.56

# Seated camera presets per hub style (menu & realism frame TV + side VHS collection cleanly left of the side tape panel)
SEAT_POS_MENU = np.array([2.72, 1.18, 2.68], dtype=np.float32)
SEAT_LOOK_MENU = np.array([3.20, 1.10, 0.83], dtype=np.float32)

SEAT_POS_BOX = np.array([2.90, 1.24, 2.66], dtype=np.float32)
SEAT_LOOK_BOX = np.array([2.90, 0.84, 0.90], dtype=np.float32)

# Realism Hub frames the TV & console slightly left-of-center so the modern right-hand tape list stays unobstructed
SEAT_POS_REAL = np.array([2.72, 1.18, 2.68], dtype=np.float32)
SEAT_LOOK_REAL = np.array([3.18, 1.08, 0.83], dtype=np.float32)

TV_CENTER = np.array([2.90, 1.14, 0.83], dtype=np.float32)
ZOOM_END_POS = np.array([2.90, 1.14, 0.94], dtype=np.float32)
STAND_TARGET_POS = np.array([2.90, STAND_EYE, 3.68], dtype=np.float32)
STAND_TARGET_YAW = -math.pi * 0.5
STAND_TARGET_PITCH = -0.05
POSTER_REALISM_PT = np.array([4.76, 1.71, 0.05], dtype=np.float32)
BED_CENTER = np.array([0.82, 0.56, 3.82], dtype=np.float32)
BED_LIE_POS = np.array([0.85, 0.88, 4.10], dtype=np.float32)
BED_LIE_LOOK = np.array([2.20, 1.48, 2.25], dtype=np.float32)

# Canonical 5-Tape Catalog with exact user-specified hover hues & clean player-facing subtitles:
# Tuple: (route, title, subtitle, crt_glow_rgb, ui_accent_rgb, cassette_tex)
TAPE_CATALOG = [
    ("backrooms",   "TAPE 01: THE BACKROOMS",    "FOUND FOOTAGE // LEVEL 0",    (0.98, 0.86, 0.32), (248, 218, 86),  HUB_TAPE_BR),
    ("forest",      "TAPE 02: PINEWOODS",        "LOST IN THE WOODS",           (0.26, 0.56, 0.98), (104, 174, 252), HUB_TAPE_FR),
    ("house",       "TAPE 03: THE HOUSE",        "STAY QUIET. DON'T BE SEEN.",  (0.68, 0.32, 0.96), (194, 128, 252), HUB_TAPE_HS),
    ("castlevania", "TAPE 04: BLOODKEEP",        "SLAY THE CURSED SPAWN",       (0.96, 0.24, 0.24), (248, 86, 86),   HUB_TAPE_CV),
    ("nacht",       "TAPE 05: NACHT DER UNTOTEN","THE DEAD COME FOR YOU",       (0.48, 0.60, 0.72), (150, 178, 206), HUB_TAPE_ND),
]

# Base world positions of the 5 physical 3D VHS cassettes standing inside the coffee-table box (style="box")
TAPE_BASE_POS = [
    np.array([2.48 + i * 0.21, 0.56, 1.72], dtype=np.float32)
    for i in range(len(TAPE_CATALOG))
]


def _push_tri(v: list[float], p0, p1, p2, n, uv0, uv1, uv2, tex: float, kind: float = 0.0, em: float = 0.0):
    for p, uv in ((p0, uv0), (p1, uv1), (p2, uv2)):
        v.extend((p[0], p[1], p[2], n[0], n[1], n[2], uv[0], uv[1], tex, kind, em))


def _push_quad(v: list[float], p0, p1, p2, p3, n, uv0, uv1, uv2, uv3, tex: float, kind: float = 0.0, em: float = 0.0):
    _push_tri(v, p0, p1, p2, n, uv0, uv1, uv2, tex, kind, em)
    _push_tri(v, p0, p2, p3, n, uv0, uv2, uv3, tex, kind, em)


def _push_box(
    v: list[float],
    x0: float, y0: float, z0: float,
    x1: float, y1: float, z1: float,
    tex_side: float, tex_top: float | None = None,
    uv_scale: float = 0.75, kind: float = 0.0, em: float = 0.0,
    uv_rect: tuple[float, float, float, float] | None = None,
):
    if tex_top is None:
        tex_top = tex_side
    if uv_rect is not None:
        u0, v0, u1, v1 = uv_rect
        uvs_t = uvs_s = uvs_d = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
    else:
        w = max(0.25, (x1 - x0) * uv_scale)
        d = max(0.25, (z1 - z0) * uv_scale)
        h = max(0.25, (y1 - y0) * uv_scale)
        uvs_t = ((0, 0), (w, 0), (w, d), (0, d))
        uvs_s = ((0, 0), (w, 0), (w, h), (0, h))
        uvs_d = ((0, 0), (d, 0), (d, h), (0, h))

    _push_quad(v, (x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1), (0, 1, 0), *uvs_t, tex_top, kind, em)
    _push_quad(v, (x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (0, 0, -1), *uvs_s, tex_side, kind, em)
    _push_quad(v, (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), (0, 0, 1), *uvs_s, tex_side, kind, em)
    _push_quad(v, (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0), (-1, 0, 0), *uvs_d, tex_side, kind, em)
    _push_quad(v, (x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (1, 0, 0), *uvs_d, tex_side, kind, em)


def build_vhs_cassette_meshes(mat_kind: float = 0.0) -> list[Mesh]:
    """Build 5 individual physical 3D VHS cassette meshes that lift out of the coffee-table box."""
    meshes: list[Mesh] = []
    for _, _, _, _, _, tex_id in TAPE_CATALOG:
        v: list[float] = []
        # Upright VHS sleeve (0.164m wide x 0.24m tall x 0.052m thick, front cover faces +Z toward seated player)
        _push_box(
            v, -0.082, -0.12, -0.026, 0.082, 0.12, 0.026,
            float(tex_id), float(HUB_TV_CASE), kind=mat_kind, uv_rect=(0, 0, 1, 1),
        )
        meshes.append(Mesh(np.array(v, dtype=np.float32)))
    return meshes


def build_hub_world(style: str = "menu", detailed: bool = True) -> tuple[Mesh, list[tuple[float, float, float, float]]]:
    """Build the 3D Dusk Bedroom Hub & Neighborhood Diorama for 'menu', 'box', or 'realism' styles.

    Supports both `detailed=True` (sculpted low-poly furniture, lathed lamps, potted plant, beveled tables,
    rounded pillows/trees) and `detailed=False` (classic geometric PS1 box shapes).
    """
    v: list[float] = []
    colliders: list[tuple[float, float, float, float]] = []
    is_real = (style == "realism")

    def m(real_mat: float) -> float:
        return real_mat if is_real else 0.0

    ext = 3.0 if is_real else 1.0

    def col_box(
        x0: float, y0: float, z0: float,
        x1: float, y1: float, z1: float,
        tex_s: float, tex_t: float | None = None,
        uv_s: float = 0.75, real_mat: float = 1.0,
    ):
        if detailed and not is_real and (y1 - y0) > 0.25:
            push_bevel_box(v, x0, y0, z0, x1, y1, z1, tex_s, tex_t, bevel=0.024, uv_scale=uv_s, mat=m(real_mat))
        elif detailed and is_real:
            push_bevel_box(v, x0, y0, z0, x1, y1, z1, tex_s, tex_t, bevel=0.026, uv_scale=uv_s, mat=m(real_mat))
        else:
            _push_box(v, x0, y0, z0, x1, y1, z1, tex_s, tex_t, uv_scale=uv_s, kind=m(real_mat))
        colliders.append((x0, z0, x1, z1))

    # 1. Bedroom Shell (Oak floor in Realism / Carpet in Retro)
    floor_u = 4.2 if is_real else 3.5
    floor_v = 3.6 if is_real else 3.0
    _push_quad(v, (0, 0, 0), (ROOM_W, 0, 0), (ROOM_W, 0, ROOM_D), (0, 0, ROOM_D),
               (0, 1, 0), (0, 0), (floor_u, 0), (floor_u, floor_v), (0, floor_v), float(HUB_CARPET), m(1.0))
    _push_quad(v, (1.65, 0.012, 1.02), (4.15, 0.012, 1.02), (4.15, 0.012, 2.42), (1.65, 0.012, 2.42),
               (0, 1, 0), (0, 0), (1, 0), (1, 1), (0, 1), float(HUB_RUG), m(0.0))
    _push_quad(v, (0, ROOM_H, 0), (0, ROOM_H, ROOM_D), (ROOM_W, ROOM_H, ROOM_D), (ROOM_W, ROOM_H, 0),
               (0, -1, 0), (0, 0), (0, 3.0), (3.5, 3.0), (3.5, 0), float(HUB_CEIL), m(0.0))

    _push_quad(v, (0, 0, 0), (ROOM_W, 0, 0), (ROOM_W, ROOM_H, 0), (0, ROOM_H, 0),
               (0, 0, 1), (0, 0), (3.0, 0), (3.0, 1.0), (0, 1.0), float(HUB_WALL), m(0.0))
    _push_quad(v, (0, 0, ROOM_D), (0, 0, 0), (0, ROOM_H, 0), (0, ROOM_H, ROOM_D),
               (1, 0, 0), (0, 0), (2.8, 0), (2.8, 1.0), (0, 1.0), float(HUB_WALL), m(0.0))
    _push_quad(v, (ROOM_W, 0, ROOM_D), (0, 0, ROOM_D), (0, ROOM_H, ROOM_D), (ROOM_W, ROOM_H, ROOM_D),
               (0, 0, -1), (0, 0), (3.0, 0), (3.0, 1.0), (0, 1.0), float(HUB_WALL), m(0.0))

    # East Wall split around large Dusk Window
    _push_quad(v, (ROOM_W, 0, 0), (ROOM_W, 0, 1.05), (ROOM_W, ROOM_H, 1.05), (ROOM_W, ROOM_H, 0),
               (-1, 0, 0), (0, 0), (0.6, 0), (0.6, 1.0), (0, 1.0), float(HUB_WALL), m(0.0))
    _push_quad(v, (ROOM_W, 0, 3.95), (ROOM_W, 0, ROOM_D), (ROOM_W, ROOM_H, ROOM_D), (ROOM_W, ROOM_H, 3.95),
               (-1, 0, 0), (0, 0), (0.6, 0), (0.6, 1.0), (0, 1.0), float(HUB_WALL), m(0.0))
    _push_quad(v, (ROOM_W, 0, 1.05), (ROOM_W, 0, 3.95), (ROOM_W, 0.82, 3.95), (ROOM_W, 0.82, 1.05),
               (-1, 0, 0), (0, 0), (1.6, 0), (1.6, 0.30), (0, 0.30), float(HUB_WALL), m(0.0))
    _push_quad(v, (ROOM_W, 2.32, 1.05), (ROOM_W, 2.32, 3.95), (ROOM_W, ROOM_H, 3.95), (ROOM_W, ROOM_H, 1.05),
               (-1, 0, 0), (0, 0.82), (1.6, 0.82), (1.6, 1.0), (0, 1.0), float(HUB_WALL), m(0.0))

    # Window sill, trim casing & dusk glass
    sill_tex = float(HUB_CEIL) if is_real else float(HUB_WOOD)
    _push_box(v, ROOM_W - 0.14, 0.78, 0.96, ROOM_W + 0.08, 0.85, 4.04, sill_tex, uv_scale=1.0, kind=m(2.0))
    if is_real or detailed:
        # Clean window top header & side casings + warm curtain panels
        _push_box(v, ROOM_W - 0.08, 2.30, 0.96, ROOM_W + 0.04, 2.38, 4.04, sill_tex, uv_scale=1.0, kind=m(2.0))
        _push_box(v, ROOM_W - 0.08, 0.82, 0.96, ROOM_W + 0.04, 2.32, 1.06, sill_tex, uv_scale=1.0, kind=m(2.0))
        _push_box(v, ROOM_W - 0.08, 0.82, 3.94, ROOM_W + 0.04, 2.32, 4.04, sill_tex, uv_scale=1.0, kind=m(2.0))
        # Curtain rod + side drapes
        push_tube(v, (ROOM_W - 0.12, 2.46, 0.80), (ROOM_W - 0.12, 2.46, 4.20), 0.018, 0.018, float(HUB_TV_CASE), segments=8, mat=m(2.0))
        _push_box(v, ROOM_W - 0.16, 0.24, 0.76, ROOM_W - 0.04, 2.44, 1.08, float(HUB_COUCH), uv_scale=0.9, kind=m(0.0))
        _push_box(v, ROOM_W - 0.16, 0.24, 3.92, ROOM_W - 0.04, 2.44, 4.24, float(HUB_COUCH), uv_scale=0.9, kind=m(0.0))

    _push_quad(v, (ROOM_W + 0.02, 0.82, 1.05), (ROOM_W + 0.02, 0.82, 3.95),
               (ROOM_W + 0.02, 2.32, 3.95), (ROOM_W + 0.02, 2.32, 1.05),
               (-1, 0, 0), (0, 0), (2.0, 0), (2.0, 1.0), (0, 1.0), float(HUB_WINDOW_GLASS), m(2.0))

    # Crisp white baseboards & ceiling flush mount light fixture in Realism (and detailed mode)
    if is_real:
        _push_box(v, 0.0, 0.0, 0.0, ROOM_W, 0.11, 0.03, float(HUB_CEIL), kind=m(1.0))
        _push_box(v, 0.0, 0.0, 0.0, 0.03, 0.11, ROOM_D, float(HUB_CEIL), kind=m(1.0))
        _push_box(v, 0.0, 0.0, ROOM_D - 0.03, ROOM_W, 0.11, ROOM_D, float(HUB_CEIL), kind=m(1.0))
        _push_box(v, ROOM_W - 0.03, 0.0, 0.0, ROOM_W, 0.11, ROOM_D, float(HUB_CEIL), kind=m(1.0))
        # Subtle modern ceiling flush-mount dome fixture
        push_cylinder(v, 2.90, ROOM_H - 0.04, 2.50, ROOM_H, 0.24, 0.26, float(HUB_TV_CASE), segments=14, mat=m(2.0))
        push_ellipsoid(v, 2.90, ROOM_H - 0.06, 2.50, 0.21, 0.07, 0.21, float(HUB_LAWN_LAMP), rings=5, sectors=12, mat=m(0.0), em=1.0)

    # 2. Entertainment Center, VCR & CRT Television
    if detailed:
        # Sculpted media console with beveled top & tapered legs
        push_bevel_box(v, 1.92, 0.14, 0.10, 3.88, 0.68, 0.88, float(HUB_WOOD), float(HUB_WOOD), bevel=0.025, uv_scale=0.75, mat=m(1.0))
        for lx in (2.02, 3.78):
            for lz in (0.18, 0.78):
                push_cylinder(v, lx, 0.0, lz, 0.15, 0.028, 0.042, float(HUB_WOOD), segments=8, mat=m(1.0))
        colliders.append((1.92, 0.10, 3.88, 0.88))
        # Sleek beveled VCR deck + CRT TV housing with rounded top shoulder
        push_bevel_box(v, 2.36, 0.68, 0.26, 3.44, 0.81, 0.88, float(HUB_TV_CASE), bevel=0.015, uv_scale=1.0, mat=m(2.0))
        push_bevel_box(v, 2.33, 0.81, 0.18, 3.47, 1.54, 0.82, float(HUB_TV_CASE), bevel=0.035, uv_scale=1.0, mat=m(2.0))
        # Subtle TV rabbit-ear / power LED detail
        push_cylinder(v, 3.38, 0.74, 0.88, 0.77, 0.010, 0.010, float(HUB_LAWN_LAMP), segments=6, mat=m(2.0), em=1.0)
    else:
        col_box(1.95, 0.0, 0.10, 3.85, 0.68, 0.86, float(HUB_WOOD), real_mat=1.0)
        _push_box(v, 2.38, 0.68, 0.28, 3.42, 0.81, 0.88, float(HUB_TV_CASE), uv_scale=1.0, kind=m(2.0))
        _push_box(v, 2.34, 0.81, 0.18, 3.46, 1.54, 0.82, float(HUB_TV_CASE), uv_scale=1.0, kind=m(2.0))

    # Glowing CRT Screen Quad
    _push_quad(v, (2.44, 0.89, 0.83), (3.36, 0.89, 0.83), (3.36, 1.46, 0.83), (2.44, 1.46, 0.83),
               (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(HUB_TV_SCREEN), m(2.0), em=2.0)

    # Stacked cassettes beside TV on right of console (blood-splattered Nacht tape prominently on top!)
    _push_box(v, 3.50, 0.68, 0.38, 3.80, 0.75, 0.68, float(HUB_TAPE_BR), uv_rect=(0, 0, 1, 1), kind=m(1.0))
    _push_box(v, 3.52, 0.75, 0.40, 3.80, 0.82, 0.68, float(HUB_TAPE_FR), uv_rect=(0, 0, 1, 1), kind=m(1.0))
    _push_box(v, 3.50, 0.82, 0.38, 3.78, 0.89, 0.66, float(HUB_TAPE_HS), uv_rect=(0, 0, 1, 1), kind=m(1.0))
    _push_box(v, 3.51, 0.89, 0.39, 3.79, 0.96, 0.67, float(HUB_TAPE_CV), uv_rect=(0, 0, 1, 1), kind=m(1.0))
    _push_box(v, 3.50, 0.96, 0.38, 3.78, 1.03, 0.66, float(HUB_TAPE_ND), uv_rect=(0, 0, 1, 1), kind=m(1.0))

    # 3. Style-Specific VHS Collection Layout!
    if style == "box":
        # v4 Layout: Coffee table directly in front of couch with open cardboard VHS Box
        if detailed:
            push_sculpted_table(v, 2.14, 0.0, 1.48, 3.66, 0.42, 1.98, float(HUB_WOOD), float(HUB_WOOD), mat=m(1.0))
            colliders.append((2.14, 1.48, 3.66, 1.98))
        else:
            col_box(2.14, 0.34, 1.48, 3.66, 0.42, 1.98, float(HUB_WOOD), real_mat=1.0)
            for lx in (2.20, 3.52):
                for lz in (1.54, 1.84):
                    _push_box(v, lx, 0.0, lz, lx + 0.08, 0.34, lz + 0.08, float(HUB_WOOD), kind=m(1.0))
        # Open Cardboard Box Walls (X: 2.30..3.50, Z: 1.58..1.88, Y: 0.42..0.60)
        _push_box(v, 2.30, 0.42, 1.58, 3.50, 0.60, 1.62, float(HUB_VHS_BOX), uv_scale=1.2, kind=m(0.0))
        _push_box(v, 2.30, 0.42, 1.84, 3.50, 0.56, 1.88, float(HUB_VHS_BOX), uv_scale=1.2, kind=m(0.0))
        _push_quad(v, (2.34, 0.42, 1.89), (3.46, 0.42, 1.89), (3.46, 0.56, 1.89), (2.34, 0.56, 1.89),
                   (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(HUB_VHS_BOX), m(0.0))
        _push_box(v, 2.30, 0.42, 1.58, 2.34, 0.60, 1.88, float(HUB_VHS_BOX), uv_scale=1.2, kind=m(0.0))
        _push_box(v, 3.46, 0.42, 1.58, 3.50, 0.60, 1.88, float(HUB_VHS_BOX), uv_scale=1.2, kind=m(0.0))
    else:
        # Classic Menu (v3) & Realism (HD): Unobstructed floor/rug in front of couch; open VHS Box tucked beside TV stand!
        bx0, bz0, bx1, bz1 = 1.24, 0.24, 1.84, 0.74
        col_box(bx0, 0.0, bz0, bx1, 0.24, bz1, float(HUB_VHS_BOX), float(HUB_VHS_BOX), uv_s=1.0, real_mat=0.0)
        _push_quad(v, (bx0 + 0.04, 0.04, bz1 + 0.008), (bx1 - 0.04, 0.04, bz1 + 0.008),
                   (bx1 - 0.04, 0.22, bz1 + 0.008), (bx0 + 0.04, 0.22, bz1 + 0.008),
                   (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(HUB_VHS_BOX), m(0.0))
        # Upright 5 VHS tapes standing neatly inside the side box (including the blood-stained Nacht tape!)
        for idx, (_, _, _, _, _, tex_id) in enumerate(TAPE_CATALOG):
            tx0 = bx0 + 0.05 + idx * 0.104
            _push_box(v, tx0, 0.20, bz0 + 0.08, tx0 + 0.086, 0.44, bz0 + 0.22, float(tex_id), float(HUB_TV_CASE), uv_rect=(0, 0, 1, 1), kind=m(1.0))

        # Realism Hub extra modern decor: upright front-facing display of the blood-stained Nacht tape on left of TV + potted plant!
        if is_real:
            # Blood-splattered Nacht VHS standing slightly angled/featured on left edge of TV console
            _push_box(v, 2.02, 0.68, 0.44, 2.22, 0.96, 0.50, float(HUB_TAPE_ND), float(HUB_TV_CASE), uv_rect=(0, 0, 1, 1), kind=m(1.0))
            if detailed:
                # Modern terracotta potted houseplant in the sunlit-dusk northeast corner!
                push_potted_plant(v, 5.18, 0.0, 0.68, float(HUB_WOOD), float(HUB_LAWN_LAMP), scale=1.22, mat=m(0.0))
                colliders.append((4.95, 0.45, 5.42, 0.92))
            else:
                col_box(5.02, 0.0, 0.52, 5.36, 0.42, 0.86, float(HUB_WOOD), real_mat=1.0)
                _push_box(v, 4.96, 0.42, 0.46, 5.42, 1.02, 0.92, float(HUB_LAWN_LAMP), uv_rect=(0, 0, 1, 0.42), kind=m(0.0))

    # 4. Comfy Couch facing CRT TV
    if detailed:
        push_sculpted_couch(v, 2.12, 0.0, 2.48, 3.68, 3.26, float(HUB_COUCH), float(HUB_WOOD), mat=m(0.0))
        colliders.append((2.12, 2.48, 3.68, 3.26))
    else:
        col_box(2.18, 0.0, 2.48, 3.62, 0.46, 3.22, float(HUB_COUCH), real_mat=0.0)
        _push_box(v, 2.18, 0.46, 3.04, 3.62, 1.04, 3.26, float(HUB_COUCH), kind=m(0.0))
        _push_box(v, 2.14, 0.46, 2.48, 2.36, 0.74, 3.22, float(HUB_COUCH), kind=m(0.0))
        _push_box(v, 3.44, 0.46, 2.48, 3.66, 0.74, 3.22, float(HUB_COUCH), kind=m(0.0))

    # 5. Bed, Study Desk, Warm Lamp, Retro PC, Dresser, Door & Wall Posters
    col_box(0.08, 0.0, 2.75, 1.52, 0.56, 4.88, float(HUB_WOOD), float(HUB_QUILT), uv_s=0.9, real_mat=0.0)
    if detailed:
        push_ellipsoid(v, 0.46, 0.64, 4.56, 0.32, 0.11, 0.22, float(HUB_CEIL), rings=5, sectors=10, mat=m(0.0))
        push_ellipsoid(v, 1.12, 0.64, 4.56, 0.32, 0.11, 0.22, float(HUB_CEIL), rings=5, sectors=10, mat=m(0.0))
        push_bevel_box(v, 0.06, 0.56, 4.82, 1.54, 1.18, 4.94, float(HUB_WOOD), bevel=0.025, mat=m(1.0))
        # Study desk with sculpted top & turned legs
        push_sculpted_table(v, 0.08, 0.0, 0.95, 0.98, 0.76, 2.30, float(HUB_WOOD), float(HUB_WOOD), mat=m(1.0))
        colliders.append((0.08, 0.95, 0.98, 2.30))
        # Lathed warm glowing bedside desk lamp!
        push_lathed_lamp(v, 0.52, 0.76, 2.02, float(HUB_WOOD), float(HUB_LAWN_LAMP), scale=1.18, base_mat=m(2.0), shade_mat=m(0.0))
        # Beveled 90s desktop monitor
        push_bevel_box(v, 0.18, 0.76, 1.12, 0.68, 1.20, 1.62, float(HUB_CEIL), bevel=0.028, mat=m(2.0))
    else:
        _push_box(v, 0.14, 0.56, 4.32, 1.44, 0.72, 4.82, float(HUB_CEIL), kind=m(0.0))
        _push_box(v, 0.06, 0.56, 4.82, 1.54, 1.18, 4.94, float(HUB_WOOD), kind=m(1.0))
        col_box(0.08, 0.0, 0.95, 0.98, 0.76, 2.30, float(HUB_WOOD), real_mat=1.0)
        _push_box(v, 0.46, 0.76, 1.96, 0.58, 1.04, 2.08, float(HUB_WOOD), kind=m(2.0))
        _push_box(v, 0.36, 1.04, 1.86, 0.68, 1.32, 2.18, float(HUB_LAWN_LAMP), float(HUB_LAWN_LAMP), uv_rect=(0.0, 0.55, 1.0, 0.98), kind=m(0.0), em=1.0)
        _push_box(v, 0.18, 0.76, 1.12, 0.68, 1.20, 1.62, float(HUB_CEIL), kind=m(2.0))

    _push_quad(v, (0.69, 0.84, 1.56), (0.69, 0.84, 1.18), (0.69, 1.14, 1.18), (0.69, 1.14, 1.56),
               (1, 0, 0), (0, 0), (1, 0), (1, 1), (0, 1), float(HUB_TV_CASE), m(2.0))
    _push_quad(v, (5.18, 0.0, ROOM_D - 0.03), (4.15, 0.0, ROOM_D - 0.03),
               (4.15, 2.22, ROOM_D - 0.03), (5.18, 2.22, ROOM_D - 0.03),
               (0, 0, -1), (0, 0), (1, 0), (1, 1), (0, 1), float(HUB_WOOD), m(1.0))
    col_box(1.95, 0.0, 4.35, 3.55, 0.92, 4.94, float(HUB_WOOD), real_mat=1.0)

    # Framed wall posters on North Wall
    if is_real:
        _push_box(v, 0.51, 1.21, 0.005, 1.39, 2.26, 0.025, float(HUB_TV_CASE), kind=m(2.0))
        _push_box(v, 4.31, 1.18, 0.005, 5.22, 2.24, 0.025, float(HUB_TV_CASE), kind=m(2.0))
    _push_quad(v, (0.55, 1.25, 0.032), (1.35, 1.25, 0.032), (1.35, 2.22, 0.032), (0.55, 2.22, 0.032),
               (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(HUB_POSTER_1), m(0.0))
    _push_quad(v, (4.35, 1.22, 0.032), (5.18, 1.22, 0.032), (5.18, 2.20, 0.032), (4.35, 2.20, 0.032),
               (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(HUB_POSTER_2), m(0.0))

    # 6. Outdoor 3D Dusk Suburban Neighborhood Diorama (Outside East Window)
    sky_y0, sky_y1 = -3.0, 26.0
    sky_pts = [(6.0, -34.0), (46.0, -34.0), (54.0, 2.5), (46.0, 38.0), (6.0, 38.0)]
    for i in range(len(sky_pts) - 1):
        ax, az = sky_pts[i]
        bx, bz = sky_pts[i + 1]
        _push_quad(v, (ax, sky_y0, az), (bx, sky_y0, bz), (bx, sky_y1, bz), (ax, sky_y1, az),
                   (-1, 0, 0), (0, 0), (1, 0), (1, 1), (0, 1), float(HUB_SKY_DUSK), ext, em=1.0)
    _push_quad(v, (6.0, sky_y1, -34.0), (54.0, sky_y1, -34.0), (54.0, sky_y1, 38.0), (6.0, sky_y1, 38.0),
               (0, -1, 0), (0, 0.92), (1, 0.92), (1, 0.98), (0, 0.98), float(HUB_SKY_DUSK), ext, em=1.0)
    ground_y = -2.4
    _push_quad(v, (5.8, ground_y, -34.0), (52.0, ground_y, -34.0), (52.0, ground_y, 38.0), (5.8, ground_y, 38.0),
               (0, 1, 0), (0, 0), (1, 0), (1, 0.45), (0, 0.45), float(HUB_LAWN_LAMP), ext)
    _push_quad(v, (14.0, ground_y + 0.04, -34.0), (21.5, ground_y + 0.04, -34.0),
               (21.5, ground_y + 0.04, 38.0), (14.0, ground_y + 0.04, 38.0),
               (0, 1, 0), (0, 0), (0, 1), (1, 1), (1, 0), float(HUB_ROOF_ROAD), ext)

    for hx, hz, hw, hd, hh in [
        (25.0, -18.0, 9.0, 9.5, 5.6),
        (24.5, -6.5, 9.5, 8.8, 5.8),
        (25.2, 4.8, 9.2, 9.4, 5.5),
        (24.8, 16.5, 9.4, 9.0, 6.0),
        (26.0, 27.5, 8.8, 8.5, 5.4),
    ]:
        _push_box(v, hx, ground_y, hz, hx + hw, ground_y + hh, hz + hd, float(HUB_NEIGHBOR_WALL), float(HUB_ROOF_ROAD), uv_rect=(0, 0, 1, 1), kind=ext)
        for wf in (0.16, 0.62):
            _push_quad(v, (hx - 0.04, ground_y + hh * 0.42, hz + hd * wf), (hx - 0.04, ground_y + hh * 0.42, hz + hd * (wf + 0.20)),
                       (hx - 0.04, ground_y + hh * 0.72, hz + hd * (wf + 0.20)), (hx - 0.04, ground_y + hh * 0.72, hz + hd * wf),
                       (-1, 0, 0), (0.1, 0.62), (0.9, 0.62), (0.9, 0.92), (0.1, 0.92), float(HUB_LAWN_LAMP), ext, em=1.0)
        ry, ridge_y, rx_mid = ground_y + hh, ground_y + hh + 2.4, hx + hw * 0.5
        _push_quad(v, (hx - 0.4, ry, hz - 0.3), (hx - 0.4, ry, hz + hd + 0.3), (rx_mid, ridge_y, hz + hd + 0.3), (rx_mid, ridge_y, hz - 0.3), (-0.5, 0.85, 0), (0, 0), (2, 0), (2, 1), (0, 1), float(HUB_ROOF_ROAD), ext)
        _push_quad(v, (rx_mid, ridge_y, hz - 0.3), (rx_mid, ridge_y, hz + hd + 0.3), (hx + hw + 0.4, ry, hz + hd + 0.3), (hx + hw + 0.4, ry, hz - 0.3), (0.5, 0.85, 0), (0, 0), (2, 0), (2, 1), (0, 1), float(HUB_ROOF_ROAD), ext)

    # Parked sedan & streetlamps & suburban trees
    _push_box(v, 21.8, ground_y + 0.25, 1.2, 23.6, ground_y + 1.05, 5.0, float(HUB_COUCH), kind=ext)
    _push_box(v, 22.0, ground_y + 1.05, 2.0, 23.4, ground_y + 1.62, 4.1, float(HUB_TV_CASE), kind=ext)
    for pz in (-14.0, 0.5, 15.0):
        if detailed:
            push_cylinder(v, 22.14, ground_y, pz, ground_y + 7.2, 0.14, 0.10, float(HUB_WOOD), segments=8, mat=ext)
            push_tube(v, (22.14, ground_y + 7.0, pz), (20.45, ground_y + 7.0, pz), 0.08, 0.07, float(HUB_TV_CASE), segments=6, mat=ext)
            push_ellipsoid(v, 20.45, ground_y + 6.72, pz, 0.28, 0.18, 0.22, float(HUB_LAWN_LAMP), rings=4, sectors=8, mat=ext, em=1.0)
        else:
            _push_box(v, 22.0, ground_y, pz - 0.14, 22.28, ground_y + 7.2, pz + 0.14, float(HUB_WOOD), kind=ext)
            _push_box(v, 20.4, ground_y + 6.9, pz - 0.08, 22.2, ground_y + 7.12, pz + 0.08, float(HUB_TV_CASE), kind=ext)
            _push_box(v, 20.2, ground_y + 6.55, pz - 0.22, 20.7, ground_y + 6.92, pz + 0.22, float(HUB_LAWN_LAMP), float(HUB_LAWN_LAMP), uv_rect=(0.1, 0.6, 0.9, 0.95), kind=ext, em=1.0)

    for tx, tz, th in [(11.2, -5.5, 6.2), (11.8, 9.8, 6.8), (23.5, -10.0, 7.2), (24.0, 12.2, 6.4), (36.5, 1.5, 8.0)]:
        if detailed:
            push_cylinder(v, tx, ground_y, tz, ground_y + th * 0.46, 0.28, 0.18, float(HUB_WOOD), segments=8, mat=ext)
            push_ellipsoid(v, tx, ground_y + th * 0.68, tz, 1.85, th * 0.30, 1.85, float(HUB_LAWN_LAMP), rings=5, sectors=10, mat=ext)
        else:
            _push_box(v, tx - 0.28, ground_y, tz - 0.28, tx + 0.28, ground_y + th * 0.45, tz + 0.28, float(HUB_WOOD), kind=ext)
            _push_box(v, tx - 1.7, ground_y + th * 0.42, tz - 1.7, tx + 1.7, ground_y + th, tz + 1.7, float(HUB_LAWN_LAMP), float(HUB_LAWN_LAMP), uv_rect=(0, 0, 1, 0.42), kind=ext)

    return Mesh(np.array(v, dtype=np.float32)), colliders


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _project_to_overlay(world_pt: np.ndarray, view: np.ndarray, proj: np.ndarray, ov_w: int, ov_h: int) -> tuple[int, int] | None:
    p4 = np.array([float(world_pt[0]), float(world_pt[1]), float(world_pt[2]), 1.0], dtype=np.float32)
    clip = proj @ (view @ p4)
    if clip[3] <= 0.05:
        return None
    ndc_x = float(clip[0] / clip[3])
    ndc_y = float(clip[1] / clip[3])
    sx = int((ndc_x * 0.5 + 0.5) * ov_w)
    sy = int((1.0 - (ndc_y * 0.5 + 0.5)) * ov_h)
    return sx, sy


def _seated_camera_for_style(style: str) -> tuple[np.ndarray, np.ndarray]:
    if style == "box":
        return SEAT_POS_BOX, SEAT_LOOK_BOX
    if style == "realism":
        return SEAT_POS_REAL, SEAT_LOOK_REAL
    return SEAT_POS_MENU, SEAT_LOOK_MENU


class _HubProgramHandles:
    """Cached uniform locations for either the Retro PS1/VHS Hub shader or Realism HD Hub shader."""

    def __init__(self, program: int):
        self.program = program
        glUseProgram(program)
        glUniform1i(glGetUniformLocation(program, "uTexArray"), 0)
        self.u_model = glGetUniformLocation(program, "uModel")
        self.u_view = glGetUniformLocation(program, "uView")
        self.u_proj = glGetUniformLocation(program, "uProj")
        self.u_snap = glGetUniformLocation(program, "uVertexSnap")
        self.u_snap_res = glGetUniformLocation(program, "uSnapRes")
        self.u_jitter = glGetUniformLocation(program, "uJitterAmt")
        self.u_time = glGetUniformLocation(program, "uTime")
        self.u_cam = glGetUniformLocation(program, "uCamPos")
        self.u_fog_col = glGetUniformLocation(program, "uFogColor")
        self.u_fog_den = glGetUniformLocation(program, "uFogDensity")
        self.u_tv_pos = glGetUniformLocation(program, "uTvPos")
        self.u_tv_col = glGetUniformLocation(program, "uTvColor")
        self.u_lamp_pos = glGetUniformLocation(program, "uLampPos")
        self.u_sun_dir = glGetUniformLocation(program, "uSunDir")
        self.u_dither = glGetUniformLocation(program, "uDitherLevels")
        glUniform1f(self.u_jitter, 0.0)
        glUniform3f(self.u_tv_pos, 2.90, 1.15, 0.92)
        glUniform3f(self.u_lamp_pos, 0.52, 1.24, 2.02)
        glUniform3f(self.u_sun_dir, 0.88, 0.24, -0.18)
        glUseProgram(0)


def run_hub_launcher(
    display: DisplayManager,
    post: PostProcessor,
    settings: AppSettings,
    audio: SoundBank,
    start_seated: bool = False,
    house_mode: str = "escape",
    cv_hero: str = "knight",
    nacht_mode: str = "classic",
) -> tuple[str, str, str, str]:
    """Run the 3D Dusk Bedroom Hub supporting Classic Menu, VHS Box, and Realism (HD) styles."""
    settings.apply_game_default_filter(1)
    pygame.display.set_caption("VHS ARCHIVE")

    retro_tex_array = create_texture_array(build_hub_textures(), smooth=False)
    retro_prog = _HubProgramHandles(compile_shader_program(WORLD_VERT_SRC, HUB_FRAG_SRC))

    # Realism HD resources compiled & uploaded lazily on first selection of Realism Hub (keeps startup instant)
    realism_tex_array: int | None = None
    realism_prog: _HubProgramHandles | None = None

    def ensure_realism_resources() -> None:
        nonlocal realism_tex_array, realism_prog
        if realism_tex_array is None:
            realism_tex_array = create_texture_array(build_realism_hub_textures(), smooth=True)
        if realism_prog is None:
            realism_prog = _HubProgramHandles(compile_shader_program(WORLD_VERT_SRC, HUB_REALISM_FRAG_SRC))

    built_style = settings.hub_style
    built_detailed = settings.detailed_models
    if built_style == "realism":
        ensure_realism_resources()

    world_mesh, colliders = build_hub_world(style=built_style, detailed=built_detailed)
    cassette_meshes = build_vhs_cassette_meshes(mat_kind=0.0)

    def rebuild_hub_scene() -> None:
        nonlocal world_mesh, colliders, built_style, built_detailed
        if settings.hub_style == "realism":
            ensure_realism_resources()
        world_mesh.delete()
        world_mesh, colliders = build_hub_world(style=settings.hub_style, detailed=settings.detailed_models)
        built_style = settings.hub_style
        built_detailed = settings.detailed_models

    ident = identity_matrix()
    audio.stop_all()
    audio.start_loop("hub_dusk", volume=1.0, muted=settings.muted)

    fonts = {
        "lg": pygame.font.SysFont("consolas", 15, bold=True),
        "md": pygame.font.SysFont("consolas", 12, bold=True),
        "sm": pygame.font.SysFont("consolas", 10, bold=False),
        "rl_lg": pygame.font.SysFont("segoeui", 15, bold=True),
        "rl_md": pygame.font.SysFont("segoeui", 12, bold=True),
        "rl_sm": pygame.font.SysFont("segoeui", 10, bold=False),
    }

    settings_menu = PauseMenu(
        "BEDROOM",
        [
            ("WASD / MOUSE", "Walk Around Room"),
            ("E / CLICK", "Interact / Sit / Select"),
            ("ARROWS / 1-5", "Browse Tapes"),
            ("ENTER / CLICK", "Play Selected Tape"),
            ("T", "Toggle Tape Option"),
            ("TAB / RMB", "Stand Up From Couch"),
            ("F11 / ALT+ENT", "Fullscreen / Windowed"),
            ("M", "Mute Audio"),
            ("ESC", "Open / Close Settings"),
        ],
        hub_mode=True,
        dev_controls=[
            ("H / G", "Cycle Hub Style / Models"),
            ("V / P", "Cycle Filter / Resolution"),
        ],
    )

    hub_state = "seated" if start_seated else "roam"
    px, pz = 2.95, 3.88
    yaw, pitch = -1.28, -0.04
    bob_phase = step_accum = 0.0
    sit_t = 0.0
    sit_from_pos = np.array([px, STAND_EYE, pz], dtype=np.float32)
    sit_from_dir = np.array([math.cos(yaw), 0.0, math.sin(yaw)], dtype=np.float32)
    stand_t = 0.0
    stand_from_pos = SEAT_POS_MENU.copy()
    stand_from_dir = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    sleep_t = 0.0
    sleep_from_pos = np.array([px, STAND_EYE, pz], dtype=np.float32)
    sleep_from_dir = np.array([math.cos(yaw), 0.0, math.sin(yaw)], dtype=np.float32)
    last_cam_pos = np.array([px, STAND_EYE, pz], dtype=np.float32)
    last_look_dir = np.array([math.cos(yaw), 0.0, math.sin(yaw)], dtype=np.float32)
    selected_tape = 0
    tape_lift = [0.0] * len(TAPE_CATALOG)
    cur_house_mode = house_mode
    cur_cv_hero = cv_hero
    cur_nacht_mode = nacht_mode
    zoom_t = 0.0
    launch_target = ""
    glitch_burst = 0.35 if start_seated else 0.18
    flavor_msg = ""
    flavor_timer = 0.0
    cur_tv_col = np.array(TAPE_CATALOG[0][3], dtype=np.float32)

    if hub_state == "roam":
        pygame.mouse.set_visible(False)
        pygame.event.set_grab(True)
        pygame.mouse.get_rel()
    else:
        pygame.event.set_grab(False)
        pygame.mouse.set_visible(True)

    ov_w, ov_h = post.overlay.w, post.overlay.h
    # Top-right persistent quick pills (Bedroom Style, Assets Detail, Settings)
    btn_settings = pygame.Rect(ov_w - 108, 14, 92, 21)
    btn_assets = pygame.Rect(ov_w - 224, 14, 110, 21)
    btn_hub = pygame.Rect(ov_w - 360, 14, 130, 21)

    # Box-style bottom action pills
    btn_play_box = pygame.Rect(ov_w - 134, ov_h - 38, 108, 24)
    btn_mode_box = pygame.Rect(ov_w - 294, ov_h - 38, 154, 24)

    # Classic Menu (right-docked clean retro list) & Realism HD (sleek modern translucent right side panel)
    side_x = ov_w - 258
    side_w = 242
    side_card_rects = [pygame.Rect(side_x, 54 + i * 48, side_w, 42) for i in range(len(TAPE_CATALOG))]
    btn_mode_side = pygame.Rect(side_x, 300, side_w, 22)
    btn_play_side = pygame.Rect(side_x, 326, side_w, 24)

    tape_box_rects: list[pygame.Rect] = [pygame.Rect(0, 0, 1, 1) for _ in TAPE_CATALOG]

    def can_walk(x: float, z: float, r: float = 0.32) -> bool:
        if x < r + 0.08 or x > ROOM_W - r - 0.08 or z < r + 0.08 or z > ROOM_D - r - 0.08:
            return False
        for x0, z0, x1, z1 in colliders:
            if (x + r > x0) and (x - r < x1) and (z + r > z0) and (z - r < z1):
                return False
        return True

    def start_sit(cam_p: np.ndarray, cam_d: np.ndarray) -> None:
        nonlocal hub_state, sit_t, sit_from_pos, sit_from_dir
        hub_state = "sitting"
        sit_t = 0.0
        sit_from_pos = cam_p.copy()
        sit_from_dir = cam_d.copy()
        audio.play_oneshot("step_carpet", 0.55, settings.muted)

    def start_stand(cam_p: np.ndarray, cam_d: np.ndarray) -> None:
        nonlocal hub_state, stand_t, stand_from_pos, stand_from_dir
        hub_state = "standing"
        stand_t = 0.0
        stand_from_pos = cam_p.copy()
        stand_from_dir = cam_d.copy()
        pygame.mouse.set_visible(False)
        pygame.event.set_grab(True)
        pygame.mouse.get_rel()
        audio.play_oneshot("step_carpet", 0.50, settings.muted)

    def start_sleep(cam_p: np.ndarray, cam_d: np.ndarray) -> None:
        nonlocal hub_state, sleep_t, sleep_from_pos, sleep_from_dir, flavor_msg, flavor_timer
        hub_state = "sleeping"
        sleep_t = 0.0
        sleep_from_pos = cam_p.copy()
        sleep_from_dir = cam_d.copy()
        flavor_msg = "I'm exhausted... time to get some sleep."
        flavor_timer = 3.0
        pygame.mouse.set_visible(False)
        audio.play_oneshot("step_carpet", 0.48, settings.muted)

    def start_zoom(tape_idx: int) -> None:
        nonlocal hub_state, zoom_t, launch_target, selected_tape, glitch_burst
        if hub_state == "zooming":
            return
        selected_tape = tape_idx
        launch_target = TAPE_CATALOG[tape_idx][0]
        hub_state = "zooming"
        zoom_t = 0.0
        glitch_burst = 0.38
        pygame.mouse.set_visible(False)
        audio.play_oneshot("tape_insert", 0.68, settings.muted)

    def toggle_tape_option() -> bool:
        nonlocal cur_house_mode, cur_cv_hero, cur_nacht_mode
        if selected_tape == 2:
            cur_house_mode = "timed" if cur_house_mode == "escape" else "escape"
            audio.play_oneshot("menu_select", 0.70, settings.muted)
            return True
        if selected_tape == 3:
            cur_cv_hero = "duelist" if cur_cv_hero == "knight" else "knight"
            audio.play_oneshot("menu_select", 0.70, settings.muted)
            return True
        if selected_tape == 4:
            cur_nacht_mode = "rampage" if cur_nacht_mode == "classic" else "classic"
            audio.play_oneshot("menu_select", 0.70, settings.muted)
            return True
        return False

    def current_toggle_label() -> str:
        if selected_tape == 2:
            return f"[T] MODE: {'ESCAPE' if cur_house_mode == 'escape' else 'SURVIVE (3:00)'}"
        if selected_tape == 3:
            return f"[T] HERO: {'CRUSADER' if cur_cv_hero == 'knight' else 'DUELIST'}"
        if selected_tape == 4:
            return f"[T] MODE: {'CLASSIC' if cur_nacht_mode == 'classic' else 'RAMPAGE'}"
        return ""

    clock = pygame.time.Clock()
    start_ms = pygame.time.get_ticks()

    try:
        while True:
            dt = min(clock.tick(60) / 1000.0, 0.05)
            elapsed = (pygame.time.get_ticks() - start_ms) / 1000.0
            glitch_burst = max(0.0, glitch_burst - dt * 1.9)
            flavor_timer = max(0.0, flavor_timer - dt)
            win_w, win_h = display.size

            if built_style != settings.hub_style or built_detailed != settings.detailed_models:
                rebuild_hub_scene()

            is_realism = (settings.hub_style == "realism")
            is_box = (settings.hub_style == "box")
            active_cards = tape_box_rects if is_box else side_card_rects
            active_play_btn = btn_play_box if is_box else btn_play_side
            active_mode_btn = btn_mode_box if is_box else btn_mode_side

            if settings_menu.active:
                for event in pygame.event.get():
                    act = settings_menu.handle_event(event, display, settings, audio, (ov_w, ov_h))
                    if act == "resume":
                        settings_menu.close(grab_mouse=(hub_state == "roam"))
                    elif act == "dev_changed":
                        # VHS Box & Geometric models stay strictly exclusive to Dev Mode (defaults: Classic/Realism + Detailed)
                        if not settings.dev_mode:
                            if settings.hub_style == "box":
                                settings.hub_style = "menu"
                            settings.detailed_models = True
                            rebuild_hub_scene()
                    elif act in ("hub_changed", "assets_changed"):
                        rebuild_hub_scene()
                    elif act == "quit":
                        return "quit", cur_house_mode, cur_cv_hero, cur_nacht_mode
                audio.duck_all_loops(0.25, settings.muted)
                post.overlay.clear()
                settings_menu.draw(post.overlay.surface, display, settings, debug_fly=False)
                post.present(
                    win_w, win_h, elapsed, settings,
                    static_intensity=0.0,
                    glitch_burst=0.0,
                    overlay_only=False,
                    realism_bypass=is_realism,
                )
                pygame.display.flip()
                continue

            mx_w, my_w = pygame.mouse.get_pos()
            mx = int(mx_w * (ov_w / max(win_w, 1)))
            my = int(my_w * (ov_h / max(win_h, 1)))
            interact_pressed = False

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return "quit", cur_house_mode, cur_cv_hero, cur_nacht_mode
                elif event.type == pygame.VIDEORESIZE:
                    display.handle_resize(event.w, event.h)
                elif is_fullscreen_shortcut(event):
                    display.toggle_fullscreen()
                    pygame.mouse.get_rel()
                elif event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_o) and hub_state in ("roam", "seated"):
                    settings_menu.open()
                elif settings.dev_mode and event.type == pygame.KEYDOWN and event.key == pygame.K_h and hub_state in ("roam", "seated"):
                    settings.cycle_hub_style()
                    rebuild_hub_scene()
                    audio.play_oneshot("menu_select", 0.70, settings.muted)
                    flavor_msg = f"Hub Style: {settings.hub_style_name()}"
                    flavor_timer = 2.2
                elif settings.dev_mode and event.type == pygame.KEYDOWN and event.key == pygame.K_g and hub_state in ("roam", "seated"):
                    settings.toggle_detailed_models()
                    rebuild_hub_scene()
                    audio.play_oneshot("menu_select", 0.70, settings.muted)
                    flavor_msg = f"Models: {settings.model_style_name()}"
                    flavor_timer = 2.2
                elif hub_state == "roam":
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_e:
                            interact_pressed = True
                        elif event.key == pygame.K_m:
                            settings.muted = not settings.muted
                        elif settings.dev_mode and event.key == pygame.K_v:
                            settings.cycle_filter()
                            glitch_burst = 0.25
                        elif settings.dev_mode and event.key == pygame.K_p:
                            settings.cycle_resolution()
                    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        interact_pressed = True
                elif hub_state == "seated":
                    if event.type == pygame.MOUSEMOTION:
                        for i, r in enumerate(active_cards):
                            if r.collidepoint(mx, my) and selected_tape != i:
                                selected_tape = i
                                audio.play_oneshot("menu_move", 0.55, settings.muted)
                    elif event.type == pygame.MOUSEBUTTONDOWN:
                        if event.button == 3:
                            start_stand(last_cam_pos, last_look_dir)
                        elif event.button == 1:
                            if btn_settings.collidepoint(mx, my):
                                settings_menu.open()
                            elif settings.dev_mode and btn_hub.collidepoint(mx, my):
                                settings.cycle_hub_style()
                                rebuild_hub_scene()
                                audio.play_oneshot("menu_select", 0.70, settings.muted)
                            elif settings.dev_mode and btn_assets.collidepoint(mx, my):
                                settings.toggle_detailed_models()
                                rebuild_hub_scene()
                                audio.play_oneshot("menu_select", 0.70, settings.muted)
                            elif active_play_btn.collidepoint(mx, my):
                                start_zoom(selected_tape)
                            elif active_mode_btn.collidepoint(mx, my) and selected_tape in (2, 3, 4):
                                toggle_tape_option()
                            else:
                                for i, r in enumerate(active_cards):
                                    if r.collidepoint(mx, my):
                                        if selected_tape == i:
                                            start_zoom(i)
                                        else:
                                            selected_tape = i
                                            audio.play_oneshot("menu_move", 0.55, settings.muted)
                                        break
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_TAB:
                            start_stand(last_cam_pos, last_look_dir)
                        elif event.key in (pygame.K_LEFT, pygame.K_a, pygame.K_UP, pygame.K_w):
                            selected_tape = (selected_tape - 1) % len(TAPE_CATALOG)
                            audio.play_oneshot("menu_move", 0.55, settings.muted)
                        elif event.key in (pygame.K_RIGHT, pygame.K_d, pygame.K_DOWN, pygame.K_s):
                            selected_tape = (selected_tape + 1) % len(TAPE_CATALOG)
                            audio.play_oneshot("menu_move", 0.55, settings.muted)
                        elif event.key == pygame.K_t:
                            toggle_tape_option()
                        elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                            start_zoom(selected_tape)
                        elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5):
                            idx = event.key - pygame.K_1
                            selected_tape = idx
                            start_zoom(idx)
                        elif event.key == pygame.K_m:
                            settings.muted = not settings.muted
                        elif settings.dev_mode and event.key == pygame.K_v:
                            settings.cycle_filter()
                            glitch_burst = 0.25
                        elif settings.dev_mode and event.key == pygame.K_p:
                            settings.cycle_resolution()

            # Re-evaluate style booleans in case [H] was just pressed during event handling
            is_realism = (settings.hub_style == "realism")
            is_box = (settings.hub_style == "box")
            seat_pos, seat_look = _seated_camera_for_style(settings.hub_style)

            if hub_state != "sleeping":
                audio.set_loop_volume("hub_dusk", 1.0, settings.muted)

            # Smoothly animate the chosen 3D VHS cassette lifting out of the coffee-table box (style="box")
            for i in range(len(TAPE_CATALOG)):
                target_l = 1.0 if (is_box and hub_state in ("seated", "zooming") and selected_tape == i) else 0.0
                tape_lift[i] += (target_l - tape_lift[i]) * min(1.0, dt * 11.0)

            fov_deg = 64.0 if is_realism else 68.0
            prompt_text = ""
            extra_static = 0.0

            if hub_state == "roam":
                dx, dy = pygame.mouse.get_rel()
                yaw += dx * 0.0022
                pitch = max(-1.25, min(1.25, pitch - dy * 0.0022))
                keys = pygame.key.get_pressed()
                fx, fz = math.cos(yaw), math.sin(yaw)
                rx, rz = -math.sin(yaw), math.cos(yaw)
                mxi = mzi = 0.0
                if keys[pygame.K_w]:
                    mxi += fx; mzi += fz
                if keys[pygame.K_s]:
                    mxi -= fx; mzi -= fz
                if keys[pygame.K_d]:
                    mxi += rx; mzi += rz
                if keys[pygame.K_a]:
                    mxi -= rx; mzi -= rz
                ml = math.hypot(mxi, mzi)
                if ml > 0.0:
                    sp = 2.55 * dt
                    vx, vz = (mxi / ml) * sp, (mzi / ml) * sp
                    moved = False
                    if can_walk(px + vx, pz):
                        px += vx; moved = True
                    if can_walk(px, pz + vz):
                        pz += vz; moved = True
                    if moved:
                        bob_phase += dt * 7.2
                        step_accum += dt * 1.65
                        if step_accum >= 1.0:
                            step_accum -= 1.0
                            audio.play_oneshot("step_carpet", 0.42, settings.muted)
                cam_pos = np.array([px, STAND_EYE + math.sin(bob_phase) * (0.032 if ml > 0 else 0.0), pz], dtype=np.float32)
                look_dir = np.array([math.cos(pitch) * math.cos(yaw), math.sin(pitch), math.cos(pitch) * math.sin(yaw)], dtype=np.float32)

                def aiming_at(pt: np.ndarray, max_d: float, min_dot: float = 0.68) -> bool:
                    to = pt - cam_pos
                    d = float(np.linalg.norm(to))
                    return d < max_d and float(np.dot(look_dir, to / max(d, 1e-5))) > min_dot

                if aiming_at(POSTER_REALISM_PT, 3.0, min_dot=0.72):
                    prompt_text = "[E / CLICK] INSPECT POSTER"
                    if interact_pressed:
                        if settings.hub_style != "realism":
                            settings.hub_style = "realism"
                            flavor_msg = "Everything suddenly feels sharper... almost too real."
                        else:
                            settings.hub_style = "menu"
                            flavor_msg = "The room softens back into a warm, hazy memory."
                        rebuild_hub_scene()
                        is_realism = (settings.hub_style == "realism")
                        is_box = (settings.hub_style == "box")
                        seat_pos, seat_look = _seated_camera_for_style(settings.hub_style)
                        glitch_burst = 0.26
                        flavor_timer = 3.6
                        audio.play_oneshot("menu_select", 0.62, settings.muted)
                elif (
                    aiming_at(np.array([2.90, 0.55, 2.80], dtype=np.float32), 2.9)
                    or aiming_at(np.array([2.90, 0.58, 1.72], dtype=np.float32), 2.8)
                    or aiming_at(TV_CENTER, 3.1)
                ):
                    prompt_text = "[E / CLICK] SIT ON COUCH"
                    if interact_pressed:
                        start_sit(cam_pos, look_dir)
                elif aiming_at(BED_CENTER, 2.85, min_dot=0.66):
                    prompt_text = "[E / CLICK] SLEEP"
                    if interact_pressed:
                        start_sleep(cam_pos, look_dir)
                elif aiming_at(np.array([ROOM_W, 1.50, 2.50], dtype=np.float32), 3.1):
                    prompt_text = "[E / CLICK] LOOK OUTSIDE"
                    if interact_pressed:
                        flavor_msg = "Dusk is settling over the neighborhood. Streetlights just flicked on..."
                        flavor_timer = 3.8
                elif aiming_at(np.array([4.66, 1.20, ROOM_D], dtype=np.float32), 2.4):
                    prompt_text = "[E / CLICK] BEDROOM DOOR"
                    if interact_pressed:
                        flavor_msg = "It's been a long day... I don't feel like going back out there tonight."
                        flavor_timer = 3.8

            elif hub_state == "sitting":
                sit_t = min(1.0, sit_t + dt / 0.58)
                s = _smoothstep(sit_t)
                cam_pos = sit_from_pos * (1.0 - s) + seat_pos * s
                sdir = seat_look - seat_pos
                sdir /= np.linalg.norm(sdir)
                look_dir = sit_from_dir * (1.0 - s) + sdir * s
                look_dir /= np.linalg.norm(look_dir)
                if sit_t >= 1.0:
                    hub_state = "seated"
                    pygame.event.set_grab(False)
                    pygame.mouse.set_visible(True)

            elif hub_state == "standing":
                stand_t = min(1.0, stand_t + dt / 0.55)
                s = _smoothstep(stand_t)
                cam_pos = stand_from_pos * (1.0 - s) + STAND_TARGET_POS * s
                tdir = np.array([
                    math.cos(STAND_TARGET_PITCH) * math.cos(STAND_TARGET_YAW),
                    math.sin(STAND_TARGET_PITCH),
                    math.cos(STAND_TARGET_PITCH) * math.sin(STAND_TARGET_YAW),
                ], dtype=np.float32)
                look_dir = stand_from_dir * (1.0 - s) + tdir * s
                look_dir /= max(float(np.linalg.norm(look_dir)), 1e-5)
                if stand_t >= 1.0:
                    px, pz = float(STAND_TARGET_POS[0]), float(STAND_TARGET_POS[2])
                    yaw, pitch = STAND_TARGET_YAW, STAND_TARGET_PITCH
                    hub_state = "roam"
                    pygame.mouse.set_visible(False)
                    pygame.event.set_grab(True)
                    pygame.mouse.get_rel()

            elif hub_state == "sleeping":
                sleep_t = min(1.0, sleep_t + dt / 2.20)
                s = _smoothstep(min(1.0, sleep_t * 1.25))
                cam_pos = sleep_from_pos * (1.0 - s) + BED_LIE_POS * s
                bdir = BED_LIE_LOOK - BED_LIE_POS
                bdir /= max(float(np.linalg.norm(bdir)), 1e-5)
                look_dir = sleep_from_dir * (1.0 - s) + bdir * s
                look_dir /= max(float(np.linalg.norm(look_dir)), 1e-5)
                audio.set_loop_volume("hub_dusk", max(0.0, 1.0 - sleep_t * 1.15), settings.muted)
                if sleep_t >= 1.0:
                    return "quit", cur_house_mode, cur_cv_hero, cur_nacht_mode

            elif hub_state == "seated":
                sway = 0.004 if is_realism else 0.010
                cam_pos = seat_pos + np.array([math.sin(elapsed * 0.8) * sway, math.sin(elapsed * 1.3) * (sway * 0.7), 0.0], dtype=np.float32)
                look_dir = seat_look - cam_pos
                look_dir /= np.linalg.norm(look_dir)

            else:  # "zooming" into the glowing CRT screen!
                zoom_t = min(1.0, zoom_t + dt / 0.80)
                s = _smoothstep(zoom_t)
                cam_pos = seat_pos * (1.0 - s) + ZOOM_END_POS * s
                look_dir = TV_CENTER - cam_pos
                nrm = float(np.linalg.norm(look_dir))
                look_dir = look_dir / nrm if nrm > 1e-4 else np.array([0.0, 0.0, -1.0], dtype=np.float32)
                fov_deg = (64.0 if is_realism else 68.0) - s * 32.0
                if not is_realism or zoom_t > 0.35:
                    z_eff = zoom_t if not is_realism else (zoom_t - 0.35) / 0.65
                    extra_static = min(0.85, (z_eff ** 1.4) * 0.90)
                    glitch_burst = max(glitch_burst, z_eff * 0.70)
                if zoom_t >= 1.0:
                    return launch_target, cur_house_mode, cur_cv_hero, cur_nacht_mode

            last_cam_pos = cam_pos.copy()
            last_look_dir = look_dir.copy()

            # Canonical hover hue lights up the CRT screen and casts colored bounce into the bedroom!
            target_tv = np.array(TAPE_CATALOG[selected_tape][3], dtype=np.float32)
            cur_tv_col += (target_tv - cur_tv_col) * min(1.0, dt * 6.5)

            view = look_at_matrix(cam_pos, cam_pos + look_dir, np.array([0.0, 1.0, 0.0], dtype=np.float32))
            proj = perspective_matrix(fov_deg, win_w / max(float(win_h), 1.0), 0.06, 110.0)

            if is_box:
                for i, base_p in enumerate(TAPE_BASE_POS):
                    cur_p = base_p + np.array([0.0, tape_lift[i] * 0.16, 0.0], dtype=np.float32)
                    sp = _project_to_overlay(cur_p, view, proj, ov_w, ov_h)
                    if sp is not None:
                        tape_box_rects[i] = pygame.Rect(sp[0] - 28, sp[1] - 40, 56, 78)

            # 1. Render 3D Bedroom (Native Full-Res PBR in Realism Hub | Neo-PS1 Retro FBO in Menu/Box Hubs)
            if is_realism:
                post.begin_native_scene(win_w, win_h)
                active_prog = realism_prog
                active_tex = realism_tex_array
                fog_col = np.array([0.28, 0.22, 0.36], dtype=np.float32)
                snap_flag = 0.0
            else:
                post.begin_scene(settings, win_w, win_h)
                active_prog = retro_prog
                active_tex = retro_tex_array
                fog_col = np.array([0.34, 0.21, 0.34], dtype=np.float32)
                snap_flag = 1.0 if settings.vertex_snap else 0.0

            glClearColor(float(fog_col[0]), float(fog_col[1]), float(fog_col[2]), 1.0)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

            glUseProgram(active_prog.program)
            glUniformMatrix4fv(active_prog.u_proj, 1, GL_TRUE, proj)
            glUniformMatrix4fv(active_prog.u_view, 1, GL_TRUE, view)
            glUniform3fv(active_prog.u_cam, 1, cam_pos)
            glUniform1f(active_prog.u_time, elapsed)
            glUniform1f(active_prog.u_snap, snap_flag)
            glUniform2f(active_prog.u_snap_res, *settings.snap_res())
            glUniform3fv(active_prog.u_fog_col, 1, fog_col)
            glUniform1f(active_prog.u_fog_den, 0.015)
            glUniform3fv(active_prog.u_tv_col, 1, cur_tv_col)
            if active_prog.u_dither >= 0:
                glUniform1f(active_prog.u_dither, settings.dither_levels())
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D_ARRAY, active_tex)

            glUniformMatrix4fv(active_prog.u_model, 1, GL_TRUE, ident)
            world_mesh.draw()

            # Draw animated physical 3D VHS cassettes rising out of the coffee-table box in 'box' style
            if is_box:
                for i, cm in enumerate(cassette_meshes):
                    bp = TAPE_BASE_POS[i]
                    lift = tape_lift[i]
                    hover_bob = math.sin(elapsed * 3.5) * 0.010 * lift
                    pos_t = (float(bp[0]), float(bp[1]) + lift * 0.17 + hover_bob, float(bp[2]) + lift * 0.06)
                    tm = model_matrix_trs(pos_t, yaw=math.sin(elapsed * 1.8) * 0.08 * lift, pitch=-0.22 * lift)
                    glUniformMatrix4fv(active_prog.u_model, 1, GL_TRUE, tm)
                    cm.draw()

            # 2. Style-Aware Diegetic HUD Overlay
            surf = post.overlay.surface
            surf.fill((0, 0, 0, 0))
            white, dim, amber, cyan, shadow = (240, 242, 236), (182, 188, 186), (246, 212, 114), (138, 224, 232), (6, 8, 10)
            aa = is_realism  # Crisp antialiased modern typography in Realism Hub!

            def dtxt(font, text: str, x: int, y: int, col):
                surf.blit(font.render(text, aa, shadow), (x + 1, y + 1))
                surf.blit(font.render(text, aa, col), (x, y))

            f_lg = fonts["rl_lg"] if is_realism else fonts["lg"]
            f_md = fonts["rl_md"] if is_realism else fonts["md"]
            f_sm = fonts["rl_sm"] if is_realism else fonts["sm"]

            if hub_state == "roam":
                pygame.draw.rect(surf, (238, 236, 228, 180), (ov_w // 2 - 1, ov_h // 2 - 1, 2, 2))
                if prompt_text:
                    dtxt(f_md, prompt_text, (ov_w - f_md.size(prompt_text)[0]) // 2, ov_h // 2 + 18, amber)
                if flavor_timer > 0.0 and flavor_msg:
                    dtxt(f_md, flavor_msg, (ov_w - f_md.size(flavor_msg)[0]) // 2, ov_h - 50, white)
                if settings.dev_mode:
                    hdr = f"DEV // {settings.hub_style_name()}   |   [H] STYLE   [G] {settings.model_style_name()}   [ESC] SETTINGS"
                    dtxt(f_sm, hdr, 18, 16, dim)
                else:
                    dtxt(f_sm, "[ESC] SETTINGS", 18, 16, dim)
                if elapsed < 5.5:
                    hs = "WASD: Walk   |   E / Click: Interact"
                    dtxt(f_sm, hs, (ov_w - f_sm.size(hs)[0]) // 2, ov_h - 22, dim)

            elif hub_state == "sleeping":
                # Smooth fade-to-black curtain as character drifts off to sleep
                fade_a = int(_smoothstep((sleep_t - 0.22) / 0.70) * 255)
                if fade_a > 0:
                    veil = pygame.Surface((ov_w, ov_h), pygame.SRCALPHA)
                    veil.fill((0, 0, 0, fade_a))
                    surf.blit(veil, (0, 0))
                if flavor_msg and sleep_t < 0.88:
                    txt_a = int(min(1.0, (0.88 - sleep_t) / 0.22) * 240)
                    ms = f_md.render(flavor_msg, aa, white)
                    ms.set_alpha(txt_a)
                    surf.blit(ms, ((ov_w - ms.get_width()) // 2, ov_h // 2 - 10))

            elif hub_state == "seated":
                # Top-right Quick Pills (Dev tools [H]/[G] ONLY visible in Dev Mode!)
                top_pills = [(btn_settings, "[ESC] SETTINGS", cyan)]
                if settings.dev_mode:
                    top_pills.insert(0, (btn_assets, f"[G] {settings.model_style_name()}", (152, 232, 166) if settings.detailed_models else amber))
                    top_pills.insert(0, (btn_hub, f"[H] {settings.hub_style_name()}", (196, 148, 250)))
                for rect, lbl, col_hi in top_pills:
                    hov = rect.collidepoint(mx, my)
                    bg = (34, 38, 48, 224) if hov else ((16, 18, 24, 175) if is_realism else (14, 16, 22, 195))
                    rad = 4 if is_realism else 0
                    pygame.draw.rect(surf, bg, rect, border_radius=rad)
                    pygame.draw.rect(surf, col_hi if hov else (106, 114, 126), rect, 1, border_radius=rad)
                    tw = f_sm.size(lbl)[0]
                    dtxt(f_sm, lbl, rect.x + max(5, (rect.w - tw) // 2), rect.y + 4, col_hi if hov else white)

                _, title, sub, _, accent, _ = TAPE_CATALOG[selected_tape]

                if is_box:
                    # --- HUB STYLE 2: PHYSICAL 3D VHS BOX ---
                    dtxt(f_sm, "CLICK / A-D: PICK TAPE  |  TAB: STAND UP", 18, 18, dim)

                    sel_r = tape_box_rects[selected_tape]
                    tag_s = f"[{selected_tape + 1}]"
                    dtxt(f_md, tag_s, sel_r.centerx - f_md.size(tag_s)[0] // 2, max(44, sel_r.top - 16), accent)

                    bar_r = pygame.Rect(20, ov_h - 43, ov_w - 40, 34)
                    pygame.draw.rect(surf, (12, 14, 20, 214), bar_r)
                    pygame.draw.rect(surf, accent, bar_r, 1)
                    dtxt(f_lg, title, bar_r.x + 10, bar_r.y + 3, accent)
                    dtxt(f_sm, sub, bar_r.x + 10, bar_r.y + 20, dim)

                    if selected_tape in (2, 3, 4):
                        m_hov = btn_mode_box.collidepoint(mx, my)
                        pygame.draw.rect(surf, (32, 24, 30, 228) if m_hov else (18, 16, 24, 208), btn_mode_box)
                        pygame.draw.rect(surf, amber if m_hov else accent, btn_mode_box, 1)
                        mlbl = current_toggle_label()
                        dtxt(f_sm, mlbl, btn_mode_box.x + 7, btn_mode_box.y + 6, amber)

                    p_hov = btn_play_box.collidepoint(mx, my)
                    pygame.draw.rect(surf, (28, 34, 44, 232) if p_hov else (18, 22, 30, 212), btn_play_box)
                    pygame.draw.rect(surf, accent, btn_play_box, 2 if p_hov else 1)
                    dtxt(f_md, "INSERT [ENT]", btn_play_box.x + 10, btn_play_box.y + 5, accent if p_hov else white)

                else:
                    # --- HUB STYLE 1 (CLASSIC MENU, default) & HUB STYLE 3 (REALISM HD side overlay tape list) ---
                    top_hint = "TAB: STAND UP  |  1-5 / ARROWS: SELECT"
                    dtxt(f_sm, top_hint, 18, 18, dim)

                    panel_bg = pygame.Rect(side_x - 8, 42, side_w + 16, ov_h - 50)
                    rad_panel = 7 if is_realism else 0
                    pygame.draw.rect(surf, (12, 14, 20, 178 if is_realism else 206), panel_bg, border_radius=rad_panel)
                    pygame.draw.rect(surf, (96, 104, 118, 190) if is_realism else (112, 118, 128), panel_bg, 1, border_radius=rad_panel)

                    for i, (route, t_title, t_sub, _, t_acc, _) in enumerate(TAPE_CATALOG):
                        rect = side_card_rects[i]
                        is_sel = (i == selected_tape)
                        rad_c = 5 if is_realism else 0
                        bg = (28, 32, 42, 226) if is_sel else (16, 18, 26, 165)
                        pygame.draw.rect(surf, bg, rect, border_radius=rad_c)
                        pygame.draw.rect(surf, t_acc if is_sel else (72, 78, 90), rect, 2 if is_sel else 1, border_radius=rad_c)
                        # Left canonical hue accent bar
                        pygame.draw.rect(surf, t_acc, (rect.x + 1, rect.y + 3, 4, rect.h - 6), border_radius=2 if is_realism else 0)
                        short_title = t_title.replace("TAPE ", "")
                        dtxt(f_md, short_title, rect.x + 11, rect.y + 5, t_acc if is_sel else white)
                        dtxt(f_sm, t_sub, rect.x + 11, rect.y + 23, white if is_sel else dim)

                    # Optional Mode / Hero Toggle Pill for Tapes 03, 04, 05
                    if selected_tape in (2, 3, 4):
                        m_hov = btn_mode_side.collidepoint(mx, my)
                        rad_b = 4 if is_realism else 0
                        pygame.draw.rect(surf, (34, 28, 38, 226) if m_hov else (20, 18, 28, 200), btn_mode_side, border_radius=rad_b)
                        pygame.draw.rect(surf, amber if m_hov else accent, btn_mode_side, 1, border_radius=rad_b)
                        mlbl = current_toggle_label()
                        tw = f_sm.size(mlbl)[0]
                        dtxt(f_sm, mlbl, btn_mode_side.x + max(6, (btn_mode_side.w - tw) // 2), btn_mode_side.y + 5, amber)

                    # Play / Insert Tape Button
                    p_hov = btn_play_side.collidepoint(mx, my)
                    rad_b = 4 if is_realism else 0
                    pygame.draw.rect(surf, (34, 40, 52, 236) if p_hov else (20, 24, 34, 214), btn_play_side, border_radius=rad_b)
                    pygame.draw.rect(surf, accent, btn_play_side, 2 if p_hov else 1, border_radius=rad_b)
                    plbl = "PLAY TAPE  [ENTER]" if is_realism else "INSERT VHS  [ENTER]"
                    pw = f_md.size(plbl)[0]
                    dtxt(f_md, plbl, btn_play_side.x + (btn_play_side.w - pw) // 2, btn_play_side.y + 5, accent if p_hov else white)

            # In Realism Hub, keep the image 100% crisp modern native HD until the camera plunges INTO the CRT screen!
            use_realism_bypass = is_realism and (hub_state != "zooming" or zoom_t < 0.35)
            post.present(
                win_w, win_h, elapsed, settings,
                static_intensity=0.0 if use_realism_bypass else extra_static,
                glitch_burst=0.0 if use_realism_bypass else glitch_burst,
                vignette_extra=0.0 if use_realism_bypass else 0.04,
                overlay_only=False,
                realism_bypass=use_realism_bypass,
            )
            pygame.display.flip()
    finally:
        audio.stop_all()
        world_mesh.delete()
        for cm in cassette_meshes:
            cm.delete()
        glDeleteTextures(1, [retro_tex_array])
        glDeleteProgram(retro_prog.program)
        if realism_tex_array is not None:
            glDeleteTextures(1, [realism_tex_array])
        if realism_prog is not None:
            glDeleteProgram(realism_prog.program)
        pygame.event.set_grab(False)
        pygame.mouse.set_visible(True)

"""Tape 03: THE HOUSE — Coherent 3-Story Granny Manor with Unified 3D A* Stalker & Seamless Architecture.

v5 Overhaul Highlights:
  - Powered by shared `NavGrid3D` + `NavAgent3D` (engine/nav3d.py):
      * 8-way corner-safe A* + thick-capsule LOS string-pulling (natural diagonal stalking, ZERO Roomba turns!)
      * Committed STAIR_ENTER -> STAIR_CLIMB -> STAIR_EXIT state machine across all 3 staircases (ZERO stair snags!)
      * True 3D floor-slab-checked stairwell LOS: Stalker spots & chases across stairs, NEVER sees through solid floors!
      * Table-Edge Reach Catch: If detected hiding under a table/bed (or with lit Zippo), Stalker closes to the edge
        and drags you out from underneath! Shutting the lighter & sneaking under unseen keeps you safely concealed.
  - Coherent 3-Story Architectural Floorplan + Seamless Continuous World-Space UVs + Two-Sided Room Walls:
      * B0: Concrete Cellar + 2-Car Garage (4m archway), Cellar Louver Closet, Boiler Tank, Parked SUV, Crawl Tables
      * 1F: Enclosed Tiled Kitchen & Corner Pantry, Carpeted Living/Dining Wing, Hardwood Grand Foyer, Study & Back Hall
      * 2F: Carpeted Guest & Master Bedrooms, Hardwood Upper Gallery, Fully Enclosed Tiled Bathroom, Clean North Hall,
            Spare Attic Room, and Railed Grand & Back Stairwells
  - Global Asset Detail Toggle (`settings.detailed_models`): sculpted low-poly furniture, SUV, boiler, lamps & draped
    Ghostface cloak OR classic geometric shapes!
  - Minimalist atmospheric HUD with verified spelling.
"""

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
from engine.math3d import identity_matrix, look_at_matrix, model_matrix_trs, perspective_matrix
from engine.mesh_primitives import (
    push_bevel_box,
    push_cylinder,
    push_ellipsoid,
    push_lathed_lamp,
    push_sculpted_couch,
    push_sculpted_table,
    push_tube,
)
from engine.nav3d import NavAgent3D, NavGrid3D, NavStair, lerp_angle, segment_hits_aabb2d
from engine.pause_menu import PauseMenu
from engine.shaders import HOUSE_FRAG_SRC, WORLD_VERT_SRC
from engine.textures import (
    HS_BED_QUILT,
    HS_CARPET,
    HS_CEILING,
    HS_CONCRETE,
    HS_COUCH,
    HS_DOOR_CLOSET,
    HS_DOOR_WOOD,
    HS_FLAME,
    HS_FRONT_DOOR,
    HS_GARAGE_DOOR,
    HS_ITEM_KEY,
    HS_LAMP_GLOW,
    HS_LIGHTER_METAL,
    HS_MACHETE,
    HS_ROBE_BLACK,
    HS_SUV_METAL,
    HS_TILE,
    HS_WALL_CONST,
    HS_WALL_MAIN,
    HS_WINDOW_NIGHT,
    HS_WOOD_FLOOR,
    HS_WOOD_FURN,
    build_house_textures,
)

HOUSE_W = 22
HOUSE_D = 18
FLOOR_Y = [0.0, 3.4, 6.8]
ROOM_H = 3.2
WALL_HT = 0.12
STAND_EYE = 1.62
CROUCH_EYE = 0.80
TIMED_DURATION = 180.0
FLOOR_NAMES = ["BASEMENT", "1ST FLOOR", "2ND FLOOR"]
STALKER_SPAWN = (0, 15.5, 13.5)
STALKER_SPAWN_YAW = -math.pi * 0.5


@dataclass
class BoxCollider:
    floor: int
    x0: float
    z0: float
    x1: float
    z1: float
    min_y: float = 0.0        # >= 0.85 means player can CROUCH UNDER!
    max_y: float = ROOM_H
    blocks_los: bool = True


@dataclass
class StairRamp:
    name: str
    from_floor: int
    to_floor: int
    x0: int
    x1: int
    z_bot: int
    z_top: int

    def contains_xz(self, x: float, z: float, pad: float = 0.0) -> bool:
        zmin, zmax = min(self.z_bot, self.z_top) - pad, max(self.z_bot, self.z_top) + pad
        return (self.x0 - pad <= x <= self.x1 + pad) and (zmin <= z <= zmax)

    def height_at(self, z: float) -> float:
        span = float(self.z_top - self.z_bot)
        t = max(0.0, min(1.0, (z - self.z_bot) / span))
        return FLOOR_Y[self.from_floor] + t * (FLOOR_Y[self.to_floor] - FLOOR_Y[self.from_floor])


@dataclass
class DoorObj:
    door_id: int
    name: str
    floor: int
    hinge_x: float
    hinge_z: float
    width: float
    axis: str            # "x" or "z"
    swing_sign: float
    is_closet: bool = False
    is_exit: bool = False
    locked: bool = False
    is_open: bool = False
    open_frac: float = 0.0
    closet_box: tuple[float, float, float, float] | None = None
    mesh: Mesh | None = None

    def center_pos(self) -> np.ndarray:
        y = FLOOR_Y[self.floor] + 1.15
        ang = self.open_frac * (math.pi * 0.48) * self.swing_sign
        if self.axis == "x":
            cx = self.hinge_x + math.cos(ang) * (self.width * 0.5)
            cz = self.hinge_z + math.sin(ang) * (self.width * 0.5)
        else:
            cx = self.hinge_x - math.sin(ang) * (self.width * 0.5)
            cz = self.hinge_z + math.cos(ang) * (self.width * 0.5)
        return np.array([cx, y, cz], dtype=np.float32)

    def closed_aabb(self) -> tuple[float, float, float, float]:
        thick = 0.14
        if self.axis == "x":
            return (self.hinge_x, self.hinge_z - thick, self.hinge_x + self.width, self.hinge_z + thick)
        return (self.hinge_x - thick, self.hinge_z, self.hinge_x + thick, self.hinge_z + self.width)


@dataclass
class EscapeItem:
    name: str
    room_hint: str
    floor: int
    pos: np.ndarray
    collected: bool = False
    mesh: Mesh | None = None


# 3 Exact Integer-Aligned Enclosed & Railed Staircases (2m wide x 5m run)
STAIRS = [
    StairRamp("Cellar Stairs",      0, 1,  0,  2,  7,  2),  # B0 Cellar -> 1F NW Kitchen Landing (Z:0..2)
    StairRamp("Grand Front Stairs", 1, 2, 10, 12, 10,  5),  # 1F Foyer -> 2F Upper Gallery (Z:0..5)
    StairRamp("Back Wooden Stairs", 1, 2, 20, 22, 10,  5),  # 1F Back Hall -> 2F North Corridor (Z:0..5)
]


def _push_tri(v: list[float], p0, p1, p2, n, uv0, uv1, uv2, tex: float, mat: float = 0.0, em: float = 0.0):
    for p, uv in ((p0, uv0), (p1, uv1), (p2, uv2)):
        v.extend((p[0], p[1], p[2], n[0], n[1], n[2], uv[0], uv[1], tex, mat, em))


def _push_quad(v: list[float], p0, p1, p2, p3, n, uv0, uv1, uv2, uv3, tex: float, mat: float = 0.0, em: float = 0.0):
    _push_tri(v, p0, p1, p2, n, uv0, uv1, uv2, tex, mat, em)
    _push_tri(v, p0, p2, p3, n, uv0, uv2, uv3, tex, mat, em)


def _push_box(
    v: list[float],
    x0: float, y0: float, z0: float,
    x1: float, y1: float, z1: float,
    tex_side: float, tex_top: float | None = None,
    uv_scale: float = 0.50, mat: float = 0.0, em: float = 0.0,
    include_bottom: bool = False,
    world_uv: bool = False,
    tex_x_neg: float | None = None,
    tex_x_pos: float | None = None,
    tex_z_neg: float | None = None,
    tex_z_pos: float | None = None,
):
    """Emit axis-aligned box with optional world-space continuous UVs and per-face two-sided wall textures."""
    if tex_top is None:
        tex_top = tex_side
    tx_n = tex_side if tex_x_neg is None else tex_x_neg
    tx_p = tex_side if tex_x_pos is None else tex_x_pos
    tz_n = tex_side if tex_z_neg is None else tex_z_neg
    tz_p = tex_side if tex_z_pos is None else tex_z_pos

    if world_uv:
        u_x0, u_x1 = x0 * uv_scale, x1 * uv_scale
        u_z0, u_z1 = z0 * uv_scale, z1 * uv_scale
        v_h = max(0.15, (y1 - y0) / ROOM_H)
        ut = ((u_x0, u_z0), (u_x1, u_z0), (u_x1, u_z1), (u_x0, u_z1))
        us_zn = ((u_x1, 0.0), (u_x0, 0.0), (u_x0, v_h), (u_x1, v_h))
        us_zp = ((u_x0, 0.0), (u_x1, 0.0), (u_x1, v_h), (u_x0, v_h))
        ud_xn = ((u_z0, 0.0), (u_z1, 0.0), (u_z1, v_h), (u_z0, v_h))
        ud_xp = ((u_z1, 0.0), (u_z0, 0.0), (u_z0, v_h), (u_z1, v_h))
    else:
        w = max(0.2, (x1 - x0) * uv_scale)
        d = max(0.2, (z1 - z0) * uv_scale)
        h = max(0.2, (y1 - y0) * uv_scale)
        ut = ((0, 0), (w, 0), (w, d), (0, d))
        us_zn = us_zp = ((0, 0), (w, 0), (w, h), (0, h))
        ud_xn = ud_xp = ((0, 0), (d, 0), (d, h), (0, h))

    _push_quad(v, (x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1), (0, 1, 0), *ut, tex_top, mat, em)
    if include_bottom:
        _push_quad(v, (x0, y0, z0), (x0, y0, z1), (x1, y0, z1), (x1, y0, z0), (0, -1, 0), *ut, tex_top, mat, em)
    _push_quad(v, (x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (0, 0, -1), *us_zn, tz_n, mat, em)
    _push_quad(v, (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), (0, 0, 1), *us_zp, tz_p, mat, em)
    _push_quad(v, (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0), (-1, 0, 0), *ud_xn, tx_n, mat, em)
    _push_quad(v, (x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (1, 0, 0), *ud_xp, tx_p, mat, em)


def _room_name_at(floor: int, x: float, z: float) -> str:
    if floor == 0:
        if x >= 11.0:
            return "BSMT // GARAGE"
        if x < 3.0 and z >= 15.0:
            return "BSMT // CELLAR CLOSET"
        return "BSMT // CELLAR"
    if floor == 1:
        if x < 9.0 and z < 9.0:
            if x >= 6.0 and z < 3.0:
                return "1F // PANTRY CLOSET"
            return "1F // KITCHEN"
        if x < 9.0 and z >= 9.0:
            return "1F // LIVING & DINING"
        if x >= 15.0 and z >= 12.0:
            if x >= 19.0 and z < 15.0:
                return "1F // STUDY CLOSET"
            return "1F // STUDY"
        if x >= 15.0:
            return "1F // BACK STAIR HALL"
        return "1F // GRAND FOYER"
    # Floor 2
    if x < 8.0 and z < 9.0:
        if x < 3.0 and z >= 6.0:
            return "2F // GUEST WARDROBE"
        return "2F // GUEST BEDROOM"
    if x < 8.0 and z >= 9.0:
        if x < 3.0 and z < 12.0:
            return "2F // MASTER CLOSET"
        return "2F // MASTER BEDROOM"
    if 15.0 <= x < 19.0 and 3.0 <= z < 9.0:
        return "2F // BATHROOM"
    if x >= 15.0 and z >= 12.0:
        if x >= 19.0 and z >= 15.0:
            return "2F // ATTIC CLOSET"
        return "2F // SPARE ATTIC"
    if x >= 15.0 and z < 3.0:
        return "2F // NORTH CORRIDOR"
    if x >= 19.0:
        return "2F // BACK STAIR HALL"
    return "2F // UPPER GALLERY"


def build_house_world(mode: str, detailed: bool = True) -> tuple[Mesh, list[BoxCollider], list[DoorObj], list[EscapeItem], list[tuple[float, float, float, float, float, float, float]]]:
    """Construct the coherent, watertight, continuously-tiled 3-story Granny manor."""
    v: list[float] = []
    colliders: list[BoxCollider] = []
    doors: list[DoorObj] = []

    def add_wall_rect(
        floor: int, x0: float, z0: float, x1: float, z1: float,
        tex: float, h: float = ROOM_H, y_off: float = 0.0,
        solid_col: bool = True, blocks_los: bool = True,
        tex_x_neg: float | None = None, tex_x_pos: float | None = None,
        tex_z_neg: float | None = None, tex_z_pos: float | None = None,
    ):
        if x1 <= x0 + 1e-4 or z1 <= z0 + 1e-4:
            return
        by = FLOOR_Y[floor] + y_off
        _push_box(
            v, x0, by, z0, x1, by + h, z1, tex, tex,
            uv_scale=0.50, include_bottom=(y_off > 0.1), world_uv=True,
            tex_x_neg=tex_x_neg, tex_x_pos=tex_x_pos, tex_z_neg=tex_z_neg, tex_z_pos=tex_z_pos,
        )
        if solid_col:
            colliders.append(BoxCollider(floor, x0, z0, x1, z1, min_y=y_off, max_y=y_off + h, blocks_los=blocks_los and (y_off < 0.8)))

    def add_grid_wall(
        floor: int, axis: str, fixed_c: float, s0: float, s1: float,
        tex: float, h: float = ROOM_H, blocks_los: bool = True,
        tex_neg: float | None = None, tex_pos: float | None = None,
    ):
        """Miter-overlapped two-sided grid wall centered on integer `fixed_c` -> ZERO corner gaps & matching room walls!"""
        if axis == "x":
            add_wall_rect(
                floor, s0 - WALL_HT, fixed_c - WALL_HT, s1 + WALL_HT, fixed_c + WALL_HT,
                tex, h=h, blocks_los=blocks_los, tex_z_neg=tex_neg, tex_z_pos=tex_pos,
            )
        else:
            add_wall_rect(
                floor, fixed_c - WALL_HT, s0 - WALL_HT, fixed_c + WALL_HT, s1 + WALL_HT,
                tex, h=h, blocks_los=blocks_los, tex_x_neg=tex_neg, tex_x_pos=tex_pos,
            )

    def add_walled_doorway(
        floor: int,
        axis: str,
        fixed_c: float,
        span0: float,
        span1: float,
        door_start: float,
        door_w: float,
        wall_tex: float,
        door_name: str,
        swing: float,
        is_closet: bool = False,
        is_exit: bool = False,
        locked: bool = False,
        closet_box: tuple[float, float, float, float] | None = None,
        tex_neg: float | None = None,
        tex_pos: float | None = None,
    ):
        """Atomically build left jamb + right jamb + header lintel + hinged door -> ZERO gaps!"""
        door_end = door_start + door_w
        if axis == "x":
            if door_start > span0 + 0.01:
                add_wall_rect(floor, span0 - WALL_HT, fixed_c - WALL_HT, door_start, fixed_c + WALL_HT, wall_tex, tex_z_neg=tex_neg, tex_z_pos=tex_pos)
            if span1 > door_end + 0.01:
                add_wall_rect(floor, door_end, fixed_c - WALL_HT, span1 + WALL_HT, fixed_c + WALL_HT, wall_tex, tex_z_neg=tex_neg, tex_z_pos=tex_pos)
            add_wall_rect(floor, door_start, fixed_c - WALL_HT, door_end, fixed_c + WALL_HT, wall_tex, h=ROOM_H - 2.32, y_off=2.32, solid_col=False, tex_z_neg=tex_neg, tex_z_pos=tex_pos)
            hx, hz = door_start, fixed_c
        else:
            if door_start > span0 + 0.01:
                add_wall_rect(floor, fixed_c - WALL_HT, span0 - WALL_HT, fixed_c + WALL_HT, door_start, wall_tex, tex_x_neg=tex_neg, tex_x_pos=tex_pos)
            if span1 > door_end + 0.01:
                add_wall_rect(floor, fixed_c - WALL_HT, door_end, fixed_c + WALL_HT, span1 + WALL_HT, wall_tex, tex_x_neg=tex_neg, tex_x_pos=tex_pos)
            add_wall_rect(floor, fixed_c - WALL_HT, door_start, fixed_c + WALL_HT, door_end, wall_tex, h=ROOM_H - 2.32, y_off=2.32, solid_col=False, tex_x_neg=tex_neg, tex_x_pos=tex_pos)
            hx, hz = fixed_c, door_start

        dv: list[float] = []
        tex = float(HS_FRONT_DOOR if is_exit else (HS_DOOR_CLOSET if is_closet else HS_DOOR_WOOD))
        if is_closet:
            _push_quad(dv, (0.0, 0.0, 0.0), (door_w, 0.0, 0.0), (door_w, 2.32, 0.0), (0.0, 2.32, 0.0),
                       (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), tex, 0.0)
            _push_quad(dv, (door_w, 0.0, -0.004), (0.0, 0.0, -0.004), (0.0, 2.32, -0.004), (door_w, 2.32, -0.004),
                       (0, 0, -1), (0, 0), (1, 0), (1, 1), (0, 1), tex, 0.0)
        else:
            _push_quad(dv, (0.0, 0.0, 0.045), (door_w, 0.0, 0.045), (door_w, 2.32, 0.045), (0.0, 2.32, 0.045),
                       (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), tex, 0.0)
            _push_quad(dv, (door_w, 0.0, -0.045), (0.0, 0.0, -0.045), (0.0, 2.32, -0.045), (door_w, 2.32, -0.045),
                       (0, 0, -1), (0, 0), (1, 0), (1, 1), (0, 1), tex, 0.0)
            _push_quad(dv, (door_w, 0.0, -0.045), (door_w, 0.0, 0.045), (door_w, 2.32, 0.045), (door_w, 2.32, -0.045),
                       (1, 0, 0), (0, 0), (0.1, 0), (0.1, 1), (0, 1), tex, 0.0)

        doors.append(DoorObj(
            door_id=len(doors), name=door_name, floor=floor,
            hinge_x=hx, hinge_z=hz, width=door_w, axis=axis, swing_sign=swing,
            is_closet=is_closet, is_exit=is_exit, locked=locked, closet_box=closet_box,
            mesh=Mesh(np.array(dv, dtype=np.float32)),
        ))

    def add_crawl_table(floor: int, x0: float, z0: float, x1: float, z1: float, top_h: float, top_tex: float, leg_tex: float = float(HS_WOOD_FURN), is_bed: bool = False):
        by = FLOOR_Y[floor]
        thick = 0.12
        if detailed:
            push_sculpted_table(v, x0, by, z0, x1, by + top_h, z1, top_tex, leg_tex, mat=0.0)
            if is_bed:
                # Headboard & sculpted plush pillows along x0 edge
                push_bevel_box(v, x0, by + top_h, z0, x0 + 0.12, by + top_h + 0.68, z1, leg_tex, leg_tex, bevel=0.025)
                push_ellipsoid(v, x0 + 0.34, by + top_h + 0.08, z0 + (z1 - z0) * 0.30, 0.22, 0.09, 0.38, float(HS_CEILING), rings=5, sectors=8)
                push_ellipsoid(v, x0 + 0.34, by + top_h + 0.08, z0 + (z1 - z0) * 0.70, 0.22, 0.09, 0.38, float(HS_CEILING), rings=5, sectors=8)
        else:
            _push_box(v, x0, by + top_h - thick, z0, x1, by + top_h, z1, leg_tex, top_tex, uv_scale=0.6, include_bottom=True)
            lw = 0.14
            for lx in (x0 + 0.02, x1 - lw - 0.02):
                for lz in (z0 + 0.02, z1 - lw - 0.02):
                    _push_box(v, lx, by, lz, lx + lw, by + top_h - thick, lz + lw, leg_tex, leg_tex, uv_scale=1.0)
        # Single clean tabletop collider with min_y >= 0.88 so player crawls under & Stalker detects table bounds!
        colliders.append(BoxCollider(floor, x0, z0, x1, z1, min_y=top_h - thick, max_y=top_h, blocks_los=True))
        lw = 0.14
        for lx in (x0 + 0.02, x1 - lw - 0.02):
            for lz in (z0 + 0.02, z1 - lw - 0.02):
                colliders.append(BoxCollider(floor, lx, lz, lx + lw, lz + lw, min_y=0.0, max_y=top_h, blocks_los=False))

    def add_solid_prop(floor: int, x0: float, z0: float, x1: float, z1: float, h: float, side_tex: float, top_tex: float | None = None, blocks_los: bool = True, shape: str = "box"):
        by = FLOOR_Y[floor]
        if detailed and shape == "couch":
            push_sculpted_couch(v, x0, by, z0, x1, z1, side_tex, float(HS_WOOD_FURN), mat=0.0)
        elif detailed and shape == "boiler":
            cx, cz = (x0 + x1) * 0.5, (z0 + z1) * 0.5
            r = min(x1 - x0, z1 - z0) * 0.44
            push_cylinder(v, cx, by, cz, by + h * 0.78, r, r, side_tex, segments=14)
            push_ellipsoid(v, cx, by + h * 0.78, cz, r, r * 0.45, r, side_tex, rings=5, sectors=12)
            push_cylinder(v, cx + r * 0.55, by + h * 0.78, cz, by + h, 0.12, 0.12, float(HS_LIGHTER_METAL), segments=8)
            push_cylinder(v, cx - r * 0.45, by + h * 0.78, cz, by + h, 0.09, 0.09, float(HS_LIGHTER_METAL), segments=8)
        elif detailed and shape == "suv":
            # Sculpted parked SUV with lower body, sloped cabin/windshield & 4 wheels!
            push_bevel_box(v, x0, by + 0.28, z0, x1, by + 0.92, z1, side_tex, side_tex, bevel=0.06)
            push_bevel_box(v, x0 + 0.16, by + 0.90, z0 + 1.15, x1 - 0.16, by + 1.54, z1 - 0.55, side_tex, side_tex, bevel=0.14)
            for wx in (x0 + 0.08, x1 - 0.08):
                for wz in (z0 + 0.85, z1 - 0.85):
                    push_tube(v, (wx - 0.14, by + 0.34, wz), (wx + 0.14, by + 0.34, wz), 0.34, 0.34, float(HS_ROBE_BLACK), segments=10)
        elif detailed and shape == "tub":
            # Curved porcelain bathtub with recessed basin & brass faucet
            push_bevel_box(v, x0, by, z0, x1, by + h, z1, side_tex, side_tex, bevel=0.05)
            push_cylinder(v, x0 + 0.22, by + h, (z0 + z1) * 0.5, by + h + 0.24, 0.04, 0.03, float(HS_LIGHTER_METAL), segments=8)
            push_tube(v, (x0 + 0.22, by + h + 0.22, (z0 + z1) * 0.5), (x0 + 0.42, by + h + 0.18, (z0 + z1) * 0.5), 0.028, 0.022, float(HS_LIGHTER_METAL), segments=8)
        elif detailed:
            push_bevel_box(v, x0, by, z0, x1, by + h, z1, side_tex, top_tex or side_tex, bevel=0.03, uv_scale=0.6)
        else:
            _push_box(v, x0, by, z0, x1, by + h, z1, side_tex, top_tex or side_tex, uv_scale=0.6)
        colliders.append(BoxCollider(floor, x0, z0, x1, z1, min_y=0.0, max_y=h, blocks_los=blocks_los))

    def add_lamp(floor: int, lx: float, lz: float, y_base: float, is_sconce: bool = False):
        by = FLOOR_Y[floor] + y_base
        if is_sconce:
            if detailed:
                push_ellipsoid(v, lx, by + 0.12, lz, 0.11, 0.14, 0.11, float(HS_LAMP_GLOW), rings=5, sectors=10, em=1.0)
            else:
                _push_box(v, lx - 0.10, by, lz - 0.10, lx + 0.10, by + 0.24, lz + 0.10, float(HS_LAMP_GLOW), float(HS_LAMP_GLOW), em=1.0)
        else:
            if detailed:
                push_lathed_lamp(v, lx, by, lz, float(HS_WOOD_FURN), float(HS_LAMP_GLOW), scale=0.95, base_mat=0.0, shade_mat=0.0)
            else:
                _push_box(v, lx - 0.06, by, lz - 0.06, lx + 0.06, by + 0.22, lz + 0.06, float(HS_WOOD_FURN))
                _push_box(v, lx - 0.16, by + 0.22, lz - 0.16, lx + 0.16, by + 0.48, lz + 0.16, float(HS_LAMP_GLOW), float(HS_LAMP_GLOW), em=1.0)

    def add_window(floor: int, x0: float, z0: float, x1: float, z1: float, norm: tuple[float, float, float]):
        by = FLOOR_Y[floor]
        _push_quad(v, (x0, by + 0.95, z0), (x1, by + 0.95, z1), (x1, by + 2.45, z1), (x0, by + 2.45, z0),
                   norm, (0, 0), (1, 0), (1, 1), (0, 1), float(HS_WINDOW_NIGHT), 0.0, em=0.8)

    # ------------------------------------------------------------------
    # 1. Exact Integer 1m Floor & Ceiling Slabs with CONTINUOUS World-Space UVs!
    # ------------------------------------------------------------------
    def is_in_cutout(floor: int, gx: int, gz: int) -> bool:
        for st in STAIRS:
            if st.to_floor == floor and (st.x0 <= gx < st.x1) and (min(st.z_bot, st.z_top) <= gz < max(st.z_bot, st.z_top)):
                return True
        return False

    def floor_tex_at(floor: int, gx: int, gz: int) -> float:
        """100% room-aligned consistent floor material boundaries!"""
        if floor == 0:
            return float(HS_CONCRETE)
        if floor == 1:
            if gx < 9 and gz < 9:
                return float(HS_TILE)       # Enclosed Kitchen & Pantry strictly X:0..9, Z:0..9
            if gx < 9 and gz >= 9:
                return float(HS_CARPET)     # Enclosed Living & Dining strictly X:0..9, Z:9..18
            return float(HS_WOOD_FLOOR)     # Grand Foyer, Study & Back Hall hardwood
        # Floor 2
        if gx < 8:
            return float(HS_CARPET)         # Guest & Master Bedrooms strictly X:0..8
        if 15 <= gx < 19 and 3 <= gz < 9:
            return float(HS_TILE)           # Fully Enclosed Bathroom strictly X:15..19, Z:3..9
        return float(HS_WOOD_FLOOR)         # Upper Gallery, North Corridor & Attic hardwood

    uv_f = 0.50
    for f in range(3):
        fy = FLOOR_Y[f]
        cy = fy + ROOM_H
        for gz in range(HOUSE_D):
            for gx in range(HOUSE_W):
                x0, x1, z0, z1 = float(gx), float(gx + 1), float(gz), float(gz + 1)
                u0, u1, v0, v1 = x0 * uv_f, x1 * uv_f, z0 * uv_f, z1 * uv_f
                if not is_in_cutout(f, gx, gz):
                    _push_quad(v, (x0, fy, z0), (x1, fy, z0), (x1, fy, z1), (x0, fy, z1),
                               (0, 1, 0), (u0, v0), (u1, v0), (u1, v1), (u0, v1), floor_tex_at(f, gx, gz), 0.0)
                if not (f < 2 and is_in_cutout(f + 1, gx, gz)):
                    _push_quad(v, (x0, cy, z0), (x0, cy, z1), (x1, cy, z1), (x1, cy, z0),
                               (0, -1, 0), (u0, v0), (u0, v1), (u1, v1), (u1, v0), float(HS_CEILING), 0.0)

    # Solid 0.20m stairwell slab fascia collars (ZERO void crack between lower ceiling & upper floor!)
    for st in STAIRS:
        y_lo = FLOOR_Y[st.from_floor] + ROOM_H
        y_hi = FLOOR_Y[st.to_floor]
        zmin, zmax = float(min(st.z_bot, st.z_top)), float(max(st.z_bot, st.z_top))
        _push_box(v, st.x0 - 0.02, y_lo, zmin, st.x0 + 0.04, y_hi, zmax, float(HS_WOOD_FURN), include_bottom=True)
        _push_box(v, st.x1 - 0.04, y_lo, zmin, st.x1 + 0.02, y_hi, zmax, float(HS_WOOD_FURN), include_bottom=True)
        _push_box(v, st.x0, y_lo, zmin - 0.02, st.x1, y_hi, zmin + 0.04, float(HS_WOOD_FURN), include_bottom=True)
        _push_box(v, st.x0, y_lo, zmax - 0.04, st.x1, y_hi, zmax + 0.02, float(HS_WOOD_FURN), include_bottom=True)

    # ------------------------------------------------------------------
    # 2. Exterior Watertight Perimeter Walls (0..22, 0..18) & Windows
    # ------------------------------------------------------------------
    for f in range(3):
        wt = float(HS_CONCRETE if f == 0 else HS_WALL_MAIN)
        add_grid_wall(f, "z", 0.0, 0.0, float(HOUSE_D), wt)
        add_grid_wall(f, "z", float(HOUSE_W), 0.0, float(HOUSE_D), wt)
        add_grid_wall(f, "x", 0.0, 0.0, float(HOUSE_W), wt)
        if f == 1:
            add_walled_doorway(1, "x", float(HOUSE_D), 0.0, float(HOUSE_W), 10.0, 2.0, wt,
                               "Front Exit Door", -1.0, is_exit=True, locked=True)
        else:
            add_grid_wall(f, "x", float(HOUSE_D), 0.0, float(HOUSE_W), wt)

    # Basement Garage Sectional Door (North wall Z=0, X:13..20)
    _push_quad(v, (13.0, 0.0, 0.14), (20.0, 0.0, 0.14), (20.0, 2.85, 0.14), (13.0, 2.85, 0.14),
               (0, 0, 1), (0, 0), (2.5, 0), (2.5, 1.0), (0, 1.0), float(HS_GARAGE_DOOR), 0.0)

    # Moonlit Exterior Windows
    add_window(1, 5.0, 17.85, 2.0, 17.85, (0, 0, -1))
    add_window(1, 20.0, 17.85, 17.0, 17.85, (0, 0, -1))
    add_window(1, 3.0, 0.15, 5.4, 0.15, (0, 0, 1))
    add_window(2, 5.5, 17.85, 2.5, 17.85, (0, 0, -1))
    add_window(2, 18.0, 17.85, 15.6, 17.85, (0, 0, -1))
    add_window(2, 2.5, 0.15, 5.5, 0.15, (0, 0, 1))
    add_window(2, 16.0, 0.15, 18.2, 0.15, (0, 0, 1))

    # ------------------------------------------------------------------
    # 3. BASEMENT (Floor 0): Concrete Cellar + 2-Car Garage
    # ------------------------------------------------------------------
    add_grid_wall(0, "z", 2.0, 2.0, 7.0, float(HS_CONCRETE))
    add_grid_wall(0, "x", 2.0, 0.0, 2.0, float(HS_CONCRETE))
    # Cellar <-> Garage dividing wall at X=11 with wide 4m open arch (Z: 7..11)
    add_grid_wall(0, "z", 11.0, 0.0, 7.0, float(HS_CONCRETE))
    add_grid_wall(0, "z", 11.0, 11.0, 18.0, float(HS_CONCRETE))
    # Watertight Cellar Louver Closet (X: 0..3, Z: 15..18)
    add_grid_wall(0, "x", 15.0, 0.0, 3.0, float(HS_CONCRETE))
    add_walled_doorway(0, "z", 3.0, 15.0, 18.0, 15.6, 1.8, float(HS_CONCRETE),
                       "Cellar Closet", 1.0, is_closet=True, closet_box=(0.0, 15.0, 3.0, 18.0))
    # Basement Cover & Sculpted Props
    add_solid_prop(0, 5.0, 10.0, 7.0, 12.0, ROOM_H, float(HS_CONCRETE), shape="boiler")
    add_solid_prop(0, 14.2, 4.0, 17.2, 9.0, 1.54, float(HS_SUV_METAL), shape="suv")
    add_crawl_table(0, 19.0, 11.4, 21.2, 15.0, 1.06, float(HS_WOOD_FURN))
    add_crawl_table(0, 0.6, 9.2, 2.6, 12.2, 1.06, float(HS_WOOD_FURN))

    # ------------------------------------------------------------------
    # 4. 1ST FLOOR (Floor 1): Enclosed Kitchen, Living/Dining, Grand Foyer, Study, Back Hall
    # ------------------------------------------------------------------
    # Cellar Stairwell 1F Wooden Railings along X=2 (Z:2..7) & Z=7 (X:0..2)
    add_grid_wall(1, "z", 2.0, 2.0, 7.0, float(HS_WOOD_FURN), h=1.18, blocks_los=False)
    add_grid_wall(1, "x", 7.0, 0.0, 2.0, float(HS_WOOD_FURN), h=1.18, blocks_los=False)

    # Grand Front Stairs 1F SOLID UNDERSIDE SKIRT WALLS (X=10, X=12, Z=5)
    add_grid_wall(1, "z", 10.0, 5.0, 10.0, float(HS_WOOD_FURN))
    add_grid_wall(1, "z", 12.0, 5.0, 10.0, float(HS_WOOD_FURN))
    add_grid_wall(1, "x", 5.0, 10.0, 12.0, float(HS_WOOD_FURN))

    # Back Wooden Stairs 1F SOLID UNDERSIDE SKIRT WALLS (X=20, Z=5)
    add_grid_wall(1, "z", 20.0, 5.0, 10.0, float(HS_WOOD_FURN))
    add_grid_wall(1, "x", 5.0, 20.0, 22.0, float(HS_WOOD_FURN))

    # Clean Enclosed Kitchen Partition (X=9, Z:0..9 with wide 2.4m doorway to Foyer at Z:3.3..5.7!)
    add_walled_doorway(1, "z", 9.0, 0.0, 9.0, 3.4, 2.2, float(HS_WALL_MAIN), "Kitchen Door", -1.0)
    # Recessed Corner Pantry Louver Closet neatly built into NE Kitchen corner (X: 6..9, Z: 0..3)!
    add_grid_wall(1, "z", 6.0, 0.0, 3.0, float(HS_WALL_MAIN))
    add_walled_doorway(1, "x", 3.0, 6.0, 9.0, 6.6, 1.8, float(HS_WALL_MAIN),
                       "Pantry Closet", 1.0, is_closet=True, closet_box=(6.0, 0.0, 9.0, 3.0))

    # Kitchen <-> Living Room dividing wall at Z=9 with wide 3m dining archway (X:4..7)
    add_grid_wall(1, "x", 9.0, 0.0, 4.0, float(HS_WALL_MAIN))
    add_grid_wall(1, "x", 9.0, 7.0, 9.0, float(HS_WALL_MAIN))
    # Living Room <-> Grand Foyer dividing wall at X=9 with wide 3m archway (Z:12.5..15.5)
    add_grid_wall(1, "z", 9.0, 9.0, 12.5, float(HS_WALL_MAIN))
    add_grid_wall(1, "z", 9.0, 15.5, 18.0, float(HS_WALL_MAIN))

    # Study Room (SE X: 15..22, Z: 12..18) — generous 2m Back Hall clearance south of Back Stairs!
    add_walled_doorway(1, "z", 15.0, 12.0, 18.0, 14.0, 2.0, float(HS_WALL_MAIN), "Study Door", 1.0)
    add_walled_doorway(1, "x", 12.0, 15.0, 22.0, 16.5, 2.0, float(HS_WALL_MAIN), "Back Hall Door", 1.0)
    # Recessed Study Louver Closet (X: 19..22, Z: 12..15)
    add_grid_wall(1, "x", 15.0, 19.0, 22.0, float(HS_WALL_MAIN))
    add_walled_doorway(1, "z", 19.0, 12.0, 15.0, 12.6, 1.8, float(HS_WALL_MAIN),
                       "Study Closet", -1.0, is_closet=True, closet_box=(19.0, 12.0, 22.0, 15.0))

    # 1F Spacious Furniture & Crouch Cover (leaves wide clear lanes & stair landings!)
    add_solid_prop(1, 1.6, 14.5, 5.2, 15.6, 0.96, float(HS_COUCH), shape="couch")
    add_crawl_table(1, 1.6, 10.6, 5.0, 12.6, 1.06, float(HS_WOOD_FURN))
    add_solid_prop(1, 3.8, 4.6, 6.6, 5.9, 1.00, float(HS_WOOD_FURN), float(HS_TILE))  # Kitchen Island
    add_solid_prop(1, 2.8, 0.2, 5.8, 1.0, 1.00, float(HS_WOOD_FURN), float(HS_TILE))  # Kitchen Counter
    add_crawl_table(1, 15.8, 15.6, 18.6, 17.3, 1.06, float(HS_WOOD_FURN))             # Study Desk

    # ------------------------------------------------------------------
    # 5. 2ND FLOOR (Floor 2): Guest, Master, Enclosed Bathroom, North Hall, Spare Attic, Upper Gallery
    # ------------------------------------------------------------------
    # Grand Stairwell 2F Railings along cutout perimeter (X=10, X=12, Z=10; open north at Z=5!)
    add_grid_wall(2, "z", 10.0, 5.0, 10.0, float(HS_WOOD_FURN), h=1.18, blocks_los=False)
    add_grid_wall(2, "z", 12.0, 5.0, 10.0, float(HS_WOOD_FURN), h=1.18, blocks_los=False)
    add_grid_wall(2, "x", 10.0, 10.0, 12.0, float(HS_WOOD_FURN), h=1.18, blocks_los=False)

    # Back Stairwell 2F Railings along X=20 (Z:5..10) & Z=10 (X:20..22; open north at Z=5!)
    add_grid_wall(2, "z", 20.0, 5.0, 10.0, float(HS_WOOD_FURN), h=1.18, blocks_los=False)
    add_grid_wall(2, "x", 10.0, 20.0, 22.0, float(HS_WOOD_FURN), h=1.18, blocks_los=False)

    # Guest / Wake-Up Bedroom (NW X: 0..8, Z: 0..9)
    add_grid_wall(2, "x", 9.0, 0.0, 8.0, float(HS_WALL_MAIN))
    add_walled_doorway(2, "z", 8.0, 0.0, 9.0, 3.0, 2.0, float(HS_WALL_MAIN), "Guest Bedroom Door", -1.0)
    add_grid_wall(2, "x", 6.0, 0.0, 3.0, float(HS_WALL_MAIN))
    add_walled_doorway(2, "z", 3.0, 6.0, 9.0, 6.6, 1.8, float(HS_WALL_MAIN),
                       "Guest Wardrobe", 1.0, is_closet=True, closet_box=(0.0, 6.0, 3.0, 9.0))
    add_crawl_table(2, 1.0, 1.4, 4.2, 4.0, 1.04, float(HS_BED_QUILT), float(HS_WOOD_FURN), is_bed=True)

    # Master Bedroom (SW X: 0..8, Z: 9..18)
    add_walled_doorway(2, "z", 8.0, 9.0, 18.0, 13.0, 2.0, float(HS_WALL_MAIN), "Master Bedroom Door", -1.0)
    add_grid_wall(2, "x", 12.0, 0.0, 3.0, float(HS_WALL_MAIN))
    add_walled_doorway(2, "z", 3.0, 9.0, 12.0, 9.6, 1.8, float(HS_WALL_MAIN),
                       "Master Closet", 1.0, is_closet=True, closet_box=(0.0, 9.0, 3.0, 12.0))
    add_crawl_table(2, 1.0, 14.0, 4.4, 16.8, 1.04, float(HS_BED_QUILT), float(HS_WOOD_FURN), is_bed=True)

    # Fully Enclosed 2F Bathroom (X: 15..19, Z: 3..9) with TWO-SIDED walls (Tile INSIDE, Wallpaper OUTSIDE!)
    # Leaves a clean 3m North Corridor (Z: 0..3) straight from Upper Gallery to Back Wooden Stairs!
    add_grid_wall(2, "x", 3.0, 15.0, 19.0, float(HS_WALL_MAIN), tex_neg=float(HS_WALL_MAIN), tex_pos=float(HS_TILE))
    add_grid_wall(2, "x", 9.0, 15.0, 19.0, float(HS_WALL_MAIN), tex_neg=float(HS_TILE), tex_pos=float(HS_WALL_MAIN))
    add_grid_wall(2, "z", 19.0, 3.0, 9.0, float(HS_WALL_MAIN), tex_neg=float(HS_TILE), tex_pos=float(HS_WALL_MAIN))
    add_walled_doorway(2, "z", 15.0, 3.0, 9.0, 5.0, 2.0, float(HS_WALL_MAIN), "Bathroom Door", 1.0,
                       tex_neg=float(HS_WALL_MAIN), tex_pos=float(HS_TILE))
    add_solid_prop(2, 16.2, 3.3, 18.6, 4.5, 0.80, float(HS_TILE), shape="tub")

    # Spare Attic Bedroom (SE X: 15..22, Z: 12..18) — Two-sided walls (Wallpaper outside, Timber Studs inside!)
    add_grid_wall(2, "x", 12.0, 15.0, 22.0, float(HS_WALL_CONST), tex_neg=float(HS_WALL_MAIN), tex_pos=float(HS_WALL_CONST))
    add_walled_doorway(2, "z", 15.0, 12.0, 18.0, 13.5, 2.0, float(HS_WALL_CONST), "Attic Room Door", 1.0,
                       tex_neg=float(HS_WALL_MAIN), tex_pos=float(HS_WALL_CONST))
    add_grid_wall(2, "x", 15.0, 19.0, 22.0, float(HS_WALL_CONST))
    add_walled_doorway(2, "z", 19.0, 15.0, 18.0, 15.6, 1.8, float(HS_WALL_CONST),
                       "Attic Closet", -1.0, is_closet=True, closet_box=(19.0, 15.0, 22.0, 18.0))
    add_crawl_table(2, 16.0, 12.8, 18.6, 14.5, 1.06, float(HS_WOOD_FURN))

    # ------------------------------------------------------------------
    # 6. Visual Stair Steps (flush wall-to-wall inside cutouts)
    # ------------------------------------------------------------------
    for st in STAIRS:
        n_steps = 15
        y0, y1 = FLOOR_Y[st.from_floor], FLOOR_Y[st.to_floor]
        step_h = (y1 - y0) / n_steps
        for i in range(n_steps):
            t0, t1 = i / n_steps, (i + 1) / n_steps
            za = st.z_bot + t0 * (st.z_top - st.z_bot)
            zb = st.z_bot + t1 * (st.z_top - st.z_bot)
            zmin, zmax = min(za, zb), max(za, zb)
            sy0 = y0 + i * step_h
            tex_s = float(HS_CONCRETE if st.from_floor == 0 else HS_WOOD_FURN)
            _push_box(v, float(st.x0), sy0, zmin, float(st.x1), sy0 + step_h, zmax, tex_s, tex_s, uv_scale=0.8, include_bottom=True)

    # ------------------------------------------------------------------
    # 7. 14 Gentle Warm Ambient Lamps, Nightlights & Sconces
    # ------------------------------------------------------------------
    room_lights = [
        (0.8,  FLOOR_Y[2] + 1.15,  4.8, 0.80, 0.58, 0.30, 7.5),   # 2F Guest bedside nightlight
        (0.8,  FLOOR_Y[2] + 1.15, 16.6, 0.74, 0.52, 0.26, 7.5),   # 2F Master bedside lamp
        (11.0, FLOOR_Y[2] + 2.55,  2.2, 0.76, 0.58, 0.34, 8.5),   # 2F Upper Gallery north sconce
        (11.0, FLOOR_Y[2] + 2.55, 14.5, 0.72, 0.54, 0.30, 8.5),   # 2F Upper Gallery south sconce
        (17.0, FLOOR_Y[2] + 2.35,  6.2, 0.54, 0.66, 0.64, 6.8),   # 2F Bathroom nightlight
        (20.6, FLOOR_Y[2] + 2.15, 13.5, 0.68, 0.50, 0.28, 7.2),   # 2F Spare Attic warm lamp
        (11.5, FLOOR_Y[1] + 2.65, 15.0, 0.84, 0.64, 0.36, 9.2),   # 1F Grand Foyer warm chandelier
        (0.9,  FLOOR_Y[1] + 1.30, 16.5, 0.74, 0.54, 0.28, 8.2),   # 1F Living Room corner lamp
        (5.0,  FLOOR_Y[1] + 2.55,  4.2, 0.72, 0.68, 0.52, 8.0),   # 1F Kitchen overhead light
        (17.4, FLOOR_Y[1] + 1.45, 16.4, 0.76, 0.56, 0.28, 7.8),   # 1F Study banker lamp
        (18.0, FLOOR_Y[1] + 2.50,  4.5, 0.62, 0.52, 0.34, 7.8),   # 1F Back Hall sconce
        (5.5,  FLOOR_Y[0] + 2.75,  8.0, 0.64, 0.56, 0.40, 8.8),   # B0 Cellar bulb
        (16.5, FLOOR_Y[0] + 2.75,  6.5, 0.60, 0.64, 0.56, 9.2),   # B0 Garage shop light
        (16.5, FLOOR_Y[0] + 2.75, 14.5, 0.54, 0.50, 0.38, 8.2),   # B0 Garage workbench light
    ]
    add_lamp(2, 0.65, 4.8, 0.65, is_sconce=False)
    add_solid_prop(2, 0.2, 4.4, 1.0, 5.2, 0.65, float(HS_WOOD_FURN), blocks_los=False)
    add_lamp(2, 0.65, 16.6, 0.65, is_sconce=False)
    add_solid_prop(2, 0.2, 16.2, 1.0, 17.0, 0.65, float(HS_WOOD_FURN), blocks_los=False)
    add_lamp(2, 11.0, 0.30, 2.40, is_sconce=True)
    add_lamp(2, 11.0, 17.65, 2.40, is_sconce=True)
    add_lamp(1, 11.5, 15.0, 2.85, is_sconce=True)
    add_lamp(1, 0.75, 16.5, 0.85, is_sconce=False)
    add_solid_prop(1, 0.3, 16.1, 1.1, 16.9, 0.85, float(HS_WOOD_FURN), blocks_los=False)
    add_lamp(1, 17.4, 16.4, 1.06, is_sconce=False)
    add_lamp(0, 5.5, 8.0, 2.85, is_sconce=True)
    add_lamp(0, 16.5, 6.5, 2.85, is_sconce=True)

    # ------------------------------------------------------------------
    # 8. Escape Items (3 items spread across Basement, 1F, 2F)
    # ------------------------------------------------------------------
    items: list[EscapeItem] = []
    if mode == "escape":
        rng = random.Random()
        bsmt_spots = [
            ("BASEMENT FUSE", "GARAGE WORKBENCH", 0, (20.1, FLOOR_Y[0] + 1.16, 13.2)),
            ("BASEMENT FUSE", "CELLAR TABLE",     0, (1.6,  FLOOR_Y[0] + 1.16, 10.6)),
        ]
        f1_spots = [
            ("PADLOCK KEY",   "DINING TABLE",     1, (3.2,  FLOOR_Y[1] + 1.16, 11.6)),
            ("PADLOCK KEY",   "KITCHEN ISLAND",   1, (5.2,  FLOOR_Y[1] + 1.12,  5.2)),
            ("PADLOCK KEY",   "STUDY DESK",       1, (17.2, FLOOR_Y[1] + 1.16, 16.4)),
        ]
        f2_spots = [
            ("BOLT CUTTERS",  "MASTER BEDROOM",   2, (2.7,  FLOOR_Y[2] + 1.14, 15.4)),
            ("BOLT CUTTERS",  "ATTIC TABLE",      2, (17.3, FLOOR_Y[2] + 1.16, 13.6)),
        ]
        for chosen in (rng.choice(bsmt_spots), rng.choice(f1_spots), rng.choice(f2_spots)):
            name, hint, fl, pos_t = chosen
            iv: list[float] = []
            if detailed:
                push_bevel_box(iv, -0.14, 0.0, -0.09, 0.14, 0.16, 0.09, float(HS_ITEM_KEY), mat=2.0, em=0.9, bevel=0.03)
                push_cylinder(iv, 0.0, 0.16, 0.0, 0.24, 0.04, 0.05, float(HS_ITEM_KEY), segments=8, mat=2.0, em=0.9)
            else:
                _push_box(iv, -0.14, 0.0, -0.10, 0.14, 0.18, 0.10, float(HS_ITEM_KEY), mat=2.0, em=0.9, include_bottom=True)
            items.append(EscapeItem(name, hint, fl, np.array(pos_t, dtype=np.float32), False, Mesh(np.array(iv, dtype=np.float32))))

    return Mesh(np.array(v, dtype=np.float32)), colliders, doors, items, room_lights


def build_house_nav(colliders: list[BoxCollider]) -> NavGrid3D:
    """Build the unified 8-way multi-elevation NavGrid3D for The House (used by Stalker & automated tests)."""
    static_cols = [(c.floor, c.x0, c.z0, c.x1, c.z1) for c in colliders]
    nav_stairs = [
        NavStair(
            stair_id=idx,
            name=st.name,
            from_floor=st.from_floor,
            to_floor=st.to_floor,
            x0=float(st.x0),
            x1=float(st.x1),
            z_bot=float(st.z_bot),
            z_top=float(st.z_top),
            y_bot=FLOOR_Y[st.from_floor],
            y_top=FLOOR_Y[st.to_floor],
        )
        for idx, st in enumerate(STAIRS)
    ]
    return NavGrid3D(
        num_floors=3,
        gw=HOUSE_W,
        gd=HOUSE_D,
        floor_ys=FLOOR_Y,
        static_colliders=static_cols,
        stairs=nav_stairs,
        agent_radius=0.29,
        seed_pos=(1, 11.5, 14.5),
    )


def has_3d_house_los(
    sx: float, sy: float, sz: float,
    px: float, py: float, pz: float,
    colliders: list[BoxCollider],
    doors: list[DoorObj],
    ignore_closet_door: DoorObj | None = None,
) -> bool:
    """True 3D line-of-sight across floors & stairwells: sees UP/DOWN open stairs, NEVER through solid floors!"""
    # 1. Exact Floor-Slab Plane Intersection Check (FLOOR 1 slab at y=3.3, FLOOR 2 slab at y=6.7)
    dy = py - sy
    for upper_f in (1, 2):
        slab_y = FLOOR_Y[upper_f] - 0.10
        if (sy - slab_y) * (py - slab_y) < 0.0:
            t = (slab_y - sy) / dy
            ix = sx + (px - sx) * t
            iz = sz + (pz - sz) * t
            in_cutout = False
            for st in STAIRS:
                if st.to_floor == upper_f and st.contains_xz(ix, iz, pad=0.06):
                    in_cutout = True
                    break
            if not in_cutout:
                return False

    # 2. Check 2D walls & closed doors ONLY within the exact parameter interval [t0, t1] spent on each floor!
    for f in range(3):
        y_lo = FLOOR_Y[f]
        y_hi = FLOOR_Y[f] + ROOM_H
        if abs(dy) < 1e-5:
            if not (y_lo - 0.1 <= sy <= y_hi + 0.1):
                continue
            t0, t1 = 0.0, 1.0
        else:
            ta = (y_lo - sy) / dy
            tb = (y_hi - sy) / dy
            if ta > tb:
                ta, tb = tb, ta
            t0 = max(0.0, ta)
            t1 = min(1.0, tb)
            if t0 >= t1:
                continue

        ax, az = sx + (px - sx) * t0, sz + (pz - sz) * t0
        bx, bz = sx + (px - sx) * t1, sz + (pz - sz) * t1
        seg_min_y = min(sy + dy * t0, sy + dy * t1) - y_lo

        for c in colliders:
            if c.floor != f or not c.blocks_los:
                continue
            # Low furniture (couches, tubs, tabletops) does not block high standing eye rays
            if c.max_y < 1.35 and seg_min_y > 1.25:
                continue
            # Tabletop (min_y >= 0.85) does not block looking underneath at a crouched player on the floor
            if c.min_y >= 0.85 and seg_min_y < 0.85:
                continue
            if segment_hits_aabb2d(ax, az, bx, bz, c.x0, c.z0, c.x1, c.z1):
                return False

        for d in doors:
            if d is ignore_closet_door:
                continue
            if d.floor != f or d.open_frac > 0.35:
                continue
            dx0, dz0, dx1, dz1 = d.closed_aabb()
            if segment_hits_aabb2d(ax, az, bx, bz, dx0, dz0, dx1, dz1):
                return False

    return True


def nearest_table_approach(
    tbl: BoxCollider,
    target_x: float,
    target_z: float,
    from_x: float,
    from_z: float,
    nav: NavGrid3D,
    can_stalker_move_flat,
) -> tuple[float, float]:
    """Sample walkable points around all 4 edges of `tbl` and pick the one closest to the player."""
    off = 0.48
    cands: list[tuple[float, float]] = []
    steps_x = max(2, int(math.ceil((tbl.x1 - tbl.x0) / 0.45)))
    for i in range(steps_x + 1):
        xs = tbl.x0 + (tbl.x1 - tbl.x0) * (i / steps_x)
        cands.append((xs, tbl.z0 - off))
        cands.append((xs, tbl.z1 + off))
    steps_z = max(2, int(math.ceil((tbl.z1 - tbl.z0) / 0.45)))
    for i in range(steps_z + 1):
        zs = tbl.z0 + (tbl.z1 - tbl.z0) * (i / steps_z)
        cands.append((tbl.x0 - off, zs))
        cands.append((tbl.x1 + off, zs))

    fy = FLOOR_Y[tbl.floor]
    valid = [(cx, cz) for cx, cz in cands if can_stalker_move_flat(cx, cz, fy)]
    if valid:
        return min(
            valid,
            key=lambda p: math.hypot(p[0] - target_x, p[1] - target_z)
            + 0.15 * math.hypot(p[0] - from_x, p[1] - from_z),
        )
    sc = nav.nearest_walkable(tbl.floor, target_x, target_z)
    wx, _, wz = nav.node_world_pos(sc)
    return wx, wz


def push_player_clear_of_closing_doors(
    px: float,
    pz: float,
    feet_y: float,
    is_crouching: bool,
    fwd_x: float,
    fwd_z: float,
    dt: float,
    doors: list[DoorObj],
    floor: int,
    can_move_no_doors,
    radius: float = 0.31,
) -> tuple[float, float]:
    """Smoothly nudge the player out of a closing doorway so a closing door never pins them in place."""
    safe_off = 0.14 + radius + 0.04  # 0.49m: cleanly outside closed_aabb() + player radius
    for d in doors:
        if d.floor != floor or d.is_open or d.open_frac >= 0.72:
            continue
        if d.axis == "x":
            if d.hinge_x - radius <= px <= d.hinge_x + d.width + radius:
                delta = pz - d.hinge_z
                if abs(delta) < safe_off:
                    if delta > 0.02:
                        side = 1.0
                    elif delta < -0.02:
                        side = -1.0
                    else:
                        side = 1.0 if fwd_z >= 0.0 else -1.0
                    tz = d.hinge_z + side * safe_off
                    if not can_move_no_doors(px, tz, feet_y, is_crouching):
                        tz = d.hinge_z - side * safe_off
                    if can_move_no_doors(px, tz, feet_y, is_crouching):
                        if d.open_frac <= 0.50:
                            pz = tz
                        else:
                            step = min(abs(tz - pz), 5.5 * dt)
                            pz += math.copysign(step, tz - pz)
        else:
            if d.hinge_z - radius <= pz <= d.hinge_z + d.width + radius:
                delta = px - d.hinge_x
                if abs(delta) < safe_off:
                    if delta > 0.02:
                        side = 1.0
                    elif delta < -0.02:
                        side = -1.0
                    else:
                        side = 1.0 if fwd_x >= 0.0 else -1.0
                    tx = d.hinge_x + side * safe_off
                    if not can_move_no_doors(tx, pz, feet_y, is_crouching):
                        tx = d.hinge_x - side * safe_off
                    if can_move_no_doors(tx, pz, feet_y, is_crouching):
                        if d.open_frac <= 0.50:
                            px = tx
                        else:
                            step = min(abs(tx - px), 5.5 * dt)
                            px += math.copysign(step, tx - px)
    return px, pz


def build_ghostface_stalker_mesh(detailed: bool = True) -> Mesh:
    """Faceless Black-Robed Ghostface Stalker: draped hood, pure pitch-black void face (mat=4), silver Bowie knife."""
    v: list[float] = []
    if detailed:
        # Flowing tapered conical black robe skirt + sculpted torso + draped ragged sleeves!
        push_cylinder(v, 0.0, 0.0, 0.0, 1.06, 0.42, 0.28, float(HS_ROBE_BLACK), segments=10, mat=3.0)
        push_cylinder(v, 0.0, 1.02, 0.0, 1.62, 0.28, 0.36, float(HS_ROBE_BLACK), segments=10, mat=3.0)
        # Draped mantle over shoulders
        push_ellipsoid(v, 0.0, 1.56, 0.0, 0.42, 0.14, 0.24, float(HS_ROBE_BLACK), rings=5, sectors=10, mat=3.0)
        # Tapered arms + hanging shredded cloak sleeve strips
        push_tube(v, (-0.36, 1.52, 0.0), (-0.42, 0.86, 0.08), 0.11, 0.07, float(HS_ROBE_BLACK), segments=7, mat=3.0)
        push_tube(v, ( 0.36, 1.52, 0.0), ( 0.43, 1.00, 0.22), 0.11, 0.075, float(HS_ROBE_BLACK), segments=7, mat=3.0)
        _push_tri(v, (0.34, 1.04, 0.18), (0.49, 1.04, 0.18), (0.42, 0.44, 0.06), (0, 0, 1), (0, 0), (1, 0), (0.5, 1), float(HS_ROBE_BLACK), 3.0)
        _push_tri(v, (-0.48, 0.88, 0.10), (-0.34, 0.88, 0.10), (-0.42, 0.36, 0.04), (0, 0, 1), (0, 0), (1, 0), (0.5, 1), float(HS_ROBE_BLACK), 3.0)
        # Gleaming sculpted Bowie hunting knife (grip + crossguard + tapered silver blade)
        push_tube(v, (0.43, 1.00, 0.18), (0.43, 1.00, 0.34), 0.028, 0.025, float(HS_WOOD_FURN), segments=6, mat=3.0)
        _push_box(v, 0.40, 0.94, 0.33, 0.46, 1.06, 0.36, float(HS_MACHETE), mat=2.0)
        _push_tri(v, (0.425, 0.96, 0.36), (0.425, 1.04, 0.36), (0.425, 1.01, 0.84), (-1, 0, 0), (0, 0), (1, 0), (0.5, 1), float(HS_MACHETE), 2.0)
        _push_tri(v, (0.435, 1.04, 0.36), (0.435, 0.96, 0.36), (0.435, 1.01, 0.84), (1, 0, 0), (0, 0), (1, 0), (0.5, 1), float(HS_MACHETE), 2.0)
        # Curved Sculpted Pointed Ghostface Hood enclosing pure abyssal void face!
        push_cylinder(v, 0.0, 1.58, -0.02, 2.02, 0.24, 0.22, float(HS_ROBE_BLACK), segments=10, mat=3.0, cap_top=True)
        push_tube(v, (0.0, 1.98, -0.02), (0.0, 2.26, -0.28), 0.18, 0.02, float(HS_ROBE_BLACK), segments=8, mat=3.0)
        # Deep hood side cowls framing the pitch-black void
        _push_box(v, -0.23, 1.60, -0.18, -0.15, 2.02, 0.22, float(HS_ROBE_BLACK), mat=3.0)
        _push_box(v,  0.15, 1.60, -0.18,  0.23, 2.02, 0.22, float(HS_ROBE_BLACK), mat=3.0)
        _push_quad(v, (-0.16, 1.62, 0.16), (0.16, 1.62, 0.16), (0.16, 1.98, 0.16), (-0.16, 1.98, 0.16),
                   (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(HS_ROBE_BLACK), 4.0)
    else:
        _push_box(v, -0.30, 0.00, -0.22,  0.30, 1.00, 0.22, float(HS_ROBE_BLACK), mat=3.0)
        _push_box(v, -0.34, 0.96, -0.20,  0.34, 1.62, 0.20, float(HS_ROBE_BLACK), mat=3.0)
        _push_box(v, -0.50, 0.78, -0.15, -0.32, 1.58, 0.15, float(HS_ROBE_BLACK), mat=3.0)
        _push_box(v,  0.32, 0.92, -0.14,  0.50, 1.58, 0.22, float(HS_ROBE_BLACK), mat=3.0)
        _push_tri(v, (0.34, 0.92, 0.18), (0.48, 0.92, 0.18), (0.42, 0.48, 0.06), (0, 0, 1), (0, 0), (1, 0), (0.5, 1), float(HS_ROBE_BLACK), 3.0)
        _push_tri(v, (-0.48, 0.78, 0.12), (-0.34, 0.78, 0.12), (-0.40, 0.38, 0.04), (0, 0, 1), (0, 0), (1, 0), (0.5, 1), float(HS_ROBE_BLACK), 3.0)
        _push_box(v, 0.40, 0.96, 0.20, 0.45, 1.04, 0.34, float(HS_WOOD_FURN), mat=3.0)
        _push_box(v, 0.41, 0.97, 0.34, 0.44, 1.03, 0.78, float(HS_MACHETE), float(HS_MACHETE), mat=2.0)
        _push_box(v, -0.21, 1.60, -0.22,  0.21, 2.02, -0.14, float(HS_ROBE_BLACK), mat=3.0)
        _push_box(v, -0.22, 1.60, -0.20, -0.15, 2.02,  0.21, float(HS_ROBE_BLACK), mat=3.0)
        _push_box(v,  0.15, 1.60, -0.20,  0.22, 2.02,  0.21, float(HS_ROBE_BLACK), mat=3.0)
        _push_box(v, -0.22, 1.98, -0.20,  0.22, 2.08,  0.22, float(HS_ROBE_BLACK), mat=3.0)
        _push_tri(v, (-0.20, 2.06, -0.18), (0.20, 2.06, -0.18), (0.0, 2.22, -0.26), (0, 0.5, -1), (0, 0), (1, 0), (0.5, 1), float(HS_ROBE_BLACK), 3.0)
        _push_tri(v, (-0.20, 2.06, 0.20), (0.20, 2.06, 0.20), (0.0, 2.22, -0.26), (0, 0.8, 0.5), (0, 0), (1, 0), (0.5, 1), float(HS_ROBE_BLACK), 3.0)
        _push_quad(v, (-0.15, 1.62, 0.14), (0.15, 1.62, 0.14), (0.15, 1.98, 0.14), (-0.15, 1.98, 0.14),
                   (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(HS_ROBE_BLACK), 4.0)
    return Mesh(np.array(v, dtype=np.float32))


def build_lighter_meshes(detailed: bool = True) -> tuple[Mesh, Mesh, Mesh]:
    """Build 3D first-person Flip-Top Zippo Metal Lighter: (body_mesh, hinged_lid_mesh, flame_mesh)."""
    bv: list[float] = []
    if detailed:
        push_bevel_box(bv, -0.042, -0.10, -0.018, 0.042, 0.015, 0.018, float(HS_LIGHTER_METAL), bevel=0.006, mat=1.0)
        push_cylinder(bv, 0.0, 0.015, 0.0, 0.050, 0.016, 0.015, float(HS_LIGHTER_METAL), segments=10, mat=1.0)
        push_cylinder(bv, 0.030, 0.016, 0.0, 0.042, 0.010, 0.010, float(HS_ITEM_KEY), segments=10, mat=1.0)
    else:
        _push_box(bv, -0.042, -0.10, -0.018, 0.042, 0.015, 0.018, float(HS_LIGHTER_METAL), mat=1.0, include_bottom=True)
        _push_box(bv, -0.022, 0.015, -0.013, 0.022, 0.050, 0.013, float(HS_LIGHTER_METAL), mat=1.0)
        _push_box(bv,  0.024, 0.015, -0.010, 0.038, 0.042, 0.010, float(HS_ITEM_KEY), mat=1.0)
    lv: list[float] = []
    if detailed:
        push_bevel_box(lv, 0.0, 0.0, -0.019, 0.084, 0.048, 0.019, float(HS_LIGHTER_METAL), bevel=0.008, mat=1.0)
    else:
        _push_box(lv, 0.0, 0.0, -0.019, 0.084, 0.048, 0.019, float(HS_LIGHTER_METAL), mat=1.0, include_bottom=True)
    fv: list[float] = []
    fw, fh = 0.032, 0.068
    _push_quad(fv, (-fw, 0.0, 0.0), (fw, 0.0, 0.0), (fw, fh, 0.0), (-fw, fh, 0.0),
               (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(HS_FLAME), 1.0, em=2.0)
    _push_quad(fv, (0.0, 0.0, -fw), (0.0, 0.0, fw), (0.0, fh, fw), (0.0, fh, -fw),
               (1, 0, 0), (0, 0), (1, 0), (1, 1), (0, 1), float(HS_FLAME), 1.0, em=2.0)
    return Mesh(np.array(bv, dtype=np.float32)), Mesh(np.array(lv, dtype=np.float32)), Mesh(np.array(fv, dtype=np.float32))


def _draw_house_osd(
    surf: pygame.Surface,
    elapsed: float,
    settings: AppSettings,
    mode: str,
    room_name: str,
    room_toast_t: float,
    lighter_on: bool,
    crouching: bool,
    hiding_status: str,
    stamina: float,
    items_found: int,
    time_left: float,
    exit_unlocked: bool,
    prompt_text: str,
    banner_text: str,
    banner_timer: float,
    state: str,
    fonts: dict,
    debug_fly: bool = False,
    debug_bright: bool = False,
    player_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    debug_info: str = "",
    fps: float = 60.0,
) -> None:
    """Minimalist Puppet Combo VHS HUD — clean, unobtrusive, zero clutter."""
    surf.fill((0, 0, 0, 0))
    w, h = surf.get_size()
    f_xl, f_lg, f_md, f_sm = fonts["xl"], fonts["lg"], fonts["md"], fonts["sm"]

    white = (238, 238, 230)
    dim = (182, 186, 178)
    red = (238, 52, 46)
    amber = (244, 196, 98)
    green = (156, 234, 162)
    cyan = (118, 238, 224)
    shadow = (6, 8, 10)

    def draw_txt(font, text: str, x: int, y: int, col):
        surf.blit(font.render(text, False, shadow), (x + 1, y + 1))
        surf.blit(font.render(text, False, col), (x, y))

    if state in ("dead", "won"):
        bg = pygame.Surface((w, h), pygame.SRCALPHA)
        bg.fill((14, 10, 14, 218) if state == "dead" else (10, 16, 14, 200))
        surf.blit(bg, (0, 0))
        t1 = "TAPE TERMINATED // CAUGHT" if state == "dead" else "ESCAPED THE HOUSE"
        t2 = f"TIME: {int(elapsed // 60):02d}:{int(elapsed % 60):02d}   MODE: {'ESCAPE' if mode == 'escape' else 'SURVIVE'}"
        t3 = "[R] TRY AGAIN       [ESC] RETURN TO BEDROOM"
        draw_txt(f_xl, t1, (w - f_xl.size(t1)[0]) // 2, h // 2 - 42, red if state == "dead" else green)
        draw_txt(f_md, t2, (w - f_md.size(t2)[0]) // 2, h // 2 + 4, white)
        draw_txt(f_md, t3, (w - f_md.size(t3)[0]) // 2, h // 2 + 38, amber)
        return

    # Minimal VHS PLAY indicator & quiet objective counter
    draw_txt(f_md, "PLAY >", 24, 18, white)
    if mode == "escape":
        obj = "FRONT DOOR UNLOCKED" if exit_unlocked else f"ITEMS {items_found}/3"
        draw_txt(f_sm, obj, 24, 34, green if exit_unlocked else dim)
    else:
        obj = "FRONT DOOR UNLOCKED" if exit_unlocked else f"{int(time_left // 60):02d}:{int(time_left % 60):02d}"
        draw_txt(f_sm, obj, 24, 34, green if exit_unlocked else amber)

    if debug_fly:
        btag = "ON" if debug_bright else "OFF"
        draw_txt(f_md, f"[DEBUG FLY]  BRIGHT(B): {btag}  FPS: {int(fps)}", 24, 52, cyan)
        draw_txt(f_sm, f"POS: ({player_pos[0]:.1f}, {player_pos[1]:.1f}, {player_pos[2]:.1f})  {debug_info}", 24, 68, white)

    # Tiny reticle dot & contextual interact prompt
    pygame.draw.rect(surf, (235, 232, 220, 130), (w // 2 - 1, h // 2 - 1, 2, 2))
    if prompt_text:
        draw_txt(f_md, prompt_text, (w - f_md.size(prompt_text)[0]) // 2, h // 2 + 18, amber)

    # Hiding stealth warning / confirmation (only while hiding!)
    if hiding_status:
        h_col = red if "SHUT IT" in hiding_status else green
        draw_txt(f_md, hiding_status, (w - f_md.size(hiding_status)[0]) // 2, h - 68, h_col)

    if banner_timer > 0.0 and banner_text:
        draw_txt(f_md, banner_text, (w - f_md.size(banner_text)[0]) // 2, h - 48, amber)

    # Minimal bottom-left room name (fades softly when idle, stays visible while crouching)
    if room_toast_t > 0.0 or crouching or debug_fly:
        pose_s = "  [CROUCH]" if crouching else ""
        draw_txt(f_sm, f"{room_name}{pose_s}", 24, h - 24, dim)

    # Subtle stamina sliver bottom-right ONLY while draining
    if stamina < 98.0:
        bx, by = w - 108, h - 22
        pygame.draw.rect(surf, (10, 10, 12, 165), (bx - 1, by - 1, 84, 6))
        pygame.draw.rect(surf, amber if stamina > 25.0 else red, (bx, by, int(82 * stamina / 100.0), 4))


def run_house(
    display: DisplayManager,
    post: PostProcessor,
    settings: AppSettings,
    audio: SoundBank,
    mode: str = "escape",
) -> str:
    """Run Tape 03: The House (Coherent 3-Story Granny Manor + Unified 3D A* Ghostface Stalker)."""
    settings.apply_game_default_filter(1)  # Signature Reworked Puppet Combo VHS filter
    pygame.display.set_caption("TAPE 03: THE HOUSE")
    pygame.mouse.set_visible(False)
    pygame.event.set_grab(True)
    pygame.mouse.get_rel()

    tex_layers = build_house_textures()
    tex_array = create_texture_array(tex_layers)
    world_mesh, colliders, doors, items, room_lights = build_house_world(mode, detailed=settings.detailed_models)
    stalker_mesh = build_ghostface_stalker_mesh(detailed=settings.detailed_models)
    lighter_body, lighter_lid, lighter_flame = build_lighter_meshes(detailed=settings.detailed_models)
    nav = build_house_nav(colliders)
    shader = compile_shader_program(WORLD_VERT_SRC, HOUSE_FRAG_SRC)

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
    u_l_on = glGetUniformLocation(shader, "uLighterOn")
    u_l_pow = glGetUniformLocation(shader, "uLighterPower")
    u_l_pos = glGetUniformLocation(shader, "uLighterPos")
    u_num_lights = glGetUniformLocation(shader, "uNumLights")
    u_dither = glGetUniformLocation(shader, "uDitherLevels")
    u_amb_boost = glGetUniformLocation(shader, "uAmbientBoost")

    glUniform1i(u_num_lights, len(room_lights))
    for i, (lx, ly, lz, cr, cg, cb, lr) in enumerate(room_lights):
        glUniform3f(glGetUniformLocation(shader, f"uLightPos[{i}]"), lx, ly, lz)
        glUniform3f(glGetUniformLocation(shader, f"uLightCol[{i}]"), cr, cg, cb)
        glUniform1f(glGetUniformLocation(shader, f"uLightRange[{i}]"), lr)

    ident = identity_matrix()

    audio.stop_all()
    audio.start_loop("terror_heartbeat", volume=0.0, muted=settings.muted)
    audio.start_loop("chase_dbd", volume=0.0, muted=settings.muted)

    fonts = {
        "xl": pygame.font.SysFont("consolas", 24, bold=True),
        "lg": pygame.font.SysFont("consolas", 18, bold=True),
        "md": pygame.font.SysFont("consolas", 13, bold=True),
        "sm": pygame.font.SysFont("consolas", 11, bold=False),
    }

    pause_menu = PauseMenu(
        "TAPE 03: THE HOUSE",
        [
            ("WASD / MOUSE", "Move / Look Around"),
            ("SHIFT", "Sprint (Makes Noise)"),
            ("C / CTRL", "Crouch / Hide Under Furniture"),
            ("F / RMB", "Open / Shut Lighter"),
            ("E / LMB", "Open Doors / Take Items"),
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

    def current_floor_for_y(fy: float) -> int:
        return 0 if fy < 1.7 else (1 if fy < 5.1 else 2)

    def floor_y_at(x: float, z: float, cur_fy: float) -> float:
        for st in STAIRS:
            if st.contains_xz(x, z, pad=0.18):
                sh = st.height_at(z)
                if abs(sh - cur_fy) < 1.25:
                    return sh
        return FLOOR_Y[current_floor_for_y(cur_fy)]

    def table_under_player(x: float, z: float, floor: int) -> BoxCollider | None:
        """Return the crawl-table/bed collider if player is tucked underneath it."""
        for c in colliders:
            if c.floor == floor and c.min_y >= 0.85:
                if c.x0 - 0.16 <= x <= c.x1 + 0.16 and c.z0 - 0.16 <= z <= c.z1 + 0.16:
                    return c
        return None

    def closed_closet_hiding(x: float, z: float, floor: int) -> DoorObj | None:
        for d in doors:
            if d.is_closet and d.floor == floor and d.closet_box is not None and d.open_frac < 0.35:
                x0, z0, x1, z1 = d.closet_box
                if x0 <= x <= x1 and z0 <= z <= z1:
                    return d
        return None

    def can_move_to(
        x: float,
        z: float,
        fy: float,
        is_crouching: bool,
        radius: float = 0.31,
        ignore_doors: bool = False,
        cur_pos: tuple[float, float] | None = None,
    ) -> bool:
        if x < 0.28 or x > HOUSE_W - 0.28 or z < 0.28 or z > HOUSE_D - 0.28:
            return False
        on_stair = None
        for st in STAIRS:
            if st.contains_xz(x, z, pad=0.06) and abs(st.height_at(z) - fy) < 1.1:
                on_stair = st
                break
        fl = current_floor_for_y(fy)
        head_rel = (CROUCH_EYE + 0.12) if is_crouching else (STAND_EYE + 0.16)
        if on_stair is None:
            for st in STAIRS:
                if st.to_floor == fl and st.contains_xz(x, z, pad=-0.04):
                    if abs(z - st.z_top) > 0.75:
                        return False
        for c in colliders:
            if c.floor != fl:
                continue
            if is_crouching and c.min_y >= 0.85:
                continue
            if head_rel <= c.min_y:
                continue
            if (x + radius > c.x0) and (x - radius < c.x1) and (z + radius > c.z0) and (z - radius < c.z1):
                return False
        if not ignore_doors:
            for d in doors:
                if d.floor != fl or d.open_frac > 0.45:
                    continue
                dx0, dz0, dx1, dz1 = d.closed_aabb()
                if (x + radius > dx0) and (x - radius < dx1) and (z + radius > dz0) and (z - radius < dz1):
                    if cur_pos is not None:
                        cx0, cz0 = cur_pos
                        if (cx0 + radius > dx0) and (cx0 - radius < dx1) and (cz0 + radius > dz0) and (cz0 - radius < dz1):
                            # Already overlapping this closed door: allow moving strictly further away from its plane!
                            if d.axis == "x" and abs(z - d.hinge_z) > abs(cz0 - d.hinge_z) + 1e-5:
                                continue
                            if d.axis != "x" and abs(x - d.hinge_x) > abs(cx0 - d.hinge_x) + 1e-5:
                                continue
                    return False
        return True

    def can_stalker_move_flat(x: float, z: float, fy: float) -> bool:
        return can_move_to(x, z, fy, False, radius=0.28, ignore_doors=True)

    rng = random.Random()
    px, feet_y, pz = 5.2, FLOOR_Y[2], 3.5
    cam_y = feet_y + STAND_EYE
    yaw, pitch = 0.0, 0.0
    bob_phase = step_accum = 0.0
    crouch_toggled = False
    crouch_blend = 0.0
    stamina = 100.0
    exhausted = False
    lighter_on = True
    lid_open = 1.0
    lighter_sway_x = lighter_sway_y = 0.0

    items_found = 0
    time_left = TIMED_DURATION
    exit_unlocked = False
    banner_text = "FIND 3 ESCAPE ITEMS TO UNLOCK THE FRONT DOOR" if mode == "escape" else "SURVIVE 3:00 — SHUT LIGHTER [F] WHEN HIDING"
    banner_timer = 4.2
    last_room_name = _room_name_at(2, px, pz)
    room_toast_t = 3.0
    debug_fly = debug_bright = False

    # Unified 3D Stalker Navigator (spawns deep in Basement Garage away from player start)
    st_cell = nav.nearest_walkable(*STALKER_SPAWN)
    sx0, sy0, sz0 = nav.node_world_pos(st_cell)
    stalker = NavAgent3D(sx0, sy0, sz0, yaw=STALKER_SPAWN_YAW, radius=0.29, turn_rate=7.4)
    st_state = "patrol"  # patrol | investigate | chase | search
    st_search_timer = 0.0
    st_lost_los_timer = 0.0
    st_step_accum = 0.0
    st_alert_cd = 0.0
    st_whisper_cd = 3.0
    st_crouch_reach = 0.0   # Dips down smoothly when grabbing a detected player under a table!
    st_saw_under_table = False
    st_last_known: tuple[int, float, float] | None = None
    st_saw_open_timer = 0.0
    st_saw_closet: DoorObj | None = None
    chase_music_vol = terror_vol = 0.0
    state = "playing"
    jumpscare_timer = 0.0
    glitch_burst = 0.40

    def reset_run() -> None:
        nonlocal px, feet_y, pz, cam_y, yaw, pitch, bob_phase, step_accum, crouch_toggled, crouch_blend
        nonlocal stamina, exhausted, lighter_on, lid_open, items_found, time_left, exit_unlocked
        nonlocal banner_text, banner_timer, last_room_name, room_toast_t, debug_fly, debug_bright
        nonlocal st_state, st_search_timer, st_lost_los_timer, st_step_accum, st_whisper_cd
        nonlocal st_alert_cd, st_crouch_reach, st_saw_under_table, st_last_known, st_saw_open_timer
        nonlocal st_saw_closet, chase_music_vol, terror_vol, state, jumpscare_timer, glitch_burst
        px, feet_y, pz = 5.2, FLOOR_Y[2], 3.5
        cam_y = feet_y + STAND_EYE
        yaw = pitch = bob_phase = step_accum = crouch_blend = 0.0
        crouch_toggled = exhausted = exit_unlocked = debug_fly = debug_bright = False
        stamina = 100.0
        lighter_on = True
        lid_open = 1.0
        items_found = 0
        time_left = TIMED_DURATION
        for it in items:
            it.collected = False
        for d in doors:
            d.is_open = False
            d.open_frac = 0.0
            if d.is_exit:
                d.locked = True
        banner_text = "FIND 3 ESCAPE ITEMS TO UNLOCK THE FRONT DOOR" if mode == "escape" else "SURVIVE 3:00 — SHUT LIGHTER [F] WHEN HIDING"
        banner_timer = 4.2
        last_room_name = _room_name_at(2, px, pz)
        room_toast_t = 3.0
        sc = nav.nearest_walkable(*STALKER_SPAWN)
        stalker.reset_at(*nav.node_world_pos(sc), yaw=STALKER_SPAWN_YAW)
        st_state = "patrol"
        st_search_timer = st_lost_los_timer = st_step_accum = st_alert_cd = st_crouch_reach = 0.0
        st_saw_under_table = False
        st_last_known = None
        st_saw_open_timer = 0.0
        st_saw_closet = None
        st_whisper_cd = 3.0
        chase_music_vol = terror_vol = jumpscare_timer = 0.0
        state = "playing"
        glitch_burst = 0.40
        pygame.mouse.set_visible(False)
        pygame.event.set_grab(True)
        pygame.mouse.get_rel()

    def alert_stalker_sound(src_x: float, src_y: float, src_z: float, noise_rad: float) -> None:
        nonlocal st_state, st_search_timer, st_last_known, st_lost_los_timer
        if debug_fly or state != "playing":
            return
        d3 = math.sqrt((stalker.x - src_x) ** 2 + ((stalker.y - src_y) * 1.35) ** 2 + (stalker.z - src_z) ** 2)
        if d3 <= noise_rad:
            src_fl = current_floor_for_y(src_y)
            if st_state == "chase" and st_lost_los_timer > 0.15:
                # Update ONLY to the sound snapshot coordinates — never track player silently afterward!
                st_last_known = (src_fl, src_x, src_z)
                stalker.set_goal(nav, src_fl, src_x, src_z, force=True)
                st_lost_los_timer = min(st_lost_los_timer, 1.5)
            elif st_state != "chase":
                st_state = "investigate"
                st_last_known = (src_fl, src_x, src_z)
                stalker.set_goal(nav, src_fl, src_x, src_z, force=True)
                st_search_timer = 4.2

    def toggle_debug_fly() -> None:
        nonlocal debug_fly, debug_bright, px, feet_y, pz, cam_y
        debug_fly = not debug_fly
        if not debug_fly:
            debug_bright = False
            px = max(0.8, min(HOUSE_W - 0.8, px))
            pz = max(0.8, min(HOUSE_D - 0.8, pz))
            feet_y = FLOOR_Y[current_floor_for_y(cam_y - STAND_EYE)]
            if not can_move_to(px, pz, feet_y, False):
                c_safe = nav.nearest_walkable(current_floor_for_y(feet_y), px, pz)
                px, feet_y, pz = nav.node_world_pos(c_safe)
            cam_y = feet_y + STAND_EYE

    clock = pygame.time.Clock()
    elapsed = 0.0
    outcome = "launcher"
    running = True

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
                audio.duck_all_loops(0.14, settings.muted)
                win_w, win_h = display.size
                pause_menu.draw(post.overlay.surface, display, settings, debug_fly)
                post.present(win_w, win_h, elapsed, settings, static_intensity=0.0, glitch_burst=0.0, overlay_only=False)
                pygame.display.flip()
                continue

            elapsed += dt
            glitch_burst = max(0.0, glitch_burst - dt * 1.8)
            banner_timer = max(0.0, banner_timer - dt)
            room_toast_t = max(0.0, room_toast_t - dt)
            st_alert_cd = max(0.0, st_alert_cd - dt)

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
                        glitch_burst = 0.25
                    elif settings.dev_mode and event.key == pygame.K_p:
                        settings.cycle_resolution()
                    elif settings.dev_mode and event.key in (pygame.K_n, pygame.K_F3) and state == "playing":
                        audio.play_oneshot("menu_select", 0.7, settings.muted)
                        toggle_debug_fly()
                    elif settings.dev_mode and event.key == pygame.K_b and debug_fly and state == "playing":
                        debug_bright = not debug_bright
                    elif event.key == pygame.K_c and state == "playing" and not debug_fly:
                        crouch_toggled = not crouch_toggled
                    elif event.key == pygame.K_f and state == "playing":
                        lighter_on = not lighter_on
                        audio.play_oneshot("lighter_open" if lighter_on else "lighter_close", 0.92, settings.muted)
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
                        lighter_on = not lighter_on
                        audio.play_oneshot("lighter_open" if lighter_on else "lighter_close", 0.92, settings.muted)

            if not running:
                break

            win_w, win_h = display.size
            keys = pygame.key.get_pressed()
            lid_open += ((1.0 if lighter_on else 0.0) - lid_open) * min(1.0, dt * 16.0)
            for d in doors:
                d.open_frac += ((1.0 if d.is_open else 0.0) - d.open_frac) * min(1.0, dt * 7.5)

            prompt_text = ""
            hiding_status = ""
            under_tbl: BoxCollider | None = None
            hiding_closet: DoorObj | None = None
            crouching = False
            look_dir = np.array([math.cos(pitch) * math.cos(yaw), math.sin(pitch), math.cos(pitch) * math.sin(yaw)], dtype=np.float32)

            if state == "playing":
                dx, dy = pygame.mouse.get_rel()
                yaw += dx * 0.0022
                pitch = max(-1.42, min(1.42, pitch - dy * 0.0022))
                lighter_sway_x = max(-0.04, min(0.04, lighter_sway_x * (1.0 - min(1.0, dt * 9.0)) - dx * 0.00022))
                lighter_sway_y = max(-0.04, min(0.04, lighter_sway_y * (1.0 - min(1.0, dt * 9.0)) + dy * 0.00022))
                look_dir = np.array([math.cos(pitch) * math.cos(yaw), math.sin(pitch), math.cos(pitch) * math.sin(yaw)], dtype=np.float32)

                wants_sprint = bool(keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT])
                hold_crouch = bool(keys[pygame.K_LCTRL] or keys[pygame.K_RCTRL])
                right_x, right_z = -math.sin(yaw), math.cos(yaw)

                if debug_fly:
                    fly_spd = (22.0 if wants_sprint else 10.5) * dt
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
                    if keys[pygame.K_LCTRL] or keys[pygame.K_c]:
                        vy -= 1.0
                    vlen = math.sqrt(vx * vx + vy * vy + vz * vz)
                    if vlen > 1e-5:
                        px += (vx / vlen) * fly_spd
                        cam_y += (vy / vlen) * fly_spd
                        pz += (vz / vlen) * fly_spd
                    feet_y = cam_y - STAND_EYE
                else:
                    fl_p = current_floor_for_y(feet_y)
                    under_tbl = table_under_player(px, pz, fl_p)
                    hiding_closet = closed_closet_hiding(px, pz, fl_p)
                    crouching = crouch_toggled or hold_crouch or (under_tbl is not None)
                    crouch_blend += ((1.0 if crouching else 0.0) - crouch_blend) * min(1.0, dt * 11.0)

                    if hiding_closet is not None:
                        hiding_status = "LIGHTER LIT — SHUT IT! [F]" if lighter_on else "HIDDEN IN CLOSET"
                    elif under_tbl is not None:
                        hiding_status = "LIGHTER LIT — SHUT IT! [F]" if lighter_on else "HIDDEN UNDER FURNITURE"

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

                    sprinting = wants_sprint and (not crouching) and (mlen > 0.0) and (not exhausted) and (stamina > 0.0)
                    if sprinting:
                        stamina = max(0.0, stamina - 23.0 * dt)
                        if stamina <= 0.0:
                            exhausted = True
                    else:
                        stamina = min(100.0, stamina + (14.0 if mlen > 0 else 20.0) * dt)
                        if exhausted and stamina >= 22.0:
                            exhausted = False

                    spd = (4.65 if sprinting else (1.75 if crouching else 3.00)) * dt
                    moved = False
                    if mlen > 0.0:
                        vx, vz = (mx / mlen) * spd, (mz / mlen) * spd
                        if can_move_to(px + vx, pz, feet_y, crouching, cur_pos=(px, pz)):
                            px += vx; moved = True
                        if can_move_to(px, pz + vz, feet_y, crouching, cur_pos=(px, pz)):
                            pz += vz; moved = True
                    px, pz = push_player_clear_of_closing_doors(
                        px, pz, feet_y, crouching, fwd_x, fwd_z, dt, doors,
                        current_floor_for_y(feet_y),
                        lambda nx, nz, fy, cr: can_move_to(nx, nz, fy, cr, ignore_doors=True),
                    )
                    feet_y = floor_y_at(px, pz, feet_y)
                    fl_p = current_floor_for_y(feet_y)
                    under_tbl = table_under_player(px, pz, fl_p)
                    hiding_closet = closed_closet_hiding(px, pz, fl_p)
                    if mlen > 0.0 and moved:
                        bob_phase += dt * (11.5 if sprinting else (5.0 if crouching else 7.8))
                        step_accum += dt * (2.8 if sprinting else (1.0 if crouching else 1.75))
                        if step_accum >= 1.0:
                            step_accum -= 1.0
                            surf_s = "step_concrete" if fl_p == 0 else ("step_carpet" if crouching else "step_wood")
                            audio.play_oneshot(surf_s, 0.72 if sprinting else (0.14 if crouching else 0.42), settings.muted)
                            if sprinting:
                                alert_stalker_sound(px, feet_y, pz, 14.5)
                            elif not crouching:
                                alert_stalker_sound(px, feet_y, pz, 5.5)

                    eye_rel = STAND_EYE * (1.0 - crouch_blend) + CROUCH_EYE * crouch_blend
                    cam_y = feet_y + eye_rel + math.sin(bob_phase) * (0.042 if (moved and not crouching) else (0.015 if moved else 0.0))

                # Room name toast on room change
                cur_rm = _room_name_at(current_floor_for_y(feet_y), px, pz)
                if cur_rm != last_room_name:
                    last_room_name = cur_rm
                    room_toast_t = 2.6

                # Timed mode countdown & auto-unlock
                if mode == "timed" and not exit_unlocked and not debug_fly:
                    time_left = max(0.0, time_left - dt)
                    if time_left <= 0.0:
                        exit_unlocked = True
                        for d in doors:
                            if d.is_exit:
                                d.locked = False
                        audio.play_oneshot("deadbolt_unlock", 0.95, settings.muted)
                        banner_text = "SUNRISE — FRONT DOOR UNLOCKED!"
                        banner_timer = 5.5

                # Interactions (Escape Items & Doors)
                cam_p = np.array([px, cam_y, pz], dtype=np.float32)
                near_item: EscapeItem | None = None
                best_id = 2.45
                for it in items:
                    if it.collected:
                        continue
                    to_i = it.pos - cam_p
                    di = float(np.linalg.norm(to_i))
                    if di < best_id and float(np.dot(look_dir, to_i / max(di, 1e-5))) > 0.60:
                        best_id = di; near_item = it

                near_door: DoorObj | None = None
                if near_item is None:
                    best_dd = 2.65
                    for d in doors:
                        to_d = d.center_pos() - cam_p
                        dd = float(np.linalg.norm(to_d))
                        if dd < best_dd and float(np.dot(look_dir, to_d / max(dd, 1e-5))) > 0.62:
                            best_dd = dd; near_door = d

                if near_item is not None:
                    prompt_text = f"[E] TAKE {near_item.name}"
                elif near_door is not None:
                    if near_door.is_exit:
                        prompt_text = "[E] ESCAPE OUT FRONT DOOR" if not near_door.locked else "FRONT DOOR LOCKED"
                    else:
                        prompt_text = f"[E] {'CLOSE' if near_door.is_open else 'OPEN'} {near_door.name.upper()}"

                if interact_pressed:
                    if near_item is not None:
                        near_item.collected = True
                        items_found += 1
                        audio.play_oneshot("item_pickup", 0.95, settings.muted)
                        if items_found >= 3:
                            exit_unlocked = True
                            for d in doors:
                                if d.is_exit:
                                    d.locked = False
                            audio.play_oneshot("deadbolt_unlock", 0.95, settings.muted)
                            banner_text = "ALL 3 ITEMS FOUND — FRONT DOOR UNLOCKED!"
                            banner_timer = 5.0
                        else:
                            banner_text = f"FOUND {near_item.name} ({items_found}/3)"
                            banner_timer = 3.2
                    elif near_door is not None:
                        if near_door.is_exit:
                            if not near_door.locked:
                                state = "won"
                                audio.play_oneshot("door_creak", 0.95, settings.muted)
                                pygame.event.set_grab(False)
                                pygame.mouse.set_visible(True)
                            else:
                                audio.play_oneshot("menu_move", 0.6, settings.muted)
                                banner_text = f"LOCKED — NEED {3 - items_found} MORE ITEMS" if mode == "escape" else f"LOCKED — SURVIVE {int(time_left // 60):02d}:{int(time_left % 60):02d}"
                                banner_timer = 2.4
                        else:
                            near_door.is_open = not near_door.is_open
                            audio.play_oneshot("door_creak", 0.82, settings.muted)
                            alert_stalker_sound(px, feet_y, pz, 9.5)

                # ----------------------------------------------------------
                # Unified 3D Multi-Elevation Stalker AI (True LKP Memory + Stair LOS + Table Catch!)
                # ----------------------------------------------------------
                if state == "playing":
                    st_eye_y = stalker.y + 1.76
                    dist_3d = math.sqrt((px - stalker.x) ** 2 + (feet_y - stalker.y) ** 2 + (pz - stalker.z) ** 2)
                    dist_xz = math.hypot(px - stalker.x, pz - stalker.z)
                    p_fl = current_floor_for_y(feet_y)
                    st_saw_open_timer = max(0.0, st_saw_open_timer - dt)

                    sees_player = False
                    if not debug_fly:
                        if hiding_closet is not None:
                            los_cl = has_3d_house_los(
                                stalker.x, st_eye_y, stalker.z,
                                px, cam_y, pz, colliders, doors,
                                ignore_closet_door=hiding_closet,
                            )
                            # Detected inside a closed closet ONLY if lighter is visible through slats OR Stalker just saw you slip inside!
                            if ((lighter_on and dist_3d < 9.0) or (st_saw_open_timer > 0.0 and dist_3d < 10.0) or (st_saw_closet is hiding_closet and dist_3d < 6.0)) and los_cl:
                                sees_player = True
                                st_saw_closet = hiding_closet
                        elif under_tbl is not None:
                            los_ok = has_3d_house_los(stalker.x, st_eye_y, stalker.z, px, cam_y, pz, colliders, doors)
                            # Detected under furniture ONLY if lighter is lit OR Stalker already saw you crawl under with clear LOS!
                            if ((lighter_on and dist_3d < 9.5) or ((st_saw_under_table or st_saw_open_timer > 0.0) and dist_3d < 12.0)) and los_ok:
                                sees_player = True
                                st_saw_under_table = True
                        else:
                            st_saw_under_table = False
                            st_saw_closet = None
                            vis_r = 16.5 if lighter_on else (5.0 if crouching else 9.6)
                            if dist_3d < vis_r:
                                st_fx, st_fz = math.sin(stalker.yaw), math.cos(stalker.yaw)
                                # 3D forward cone (lets Stalker spot you cleanly UP or DOWN an open staircase!)
                                horiz_dot = (st_fx * (px - stalker.x) + st_fz * (pz - stalker.z)) / max(dist_xz, 1e-4)
                                in_cone = (horiz_dot > 0.18) or (dist_3d < 2.8)
                                if in_cone and has_3d_house_los(stalker.x, st_eye_y, stalker.z, px, cam_y, pz, colliders, doors):
                                    sees_player = True
                                    st_saw_open_timer = 1.2

                    if sees_player:
                        if st_state != "chase":
                            st_state = "chase"
                            if st_alert_cd <= 0.0:
                                audio.play_oneshot("detect_piano", 1.0, settings.muted)
                                glitch_burst = max(glitch_burst, 0.35)
                                st_alert_cd = 6.0
                        st_lost_los_timer = 0.0
                        if under_tbl is not None:
                            gx_t, gz_t = nearest_table_approach(under_tbl, px, pz, stalker.x, stalker.z, nav, can_stalker_move_flat)
                            st_last_known = (p_fl, gx_t, gz_t)
                            stalker.set_goal(nav, p_fl, gx_t, gz_t)
                        else:
                            st_last_known = (p_fl, px, pz)
                            stalker.set_goal(nav, p_fl, px, pz)
                    elif st_state == "chase":
                        st_lost_los_timer += dt
                        # NEVER feed live (px, pz) once LOS breaks: continue strictly to st_last_known!
                        if (((not stalker.waypoints) and (not stalker.is_on_stairs())) and (under_tbl is None or not st_saw_under_table)) or st_lost_los_timer > 8.0:
                            st_state = "search"
                            st_search_timer = 3.8
                            st_saw_under_table = False
                            st_saw_closet = None
                            st_last_known = None

                    st_speed = 3.55 if st_state == "chase" else (2.60 if st_state == "investigate" else (1.40 if st_state == "search" else 2.00))

                    if (not stalker.waypoints) and (not stalker.is_on_stairs()):
                        if st_state in ("investigate", "search"):
                            st_search_timer -= dt
                            st_speed = 0.0
                            stalker.yaw += dt * 1.15
                            if st_search_timer <= 0.0:
                                st_state = "patrol"
                        if st_state == "patrol":
                            goal_cell = rng.choice(nav.patrol_cells)
                            gx_w, _, gz_w = nav.node_world_pos(goal_cell)
                            stalker.set_goal(nav, goal_cell[0], gx_w, gz_w, force=True)

                    moved_st = False
                    if st_speed > 0.01:
                        moved_st = stalker.step(dt, st_speed, nav, can_stalker_move_flat)
                        # Final direct close-in when at the spotted table/bed edge (avoids 1m A* quantization stop short!)
                        if (
                            (not moved_st)
                            and st_state == "chase"
                            and under_tbl is not None
                            and (st_saw_under_table or lighter_on)
                            and current_floor_for_y(stalker.y) == p_fl
                            and (not stalker.waypoints)
                            and (not stalker.is_on_stairs())
                        ):
                            gx_t, gz_t = nearest_table_approach(under_tbl, px, pz, stalker.x, stalker.z, nav, can_stalker_move_flat)
                            dx_e, dz_e = gx_t - stalker.x, gz_t - stalker.z
                            d_e = math.hypot(dx_e, dz_e)
                            if 0.08 < d_e < 2.2:
                                step_e = min(d_e, st_speed * dt)
                                mvx, mvz = (dx_e / d_e) * step_e, (dz_e / d_e) * step_e
                                if can_stalker_move_flat(stalker.x + mvx, stalker.z + mvz, stalker.y):
                                    stalker.x += mvx; stalker.z += mvz; moved_st = True
                                elif abs(mvx) > 1e-5 and can_stalker_move_flat(stalker.x + mvx, stalker.z, stalker.y):
                                    stalker.x += mvx; moved_st = True
                                elif abs(mvz) > 1e-5 and can_stalker_move_flat(stalker.x, stalker.z + mvz, stalker.y):
                                    stalker.z += mvz; moved_st = True
                                stalker.yaw = lerp_angle(stalker.yaw, math.atan2(px - stalker.x, pz - stalker.z), 10.0 * dt)
                        if moved_st:
                            st_step_accum += dt * (2.5 if st_state == "chase" else 1.45)
                            if st_step_accum >= 1.0:
                                st_step_accum -= 1.0
                                same_fl = (current_floor_for_y(stalker.y) == p_fl)
                                atten = max(0.0, 1.0 - dist_3d / 22.0) ** 1.4
                                if atten > 0.04:
                                    pan_r = max(-1.0, min(1.0, ((stalker.x - px) * right_x + (stalker.z - pz) * right_z) / max(dist_xz, 1.0)))
                                    audio.play_panned("stalker_step" if same_fl else "stalker_step_muffled",
                                                      atten * (0.65 - 0.35 * pan_r), atten * (0.65 + 0.35 * pan_r), settings.muted)

                    # Push open room doors along path (only pulls open a closed closet if he actually saw you inside it!)
                    st_fl = current_floor_for_y(stalker.y)
                    for d in doors:
                        if d.floor == st_fl and not d.is_open and not d.is_exit:
                            if d.is_closet and (d is not st_saw_closet):
                                continue
                            dc = d.center_pos()
                            if math.hypot(float(dc[0]) - stalker.x, float(dc[2]) - stalker.z) < 1.45:
                                d.is_open = True
                                audio.play_oneshot("door_creak", 0.55, settings.muted)

                    st_whisper_cd -= dt
                    if dist_3d < 8.5 and st_whisper_cd <= 0.0:
                        audio.play_oneshot("cloak_whisper", max(0.15, (1.0 - dist_3d / 8.5) * 0.85), settings.muted)
                        st_whisper_cd = rng.uniform(3.0, 5.0)

                    t_target = max(0.0, 1.0 - dist_3d / 16.0) ** 1.3 if not debug_fly else 0.0
                    c_target = 0.88 if (st_state == "chase" and not debug_fly) else 0.0
                    terror_vol += (t_target - terror_vol) * min(1.0, dt * 3.0)
                    chase_music_vol += (c_target - chase_music_vol) * min(1.0, dt * 2.2)

                    # Catch Check — INCLUDING reaching under tables/beds if Stalker detected you there!
                    normal_catch = (
                        (under_tbl is None)
                        and dist_xz < 1.08
                        and abs(feet_y - stalker.y) < 0.72
                        and has_3d_house_los(stalker.x, stalker.y + 1.65, stalker.z, px, cam_y, pz, colliders, doors)
                    )
                    table_reach_catch = False
                    if (under_tbl is not None) and (st_saw_under_table or (st_state == "chase" and lighter_on)) and (st_fl == p_fl):
                        # Distance from Stalker to the table's outer edge
                        clamped_x = max(under_tbl.x0, min(under_tbl.x1, stalker.x))
                        clamped_z = max(under_tbl.z0, min(under_tbl.z1, stalker.z))
                        edge_d = math.hypot(stalker.x - clamped_x, stalker.z - clamped_z)
                        if edge_d < 1.15 and dist_xz < 2.95:
                            st_crouch_reach = min(1.0, st_crouch_reach + dt * 2.9)
                            stalker.yaw = lerp_angle(stalker.yaw, math.atan2(px - stalker.x, pz - stalker.z), 12.0 * dt)
                            if st_crouch_reach >= 0.85 or (edge_d < 0.85 and st_crouch_reach >= 0.45):
                                table_reach_catch = True
                        else:
                            st_crouch_reach = max(0.0, st_crouch_reach - dt * 4.0)
                    else:
                        st_crouch_reach = max(0.0, st_crouch_reach - dt * 4.0)

                    if (not debug_fly) and (normal_catch or table_reach_catch):
                        state = "jumpscare"
                        jumpscare_timer = 1.25
                        audio.play_oneshot("jumpscare", 0.95, settings.muted)
                        fx, fz = math.cos(yaw), math.sin(yaw)
                        js_y = (cam_y - 1.55) if table_reach_catch else feet_y
                        stalker.reset_at(px + fx * 1.08, js_y, pz + fz * 1.08, yaw=math.atan2(px - (px + fx * 1.08), pz - (pz + fz * 1.08)))

            elif state == "jumpscare":
                jumpscare_timer -= dt
                glitch_burst = 0.80
                terror_vol = chase_music_vol = 0.0
                tf = np.array([stalker.x, stalker.y + 1.82, stalker.z], dtype=np.float32) - np.array([px, cam_y, pz], dtype=np.float32)
                yaw = math.atan2(float(tf[2]), float(tf[0])) + math.sin(elapsed * 60.0) * 0.08
                pitch = math.atan2(float(tf[1]), max(math.hypot(float(tf[0]), float(tf[2])), 0.01)) + math.cos(elapsed * 54.0) * 0.06
                look_dir = np.array([math.cos(pitch) * math.cos(yaw), math.sin(pitch), math.cos(pitch) * math.sin(yaw)], dtype=np.float32)
                if jumpscare_timer <= 0.0:
                    state = "dead"
                    pygame.event.set_grab(False)
                    pygame.mouse.set_visible(True)
            else:
                terror_vol = chase_music_vol = 0.0
                pygame.mouse.get_rel()

            audio.set_loop_volume("terror_heartbeat", terror_vol * 0.82, settings.muted)
            audio.set_loop_volume("chase_dbd", chase_music_vol * 0.78, settings.muted)

            cam_pos = np.array([px, cam_y, pz], dtype=np.float32)
            right_v = np.array([-math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float32)
            lighter_world_pos = cam_pos + look_dir * 0.42 + right_v * 0.16 + np.array([0.0, -0.10, 0.0], dtype=np.float32)
            lighter_flicker = 0.90 + 0.12 * math.sin(elapsed * 23.0) * math.cos(elapsed * 13.7) + 0.06 * math.sin(elapsed * 41.0)

            view = look_at_matrix(cam_pos, cam_pos + look_dir, np.array([0.0, 1.0, 0.0], dtype=np.float32))
            proj = perspective_matrix(70.0, win_w / max(float(win_h), 1.0), 0.05, 65.0)

            post.begin_scene(settings, win_w, win_h)
            fog_col = np.array([0.035, 0.04, 0.055], dtype=np.float32)
            glClearColor(float(fog_col[0]), float(fog_col[1]), float(fog_col[2]), 1.0)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

            glUseProgram(shader)
            glUniformMatrix4fv(u_proj, 1, GL_TRUE, proj)
            glUniformMatrix4fv(u_view, 1, GL_TRUE, view)
            glUniform3fv(u_cam, 1, cam_pos)
            glUniform1f(u_time, elapsed)
            glUniform1f(u_snap, 1.0 if settings.vertex_snap else 0.0)
            sx_r, sy_r = settings.snap_res()
            glUniform2f(u_snap_res, sx_r, sy_r)
            glUniform3fv(u_fog_col, 1, fog_col)
            glUniform1f(u_fog_den, 0.015 if (debug_fly and debug_bright) else 0.046)
            glUniform1f(u_l_on, 1.0 if (lighter_on and lid_open > 0.4) else 0.0)
            glUniform1f(u_l_pow, lighter_flicker)
            glUniform3fv(u_l_pos, 1, lighter_world_pos)
            glUniform1f(u_dither, settings.dither_levels())
            glUniform1f(u_amb_boost, 1.8 if (debug_fly and debug_bright) else 0.0)

            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D_ARRAY, tex_array)

            # 1. Static House Mesh
            glUniformMatrix4fv(u_model, 1, GL_TRUE, ident)
            glUniform1f(u_jitter, 0.0)
            world_mesh.draw()

            # 2. Hinged Doors & Louver Closets
            for d in doors:
                if d.mesh is None:
                    continue
                base_y_rot = 0.0 if d.axis == "x" else -math.pi * 0.5
                ang = base_y_rot - d.open_frac * (math.pi * 0.48) * d.swing_sign
                dm = model_matrix_trs((d.hinge_x, FLOOR_Y[d.floor], d.hinge_z), yaw=ang)
                glUniformMatrix4fv(u_model, 1, GL_TRUE, dm)
                d.mesh.draw()

            # 3. Escape Items
            for it in items:
                if it.collected or it.mesh is None:
                    continue
                im = model_matrix_trs((float(it.pos[0]), float(it.pos[1]) + math.sin(elapsed * 2.8) * 0.03, float(it.pos[2])), yaw=elapsed * 1.4)
                glUniformMatrix4fv(u_model, 1, GL_TRUE, im)
                it.mesh.draw()

            # 4. Faceless Black-Robed Ghostface Stalker (subtle natural stride bob + table-reach dip!)
            stride_bob = abs(math.sin(elapsed * (8.5 if st_state == "chase" else 4.8))) * 0.035 if st_state != "search" else 0.0
            st_y_draw = stalker.y + stride_bob - st_crouch_reach * 0.45
            sm = model_matrix_trs((stalker.x, st_y_draw, stalker.z), yaw=stalker.yaw, pitch=st_crouch_reach * 0.35)
            glUniformMatrix4fv(u_model, 1, GL_TRUE, sm)
            glUniform1f(u_jitter, 0.045 if state == "jumpscare" else (0.014 if st_state == "chase" else 0.005))
            stalker_mesh.draw()

            # 5. Foreground 3D Zippo Lighter
            if state == "playing":
                glClear(GL_DEPTH_BUFFER_BIT)
                glUniform1f(u_jitter, 0.0)
                fwd = look_dir / max(float(np.linalg.norm(look_dir)), 1e-5)
                rgt = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32))
                rn = float(np.linalg.norm(rgt))
                rgt = rgt / rn if rn > 1e-5 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
                upv = np.cross(rgt, fwd)
                base_p = cam_pos + fwd * 0.34 + rgt * (0.15 + lighter_sway_x) + upv * (-0.13 + lighter_sway_y)
                bm = np.eye(4, dtype=np.float32)
                bm[0:3, 0] = rgt; bm[0:3, 1] = upv; bm[0:3, 2] = fwd; bm[0:3, 3] = base_p
                glUniformMatrix4fv(u_model, 1, GL_TRUE, bm)
                lighter_body.draw()

                lid_a = lid_open * 2.15
                ca, sa = math.cos(lid_a), math.sin(lid_a)
                rot_z = np.array([[ca, -sa, 0, 0], [sa, ca, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
                hinge_t = np.eye(4, dtype=np.float32)
                hinge_t[0, 3] = -0.042; hinge_t[1, 3] = 0.015
                glUniformMatrix4fv(u_model, 1, GL_TRUE, bm @ hinge_t @ rot_z)
                lighter_lid.draw()

                if lighter_on and lid_open > 0.55:
                    fl_t = np.eye(4, dtype=np.float32)
                    fl_t[1, 3] = 0.046
                    sc = 0.85 + 0.18 * math.sin(elapsed * 26.0)
                    fl_t[0, 0] = sc; fl_t[1, 1] = sc; fl_t[2, 2] = sc
                    glUniformMatrix4fv(u_model, 1, GL_TRUE, bm @ fl_t)
                    lighter_flame.draw()

            # 6. Minimalist VHS OSD Overlay
            fl_cur = current_floor_for_y(feet_y)
            st_fl_cur = current_floor_for_y(stalker.y)
            d_info = f"STALKER: {st_state.upper()} ({FLOOR_NAMES[st_fl_cur]} | {stalker.stair_mode})"
            _draw_house_osd(
                post.overlay.surface, elapsed, settings, mode, _room_name_at(fl_cur, px, pz),
                room_toast_t, lighter_on, crouching, hiding_status, stamina, items_found, time_left,
                exit_unlocked, prompt_text, banner_text, banner_timer, state, fonts,
                debug_fly=debug_fly, debug_bright=debug_bright,
                player_pos=(px, cam_y, pz), debug_info=d_info, fps=clock.get_fps(),
            )

            post.present(
                win_w, win_h, elapsed, settings,
                static_intensity=0.22 if state == "jumpscare" else max(0.0, (terror_vol - 0.60) * 0.20),
                glitch_burst=glitch_burst,
                vignette_extra=0.08 + terror_vol * 0.14,
                overlay_only=False,
            )
            pygame.display.flip()
    finally:
        audio.stop_all()
        world_mesh.delete()
        stalker_mesh.delete()
        lighter_body.delete()
        lighter_lid.delete()
        lighter_flame.delete()
        for d in doors:
            if d.mesh:
                d.mesh.delete()
        for it in items:
            if it.mesh:
                it.mesh.delete()
        glDeleteTextures(1, [tex_array])
        glDeleteProgram(shader)
        pygame.event.set_grab(False)
        pygame.mouse.set_visible(True)

    return outcome

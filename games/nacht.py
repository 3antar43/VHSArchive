"""Tape 05: NACHT DER UNTOTEN — Faithful Call of Duty: World at War Zombies Survival.

Features:
  - Iconic 3-Room, 2-Story WWII Airfield Bunker (Start Room, HELP Mystery Box Room, Upstairs Loft)
  - 10 Rebuildable Plank Barricade Windows (Hold E to repair +10 pts/plank; zombies tear planks & vault in!)
  - Faithful 3-Hit Down Health System with bloody screen-edge vignette & regeneration
  - 12 Iconic WWII + Wonder Weapons (M1911, Kar98k, M1A1 Carbine, MP40, Double-Barrel, Thompson,
    Trench Gun, BAR, STG-44, .357 Magnum, MG42, and glowing Emerald Plasma RAY GUN!) + Quick Knife (F)
  - Glowing Mystery Box (950 pts) with rotating rising weapon roulette & music-box jingle
  - Rare Spinning Power-Ups (MAX AMMO & INSTA-KILL)
  - Classic Mode (10s round downtime, ramping zombies) & RAMPAGE Mode (2.5s downtime, instant sprinters!)
  - Weapon-Testing Debug Mode (N/F3): F4 Cycle All 12 Weapons, F5 +50k Pts, F6 Max Ammo, F7 Godmode, F8 Next Round
"""

from collections import deque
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
from engine.mesh_primitives import push_bevel_box, push_cylinder, push_ellipsoid, push_tube
from engine.nav3d import (
    NavAgent3D,
    NavBarrier,
    NavGrid3D,
    NavStair,
    lerp_angle,
    separate_agent_crowd,
    separate_agent_from_player,
)
from engine.pause_menu import PauseMenu
from engine.shaders import NACHT_FRAG_SRC, WORLD_VERT_SRC
from engine.textures import (
    ND_AIRFIELD,
    ND_BOX_GLOW,
    ND_CEILING,
    ND_CHALK_BUY,
    ND_CONCRETE,
    ND_DEBRIS,
    ND_GUN_METAL,
    ND_GUN_WOOD,
    ND_HELP_DOOR,
    ND_LAMP_BULB,
    ND_MYSTERY_BOX,
    ND_PLANK,
    ND_PLASMA_GREEN,
    ND_POWERUP,
    ND_RAYGUN_RED,
    ND_SANDBAG,
    ND_WALL_BRICK,
    ND_WALL_BUNKER,
    ND_WOOD_FLOOR,
    ND_ZOMBIE_EYE,
    ND_ZOMBIE_SKIN,
    ND_ZOMBIE_UNIFORM,
    build_nacht_textures,
)

BUNKER_W = 20
BUNKER_D = 16
FLOOR_Y = [0.0, 3.4]
ROOM_H = 3.2
WALL_HT = 0.12
EYE_H = 1.62


@dataclass(frozen=True)
class WeaponDef:
    wid: str
    name: str
    auto: bool
    dmg: float
    hs_mult: float
    rpm: float
    mag: int
    reserve: int
    reload_t: float
    pellets: int
    spread: float
    recoil: float
    sfx: str
    style: str        # pistol | rifle | smg | shotgun | lmg | magnum | raygun
    is_plasma: bool = False
    box_only: bool = False


WEAPONS: list[WeaponDef] = [
    WeaponDef("m1911",   "M1911",           False,  34, 2.5,  380,  8,  80, 1.35, 1, 0.012, 0.040, "nacht_gun_pistol",  "pistol"),
    WeaponDef("kar98k",  "KAR98K",          False, 125, 3.4,   75,  5,  50, 1.90, 1, 0.004, 0.085, "nacht_gun_rifle",   "rifle"),
    WeaponDef("m1a1",    "M1A1 CARBINE",    False,  72, 2.8,  340, 15, 120, 1.65, 1, 0.010, 0.048, "nacht_gun_rifle",   "rifle"),
    WeaponDef("mp40",    "MP40",            True,   58, 2.4,  540, 32, 192, 1.85, 1, 0.020, 0.032, "nacht_gun_smg",     "smg"),
    WeaponDef("db_shot", "DOUBLE-BARREL",   False,  30, 2.0,  220,  2,  60, 1.75, 9, 0.075, 0.110, "nacht_gun_shotgun", "shotgun"),
    WeaponDef("thompson","THOMPSON",        True,   54, 2.3,  680, 20, 200, 1.75, 1, 0.024, 0.034, "nacht_gun_smg",     "smg"),
    WeaponDef("trench",  "M1897 TRENCH",    False,  36, 2.1,   95,  6,  60, 2.10, 8, 0.068, 0.095, "nacht_gun_shotgun", "shotgun"),
    WeaponDef("bar",     "BAR",             True,   98, 2.6,  420, 20, 140, 2.05, 1, 0.018, 0.055, "nacht_gun_rifle",   "rifle"),
    WeaponDef("stg44",   "STG-44",          True,   80, 2.5,  580, 30, 180, 1.85, 1, 0.016, 0.042, "nacht_gun_smg",     "rifle",  box_only=True),
    WeaponDef("magnum",  ".357 MAGNUM",     False, 195, 3.6,  190,  6,  84, 1.70, 1, 0.006, 0.092, "nacht_gun_magnum",  "magnum", box_only=True),
    WeaponDef("mg42",    "MG42",            True,   76, 2.2,  920, 75, 375, 2.65, 1, 0.028, 0.038, "nacht_gun_lmg",     "lmg",    box_only=True),
    WeaponDef("raygun",  "RAY GUN",         True,  520, 1.5,  195, 20, 160, 2.00, 1, 0.008, 0.065, "nacht_raygun",      "raygun", is_plasma=True, box_only=True),
]
WEAPON_BY_ID: dict[str, WeaponDef] = {w.wid: w for w in WEAPONS}
BOX_POOL = [w.wid for w in WEAPONS if w.wid != "m1911"]


@dataclass
class WeaponSlot:
    wid: str
    mag: int
    reserve: int


@dataclass
class StairRamp:
    name: str
    x0: int
    x1: int
    z_bot: int   # 1F entry edge
    z_top: int   # 2F exit edge
    barrier_id: str

    def contains_xz(self, x: float, z: float, pad: float = 0.0) -> bool:
        zmin, zmax = min(self.z_bot, self.z_top) - pad, max(self.z_bot, self.z_top) + pad
        return (self.x0 - pad <= x <= self.x1 + pad) and (zmin <= z <= zmax)

    def height_at(self, z: float) -> float:
        t = max(0.0, min(1.0, (z - self.z_bot) / float(self.z_top - self.z_bot)))
        return FLOOR_Y[0] + t * (FLOOR_Y[1] - FLOOR_Y[0])


@dataclass
class BarricadeWindow:
    win_id: int
    room: str          # "start" | "help" | "upstairs"
    floor: int
    axis: str          # "x" (North/South wall) or "z" (West/East wall)
    fixed_c: float     # Wall coord (0, 16, 0, 20)
    span_start: float  # 2.0m wide opening
    out_dx: float      # Unit vector pointing OUTSIDE toward dark airfield
    out_dz: float
    planks: int = 6

    def center_inside(self) -> tuple[float, float, float]:
        if self.axis == "x":
            return (self.span_start + 1.0, FLOOR_Y[self.floor], self.fixed_c - self.out_dz * 0.95)
        return (self.fixed_c - self.out_dx * 0.95, FLOOR_Y[self.floor], self.span_start + 1.0)

    def sill_outside(self) -> tuple[float, float, float]:
        if self.axis == "x":
            return (self.span_start + 1.0, FLOOR_Y[self.floor], self.fixed_c + self.out_dz * 0.90)
        return (self.fixed_c + self.out_dx * 0.90, FLOOR_Y[self.floor], self.span_start + 1.0)

    def spawn_outside(self, dist: float = 7.5) -> tuple[float, float, float]:
        if self.axis == "x":
            return (self.span_start + 1.0, FLOOR_Y[self.floor], self.fixed_c + self.out_dz * dist)
        return (self.fixed_c + self.out_dx * dist, FLOOR_Y[self.floor], self.span_start + 1.0)

    def interact_pos(self) -> np.ndarray:
        if self.axis == "x":
            return np.array([self.span_start + 1.0, FLOOR_Y[self.floor] + 1.4, self.fixed_c], dtype=np.float32)
        return np.array([self.fixed_c, FLOOR_Y[self.floor] + 1.4, self.span_start + 1.0], dtype=np.float32)


@dataclass
class UnlockBarrier:
    bid: str
    name: str
    cost: int
    floor: int
    x0: float
    z0: float
    x1: float
    z1: float
    opens_room: str
    tex: int
    opened: bool = False
    mesh: Mesh | None = None

    def center(self) -> np.ndarray:
        return np.array([(self.x0 + self.x1) * 0.5, FLOOR_Y[self.floor] + 1.25, (self.z0 + self.z1) * 0.5], dtype=np.float32)


@dataclass
class WallBuy:
    wid: str
    cost: int
    floor: int
    pos: np.ndarray
    normal: tuple[float, float, float]


@dataclass
class Zombie:
    zid: int
    win_id: int
    x: float
    y: float
    z: float
    yaw: float
    hp: float
    max_hp: float
    speed: float
    state: str = "APPROACH"  # APPROACH | TEAR | VAULT | CHASE
    state_t: float = 0.0
    attack_cd: float = 0.0
    groan_cd: float = 2.0
    hit_flash: float = 0.0
    alive: bool = True
    agent: NavAgent3D | None = None
    swing_state: str = "NONE"  # NONE | WINDUP | FOLLOW (CoD Zombies telegraphed claw swipe!)
    swing_t: float = 0.0
    swing_side: int = 1


MIN_PLAYER_ZOMBIE_DIST = 0.96
ZOMBIE_STOP_DIST = 1.04
MIN_ZOMBIE_ZOMBIE_DIST = 0.80
ZOMBIE_SWING_WINDUP = 0.42
ZOMBIE_SWING_FOLLOW = 0.28


@dataclass
class PlasmaBolt:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    life: float = 2.5
    alive: bool = True


@dataclass
class PowerUp:
    kind: str  # "MAX AMMO" | "INSTA-KILL"
    x: float
    y: float
    z: float
    life: float = 18.0


STAIRS = [
    StairRamp("Start Stairs", 8, 10, 14, 9, "start_stairs"),
    StairRamp("Help Stairs", 18, 20, 14, 9, "help_stairs"),
]


def _push_tri(v: list[float], p0, p1, p2, n, uv0, uv1, uv2, tex: float, mat: float = 0.0, em: float = 0.0):
    for p, uv in ((p0, uv0), (p1, uv1), (p2, uv2)):
        v.extend((p[0], p[1], p[2], n[0], n[1], n[2], uv[0], uv[1], tex, mat, em))


def _push_quad(v: list[float], p0, p1, p2, p3, n, uv0, uv1, uv2, uv3, tex: float, mat: float = 0.0, em: float = 0.0):
    _push_tri(v, p0, p1, p2, n, uv0, uv1, uv2, tex, mat, em)
    _push_tri(v, p0, p2, p3, n, uv0, uv2, uv3, tex, mat, em)


def _push_box(v: list[float], x0, y0, z0, x1, y1, z1, tex_s, tex_t=None, uv_s=0.55, mat=0.0, em=0.0, inc_bot=False, uv_full=False):
    if tex_t is None:
        tex_t = tex_s
    if uv_full:
        ut = us = ud = ((0, 0), (1, 0), (1, 1), (0, 1))
    else:
        w, d, h = max(0.2, (x1 - x0) * uv_s), max(0.2, (z1 - z0) * uv_s), max(0.2, (y1 - y0) * uv_s)
        ut = ((0, 0), (w, 0), (w, d), (0, d))
        us = ((0, 0), (w, 0), (w, h), (0, h))
        ud = ((0, 0), (d, 0), (d, h), (0, h))
    _push_quad(v, (x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1), (0, 1, 0), *ut, tex_t, mat, em)
    if inc_bot:
        _push_quad(v, (x0, y0, z0), (x0, y0, z1), (x1, y0, z1), (x1, y0, z0), (0, -1, 0), *ut, tex_t, mat, em)
    _push_quad(v, (x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (0, 0, -1), *us, tex_s, mat, em)
    _push_quad(v, (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), (0, 0, 1), *us, tex_s, mat, em)
    _push_quad(v, (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0), (-1, 0, 0), *ud, tex_s, mat, em)
    _push_quad(v, (x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (1, 0, 0), *ud, tex_s, mat, em)


def build_nacht_world() -> dict:
    """Build the watertight 20x16 2-story Nacht der Untoten WWII airfield bunker + 10 windows + barriers."""
    v: list[float] = []
    # Solid colliders: (floor, x0, z0, x1, z1)
    colliders: list[tuple[int, float, float, float, float]] = []

    def add_wall(f: int, x0: float, z0: float, x1: float, z1: float, tex: float, h: float = ROOM_H, y_off: float = 0.0, col: bool = True):
        if x1 <= x0 + 1e-4 or z1 <= z0 + 1e-4:
            return
        by = FLOOR_Y[f] + y_off
        _push_box(v, x0, by, z0, x1, by + h, z1, tex, tex, uv_s=0.5, inc_bot=(y_off > 0.1))
        if col:
            colliders.append((f, x0, z0, x1, z1))

    # 10 Authentic Barricaded Windows across Start Room (4), Help Room (3), and Upstairs (3)
    windows: list[BarricadeWindow] = [
        # Starting Room (1F, X: 0..10, Z: 0..16)
        BarricadeWindow(0, "start",    0, "x",  0.0,  2.0,  0.0, -1.0),
        BarricadeWindow(1, "start",    0, "x",  0.0,  6.0,  0.0, -1.0),
        BarricadeWindow(2, "start",    0, "z",  0.0,  3.0, -1.0,  0.0),
        BarricadeWindow(3, "start",    0, "z",  0.0, 10.0, -1.0,  0.0),
        BarricadeWindow(4, "start",    0, "x", 16.0,  3.0,  0.0,  1.0),
        # Help Room (1F, X: 10..20, Z: 0..16)
        BarricadeWindow(5, "help",     0, "x",  0.0, 14.0,  0.0, -1.0),
        BarricadeWindow(6, "help",     0, "z", 20.0,  3.0,  1.0,  0.0),
        BarricadeWindow(7, "help",     0, "x", 16.0, 14.0,  0.0,  1.0),
        # Upstairs Bunker (2F, X: 0..20, Z: 0..16)
        BarricadeWindow(8, "upstairs", 1, "z",  0.0,  6.0, -1.0,  0.0),
        BarricadeWindow(9, "upstairs", 1, "x",  0.0,  9.0,  0.0, -1.0),
    ]

    def build_perim_with_windows(floor: int, axis: str, fixed_c: float, span0: float, span1: float, tex: float):
        """Build exterior bunker wall with clean waist-to-lintel barricade window openings (Y: 0.90..2.45)."""
        ws = sorted([w for w in windows if w.floor == floor and w.axis == axis and abs(w.fixed_c - fixed_c) < 0.05],
                    key=lambda w: w.span_start)
        cur = span0
        for w in ws:
            a, b = w.span_start, w.span_start + 2.0
            if axis == "x":
                add_wall(floor, cur - WALL_HT, fixed_c - WALL_HT, a, fixed_c + WALL_HT, tex)
                add_wall(floor, a, fixed_c - WALL_HT, b, fixed_c + WALL_HT, float(ND_SANDBAG), h=0.90)  # Sill!
                add_wall(floor, a, fixed_c - WALL_HT, b, fixed_c + WALL_HT, tex, h=ROOM_H - 2.45, y_off=2.45, col=False)
            else:
                add_wall(floor, fixed_c - WALL_HT, cur - WALL_HT, fixed_c + WALL_HT, a, tex)
                add_wall(floor, fixed_c - WALL_HT, a, fixed_c + WALL_HT, b, float(ND_SANDBAG), h=0.90)
                add_wall(floor, fixed_c - WALL_HT, a, fixed_c + WALL_HT, b, tex, h=ROOM_H - 2.45, y_off=2.45, col=False)
            cur = b
        if cur < span1 - 0.01:
            if axis == "x":
                add_wall(floor, cur - WALL_HT, fixed_c - WALL_HT, span1 + WALL_HT, fixed_c + WALL_HT, tex)
            else:
                add_wall(floor, fixed_c - WALL_HT, cur - WALL_HT, fixed_c + WALL_HT, span1 + WALL_HT, tex)

    # 1. Dark Moonlit WWII Airfield Ground STRICTLY OUTSIDE the [0..20] x [0..16] bunker footprint!
    # (4 perimeter border strips at y = -0.10 -> ZERO Z-fighting or ground clipping up through the 1F floor!)
    ay = -0.10
    _push_quad(v, (-18.0, ay, -18.0), (0.0,  ay, -18.0), (0.0,  ay, 34.0), (-18.0, ay, 34.0), (0, 1, 0), (0, 0), (5, 0), (5, 13), (0, 13), float(ND_AIRFIELD), 3.0)
    _push_quad(v, (20.0,  ay, -18.0), (38.0, ay, -18.0), (38.0, ay, 34.0), (20.0,  ay, 34.0), (0, 1, 0), (0, 0), (5, 0), (5, 13), (0, 13), float(ND_AIRFIELD), 3.0)
    _push_quad(v, (0.0,   ay, -18.0), (20.0, ay, -18.0), (20.0, ay,  0.0), (0.0,   ay,  0.0), (0, 1, 0), (0, 0), (5, 0), (5,  5), (0,  5), float(ND_AIRFIELD), 3.0)
    _push_quad(v, (0.0,   ay,  16.0), (20.0, ay,  16.0), (20.0, ay, 34.0), (0.0,   ay, 34.0), (0, 1, 0), (0, 0), (5, 0), (5,  5), (0,  5), float(ND_AIRFIELD), 3.0)
    # Concrete bunker exterior foundation lip sealing y=-0.14..0.0 along perimeter
    _push_box(v, -0.14, -0.14, -0.14, float(BUNKER_W) + 0.14, 0.0, 0.02, float(ND_CONCRETE), mat=3.0)
    _push_box(v, -0.14, -0.14, float(BUNKER_D) - 0.02, float(BUNKER_W) + 0.14, 0.0, float(BUNKER_D) + 0.14, float(ND_CONCRETE), mat=3.0)
    _push_box(v, -0.14, -0.14, 0.0, 0.02, 0.0, float(BUNKER_D), float(ND_CONCRETE), mat=3.0)
    _push_box(v, float(BUNKER_W) - 0.02, -0.14, 0.0, float(BUNKER_W) + 0.14, 0.0, float(BUNKER_D), float(ND_CONCRETE), mat=3.0)

    # Exterior wrecked stone walls & sandbag foxholes outside windows for eerie silhouette depth
    for ox, oz in [(-6.0, 4.0), (5.0, -6.5), (15.0, -6.0), (26.0, 5.0), (14.0, 22.0), (3.0, 22.0)]:
        _push_box(v, ox - 1.4, ay, oz - 0.5, ox + 1.4, 1.35, oz + 0.5, float(ND_SANDBAG), mat=3.0)
    # Exterior ruined wooden ramp scaffolding outside the 2F windows so upstairs zombies visibly approach!
    _push_box(v, -6.0, 3.25, 5.5, 0.0, 3.40, 8.5, float(ND_WOOD_FLOOR), mat=3.0, inc_bot=True)
    _push_box(v, 8.5, 3.25, -6.0, 11.5, 3.40, 0.0, float(ND_WOOD_FLOOR), mat=3.0, inc_bot=True)

    # 2. Exact Integer 1m Floor & Ceiling Slabs with CONTINUOUS World-Space UVs & Stairwell Fascia Collars!
    def in_cutout(f: int, gx: int, gz: int) -> bool:
        if f != 1:
            return False
        for st in STAIRS:
            if st.x0 <= gx < st.x1 and min(st.z_bot, st.z_top) <= gz < max(st.z_bot, st.z_top):
                return True
        return False

    uv_f = 0.50
    for f in range(2):
        fy, cy = FLOOR_Y[f], FLOOR_Y[f] + ROOM_H
        ftex = float(ND_CONCRETE if f == 0 else ND_WOOD_FLOOR)
        for gz in range(BUNKER_D):
            for gx in range(BUNKER_W):
                x0, x1, z0, z1 = float(gx), float(gx + 1), float(gz), float(gz + 1)
                u0, u1, v0, v1 = x0 * uv_f, x1 * uv_f, z0 * uv_f, z1 * uv_f
                if not in_cutout(f, gx, gz):
                    _push_quad(v, (x0, fy, z0), (x1, fy, z0), (x1, fy, z1), (x0, fy, z1),
                               (0, 1, 0), (u0, v0), (u1, v0), (u1, v1), (u0, v1), ftex, 0.0)
                if not (f == 0 and in_cutout(1, gx, gz)):
                    _push_quad(v, (x0, cy, z0), (x0, cy, z1), (x1, cy, z1), (x1, cy, z0),
                               (0, -1, 0), (u0, v0), (u0, v1), (u1, v1), (u1, v0), float(ND_CEILING), 0.0)

    # Solid 0.20m slab fascia skirts sealing 1F ceiling (3.2m) to 2F floor (3.4m) around both stair cutouts!
    for st in STAIRS:
        y_lo, y_hi = FLOOR_Y[0] + ROOM_H, FLOOR_Y[1]
        zmin, zmax = float(min(st.z_bot, st.z_top)), float(max(st.z_bot, st.z_top))
        _push_box(v, st.x0 - 0.02, y_lo, zmin, st.x0 + 0.04, y_hi, zmax, float(ND_CONCRETE), inc_bot=True)
        _push_box(v, st.x1 - 0.04, y_lo, zmin, st.x1 + 0.02, y_hi, zmax, float(ND_CONCRETE), inc_bot=True)
        _push_box(v, st.x0, y_lo, zmin - 0.02, st.x1, y_hi, zmin + 0.04, float(ND_CONCRETE), inc_bot=True)
        _push_box(v, st.x0, y_lo, zmax - 0.04, st.x1, y_hi, zmax + 0.02, float(ND_CONCRETE), inc_bot=True)

    # 3. Exterior Perimeter Bunker Walls with Barricade Windows
    for f in range(2):
        wt = float(ND_WALL_BUNKER if f == 0 else ND_WALL_BRICK)
        build_perim_with_windows(f, "x", 0.0, 0.0, float(BUNKER_W), wt)
        build_perim_with_windows(f, "x", float(BUNKER_D), 0.0, float(BUNKER_W), wt)
        build_perim_with_windows(f, "z", 0.0, 0.0, float(BUNKER_D), wt)
        build_perim_with_windows(f, "z", float(BUNKER_W), 0.0, float(BUNKER_D), wt)

    # 4. Interior Partitions, Stair Skirts, Railings & WWII Cover
    # 1F Start Room <-> Help Room Concrete Dividing Wall at X=10 (HELP Door opening at Z: 4..6!)
    add_wall(0, 10.0 - WALL_HT, -WALL_HT, 10.0 + WALL_HT, 4.0, float(ND_WALL_BUNKER))
    add_wall(0, 10.0 - WALL_HT, 6.0, 10.0 + WALL_HT, float(BUNKER_D) + WALL_HT, float(ND_WALL_BUNKER))
    add_wall(0, 10.0 - WALL_HT, 4.0, 10.0 + WALL_HT, 6.0, float(ND_WALL_BUNKER), h=ROOM_H - 2.35, y_off=2.35, col=False)
    # 1F Solid Staircase Skirt Walls (Start Stairs X=8..10, Z=9..14; Help Stairs X=18..20, Z=9..14)
    add_wall(0, 8.0 - WALL_HT, 9.0 - WALL_HT, 8.0 + WALL_HT, 14.0, float(ND_WALL_BUNKER))
    add_wall(0, 8.0, 9.0 - WALL_HT, 10.0, 9.0 + WALL_HT, float(ND_WALL_BUNKER))
    add_wall(0, 18.0 - WALL_HT, 9.0 - WALL_HT, 18.0 + WALL_HT, 14.0, float(ND_WALL_BUNKER))
    add_wall(0, 18.0, 9.0 - WALL_HT, 20.0, 9.0 + WALL_HT, float(ND_WALL_BUNKER))
    # 2F Wooden/Sandbag Stairwell Railings (open at North Z=9!)
    add_wall(1, 8.0 - WALL_HT, 9.0, 8.0 + WALL_HT, 14.0 + WALL_HT, float(ND_SANDBAG), h=1.12)
    add_wall(1, 10.0 - WALL_HT, 9.0, 10.0 + WALL_HT, 14.0 + WALL_HT, float(ND_SANDBAG), h=1.12)
    add_wall(1, 8.0, 14.0 - WALL_HT, 10.0, 14.0 + WALL_HT, float(ND_SANDBAG), h=1.12)
    add_wall(1, 18.0 - WALL_HT, 9.0, 18.0 + WALL_HT, 14.0 + WALL_HT, float(ND_SANDBAG), h=1.12)
    add_wall(1, 18.0, 14.0 - WALL_HT, 20.0, 14.0 + WALL_HT, float(ND_SANDBAG), h=1.12)

    # Central Bunker Structural Pillar in Start Room (iconic Nacht pillar!) & Sandbag Cover upstairs
    add_wall(0, 4.0, 5.0, 5.0, 6.0, float(ND_WALL_BUNKER))
    add_wall(1, 13.0, 6.0, 14.0, 8.0, float(ND_WALL_BRICK))

    # Visual Concrete Stair Steps for Both Staircases
    for st in STAIRS:
        for i in range(14):
            za = st.z_bot + (i / 14.0) * (st.z_top - st.z_bot)
            zb = st.z_bot + ((i + 1) / 14.0) * (st.z_top - st.z_bot)
            sy0 = FLOOR_Y[0] + (i / 14.0) * (FLOOR_Y[1] - FLOOR_Y[0])
            _push_box(v, float(st.x0), sy0, min(za, zb), float(st.x1), sy0 + 0.25, max(za, zb), float(ND_CONCRETE), inc_bot=True)

    # 5. Mystery Box Pedestal in Help Room (X: 12.2..14.6, Z: 13.6..14.6)
    box_pos = np.array([13.4, 0.85, 14.1], dtype=np.float32)
    _push_box(v, 12.2, 0.0, 13.6, 14.6, 0.82, 14.6, float(ND_MYSTERY_BOX), float(ND_MYSTERY_BOX), uv_full=True)
    colliders.append((0, 12.1, 13.5, 14.7, 14.7))

    # 6. Wall-Buy Chalk Silhouettes (7 Iconic Wall Weapons across Start, Help & Upstairs!)
    wall_buys: list[WallBuy] = [
        WallBuy("kar98k",   200, 0, np.array([0.16, 1.45, 7.2], dtype=np.float32),  (1, 0, 0)),
        WallBuy("m1a1",     600, 0, np.array([5.0,  1.45, 0.16], dtype=np.float32), (0, 0, 1)),
        WallBuy("thompson", 1200, 0, np.array([11.8, 1.45, 0.16], dtype=np.float32),(0, 0, 1)),
        WallBuy("trench",   1500, 0, np.array([10.16,1.45, 10.2], dtype=np.float32),(1, 0, 0)),
        WallBuy("mp40",     1000, 1, np.array([4.5,  FLOOR_Y[1] + 1.45, 0.16], dtype=np.float32), (0, 0, 1)),
        WallBuy("db_shot",  1200, 1, np.array([4.5,  FLOOR_Y[1] + 1.45, 15.84], dtype=np.float32),(0, 0, -1)),
        WallBuy("bar",      1800, 1, np.array([15.0, FLOOR_Y[1] + 1.45, 0.16], dtype=np.float32), (0, 0, 1)),
    ]
    for wb in wall_buys:
        wx, wy, wz = float(wb.pos[0]), float(wb.pos[1]), float(wb.pos[2])
        nx, ny, nz = wb.normal
        if abs(nx) > 0.5:
            _push_quad(v, (wx, wy - 0.35, wz - 0.55), (wx, wy - 0.35, wz + 0.55),
                       (wx, wy + 0.35, wz + 0.55), (wx, wy + 0.35, wz - 0.55),
                       (nx, 0, 0), (0, 0), (1, 0), (1, 1), (0, 1), float(ND_CHALK_BUY), 0.0, em=1.0)
        else:
            _push_quad(v, (wx - 0.55, wy - 0.35, wz), (wx + 0.55, wy - 0.35, wz),
                       (wx + 0.55, wy + 0.35, wz), (wx - 0.55, wy + 0.35, wz),
                       (0, 0, nz), (0, 0), (1, 0), (1, 1), (0, 1), float(ND_CHALK_BUY), 0.0, em=1.0)

    # 7. Interior Warm Hanging Tungsten Bunker Lights (8 lights!)
    bunker_lights = [
        (4.5,  2.85,  4.0, 0.92, 0.76, 0.48, 8.5),  # Start Room North bulb
        (4.5,  2.85, 11.5, 0.85, 0.68, 0.42, 8.5),  # Start Room South bulb
        (14.5, 2.85,  5.0, 0.86, 0.72, 0.46, 8.5),  # Help Room North bulb
        (14.5, 2.85, 12.0, 0.90, 0.70, 0.38, 8.5),  # Help Room Mystery Box bulb
        (5.0,  FLOOR_Y[1] + 2.85, 5.0,  0.84, 0.72, 0.50, 9.0),  # 2F West
        (15.0, FLOOR_Y[1] + 2.85, 5.0,  0.84, 0.72, 0.50, 9.0),  # 2F East
        (5.0,  FLOOR_Y[1] + 2.85, 12.5, 0.78, 0.54, 0.34, 8.0),  # 2F South-West
        (14.0, FLOOR_Y[1] + 2.85, 12.5, 0.78, 0.54, 0.34, 8.0),  # 2F South-East
    ]
    for lx, ly, lz, *_ in bunker_lights:
        _push_box(v, lx - 0.08, ly, lz - 0.08, lx + 0.08, ly + 0.16, lz + 0.08, float(ND_LAMP_BULB), em=1.0)

    # 8. Three Unlockable Barriers (HELP Door + Start Stairs Debris + Help Stairs Debris!)
    barriers: list[UnlockBarrier] = []
    for bid, name, cost, fl, x0, z0, x1, z1, opens, tex in [
        ("help_door",    "HELP DOOR",           1000, 0,  9.86,  4.0, 10.14,  6.0, "help",     ND_HELP_DOOR),
        ("start_stairs", "START STAIRS DEBRIS", 1000, 0,  8.0,  13.82, 10.0, 14.16, "upstairs", ND_DEBRIS),
        ("help_stairs",  "HELP STAIRS DEBRIS",  1000, 0, 18.0,  13.82, 20.0, 14.16, "upstairs", ND_DEBRIS),
    ]:
        bv: list[float] = []
        _push_box(bv, x0, FLOOR_Y[fl], z0, x1, FLOOR_Y[fl] + 2.34, z1, float(tex), float(tex), uv_full=True)
        barriers.append(UnlockBarrier(bid, name, cost, fl, x0, z0, x1, z1, opens, tex, False, Mesh(np.array(bv, dtype=np.float32))))

    return {
        "world_mesh": Mesh(np.array(v, dtype=np.float32)),
        "colliders": colliders,
        "windows": windows,
        "barriers": barriers,
        "wall_buys": wall_buys,
        "bunker_lights": bunker_lights,
        "box_pos": box_pos,
    }


def _build_plank_mesh() -> Mesh:
    v: list[float] = []
    _push_box(v, -0.96, -0.09, -0.04, 0.96, 0.09, 0.04, float(ND_PLANK), float(ND_PLANK), uv_full=True, inc_bot=True)
    return Mesh(np.array(v, dtype=np.float32))


def _build_zombie_parts(detailed: bool = True) -> tuple[Mesh, Mesh]:
    """Build articulated (body_mesh, arms_mesh) so zombies visibly raise & slash their arms during melee swings!"""
    vb: list[float] = []
    va: list[float] = []
    if detailed:
        # Body (legs, torso, shoulders, decayed head & glowing WaW orange eyes)
        push_cylinder(vb, -0.13, 0.0, 0.0, 0.88, 0.08, 0.095, float(ND_ZOMBIE_UNIFORM), segments=8, mat=2.0)
        push_cylinder(vb,  0.13, 0.0, 0.0, 0.88, 0.08, 0.095, float(ND_ZOMBIE_UNIFORM), segments=8, mat=2.0)
        push_bevel_box(vb, -0.25, 0.85, -0.14, 0.25, 1.54, 0.14, float(ND_ZOMBIE_UNIFORM), bevel=0.04, mat=2.0)
        push_ellipsoid(vb, 0.0, 1.48, 0.0, 0.30, 0.12, 0.16, float(ND_ZOMBIE_UNIFORM), rings=4, sectors=8, mat=2.0)
        push_ellipsoid(vb, 0.0, 1.72, 0.02, 0.16, 0.20, 0.17, float(ND_ZOMBIE_SKIN), rings=6, sectors=10, mat=2.0)
        _push_quad(vb, (-0.11, 1.72, 0.18), (-0.04, 1.72, 0.18), (-0.04, 1.78, 0.18), (-0.11, 1.78, 0.18),
                   (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(ND_ZOMBIE_EYE), 2.0, em=2.0)
        _push_quad(vb, ( 0.04, 1.72, 0.18), ( 0.11, 1.72, 0.18), ( 0.11, 1.78, 0.18), ( 0.04, 1.78, 0.18),
                   (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(ND_ZOMBIE_EYE), 2.0, em=2.0)
        # Articulated arms pivoted at local origin (0, 0, 0) = shoulder joint y=1.40!
        push_tube(va, (-0.28, 0.0, 0.04), (-0.26, -0.12, 0.56), 0.075, 0.052, float(ND_ZOMBIE_UNIFORM), segments=7, mat=2.0)
        push_tube(va, ( 0.28, 0.0, 0.04), ( 0.26, -0.12, 0.56), 0.075, 0.052, float(ND_ZOMBIE_UNIFORM), segments=7, mat=2.0)
        push_ellipsoid(va, -0.26, -0.13, 0.60, 0.055, 0.045, 0.07, float(ND_ZOMBIE_SKIN), rings=4, sectors=6, mat=2.0)
        push_ellipsoid(va,  0.26, -0.13, 0.60, 0.055, 0.045, 0.07, float(ND_ZOMBIE_SKIN), rings=4, sectors=6, mat=2.0)
    else:
        _push_box(vb, -0.22, 0.0, -0.10, -0.04, 0.88, 0.10, float(ND_ZOMBIE_UNIFORM), mat=2.0)
        _push_box(vb,  0.04, 0.0, -0.10,  0.22, 0.88, 0.10, float(ND_ZOMBIE_UNIFORM), mat=2.0)
        _push_box(vb, -0.25, 0.86, -0.14,  0.25, 1.54, 0.14, float(ND_ZOMBIE_UNIFORM), mat=2.0)
        _push_box(vb, -0.16, 1.54, -0.14,  0.16, 1.92, 0.16, float(ND_ZOMBIE_SKIN), mat=2.0)
        _push_quad(vb, (-0.11, 1.72, 0.17), (-0.04, 1.72, 0.17), (-0.04, 1.78, 0.17), (-0.11, 1.78, 0.17),
                   (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(ND_ZOMBIE_EYE), 2.0, em=2.0)
        _push_quad(vb, ( 0.04, 1.72, 0.17), ( 0.11, 1.72, 0.17), ( 0.11, 1.78, 0.17), ( 0.04, 1.78, 0.17),
                   (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(ND_ZOMBIE_EYE), 2.0, em=2.0)
        _push_box(va, -0.36, -0.16, 0.04, -0.22, 0.02, 0.64, float(ND_ZOMBIE_UNIFORM), mat=2.0)
        _push_box(va,  0.22, -0.16, 0.04,  0.36, 0.02, 0.64, float(ND_ZOMBIE_UNIFORM), mat=2.0)
    return Mesh(np.array(vb, dtype=np.float32)), Mesh(np.array(va, dtype=np.float32))


def _build_zombie_mesh(detailed: bool = True) -> Mesh:
    """Combined single-mesh Nazi Zombie (kept for static screenshot & compatibility callers)."""
    v: list[float] = []
    if detailed:
        push_cylinder(v, -0.13, 0.0, 0.0, 0.88, 0.08, 0.095, float(ND_ZOMBIE_UNIFORM), segments=8, mat=2.0)
        push_cylinder(v,  0.13, 0.0, 0.0, 0.88, 0.08, 0.095, float(ND_ZOMBIE_UNIFORM), segments=8, mat=2.0)
        push_bevel_box(v, -0.25, 0.85, -0.14, 0.25, 1.54, 0.14, float(ND_ZOMBIE_UNIFORM), bevel=0.04, mat=2.0)
        push_ellipsoid(v, 0.0, 1.48, 0.0, 0.30, 0.12, 0.16, float(ND_ZOMBIE_UNIFORM), rings=4, sectors=8, mat=2.0)
        push_tube(v, (-0.28, 1.40, 0.04), (-0.26, 1.28, 0.56), 0.075, 0.052, float(ND_ZOMBIE_UNIFORM), segments=7, mat=2.0)
        push_tube(v, ( 0.28, 1.40, 0.04), ( 0.26, 1.28, 0.56), 0.075, 0.052, float(ND_ZOMBIE_UNIFORM), segments=7, mat=2.0)
        push_ellipsoid(v, -0.26, 1.27, 0.60, 0.055, 0.045, 0.07, float(ND_ZOMBIE_SKIN), rings=4, sectors=6, mat=2.0)
        push_ellipsoid(v,  0.26, 1.27, 0.60, 0.055, 0.045, 0.07, float(ND_ZOMBIE_SKIN), rings=4, sectors=6, mat=2.0)
        push_ellipsoid(v, 0.0, 1.72, 0.02, 0.16, 0.20, 0.17, float(ND_ZOMBIE_SKIN), rings=6, sectors=10, mat=2.0)
        _push_quad(v, (-0.11, 1.72, 0.18), (-0.04, 1.72, 0.18), (-0.04, 1.78, 0.18), (-0.11, 1.78, 0.18),
                   (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(ND_ZOMBIE_EYE), 2.0, em=2.0)
        _push_quad(v, ( 0.04, 1.72, 0.18), ( 0.11, 1.72, 0.18), ( 0.11, 1.78, 0.18), ( 0.04, 1.78, 0.18),
                   (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(ND_ZOMBIE_EYE), 2.0, em=2.0)
    else:
        _push_box(v, -0.22, 0.0, -0.10, -0.04, 0.88, 0.10, float(ND_ZOMBIE_UNIFORM), mat=2.0)
        _push_box(v,  0.04, 0.0, -0.10,  0.22, 0.88, 0.10, float(ND_ZOMBIE_UNIFORM), mat=2.0)
        _push_box(v, -0.25, 0.86, -0.14,  0.25, 1.54, 0.14, float(ND_ZOMBIE_UNIFORM), mat=2.0)
        _push_box(v, -0.36, 1.24, 0.04, -0.22, 1.42, 0.64, float(ND_ZOMBIE_UNIFORM), mat=2.0)
        _push_box(v,  0.22, 1.24, 0.04,  0.36, 1.42, 0.64, float(ND_ZOMBIE_UNIFORM), mat=2.0)
        _push_box(v, -0.16, 1.54, -0.14,  0.16, 1.92, 0.16, float(ND_ZOMBIE_SKIN), mat=2.0)
        _push_quad(v, (-0.11, 1.72, 0.17), (-0.04, 1.72, 0.17), (-0.04, 1.78, 0.17), (-0.11, 1.78, 0.17),
                   (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(ND_ZOMBIE_EYE), 2.0, em=2.0)
        _push_quad(v, ( 0.04, 1.72, 0.17), ( 0.11, 1.72, 0.17), ( 0.11, 1.78, 0.17), ( 0.04, 1.78, 0.17),
                   (0, 0, 1), (0, 0), (1, 0), (1, 1), (0, 1), float(ND_ZOMBIE_EYE), 2.0, em=2.0)
    return Mesh(np.array(v, dtype=np.float32))


def _build_weapon_meshes(detailed: bool = True) -> dict[str, Mesh]:
    """Build distinct 3D foreground weapon meshes (sculpted cylindrical barrels & Ray Gun rings when detailed=True!)."""
    out: dict[str, Mesh] = {}

    def make(style: str) -> Mesh:
        v: list[float] = []
        if style == "raygun":
            if detailed:
                push_bevel_box(v, -0.020, -0.092, -0.03, 0.020, -0.014, 0.03, float(ND_RAYGUN_RED), bevel=0.005, mat=1.0)
                push_tube(v, (0.0, 0.012, -0.05), (0.0, 0.014, 0.14), 0.032, 0.028, float(ND_RAYGUN_RED), segments=10, mat=1.0)
                push_tube(v, (0.0, 0.014, 0.14), (0.0, 0.015, 0.34), 0.022, 0.012, float(ND_GUN_METAL), segments=10, mat=1.0)
                for rz, rw in ((0.16, 0.038), (0.22, 0.033), (0.28, 0.028), (0.335, 0.022)):
                    push_tube(v, (0.0, 0.015, rz), (0.0, 0.015, rz + 0.016), rw, rw, float(ND_PLASMA_GREEN), segments=12, mat=1.0, em=2.0)
                push_ellipsoid(v, 0.0, 0.044, 0.05, 0.022, 0.016, 0.055, float(ND_PLASMA_GREEN), rings=5, sectors=10, mat=1.0, em=2.0)
            else:
                _push_box(v, -0.020, -0.092, -0.03, 0.020, -0.015, 0.03, float(ND_RAYGUN_RED), mat=1.0, inc_bot=True)
                _push_box(v, -0.030, -0.015, -0.05, 0.030,  0.036, 0.14, float(ND_RAYGUN_RED), mat=1.0, inc_bot=True)
                _push_box(v, -0.018,  0.000,  0.14, 0.018,  0.030, 0.34, float(ND_GUN_METAL),  mat=1.0, inc_bot=True)
                for rz, rw in ((0.16, 0.036), (0.22, 0.032), (0.28, 0.028), (0.33, 0.022)):
                    _push_box(v, -rw, -0.008, rz, rw, 0.038, rz + 0.016, float(ND_PLASMA_GREEN), mat=1.0, em=2.0, inc_bot=True)
                _push_box(v, -0.020, 0.036, 0.00, 0.020, 0.054, 0.11, float(ND_PLASMA_GREEN), mat=1.0, em=2.0)
                _push_box(v, -0.006, 0.036, 0.12, 0.006, 0.060, 0.14, float(ND_GUN_METAL), mat=1.0)
        elif style in ("pistol", "magnum"):
            bl = 0.24 if style == "magnum" else 0.19
            _push_box(v, -0.020, -0.090, -0.04, 0.020, -0.010, 0.02, float(ND_GUN_WOOD),  mat=1.0, inc_bot=True)
            if detailed:
                push_bevel_box(v, -0.022, -0.010, -0.05, 0.022, 0.034, 0.10, float(ND_GUN_METAL), bevel=0.005, mat=1.0)
                push_tube(v, (0.0, 0.016, 0.08), (0.0, 0.016, bl), 0.016, 0.014, float(ND_GUN_METAL), segments=8, mat=1.0)
                if style == "magnum":
                    push_tube(v, (0.0, 0.010, 0.025), (0.0, 0.010, 0.095), 0.030, 0.030, float(ND_GUN_METAL), segments=10, mat=1.0)
            else:
                _push_box(v, -0.024, -0.010, -0.05, 0.024,  0.038, bl,   float(ND_GUN_METAL), mat=1.0, inc_bot=True)
                if style == "magnum":
                    _push_box(v, -0.030, -0.014, 0.03, 0.030, 0.032, 0.10, float(ND_GUN_METAL), mat=1.0, inc_bot=True)
        elif style == "shotgun":
            _push_box(v, -0.028, -0.055, -0.14, 0.028, 0.018, 0.12, float(ND_GUN_WOOD),  mat=1.0, inc_bot=True)
            if detailed:
                push_tube(v, (-0.013, 0.028, 0.06), (-0.013, 0.028, 0.45), 0.013, 0.012, float(ND_GUN_METAL), segments=8, mat=1.0)
                push_tube(v, ( 0.013, 0.028, 0.06), ( 0.013, 0.028, 0.45), 0.013, 0.012, float(ND_GUN_METAL), segments=8, mat=1.0)
                push_tube(v, (0.0, -0.002, 0.13), (0.0, -0.002, 0.32), 0.024, 0.022, float(ND_GUN_WOOD), segments=8, mat=1.0)
            else:
                _push_box(v, -0.024,  0.012,  0.06, 0.024, 0.048, 0.44, float(ND_GUN_METAL), mat=1.0, inc_bot=True)
                _push_box(v, -0.028, -0.018,  0.14, 0.028, 0.014, 0.32, float(ND_GUN_WOOD),  mat=1.0, inc_bot=True)
        elif style == "smg":
            _push_box(v, -0.026, -0.050, -0.10, 0.026, 0.032, 0.22, float(ND_GUN_METAL), mat=1.0, inc_bot=True)
            if detailed:
                push_tube(v, (0.0, 0.016, 0.20), (0.0, 0.016, 0.38), 0.014, 0.011, float(ND_GUN_METAL), segments=8, mat=1.0)
            else:
                _push_box(v, -0.014,  0.004,  0.22, 0.014, 0.028, 0.36, float(ND_GUN_METAL), mat=1.0, inc_bot=True)
            _push_box(v, -0.014, -0.145,  0.12, 0.014, -0.04, 0.17, float(ND_GUN_METAL), mat=1.0, inc_bot=True)
        elif style == "lmg":
            _push_box(v, -0.042, -0.045, -0.12, 0.042, 0.048, 0.24, float(ND_GUN_METAL), mat=1.0, inc_bot=True)
            if detailed:
                push_tube(v, (0.0, 0.018, 0.22), (0.0, 0.018, 0.54), 0.024, 0.018, float(ND_GUN_METAL), segments=10, mat=1.0)
                push_tube(v, (-0.095, -0.022, 0.11), (-0.040, -0.022, 0.11), 0.045, 0.045, float(ND_GUN_WOOD), segments=10, mat=1.0)
            else:
                _push_box(v, -0.024, -0.008,  0.24, 0.024, 0.040, 0.52, float(ND_GUN_METAL), mat=1.0, inc_bot=True)
                _push_box(v, -0.095, -0.065,  0.06, -0.040, 0.020, 0.16, float(ND_GUN_WOOD),  mat=1.0, inc_bot=True)
        else:  # rifle
            _push_box(v, -0.026, -0.055, -0.14, 0.026, 0.016, 0.24, float(ND_GUN_WOOD),  mat=1.0, inc_bot=True)
            if detailed:
                push_tube(v, (0.0, 0.024, 0.02), (0.0, 0.024, 0.48), 0.015, 0.011, float(ND_GUN_METAL), segments=8, mat=1.0)
            else:
                _push_box(v, -0.016,  0.012,  0.02, 0.016, 0.038, 0.46, float(ND_GUN_METAL), mat=1.0, inc_bot=True)
        return Mesh(np.array(v, dtype=np.float32))

    for st in ("pistol", "rifle", "smg", "shotgun", "lmg", "magnum", "raygun"):
        out[st] = make(st)
    return out


def _build_orb_mesh(tex: int, r: float = 0.14, em: float = 2.0, detailed: bool = True) -> Mesh:
    v: list[float] = []
    if detailed:
        push_ellipsoid(v, 0.0, 0.0, 0.0, r, r, r, float(tex), rings=6, sectors=10, em=em)
    else:
        _push_box(v, -r, -r, -r, r, r, r, float(tex), float(tex), uv_full=True, em=em, inc_bot=True)
    return Mesh(np.array(v, dtype=np.float32))


class NachtGame:
    """Complete simulation state for Tape 05: Nacht der Untoten (callable headless for testing!)."""

    def __init__(self, world: dict, mode: str = "classic", seed: int = 1945):
        self.rng = random.Random(seed)
        self.mode = mode  # "classic" | "rampage"
        self.colliders = world["colliders"]
        self.windows: list[BarricadeWindow] = world["windows"]
        self.barriers: list[UnlockBarrier] = world["barriers"]
        self.wall_buys: list[WallBuy] = world["wall_buys"]
        self.box_pos: np.ndarray = world["box_pos"]
        self.nav = self._build_nav()
        self.reset()

    def _build_nav(self) -> NavGrid3D:
        """Build unified dynamic 3D A* NavGrid wired directly to HELP DOOR, START STAIRS & HELP STAIRS!"""
        nav_stairs = [
            NavStair(
                stair_id=idx,
                name=st.name,
                from_floor=0,
                to_floor=1,
                x0=float(st.x0),
                x1=float(st.x1),
                z_bot=float(st.z_bot),
                z_top=float(st.z_top),
                y_bot=FLOOR_Y[0],
                y_top=FLOOR_Y[1],
                barrier_id=st.barrier_id,
            )
            for idx, st in enumerate(STAIRS)
        ]
        nav_barriers = [
            NavBarrier(b.bid, b.floor, b.x0, b.z0, b.x1, b.z1, opened=b.opened)
            for b in self.barriers
        ]
        return NavGrid3D(
            num_floors=2,
            gw=BUNKER_W,
            gd=BUNKER_D,
            floor_ys=FLOOR_Y,
            static_colliders=list(self.colliders),
            stairs=nav_stairs,
            barriers=nav_barriers,
            agent_radius=0.29,
            seed_pos=None,
        )

    def open_barrier(self, bid: str) -> bool:
        """Open a door/stair debris barrier AND immediately refresh the live 3D navgraph & zombie paths!"""
        for b in self.barriers:
            if b.bid == bid and not b.opened:
                b.opened = True
                self.unlocked_rooms.add(b.opens_room)
                self.nav.set_barrier_open(bid, True)
                for z in self.zombies:
                    if z.agent is not None:
                        z.agent.repath_cd = 0.0
                return True
        return False

    def reset(self) -> None:
        self.px, self.feet_y, self.pz = 4.5, 0.0, 8.0
        self.yaw, self.pitch = -math.pi * 0.5, 0.0
        self.bob_phase = self.step_accum = 0.0
        self.points = 500
        self.kills = 0
        self.headshots = 0
        self.round_num = 1
        self.round_wait_t = 0.0
        self.zombies_to_spawn = 6
        self.spawn_cd = 1.2
        self.round_repair_pts = 0

        # 3-Hit Down Health System!
        self.hits_taken = 0
        self.regen_timer = 0.0
        self.blood_flash = 0.0
        self.state = "playing"  # playing | downed

        # Weapons (2-slot WaW carry!)
        self.slots: list[WeaponSlot] = [WeaponSlot("m1911", 8, 80)]
        self.active_slot = 0
        self.fire_cd = 0.0
        self.reload_t = 0.0
        self.knife_cd = 0.0
        self.recoil_kick = 0.0
        self.muzzle_t = 0.0
        self.muzzle_col = np.array([1.0, 0.78, 0.34], dtype=np.float32)
        self.hitmarker_t = 0.0
        self.hitmarker_hs = False
        self.ads = False

        # Unlocked zones & barriers (synced immediately with NavGrid3D!)
        self.unlocked_rooms: set[str] = {"start"}
        for b in self.barriers:
            b.opened = False
            self.nav.set_barrier_open(b.bid, False)
        for w in self.windows:
            w.planks = 6

        # Mystery Box state
        self.box_state = "IDLE"  # IDLE | ROLLING | OFFER
        self.box_t = 0.0
        self.box_display_wid = "raygun"
        self.box_result_wid = "raygun"

        # Entities & Powerups
        self.zombies: list[Zombie] = []
        self.next_zid = 1
        self.bolts: list[PlasmaBolt] = []
        self.powerups: list[PowerUp] = []
        self.insta_kill_t = 0.0
        self.repair_hold_t = 0.0
        self.banner = "RAMPAGE MODE — INSTANT SPRINTERS!" if self.mode == "rampage" else "ROUND 1 — SURVIVE THE UNDEAD"
        self.banner_t = 3.5

        # Debug Weapon-Testing Flags
        self.debug_mode = False
        self.godmode = False
        self._debug_cycle_idx = 0

    def cur_slot(self) -> WeaponSlot:
        return self.slots[self.active_slot]

    def cur_def(self) -> WeaponDef:
        return WEAPON_BY_ID[self.cur_slot().wid]

    def give_weapon(self, wid: str) -> None:
        wdef = WEAPON_BY_ID[wid]
        for idx, sl in enumerate(self.slots):
            if sl.wid == wid:
                sl.mag = wdef.mag
                sl.reserve = wdef.reserve
                self.active_slot = idx
                self.reload_t = 0.0
                return
        if len(self.slots) < 2:
            self.slots.append(WeaponSlot(wid, wdef.mag, wdef.reserve))
            self.active_slot = len(self.slots) - 1
        else:
            self.slots[self.active_slot] = WeaponSlot(wid, wdef.mag, wdef.reserve)
        self.reload_t = 0.0

    def debug_next_weapon(self) -> str:
        self._debug_cycle_idx = (self._debug_cycle_idx + 1) % len(WEAPONS)
        w = WEAPONS[self._debug_cycle_idx]
        self.give_weapon(w.wid)
        self.banner = f"[DEBUG] EQUIPPED: {w.name}"
        self.banner_t = 2.0
        return w.wid

    def current_floor(self, y: float) -> int:
        return 1 if y > 1.7 else 0

    def floor_y_at(self, x: float, z: float, cur_y: float) -> float:
        for st in STAIRS:
            if st.contains_xz(x, z, pad=0.14):
                sh = st.height_at(z)
                if abs(sh - cur_y) < 1.25:
                    return sh
        return FLOOR_Y[self.current_floor(cur_y)]

    def can_move_to(self, x: float, z: float, fy: float, radius: float = 0.34, ignore_barriers: bool = False) -> bool:
        if x < 0.25 or x > BUNKER_W - 0.25 or z < 0.25 or z > BUNKER_D - 0.25:
            return False
        on_stair = None
        for st in STAIRS:
            if st.contains_xz(x, z, pad=0.06) and abs(st.height_at(z) - fy) < 1.1:
                on_stair = st
                break
        fl = self.current_floor(fy)
        if on_stair is None and fl == 1:
            for st in STAIRS:
                if st.contains_xz(x, z, pad=-0.04) and abs(z - st.z_top) > 0.75:
                    return False
        for cf, x0, z0, x1, z1 in self.colliders:
            if cf != fl:
                continue
            if (x + radius > x0) and (x - radius < x1) and (z + radius > z0) and (z - radius < z1):
                return False
        if not ignore_barriers:
            for b in self.barriers:
                if b.opened or b.floor != fl:
                    continue
                if (x + radius > b.x0) and (x - radius < b.x1) and (z + radius > b.z0) and (z - radius < b.z1):
                    return False
        return True

    def can_player_move_to(self, x: float, z: float, fy: float) -> bool:
        """Solid movement check for player that ALSO prevents clipping straight inside zombies' bodies!"""
        if not self.can_move_to(x, z, fy, radius=0.34):
            return False
        for zmb in self.zombies:
            if not zmb.alive or zmb.state != "CHASE":
                continue
            if abs(zmb.y - fy) > 1.0:
                continue
            cur_d = math.hypot(self.px - zmb.x, self.pz - zmb.z)
            new_d = math.hypot(x - zmb.x, z - zmb.z)
            # Block moving CLOSER than MIN_PLAYER_ZOMBIE_DIST (allow moving AWAY so player never gets wedged!)
            if new_d < MIN_PLAYER_ZOMBIE_DIST and new_d < cur_d:
                return False
        return True

    def _spawn_zombie(self) -> None:
        active_wins = [w for w in self.windows if w.room in self.unlocked_rooms]
        if not active_wins:
            active_wins = [self.windows[0]]
        win = self.rng.choice(active_wins)
        sx, sy, sz = win.spawn_outside(self.rng.uniform(5.5, 9.0))
        # Classic WaW zombie HP scaling: Round 1=150, +100/round up to R9, then *1.1x!
        hp = 150.0 + (self.round_num - 1) * 100.0 if self.round_num <= 9 else 950.0 * (1.1 ** (self.round_num - 9))
        if self.mode == "rampage":
            spd = min(5.1, 4.45 + self.round_num * 0.08)  # Immediate sprinting sprinters from Round 1!
        else:
            base = 1.65 if self.round_num == 1 else (2.40 if self.round_num == 2 else (3.35 if self.round_num == 3 else 4.25))
            spd = min(4.9, base + self.rng.uniform(-0.18, 0.28))
        self.zombies.append(Zombie(self.next_zid, win.win_id, sx, sy, sz, 0.0, hp, hp, spd))
        self.next_zid += 1

    def fire_weapon(self, cam_pos: np.ndarray, look_dir: np.ndarray, audio: SoundBank | None, muted: bool) -> bool:
        if self.state != "playing" or self.fire_cd > 0.0 or self.reload_t > 0.0:
            return False
        sl = self.cur_slot()
        wd = self.cur_def()
        if sl.mag <= 0:
            self.start_reload(audio, muted)
            return False
        sl.mag -= 1
        self.fire_cd = 60.0 / wd.rpm
        self.recoil_kick = min(1.0, self.recoil_kick + wd.recoil * 7.5)
        self.muzzle_t = 0.075
        self.muzzle_col = np.array([0.22, 1.0, 0.42] if wd.is_plasma else [1.0, 0.78, 0.32], dtype=np.float32)
        if audio:
            audio.play_oneshot(wd.sfx, 0.88, muted)

        if wd.is_plasma:
            # Fire glowing emerald Ray Gun plasma bolt!
            vel = look_dir * 29.0
            sp = cam_pos + look_dir * 0.55
            self.bolts.append(PlasmaBolt(float(sp[0]), float(sp[1]), float(sp[2]), float(vel[0]), float(vel[1]), float(vel[2])))
            return True

        # Hitscan bullets / shotgun pellets with head vs. body detection!
        eff_spread = wd.spread * (0.35 if self.ads else 1.0)
        for _ in range(wd.pellets):
            d = look_dir + np.array([
                self.rng.uniform(-eff_spread, eff_spread),
                self.rng.uniform(-eff_spread, eff_spread),
                self.rng.uniform(-eff_spread, eff_spread),
            ], dtype=np.float32)
            d /= max(float(np.linalg.norm(d)), 1e-5)
            self._trace_bullet(cam_pos, d, wd, audio, muted)
        if sl.mag == 0 and sl.reserve > 0:
            self.start_reload(audio, muted)
        return True

    def _trace_bullet(self, origin: np.ndarray, direction: np.ndarray, wd: WeaponDef, audio: SoundBank | None, muted: bool) -> None:
        best_z: Zombie | None = None
        best_t = 36.0
        best_hs = False
        for z in self.zombies:
            if not z.alive:
                continue
            # Check ray distance to zombie vertical capsule (y..y+1.94)
            to_z = np.array([z.x - float(origin[0]), z.y + 1.15 - float(origin[1]), z.z - float(origin[2])], dtype=np.float32)
            proj_t = float(np.dot(to_z, direction))
            if proj_t < 0.2 or proj_t > best_t:
                continue
            hit_p = origin + direction * proj_t
            dx_h = float(hit_p[0]) - z.x
            dz_h = float(hit_p[2]) - z.z
            hy = float(hit_p[1]) - z.y
            r_xz = math.hypot(dx_h, dz_h)
            if 1.50 <= hy <= 1.98 and r_xz < 0.26:
                best_t, best_z, best_hs = proj_t, z, True
            elif 0.05 <= hy < 1.50 and r_xz < 0.36:
                best_t, best_z, best_hs = proj_t, z, False
        if best_z is not None:
            dmg = 99999.0 if self.insta_kill_t > 0.0 else (wd.dmg * (wd.hs_mult if best_hs else 1.0))
            self._damage_zombie(best_z, dmg, best_hs, is_knife=False, audio=audio, muted=muted)

    def _damage_zombie(self, z: Zombie, dmg: float, is_hs: bool, is_knife: bool, audio: SoundBank | None, muted: bool) -> None:
        z.hp -= dmg
        z.hit_flash = 0.14
        self.hitmarker_t = 0.16
        self.hitmarker_hs = is_hs
        if not is_knife:
            self.points += 10
        if z.hp <= 0.0 and z.alive:
            z.alive = False
            self.kills += 1
            if is_hs:
                self.headshots += 1
            self.points += 130 if is_knife else (100 if is_hs else 60)
            # Rare WaW Power-Up Drop (Max Ammo or Insta-Kill) inside the bunker!
            if z.state == "CHASE" and self.rng.random() < 0.095:
                kind = self.rng.choice(["MAX AMMO", "INSTA-KILL"])
                self.powerups.append(PowerUp(kind, z.x, z.y + 0.75, z.z))

    def melee_knife(self, cam_pos: np.ndarray, look_dir: np.ndarray, audio: SoundBank | None, muted: bool) -> bool:
        if self.state != "playing" or self.knife_cd > 0.0:
            return False
        self.knife_cd = 0.52
        self.recoil_kick = 0.85
        if audio:
            audio.play_oneshot("nacht_knife", 0.85, muted)
        best_z = None
        best_d = 2.15
        for z in self.zombies:
            if not z.alive:
                continue
            to_z = np.array([z.x, z.y + 1.2, z.z], dtype=np.float32) - cam_pos
            d = float(np.linalg.norm(to_z))
            if d < best_d and float(np.dot(look_dir, to_z / max(d, 1e-5))) > 0.55:
                best_d, best_z = d, z
        if best_z is not None:
            self._damage_zombie(best_z, 99999.0 if self.insta_kill_t > 0.0 else 150.0, False, True, audio, muted)
            return True
        return False

    def start_reload(self, audio: SoundBank | None, muted: bool) -> None:
        sl = self.cur_slot()
        wd = self.cur_def()
        if self.reload_t > 0.0 or sl.mag >= wd.mag or sl.reserve <= 0:
            return
        self.reload_t = wd.reload_t
        if audio:
            audio.play_oneshot("nacht_reload", 0.82, muted)

    def start_next_round(self, audio: SoundBank | None, muted: bool) -> None:
        self.round_num += 1
        self.zombies_to_spawn = 6 + self.round_num * 3
        self.round_repair_pts = 0
        self.spawn_cd = 0.6
        self.banner = f"ROUND {self.round_num}"
        self.banner_t = 3.0
        if audio:
            audio.play_oneshot("nacht_round_change", 0.92, muted)

    def step(self, dt: float, audio: SoundBank | None, muted: bool) -> None:
        if self.state != "playing":
            return
        self.fire_cd = max(0.0, self.fire_cd - dt)
        self.knife_cd = max(0.0, self.knife_cd - dt)
        self.recoil_kick = max(0.0, self.recoil_kick - dt * 6.5)
        self.muzzle_t = max(0.0, self.muzzle_t - dt)
        self.hitmarker_t = max(0.0, self.hitmarker_t - dt)
        self.blood_flash = max(0.0, self.blood_flash - dt * 2.0)
        self.banner_t = max(0.0, self.banner_t - dt)
        self.insta_kill_t = max(0.0, self.insta_kill_t - dt)

        # Reload completion
        if self.reload_t > 0.0:
            self.reload_t = max(0.0, self.reload_t - dt)
            if self.reload_t <= 0.0:
                sl = self.cur_slot()
                wd = self.cur_def()
                need = wd.mag - sl.mag
                take = min(need, sl.reserve)
                sl.mag += take
                sl.reserve -= take

        # 3-Hit Health Regeneration (after 4.5s without taking a swipe!)
        if self.hits_taken > 0:
            self.regen_timer -= dt
            if self.regen_timer <= 0.0:
                self.hits_taken = 0

        # Mystery Box Roulette Timer
        if self.box_state == "ROLLING":
            self.box_t -= dt
            if int(self.box_t * 14.0) != int((self.box_t + dt) * 14.0):
                self.box_display_wid = self.rng.choice(BOX_POOL)
            if self.box_t <= 0.0:
                self.box_state = "OFFER"
                self.box_t = 7.5
                self.box_display_wid = self.box_result_wid
        elif self.box_state == "OFFER":
            self.box_t -= dt
            if self.box_t <= 0.0:
                self.box_state = "IDLE"

        # Round Progression (Classic = 10.0s downtime, Rampage = 2.5s downtime!)
        alive_z = [z for z in self.zombies if z.alive]
        if self.round_wait_t > 0.0:
            self.round_wait_t -= dt
            if self.round_wait_t <= 0.0:
                self.start_next_round(audio, muted)
        else:
            if self.zombies_to_spawn > 0 and len(alive_z) < 20:
                self.spawn_cd -= dt
                if self.spawn_cd <= 0.0:
                    self._spawn_zombie()
                    self.zombies_to_spawn -= 1
                    self.spawn_cd = 0.72 if self.mode == "rampage" else max(0.85, 2.35 - self.round_num * 0.14)
            elif self.zombies_to_spawn <= 0 and len(alive_z) == 0:
                self.round_wait_t = 2.5 if self.mode == "rampage" else 10.0
                self.banner = f"ROUND {self.round_num} CLEARED!"
                self.banner_t = 2.4

        # Ray Gun Emerald Plasma Bolts (with explosive 2.8m splash blast!)
        for b in self.bolts:
            if not b.alive:
                continue
            b.life -= dt
            b.x += b.vx * dt; b.y += b.vy * dt; b.z += b.vz * dt
            hit = (b.life <= 0.0 or b.y <= 0.05 or b.x < -12 or b.x > 32 or b.z < -12 or b.z > 28)
            if not hit:
                for z in alive_z:
                    if abs(b.y - (z.y + 1.1)) < 1.05 and math.hypot(b.x - z.x, b.z - z.z) < 0.58:
                        hit = True; break
            if hit:
                b.alive = False
                for z in alive_z:
                    if z.alive and math.sqrt((z.x - b.x) ** 2 + (z.y + 1.0 - b.y) ** 2 + (z.z - b.z) ** 2) < 2.9:
                        self._damage_zombie(z, 99999.0 if self.insta_kill_t > 0.0 else 520.0, False, False, audio, muted)
        self.bolts = [b for b in self.bolts if b.alive]

        # Power-Ups Pickup Check
        for pu in self.powerups:
            pu.life -= dt
            if math.hypot(pu.x - self.px, pu.z - self.pz) < 1.35 and abs(pu.y - (self.feet_y + 0.75)) < 1.5:
                pu.life = 0.0
                if audio:
                    audio.play_oneshot("nacht_powerup", 0.95, muted)
                if pu.kind == "MAX AMMO":
                    for sl in self.slots:
                        sl.reserve = WEAPON_BY_ID[sl.wid].reserve
                    self.banner = "MAX AMMO!"
                else:
                    self.insta_kill_t = 22.0
                    self.banner = "INSTA-KILL! (22s)"
                self.banner_t = 2.6
        self.powerups = [p for p in self.powerups if p.life > 0.0]

        # Zombie AI (Approach -> Tear Planks -> Vault -> Dynamic 3D A* Chase with Solid Separation & CoD Swing Wind-Up!)
        p_fl = self.current_floor(self.feet_y)
        can_z_flat = lambda zx, zz, zy: self.can_move_to(zx, zz, zy, radius=0.28)
        chase_agents: list[NavAgent3D] = []
        exterior_z: list[Zombie] = []

        for z in alive_z:
            z.hit_flash = max(0.0, z.hit_flash - dt)
            z.attack_cd = max(0.0, z.attack_cd - dt)
            z.groan_cd -= dt
            if z.groan_cd <= 0.0:
                z.groan_cd = self.rng.uniform(4.5, 9.0)
                if audio and math.hypot(z.x - self.px, z.z - self.pz) < 18.0:
                    audio.play_oneshot("nacht_zombie_groan", 0.35, muted)

            win = self.windows[z.win_id]
            if z.state == "APPROACH":
                tx, ty, tz = win.sill_outside()
                # Stagger lateral sill slots so multiple zombies approaching one window don't merge into one body!
                slot_off = ((z.zid % 3) - 1) * 0.44
                if win.axis == "x":
                    tx += slot_off
                else:
                    tz += slot_off
                dx, dz = tx - z.x, tz - z.z
                d = math.hypot(dx, dz)
                if d < 0.38:
                    z.state = "TEAR"
                    z.state_t = 1.05
                else:
                    step = min(d, z.speed * dt)
                    z.x += (dx / d) * step; z.z += (dz / d) * step; z.y = ty
                    z.yaw = lerp_angle(z.yaw, math.atan2(dx, dz), 8.0 * dt)
                exterior_z.append(z)
            elif z.state == "TEAR":
                if win.planks > 0:
                    z.state_t -= dt
                    if z.state_t <= 0.0:
                        win.planks -= 1
                        z.state_t = 0.85 if self.mode == "rampage" else 1.15
                        if audio:
                            audio.play_oneshot("nacht_plank_break", 0.72, muted)
                else:
                    # Wait briefly if another zombie is currently occupying the exact vault landing spot!
                    ix, iy, iz = win.center_inside()
                    blocked_vault = any(
                        (oz is not z) and oz.alive and abs(oz.y - iy) < 1.0
                        and math.hypot(oz.x - ix, oz.z - iz) < 0.82
                        for oz in alive_z
                    )
                    if not blocked_vault:
                        z.state = "VAULT"
                        z.state_t = 0.65
                exterior_z.append(z)
            elif z.state == "VAULT":
                tx, ty, tz = win.center_inside()
                dx, dz = tx - z.x, tz - z.z
                d = math.hypot(dx, dz)
                if d < 0.25:
                    z.state = "CHASE"
                    z.x, z.y, z.z = tx, ty, tz
                    z.agent = NavAgent3D(z.x, z.y, z.z, yaw=z.yaw, radius=0.29, turn_rate=7.8)
                else:
                    step = min(d, 2.6 * dt)
                    z.x += (dx / d) * step; z.z += (dz / d) * step; z.y = ty
                    z.yaw = lerp_angle(z.yaw, math.atan2(dx, dz), 8.0 * dt)
            else:  # CHASE inside bunker via unified NavGrid3D + NavAgent3D!
                if z.agent is None:
                    z.agent = NavAgent3D(z.x, z.y, z.z, yaw=z.yaw, radius=0.29, turn_rate=7.8)
                ag = z.agent

                # Slight unique flank target offset when approaching on same floor so hordes fan into a clean arc!
                d_to_p = math.hypot(self.px - ag.x, self.pz - ag.z)
                same_elev = abs(self.feet_y - ag.y) < 0.95
                gx_t, gz_t = self.px, self.pz
                if same_elev and 1.65 < d_to_p < 5.5:
                    fang = (z.zid * 2.39996) % math.tau
                    fx_t = self.px + math.cos(fang) * 0.62
                    fz_t = self.pz + math.sin(fang) * 0.62
                    if can_z_flat(fx_t, fz_t, self.feet_y):
                        gx_t, gz_t = fx_t, fz_t
                ag.set_goal(self.nav, p_fl, gx_t, gz_t)

                # CoD WaW Style Telegraphed Melee Wind-Up Swing (gives fair split-second dodge leeway!)
                spd_mult = 1.0
                if z.swing_state == "WINDUP":
                    spd_mult = 0.22
                    z.swing_t -= dt
                    ag.yaw = lerp_angle(ag.yaw, math.atan2(self.px - ag.x, self.pz - ag.z), 12.0 * dt)
                    if z.swing_t <= 0.0:
                        z.swing_state = "FOLLOW"
                        z.swing_t = ZOMBIE_SWING_FOLLOW
                        z.attack_cd = 0.95
                        z.swing_side *= -1
                        # Impact frame: ONLY lands if player is STILL inside melee reach after wind-up!
                        if math.hypot(ag.x - self.px, ag.z - self.pz) < 1.50 and abs(ag.y - self.feet_y) < 1.0:
                            if not self.godmode:
                                self.hits_taken += 1
                                self.regen_timer = 4.5
                                self.blood_flash = 1.0
                                if audio:
                                    audio.play_oneshot("nacht_zombie_hit", 0.92, muted)
                                if self.hits_taken >= 3:
                                    self.state = "downed"
                                    if audio:
                                        audio.play_oneshot("jumpscare", 0.70, muted)
                elif z.swing_state == "FOLLOW":
                    spd_mult = 0.35
                    z.swing_t -= dt
                    if z.swing_t <= 0.0:
                        z.swing_state = "NONE"
                else:
                    if same_elev and d_to_p < 1.44 and z.attack_cd <= 0.0:
                        z.swing_state = "WINDUP"
                        z.swing_t = ZOMBIE_SWING_WINDUP
                        spd_mult = 0.22
                        if audio:
                            audio.play_oneshot("nacht_zombie_groan", 0.58, muted)

                # Stop advancing right at crisp melee arm's reach (NEVER clip into player camera!)
                if same_elev and d_to_p <= ZOMBIE_STOP_DIST:
                    ag.yaw = lerp_angle(ag.yaw, math.atan2(self.px - ag.x, self.pz - ag.z), 10.0 * dt)
                else:
                    ag.step(dt, z.speed * spd_mult, self.nav, can_z_flat)
                chase_agents.append(ag)

        # Keep exterior approaching/tearing zombies cleanly separated too!
        for i in range(len(exterior_z)):
            za = exterior_z[i]
            for j in range(i + 1, len(exterior_z)):
                zb = exterior_z[j]
                if abs(za.y - zb.y) > 0.95:
                    continue
                dx = za.x - zb.x
                dz = za.z - zb.z
                d = math.hypot(dx, dz)
                if d < 0.74:
                    if d < 0.01:
                        ang = (za.zid * 1.618 + zb.zid * 2.399) % math.tau
                        ux, uz = math.cos(ang), math.sin(ang)
                    else:
                        ux, uz = dx / d, dz / d
                    push = (0.74 - d) * 0.52
                    za.x += ux * push; za.z += uz * push
                    zb.x -= ux * push; zb.z -= uz * push

        # Enforce hard 4-pass solid crowd & player separation across all active chasing zombies!
        separate_agent_crowd(chase_agents, MIN_ZOMBIE_ZOMBIE_DIST, can_z_flat, iterations=4)
        for z in alive_z:
            if z.state == "CHASE" and z.agent is not None:
                separate_agent_from_player(z.agent, self.px, self.feet_y, self.pz, MIN_PLAYER_ZOMBIE_DIST, can_z_flat)
        separate_agent_crowd(chase_agents, MIN_ZOMBIE_ZOMBIE_DIST, can_z_flat, iterations=2)
        for z in alive_z:
            if z.state == "CHASE" and z.agent is not None:
                separate_agent_from_player(z.agent, self.px, self.feet_y, self.pz, MIN_PLAYER_ZOMBIE_DIST, can_z_flat)
                z.x, z.y, z.z, z.yaw = z.agent.x, z.agent.y, z.agent.z, z.agent.yaw
        self.zombies = [z for z in self.zombies if z.alive]


def _draw_nacht_osd(surf: pygame.Surface, g: NachtGame, fonts: dict, prompt: str, fps: float) -> None:
    surf.fill((0, 0, 0, 0))
    w, h = surf.get_size()
    f_xl, f_lg, f_md, f_sm = fonts["xl"], fonts["lg"], fonts["md"], fonts["sm"]
    white, dim, red, amber, green, cyan, shadow = (238, 236, 224), (186, 184, 172), (222, 34, 30), (244, 206, 102), (112, 242, 132), (112, 232, 240), (8, 8, 8)

    def dtxt(font, text: str, x: int, y: int, col):
        surf.blit(font.render(text, False, shadow), (x + 1, y + 1))
        surf.blit(font.render(text, False, col), (x, y))

    # 3-Hit Down Bloody Screen-Edge Vignette!
    if g.hits_taken >= 1 or g.blood_flash > 0.05:
        b_alpha = int(min(185, g.hits_taken * 52 + g.blood_flash * 75))
        edge = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(edge, (165, 14, 14, b_alpha), (0, 0, w, h), 18 if g.hits_taken >= 2 else 10)
        surf.blit(edge, (0, 0))

    if g.state == "downed":
        veil = pygame.Surface((w, h), pygame.SRCALPHA)
        veil.fill((22, 6, 6, 205))
        surf.blit(veil, (0, 0))
        t1 = "GAME OVER"
        t2 = f"YOU SURVIVED {g.round_num} ROUNDS   |   KILLS: {g.kills}   |   HEADSHOTS: {g.headshots}"
        t3 = "[R] PLAY AGAIN       [ESC] RETURN TO BEDROOM"
        dtxt(f_xl, t1, (w - f_xl.size(t1)[0]) // 2, h // 2 - 44, red)
        dtxt(f_md, t2, (w - f_md.size(t2)[0]) // 2, h // 2 + 2, white)
        dtxt(f_md, t3, (w - f_md.size(t3)[0]) // 2, h // 2 + 34, amber)
        return

    # Crisp FPS Crosshair + Hitmarker!
    cx, cy = w // 2, h // 2
    gap = 4 if g.ads else 8
    ccol = green if g.cur_def().is_plasma else (238, 238, 224, 195)
    pygame.draw.line(surf, ccol, (cx - gap - 5, cy), (cx - gap, cy), 1)
    pygame.draw.line(surf, ccol, (cx + gap, cy), (cx + gap + 5, cy), 1)
    pygame.draw.line(surf, ccol, (cx, cy - gap - 5), (cx, cy - gap), 1)
    pygame.draw.line(surf, ccol, (cx, cy + gap), (cx, cy + gap + 5), 1)
    if g.hitmarker_t > 0.0:
        hmc = amber if g.hitmarker_hs else white
        for dx, dy in ((-5, -5), (5, -5), (-5, 5), (5, 5)):
            pygame.draw.line(surf, hmc, (cx + dx // 2, cy + dy // 2), (cx + dx, cy + dy), 2)

    # Bottom-Left Iconic WaW Crimson Chalk Round Tally!
    if g.round_num <= 5:
        for i in range(min(4, g.round_num)):
            rx = 28 + i * 11
            pygame.draw.line(surf, red, (rx, h - 54), (rx - 2, h - 22), 3)
        if g.round_num == 5:
            pygame.draw.line(surf, red, (22, h - 26), (66, h - 50), 3)
    else:
        dtxt(f_xl, str(g.round_num), 26, h - 52, red)
    mode_tag = "RAMPAGE" if g.mode == "rampage" else "CLASSIC"
    dtxt(f_sm, f"NACHT DER UNTOTEN // {mode_tag}", 26, h - 18, dim)

    # Points Counter (Classic WaW style above ammo!)
    dtxt(f_lg, f"{g.points}", w - f_lg.size(f"{g.points}")[0] - 28, h - 68, amber)
    sl, wd = g.cur_slot(), g.cur_def()
    ammo_s = "RELOADING..." if g.reload_t > 0.0 else f"{sl.mag} / {sl.reserve}"
    dtxt(f_lg, ammo_s, w - f_lg.size(ammo_s)[0] - 28, h - 46, red if sl.mag == 0 else white)
    dtxt(f_sm, wd.name, w - f_sm.size(wd.name)[0] - 28, h - 22, green if wd.is_plasma else dim)

    # Top HUD: Active Power-Up / Prompts / Weapon Debug Bar
    if g.insta_kill_t > 0.0:
        ik = f"INSTA-KILL: {int(g.insta_kill_t)}s"
        dtxt(f_md, ik, (w - f_md.size(ik)[0]) // 2, 18, green)
    if g.debug_mode:
        dbg = f"[WEAPON DEBUG] F4:Cycle({wd.name})  F5:+50k  F6:Ammo  F7:God({'ON' if g.godmode else 'OFF'})  F8:NextRd  FPS:{int(fps)}"
        dtxt(f_sm, dbg, 18, 16, cyan)
    if prompt:
        dtxt(f_md, prompt, (w - f_md.size(prompt)[0]) // 2, h // 2 + 24, amber)
    if g.banner_t > 0.0 and g.banner:
        dtxt(f_lg, g.banner, (w - f_lg.size(g.banner)[0]) // 2, 46, red if "ROUND" in g.banner else amber)


def run_nacht(
    display: DisplayManager,
    post: PostProcessor,
    settings: AppSettings,
    audio: SoundBank,
    mode: str = "classic",
) -> str:
    """Run Tape 05: Nacht der Untoten (CoD: WaW Zombies)."""
    settings.apply_game_default_filter(4)  # Signature WaW Grit / Clean Neo-PS1 FPS filter!
    pygame.display.set_caption("TAPE 05: NACHT DER UNTOTEN")
    pygame.mouse.set_visible(False)
    pygame.event.set_grab(True)
    pygame.mouse.get_rel()

    tex_array = create_texture_array(build_nacht_textures())
    world = build_nacht_world()
    plank_mesh = _build_plank_mesh()
    zombie_body_mesh, zombie_arms_mesh = _build_zombie_parts(detailed=settings.detailed_models)
    weapon_meshes = _build_weapon_meshes(detailed=settings.detailed_models)
    plasma_mesh = _build_orb_mesh(ND_PLASMA_GREEN, r=0.12, em=2.0, detailed=settings.detailed_models)
    powerup_mesh = _build_orb_mesh(ND_POWERUP, r=0.22, em=2.0, detailed=settings.detailed_models)
    beam_mesh = _build_orb_mesh(ND_BOX_GLOW, r=0.25, em=2.0, detailed=settings.detailed_models)
    shader = compile_shader_program(WORLD_VERT_SRC, NACHT_FRAG_SRC)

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
    u_num_l = glGetUniformLocation(shader, "uNumLights")
    u_lpos = glGetUniformLocation(shader, "uLightPos")
    u_lcol = glGetUniformLocation(shader, "uLightCol")
    u_lrng = glGetUniformLocation(shader, "uLightRange")
    u_mpos = glGetUniformLocation(shader, "uMuzzlePos")
    u_mcol = glGetUniformLocation(shader, "uMuzzleCol")
    u_mpow = glGetUniformLocation(shader, "uMuzzlePower")
    u_bpos = glGetUniformLocation(shader, "uBoxPos")
    u_bglow = glGetUniformLocation(shader, "uBoxGlow")
    u_dither = glGetUniformLocation(shader, "uDitherLevels")

    lights = world["bunker_lights"]
    glUniform1i(u_num_l, len(lights))
    glUniform3fv(u_lpos, len(lights), np.array([[l[0], l[1], l[2]] for l in lights], dtype=np.float32))
    glUniform3fv(u_lcol, len(lights), np.array([[l[3], l[4], l[5]] for l in lights], dtype=np.float32))
    glUniform1fv(u_lrng, len(lights), np.array([l[6] for l in lights], dtype=np.float32))
    glUniform3fv(u_bpos, 1, world["box_pos"])

    game = NachtGame(world, mode=mode)
    audio.stop_all()
    audio.start_loop("nacht_ambience", volume=0.90, muted=settings.muted)
    audio.play_oneshot("nacht_round_change", 0.90, settings.muted)

    fonts = {
        "xl": pygame.font.SysFont("consolas", 26, bold=True),
        "lg": pygame.font.SysFont("consolas", 18, bold=True),
        "md": pygame.font.SysFont("consolas", 12, bold=True),
        "sm": pygame.font.SysFont("consolas", 10, bold=False),
    }
    pause_menu = PauseMenu(
        "TAPE 05: NACHT DER UNTOTEN",
        [
            ("WASD / SHIFT", "Move / Sprint"),
            ("LMB / RMB", "Fire / Aim Down Sights"),
            ("R / 1-2 / WHEEL", "Reload / Swap Weapons"),
            ("F", "Quick Melee Knife"),
            ("E (HOLD)", "Buy / Mystery Box / Repair"),
            ("F11 / M", "Fullscreen / Mute Audio"),
            ("ESC", "Pause Menu"),
        ],
        debug_label="[N] WEAPON DEBUG:",
        dev_controls=[
            ("V / P", "Cycle Filter / Resolution"),
            ("N / F3", "Toggle Weapon Debug"),
            ("F4 / F5 / F6", "Cycle Guns / +50k / Ammo"),
            ("F7 / F8", "Godmode / Skip Round"),
        ],
    )

    ident = identity_matrix()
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
                        pause_menu.close(grab_mouse=(game.state == "playing"))
                    elif act == "toggle_debug":
                        game.debug_mode = not game.debug_mode
                    elif act == "eject":
                        outcome = "launcher"; running = False
                    elif act == "quit":
                        outcome = "quit"; running = False
                audio.duck_all_loops(0.18, settings.muted)
                win_w, win_h = display.size
                pause_menu.draw(post.overlay.surface, display, settings, debug_fly=game.debug_mode)
                post.present(win_w, win_h, elapsed, settings, static_intensity=0.0, glitch_burst=0.0, overlay_only=False)
                pygame.display.flip()
                continue

            elapsed += dt
            audio.set_loop_volume("nacht_ambience", 0.90, settings.muted)
            semi_fire = False
            interact_tap = False
            knife_tap = False

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    outcome = "quit"; running = False
                elif event.type == pygame.VIDEORESIZE:
                    display.handle_resize(event.w, event.h)
                elif is_fullscreen_shortcut(event):
                    display.toggle_fullscreen(); pygame.mouse.get_rel()
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        if game.state != "playing":
                            outcome = "launcher"; running = False
                        else:
                            pause_menu.open()
                    elif game.state != "playing" and event.key == pygame.K_r:
                        game.reset()
                        audio.play_oneshot("nacht_round_change", 0.90, settings.muted)
                    elif event.key == pygame.K_r and game.state == "playing":
                        game.start_reload(audio, settings.muted)
                    elif event.key == pygame.K_f and game.state == "playing":
                        knife_tap = True
                    elif event.key == pygame.K_e and game.state == "playing":
                        interact_tap = True
                    elif event.key == pygame.K_1 and len(game.slots) >= 1:
                        game.active_slot = 0; game.reload_t = 0.0
                    elif event.key == pygame.K_2 and len(game.slots) >= 2:
                        game.active_slot = 1; game.reload_t = 0.0
                    elif event.key == pygame.K_q and len(game.slots) >= 2:
                        game.active_slot = 1 - game.active_slot; game.reload_t = 0.0
                    elif event.key == pygame.K_m:
                        settings.muted = not settings.muted
                    elif settings.dev_mode and event.key in (pygame.K_n, pygame.K_F3):
                        game.debug_mode = not game.debug_mode
                        audio.play_oneshot("menu_select", 0.70, settings.muted)
                    elif settings.dev_mode and game.debug_mode and event.key == pygame.K_F4:
                        game.debug_next_weapon()
                        audio.play_oneshot("nacht_buy", 0.70, settings.muted)
                    elif settings.dev_mode and game.debug_mode and event.key == pygame.K_F5:
                        game.points += 50000
                        game.banner = "[DEBUG] +50,000 POINTS"; game.banner_t = 1.6
                        audio.play_oneshot("nacht_buy", 0.70, settings.muted)
                    elif settings.dev_mode and game.debug_mode and event.key == pygame.K_F6:
                        for sl in game.slots:
                            sl.mag = WEAPON_BY_ID[sl.wid].mag; sl.reserve = WEAPON_BY_ID[sl.wid].reserve
                        game.banner = "[DEBUG] MAX AMMO"; game.banner_t = 1.6
                        audio.play_oneshot("nacht_powerup", 0.75, settings.muted)
                    elif settings.dev_mode and game.debug_mode and event.key == pygame.K_F7:
                        game.godmode = not game.godmode
                        game.hits_taken = 0
                        game.banner = f"[DEBUG] GODMODE {'ON' if game.godmode else 'OFF'}"; game.banner_t = 1.6
                    elif settings.dev_mode and game.debug_mode and event.key == pygame.K_F8:
                        game.zombies.clear(); game.zombies_to_spawn = 0; game.round_wait_t = 0.05
                    elif settings.dev_mode and event.key == pygame.K_v:
                        settings.cycle_filter()
                    elif settings.dev_mode and event.key == pygame.K_p:
                        settings.cycle_resolution()
                elif event.type == pygame.MOUSEBUTTONDOWN and game.state == "playing":
                    if event.button == 1:
                        semi_fire = True
                    elif event.button in (4, 5) and len(game.slots) >= 2:
                        game.active_slot = 1 - game.active_slot; game.reload_t = 0.0

            if not running:
                break

            keys = pygame.key.get_pressed()
            mb = pygame.mouse.get_pressed()
            game.ads = bool(mb[2]) and game.state == "playing"

            moving = False
            if game.state == "playing":
                dx_m, dy_m = pygame.mouse.get_rel()
                sens = 0.0014 if game.ads else 0.0022
                game.yaw += dx_m * sens
                game.pitch = max(-1.38, min(1.38, game.pitch - dy_m * sens))
                fwd_x, fwd_z = math.cos(game.yaw), math.sin(game.yaw)
                rgt_x, rgt_z = -math.sin(game.yaw), math.cos(game.yaw)
                mx = mz = 0.0
                if keys[pygame.K_w]: mx += fwd_x; mz += fwd_z
                if keys[pygame.K_s]: mx -= fwd_x; mz -= fwd_z
                if keys[pygame.K_d]: mx += rgt_x; mz += rgt_z
                if keys[pygame.K_a]: mx -= rgt_x; mz -= rgt_z
                ml = math.hypot(mx, mz)
                sprinting = bool(keys[pygame.K_LSHIFT]) and not game.ads and ml > 0.0
                spd = (5.35 if sprinting else (2.45 if game.ads else 3.75)) * dt
                if ml > 0.0:
                    vx, vz = (mx / ml) * spd, (mz / ml) * spd
                    if game.can_player_move_to(game.px + vx, game.pz, game.feet_y):
                        game.px += vx; moving = True
                    if game.can_player_move_to(game.px, game.pz + vz, game.feet_y):
                        game.pz += vz; moving = True
                    game.feet_y = game.floor_y_at(game.px, game.pz, game.feet_y)
                if moving:
                    game.bob_phase += dt * (11.5 if sprinting else 8.0)
                    game.step_accum += dt * (2.6 if sprinting else 1.8)
                    if game.step_accum >= 1.0:
                        game.step_accum -= 1.0
                        audio.play_oneshot("step_concrete" if game.feet_y < 1.7 else "step_wood", 0.44, settings.muted)

            bob_y = math.sin(game.bob_phase) * 0.036 if (moving and not game.ads) else 0.0
            cam_pos = np.array([game.px, game.feet_y + EYE_H + bob_y, game.pz], dtype=np.float32)
            look_dir = np.array([math.cos(game.pitch) * math.cos(game.yaw), math.sin(game.pitch), math.cos(game.pitch) * math.sin(game.yaw)], dtype=np.float32)
            look_dir /= max(float(np.linalg.norm(look_dir)), 1e-5)

            if game.state == "playing":
                if knife_tap:
                    game.melee_knife(cam_pos, look_dir, audio, settings.muted)
                elif semi_fire or (mb[0] and game.cur_def().auto):
                    game.fire_weapon(cam_pos, look_dir, audio, settings.muted)

            # Contextual Interactions: Mystery Box -> Barriers -> Wall-Buys -> Plank Repair!
            prompt = ""
            if game.state == "playing":
                d_box = float(np.linalg.norm(game.box_pos - cam_pos))
                if d_box < 2.65:
                    if game.box_state == "IDLE":
                        prompt = "[E] MYSTERY BOX  (950 PTS)"
                        if interact_tap and game.points >= 950:
                            game.points -= 950
                            game.box_state = "ROLLING"
                            game.box_t = 2.6
                            game.box_result_wid = game.rng.choice(BOX_POOL)
                            audio.play_oneshot("nacht_box_jingle", 0.92, settings.muted)
                    elif game.box_state == "OFFER":
                        res_name = WEAPON_BY_ID[game.box_result_wid].name
                        prompt = f"[E] TAKE {res_name} FROM MYSTERY BOX"
                        if interact_tap:
                            game.give_weapon(game.box_result_wid)
                            game.box_state = "IDLE"
                            audio.play_oneshot("nacht_buy", 0.85, settings.muted)
                if not prompt:
                    for b in game.barriers:
                        if not b.opened and float(np.linalg.norm(b.center() - cam_pos)) < 2.7:
                            prompt = f"[E] CLEAR {b.name}  ({b.cost} PTS)"
                            if interact_tap and game.points >= b.cost:
                                game.points -= b.cost
                                game.open_barrier(b.bid)
                                audio.play_oneshot("nacht_buy", 0.90, settings.muted)
                                game.banner = f"OPENED {b.name}!"; game.banner_t = 2.2
                            break
                if not prompt:
                    for wb in game.wall_buys:
                        if float(np.linalg.norm(wb.pos - cam_pos)) < 2.35:
                            wd = WEAPON_BY_ID[wb.wid]
                            owned = any(sl.wid == wb.wid for sl in game.slots)
                            cost = wb.cost // 2 if owned else wb.cost
                            prompt = f"[E] {'BUY AMMO' if owned else 'BUY'} {wd.name}  ({cost} PTS)"
                            if interact_tap and game.points >= cost:
                                game.points -= cost
                                game.give_weapon(wb.wid)
                                audio.play_oneshot("nacht_buy", 0.88, settings.muted)
                            break
                if not prompt:
                    for w in game.windows:
                        if w.planks < 6 and float(np.linalg.norm(w.interact_pos() - cam_pos)) < 2.35:
                            prompt = f"[HOLD E] REBUILD BARRICADE ({w.planks}/6)"
                            if keys[pygame.K_e]:
                                game.repair_hold_t += dt
                                if game.repair_hold_t >= 0.65:
                                    game.repair_hold_t = 0.0
                                    w.planks += 1
                                    if game.round_repair_pts < 60:
                                        game.points += 10
                                        game.round_repair_pts += 10
                                    audio.play_oneshot("nacht_plank_fix", 0.85, settings.muted)
                            else:
                                game.repair_hold_t = 0.0
                            break

            game.step(dt, audio, settings.muted)

            # Render 3D WWII Bunker Scene
            win_w, win_h = display.size
            post.begin_scene(settings, win_w, win_h)
            fog_col = np.array([0.055, 0.062, 0.068], dtype=np.float32)
            glClearColor(float(fog_col[0]), float(fog_col[1]), float(fog_col[2]), 1.0)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

            fov = 54.0 if game.ads else 74.0
            view = look_at_matrix(cam_pos, cam_pos + look_dir, np.array([0.0, 1.0, 0.0], dtype=np.float32))
            proj = perspective_matrix(fov, win_w / max(float(win_h), 1.0), 0.04, 72.0)

            glUseProgram(shader)
            glUniformMatrix4fv(u_proj, 1, GL_TRUE, proj)
            glUniformMatrix4fv(u_view, 1, GL_TRUE, view)
            glUniform3fv(u_cam, 1, cam_pos)
            glUniform1f(u_time, elapsed)
            glUniform1f(u_snap, 1.0 if settings.vertex_snap else 0.0)
            glUniform2f(u_snap_res, *settings.snap_res())
            glUniform3fv(u_fog_col, 1, fog_col)
            glUniform1f(u_fog_den, 0.052)
            glUniform3fv(u_mpos, 1, cam_pos + look_dir * 0.6)
            glUniform3fv(u_mcol, 1, game.muzzle_col)
            glUniform1f(u_mpow, (game.muzzle_t / 0.075) if game.muzzle_t > 0.0 else 0.0)
            glUniform1f(u_bglow, 1.4 if game.box_state != "IDLE" else 0.45)
            glUniform1f(u_dither, settings.dither_levels())
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D_ARRAY, tex_array)

            # 1. Static Bunker + Foggy Airfield
            glUniformMatrix4fv(u_model, 1, GL_TRUE, ident)
            glUniform1f(u_jitter, 0.0)
            world["world_mesh"].draw()

            # 2. Closed Unlock Barriers (HELP Door & Stair Debris)
            for b in game.barriers:
                if not b.opened and b.mesh is not None:
                    b.mesh.draw()

            # 3. Rebuildable Barricade Planks across all 10 Windows!
            for w in game.windows:
                base_yaw = 0.0 if w.axis == "x" else -math.pi * 0.5
                for pi in range(w.planks):
                    py = FLOOR_Y[w.floor] + 1.04 + pi * 0.23
                    px_w = (w.span_start + 1.0) if w.axis == "x" else w.fixed_c
                    pz_w = w.fixed_c if w.axis == "x" else (w.span_start + 1.0)
                    pm = model_matrix_trs((px_w, py, pz_w), yaw=base_yaw)
                    glUniformMatrix4fv(u_model, 1, GL_TRUE, pm)
                    plank_mesh.draw()

            # 4. Mystery Box Golden Beam & Rising Weapon Preview!
            if game.box_state != "IDLE":
                bm = model_matrix_trs((float(game.box_pos[0]), float(game.box_pos[1]) + 0.55, float(game.box_pos[2])), yaw=elapsed * 2.5, scale=(1.2, 2.2, 1.2))
                glUniformMatrix4fv(u_model, 1, GL_TRUE, bm)
                beam_mesh.draw()
                rw_style = WEAPON_BY_ID[game.box_display_wid].style
                rm = model_matrix_trs((float(game.box_pos[0]), float(game.box_pos[1]) + 0.35 + math.sin(elapsed * 4.0) * 0.06, float(game.box_pos[2])), yaw=elapsed * 3.0, scale=(1.5, 1.5, 1.5))
                glUniformMatrix4fv(u_model, 1, GL_TRUE, rm)
                weapon_meshes[rw_style].draw()

            # 5. Zombies with Articulated CoD-Style Melee Swing Wind-Up & Slash Animation!
            for z in game.zombies:
                if not z.alive:
                    continue
                body_pitch = 0.0
                arm_pitch = math.sin(elapsed * 5.2 + z.zid) * 0.08
                arm_yaw_off = 0.0
                if z.swing_state == "WINDUP":
                    p_w = 1.0 - max(0.0, min(1.0, z.swing_t / ZOMBIE_SWING_WINDUP))
                    body_pitch = -0.14 * p_w
                    arm_pitch = -1.25 * p_w           # Visibly raises claws high overhead to telegraph swipe!
                    arm_yaw_off = 0.22 * z.swing_side * p_w
                elif z.swing_state == "FOLLOW":
                    p_f = 1.0 - max(0.0, min(1.0, z.swing_t / ZOMBIE_SWING_FOLLOW))
                    body_pitch = 0.20 * (1.0 - p_f)
                    arm_pitch = -1.25 * (1.0 - p_f) + 0.85 * math.sin(p_f * math.pi)
                    arm_yaw_off = -0.30 * z.swing_side * (1.0 - p_f)
                elif z.state == "TEAR":
                    arm_pitch = -0.45 + math.sin(elapsed * 11.0 + z.zid) * 0.45

                glUniform1f(u_jitter, 0.05 if z.hit_flash > 0.0 else 0.004)
                zm_body = model_matrix_trs((z.x, z.y, z.z), yaw=z.yaw, pitch=body_pitch)
                glUniformMatrix4fv(u_model, 1, GL_TRUE, zm_body)
                zombie_body_mesh.draw()

                zm_arms = model_matrix_trs((z.x, z.y + 1.40, z.z), yaw=z.yaw + arm_yaw_off, pitch=arm_pitch)
                glUniformMatrix4fv(u_model, 1, GL_TRUE, zm_arms)
                zombie_arms_mesh.draw()

            # 6. Ray Gun Emerald Plasma Bolts & Spinning Green Power-Ups!
            glUniform1f(u_jitter, 0.0)
            for b in game.bolts:
                glUniformMatrix4fv(u_model, 1, GL_TRUE, model_matrix_trs((b.x, b.y, b.z), yaw=elapsed * 10.0))
                plasma_mesh.draw()
            for pu in game.powerups:
                glUniformMatrix4fv(u_model, 1, GL_TRUE, model_matrix_trs((pu.x, pu.y + math.sin(elapsed * 4.5) * 0.12, pu.z), yaw=elapsed * 2.8))
                powerup_mesh.draw()

            # 7. Foreground 3D Weapon Viewmodel (depth-cleared, ADS centering + recoil + reload drop!)
            if game.state == "playing":
                glClear(GL_DEPTH_BUFFER_BIT)
                fwd = look_dir
                rgt = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32))
                rn = float(np.linalg.norm(rgt))
                rgt = rgt / rn if rn > 1e-5 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
                upv = np.cross(rgt, fwd)
                side_x = 0.0 if game.ads else 0.165
                drop_y = (-0.095 if game.ads else -0.145) - (0.14 if game.reload_t > 0.0 else 0.0)
                wpos = cam_pos + fwd * (0.34 - game.recoil_kick * 0.06) + rgt * side_x + upv * (drop_y + game.recoil_kick * 0.02)
                wm = np.eye(4, dtype=np.float32)
                wm[0:3, 0] = rgt; wm[0:3, 1] = upv; wm[0:3, 2] = fwd; wm[0:3, 3] = wpos
                glUniformMatrix4fv(u_model, 1, GL_TRUE, wm)
                weapon_meshes[game.cur_def().style].draw()

            # 8. WaW Zombies HUD
            _draw_nacht_osd(post.overlay.surface, game, fonts, prompt, clock.get_fps())
            post.present(
                win_w, win_h, elapsed, settings,
                static_intensity=0.0,
                glitch_burst=game.blood_flash * 0.25,
                vignette_extra=0.05 + game.hits_taken * 0.12,
                overlay_only=False,
            )
            pygame.display.flip()
    finally:
        audio.stop_all()
        world["world_mesh"].delete()
        for b in world["barriers"]:
            if b.mesh:
                b.mesh.delete()
        plank_mesh.delete(); zombie_body_mesh.delete(); zombie_arms_mesh.delete(); plasma_mesh.delete(); powerup_mesh.delete(); beam_mesh.delete()
        for m in weapon_meshes.values():
            m.delete()
        glDeleteTextures(1, [tex_array])
        glDeleteProgram(shader)
        pygame.event.set_grab(False)
        pygame.mouse.set_visible(True)

    return outcome

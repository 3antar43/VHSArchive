"""Tape 04: BLOODKEEP — 2D Castlevania 1 / Rondo of Blood style gothic action platformer.

v5 Features:
  - 2 Playable Heroes (toggled in Hub with [T] or `--cv-char knight | duelist`):
      * CRUSADER KNIGHT (16 HP, Chain Whip / Morning Star, plays "Bloody Tears" BGM)
      * RAPIER DUELIST (hatless For Honor Peacekeeper/Virtuosa-inspired fencer: 11 HP, +32% faster speed,
        2x faster Rapier / Silver Estoc thrust fire-rate, shorter reach, plays "Vampire Killer" BGM!)
  - Forgiving, Responsive Staircase Controls:
      * SPACE = Jump / Jump off stairs (W/UP is COMPLETELY UNBOUND from Jump!)
      * W / UP = Climb / Mid-Air Latch Stairs (+ W+J / RMB / K = Sub-Weapon)
      * S / DOWN = Descend Stairs (including Sewers Grate!) or Crouch
  - Branching Secondary Stage Path — THE SUNKEN SEWERS (descend grate at Village Square x=1080):
      * Completely distinct vaulted underground brick sewer background, dripping pipes & glowing moss
      * Flooded Water Canal Hazards (-4 HP splash damage + knockback leap back to last safe pier)
      * New Enemies: Leaping Fireball-Spitting MERMEN, fast low-scurrying SEWER RATS, floating GHOSTS
      * Alternate Boss: GIANT MUTATED ACID-SPITTING SEWER GATOR (Acid Glob Volley + Bubbling Acid Pools,
        Lunge Chomp & Tail-Slap Toxic Sewer Wave!)
  - Refreshed Crystal-Clear HD Top HUD rendered sharply onto the 640x360 overlay with verified spelling!
"""

from dataclasses import dataclass, field
import math
import random
import pygame
from OpenGL.GL import *

from engine.audio import SoundBank
from engine.gl_core import AppSettings, DisplayManager, PostProcessor, is_fullscreen_shortcut
from engine.pause_menu import PauseMenu

CANVAS_W = 320
CANVAS_H = 180
HUD_H = 26
GROUND_Y = 160.0
STAGE_W = 2400.0
BOSS_LOCK_X = 2040.0
BOSS_ARENA_R = 2360.0
SEWER_ENTRANCE_X = 1080.0

GRAVITY = 560.0
SUB_ROSTER = ("KNIFE", "AXE", "CROSS", "HOLY WATER")

# Gothic Overworld Palette
C_INK = (14, 10, 18)
C_SKY_TOP = (12, 10, 28)
C_SKY_MID = (26, 18, 48)
C_SKY_HOR = (58, 28, 52)
C_MOON = (244, 232, 194)
C_MOON_HALO = (92, 68, 96)
C_CASTLE_FAR = (22, 16, 36)
C_CASTLE_MID = (34, 26, 52)
C_STONE_DARK = (46, 44, 58)
C_STONE_MID = (76, 72, 88)
C_STONE_HI = (114, 110, 126)
C_MOSS = (54, 86, 58)
C_STEEL = (176, 188, 204)
C_STEEL_HI = (232, 240, 250)
C_STEEL_DK = (82, 90, 108)
C_GOLD = (236, 194, 78)
C_GOLD_DK = (158, 114, 34)
C_CRIMSON = (198, 34, 42)
C_CRIMSON_DK = (118, 18, 26)
C_TABARD = (230, 222, 202)
C_FIRE_1 = (255, 244, 178)
C_FIRE_2 = (248, 148, 42)
C_FIRE_3 = (212, 48, 28)
C_HOLY_1 = (232, 250, 255)
C_HOLY_2 = (96, 198, 252)
C_HOLY_3 = (44, 108, 224)

# Sunken Sewers Underground Palette
C_SEW_BG = (10, 18, 16)
C_SEW_ARCH = (22, 34, 30)
C_SEW_BRICK_DK = (30, 44, 38)
C_SEW_BRICK_MD = (48, 68, 56)
C_SEW_BRICK_HI = (78, 104, 82)
C_SEW_WATER_DK = (16, 58, 48)
C_SEW_WATER_MD = (28, 96, 76)
C_SEW_WATER_HI = (94, 196, 142)
C_ACID_1 = (216, 255, 112)
C_ACID_2 = (114, 232, 64)
C_ACID_3 = (48, 138, 36)

# Rapier Duelist (For Honor Peacekeeper / Virtuosa-inspired, hatless!) Palette
C_DUEL_CLOAK = (46, 86, 98)
C_DUEL_CLOAK_DK = (28, 52, 62)
C_DUEL_LEATHER = (54, 42, 48)
C_DUEL_HAIR = (118, 56, 36)
C_DUEL_SKIN = (232, 196, 170)


@dataclass
class Platform:
    x: float
    y: float
    w: float
    h: float = 10.0
    one_way: bool = True


@dataclass
class Staircase:
    """Diagonal walkable gothic staircase from (x0, y0) [bottom] to (x1, y1) [top]."""
    x0: float
    y0: float
    x1: float
    y1: float

    def y_at(self, x: float) -> float:
        span = self.x1 - self.x0
        if abs(span) < 1e-4:
            return self.y0
        t = max(0.0, min(1.0, (x - self.x0) / span))
        return self.y0 + (self.y1 - self.y0) * t


@dataclass
class Candle:
    x: float
    y: float
    drop: str
    alive: bool = True


@dataclass
class Pickup:
    x: float
    y: float
    vy: float
    kind: str  # HEART | BIG_HEART | WHIP_UP | MEAT | KNIFE | AXE | CROSS | HOLY WATER | ORB
    life: float = 12.0


@dataclass
class SubProjectile:
    kind: str
    x: float
    y: float
    vx: float
    vy: float
    facing: int
    age: float = 0.0
    alive: bool = True
    is_flame: bool = False
    hit_cooldowns: dict = field(default_factory=dict)


@dataclass
class EnemyProjectile:
    kind: str  # BONE | BOULDER | SHOCKWAVE | RUBBLE | FIREBALL | ACID | ACID_POOL | SEWER_WAVE
    x: float
    y: float
    vx: float
    vy: float
    r: float
    dmg: int = 2
    age: float = 0.0
    alive: bool = True


@dataclass
class Enemy:
    kind: str  # ZOMBIE | SKELETON | BAT | WOLF | MERMAN | RAT | GHOST
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    w: float = 14.0
    h: float = 24.0
    hp: int = 2
    facing: int = -1
    ai_timer: float = 0.6
    home_x: float = 0.0
    home_y: float = 0.0
    active: bool = False
    alive: bool = True
    hit_flash: float = 0.0
    pts: int = 100
    sub_state: str = "IDLE"


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    col: tuple
    size: int = 2
    life: float = 0.4
    max_life: float = 0.4
    gravity: float = 180.0


class StoneGolemBoss:
    """Overworld Boss: Colossal moss-cracked Stone Golem (Boulder Hurl, Floor Quake, Falling Rubble)."""

    def __init__(self) -> None:
        self.name = "STONE GOLEM"
        self.x = 2292.0
        self.y = GROUND_Y
        self.w = 46.0
        self.h = 74.0
        self.hp = 36
        self.max_hp = 36
        self.facing = -1
        self.awake = False
        self.alive = True
        self.dying = False
        self.death_timer = 0.0
        self.hit_flash = 0.0
        self.state = "IDLE"
        self.timer = 1.1
        self.attack_cycle = 0
        self.arm_lift = 0.0
        self.step_phase = 0.0

    def rect(self) -> pygame.Rect:
        return pygame.Rect(int(self.x - self.w * 0.5), int(self.y - self.h), int(self.w), int(self.h))


class SewerGatorBoss:
    """Sewers Alternate Boss: Giant Mutated Acid-Spitting Sewer Gator (Acid Volley, Lunge Chomp, Tail Sewer Wave!)."""

    def __init__(self) -> None:
        self.name = "SEWER GATOR"
        self.x = 2285.0
        self.y = GROUND_Y
        self.w = 68.0
        self.h = 38.0
        self.hp = 38
        self.max_hp = 38
        self.facing = -1
        self.awake = False
        self.alive = True
        self.dying = False
        self.death_timer = 0.0
        self.hit_flash = 0.0
        self.state = "IDLE"  # IDLE | WINDUP_ACID | WINDUP_LUNGE | LUNGE | WINDUP_TAIL | RECOVER
        self.timer = 1.0
        self.attack_cycle = 0
        self.jaw_open = 0.0
        self.tail_lift = 0.0
        self.lunge_vx = 0.0

    def rect(self) -> pygame.Rect:
        return pygame.Rect(int(self.x - self.w * 0.5), int(self.y - self.h), int(self.w), int(self.h))


class CastlevaniaGame:
    """Self-contained 2D Castlevania simulation & 320x180 pixel-art renderer (Overworld + Sewers + 2 Heroes!)."""

    def __init__(self, hero_id: str = "knight", seed: int = 1993) -> None:
        self.hero_id = hero_id if hero_id in ("knight", "duelist") else "knight"
        self.rng = random.Random(seed)
        self.fonts = {
            "lg": pygame.font.SysFont("consolas", 14, bold=True),
            "md": pygame.font.SysFont("consolas", 10, bold=True),
            "sm": pygame.font.SysFont("consolas", 9, bold=True),
        }
        self.reset()

    def active_boss(self):
        return self.gator if self.route == "sewers" else self.golem

    def bgm_track_key(self) -> str:
        """Knight plays 'Bloody Tears'; Rapier Duelist plays 'Vampire Killer'."""
        return "vampire_killer" if self.hero_id == "duelist" else "bloody_tears"

    def reset(self) -> None:
        self.elapsed = 0.0
        self.stage_time = 300.0
        self.score = 0
        self.state = "playing"   # playing | cleared | gameover
        self.route = "village"   # "village" | "sewers"
        self.end_timer = 0.0
        self.cam_x = 0.0
        self.shake_t = 0.0
        self.shake_mag = 0.0
        self.boss_locked = False
        self.orb_spawned = False
        self.godmode = False
        self.transition_flash = 0.0

        # Asymmetric Hero Stats: Crusader Knight vs. Hatless Rapier Duelist!
        self.px = 54.0
        self.py = GROUND_Y
        self.last_safe_x = 54.0
        self.last_safe_y = GROUND_Y
        self.vx = 0.0
        self.vy = 0.0
        self.facing = 1
        self.on_ground = True
        self.on_stair: Staircase | None = None
        self.crouching = False

        if self.hero_id == "duelist":
            self.max_hp = 11
            self.move_speed = 108.0
            self.stair_speed = 72.0
            self.whip_dur = 0.14   # Blazing 2x faster rapier thrust!
            self.reach_t1 = 34.0   # Shorter reach than whip
            self.reach_t2 = 46.0
        else:
            self.max_hp = 16
            self.move_speed = 82.0
            self.stair_speed = 56.0
            self.whip_dur = 0.30
            self.reach_t1 = 52.0
            self.reach_t2 = 72.0

        self.hp = self.max_hp
        self.hearts = 10
        self.whip_tier = 1
        self.sub_weapon = "KNIFE"
        self.whip_timer = 0.0
        self.whip_hit_ids: set[int] = set()
        self.sub_cd = 0.0
        self.invuln_t = 0.0
        self.hurt_t = 0.0
        self.walk_phase = 0.0
        hero_tag = "RAPIER DUELIST" if self.hero_id == "duelist" else "CRUSADER KNIGHT"
        self.banner_msg = f"STAGE 01 // BLOODKEEP ({hero_tag})"
        self.banner_t = 3.2

        self.water_pits: list[tuple[float, float]] = []
        self._load_village_stage()

    def _load_village_stage(self) -> None:
        self.route = "village"
        self.water_pits = []
        self.platforms = [
            Platform(220, 124, 96),
            Platform(376, 98, 92),
            Platform(524, 124, 88),
            Platform(740, 120, 120),
            Platform(920, 92, 110),
            Platform(1090, 120, 118),
            Platform(1390, 116, 130),
            Platform(1580, 94, 112),
            Platform(1748, 122, 126),
            Platform(2066, 122, 54),
            Platform(2184, 110, 56),
        ]
        self.stairs = [
            Staircase(184, GROUND_Y, 224, 124),
            Staircase(314, 124, 378, 98),
            Staircase(700, GROUND_Y, 744, 120),
            Staircase(858, 120, 922, 92),
            Staircase(1352, GROUND_Y, 1396, 116),
            Staircase(1518, 116, 1582, 94),
        ]
        self.secret_wall_x = 1680.0
        self.secret_wall_y = 142.0
        self.secret_wall_intact = True

        self.candles = [
            Candle(135, 136, "WHIP_UP"),
            Candle(265, 100, "AXE"),
            Candle(418, 74, "BIG_HEART"),
            Candle(564, 100, "HEART"),
            Candle(665, 136, "CROSS"),
            Candle(800, 96, "HEART"),
            Candle(974, 68, "HOLY WATER"),
            Candle(1148, 96, "BIG_HEART"),
            Candle(1285, 136, "HEART"),
            Candle(1450, 92, "KNIFE"),
            Candle(1635, 70, "BIG_HEART"),
            Candle(1805, 98, "CROSS"),
            Candle(1955, 136, "BIG_HEART"),
            Candle(2092, 98, "HEART"),
            Candle(2212, 86, "BIG_HEART"),
        ]
        self.enemies = [
            Enemy("ZOMBIE", 210, GROUND_Y, w=14, h=26, hp=2, pts=100),
            Enemy("ZOMBIE", 252, GROUND_Y, w=14, h=26, hp=2, pts=100),
            Enemy("BAT", 340, 74, w=14, h=12, hp=1, home_x=340, home_y=74, pts=200),
            Enemy("ZOMBIE", 455, GROUND_Y, w=14, h=26, hp=2, pts=100),
            Enemy("SKELETON", 558, 124, w=14, h=26, hp=3, home_x=558, pts=300),
            Enemy("BAT", 625, 68, w=14, h=12, hp=1, home_x=625, home_y=68, pts=200),
            Enemy("WOLF", 770, GROUND_Y, w=20, h=16, hp=2, home_x=770, pts=350),
            Enemy("SKELETON", 825, 120, w=14, h=26, hp=3, home_x=825, pts=300),
            Enemy("BAT", 945, 58, w=14, h=12, hp=1, home_x=945, home_y=58, pts=200),
            Enemy("WOLF", 1040, GROUND_Y, w=20, h=16, hp=2, home_x=1040, pts=350),
            Enemy("SKELETON", 1148, 120, w=14, h=26, hp=3, home_x=1148, pts=300),
            Enemy("ZOMBIE", 1230, GROUND_Y, w=14, h=26, hp=2, pts=100),
            Enemy("ZOMBIE", 1270, GROUND_Y, w=14, h=26, hp=2, pts=100),
            Enemy("WOLF", 1440, GROUND_Y, w=20, h=16, hp=2, home_x=1440, pts=350),
            Enemy("SKELETON", 1475, 116, w=14, h=26, hp=3, home_x=1475, pts=300),
            Enemy("BAT", 1595, 56, w=14, h=12, hp=1, home_x=1595, home_y=56, pts=200),
            Enemy("SKELETON", 1635, 94, w=14, h=26, hp=3, home_x=1635, pts=300),
            Enemy("WOLF", 1775, GROUND_Y, w=20, h=16, hp=2, home_x=1775, pts=350),
            Enemy("ZOMBIE", 1915, GROUND_Y, w=14, h=26, hp=2, pts=100),
            Enemy("BAT", 1965, 72, w=14, h=12, hp=1, home_x=1965, home_y=72, pts=200),
        ]
        self.pickups = []
        self.sub_projs = []
        self.enemy_projs = []
        self.particles = []
        self.golem = StoneGolemBoss()
        self.gator = SewerGatorBoss()

    def enter_sewers(self, audio: SoundBank | None = None, muted: bool = False) -> None:
        """Descend the mid-stage grate into the Flooded City Sewers alternate branch!"""
        self.route = "sewers"
        self.px = 1120.0
        self.py = GROUND_Y
        self.last_safe_x = 1120.0
        self.last_safe_y = GROUND_Y
        self.vx = 0.0
        self.vy = 0.0
        self.on_stair = None
        self.on_ground = True
        self.cam_x = max(1080.0, self.px - CANVAS_W * 0.32)
        self.boss_locked = False
        self.orb_spawned = False
        self.transition_flash = 0.45
        self.banner_msg = "STAGE 01B // SUNKEN SEWERS"
        self.banner_t = 3.4
        if audio:
            audio.play_oneshot("cv_splash", 0.78, muted)

        # 4 Flooded Deep Sewer Canal Water Hazards!
        self.water_pits = [
            (1218.0, 1298.0),
            (1445.0, 1538.0),
            (1685.0, 1775.0),
            (1898.0, 1978.0),
        ]
        self.platforms = [
            # Elevated brick catwalks & pipe bridges over the flooded canals!
            Platform(1224, 128, 66),
            Platform(1355, 118, 76),
            Platform(1456, 124, 72),
            Platform(1582, 108, 86),
            Platform(1696, 126, 68),
            Platform(1816, 116, 72),
            Platform(1906, 128, 64),
            # Sewer Gator Cistern Boss Arena elevated drainage-pipe dodging ledges!
            Platform(2066, 122, 54),
            Platform(2178, 112, 56),
        ]
        self.stairs = [
            Staircase(1316, GROUND_Y, 1358, 118),
            Staircase(1544, GROUND_Y, 1586, 108),
            Staircase(1780, GROUND_Y, 1820, 116),
        ]
        self.secret_wall_x = 1835.0
        self.secret_wall_y = 142.0
        self.secret_wall_intact = True

        self.candles = [
            Candle(1170, 136, "WHIP_UP"),
            Candle(1258, 104, "HOLY WATER"),
            Candle(1392, 94, "BIG_HEART"),
            Candle(1492, 100, "CROSS"),
            Candle(1624, 84, "HEART"),
            Candle(1730, 102, "AXE"),
            Candle(1852, 92, "BIG_HEART"),
            Candle(1938, 104, "HEART"),
            Candle(2092, 98, "BIG_HEART"),
            Candle(2206, 88, "HEART"),
        ]
        # Classic Castlevania Sewer Roster: Leaping Mermen, Scurrying Sewer Rats, Floating Ghosts!
        self.enemies = [
            Enemy("RAT",    1190, GROUND_Y, w=14, h=9,  hp=1, home_x=1190, pts=150),
            Enemy("MERMAN", 1255, GROUND_Y + 26, w=14, h=24, hp=2, home_x=1255, home_y=GROUND_Y, pts=300, sub_state="WAIT"),
            Enemy("GHOST",  1365, 86, w=14, h=18, hp=2, home_x=1365, home_y=86, pts=250),
            Enemy("RAT",    1405, GROUND_Y, w=14, h=9,  hp=1, home_x=1405, pts=150),
            Enemy("MERMAN", 1490, GROUND_Y + 26, w=14, h=24, hp=2, home_x=1490, home_y=GROUND_Y, pts=300, sub_state="WAIT"),
            Enemy("GHOST",  1610, 74, w=14, h=18, hp=2, home_x=1610, home_y=74, pts=250),
            Enemy("RAT",    1650, GROUND_Y, w=14, h=9,  hp=1, home_x=1650, pts=150),
            Enemy("MERMAN", 1730, GROUND_Y + 26, w=14, h=24, hp=2, home_x=1730, home_y=GROUND_Y, pts=300, sub_state="WAIT"),
            Enemy("GHOST",  1845, 82, w=14, h=18, hp=2, home_x=1845, home_y=82, pts=250),
            Enemy("RAT",    1875, GROUND_Y, w=14, h=9,  hp=1, home_x=1875, pts=150),
            Enemy("MERMAN", 1938, GROUND_Y + 26, w=14, h=24, hp=2, home_x=1938, home_y=GROUND_Y, pts=300, sub_state="WAIT"),
        ]
        self.pickups = []
        self.sub_projs = []
        self.enemy_projs = []
        self.particles = []
        self.gator = SewerGatorBoss()

    def _is_over_water(self, x: float) -> bool:
        for wx0, wx1 in self.water_pits:
            if wx0 + 4.0 < x < wx1 - 4.0:
                return True
        return False

    def _spawn_burst(self, x: float, y: float, cols: list, count: int = 8, spd: float = 75.0) -> None:
        for _ in range(count):
            ang = self.rng.uniform(0.0, math.tau)
            mag = self.rng.uniform(spd * 0.35, spd)
            self.particles.append(Particle(
                x, y, math.cos(ang) * mag, math.sin(ang) * mag - 25.0,
                self.rng.choice(cols), size=self.rng.choice((1, 2, 2)),
                life=self.rng.uniform(0.22, 0.48), max_life=0.48,
            ))

    def hero_rect(self) -> pygame.Rect:
        hh = 18 if self.crouching else 28
        return pygame.Rect(int(self.px - 6), int(self.py - hh), 12, hh)

    def whip_active_rect(self) -> pygame.Rect | None:
        if self.whip_timer <= 0.0:
            return None
        prog = 1.0 - (self.whip_timer / self.whip_dur)
        if self.hero_id == "duelist":
            if prog < 0.14 or prog > 0.85:
                return None
        else:
            if prog < 0.28 or prog > 0.84:
                return None
        reach = self.reach_t2 if self.whip_tier >= 2 else self.reach_t1
        wy = self.py - (11 if self.crouching else 18)
        if self.facing > 0:
            return pygame.Rect(int(self.px + 4), int(wy - 5), int(reach), 10)
        return pygame.Rect(int(self.px - 4 - reach), int(wy - 5), int(reach), 10)

    def trigger_whip(self, audio: SoundBank | None, muted: bool) -> bool:
        if self.whip_timer > 0.0 or self.hurt_t > 0.0 or self.state != "playing":
            return False
        self.whip_timer = self.whip_dur
        self.whip_hit_ids.clear()
        if audio:
            sfx = "cv_rapier" if self.hero_id == "duelist" else "cv_whip"
            audio.play_oneshot(sfx, 0.88, muted)
        return True

    def trigger_sub_weapon(self, audio: SoundBank | None, muted: bool) -> bool:
        if self.sub_cd > 0.0 or self.hearts <= 0 or self.hurt_t > 0.0 or self.state != "playing":
            return False
        self.hearts -= 1
        self.sub_cd = 0.28 if self.hero_id == "duelist" else 0.34
        sx = self.px + self.facing * 10.0
        sy = self.py - (11.0 if self.crouching else 17.0)
        if self.sub_weapon == "KNIFE":
            self.sub_projs.append(SubProjectile("KNIFE", sx, sy, self.facing * 245.0, 0.0, self.facing))
        elif self.sub_weapon == "AXE":
            self.sub_projs.append(SubProjectile("AXE", sx, sy - 4.0, self.facing * 92.0, -238.0, self.facing))
        elif self.sub_weapon == "CROSS":
            self.sub_projs.append(SubProjectile("CROSS", sx, sy, self.facing * 182.0, 0.0, self.facing))
        else:
            self.sub_projs.append(SubProjectile("HOLY WATER", sx, sy - 2.0, self.facing * 102.0, -135.0, self.facing))
        if audio:
            audio.play_oneshot("cv_sub", 0.84, muted)
        return True

    def cycle_sub_weapon(self) -> str:
        idx = (SUB_ROSTER.index(self.sub_weapon) + 1) % len(SUB_ROSTER)
        self.sub_weapon = SUB_ROSTER[idx]
        self.banner_msg = f"SUB-WEAPON: {self.sub_weapon}"
        self.banner_t = 1.6
        return self.sub_weapon

    def toggle_godmode(self) -> bool:
        self.godmode = not self.godmode
        if self.godmode:
            self.hp = self.max_hp
            self.hearts = max(self.hearts, 50)
        return self.godmode

    def damage_hero(self, dmg: int, src_x: float, audio: SoundBank | None, muted: bool, force_knock: bool = True) -> None:
        if self.godmode or self.invuln_t > 0.0 or self.state != "playing":
            return
        self.hp = max(0, self.hp - dmg)
        self.invuln_t = 1.15
        self.hurt_t = 0.26
        self.on_stair = None
        if force_knock:
            kdir = -1 if self.px < src_x else 1
            self.vx = kdir * 72.0
            self.vy = -125.0
            self.on_ground = False
        self.shake_t = 0.20
        self.shake_mag = 2.5
        self._spawn_burst(self.px, self.py - 14, [C_CRIMSON, C_FIRE_2], count=8)
        if audio:
            audio.play_oneshot("cv_hurt", 0.90, muted)
        if self.hp <= 0:
            self.state = "gameover"
            self.end_timer = 0.0
            if audio:
                audio.stop_all()

    def step(self, dt: float, controls: dict, audio: SoundBank | None = None, muted: bool = False) -> None:
        self.elapsed += dt
        if self.banner_t > 0.0:
            self.banner_t = max(0.0, self.banner_t - dt)
        if self.shake_t > 0.0:
            self.shake_t = max(0.0, self.shake_t - dt)
        if self.transition_flash > 0.0:
            self.transition_flash = max(0.0, self.transition_flash - dt)

        for p in self.particles:
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vy += p.gravity * dt
            p.life -= dt
        self.particles = [p for p in self.particles if p.life > 0.0]

        if self.state != "playing":
            self.end_timer += dt
            return

        self.stage_time = max(0.0, self.stage_time - dt)
        if self.stage_time <= 0.0:
            self.state = "gameover"
            return

        self.invuln_t = max(0.0, self.invuln_t - dt)
        self.hurt_t = max(0.0, self.hurt_t - dt)
        self.sub_cd = max(0.0, self.sub_cd - dt)
        if self.whip_timer > 0.0:
            self.whip_timer = max(0.0, self.whip_timer - dt)

        # ------------------------------------------------------------------
        # 1. Forgiving Controls (W/UP UNBOUND FROM JUMP! SPACE = Jump ONLY!)
        # ------------------------------------------------------------------
        left = bool(controls.get("left"))
        right = bool(controls.get("right"))
        up = bool(controls.get("up"))
        down = bool(controls.get("down"))
        jump_pressed = bool(controls.get("jump_pressed"))  # Strictly SPACE!
        whip_pressed = bool(controls.get("whip_pressed"))
        sub_pressed = bool(controls.get("sub_pressed"))

        if whip_pressed:
            if up and self.hearts > 0:
                self.trigger_sub_weapon(audio, muted)
            else:
                self.trigger_whip(audio, muted)
        if sub_pressed:
            self.trigger_sub_weapon(audio, muted)

        if self.hurt_t <= 0.0:
            move_dir = (-1 if left else 0) + (1 if right else 0)
            if move_dir != 0 and self.whip_timer <= 0.0:
                self.facing = move_dir

            # Check mid-stage Sewer Grate Descent! (Overworld x=1080, pressing S/DOWN!)
            if self.route == "village" and self.on_stair is None and self.on_ground and down:
                if abs(self.px - SEWER_ENTRANCE_X) < 22.0 and abs(self.py - GROUND_Y) < 6.0:
                    self.enter_sewers(audio, muted)
                    return

            # Generous Forgiving Staircase Entry + Mid-Air Stair Latching!
            if self.on_stair is None and (up or down) and self.whip_timer <= 0.0:
                for st in self.stairs:
                    min_sx, max_sx = min(st.x0, st.x1), max(st.x0, st.x1)
                    if up:
                        # Generous bottom entry (+/-26px!) OR mid-air grab anywhere along the diagonal!
                        near_bot = abs(self.px - st.x0) < 26.0 and abs(self.py - st.y0) < 16.0
                        near_mid = (min_sx - 8.0 <= self.px <= max_sx + 8.0) and abs(self.py - st.y_at(self.px)) < 14.0
                        if near_bot or (near_mid and not self.on_ground):
                            self.on_stair = st
                            if near_bot and (self.px < min_sx or self.px > max_sx):
                                self.px = st.x0
                            self.py = st.y_at(self.px)
                            self.vx = 0.0
                            self.vy = 0.0
                            self.crouching = False
                            break
                    if down and self.on_ground:
                        if abs(self.px - st.x1) < 26.0 and abs(self.py - st.y1) < 14.0:
                            self.on_stair = st
                            if self.px < min_sx or self.px > max_sx:
                                self.px = st.x1
                            self.py = st.y_at(self.px)
                            self.vx = 0.0
                            self.vy = 0.0
                            self.crouching = False
                            break

            if self.on_stair is not None:
                st = self.on_stair
                if jump_pressed:
                    # ONLY SPACE jumps off a staircase — W/UP NEVER ejects you!
                    self.on_stair = None
                    self.vy = -218.0
                    self.on_ground = False
                elif self.whip_timer <= 0.0:
                    sdir = 1 if st.x1 >= st.x0 else -1
                    climb = 0
                    if up or (right and sdir > 0) or (left and sdir < 0):
                        climb = 1
                    elif down or (left and sdir > 0) or (right and sdir < 0):
                        climb = -1
                    if climb != 0:
                        self.px += climb * sdir * self.stair_speed * dt
                        self.facing = climb * sdir
                        self.walk_phase += dt * 10.0
                    self.py = st.y_at(self.px)
                    self.vx = 0.0
                    self.vy = 0.0
                    min_sx, max_sx = min(st.x0, st.x1), max(st.x0, st.x1)
                    if self.px < min_sx - 3.0 or self.px > max_sx + 3.0:
                        self.on_stair = None
                        self.on_ground = True
            else:
                self.crouching = down and self.on_ground
                if self.on_ground:
                    if self.whip_timer > 0.0 or self.crouching:
                        self.vx = 0.0
                    else:
                        self.vx = move_dir * self.move_speed
                        if move_dir != 0:
                            self.walk_phase += dt * (13.0 if self.hero_id == "duelist" else 10.5)
                    if jump_pressed and not self.crouching:
                        self.vy = -236.0 if self.hero_id == "duelist" else -228.0
                        self.on_ground = False
                else:
                    air_cap = self.move_speed + 6.0
                    if move_dir != 0:
                        self.vx += move_dir * 290.0 * dt
                        self.vx = max(-air_cap, min(air_cap, self.vx))

        # Physics integration when not climbing stairs
        if self.on_stair is None:
            prev_y = self.py
            self.vy = min(315.0, self.vy + GRAVITY * dt)
            self.px += self.vx * dt
            self.py += self.vy * dt

            min_x = (BOSS_LOCK_X + 10.0) if self.boss_locked else (1090.0 if self.route == "sewers" else 10.0)
            max_x = (BOSS_ARENA_R - 10.0) if self.boss_locked else (STAGE_W - 14.0)
            self.px = max(min_x, min(max_x, self.px))

            self.on_ground = False
            # Solid ground check (skipped over deep Sewer water canal pits!)
            if (not self._is_over_water(self.px)) and self.py >= GROUND_Y and prev_y <= GROUND_Y + 6.0:
                self.py = GROUND_Y
                self.vy = 0.0
                self.on_ground = True
                self.last_safe_x = self.px
                self.last_safe_y = GROUND_Y
            elif self.vy >= 0.0:
                for plat in self.platforms:
                    if plat.x - 4.0 <= self.px <= plat.x + plat.w + 4.0:
                        if prev_y <= plat.y + 4.0 and self.py >= plat.y:
                            self.py = plat.y
                            self.vy = 0.0
                            self.on_ground = True
                            self.last_safe_x = max(plat.x + 8.0, min(plat.x + plat.w - 8.0, self.px))
                            self.last_safe_y = plat.y
                            break

            # Flooded Sewer Water Canal Hazard (-4 HP + Dramatic Splash Bounce back to last safe pier!)
            if self.route == "sewers" and self.py >= GROUND_Y + 12.0:
                self._spawn_burst(self.px, GROUND_Y + 4.0, [C_SEW_WATER_HI, C_SEW_WATER_MD, C_HOLY_1], count=16, spd=115.0)
                if audio:
                    audio.play_oneshot("cv_splash", 0.92, muted)
                if not self.godmode:
                    self.hp = max(0, self.hp - 4)
                    self.invuln_t = 1.25
                    self.shake_t = 0.25
                    self.shake_mag = 3.0
                    if self.hp <= 0:
                        self.state = "gameover"
                        self.end_timer = 0.0
                        if audio:
                            audio.stop_all()
                        return
                # Bounce cleanly back onto last safe solid pier!
                self.px = self.last_safe_x
                self.py = self.last_safe_y - 16.0
                self.vx = 0.0
                self.vy = -125.0
                self.on_ground = False

        # Camera Lock & Boss Sanctum Trigger!
        boss = self.active_boss()
        if not self.boss_locked and self.px >= BOSS_LOCK_X + 20.0:
            self.boss_locked = True
            boss.awake = True
            self.banner_msg = "BOSS // MUTATED SEWER GATOR" if self.route == "sewers" else "BOSS // COLOSSAL STONE GOLEM"
            self.banner_t = 3.2
            self.shake_t = 0.35
            self.shake_mag = 3.0
            if audio:
                audio.play_oneshot("cv_gator_roar" if self.route == "sewers" else "cv_quake", 0.90, muted)

        if self.boss_locked:
            target_cam = BOSS_LOCK_X
        else:
            cam_min = 1080.0 if self.route == "sewers" else 0.0
            target_cam = max(cam_min, min(STAGE_W - CANVAS_W, self.px - CANVAS_W * 0.38))
        self.cam_x += (target_cam - self.cam_x) * min(1.0, dt * 7.5)

        # ------------------------------------------------------------------
        # 2. Primary Weapon Hits (Chain Whip OR Rapid Silver Rapier!)
        # ------------------------------------------------------------------
        whip_rect = self.whip_active_rect()
        if self.hero_id == "duelist":
            whip_dmg = 2 if self.whip_tier >= 2 else 1  # Rapid 2x speed -> blazing combo DPS!
        else:
            whip_dmg = 3 if self.whip_tier >= 2 else 2

        if whip_rect is not None:
            for c in self.candles:
                if c.alive and whip_rect.colliderect(pygame.Rect(int(c.x - 5), int(c.y - 12), 10, 14)):
                    c.alive = False
                    self.pickups.append(Pickup(c.x, c.y - 4, -70.0, c.drop))
                    self._spawn_burst(c.x, c.y - 6, [C_FIRE_1, C_FIRE_2, C_GOLD], count=8)
                    if audio:
                        audio.play_oneshot("cv_hit", 0.72, muted)

            if self.secret_wall_intact:
                sw_rect = pygame.Rect(int(self.secret_wall_x - 8), int(self.secret_wall_y - 12), 16, 18)
                if whip_rect.colliderect(sw_rect):
                    self.secret_wall_intact = False
                    self.pickups.append(Pickup(self.secret_wall_x, self.secret_wall_y - 4, -80.0, "MEAT"))
                    self._spawn_burst(self.secret_wall_x, self.secret_wall_y, [C_STONE_HI, C_STONE_MID, C_GOLD], count=12)
                    self.banner_msg = "FOUND SECRET WALL ROAST!"
                    self.banner_t = 2.2
                    if audio:
                        audio.play_oneshot("cv_hit", 0.85, muted)

            for ep in self.enemy_projs:
                if ep.alive and ep.kind in ("BONE", "BOULDER", "FIREBALL"):
                    er = pygame.Rect(int(ep.x - ep.r), int(ep.y - ep.r), int(ep.r * 2), int(ep.r * 2))
                    if whip_rect.colliderect(er):
                        ep.alive = False
                        self.score += 50
                        self._spawn_burst(ep.x, ep.y, [C_STONE_HI, C_TABARD, C_FIRE_1], count=6)
                        if audio:
                            audio.play_oneshot("cv_hit", 0.65, muted)

            for idx, en in enumerate(self.enemies):
                if not en.alive or idx in self.whip_hit_ids:
                    continue
                if en.kind == "MERMAN" and en.sub_state == "WAIT":
                    continue
                er = pygame.Rect(int(en.x - en.w * 0.5), int(en.y - en.h), int(en.w), int(en.h))
                if whip_rect.colliderect(er):
                    self.whip_hit_ids.add(idx)
                    self._hurt_enemy(en, whip_dmg, audio, muted)

            if boss.awake and boss.alive and not boss.dying and -99 not in self.whip_hit_ids:
                if whip_rect.colliderect(boss.rect()):
                    self.whip_hit_ids.add(-99)
                    self._hurt_boss(boss, whip_dmg, audio, muted)

        # ------------------------------------------------------------------
        # 3. Sub-Weapon Projectiles (Knife, Axe, Cross, Holy Water)
        # ------------------------------------------------------------------
        for sp in self.sub_projs:
            if not sp.alive:
                continue
            sp.age += dt
            if sp.kind == "KNIFE":
                sp.x += sp.vx * dt
                if sp.age > 1.3 or abs(sp.x - self.cam_x - CANVAS_W * 0.5) > 220:
                    sp.alive = False
            elif sp.kind == "AXE":
                sp.vy += GRAVITY * 0.88 * dt
                sp.x += sp.vx * dt
                sp.y += sp.vy * dt
                if sp.y > CANVAS_H + 16:
                    sp.alive = False
            elif sp.kind == "CROSS":
                sp.vx -= sp.facing * 175.0 * dt
                sp.x += sp.vx * dt
                if sp.age > 2.6 or abs(sp.x - self.cam_x - CANVAS_W * 0.5) > 290:
                    sp.alive = False
                elif sp.age > 0.55 and abs(sp.x - self.px) < 12.0 and abs(sp.y - (self.py - 14.0)) < 18.0:
                    sp.alive = False
            elif sp.kind == "HOLY WATER":
                if not sp.is_flame:
                    sp.vy += GRAVITY * 0.85 * dt
                    sp.x += sp.vx * dt
                    sp.y += sp.vy * dt
                    landed = False
                    if (not self._is_over_water(sp.x)) and sp.y >= GROUND_Y:
                        sp.y = GROUND_Y
                        landed = True
                    elif sp.y > CANVAS_H + 10:
                        sp.alive = False
                    else:
                        for plat in self.platforms:
                            if plat.x <= sp.x <= plat.x + plat.w and sp.vy > 0 and abs(sp.y - plat.y) < 5.0:
                                sp.y = plat.y
                                landed = True
                                break
                    if landed:
                        sp.is_flame = True
                        sp.vx = sp.vy = sp.age = 0.0
                        self._spawn_burst(sp.x, sp.y - 6, [C_HOLY_1, C_HOLY_2, C_HOLY_3], count=10)
                        if audio:
                            audio.play_oneshot("cv_holy_water", 0.88, muted)
                elif sp.age > 1.25:
                    sp.alive = False

            if not sp.alive:
                continue
            pr = pygame.Rect(int(sp.x - 11), int(sp.y - 22), 22, 22) if sp.is_flame else pygame.Rect(int(sp.x - 6), int(sp.y - 6), 12, 12)
            dmg = 3 if (sp.kind == "AXE" and not sp.is_flame) else 2

            for c in self.candles:
                if c.alive and pr.colliderect(pygame.Rect(int(c.x - 5), int(c.y - 12), 10, 14)):
                    c.alive = False
                    self.pickups.append(Pickup(c.x, c.y - 4, -70.0, c.drop))
                    self._spawn_burst(c.x, c.y - 6, [C_FIRE_1, C_FIRE_2], count=6)

            for idx, en in enumerate(self.enemies):
                if not en.alive or sp.hit_cooldowns.get(idx, 0.0) > self.elapsed:
                    continue
                if en.kind == "MERMAN" and en.sub_state == "WAIT":
                    continue
                er = pygame.Rect(int(en.x - en.w * 0.5), int(en.y - en.h), int(en.w), int(en.h))
                if pr.colliderect(er):
                    self._hurt_enemy(en, dmg, audio, muted)
                    sp.hit_cooldowns[idx] = self.elapsed + 0.24
                    if sp.kind == "KNIFE":
                        sp.alive = False
                        break

            if sp.alive and boss.awake and boss.alive and not boss.dying:
                if sp.hit_cooldowns.get(-99, 0.0) <= self.elapsed and pr.colliderect(boss.rect()):
                    self._hurt_boss(boss, dmg, audio, muted)
                    sp.hit_cooldowns[-99] = self.elapsed + 0.28
                    if sp.kind == "KNIFE":
                        sp.alive = False

        self.sub_projs = [sp for sp in self.sub_projs if sp.alive]

        # ------------------------------------------------------------------
        # 4. Enemy AI (Overworld: Zombie/Skeleton/Bat/Wolf + Sewers: Merman/Rat/Ghost!)
        # ------------------------------------------------------------------
        h_rect = self.hero_rect()
        for en in self.enemies:
            if not en.alive:
                continue
            en.hit_flash = max(0.0, en.hit_flash - dt)
            if not en.active and abs(en.x - self.px) < 195.0:
                en.active = True
            if not en.active:
                continue

            if en.kind == "ZOMBIE":
                en.facing = -1 if self.px < en.x else 1
                en.x += en.facing * 24.0 * dt
            elif en.kind == "SKELETON":
                en.facing = -1 if self.px < en.x else 1
                dist = abs(self.px - en.x)
                if dist < 56.0:
                    en.x -= en.facing * 26.0 * dt
                elif dist > 110.0:
                    en.x += en.facing * 24.0 * dt
                en.x = max(en.home_x - 38.0, min(en.home_x + 38.0, en.x))
                en.ai_timer -= dt
                if en.ai_timer <= 0.0 and dist < 175.0:
                    en.ai_timer = self.rng.uniform(1.55, 2.25)
                    self.enemy_projs.append(EnemyProjectile("BONE", en.x + en.facing * 6.0, en.y - 18.0, en.facing * 68.0, -162.0, r=4.0, dmg=2))
            elif en.kind == "BAT":
                en.ai_timer += dt * 4.5
                en.facing = -1 if self.px < en.x else 1
                en.x += en.facing * 52.0 * dt
                target_y = min(GROUND_Y - 14.0, max(44.0, self.py - 18.0 + math.sin(en.ai_timer) * 26.0))
                en.y += (target_y - en.y) * min(1.0, dt * 3.0)
            elif en.kind == "WOLF":
                en.facing = -1 if self.px < en.x else 1
                en.ai_timer -= dt
                if en.y < GROUND_Y:
                    en.vy += GRAVITY * 0.85 * dt
                    en.x += en.vx * dt
                    en.y += en.vy * dt
                    if en.y >= GROUND_Y:
                        en.y = GROUND_Y; en.vx = en.vy = 0.0; en.ai_timer = 1.45
                else:
                    if abs(self.px - en.x) < 115.0 and en.ai_timer <= 0.0:
                        if en.ai_timer <= -0.48:
                            en.vx = en.facing * 90.0; en.vy = -148.0; en.y -= 1.0; en.ai_timer = 1.45
                    else:
                        en.x += en.facing * 28.0 * dt
            elif en.kind == "MERMAN":
                # Classic Castlevania 1 Merman: bursts straight UP out of water -> walks -> spits fireball!
                en.facing = -1 if self.px < en.x else 1
                if en.sub_state == "WAIT":
                    if abs(self.px - en.home_x) < 128.0:
                        en.sub_state = "LEAP"
                        en.x = en.home_x
                        en.y = GROUND_Y + 14.0
                        en.vy = -255.0
                        en.vx = en.facing * 32.0
                        self._spawn_burst(en.x, GROUND_Y + 2.0, [C_SEW_WATER_HI, C_SEW_WATER_MD, C_HOLY_1], count=12, spd=95.0)
                        if audio:
                            audio.play_oneshot("cv_splash", 0.72, muted)
                    continue
                elif en.sub_state == "LEAP":
                    prev_my = en.y
                    en.vy += GRAVITY * 0.85 * dt
                    en.x += en.vx * dt
                    en.y += en.vy * dt
                    landed_m = False
                    if en.vy > 0.0:
                        for plat in self.platforms:
                            if plat.x <= en.x <= plat.x + plat.w and prev_my <= plat.y + 6.0 and en.y >= plat.y:
                                en.y = plat.y; en.vy = en.vx = 0.0; landed_m = True; break
                        if (not landed_m) and (not self._is_over_water(en.x)) and en.y >= GROUND_Y:
                            en.y = GROUND_Y; en.vy = en.vx = 0.0; landed_m = True
                    if landed_m:
                        en.sub_state = "WALK"
                        en.ai_timer = 1.05
                    elif en.y > GROUND_Y + 28.0:
                        en.sub_state = "WAIT"
                elif en.sub_state == "WALK":
                    en.x += en.facing * 32.0 * dt
                    en.ai_timer -= dt
                    # Check whether the Merman is STILL supported by a platform or dry floor!
                    supported = (abs(en.y - GROUND_Y) < 2.5 and not self._is_over_water(en.x))
                    if not supported:
                        for plat in self.platforms:
                            if plat.x - 2.0 <= en.x <= plat.x + plat.w + 2.0 and abs(en.y - plat.y) < 3.5:
                                supported = True
                                break
                    if not supported:
                        # Walked off platform edge or pier -> drop cleanly under gravity!
                        en.sub_state = "LEAP"
                        en.vy = 0.0
                        en.vx = en.facing * 26.0
                    elif en.ai_timer <= 0.0:
                        # Pause & spit classic Merman Fireball!
                        self.enemy_projs.append(EnemyProjectile("FIREBALL", en.x + en.facing * 7.0, en.y - 15.0, en.facing * 98.0, 0.0, r=4.0, dmg=2))
                        self._spawn_burst(en.x + en.facing * 7.0, en.y - 15.0, [C_FIRE_1, C_FIRE_2], count=5)
                        en.ai_timer = 1.55
            elif en.kind == "RAT":
                en.facing = -1 if self.px < en.x else 1
                en.x += en.facing * 56.0 * dt
                en.x = max(en.home_x - 42.0, min(en.home_x + 42.0, en.x))
            elif en.kind == "GHOST":
                # Floating translucent sewer wraith weaving toward the hero
                en.ai_timer += dt * 3.2
                dx_g = self.px - en.x
                dy_g = (self.py - 18.0 + math.sin(en.ai_timer) * 16.0) - en.y
                d_g = max(math.hypot(dx_g, dy_g), 1e-4)
                en.facing = -1 if dx_g < 0 else 1
                en.x += (dx_g / d_g) * 34.0 * dt
                en.y += (dy_g / d_g) * 28.0 * dt

            er = pygame.Rect(int(en.x - en.w * 0.5), int(en.y - en.h), int(en.w), int(en.h))
            if er.colliderect(h_rect):
                self.damage_hero(2, en.x, audio, muted)

        # ------------------------------------------------------------------
        # 5. Boss AI (Overworld: Stone Golem  |  Sewers: Acid-Spitting Sewer Gator!)
        # ------------------------------------------------------------------
        if self.route == "sewers":
            self._step_gator_boss(dt, h_rect, audio, muted)
        else:
            self._step_golem_boss(dt, h_rect, audio, muted)

        # ------------------------------------------------------------------
        # 6. Enemy Projectiles (Overworld + Sewers Fireballs, Acid Globs, Acid Pools, Sewer Waves!)
        # ------------------------------------------------------------------
        for ep in self.enemy_projs:
            if not ep.alive:
                continue
            ep.age += dt
            if ep.kind in ("BONE", "BOULDER"):
                ep.vy += GRAVITY * 0.78 * dt
                ep.x += ep.vx * dt; ep.y += ep.vy * dt
                if ep.y > GROUND_Y + 8.0:
                    ep.alive = False
                    if ep.kind == "BOULDER":
                        self._spawn_burst(ep.x, GROUND_Y - 2, [C_STONE_HI, C_STONE_MID], count=6)
            elif ep.kind == "FIREBALL":
                ep.x += ep.vx * dt
                if ep.age > 2.4 or abs(ep.x - self.cam_x - CANVAS_W * 0.5) > 220:
                    ep.alive = False
            elif ep.kind == "ACID":
                ep.vy += GRAVITY * 0.72 * dt
                ep.x += ep.vx * dt; ep.y += ep.vy * dt
                if ep.y >= GROUND_Y:
                    # Splashes into a bubbling Acid Pool on the cistern floor for 2.4s!
                    ep.kind = "ACID_POOL"
                    ep.y = GROUND_Y - 2.0
                    ep.vx = ep.vy = 0.0
                    ep.r = 10.0
                    ep.dmg = 2
                    ep.age = 0.0
                    self._spawn_burst(ep.x, GROUND_Y - 3, [C_ACID_1, C_ACID_2, C_ACID_3], count=7)
            elif ep.kind == "ACID_POOL":
                if ep.age > 2.4:
                    ep.alive = False
            elif ep.kind in ("SHOCKWAVE", "SEWER_WAVE"):
                ep.x += ep.vx * dt
                if ep.x < BOSS_LOCK_X - 10 or ep.x > BOSS_ARENA_R + 10 or ep.age > 3.2:
                    ep.alive = False
            elif ep.kind == "RUBBLE":
                if ep.age > 0.42:
                    ep.vy = min(230.0, ep.vy + GRAVITY * 0.62 * dt)
                    ep.y += ep.vy * dt
                if ep.y >= GROUND_Y:
                    ep.alive = False
                    self._spawn_burst(ep.x, GROUND_Y - 2, [C_STONE_HI, C_STONE_MID], count=5)

            if ep.alive:
                if ep.kind == "SEWER_WAVE":
                    er = pygame.Rect(int(ep.x - 10), int(GROUND_Y - 22), 20, 22)
                elif ep.kind == "ACID_POOL":
                    er = pygame.Rect(int(ep.x - 10), int(GROUND_Y - 6), 20, 6)
                else:
                    er = pygame.Rect(int(ep.x - ep.r), int(ep.y - ep.r), int(ep.r * 2), int(ep.r * 2))
                if er.colliderect(h_rect):
                    self.damage_hero(ep.dmg, ep.x, audio, muted)
                    if ep.kind not in ("SHOCKWAVE", "SEWER_WAVE", "ACID_POOL"):
                        ep.alive = False

        self.enemy_projs = [ep for ep in self.enemy_projs if ep.alive]

        # ------------------------------------------------------------------
        # 7. Pickups (Hearts, Weapon Upgrade, Sub-Weapons, Wall Roast, Magic Orb!)
        # ------------------------------------------------------------------
        for pk in self.pickups:
            pk.life -= dt
            if pk.kind == "ORB":
                if pk.y < GROUND_Y - 12.0:
                    pk.y += 42.0 * dt
            else:
                pk.vy = min(220.0, pk.vy + GRAVITY * 0.75 * dt)
                pk.y += pk.vy * dt
                if (not self._is_over_water(pk.x)) and pk.y >= GROUND_Y:
                    pk.y = GROUND_Y; pk.vy = 0.0
                else:
                    for plat in self.platforms:
                        if plat.x <= pk.x <= plat.x + plat.w and pk.vy > 0 and abs(pk.y - plat.y) < 5.0:
                            pk.y = plat.y; pk.vy = 0.0; break

            pr = pygame.Rect(int(pk.x - 7), int(pk.y - 12), 14, 14)
            if pr.colliderect(h_rect):
                pk.life = 0.0
                if pk.kind == "HEART":
                    self.hearts = min(99, self.hearts + 2); self.score += 50
                elif pk.kind == "BIG_HEART":
                    self.hearts = min(99, self.hearts + 5); self.score += 150
                elif pk.kind == "WHIP_UP":
                    self.whip_tier = 2; self.score += 500
                    self.banner_msg = "SILVER ESTOC UPGRADE!" if self.hero_id == "duelist" else "MORNING STAR WHIP UPGRADE!"
                    self.banner_t = 2.4
                elif pk.kind == "MEAT":
                    self.hp = min(self.max_hp, self.hp + 8); self.score += 400
                    self.banner_msg = "WALL ROAST // +8 HP!"
                    self.banner_t = 2.2
                elif pk.kind in SUB_ROSTER:
                    self.sub_weapon = pk.kind
                    self.hearts = min(99, self.hearts + 3)
                    self.banner_msg = f"SUB-WEAPON: {pk.kind}"
                    self.banner_t = 2.0
                elif pk.kind == "ORB":
                    self.hp = self.max_hp
                    self.score += int(self.stage_time) * 10 + self.hearts * 100
                    self.state = "cleared"
                    self.end_timer = 0.0
                    if audio:
                        audio.stop_all()
                        audio.play_oneshot("cv_clear", 0.95, muted)
                    break
                if audio:
                    audio.play_oneshot("cv_pickup", 0.85, muted)

        self.pickups = [pk for pk in self.pickups if pk.life > 0.0]

    def _step_golem_boss(self, dt: float, h_rect: pygame.Rect, audio: SoundBank | None, muted: bool) -> None:
        g = self.golem
        if not (g.awake and g.alive):
            return
        g.hit_flash = max(0.0, g.hit_flash - dt)
        if g.dying:
            g.death_timer += dt
            if self.rng.random() < 0.45:
                self._spawn_burst(g.x + self.rng.uniform(-24, 24), g.y - self.rng.uniform(8, g.h), [C_FIRE_1, C_FIRE_2, C_CRIMSON, C_STONE_HI], count=6, spd=95.0)
                self.shake_t = 0.15; self.shake_mag = 2.5
            if g.death_timer >= 1.45:
                g.alive = False; self.score += 5000
                if not self.orb_spawned:
                    self.orb_spawned = True
                    self.pickups.append(Pickup(2200.0, 72.0, 20.0, "ORB", life=999.0))
                    self.banner_msg = "GOLEM SHATTERED! CLAIM THE ORB!"
                    self.banner_t = 4.0
            return

        enraged = (g.hp <= g.max_hp // 2)
        g.facing = -1 if self.px < g.x else 1
        g.timer -= dt
        if g.state == "IDLE":
            g.arm_lift = max(0.0, g.arm_lift - dt * 3.0)
            if g.timer <= 0.0:
                choice = g.attack_cycle % 3
                g.attack_cycle += 1
                if choice == 0:
                    g.state = "WINDUP_ROCK"; g.timer = 0.52 if enraged else 0.68
                elif choice == 1:
                    g.state = "WINDUP_QUAKE"; g.timer = 0.58 if enraged else 0.74
                else:
                    g.state = "ADVANCE"; g.timer = 1.15
        elif g.state == "ADVANCE":
            g.step_phase += dt * (4.6 if enraged else 3.4)
            g.x = max(BOSS_LOCK_X + 74.0, min(BOSS_ARENA_R - 38.0, g.x + g.facing * (36.0 if enraged else 26.0) * dt))
            if g.timer <= 0.0:
                g.state = "IDLE"; g.timer = 0.45 if enraged else 0.65
        elif g.state == "WINDUP_ROCK":
            g.arm_lift = min(1.0, g.arm_lift + dt * 3.2)
            if g.timer <= 0.0:
                for spd_x in ((112.0, 152.0) if enraged else (126.0,)):
                    self.enemy_projs.append(EnemyProjectile("BOULDER", g.x + g.facing * 20.0, g.y - 54.0, g.facing * spd_x, -152.0, r=7.0, dmg=3))
                self._spawn_burst(g.x + g.facing * 20.0, g.y - 54.0, [C_STONE_HI, C_STONE_MID], count=6)
                if audio:
                    audio.play_oneshot("cv_sub", 0.80, muted)
                g.state = "RECOVER"; g.timer = 0.65 if enraged else 0.90
        elif g.state == "WINDUP_QUAKE":
            g.arm_lift = min(1.2, g.arm_lift + dt * 3.5)
            if g.timer <= 0.0:
                g.arm_lift = 0.0; self.shake_t = 0.55; self.shake_mag = 4.5
                if audio:
                    audio.play_oneshot("cv_quake", 0.98, muted)
                self._spawn_burst(g.x, GROUND_Y - 4, [C_FIRE_2, C_STONE_HI, C_CRIMSON], count=14, spd=110.0)
                for sdir in (-1, 1):
                    self.enemy_projs.append(EnemyProjectile("SHOCKWAVE", g.x + sdir * 20.0, GROUND_Y - 6.0, sdir * (118.0 if enraged else 96.0), 0.0, r=7.0, dmg=3))
                for _ in range(4 if enraged else 3):
                    rx = self.rng.uniform(BOSS_LOCK_X + 24.0, BOSS_ARENA_R - 24.0)
                    self.enemy_projs.append(EnemyProjectile("RUBBLE", rx, HUD_H + 6.0, 0.0, self.rng.uniform(20.0, 45.0), r=5.0, dmg=2))
                g.state = "RECOVER"; g.timer = 0.85 if enraged else 1.15
        elif g.state == "RECOVER":
            g.arm_lift = max(0.0, g.arm_lift - dt * 2.5)
            if g.timer <= 0.0:
                g.state = "IDLE"; g.timer = 0.50 if enraged else 0.78
        if g.rect().colliderect(h_rect):
            self.damage_hero(3, g.x, audio, muted)

    def _step_gator_boss(self, dt: float, h_rect: pygame.Rect, audio: SoundBank | None, muted: bool) -> None:
        """Giant Mutated Acid-Spitting Sewer Gator AI (Acid Volley + Lunge Chomp + Tail-Slap Sewer Wave!)."""
        gt = self.gator
        if not (gt.awake and gt.alive):
            return
        gt.hit_flash = max(0.0, gt.hit_flash - dt)
        if gt.dying:
            gt.death_timer += dt
            if self.rng.random() < 0.45:
                self._spawn_burst(gt.x + self.rng.uniform(-32, 32), gt.y - self.rng.uniform(6, gt.h), [C_ACID_1, C_ACID_2, C_SEW_WATER_HI], count=7, spd=105.0)
                self.shake_t = 0.15; self.shake_mag = 2.5
            if gt.death_timer >= 1.45:
                gt.alive = False; self.score += 6000
                if not self.orb_spawned:
                    self.orb_spawned = True
                    self.pickups.append(Pickup(2200.0, 72.0, 20.0, "ORB", life=999.0))
                    self.banner_msg = "SEWER GATOR SLAIN! CLAIM THE ORB!"
                    self.banner_t = 4.0
            return

        enraged = (gt.hp <= gt.max_hp // 2)
        if gt.state not in ("LUNGE",):
            gt.facing = -1 if self.px < gt.x else 1
        gt.timer -= dt

        if gt.state == "IDLE":
            gt.jaw_open = max(0.0, gt.jaw_open - dt * 4.0)
            gt.tail_lift = max(0.0, gt.tail_lift - dt * 4.0)
            if gt.timer <= 0.0:
                choice = gt.attack_cycle % 3
                gt.attack_cycle += 1
                if choice == 0:
                    gt.state = "WINDUP_ACID"; gt.timer = 0.48 if enraged else 0.62
                elif choice == 1:
                    gt.state = "WINDUP_LUNGE"; gt.timer = 0.52 if enraged else 0.68
                    if audio:
                        audio.play_oneshot("cv_gator_roar", 0.80, muted)
                else:
                    gt.state = "WINDUP_TAIL"; gt.timer = 0.55 if enraged else 0.72
        elif gt.state == "WINDUP_ACID":
            gt.jaw_open = min(1.0, gt.jaw_open + dt * 4.0)
            if gt.timer <= 0.0:
                # Lob 3 (or 4 if enraged!) arcing neon-green toxic acid globs!
                spds = (85.0, 128.0, 170.0, 205.0) if enraged else (90.0, 136.0, 178.0)
                for sx in spds:
                    self.enemy_projs.append(EnemyProjectile("ACID", gt.x + gt.facing * 26.0, gt.y - 24.0, gt.facing * sx, -165.0, r=5.0, dmg=2))
                self._spawn_burst(gt.x + gt.facing * 26.0, gt.y - 24.0, [C_ACID_1, C_ACID_2], count=9)
                if audio:
                    audio.play_oneshot("cv_acid", 0.92, muted)
                gt.state = "RECOVER"; gt.timer = 0.72 if enraged else 0.95
        elif gt.state == "WINDUP_LUNGE":
            gt.jaw_open = min(1.2, gt.jaw_open + dt * 4.5)
            if gt.timer <= 0.0:
                gt.state = "LUNGE"
                gt.lunge_vx = gt.facing * (185.0 if enraged else 155.0)
                gt.timer = 0.72
        elif gt.state == "LUNGE":
            gt.x = max(BOSS_LOCK_X + 44.0, min(BOSS_ARENA_R - 44.0, gt.x + gt.lunge_vx * dt))
            gt.jaw_open = 0.4 + 0.6 * abs(math.sin(self.elapsed * 24.0))
            if gt.timer <= 0.0:
                gt.state = "RECOVER"; gt.timer = 0.65 if enraged else 0.88
        elif gt.state == "WINDUP_TAIL":
            gt.tail_lift = min(1.0, gt.tail_lift + dt * 4.0)
            if gt.timer <= 0.0:
                gt.tail_lift = 0.0; self.shake_t = 0.48; self.shake_mag = 4.0
                if audio:
                    audio.play_oneshot("cv_splash", 0.95, muted)
                self._spawn_burst(gt.x - gt.facing * 24.0, GROUND_Y - 4, [C_SEW_WATER_HI, C_ACID_2], count=16, spd=120.0)
                for sdir in (-1, 1):
                    self.enemy_projs.append(EnemyProjectile("SEWER_WAVE", gt.x + sdir * 22.0, GROUND_Y - 11.0, sdir * (126.0 if enraged else 104.0), 0.0, r=9.0, dmg=3))
                gt.state = "RECOVER"; gt.timer = 0.80 if enraged else 1.05
        elif gt.state == "RECOVER":
            gt.jaw_open = max(0.0, gt.jaw_open - dt * 3.5)
            gt.tail_lift = max(0.0, gt.tail_lift - dt * 3.5)
            if gt.timer <= 0.0:
                gt.state = "IDLE"; gt.timer = 0.48 if enraged else 0.72

        if gt.rect().colliderect(h_rect):
            self.damage_hero(3, gt.x, audio, muted)

    def _hurt_enemy(self, en: Enemy, dmg: int, audio: SoundBank | None, muted: bool) -> None:
        en.hp -= dmg
        en.hit_flash = 0.14
        self._spawn_burst(en.x, en.y - en.h * 0.5, [C_FIRE_1, C_FIRE_2, C_CRIMSON], count=6)
        if audio:
            audio.play_oneshot("cv_hit", 0.85, muted)
        if en.hp <= 0:
            en.alive = False
            self.score += en.pts
            self._spawn_burst(en.x, en.y - en.h * 0.5, [C_FIRE_1, C_FIRE_2, C_FIRE_3], count=12, spd=95.0)
            if self.rng.random() < 0.42:
                self.pickups.append(Pickup(en.x, en.y - 6, -75.0, "HEART"))

    def _hurt_boss(self, boss, dmg: int, audio: SoundBank | None, muted: bool) -> None:
        boss.hp = max(0, boss.hp - dmg)
        boss.hit_flash = 0.14
        cols = [C_ACID_1, C_SEW_WATER_HI, C_FIRE_1] if self.route == "sewers" else [C_FIRE_1, C_GOLD, C_STONE_HI]
        self._spawn_burst(boss.x - boss.facing * 12, boss.y - boss.h * 0.5, cols, count=7)
        if audio:
            audio.play_oneshot("cv_hit", 0.90, muted)
        if boss.hp <= 0 and not boss.dying:
            boss.dying = True
            boss.death_timer = 0.0
            self.enemy_projs.clear()
            if audio:
                audio.play_oneshot("cv_gator_roar" if self.route == "sewers" else "cv_quake", 0.95, muted)

    # =========================================================================
    # CRISP 320x180 PIXEL-ART SCENE RENDERER
    # =========================================================================
    def render(self, surf: pygame.Surface, draw_lowres_hud: bool = True) -> None:
        sx_off = int(self.rng.uniform(-self.shake_mag, self.shake_mag)) if self.shake_t > 0.0 else 0
        sy_off = int(self.rng.uniform(-self.shake_mag, self.shake_mag)) if self.shake_t > 0.0 else 0
        cx = int(self.cam_x) + sx_off
        gy = int(GROUND_Y) + sy_off

        if self.route == "sewers":
            self._draw_sewer_background(surf, cx, gy)
        else:
            self._draw_village_background(surf, cx, gy)

        # Mid-Stage Sewers Iron Hatch & Downward Grate Entrance (Village Square x=1080!)
        if self.route == "village":
            ex_s = int(SEWER_ENTRANCE_X - cx)
            if -32 <= ex_s <= CANVAS_W + 32:
                pygame.draw.rect(surf, C_SEW_BG, (ex_s - 14, gy - 2, 28, 22))
                pygame.draw.rect(surf, C_SEW_BRICK_HI, (ex_s - 15, gy - 3, 30, 3))
                # Downward stone steps visible under the iron grate + glowing green sewer mist!
                for si in range(4):
                    pygame.draw.rect(surf, C_SEW_BRICK_MD, (ex_s - 10 + si * 4, gy + 2 + si * 4, 14 - si * 2, 3))
                pygame.draw.line(surf, C_ACID_2, (ex_s - 12, gy - 2), (ex_s + 12, gy - 2), 1)
                # Subtle arched iron sewer marker sign above grate
                pygame.draw.rect(surf, C_INK, (ex_s - 18, gy - 28, 36, 11))
                pygame.draw.rect(surf, C_SEW_WATER_HI, (ex_s - 18, gy - 28, 36, 11), 1)
                lbl_s = self.fonts["sm"].render("SEWERS", False, C_ACID_1)
                surf.blit(lbl_s, (ex_s - lbl_s.get_width() // 2, gy - 27))
                pygame.draw.polygon(surf, C_ACID_1, [(ex_s - 3, gy - 14), (ex_s + 3, gy - 14), (ex_s, gy - 10)])

        # Platforms & Walkable Diagonal Staircases
        p_dk = C_SEW_BRICK_DK if self.route == "sewers" else C_STONE_DARK
        p_md = C_SEW_BRICK_MD if self.route == "sewers" else C_STONE_MID
        p_hi = C_SEW_BRICK_HI if self.route == "sewers" else C_STONE_HI
        for plat in self.platforms:
            px0 = int(plat.x - cx)
            py0 = int(plat.y + sy_off)
            if px0 + plat.w < -8 or px0 > CANVAS_W + 8:
                continue
            pygame.draw.rect(surf, p_dk, (px0, py0, int(plat.w), int(plat.h)))
            pygame.draw.rect(surf, p_md, (px0 + 1, py0 + 1, int(plat.w) - 2, int(plat.h) - 3))
            pygame.draw.line(surf, p_hi, (px0, py0), (px0 + int(plat.w), py0), 1)
            for sx_b in range(px0, px0 + int(plat.w), 12):
                pygame.draw.line(surf, C_INK, (sx_b, py0), (sx_b, py0 + int(plat.h)), 1)

        for st in self.stairs:
            steps = 8
            for i in range(steps):
                u = i / float(steps - 1)
                sx_s = int(st.x0 + (st.x1 - st.x0) * u - cx)
                sy_s = int(st.y0 + (st.y1 - st.y0) * u + sy_off)
                if -12 <= sx_s <= CANVAS_W + 12:
                    pygame.draw.rect(surf, p_md, (sx_s - 4, sy_s, 9, 4))
                    pygame.draw.line(surf, p_hi, (sx_s - 4, sy_s), (sx_s + 4, sy_s), 1)

        # Secret Cracked Wall Roast Block
        if self.secret_wall_intact:
            swx = int(self.secret_wall_x - cx)
            swy = int(self.secret_wall_y + sy_off)
            if -20 <= swx <= CANVAS_W + 20:
                pygame.draw.rect(surf, (92, 74, 68), (swx - 8, swy - 12, 16, 18))
                pygame.draw.rect(surf, C_INK, (swx - 8, swy - 12, 16, 18), 1)
                pygame.draw.lines(surf, C_GOLD, False, [(swx - 4, swy - 8), (swx, swy - 3), (swx + 3, swy + 2)], 1)

        # Boss Iron Portcullis Gate
        if self.boss_locked:
            gx_p = int(BOSS_LOCK_X - cx)
            for bar_x in (gx_p, gx_p + 4, gx_p + 8):
                pygame.draw.line(surf, C_STEEL_DK, (bar_x, HUD_H), (bar_x, gy), 2)
            for bar_y in range(HUD_H + 14, gy, 18):
                pygame.draw.line(surf, C_STEEL, (gx_p - 1, bar_y), (gx_p + 9, bar_y), 1)

        # Candles / Sewer Wall Torches
        for c in self.candles:
            if not c.alive:
                continue
            ccx, ccy = int(c.x - cx), int(c.y + sy_off)
            if -12 <= ccx <= CANVAS_W + 12:
                pygame.draw.rect(surf, C_GOLD_DK, (ccx - 2, ccy - 6, 5, 6))
                pygame.draw.rect(surf, C_GOLD, (ccx - 1, ccy - 8, 3, 2))
                fl = 2 + int(self.elapsed * 14.0 + c.x) % 3
                pygame.draw.circle(surf, C_FIRE_2, (ccx, ccy - 10), fl)
                pygame.draw.rect(surf, C_FIRE_1, (ccx - 1, ccy - 11, 2, 2))

        for pk in self.pickups:
            pkx, pky = int(pk.x - cx), int(pk.y + sy_off)
            if -14 <= pkx <= CANVAS_W + 14:
                self._draw_pickup(surf, pkx, pky, pk.kind)

        for en in self.enemies:
            if not en.alive or (en.kind == "MERMAN" and en.sub_state == "WAIT"):
                continue
            ex, ey = int(en.x - cx), int(en.y + sy_off)
            if -24 <= ex <= CANVAS_W + 24:
                self._draw_enemy(surf, ex, ey, en)

        # Active Boss (Stone Golem OR Acid-Spitting Sewer Gator!)
        if self.route == "sewers":
            if self.gator.alive:
                gx = int(self.gator.x - cx)
                if -76 <= gx <= CANVAS_W + 76:
                    self._draw_gator(surf, gx, int(self.gator.y + sy_off), self.gator)
        elif self.golem.alive:
            gx = int(self.golem.x - cx)
            if -64 <= gx <= CANVAS_W + 64:
                self._draw_golem(surf, gx, int(self.golem.y + sy_off), self.golem)

        # Hero Sprite (Crusader Knight OR Hatless Rapier Duelist!) + Attack VFX
        hx, hy = int(self.px - cx), int(self.py + sy_off)
        if not (self.invuln_t > 0.0 and int(self.elapsed * 22.0) % 2 == 0):
            if self.hero_id == "duelist":
                self._draw_duelist(surf, hx, hy)
            else:
                self._draw_crusader(surf, hx, hy)
        if self.hero_id == "duelist":
            self._draw_rapier_thrust(surf, hx, hy)
        else:
            self._draw_whip(surf, hx, hy)

        for sp in self.sub_projs:
            self._draw_sub_proj(surf, int(sp.x - cx), int(sp.y + sy_off), sp)
        for ep in self.enemy_projs:
            self._draw_enemy_proj(surf, int(ep.x - cx), int(ep.y + sy_off), ep)

        for p in self.particles:
            px_p, py_p = int(p.x - cx), int(p.y + sy_off)
            if 0 <= px_p < CANVAS_W and HUD_H <= py_p < CANVAS_H:
                pygame.draw.rect(surf, p.col, (px_p, py_p, p.size, p.size))

        # Top HUD dark backing strip (actual razor-sharp HUD text renders on 640x360 HD overlay!)
        pygame.draw.rect(surf, (10, 8, 14), (0, 0, CANVAS_W, HUD_H))
        pygame.draw.line(surf, C_STONE_MID, (0, HUD_H - 1), (CANVAS_W, HUD_H - 1), 1)
        if draw_lowres_hud:
            self._draw_hud_fallback(surf)

        if self.transition_flash > 0.0:
            fl_s = pygame.Surface((CANVAS_W, CANVAS_H), pygame.SRCALPHA)
            fl_s.fill((6, 14, 10, int(min(220, self.transition_flash * 480))))
            surf.blit(fl_s, (0, 0))

    def _draw_village_background(self, surf: pygame.Surface, cx: int, gy: int) -> None:
        for band_y, bh, col in ((HUD_H, 34, C_SKY_TOP), (HUD_H + 34, 42, C_SKY_MID), (HUD_H + 76, 62, C_SKY_HOR)):
            pygame.draw.rect(surf, col, (0, band_y, CANVAS_W, bh))
        moon_x = int(248 - cx * 0.05) % (CANVAS_W + 60)
        pygame.draw.circle(surf, C_MOON_HALO, (moon_x, 54), 22)
        pygame.draw.circle(surf, C_MOON, (moon_x, 54), 15)
        pygame.draw.circle(surf, (214, 198, 162), (moon_x - 4, 50), 4)
        pygame.draw.circle(surf, (214, 198, 162), (moon_x + 5, 58), 3)

        far_shift = int(cx * 0.14)
        for bx in range(-60, CANVAS_W + 120, 96):
            rx = bx - (far_shift % 96)
            pygame.draw.polygon(surf, C_CASTLE_FAR, [(rx - 20, 160), (rx + 28, 96), (rx + 78, 160)])
            pygame.draw.rect(surf, C_CASTLE_FAR, (rx + 18, 86, 18, 22))
            pygame.draw.polygon(surf, C_CASTLE_FAR, [(rx + 16, 86), (rx + 27, 70), (rx + 38, 86)])

        mid_shift = int(cx * 0.38)
        for vx in range(-80, CANVAS_W + 96, 80):
            rx = vx - (mid_shift % 80)
            house_y = 104
            pygame.draw.rect(surf, C_CASTLE_MID, (rx + 4, house_y, 42, 56))
            pygame.draw.polygon(surf, (24, 18, 40), [(rx, house_y), (rx + 25, house_y - 22), (rx + 50, house_y)])
            pygame.draw.rect(surf, (28, 22, 44), (rx + 35, house_y - 20, 7, 16))
            pygame.draw.line(surf, C_INK, (rx + 4, house_y + 18), (rx + 46, house_y + 18), 1)
            pygame.draw.line(surf, C_INK, (rx + 25, house_y), (rx + 25, 160), 1)
            win_glow = (212, 138, 52) if ((vx // 80) % 2 == 0) else (168, 96, 44)
            pygame.draw.rect(surf, win_glow, (rx + 10, house_y + 6, 8, 9))
            pygame.draw.rect(surf, win_glow, (rx + 31, house_y + 6, 8, 9))
            for fx in range(rx + 48, rx + 82, 6):
                pygame.draw.line(surf, (26, 22, 36), (fx, 134), (fx, 160), 1)
            pygame.draw.line(surf, (38, 34, 52), (rx + 46, 138), (rx + 84, 138), 1)
            lx_p = rx + 64
            pygame.draw.line(surf, (38, 36, 48), (lx_p, 114), (lx_p, 160), 2)
            pygame.draw.rect(surf, C_FIRE_2 if int(self.elapsed * 8 + vx) % 2 == 0 else C_GOLD, (lx_p - 2, 110, 5, 5))

        pygame.draw.rect(surf, C_STONE_DARK, (0, gy, CANVAS_W, CANVAS_H - gy))
        pygame.draw.line(surf, C_STONE_HI, (0, gy), (CANVAS_W, gy), 1)
        pygame.draw.line(surf, C_MOSS, (0, gy + 1), (CANVAS_W, gy + 1), 1)
        b_off = cx % 16
        for row in range(3):
            ry = gy + 2 + row * 6
            r_shift = (row % 2) * 8
            for bx in range(-16, CANVAS_W + 16, 16):
                px_b = bx - ((b_off + r_shift) % 16)
                pygame.draw.rect(surf, C_STONE_MID, (px_b + 1, ry + 1, 14, 4))
                pygame.draw.line(surf, C_INK, (px_b, ry), (px_b + 16, ry), 1)

    def _draw_sewer_background(self, surf: pygame.Surface, cx: int, gy: int) -> None:
        """Completely distinct underground Sunken Sewers backdrop: vaulted mossy brick arches, pipes & rushing water!"""
        pygame.draw.rect(surf, C_SEW_BG, (0, HUD_H, CANVAS_W, CANVAS_H - HUD_H))

        # Far parallax underground vaulted drainage tunnel arches (0.25x parallax)
        far_s = int(cx * 0.25)
        for ax in range(-64, CANVAS_W + 96, 64):
            rx = ax - (far_s % 64)
            pygame.draw.rect(surf, (16, 26, 24), (rx, HUD_H, 54, 134))
            pygame.draw.ellipse(surf, C_SEW_BG, (rx + 8, HUD_H + 34, 38, 96))
            pygame.draw.rect(surf, C_SEW_BG, (rx + 8, HUD_H + 82, 38, 60))
            # Iron grate bars deep inside the dark drainage arch
            for gb in range(rx + 14, rx + 42, 6):
                pygame.draw.line(surf, (24, 36, 32), (gb, HUD_H + 46), (gb, 160), 1)

        # Midground wet mossy brick piers, rusted pipes, dripping droplets & underground wall torches (0.50x parallax)
        mid_s = int(cx * 0.50)
        for mx in range(-80, CANVAS_W + 96, 80):
            rx = mx - (mid_s % 80)
            pygame.draw.rect(surf, C_SEW_ARCH, (rx, HUD_H, 16, 136))
            pygame.draw.line(surf, C_SEW_BRICK_HI, (rx + 15, HUD_H), (rx + 15, 160), 1)
            # Horizontal rusted cast-iron overhead sewer pipe
            pygame.draw.rect(surf, (38, 44, 42), (rx, HUD_H + 12, 80, 7))
            pygame.draw.line(surf, (66, 78, 72), (rx, HUD_H + 13), (rx + 80, HUD_H + 13), 1)
            pygame.draw.rect(surf, (26, 30, 28), (rx + 36, HUD_H + 10, 8, 11))
            # Animated dripping water droplet falling from pipe joint!
            drop_y = HUD_H + 22 + int((self.elapsed * 75.0 + mx) % 130)
            pygame.draw.rect(surf, C_SEW_WATER_HI, (rx + 39, drop_y, 2, 4))
            # Glowing moss strips & flickering iron sconce torch
            pygame.draw.rect(surf, C_MOSS, (rx + 2, HUD_H + 20, 12, 5))
            tx = rx + 8
            pygame.draw.rect(surf, C_STEEL_DK, (tx - 1, HUD_H + 54, 3, 8))
            fl = 2 + int(self.elapsed * 12.0 + mx) % 2
            pygame.draw.circle(surf, C_FIRE_2, (tx, HUD_H + 51), fl)
            pygame.draw.rect(surf, C_FIRE_1, (tx - 1, HUD_H + 50, 2, 2))

        # Deep rushing emerald-teal sewer canal water spanning the floor bottom
        pygame.draw.rect(surf, C_SEW_WATER_DK, (0, gy + 2, CANVAS_W, CANVAS_H - gy))
        wave_off = int(self.elapsed * 32.0)
        for wx in range(-16, CANVAS_W + 16, 14):
            rx = wx - ((cx + wave_off) % 14)
            pygame.draw.line(surf, C_SEW_WATER_MD, (rx, gy + 5), (rx + 9, gy + 5), 2)
            pygame.draw.line(surf, C_SEW_WATER_HI, (rx + 2, gy + 3), (rx + 7, gy + 3), 1)

        # Solid mossy brick floor segments BETWEEN the open water canal pits!
        solid_spans: list[tuple[float, float]] = []
        cur_x = 1040.0
        for wx0, wx1 in self.water_pits:
            solid_spans.append((cur_x, wx0))
            cur_x = wx1
        solid_spans.append((cur_x, STAGE_W + 64.0))

        for sx0, sx1 in solid_spans:
            rx0 = max(-16, int(sx0 - cx))
            rx1 = min(CANVAS_W + 16, int(sx1 - cx))
            if rx1 <= rx0:
                continue
            pygame.draw.rect(surf, C_SEW_BRICK_DK, (rx0, gy, rx1 - rx0, CANVAS_H - gy))
            pygame.draw.line(surf, C_SEW_BRICK_HI, (rx0, gy), (rx1, gy), 1)
            pygame.draw.line(surf, C_ACID_3, (rx0, gy + 1), (rx1, gy + 1), 1)
            # World-anchored brick grid (locked to world X so floor masonry NEVER rolls/slides with camera!)
            vis_wx0 = max(sx0, float(cx - 16))
            vis_wx1 = min(sx1, float(cx + CANVAS_W + 16))
            for row in range(3):
                ry = gy + 2 + row * 6
                stagger = 7 if (row % 2 == 1) else 0
                first_w = int(math.floor((vis_wx0 - stagger) / 14.0)) * 14 + stagger
                wbx = first_w
                while wbx < vis_wx1:
                    bx0 = max(rx0, wbx - cx + 1)
                    bx1 = min(rx1, wbx - cx + 13)
                    if bx1 > bx0:
                        pygame.draw.rect(surf, C_SEW_BRICK_MD, (bx0, ry + 1, bx1 - bx0, 4))
                    wbx += 14

    def _draw_crusader(self, surf: pygame.Surface, sx: int, sy: int) -> None:
        f = self.facing
        crouch_dy = 7 if self.crouching else 0
        stride = int(math.sin(self.walk_phase) * 3.0) if (abs(self.vx) > 4.0 and self.on_ground) else 0
        cape_wave = int(math.sin(self.elapsed * 9.0) * 2.0)

        cape_pts = [
            (sx - f * 3, sy - 20 + crouch_dy),
            (sx - f * (11 + abs(stride)), sy - 5 + cape_wave),
            (sx - f * (6 + abs(stride)), sy - 3 + crouch_dy // 2),
            (sx + f * 1, sy - 16 + crouch_dy),
        ]
        pygame.draw.polygon(surf, C_CRIMSON_DK, cape_pts)
        pygame.draw.lines(surf, C_CRIMSON, False, cape_pts[:3], 1)

        if self.crouching:
            pygame.draw.rect(surf, C_STEEL_DK, (sx - 5, sy - 6, 10, 6))
            pygame.draw.rect(surf, C_STEEL, (sx - 4, sy - 5, 4, 3))
        else:
            pygame.draw.rect(surf, C_STEEL_DK, (sx - 4 - stride, sy - 9, 4, 9))
            pygame.draw.rect(surf, C_STEEL, (sx - 3 - stride, sy - 8, 2, 5))
            pygame.draw.rect(surf, C_STEEL_DK, (sx + stride, sy - 9, 4, 9))
            pygame.draw.rect(surf, C_STEEL, (sx + 1 + stride, sy - 8, 2, 5))

        ty = sy - 19 + crouch_dy
        pygame.draw.rect(surf, C_INK, (sx - 6, ty - 1, 12, 12))
        pygame.draw.rect(surf, C_TABARD, (sx - 5, ty, 10, 10))
        pygame.draw.rect(surf, C_CRIMSON, (sx - 1 + f, ty + 2, 2, 6))
        pygame.draw.rect(surf, C_CRIMSON, (sx - 3 + f, ty + 4, 6, 2))
        pygame.draw.rect(surf, C_STEEL, (sx - 6, ty, 4, 4))
        pygame.draw.rect(surf, C_STEEL_HI, (sx + 2, ty, 4, 4))

        hy = sy - 28 + crouch_dy
        pygame.draw.rect(surf, C_INK, (sx - 5, hy - 1, 10, 10))
        pygame.draw.rect(surf, C_STEEL, (sx - 4, hy, 8, 8))
        pygame.draw.rect(surf, C_STEEL_HI, (sx - 3 + f, hy + 1, 5, 2))
        pygame.draw.line(surf, C_GOLD, (sx - 4, hy + 1), (sx + 3, hy + 1), 1)
        vx0 = sx + (0 if f > 0 else -4)
        pygame.draw.rect(surf, C_INK, (vx0, hy + 3, 4, 1))
        pygame.draw.rect(surf, C_INK, (vx0 + (2 if f > 0 else 1), hy + 3, 1, 4))

    def _draw_duelist(self, surf: pygame.Surface, sx: int, sy: int) -> None:
        """Hatless agile Rapier Duelist inspired by For Honor's Peacekeeper / Virtuosa (NO HAT!)."""
        f = self.facing
        crouch_dy = 7 if self.crouching else 0
        stride = int(math.sin(self.walk_phase) * 4.0) if (abs(self.vx) > 4.0 and self.on_ground) else 0
        wave = int(math.sin(self.elapsed * 12.0) * 2.0)

        # Sleek billowing asymmetrical teal-slate shoulder cloak
        cloak = [
            (sx - f * 2, sy - 19 + crouch_dy),
            (sx - f * (12 + abs(stride)), sy - 7 + wave),
            (sx - f * (6 + abs(stride)), sy - 4 + crouch_dy // 2),
            (sx + f * 1, sy - 14 + crouch_dy),
        ]
        pygame.draw.polygon(surf, C_DUEL_CLOAK_DK, cloak)
        pygame.draw.lines(surf, C_DUEL_CLOAK, False, cloak[:3], 1)

        # Agile tall fencing boots
        if self.crouching:
            pygame.draw.rect(surf, C_DUEL_LEATHER, (sx - 5, sy - 6, 10, 6))
        else:
            pygame.draw.rect(surf, C_DUEL_LEATHER, (sx - 4 - stride, sy - 10, 3, 10))
            pygame.draw.rect(surf, C_DUEL_LEATHER, (sx + 1 + stride, sy - 10, 3, 10))
            pygame.draw.rect(surf, C_STEEL_DK, (sx - 4 - stride, sy - 5, 3, 2))
            pygame.draw.rect(surf, C_STEEL_DK, (sx + 1 + stride, sy - 5, 3, 2))

        # Fitted crimson & dark leather duelist cuirass + gold waist belt
        ty = sy - 19 + crouch_dy
        pygame.draw.rect(surf, C_INK, (sx - 5, ty - 1, 10, 11))
        pygame.draw.rect(surf, C_DUEL_LEATHER, (sx - 4, ty, 8, 9))
        pygame.draw.rect(surf, C_CRIMSON, (sx - 3, ty + 1, 6, 5))
        pygame.draw.line(surf, C_GOLD, (sx - 4, ty + 7), (sx + 3, ty + 7), 1)
        pygame.draw.rect(surf, C_DUEL_CLOAK, (sx - 5, ty, 3, 4))

        # Hatless head + flowing windswept ponytail hair!
        hy = sy - 27 + crouch_dy
        pygame.draw.rect(surf, C_INK, (sx - 4, hy - 1, 8, 9))
        pygame.draw.rect(surf, C_DUEL_SKIN, (sx - 3, hy + 1, 6, 6))
        # Flowing dark auburn hair crown & windswept ponytail trailing behind (NO hat!)
        pygame.draw.rect(surf, C_DUEL_HAIR, (sx - 4, hy - 1, 8, 3))
        pygame.draw.rect(surf, C_DUEL_HAIR, (sx - f * 4 - 1, hy + 1, 3, 5))
        pony = [
            (sx - f * 4, hy + 1),
            (sx - f * (10 + abs(stride) // 2), hy + 3 + wave),
            (sx - f * (8 + abs(stride) // 2), hy + 7 + wave),
            (sx - f * 3, hy + 4),
        ]
        pygame.draw.polygon(surf, C_DUEL_HAIR, pony)
        # Sharp focused eye facing forward
        pygame.draw.rect(surf, C_INK, (sx + f * 1, hy + 3, 2, 1))

        # Idle silver Rapier held en-garde when not mid-thrust
        if self.whip_timer <= 0.0:
            wy = sy - (10 if self.crouching else 16)
            pygame.draw.circle(surf, C_GOLD, (sx + f * 5, wy), 2)
            pygame.draw.line(surf, C_STEEL_HI, (sx + f * 6, wy), (sx + f * 18, wy - 3), 1)

    def _draw_rapier_thrust(self, surf: pygame.Surface, sx: int, sy: int) -> None:
        if self.whip_timer <= 0.0:
            return
        prog = 1.0 - (self.whip_timer / self.whip_dur)
        f = self.facing
        wy = sy - (10 if self.crouching else 16)
        reach = self.reach_t2 if self.whip_tier >= 2 else self.reach_t1
        ext = min(1.0, prog * 3.5) if prog < 0.72 else max(0.2, 1.0 - (prog - 0.72) * 3.0)
        length = int(reach * ext)
        x0 = sx + f * 5
        x1 = x0 + f * length
        # Basket hilt + gleaming razor-thin silver thrust blade + speed afterimage streaks!
        pygame.draw.circle(surf, C_GOLD, (x0, wy), 2)
        blade_col = C_HOLY_1 if self.whip_tier >= 2 else C_STEEL_HI
        pygame.draw.line(surf, C_STEEL_DK, (x0, wy + 1), (x1, wy + 1), 1)
        pygame.draw.line(surf, blade_col, (x0, wy), (x1, wy), 2)
        if prog < 0.65:
            pygame.draw.line(surf, C_HOLY_2 if self.whip_tier >= 2 else C_FIRE_1, (x0 + f * 8, wy - 3), (x1 + f * 3, wy), 1)
            pygame.draw.line(surf, C_HOLY_2 if self.whip_tier >= 2 else C_FIRE_1, (x0 + f * 10, wy + 3), (x1 + f * 2, wy), 1)

    def _draw_whip(self, surf: pygame.Surface, sx: int, sy: int) -> None:
        if self.whip_timer <= 0.0:
            return
        prog = 1.0 - (self.whip_timer / self.whip_dur)
        f = self.facing
        wy = sy - (10 if self.crouching else 17)
        chain_col = C_GOLD if self.whip_tier >= 2 else C_STEEL_HI
        if prog < 0.28:
            pygame.draw.line(surf, C_STEEL_DK, (sx - f * 4, wy), (sx - f * 14, wy - 7), 2)
            pygame.draw.line(surf, chain_col, (sx - f * 14, wy - 7), (sx - f * 18, wy + 5), 1)
        else:
            reach = self.reach_t2 if self.whip_tier >= 2 else self.reach_t1
            ext = 1.0 if prog < 0.78 else max(0.25, 1.0 - (prog - 0.78) * 3.2)
            x0, x1 = sx + f * 5, sx + f * (5 + int(reach * ext))
            pygame.draw.line(surf, C_INK, (x0, wy), (x1, wy), 3)
            for lx in range(x0, x1, 5 * f):
                pygame.draw.rect(surf, chain_col, (lx - 1, wy - 1, 3, 2))
                pygame.draw.rect(surf, C_STEEL_DK, (lx + f * 2, wy, 2, 1))
            if self.whip_tier >= 2:
                pygame.draw.circle(surf, C_GOLD, (x1, wy), 3)
                pygame.draw.circle(surf, C_FIRE_1, (x1, wy), 1)

    def _draw_enemy(self, surf: pygame.Surface, ex: int, ey: int, en: Enemy) -> None:
        flash = en.hit_flash > 0.0
        f = en.facing
        bob = int(math.sin(self.elapsed * 7.0 + ex) * 2.0)

        if en.kind == "ZOMBIE":
            col_body = C_FIRE_1 if flash else (76, 108, 72)
            col_coat = C_STEEL_HI if flash else (54, 62, 74)
            pygame.draw.rect(surf, C_INK, (ex - 6, ey - 25, 12, 25))
            pygame.draw.rect(surf, col_coat, (ex - 5, ey - 17, 10, 17))
            pygame.draw.rect(surf, col_body, (ex - 4, ey - 24, 8, 7))
            pygame.draw.rect(surf, col_body, (ex + (3 if f > 0 else -9), ey - 16 + bob // 2, 6, 3))
            pygame.draw.rect(surf, C_CRIMSON, (ex + f * 1, ey - 22, 2, 1))
        elif en.kind == "SKELETON":
            bone = C_FIRE_1 if flash else (234, 228, 212)
            pygame.draw.rect(surf, C_INK, (ex - 6, ey - 25, 12, 25))
            pygame.draw.rect(surf, bone, (ex - 4, ey - 24, 8, 7))
            pygame.draw.rect(surf, C_INK, (ex + f * 1 - 1, ey - 22, 2, 2))
            pygame.draw.rect(surf, bone, (ex - 3, ey - 16, 6, 9))
            pygame.draw.line(surf, C_INK, (ex - 3, ey - 13), (ex + 3, ey - 13), 1)
            pygame.draw.line(surf, C_INK, (ex - 3, ey - 10), (ex + 3, ey - 10), 1)
            pygame.draw.rect(surf, bone, (ex - 4, ey - 7, 3, 7))
            pygame.draw.rect(surf, bone, (ex + 1, ey - 7, 3, 7))
        elif en.kind == "BAT":
            wing = 4 if int(self.elapsed * 14.0) % 2 == 0 else -3
            col = C_FIRE_1 if flash else (122, 32, 58)
            pygame.draw.polygon(surf, col, [(ex, ey - 5), (ex - 9, ey - 6 + wing), (ex - 5, ey - 2)])
            pygame.draw.polygon(surf, col, [(ex, ey - 5), (ex + 9, ey - 6 + wing), (ex + 5, ey - 2)])
            pygame.draw.circle(surf, C_INK, (ex, ey - 5), 3)
            pygame.draw.rect(surf, C_CRIMSON, (ex - 1, ey - 6, 1, 1))
            pygame.draw.rect(surf, C_CRIMSON, (ex + 1, ey - 6, 1, 1))
        elif en.kind == "WOLF":
            telegraphing = (en.y >= GROUND_Y and en.ai_timer < 0.0)
            fur = C_FIRE_1 if flash else ((92, 54, 64) if telegraphing else (62, 56, 72))
            fur_hi = C_STEEL_HI if flash else (98, 92, 112)
            c_dy = 2 if telegraphing else 0
            pygame.draw.rect(surf, C_INK, (ex - 10, ey - 13 + c_dy, 20, 10 - c_dy))
            pygame.draw.rect(surf, fur, (ex - 9, ey - 12 + c_dy, 18, 7 - c_dy // 2))
            pygame.draw.rect(surf, fur_hi, (ex + f * 5 - 3, ey - 15 + c_dy, 7, 6))
            eye_col = C_CRIMSON if (telegraphing and int(self.elapsed * 18) % 2 == 0) else C_GOLD
            pygame.draw.rect(surf, eye_col, (ex + f * 7, ey - 14 + c_dy, 2, 2 if telegraphing else 1))
            pygame.draw.rect(surf, fur, (ex - 8, ey - 5, 3, 5))
            pygame.draw.rect(surf, fur, (ex + 5, ey - 5, 3, 5))
        elif en.kind == "MERMAN":
            # Classic Castlevania 1 emerald-scaled Merman with dorsal fin & glowing red eyes!
            scale = C_FIRE_1 if flash else (46, 152, 92)
            fin = C_STEEL_HI if flash else (126, 224, 134)
            pygame.draw.rect(surf, C_INK, (ex - 6, ey - 24, 12, 24))
            pygame.draw.polygon(surf, fin, [(ex - f * 5, ey - 22), (ex - f * 10, ey - 16), (ex - f * 5, ey - 10)])
            pygame.draw.rect(surf, scale, (ex - 5, ey - 17, 10, 11))
            pygame.draw.rect(surf, fin, (ex - 3, ey - 16, 6, 8))
            pygame.draw.rect(surf, scale, (ex - 4, ey - 24, 9, 7))
            pygame.draw.rect(surf, C_CRIMSON, (ex + f * 2, ey - 22, 2, 2))
            pygame.draw.rect(surf, scale, (ex - 4, ey - 6, 3, 6))
            pygame.draw.rect(surf, scale, (ex + 1, ey - 6, 3, 6))
        elif en.kind == "RAT":
            fur = C_FIRE_1 if flash else (104, 88, 82)
            pygame.draw.rect(surf, C_INK, (ex - 7, ey - 8, 14, 8))
            pygame.draw.rect(surf, fur, (ex - 6, ey - 7, 11, 5))
            pygame.draw.line(surf, (176, 124, 126), (ex - f * 6, ey - 4), (ex - f * 12, ey - 6 + bob // 2), 1)
            pygame.draw.rect(surf, C_CRIMSON, (ex + f * 4, ey - 6, 2, 1))
        elif en.kind == "GHOST":
            # Translucent spectral sewer phantom!
            gs = pygame.Surface((20, 24), pygame.SRCALPHA)
            g_col = (255, 250, 220, 215) if flash else (154, 224, 232, 155)
            pygame.draw.circle(gs, g_col, (10, 8), 6)
            pygame.draw.polygon(gs, g_col, [(4, 8), (16, 8), (17, 21), (13, 18), (10, 22), (7, 18), (3, 21)])
            pygame.draw.rect(gs, (18, 28, 38, 230), (10 + f * 2 - 2, 6, 2, 2))
            pygame.draw.rect(gs, (18, 28, 38, 230), (10 + f * 2 + 1, 6, 2, 2))
            surf.blit(gs, (ex - 10, ey - 22))

    def _draw_golem(self, surf: pygame.Surface, gx: int, gy: int, g: StoneGolemBoss) -> None:
        flash = g.hit_flash > 0.0
        stomp = int(abs(math.sin(g.step_phase)) * 3.0) if g.state == "ADVANCE" else 0
        body_c = C_FIRE_1 if flash else C_STONE_MID
        hi_c = C_STEEL_HI if flash else C_STONE_HI
        dk_c = C_GOLD if flash else C_STONE_DARK
        pygame.draw.rect(surf, C_INK, (gx - 22, gy - 22, 17, 22))
        pygame.draw.rect(surf, dk_c, (gx - 20, gy - 20, 13, 20))
        pygame.draw.rect(surf, C_INK, (gx + 5, gy - 22 + stomp, 17, 22 - stomp))
        pygame.draw.rect(surf, dk_c, (gx + 7, gy - 20 + stomp, 13, 20 - stomp))
        pygame.draw.rect(surf, C_INK, (gx - 25, gy - 62, 50, 42))
        pygame.draw.rect(surf, body_c, (gx - 23, gy - 60, 46, 38))
        pygame.draw.rect(surf, hi_c, (gx - 23, gy - 60, 46, 5))
        pygame.draw.rect(surf, C_MOSS, (gx - 22, gy - 61, 14, 4))
        pygame.draw.rect(surf, C_MOSS, (gx + 9, gy - 61, 13, 4))
        glow = C_FIRE_1 if (g.state == "WINDUP_QUAKE" and int(self.elapsed * 18) % 2 == 0) else C_CRIMSON
        pygame.draw.polygon(surf, C_INK, [(gx, gy - 50), (gx + 8, gy - 41), (gx, gy - 32), (gx - 8, gy - 41)])
        pygame.draw.polygon(surf, glow, [(gx, gy - 48), (gx + 6, gy - 41), (gx, gy - 34), (gx - 6, gy - 41)])
        pygame.draw.rect(surf, C_INK, (gx - 13, gy - 76, 26, 16))
        pygame.draw.rect(surf, body_c, (gx - 11, gy - 74, 22, 14))
        pygame.draw.rect(surf, C_CRIMSON, (gx - 7, gy - 68, 4, 3))
        pygame.draw.rect(surf, C_CRIMSON, (gx + 3, gy - 68, 4, 3))
        lift_px = int(g.arm_lift * 28.0)
        for side in (-1, 1):
            ax, ay = gx + side * 27, gy - 44 - lift_px
            pygame.draw.rect(surf, C_INK, (ax - 8, ay - 8, 16, 22))
            pygame.draw.rect(surf, dk_c, (ax - 6, ay - 6, 12, 18))
            pygame.draw.rect(surf, hi_c, (ax - 6, ay - 6, 12, 3))

    def _draw_gator(self, surf: pygame.Surface, gx: int, gy: int, gt: SewerGatorBoss) -> None:
        """Giant Mutated Acid-Spitting Sewer Gator Boss!"""
        flash = gt.hit_flash > 0.0
        f = gt.facing
        sc_dk = C_ACID_1 if flash else (24, 72, 42)
        sc_md = C_STEEL_HI if flash else (44, 124, 62)
        sc_hi = C_FIRE_1 if flash else (106, 198, 84)
        belly = (162, 188, 118)

        # Massive armored thrashing tail behind body
        tail_y = gy - 14 - int(gt.tail_lift * 22.0)
        tail_pts = [(gx - f * 18, gy - 12), (gx - f * 52, tail_y - 4), (gx - f * 48, tail_y + 7), (gx - f * 18, gy - 3)]
        pygame.draw.polygon(surf, C_INK, tail_pts)
        pygame.draw.polygon(surf, sc_dk, [(gx - f * 18, gy - 11), (gx - f * 49, tail_y - 2), (gx - f * 46, tail_y + 5), (gx - f * 18, gy - 4)])

        # Heavy muscular mutant torso + jagged glowing mutated dorsal spines!
        pygame.draw.rect(surf, C_INK, (gx - 28, gy - 30, 56, 24))
        pygame.draw.rect(surf, sc_md, (gx - 26, gy - 28, 52, 18))
        pygame.draw.rect(surf, belly, (gx - 24, gy - 12, 48, 5))
        for sp_x in range(-22, 22, 9):
            pygame.draw.polygon(surf, C_ACID_2 if gt.state == "WINDUP_ACID" else sc_hi,
                                [(gx + sp_x - 3, gy - 28), (gx + sp_x, gy - 36), (gx + sp_x + 3, gy - 28)])

        # Clawed squat legs
        pygame.draw.rect(surf, sc_dk, (gx - 22, gy - 9, 10, 9))
        pygame.draw.rect(surf, sc_dk, (gx + 12, gy - 9, 10, 9))

        # Huge Snapping Mutated Jaws + Glowing Toxic Acid Throat + Yellow Eyes!
        jaw_px = int(gt.jaw_open * 10.0)
        hx = gx + f * 22
        # Lower jaw
        pygame.draw.rect(surf, C_INK, (hx + (0 if f > 0 else -24), gy - 16, 24, 8))
        pygame.draw.rect(surf, sc_dk, (hx + (1 if f > 0 else -23), gy - 15, 22, 6))
        # Upper snout tilting open
        uy = gy - 27 - jaw_px
        pygame.draw.rect(surf, C_INK, (hx + (0 if f > 0 else -26), uy, 26, 11))
        pygame.draw.rect(surf, sc_md, (hx + (1 if f > 0 else -25), uy + 1, 24, 9))
        # Glowing acid throat when jaws open!
        if jaw_px > 2:
            pygame.draw.rect(surf, C_ACID_1 if gt.state == "WINDUP_ACID" else C_CRIMSON,
                             (hx + (2 if f > 0 else -20), uy + 10, 18, jaw_px + 2))
            # Jagged white fangs
            for ti in range(4):
                tx = hx + (f * (5 + ti * 5))
                pygame.draw.rect(surf, C_TABARD, (tx, uy + 10, 2, 3))
        # Glowing mutant yellow eye
        pygame.draw.rect(surf, C_ACID_1, (hx + f * 5, uy + 3, 4, 3))
        pygame.draw.rect(surf, C_INK, (hx + f * 7, uy + 3, 1, 3))

    def _draw_pickup(self, surf: pygame.Surface, x: int, y: int, kind: str) -> None:
        if kind in ("HEART", "BIG_HEART"):
            sz = 4 if kind == "BIG_HEART" else 3
            col = C_CRIMSON if kind == "BIG_HEART" else (228, 72, 92)
            pygame.draw.circle(surf, col, (x - sz // 2, y - 6), sz // 2 + 1)
            pygame.draw.circle(surf, col, (x + sz // 2, y - 6), sz // 2 + 1)
            pygame.draw.polygon(surf, col, [(x - sz, y - 5), (x + sz, y - 5), (x, y - 1)])
        elif kind == "WHIP_UP":
            pygame.draw.rect(surf, C_GOLD, (x - 4, y - 10, 8, 8))
            pygame.draw.rect(surf, C_CRIMSON, (x - 2, y - 8, 4, 4))
        elif kind == "MEAT":
            pygame.draw.ellipse(surf, (168, 92, 42), (x - 6, y - 9, 12, 8))
            pygame.draw.rect(surf, C_TABARD, (x + 4, y - 6, 4, 2))
        elif kind == "ORB":
            r = 7 + int(math.sin(self.elapsed * 9.0) * 1.5)
            pygame.draw.circle(surf, C_ACID_2 if self.route == "sewers" else C_CRIMSON, (x, y - 8), r)
            pygame.draw.circle(surf, C_FIRE_1, (x - 2, y - 10), max(2, r - 4))
        else:
            pygame.draw.rect(surf, C_INK, (x - 6, y - 12, 12, 12))
            pygame.draw.rect(surf, C_GOLD, (x - 6, y - 12, 12, 12), 1)
            self._draw_sub_icon(surf, x, y - 6, kind)

    def _draw_sub_icon(self, surf: pygame.Surface, cx_i: int, cy_i: int, kind: str, scale: int = 1) -> None:
        s = scale
        if kind == "KNIFE":
            pygame.draw.line(surf, C_STEEL_HI, (cx_i - 4 * s, cy_i), (cx_i + 4 * s, cy_i), 2 * s)
            pygame.draw.line(surf, C_GOLD, (cx_i - 2 * s, cy_i - 2 * s), (cx_i - 2 * s, cy_i + 2 * s), s)
        elif kind == "AXE":
            pygame.draw.line(surf, C_GOLD_DK, (cx_i - 3 * s, cy_i + 4 * s), (cx_i + 2 * s, cy_i - 4 * s), s)
            pygame.draw.polygon(surf, C_STEEL_HI, [(cx_i - s, cy_i - 4 * s), (cx_i + 4 * s, cy_i - 2 * s), (cx_i + 2 * s, cy_i + 2 * s)])
        elif kind == "CROSS":
            pygame.draw.line(surf, C_GOLD, (cx_i, cy_i - 4 * s), (cx_i, cy_i + 4 * s), 2 * s)
            pygame.draw.line(surf, C_GOLD, (cx_i - 4 * s, cy_i - s), (cx_i + 4 * s, cy_i - s), 2 * s)
        else:
            pygame.draw.rect(surf, C_HOLY_2, (cx_i - 3 * s, cy_i - 2 * s, 6 * s, 6 * s))
            pygame.draw.rect(surf, C_HOLY_1, (cx_i - s, cy_i - 4 * s, 2 * s, 2 * s))

    def _draw_sub_proj(self, surf: pygame.Surface, x: int, y: int, sp: SubProjectile) -> None:
        if sp.kind == "KNIFE":
            pygame.draw.line(surf, C_STEEL_HI, (x - 5, y), (x + 5, y), 2)
            pygame.draw.rect(surf, C_GOLD, (x - sp.facing * 3, y - 2, 2, 4))
        elif sp.kind == "AXE":
            ang = sp.age * 16.0 * sp.facing
            dx, dy = int(math.cos(ang) * 5), int(math.sin(ang) * 5)
            pygame.draw.line(surf, C_GOLD_DK, (x - dx, y - dy), (x + dx, y + dy), 2)
            pygame.draw.circle(surf, C_STEEL_HI, (x + dx, y + dy), 3)
        elif sp.kind == "CROSS":
            col = C_GOLD if int(sp.age * 16.0) % 2 == 0 else C_FIRE_1
            pygame.draw.line(surf, col, (x - 5, y), (x + 5, y), 2)
            pygame.draw.line(surf, col, (x, y - 5), (x, y + 5), 2)
        elif sp.kind == "HOLY WATER":
            if not sp.is_flame:
                pygame.draw.circle(surf, C_HOLY_2, (x, y), 3)
                pygame.draw.rect(surf, C_HOLY_1, (x - 1, y - 4, 2, 2))
            else:
                fh = 16 + int(math.sin(sp.age * 28.0) * 5.0)
                pygame.draw.polygon(surf, C_HOLY_3, [(x - 10, y), (x, y - fh), (x + 10, y)])
                pygame.draw.polygon(surf, C_HOLY_2, [(x - 7, y), (x, y - fh + 4), (x + 7, y)])
                pygame.draw.polygon(surf, C_HOLY_1, [(x - 3, y), (x, y - fh + 9), (x + 3, y)])

    def _draw_enemy_proj(self, surf: pygame.Surface, x: int, y: int, ep: EnemyProjectile) -> None:
        if ep.kind == "BONE":
            ang = ep.age * 14.0
            dx, dy = int(math.cos(ang) * 4), int(math.sin(ang) * 4)
            pygame.draw.line(surf, C_TABARD, (x - dx, y - dy), (x + dx, y + dy), 2)
        elif ep.kind == "BOULDER":
            pygame.draw.circle(surf, C_INK, (x, y), 7)
            pygame.draw.circle(surf, C_STONE_MID, (x, y), 6)
            pygame.draw.circle(surf, C_STONE_HI, (x - 2, y - 2), 2)
        elif ep.kind == "FIREBALL":
            pygame.draw.circle(surf, C_FIRE_3, (x, y), 4)
            pygame.draw.circle(surf, C_FIRE_1, (x, y), 2)
        elif ep.kind == "ACID":
            pygame.draw.circle(surf, C_ACID_3, (x, y), 5)
            pygame.draw.circle(surf, C_ACID_2, (x, y), 4)
            pygame.draw.circle(surf, C_ACID_1, (x - 1, y - 1), 2)
        elif ep.kind == "ACID_POOL":
            bub = 2 if int(ep.age * 10) % 2 == 0 else 0
            pygame.draw.rect(surf, C_ACID_3, (x - 10, int(GROUND_Y) - 3, 20, 4))
            pygame.draw.rect(surf, C_ACID_2, (x - 8, int(GROUND_Y) - 4, 16, 2))
            pygame.draw.circle(surf, C_ACID_1, (x - 3, int(GROUND_Y) - 4 - bub), 2)
            pygame.draw.circle(surf, C_ACID_1, (x + 4, int(GROUND_Y) - 3 - (2 - bub)), 1)
        elif ep.kind == "SHOCKWAVE":
            pygame.draw.polygon(surf, C_FIRE_3, [(x - 8, int(GROUND_Y)), (x, int(GROUND_Y) - 16), (x + 8, int(GROUND_Y))])
            pygame.draw.polygon(surf, C_FIRE_1, [(x - 4, int(GROUND_Y)), (x, int(GROUND_Y) - 11), (x + 4, int(GROUND_Y))])
        elif ep.kind == "SEWER_WAVE":
            pygame.draw.polygon(surf, C_SEW_WATER_MD, [(x - 10, int(GROUND_Y)), (x - 3, int(GROUND_Y) - 22), (x + 7, int(GROUND_Y) - 16), (x + 10, int(GROUND_Y))])
            pygame.draw.polygon(surf, C_ACID_1, [(x - 4, int(GROUND_Y) - 18), (x, int(GROUND_Y) - 23), (x + 5, int(GROUND_Y) - 16)])
        elif ep.kind == "RUBBLE":
            if ep.age <= 0.42:
                pygame.draw.line(surf, C_GOLD, (x, HUD_H + 2), (x, HUD_H + 14), 1)
                pygame.draw.circle(surf, C_STONE_HI, (x, HUD_H + 6), 3)
            else:
                pygame.draw.polygon(surf, C_STONE_MID, [(x - 5, y - 4), (x + 5, y - 4), (x, y + 6)])
                pygame.draw.line(surf, C_STONE_HI, (x - 4, y - 4), (x + 4, y - 4), 1)

    def _draw_hud_fallback(self, surf: pygame.Surface) -> None:
        """Minimal low-res bar fallback (used only if rendered off-screen without the 640x360 HD overlay)."""
        boss = self.active_boss()
        for i in range(self.max_hp):
            pygame.draw.rect(surf, C_CRIMSON if i < self.hp else (40, 20, 24), (44 + i * 5, 4, 4, 6))
        g_pips = int(math.ceil((boss.hp / max(boss.max_hp, 1)) * 16))
        for i in range(16):
            b_col = (C_ACID_2 if self.route == "sewers" else C_GOLD) if (boss.awake and i < g_pips) else (34, 30, 42)
            pygame.draw.rect(surf, b_col, (44 + i * 5, 14, 4, 6))


def draw_castlevania_hud_hd(surf: pygame.Surface, game: CastlevaniaGame, hd_fonts: dict) -> None:
    """Refreshed, crystal-clear 640x360 HD Castlevania HUD overlay (ZERO blurry 8px text, ZERO typos!)."""
    surf.fill((0, 0, 0, 0))
    w, h = surf.get_size()
    hud_h = HUD_H * 2  # Exactly 52px matching the 26px low-res HUD strip!
    f_lg, f_md, f_sm = hd_fonts["lg"], hd_fonts["md"], hd_fonts["sm"]

    white = (242, 238, 228)
    dim = (174, 178, 186)
    gold = (244, 206, 92)
    red = (224, 52, 52)
    green = (118, 236, 96)
    cyan = (116, 218, 248)
    shadow = (8, 6, 12)

    def txt(font, text: str, x: int, y: int, col):
        surf.blit(font.render(text, False, shadow), (x + 1, y + 1))
        surf.blit(font.render(text, False, col), (x, y))

    # Crisp Gothic HUD Frame
    pygame.draw.rect(surf, (12, 10, 18, 248), (0, 0, w, hud_h))
    pygame.draw.line(surf, (112, 108, 126), (0, hud_h - 1), (w, hud_h - 1), 2)

    # Left Block: Hero HP & Boss HP bars (clear readable labels!)
    hero_lbl = "DUELIST" if game.hero_id == "duelist" else "KNIGHT"
    boss = game.active_boss()
    boss_lbl = "GATOR" if game.route == "sewers" else "GOLEM"

    txt(f_md, hero_lbl, 14, 8, white)
    txt(f_md, boss_lbl, 14, 28, (green if game.route == "sewers" else gold) if boss.awake else dim)

    bar_x0 = 86
    for i in range(game.max_hp):
        col_hp = red if i < game.hp else (46, 22, 28)
        pygame.draw.rect(surf, col_hp, (bar_x0 + i * 10, 9, 8, 12))
    g_pips = int(math.ceil((boss.hp / max(boss.max_hp, 1)) * 16))
    for i in range(16):
        b_col = (green if game.route == "sewers" else gold) if (boss.awake and i < g_pips) else (36, 32, 46)
        pygame.draw.rect(surf, b_col, (bar_x0 + i * 10, 29, 8, 12))

    # Center Block: Score, Stage Timer, Weapon & Route Tag
    txt(f_md, f"SCORE  {game.score:06d}", 270, 8, white)
    if game.godmode:
        wep_lbl, wep_col = "GODMODE", cyan
    elif game.hero_id == "duelist":
        wep_lbl, wep_col = ("SILVER ESTOC" if game.whip_tier >= 2 else "RAPIER"), cyan
    else:
        wep_lbl, wep_col = ("MORNING STAR" if game.whip_tier >= 2 else "CHAIN WHIP"), gold
    txt(f_sm, f"TIME {int(game.stage_time):03d}   |   {wep_lbl}", 270, 29, wep_col)

    # Right Block: Framed Sub-Weapon Box + Full Unclipped Name + Hearts Count
    sub_box = pygame.Rect(466, 7, 38, 36)
    pygame.draw.rect(surf, (22, 16, 28), sub_box)
    pygame.draw.rect(surf, red, sub_box, 2)
    game._draw_sub_icon(surf, sub_box.centerx, sub_box.centery, game.sub_weapon, scale=2)

    # Crimson heart icon + crisp counter + full sub-weapon name (NEVER truncated!)
    pygame.draw.circle(surf, red, (520, 16), 5)
    pygame.draw.circle(surf, red, (527, 16), 5)
    pygame.draw.polygon(surf, red, [(515, 18), (532, 18), (523, 26)])
    txt(f_md, f"x{game.hearts:02d}", 538, 11, white)
    txt(f_sm, game.sub_weapon, 514, 31, gold)

    # Crisp Fading Stage / Pickup Banner (drawn at HD resolution!)
    if game.banner_t > 0.0 and game.state == "playing":
        bw = f_md.size(game.banner_msg)[0] + 24
        bx = (w - bw) // 2
        pygame.draw.rect(surf, (14, 10, 22, 225), (bx, hud_h + 10, bw, 24))
        pygame.draw.rect(surf, gold, (bx, hud_h + 10, bw, 24), 1)
        txt(f_md, game.banner_msg, bx + 12, hud_h + 15, gold)

    # Stage Clear / Game Over HD Overlay
    if game.state != "playing":
        veil = pygame.Surface((w, h - hud_h), pygame.SRCALPHA)
        veil.fill((12, 8, 22, 185) if game.state == "cleared" else (28, 6, 10, 195))
        surf.blit(veil, (0, hud_h))
        if game.state == "cleared":
            title = "SEWERS CLEARED // GATOR SLAIN" if game.route == "sewers" else "STAGE CLEAR // BLOODKEEP"
            tcol = green if game.route == "sewers" else gold
        else:
            title = "YOU HAVE FALLEN"
            tcol = red
        txt(f_lg, title, (w - f_lg.size(title)[0]) // 2, 132, tcol)
        sc = f"SCORE: {game.score:06d}    |    HEARTS: {game.hearts:02d}"
        txt(f_md, sc, (w - f_md.size(sc)[0]) // 2, 174, white)
        pr = "[R] PLAY AGAIN    |    [ESC] RETURN TO BEDROOM"
        txt(f_md, pr, (w - f_md.size(pr)[0]) // 2, 212, cyan)


def _upload_canvas_to_fbo(canvas: pygame.Surface, post: PostProcessor, tobytes) -> None:
    """Upload the crisp 320x180 pixel-art Pygame canvas directly into PostProcessor's LowResFBO texture."""
    post.fbo.ensure_size(CANVAS_W, CANVAS_H, smooth=False)
    raw = tobytes(canvas, "RGBA", True)
    glBindTexture(GL_TEXTURE_2D, post.fbo.color_tex)
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, CANVAS_W, CANVAS_H, GL_RGBA, GL_UNSIGNED_BYTE, raw)
    glBindTexture(GL_TEXTURE_2D, 0)


def run_castlevania(
    display: DisplayManager,
    post: PostProcessor,
    settings: AppSettings,
    audio: SoundBank,
    hero_id: str = "knight",
) -> str:
    """Run Tape 04: Bloodkeep (2D Castlevania — Overworld + Sunken Sewers + Knight & Rapier Duelist!)."""
    settings.apply_game_default_filter(3)  # Signature Retro CRT filter!
    hero_title = "RAPIER DUELIST" if hero_id == "duelist" else "CRUSADER KNIGHT"
    pygame.display.set_caption("TAPE 04: BLOODKEEP")
    pygame.event.set_grab(False)
    pygame.mouse.set_visible(True)

    game = CastlevaniaGame(hero_id=hero_id)
    canvas = pygame.Surface((CANVAS_W, CANVAS_H), pygame.SRCALPHA)
    tobytes = getattr(pygame.image, "tobytes", pygame.image.tostring)
    hd_fonts = {
        "lg": pygame.font.SysFont("consolas", 24, bold=True),
        "md": pygame.font.SysFont("consolas", 14, bold=True),
        "sm": pygame.font.SysFont("consolas", 12, bold=True),
    }

    # Knight plays "Bloody Tears"; Rapier Duelist plays "Vampire Killer"!
    bgm_key = game.bgm_track_key()
    audio.stop_all()
    audio.start_loop(bgm_key, volume=0.92, muted=settings.muted)

    pause_menu = PauseMenu(
        "TAPE 04: BLOODKEEP",
        [
            ("A / D  or  ARROWS", "Move Left / Right"),
            ("SPACE", "Jump / Jump Off Stairs"),
            ("W / UP", "Climb Stairs (+ J: Sub-Weapon)"),
            ("S / DOWN", "Descend Stairs / Crouch"),
            ("J / Z / LMB", "Rapier Thrust" if hero_id == "duelist" else "Metal Chain Whip"),
            ("K / X / RMB", "Use Sub-Weapon (1 Heart)"),
            ("Q", "Swap Sub-Weapon"),
            ("F11 / M", "Fullscreen / Mute"),
            ("ESC", "Pause Menu"),
        ],
        debug_label="[N] GODMODE:",
        dev_controls=[
            ("V", "Cycle Filter"),
            ("N / F3", "Toggle Godmode"),
            ("G", "Warp to Boss (Godmode)"),
        ],
    )

    clock = pygame.time.Clock()
    glitch_burst = 0.42
    outcome = "launcher"
    running = True

    try:
        while running:
            dt = min(clock.tick(60) / 1000.0, 0.05)

            if pause_menu.active:
                for event in pygame.event.get():
                    act = pause_menu.handle_event(event, display, settings, audio, (post.overlay.w, post.overlay.h))
                    if act == "resume":
                        pause_menu.close(grab_mouse=False)
                        pygame.mouse.set_visible(True)
                    elif act == "toggle_debug":
                        game.toggle_godmode()
                    elif act == "eject":
                        outcome = "launcher"; running = False
                    elif act == "quit":
                        outcome = "quit"; running = False
                audio.duck_all_loops(0.18, settings.muted)
                win_w, win_h = display.size
                game.render(canvas, draw_lowres_hud=False)
                _upload_canvas_to_fbo(canvas, post, tobytes)
                draw_castlevania_hud_hd(post.overlay.surface, game, hd_fonts)
                pause_menu.draw(post.overlay.surface, display, settings, debug_fly=game.godmode)
                post.present(win_w, win_h, game.elapsed, settings, static_intensity=0.0, glitch_burst=0.0, overlay_only=False)
                pygame.display.flip()
                continue

            glitch_burst = max(0.0, glitch_burst - dt * 1.9)
            jump_pressed = False
            whip_pressed = False
            sub_pressed = False

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    outcome = "quit"; running = False
                elif event.type == pygame.VIDEORESIZE:
                    display.handle_resize(event.w, event.h)
                elif is_fullscreen_shortcut(event):
                    display.toggle_fullscreen()
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        if game.state != "playing":
                            outcome = "launcher"; running = False
                        else:
                            pause_menu.open()
                    elif game.state != "playing" and event.key == pygame.K_r:
                        game.reset()
                        audio.stop_all()
                        audio.start_loop(bgm_key, volume=0.92, muted=settings.muted)
                        glitch_burst = 0.35
                    elif event.key == pygame.K_SPACE:
                        # W/UP is COMPLETELY UNBOUND from jump! SPACE jumps cleanly!
                        jump_pressed = True
                    elif event.key in (pygame.K_j, pygame.K_z):
                        whip_pressed = True
                    elif event.key in (pygame.K_k, pygame.K_x):
                        sub_pressed = True
                    elif event.key == pygame.K_q and game.state == "playing":
                        game.cycle_sub_weapon()
                        audio.play_oneshot("menu_move", 0.65, settings.muted)
                    elif event.key == pygame.K_m:
                        settings.muted = not settings.muted
                    elif settings.dev_mode and event.key in (pygame.K_n, pygame.K_F3) and game.state == "playing":
                        game.toggle_godmode()
                        audio.play_oneshot("menu_select", 0.70, settings.muted)
                    elif settings.dev_mode and event.key == pygame.K_g and game.godmode and game.state == "playing":
                        game.px = BOSS_LOCK_X + 64.0
                        game.py = GROUND_Y
                        game.cam_x = BOSS_LOCK_X
                        audio.play_oneshot("menu_select", 0.75, settings.muted)
                    elif settings.dev_mode and event.key == pygame.K_v:
                        settings.cycle_filter()
                        glitch_burst = 0.25
                elif event.type == pygame.MOUSEBUTTONDOWN and game.state == "playing":
                    if event.button == 1:
                        whip_pressed = True
                    elif event.button == 3:
                        sub_pressed = True

            if not running:
                break

            audio.set_loop_volume(bgm_key, 0.92 if game.state == "playing" else 0.0, settings.muted)

            keys = pygame.key.get_pressed()
            controls = {
                "left": keys[pygame.K_a] or keys[pygame.K_LEFT],
                "right": keys[pygame.K_d] or keys[pygame.K_RIGHT],
                "up": keys[pygame.K_w] or keys[pygame.K_UP],
                "down": keys[pygame.K_s] or keys[pygame.K_DOWN],
                "jump_pressed": jump_pressed,
                "whip_pressed": whip_pressed,
                "sub_pressed": sub_pressed,
            }
            game.step(dt, controls, audio, settings.muted)

            win_w, win_h = display.size
            game.render(canvas, draw_lowres_hud=False)
            _upload_canvas_to_fbo(canvas, post, tobytes)
            draw_castlevania_hud_hd(post.overlay.surface, game, hd_fonts)
            post.present(
                win_w, win_h, game.elapsed, settings,
                static_intensity=0.0,
                glitch_burst=glitch_burst,
                vignette_extra=0.04,
                overlay_only=False,
            )
            pygame.display.flip()
    finally:
        audio.stop_all()

    return outcome

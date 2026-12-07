"""Unified 3D Multi-Elevation Navigation, LOS String-Pulling, Committed Stair Climbing & Solid Separation.

Shared across Tape 03 (The House), Tape 05 (Nacht der Untoten), and 2D/3D steering helpers for Tape 01 (Backrooms).
Eliminates:
  - Mid-stair repath resets & stair-railing snags (via explicit STAIR_ENTER -> STAIR_CLIMB -> STAIR_EXIT state machine)
  - 90-degree robotic "Roomba" movement (via 8-way corner-safe A* + thick-capsule LOS string-pulling + smooth yaw turn)
  - Stale barrier/door AI (via live O(area) `set_barrier_open` toggling)
  - Zombie/enemy camera clipping (via hard player<->agent and agent<->agent circle separation)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
from typing import Callable
import numpy as np


@dataclass
class NavStair:
    """Straight staircase ramp connecting `from_floor` at `z_bot` to `to_floor` at `z_top`."""
    stair_id: int
    name: str
    from_floor: int
    to_floor: int
    x0: float
    x1: float
    z_bot: float
    z_top: float
    y_bot: float
    y_top: float
    barrier_id: str | None = None

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) * 0.5

    @property
    def z_dir(self) -> float:
        """+1.0 if climbing increases Z, -1.0 if climbing decreases Z."""
        return 1.0 if self.z_top >= self.z_bot else -1.0

    @property
    def bot_landing(self) -> tuple[float, float, float]:
        """Collision-free centerline point just outside the bottom stair entrance."""
        return (self.cx, self.y_bot, self.z_bot - self.z_dir * 0.62)

    @property
    def top_landing(self) -> tuple[float, float, float]:
        """Collision-free centerline point just outside the top stair exit."""
        return (self.cx, self.y_top, self.z_top + self.z_dir * 0.62)

    def height_at(self, z: float) -> float:
        span = self.z_top - self.z_bot
        if abs(span) < 1e-4:
            return self.y_bot
        t = max(0.0, min(1.0, (z - self.z_bot) / span))
        return self.y_bot + (self.y_top - self.y_bot) * t

    def contains_xz(self, x: float, z: float, pad: float = 0.0) -> bool:
        zmin, zmax = min(self.z_bot, self.z_top), max(self.z_bot, self.z_top)
        return (self.x0 - pad <= x <= self.x1 + pad) and (zmin - pad <= z <= zmax + pad)


@dataclass
class NavBarrier:
    """Dynamic toggleable doorway or stair debris collider (e.g. Nacht HELP DOOR / STAIRS DEBRIS)."""
    barrier_id: str
    floor: int
    x0: float
    z0: float
    x1: float
    z1: float
    opened: bool = False


@dataclass
class Waypoint:
    """A single smoothed steering target: either a flat 3D point or a committed stair traversal."""
    kind: str  # "FLAT" | "STAIR"
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    floor: int = 0
    stair_idx: int = -1
    stair_dir: int = 1  # +1 = bottom->top, -1 = top->bottom


def lerp_angle(cur: float, target: float, max_step: float) -> float:
    """Smoothly rotate `cur` angle toward `target` along the shortest arc."""
    diff = (target - cur + math.pi) % (2.0 * math.pi) - math.pi
    if abs(diff) <= max_step:
        return target
    return cur + math.copysign(max_step, diff)


def segment_hits_aabb2d(
    ax: float, az: float, bx: float, bz: float,
    x0: float, z0: float, x1: float, z1: float,
) -> bool:
    """Exact 2D slab intersection test between segment (a -> b) and AABB [x0..x1] x [z0..z1]."""
    dx, dz = bx - ax, bz - az
    tmin, tmax = 0.0, 1.0
    for p0, d, bmin, bmax in ((ax, dx, x0, x1), (az, dz, z0, z1)):
        if abs(d) < 1e-7:
            if p0 < bmin or p0 > bmax:
                return False
        else:
            t1 = (bmin - p0) / d
            t2 = (bmax - p0) / d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return True


class NavGrid3D:
    """8-way corner-safe multi-floor A* navigation grid with live barrier updates & LOS string-pulling."""

    def __init__(
        self,
        num_floors: int,
        gw: int,
        gd: int,
        floor_ys: tuple[float, ...] | list[float],
        static_colliders: list[tuple[int, float, float, float, float]],
        stairs: list[NavStair],
        barriers: list[NavBarrier] | None = None,
        agent_radius: float = 0.30,
        seed_pos: tuple[int, float, float] | None = None,
    ):
        self.num_floors = num_floors
        self.gw = gw
        self.gd = gd
        self.floor_ys = list(floor_ys)
        self.agent_radius = agent_radius
        self.stairs = list(stairs)
        self.barriers: dict[str, NavBarrier] = {b.barrier_id: b for b in (barriers or [])}
        self._seed_pos = seed_pos
        self._version = 0

        # Organize static colliders per floor for fast queries
        self._colliders_by_floor: list[list[tuple[float, float, float, float]]] = [[] for _ in range(num_floors)]
        for f, x0, z0, x1, z1 in static_colliders:
            if 0 <= f < num_floors:
                self._colliders_by_floor[f].append((x0, z0, x1, z1))

        # Precompute stairwell cutout AABBs per floor (to prevent cutting across stairwell holes!)
        self._cutouts_by_floor: list[list[tuple[float, float, float, float]]] = [[] for _ in range(num_floors)]
        for st in self.stairs:
            zmin, zmax = min(st.z_bot, st.z_top), max(st.z_bot, st.z_top)
            for f in (st.from_floor, st.to_floor):
                if 0 <= f < num_floors:
                    self._cutouts_by_floor[f].append((st.x0, zmin, st.x1, zmax))

        # Static base walkability (before dynamic barriers)
        self._static_walkable = np.ones((num_floors, gd, gw), dtype=bool)
        self._wall_near = np.zeros((num_floors, gd, gw), dtype=np.float32)
        pad = agent_radius
        for f in range(num_floors):
            cols = self._colliders_by_floor[f]
            cuts = self._cutouts_by_floor[f]
            for gz in range(gd):
                cz = gz + 0.5
                for gx in range(gw):
                    cx = gx + 0.5
                    blocked = False
                    for sx0, sz0, sx1, sz1 in cuts:
                        if sx0 <= gx < sx1 and sz0 <= gz < sz1:
                            blocked = True
                            break
                    if not blocked:
                        for x0, z0, x1, z1 in cols:
                            if (cx + pad > x0) and (cx - pad < x1) and (cz + pad > z0) and (cz - pad < z1):
                                blocked = True
                                break
                    self._static_walkable[f, gz, gx] = not blocked

        # Compute slight wall-hug penalty so agents prefer walking down hallway centers cleanly
        for f in range(num_floors):
            for gz in range(gd):
                for gx in range(gw):
                    if not self._static_walkable[f, gz, gx]:
                        continue
                    adj_blocked = 0
                    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx, nz = gx + dx, gz + dz
                        if nx < 0 or nx >= gw or nz < 0 or nz >= gd or not self._static_walkable[f, nz, nx]:
                            adj_blocked += 1
                    self._wall_near[f, gz, gx] = adj_blocked * 0.14

        self.walkable = self._static_walkable.copy()
        self._stair_bot_cells: list[list[tuple[int, int, int]]] = []
        self._stair_top_cells: list[list[tuple[int, int, int]]] = []
        self._stair_links: dict[tuple, list[tuple[tuple, float]]] = {}
        self.patrol_cells: list[tuple[int, int, int]] = []
        self._rebuild_dynamic()

    @property
    def version(self) -> int:
        return self._version

    def _active_barriers_on_floor(self, f: int) -> list[tuple[float, float, float, float]]:
        return [
            (b.x0, b.z0, b.x1, b.z1)
            for b in self.barriers.values()
            if (not b.opened) and b.floor == f
        ]

    def is_stair_open(self, stair_idx: int) -> bool:
        st = self.stairs[stair_idx]
        if st.barrier_id is None:
            return True
        b = self.barriers.get(st.barrier_id)
        return True if b is None else b.opened

    def set_barrier_open(self, barrier_id: str, opened: bool) -> None:
        """Immediately update live walkability & staircase connectivity when a door/debris is opened."""
        b = self.barriers.get(barrier_id)
        if b is None or b.opened == opened:
            return
        b.opened = opened
        self._rebuild_dynamic()

    def _rebuild_dynamic(self) -> None:
        self._version += 1
        self.walkable = self._static_walkable.copy()
        pad = self.agent_radius
        for b in self.barriers.values():
            if b.opened:
                continue
            f = b.floor
            x_min = max(0, int(math.floor(b.x0 - pad - 1.0)))
            x_max = min(self.gw - 1, int(math.ceil(b.x1 + pad + 1.0)))
            z_min = max(0, int(math.floor(b.z0 - pad - 1.0)))
            z_max = min(self.gd - 1, int(math.ceil(b.z1 + pad + 1.0)))
            for gz in range(z_min, z_max + 1):
                cz = gz + 0.5
                for gx in range(x_min, x_max + 1):
                    cx = gx + 0.5
                    if (cx + pad > b.x0) and (cx - pad < b.x1) and (cz + pad > b.z0) and (cz - pad < b.z1):
                        self.walkable[f, gz, gx] = False

        # Build staircase bridge links (virtual node ("STAIR", s_idx) <-> bottom & top landing cells)
        self._stair_bot_cells = []
        self._stair_top_cells = []
        self._stair_links = {}
        for s_idx, st in enumerate(self.stairs):
            bx, _, bz = st.bot_landing
            tx, _, tz = st.top_landing
            bot_gz = max(0, min(self.gd - 1, int(math.floor(bz))))
            top_gz = max(0, min(self.gd - 1, int(math.floor(tz))))
            gx0 = max(0, int(math.floor(st.x0)))
            gx1 = min(self.gw, int(math.ceil(st.x1)))

            b_cells = [(st.from_floor, gx, bot_gz) for gx in range(gx0, gx1) if self.walkable[st.from_floor, bot_gz, gx]]
            t_cells = [(st.to_floor, gx, top_gz) for gx in range(gx0, gx1) if self.walkable[st.to_floor, top_gz, gx]]
            self._stair_bot_cells.append(b_cells)
            self._stair_top_cells.append(t_cells)

            if not self.is_stair_open(s_idx):
                continue

            s_node = ("STAIR", s_idx)
            bridge_cost = max(2.2, abs(st.z_top - st.z_bot) * 0.55)
            for bc in b_cells:
                self._stair_links.setdefault(bc, []).append((s_node, bridge_cost))
                self._stair_links.setdefault(s_node, []).append((bc, bridge_cost))
            for tc in t_cells:
                self._stair_links.setdefault(tc, []).append((s_node, bridge_cost))
                self._stair_links.setdefault(s_node, []).append((tc, bridge_cost))

        # Populate valid patrol cells (all walkable tiles reachable from seed if provided, else all walkable tiles)
        if self._seed_pos is not None:
            sf, sx, sz = self._seed_pos
            seed = self.nearest_walkable(sf, sx, sz)
            seen = {seed}
            q = [seed]
            head = 0
            while head < len(q):
                cur = q[head]
                head += 1
                for nb, _ in self.neighbors(cur):
                    if nb not in seen:
                        seen.add(nb)
                        q.append(nb)
            self.patrol_cells = sorted(c for c in seen if isinstance(c[0], int))
        else:
            self.patrol_cells = [
                (f, gx, gz)
                for f in range(self.num_floors)
                for gz in range(self.gd)
                for gx in range(self.gw)
                if self.walkable[f, gz, gx]
            ]

    def floor_for_y(self, y: float) -> int:
        best_f = 0
        best_d = 1e9
        for idx, fy in enumerate(self.floor_ys):
            d = abs(y - fy)
            if d < best_d:
                best_d = d
                best_f = idx
        return best_f

    def segment_clear_2d(
        self,
        floor: int,
        ax: float, az: float,
        bx: float, bz: float,
        radius: float | None = None,
        check_cutouts: bool = True,
    ) -> bool:
        """Thick-capsule 2D line-of-sight clearance check on `floor` (used for LOS string-pulling & edge checks)."""
        r = self.agent_radius if radius is None else radius
        for x0, z0, x1, z1 in self._colliders_by_floor[floor]:
            if segment_hits_aabb2d(ax, az, bx, bz, x0 - r, z0 - r, x1 + r, z1 + r):
                return False
        for x0, z0, x1, z1 in self._active_barriers_on_floor(floor):
            if segment_hits_aabb2d(ax, az, bx, bz, x0 - r, z0 - r, x1 + r, z1 + r):
                return False
        if check_cutouts:
            for x0, z0, x1, z1 in self._cutouts_by_floor[floor]:
                if segment_hits_aabb2d(ax, az, bx, bz, x0 - r * 0.65, z0 - r * 0.65, x1 + r * 0.65, z1 + r * 0.65):
                    return False
        return True

    def _edge_clear(self, f: int, ax: int, az: int, bx: int, bz: int) -> bool:
        """Verify direct segment between adjacent tile centers has agent-radius clearance."""
        return self.segment_clear_2d(f, ax + 0.5, az + 0.5, bx + 0.5, bz + 0.5, radius=self.agent_radius * 0.85, check_cutouts=True)

    def node_world_pos(self, node: tuple) -> tuple[float, float, float]:
        if node[0] == "STAIR":
            st = self.stairs[node[1]]
            return (st.cx, (st.y_bot + st.y_top) * 0.5, (st.z_bot + st.z_top) * 0.5)
        f, gx, gz = node
        return (gx + 0.5, self.floor_ys[f], gz + 0.5)

    def nearest_walkable(self, floor: int, x: float, z: float) -> tuple[int, int, int]:
        f = max(0, min(self.num_floors - 1, floor))
        gx0 = max(0, min(self.gw - 1, int(math.floor(x))))
        gz0 = max(0, min(self.gd - 1, int(math.floor(z))))
        if self.walkable[f, gz0, gx0]:
            return (f, gx0, gz0)
        best = (f, gx0, gz0)
        best_d2 = 1e9
        for r in range(1, max(self.gw, self.gd)):
            found = False
            for dz in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if abs(dx) != r and abs(dz) != r:
                        continue
                    gx, gz = gx0 + dx, gz0 + dz
                    if 0 <= gx < self.gw and 0 <= gz < self.gd and self.walkable[f, gz, gx]:
                        d2 = (gx + 0.5 - x) ** 2 + (gz + 0.5 - z) ** 2
                        if d2 < best_d2:
                            best_d2 = d2
                            best = (f, gx, gz)
                            found = True
            if found:
                return best
        return self.patrol_cells[0] if self.patrol_cells else (f, gx0, gz0)

    def neighbors(self, node: tuple) -> list[tuple[tuple, float]]:
        out: list[tuple[tuple, float]] = []
        if isinstance(node[0], int):
            f, gx, gz = node
            # 4 cardinal directions
            card_ok = [False, False, False, False]  # +X, -X, +Z, -Z
            cards = ((1, 0), (-1, 0), (0, 1), (0, -1))
            for idx, (dx, dz) in enumerate(cards):
                nx, nz = gx + dx, gz + dz
                if 0 <= nx < self.gw and 0 <= nz < self.gd and self.walkable[f, nz, nx]:
                    if self._edge_clear(f, gx, gz, nx, nz):
                        card_ok[idx] = True
                        cost = 1.0 + float(self._wall_near[f, nz, nx])
                        out.append(((f, nx, nz), cost))
            # 4 corner-safe diagonal directions (ONLY allowed when BOTH flanking cardinals are clear!)
            diags = (
                (1, 1, 0, 2),
                (1, -1, 0, 3),
                (-1, 1, 1, 2),
                (-1, -1, 1, 3),
            )
            for dx, dz, c1, c2 in diags:
                if card_ok[c1] and card_ok[c2]:
                    nx, nz = gx + dx, gz + dz
                    if 0 <= nx < self.gw and 0 <= nz < self.gd and self.walkable[f, nz, nx]:
                        if self._edge_clear(f, gx, gz, nx, nz):
                            cost = 1.4142 + float(self._wall_near[f, nz, nx])
                            out.append(((f, nx, nz), cost))

        if node in self._stair_links:
            out.extend(self._stair_links[node])
        return out

    def astar_nodes(self, start: tuple, goal: tuple) -> list[tuple]:
        """Compute optimal 8-way multi-floor node sequence including `start` and `goal`."""
        if start == goal:
            return [start]
        gx_w, gy_w, gz_w = self.node_world_pos(goal)
        pq: list[tuple[float, int, tuple]] = [(0.0, 0, start)]
        g_score: dict[tuple, float] = {start: 0.0}
        parent: dict[tuple, tuple | None] = {start: None}
        tie = 0
        while pq:
            _, _, cur = heapq.heappop(pq)
            if cur == goal:
                path = []
                while cur is not None:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                return path
            cg = g_score[cur]
            for nb, step_cost in self.neighbors(cur):
                ng = cg + step_cost
                if ng < g_score.get(nb, 1e9):
                    g_score[nb] = ng
                    parent[nb] = cur
                    nx_w, ny_w, nz_w = self.node_world_pos(nb)
                    h = math.hypot(nx_w - gx_w, nz_w - gz_w) + abs(ny_w - gy_w) * 1.4
                    tie += 1
                    heapq.heappush(pq, (ng + h, tie, nb))
        return []

    def _smooth_flat_segment(
        self,
        floor: int,
        points: list[tuple[float, float]],
    ) -> list[tuple[float, float]]:
        """Greedy thick-capsule LOS string-pulling: turns jagged grid tiles into direct human diagonals!"""
        if len(points) <= 2:
            return list(points)
        smooth_r = self.agent_radius + 0.08
        out = [points[0]]
        cur_idx = 0
        n = len(points)
        while cur_idx < n - 1:
            ax, az = points[cur_idx]
            farthest = cur_idx + 1
            for cand in range(n - 1, cur_idx + 1, -1):
                bx, bz = points[cand]
                if self.segment_clear_2d(floor, ax, az, bx, bz, radius=smooth_r, check_cutouts=True):
                    farthest = cand
                    break
            out.append(points[farthest])
            cur_idx = farthest
        return out

    def find_waypoints(
        self,
        start_floor: int, sx: float, sz: float,
        goal_floor: int, gx: float, gz: float,
    ) -> list[Waypoint]:
        """Compute a smooth, string-pulled 3D waypoint path with explicit committed Stair Waypoints."""
        s_node = self.nearest_walkable(start_floor, sx, sz)
        g_node = self.nearest_walkable(goal_floor, gx, gz)
        raw = self.astar_nodes(s_node, g_node)
        if not raw:
            return []

        # Partition raw node sequence into flat floor runs separated by ("STAIR", s_idx) bridges
        waypoints: list[Waypoint] = []
        i = 0
        n = len(raw)
        while i < n:
            if raw[i][0] == "STAIR":
                s_idx = int(raw[i][1])
                st = self.stairs[s_idx]
                prev_fl = raw[i - 1][0] if (i > 0 and isinstance(raw[i - 1][0], int)) else st.from_floor
                stair_dir = 1 if prev_fl == st.from_floor else -1
                waypoints.append(Waypoint("STAIR", st.cx, st.y_bot if stair_dir > 0 else st.y_top,
                                          st.z_bot if stair_dir > 0 else st.z_top,
                                          floor=prev_fl, stair_idx=s_idx, stair_dir=stair_dir))
                i += 1
            else:
                fl = int(raw[i][0])
                pts: list[tuple[float, float]] = []
                # Include actual start position on first flat segment for instant diagonal string-pulling!
                if i == 0 and fl == start_floor:
                    pts.append((sx, sz))
                while i < n and isinstance(raw[i][0], int) and raw[i][0] == fl:
                    _, cx_i, cz_i = raw[i]
                    pts.append((cx_i + 0.5, cz_i + 0.5))
                    i += 1
                # If the next node is a stair, anchor the end of this flat run to its exact landing!
                if i < n and raw[i][0] == "STAIR":
                    st_next = self.stairs[int(raw[i][1])]
                    lx, _, lz = st_next.bot_landing if fl == st_next.from_floor else st_next.top_landing
                    pts.append((lx, lz))
                elif i == n and fl == goal_floor:
                    # Include exact continuous goal position if unobstructed from last tile!
                    if pts and self.segment_clear_2d(fl, pts[-1][0], pts[-1][1], gx, gz, radius=self.agent_radius + 0.04):
                        pts.append((gx, gz))

                smoothed = self._smooth_flat_segment(fl, pts)
                # Drop index 0 if it's essentially our current position
                start_k = 1 if (len(smoothed) > 1 and math.hypot(smoothed[0][0] - sx, smoothed[0][1] - sz) < 0.20) else 0
                fy = self.floor_ys[fl]
                for px_w, pz_w in smoothed[start_k:]:
                    waypoints.append(Waypoint("FLAT", px_w, fy, pz_w, floor=fl))

        return waypoints


class NavAgent3D:
    """Stateful 3D navigator with smooth yaw turning and bulletproof committed stair-climbing."""

    def __init__(self, x: float, y: float, z: float, yaw: float = 0.0, radius: float = 0.30, turn_rate: float = 7.5):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.yaw = float(yaw)
        self.radius = float(radius)
        self.turn_rate = float(turn_rate)

        self.waypoints: list[Waypoint] = []
        self.stair_mode: str = "FLAT"  # "FLAT" | "STAIR_ENTER" | "STAIR_CLIMB" | "STAIR_EXIT"
        self.active_stair_idx: int = -1
        self.active_stair_dir: int = 1  # +1 up, -1 down
        self.repath_cd: float = 0.0
        self._last_nav_ver: int = -1
        self._stuck_t: float = 0.0
        self._last_check_pos: tuple[float, float, float] = (x, y, z)

    def reset_at(self, x: float, y: float, z: float, yaw: float = 0.0) -> None:
        self.x, self.y, self.z, self.yaw = float(x), float(y), float(z), float(yaw)
        self.waypoints.clear()
        self.stair_mode = "FLAT"
        self.active_stair_idx = -1
        self.active_stair_dir = 1
        self.repath_cd = 0.0
        self._stuck_t = 0.0
        self._last_check_pos = (self.x, self.y, self.z)

    def is_on_stairs(self) -> bool:
        return self.stair_mode != "FLAT"

    def set_goal(
        self,
        nav: NavGrid3D,
        goal_floor: int,
        gx: float,
        gz: float,
        force: bool = False,
    ) -> bool:
        """Plan or update path to (goal_floor, gx, gz). Never breaks an active stair traversal!"""
        if nav.version != self._last_nav_ver:
            force = True
            self._last_nav_ver = nav.version
        if not force and self.repath_cd > 0.0 and self.waypoints:
            return True

        # If currently climbing a staircase, NEVER snap off stairs!
        # Instead, smoothly reverse on the exact centerline if the goal flipped back to our origin floor,
        # OR precompute the continuation path starting from the stair exit landing!
        if self.stair_mode != "FLAT" and self.active_stair_idx >= 0:
            st = nav.stairs[self.active_stair_idx]
            dest_fl = st.to_floor if self.active_stair_dir > 0 else st.from_floor
            orig_fl = st.from_floor if self.active_stair_dir > 0 else st.to_floor
            if goal_floor == orig_fl and self.stair_mode == "STAIR_CLIMB":
                # Smooth centerline reversal back toward origin floor!
                self.active_stair_dir = -self.active_stair_dir
                dest_fl = orig_fl
            ex, _, ez = st.top_landing if self.active_stair_dir > 0 else st.bot_landing
            self.waypoints = nav.find_waypoints(dest_fl, ex, ez, goal_floor, gx, gz)
            self.repath_cd = 0.35
            return True

        cur_fl = nav.floor_for_y(self.y)
        self.waypoints = nav.find_waypoints(cur_fl, self.x, self.z, goal_floor, gx, gz)
        self.repath_cd = 0.35
        return len(self.waypoints) > 0

    def step(
        self,
        dt: float,
        speed: float,
        nav: NavGrid3D,
        can_move_flat: Callable[[float, float, float], bool],
    ) -> bool:
        """Advance agent along smoothed path & committed stair ramps. Returns True if agent moved."""
        self.repath_cd = max(0.0, self.repath_cd - dt)
        if speed <= 1e-4:
            return False

        # ------------------------------------------------------------------
        # Committed Stair State Machine (Immune to repath resets & railings!)
        # ------------------------------------------------------------------
        if self.stair_mode != "FLAT" and self.active_stair_idx >= 0:
            st = nav.stairs[self.active_stair_idx]
            ent_x, ent_y, ent_z = st.bot_landing if self.active_stair_dir > 0 else st.top_landing
            ext_x, ext_y, ext_z = st.top_landing if self.active_stair_dir > 0 else st.bot_landing

            if self.stair_mode == "STAIR_ENTER":
                dx, dz = ent_x - self.x, ent_z - self.z
                d = math.hypot(dx, dz)
                if d < 0.14:
                    self.x, self.y, self.z = ent_x, ent_y, ent_z
                    self.stair_mode = "STAIR_CLIMB"
                else:
                    mv = min(d, speed * dt)
                    self.x += (dx / d) * mv
                    self.z += (dz / d) * mv
                    self.y = ent_y
                    self.yaw = lerp_angle(self.yaw, math.atan2(dx, dz), self.turn_rate * dt)
                self._stuck_t = 0.0
                return True

            if self.stair_mode == "STAIR_CLIMB":
                # Glide straight along exact stair centerline `x = st.cx` from entry to exit!
                dx = st.cx - self.x
                dz = ext_z - self.z
                d_xz = math.hypot(dx, dz)
                if d_xz < 0.14:
                    self.x, self.y, self.z = ext_x, ext_y, ext_z
                    self.stair_mode = "FLAT"
                    self.active_stair_idx = -1
                    self._stuck_t = 0.0
                    return True
                # Slightly adjust horizontal step speed for ramp slope (~0.88x)
                mv = min(d_xz, speed * 0.90 * dt)
                self.x += (dx / d_xz) * mv
                self.z += (dz / d_xz) * mv
                self.y = st.height_at(self.z)
                self.yaw = lerp_angle(self.yaw, math.atan2(dx, dz), self.turn_rate * dt)
                self._stuck_t = 0.0
                return True

        # ------------------------------------------------------------------
        # Normal Flat-Floor Smooth Diagonal Steering
        # ------------------------------------------------------------------
        if not self.waypoints:
            return False

        wp = self.waypoints[0]
        if wp.kind == "STAIR":
            # Verify the staircase is still open (in case of dynamic barriers)
            if not nav.is_stair_open(wp.stair_idx):
                self.waypoints.clear()
                return False
            self.waypoints.pop(0)
            self.active_stair_idx = wp.stair_idx
            self.active_stair_dir = wp.stair_dir
            self.stair_mode = "STAIR_ENTER"
            return self.step(dt, speed, nav, can_move_flat)

        dx, dz = wp.x - self.x, wp.z - self.z
        d = math.hypot(dx, dz)
        if d < 0.24:
            self.waypoints.pop(0)
            if not self.waypoints:
                return False
            wp = self.waypoints[0]
            if wp.kind == "STAIR":
                return self.step(dt, speed, nav, can_move_flat)
            dx, dz = wp.x - self.x, wp.z - self.z
            d = math.hypot(dx, dz)

        if d > 1e-4:
            step_d = min(d, speed * dt)
            ux, uz = dx / d, dz / d
            mvx, mvz = ux * step_d, uz * step_d
            moved = False
            # Try full diagonal move first, then slide along X / Z axes!
            if can_move_flat(self.x + mvx, self.z + mvz, self.y):
                self.x += mvx
                self.z += mvz
                moved = True
            else:
                if abs(mvx) > 1e-5 and can_move_flat(self.x + mvx, self.z, self.y):
                    self.x += mvx
                    moved = True
                if abs(mvz) > 1e-5 and can_move_flat(self.x, self.z + mvz, self.y):
                    self.z += mvz
                    moved = True
            self.y = nav.floor_ys[nav.floor_for_y(self.y)]
            target_yaw = math.atan2(dx, dz)
            self.yaw = lerp_angle(self.yaw, target_yaw, self.turn_rate * dt)

            # Safe flat-floor stuck recovery (never runs on stairs!)
            prog = math.hypot(self.x - self._last_check_pos[0], self.z - self._last_check_pos[2])
            if prog < 0.08:
                self._stuck_t += dt
                if self._stuck_t >= 0.45:
                    fl = nav.floor_for_y(self.y)
                    safe_c = nav.nearest_walkable(fl, self.x, self.z)
                    sx_w, sy_w, sz_w = nav.node_world_pos(safe_c)
                    self.x += (sx_w - self.x) * 0.55
                    self.z += (sz_w - self.z) * 0.55
                    self.y = sy_w
                    self.repath_cd = 0.0
                    self._stuck_t = 0.0
                    self._last_check_pos = (self.x, self.y, self.z)
            else:
                self._stuck_t = 0.0
                self._last_check_pos = (self.x, self.y, self.z)
            return moved
        return False


def separate_agent_from_player(
    agent: NavAgent3D,
    px: float,
    py: float,
    pz: float,
    min_dist: float,
    can_move_flat: Callable[[float, float, float], bool],
) -> None:
    """Enforce hard solid minimum separation so enemies NEVER clip into the player's camera."""
    if abs(agent.y - py) > 1.05:
        return
    dx = agent.x - px
    dz = agent.z - pz
    d = math.hypot(dx, dz)
    if d >= min_dist:
        return
    if d < 1e-4:
        ux, uz = math.sin(agent.yaw), math.cos(agent.yaw)
    else:
        ux, uz = dx / d, dz / d
    push = (min_dist - d) + 0.015
    nx = agent.x + ux * push
    nz = agent.z + uz * push
    if agent.is_on_stairs():
        # Push only along stair Z centerline so we stay strictly inside stair walls
        agent.z += math.copysign(push, dz if abs(dz) > 1e-4 else 1.0)
    else:
        if can_move_flat(nx, nz, agent.y):
            agent.x, agent.z = nx, nz
        elif can_move_flat(nx, agent.z, agent.y):
            agent.x = nx
        elif can_move_flat(agent.x, nz, agent.y):
            agent.z = nz


def separate_agent_crowd(
    agents: list[NavAgent3D],
    min_dist: float,
    can_move_flat: Callable[[float, float, float], bool],
    iterations: int = 4,
) -> None:
    """Multi-pass solid pairwise separation (flat + stair queue) so hordes NEVER phase inside each other."""
    n = len(agents)
    if n < 2:
        return

    def _try_shift(ag: NavAgent3D, dx_s: float, dz_s: float) -> bool:
        nx, nz = ag.x + dx_s, ag.z + dz_s
        if can_move_flat(nx, nz, ag.y):
            ag.x, ag.z = nx, nz
            return True
        moved = False
        if abs(dx_s) > 1e-4 and can_move_flat(nx, ag.z, ag.y):
            ag.x = nx
            moved = True
        if abs(dz_s) > 1e-4 and can_move_flat(ag.x, nz, ag.y):
            ag.z = nz
            moved = True
        return moved

    for _ in range(max(1, iterations)):
        for i in range(n):
            a = agents[i]
            for j in range(i + 1, n):
                b = agents[j]
                if abs(a.y - b.y) > 0.95:
                    continue
                if a.is_on_stairs() and b.is_on_stairs():
                    # Keep stair-climbing zombies in clean single-file spacing along Z!
                    if abs(a.x - b.x) < 1.15:
                        dz = a.z - b.z
                        ad = abs(dz)
                        if ad < min_dist:
                            sign = 1.0 if dz >= 0.0 else -1.0
                            push_z = (min_dist - ad) * 0.52
                            a.z += sign * push_z
                            b.z -= sign * push_z
                    continue
                if a.is_on_stairs() or b.is_on_stairs():
                    continue
                dx = a.x - b.x
                dz = a.z - b.z
                d = math.hypot(dx, dz)
                if d >= min_dist:
                    continue
                if d < 0.01:
                    ang = ((i * 1.618 + j * 2.399) % math.tau)
                    ux, uz = math.cos(ang), math.sin(ang)
                else:
                    ux, uz = dx / d, dz / d
                overlap = (min_dist - d) + 0.01
                half = overlap * 0.52
                a_ok = _try_shift(a, ux * half, uz * half)
                b_ok = _try_shift(b, -ux * half, -uz * half)
                # If one zombie is braced against a wall, push the free zombie the remaining distance!
                if a_ok and not b_ok:
                    _try_shift(a, ux * half, uz * half)
                elif b_ok and not a_ok:
                    _try_shift(b, -ux * half, -uz * half)

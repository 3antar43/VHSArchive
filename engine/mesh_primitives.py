"""Procedural low-poly sculpted 3D mesh primitives (cylinders, cones, spheres, capsules, beveled shapes).

All primitives emit the engine's universal 11-float vertex layout:
  (x, y, z, nx, ny, nz, u, v, tex_layer, zone_or_mat, emissive)

Used across the Bedroom Hubs (especially Realism) and all 4 3D tapes whenever the global
`ASSETS: DETAILED` toggle is active, turning basic rectangular boxes into sculpted low-poly assets!
"""

from __future__ import annotations

import math


def push_tri(
    v: list[float],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    n: tuple[float, float, float],
    uv0: tuple[float, float],
    uv1: tuple[float, float],
    uv2: tuple[float, float],
    tex: float,
    mat: float = 0.0,
    em: float = 0.0,
) -> None:
    for p, uv in ((p0, uv0), (p1, uv1), (p2, uv2)):
        v.extend((p[0], p[1], p[2], n[0], n[1], n[2], uv[0], uv[1], tex, mat, em))


def push_quad(
    v: list[float],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
    n: tuple[float, float, float],
    uv0: tuple[float, float],
    uv1: tuple[float, float],
    uv2: tuple[float, float],
    uv3: tuple[float, float],
    tex: float,
    mat: float = 0.0,
    em: float = 0.0,
) -> None:
    push_tri(v, p0, p1, p2, n, uv0, uv1, uv2, tex, mat, em)
    push_tri(v, p0, p2, p3, n, uv0, uv2, uv3, tex, mat, em)


def push_cylinder(
    v: list[float],
    cx: float,
    y0: float,
    cz: float,
    y1: float,
    r_bot: float,
    r_top: float,
    tex_side: float,
    tex_cap: float | None = None,
    segments: int = 12,
    mat: float = 0.0,
    em: float = 0.0,
    cap_top: bool = True,
    cap_bot: bool = False,
    uv_u_scale: float = 1.0,
    uv_v_scale: float = 1.0,
) -> None:
    """Emit a smooth vertical cylinder or tapered frustum/cone along Y."""
    if tex_cap is None:
        tex_cap = tex_side
    dy = max(y1 - y0, 1e-4)
    dr = r_bot - r_top
    slope_len = math.hypot(dy, dr)
    ny = dr / slope_len
    nr = dy / slope_len

    for i in range(segments):
        a0 = (i / segments) * math.tau
        a1 = ((i + 1) / segments) * math.tau
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)

        p00 = (cx + c0 * r_bot, y0, cz + s0 * r_bot)
        p10 = (cx + c1 * r_bot, y0, cz + s1 * r_bot)
        p11 = (cx + c1 * r_top, y1, cz + s1 * r_top)
        p01 = (cx + c0 * r_top, y1, cz + s0 * r_top)

        n0 = (c0 * nr, ny, s0 * nr)
        n1 = (c1 * nr, ny, s1 * nr)
        u0 = (i / segments) * uv_u_scale
        u1 = ((i + 1) / segments) * uv_u_scale

        # Per-vertex smooth normals for crisp PBR specular highlights!
        if r_bot > 1e-4:
            v.extend((p00[0], p00[1], p00[2], n0[0], n0[1], n0[2], u0, 0.0, tex_side, mat, em))
            v.extend((p10[0], p10[1], p10[2], n1[0], n1[1], n1[2], u1, 0.0, tex_side, mat, em))
            v.extend((p11[0], p11[1], p11[2], n1[0], n1[1], n1[2], u1, uv_v_scale, tex_side, mat, em))
        if r_top > 1e-4:
            v.extend((p00[0], p00[1], p00[2], n0[0], n0[1], n0[2], u0, 0.0, tex_side, mat, em))
            v.extend((p11[0], p11[1], p11[2], n1[0], n1[1], n1[2], u1, uv_v_scale, tex_side, mat, em))
            v.extend((p01[0], p01[1], p01[2], n0[0], n0[1], n0[2], u0, uv_v_scale, tex_side, mat, em))

        if cap_top and r_top > 1e-4:
            push_tri(
                v, (cx, y1, cz), p01, p11, (0.0, 1.0, 0.0),
                (0.5, 0.5), (0.5 + 0.5 * c0, 0.5 + 0.5 * s0), (0.5 + 0.5 * c1, 0.5 + 0.5 * s1),
                tex_cap, mat, em,
            )
        if cap_bot and r_bot > 1e-4:
            push_tri(
                v, (cx, y0, cz), p10, p00, (0.0, -1.0, 0.0),
                (0.5, 0.5), (0.5 + 0.5 * c1, 0.5 + 0.5 * s1), (0.5 + 0.5 * c0, 0.5 + 0.5 * s0),
                tex_cap, mat, em,
            )


def push_tube(
    v: list[float],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    r0: float,
    r1: float,
    tex: float,
    segments: int = 8,
    mat: float = 0.0,
    em: float = 0.0,
    cap_ends: bool = True,
    uv_v_max: float = 1.0,
) -> None:
    """Emit an arbitrary 3D tapered limb/branch/pipe/gun-barrel tube between 3D points `p0` and `p1`!"""
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length < 1e-5:
        return
    ax, ay, az = dx / length, dy / length, dz / length
    # Choose orthonormal basis (u, w) perpendicular to axis (a)
    if abs(ay) < 0.9:
        rx, ry, rz = 0.0, 1.0, 0.0
    else:
        rx, ry, rz = 1.0, 0.0, 0.0
    ux = ay * rz - az * ry
    uy = az * rx - ax * rz
    uz = ax * ry - ay * rx
    ul = max(math.sqrt(ux * ux + uy * uy + uz * uz), 1e-5)
    ux, uy, uz = ux / ul, uy / ul, uz / ul
    wx = ay * uz - az * uy
    wy = az * ux - ax * uz
    wz = ax * uy - ay * ux

    for i in range(segments):
        a0 = (i / segments) * math.tau
        a1 = ((i + 1) / segments) * math.tau
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        n0 = (ux * c0 + wx * s0, uy * c0 + wy * s0, uz * c0 + wz * s0)
        n1 = (ux * c1 + wx * s1, uy * c1 + wy * s1, uz * c1 + wz * s1)

        q00 = (p0[0] + n0[0] * r0, p0[1] + n0[1] * r0, p0[2] + n0[2] * r0)
        q10 = (p0[0] + n1[0] * r0, p0[1] + n1[1] * r0, p0[2] + n1[2] * r0)
        q11 = (p1[0] + n1[0] * r1, p1[1] + n1[1] * r1, p1[2] + n1[2] * r1)
        q01 = (p1[0] + n0[0] * r1, p1[1] + n0[1] * r1, p1[2] + n0[2] * r1)

        u0 = i / segments
        u1 = (i + 1) / segments
        v.extend((q00[0], q00[1], q00[2], n0[0], n0[1], n0[2], u0, 0.0, tex, mat, em))
        v.extend((q10[0], q10[1], q10[2], n1[0], n1[1], n1[2], u1, 0.0, tex, mat, em))
        v.extend((q11[0], q11[1], q11[2], n1[0], n1[1], n1[2], u1, uv_v_max, tex, mat, em))
        v.extend((q00[0], q00[1], q00[2], n0[0], n0[1], n0[2], u0, 0.0, tex, mat, em))
        v.extend((q11[0], q11[1], q11[2], n1[0], n1[1], n1[2], u1, uv_v_max, tex, mat, em))
        v.extend((q01[0], q01[1], q01[2], n0[0], n0[1], n0[2], u0, uv_v_max, tex, mat, em))

        if cap_ends:
            vc = 0.20 * uv_v_max
            if r1 > 1e-4:
                push_tri(v, p1, q01, q11, (ax, ay, az), (0.5, vc), (0.5 + 0.3 * c0, vc + 0.15 * uv_v_max * s0), (0.5 + 0.3 * c1, vc + 0.15 * uv_v_max * s1), tex, mat, em)
            if r0 > 1e-4:
                push_tri(v, p0, q10, q00, (-ax, -ay, -az), (0.5, vc), (0.5 + 0.3 * c1, vc + 0.15 * uv_v_max * s1), (0.5 + 0.3 * c0, vc + 0.15 * uv_v_max * s0), tex, mat, em)


def push_ellipsoid(
    v: list[float],
    cx: float,
    cy: float,
    cz: float,
    rx: float,
    ry: float,
    rz: float,
    tex: float,
    rings: int = 6,
    sectors: int = 10,
    mat: float = 0.0,
    em: float = 0.0,
) -> None:
    """Emit a smooth sculpted sphere/ellipsoid (great for heads, pillows, spider abdomens, globes, boulders)."""
    for r in range(rings):
        phi0 = -math.pi * 0.5 + (r / rings) * math.pi
        phi1 = -math.pi * 0.5 + ((r + 1) / rings) * math.pi
        cp0, sp0 = math.cos(phi0), math.sin(phi0)
        cp1, sp1 = math.cos(phi1), math.sin(phi1)
        v0 = r / rings
        v1 = (r + 1) / rings

        for s in range(sectors):
            th0 = (s / sectors) * math.tau
            th1 = ((s + 1) / sectors) * math.tau
            ct0, st0 = math.cos(th0), math.sin(th0)
            ct1, st1 = math.cos(th1), math.sin(th1)
            u0 = s / sectors
            u1 = (s + 1) / sectors

            n00 = (cp0 * ct0, sp0, cp0 * st0)
            n10 = (cp0 * ct1, sp0, cp0 * st1)
            n11 = (cp1 * ct1, sp1, cp1 * st1)
            n01 = (cp1 * ct0, sp1, cp1 * st0)

            p00 = (cx + n00[0] * rx, cy + n00[1] * ry, cz + n00[2] * rz)
            p10 = (cx + n10[0] * rx, cy + n10[1] * ry, cz + n10[2] * rz)
            p11 = (cx + n11[0] * rx, cy + n11[1] * ry, cz + n11[2] * rz)
            p01 = (cx + n01[0] * rx, cy + n01[1] * ry, cz + n01[2] * rz)

            v.extend((p00[0], p00[1], p00[2], n00[0], n00[1], n00[2], u0, v0, tex, mat, em))
            v.extend((p10[0], p10[1], p10[2], n10[0], n10[1], n10[2], u1, v0, tex, mat, em))
            v.extend((p11[0], p11[1], p11[2], n11[0], n11[1], n11[2], u1, v1, tex, mat, em))
            v.extend((p00[0], p00[1], p00[2], n00[0], n00[1], n00[2], u0, v0, tex, mat, em))
            v.extend((p11[0], p11[1], p11[2], n11[0], n11[1], n11[2], u1, v1, tex, mat, em))
            v.extend((p01[0], p01[1], p01[2], n01[0], n01[1], n01[2], u0, v1, tex, mat, em))


def push_bevel_box(
    v: list[float],
    x0: float, y0: float, z0: float,
    x1: float, y1: float, z1: float,
    tex_side: float,
    tex_top: float | None = None,
    bevel: float = 0.035,
    uv_scale: float = 0.75,
    mat: float = 0.0,
    em: float = 0.0,
) -> None:
    """Emit a chamfered/beveled box with angled top shoulder edges (much richer specular catches than flat cubes!)."""
    if tex_top is None:
        tex_top = tex_side
    bx = min(bevel, (x1 - x0) * 0.22)
    by = min(bevel, (y1 - y0) * 0.22)
    bz = min(bevel, (z1 - z0) * 0.22)

    w = max(0.2, (x1 - x0) * uv_scale)
    d = max(0.2, (z1 - z0) * uv_scale)
    h = max(0.2, (y1 - y0 - by) * uv_scale)

    ym = y1 - by
    # Inset top face
    push_quad(v, (x0 + bx, y1, z0 + bz), (x1 - bx, y1, z0 + bz), (x1 - bx, y1, z1 - bz), (x0 + bx, y1, z1 - bz),
              (0, 1, 0), (0, 0), (w, 0), (w, d), (0, d), tex_top, mat, em)
    # 4 vertical side faces up to ym
    push_quad(v, (x1, y0, z0), (x0, y0, z0), (x0, ym, z0), (x1, ym, z0), (0, 0, -1), (0, 0), (w, 0), (w, h), (0, h), tex_side, mat, em)
    push_quad(v, (x0, y0, z1), (x1, y0, z1), (x1, ym, z1), (x0, ym, z1), (0, 0, 1), (0, 0), (w, 0), (w, h), (0, h), tex_side, mat, em)
    push_quad(v, (x0, y0, z0), (x0, y0, z1), (x0, ym, z1), (x0, ym, z0), (-1, 0, 0), (0, 0), (d, 0), (d, h), (0, h), tex_side, mat, em)
    push_quad(v, (x1, y0, z1), (x1, y0, z0), (x1, ym, z0), (x1, ym, z1), (1, 0, 0), (0, 0), (d, 0), (d, h), (0, h), tex_side, mat, em)
    # 4 chamfered upper bevel slopes catching rim/specular highlights!
    s2 = 0.7071
    push_quad(v, (x1, ym, z0), (x0, ym, z0), (x0 + bx, y1, z0 + bz), (x1 - bx, y1, z0 + bz), (0, s2, -s2), (0, 0), (w, 0), (w, 0.15), (0, 0.15), tex_top, mat, em)
    push_quad(v, (x0, ym, z1), (x1, ym, z1), (x1 - bx, y1, z1 - bz), (x0 + bx, y1, z1 - bz), (0, s2, s2), (0, 0), (w, 0), (w, 0.15), (0, 0.15), tex_top, mat, em)
    push_quad(v, (x0, ym, z0), (x0, ym, z1), (x0 + bx, y1, z1 - bz), (x0 + bx, y1, z0 + bz), (-s2, s2, 0), (0, 0), (d, 0), (d, 0.15), (0, 0.15), tex_top, mat, em)
    push_quad(v, (x1, ym, z1), (x1, ym, z0), (x1 - bx, y1, z0 + bz), (x1 - bx, y1, z1 - bz), (s2, s2, 0), (0, 0), (d, 0), (d, 0.15), (0, 0.15), tex_top, mat, em)


def push_lathed_lamp(
    v: list[float],
    cx: float,
    y_base: float,
    cz: float,
    base_tex: float,
    shade_tex: float,
    scale: float = 1.0,
    base_mat: float = 1.0,
    shade_mat: float = 0.0,
) -> None:
    """Sculpted table lamp: wide circular base -> slender brass neck -> flared glowing lampshade!"""
    push_cylinder(v, cx, y_base, cz, y_base + 0.04 * scale, 0.12 * scale, 0.08 * scale, base_tex, segments=12, mat=base_mat)
    push_cylinder(v, cx, y_base + 0.04 * scale, cz, y_base + 0.24 * scale, 0.045 * scale, 0.028 * scale, base_tex, segments=10, mat=base_mat)
    push_cylinder(v, cx, y_base + 0.22 * scale, cz, y_base + 0.48 * scale, 0.19 * scale, 0.10 * scale, shade_tex, segments=14, mat=shade_mat, em=1.0, cap_top=True, cap_bot=True)


def push_potted_plant(
    v: list[float],
    cx: float,
    y_base: float,
    cz: float,
    pot_tex: float,
    leaf_tex: float,
    scale: float = 1.0,
    mat: float = 0.0,
) -> None:
    """Tapered terracotta/ceramic planter pot with layered arching organic fronds."""
    push_cylinder(v, cx, y_base, cz, y_base + 0.30 * scale, 0.11 * scale, 0.16 * scale, pot_tex, segments=12, mat=mat)
    push_cylinder(v, cx, y_base + 0.27 * scale, cz, y_base + 0.32 * scale, 0.17 * scale, 0.17 * scale, pot_tex, segments=12, mat=mat)
    # 7 arching spiky botanical fronds
    for i in range(7):
        ang = i * (math.tau / 7.0) + 0.3
        ca, sa = math.cos(ang), math.sin(ang)
        h_mid = y_base + (0.58 + 0.08 * (i % 2)) * scale
        r_mid = 0.14 * scale
        r_tip = 0.30 * scale
        y_tip = y_base + (0.48 + 0.12 * ((i + 1) % 2)) * scale
        p_root = (cx + ca * 0.03 * scale, y_base + 0.28 * scale, cz + sa * 0.03 * scale)
        p_mid = (cx + ca * r_mid, h_mid, cz + sa * r_mid)
        p_tip = (cx + ca * r_tip, y_tip, cz + sa * r_tip)
        push_tube(v, p_root, p_mid, 0.026 * scale, 0.032 * scale, leaf_tex, segments=5, mat=mat, cap_ends=False, uv_v_max=0.44)
        push_tube(v, p_mid, p_tip, 0.030 * scale, 0.005 * scale, leaf_tex, segments=5, mat=mat, cap_ends=True, uv_v_max=0.44)


def push_sculpted_couch(
    v: list[float],
    x0: float, y0: float, z0: float,
    x1: float, z1: float,
    fabric_tex: float,
    wood_tex: float,
    mat: float = 0.0,
) -> None:
    """Rounded plush 3-cushion sofa with tapered wood legs, contoured seat/back cushions & bolster armrests."""
    # 4 tapered wooden feet
    for lx in (x0 + 0.10, x1 - 0.10):
        for lz in (z0 + 0.10, z1 - 0.10):
            push_cylinder(v, lx, y0, lz, y0 + 0.11, 0.025, 0.040, wood_tex, segments=8, mat=1.0)
    # Upholstered base frame
    push_bevel_box(v, x0 + 0.04, y0 + 0.10, z0 + 0.02, x1 - 0.04, y0 + 0.34, z1 - 0.02, fabric_tex, bevel=0.04, mat=mat)
    # 3 plush rounded seat cushions
    cw = (x1 - x0 - 0.36) / 3.0
    for i in range(3):
        cx0 = x0 + 0.18 + i * cw + 0.012
        cx1 = x0 + 0.18 + (i + 1) * cw - 0.012
        push_bevel_box(v, cx0, y0 + 0.33, z0 + 0.03, cx1, y0 + 0.49, z1 - 0.18, fabric_tex, bevel=0.055, mat=mat)
        # Matching plush backrest pillows
        push_bevel_box(v, cx0, y0 + 0.46, z1 - 0.24, cx1, y0 + 0.96, z1 - 0.04, fabric_tex, bevel=0.065, mat=mat)
    # Rounded bolster armrests on left & right
    push_bevel_box(v, x0, y0 + 0.30, z0 + 0.02, x0 + 0.20, y0 + 0.68, z1 - 0.02, fabric_tex, bevel=0.06, mat=mat)
    push_bevel_box(v, x1 - 0.20, y0 + 0.30, z0 + 0.02, x1, y0 + 0.68, z1 - 0.02, fabric_tex, bevel=0.06, mat=mat)
    push_tube(v, (x0 + 0.10, y0 + 0.68, z0 + 0.06), (x0 + 0.10, y0 + 0.68, z1 - 0.06), 0.09, 0.09, fabric_tex, segments=8, mat=mat)
    push_tube(v, (x1 - 0.10, y0 + 0.68, z0 + 0.06), (x1 - 0.10, y0 + 0.68, z1 - 0.06), 0.09, 0.09, fabric_tex, segments=8, mat=mat)


def push_sculpted_table(
    v: list[float],
    x0: float, y0: float, z0: float,
    x1: float, y_top: float, z1: float,
    top_tex: float,
    leg_tex: float,
    mat: float = 1.0,
) -> None:
    """Beveled tabletop with 4 turned cylindrical legs and structural apron trim."""
    thick = 0.09
    push_bevel_box(v, x0, y_top - thick, z0, x1, y_top, z1, leg_tex, top_tex, bevel=0.022, uv_scale=0.65, mat=mat)
    for lx in (x0 + 0.10, x1 - 0.10):
        for lz in (z0 + 0.10, z1 - 0.10):
            push_cylinder(v, lx, y0, lz, y_top - thick, 0.036, 0.052, leg_tex, segments=8, mat=mat)

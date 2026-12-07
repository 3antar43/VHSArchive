"""Procedural low-resolution (64x64) PS1-style gritty texture generators for Backrooms and Dark Woods."""

import numpy as np
import pygame

TEX_SIZE = 64

# --- Backrooms Texture Array Indices ---
BR_CARPET = 0
BR_WALLPAPER = 1
BR_CEILING_TILE = 2
BR_LIGHT_PANEL = 3
BR_CONCRETE_FLOOR = 4
BR_CONCRETE_WALL = 5
BR_CONCRETE_CEIL = 6
BR_OFFICE_CARPET = 7
BR_OFFICE_CUBICLE = 8
BR_OFFICE_WALL = 9
BR_TILE_FLOOR = 10
BR_TILE_WALL = 11
BR_RED_WALL = 12
BR_RED_CARPET = 13
BR_METAL_DOOR = 14
BR_GRAFFITI_WALL = 15
BR_ARROW_RIGHT = 15
BR_EXIT_SIGN = 16
BR_PROP_WOOD = 17
BR_ARROW_LEFT = 18
BR_EXIT_GATE = 19
BR_GATE_SWITCH = 20
BR_CAMERA_BODY = 21
BR_STALKER_DARK = 22

# --- Forest Texture Array Indices ---
FOR_GROUND = 0
FOR_TRAIL = 1
FOR_BARK = 2
FOR_PINE_FOLIAGE = 3
FOR_WOOD_PLANK = 4
FOR_CONCRETE = 5
FOR_RUST_METAL = 6
FOR_WASH_TILE = 7
FOR_FENCE = 8
FOR_TRUCK = 9
FOR_PAGE_BASE = 10  # 10..17 (8 unique pages)
FOR_ENTITY_BODY = 18
FOR_ENTITY_HEAD = 19
FOR_BEACON = 20

# --- The House (Pre-Rework R6 Siege) Texture Array Indices ---
HS_WOOD_FLOOR = 0
HS_CARPET = 1
HS_CONCRETE = 2
HS_GARAGE_DOOR = 3
HS_WALL_MAIN = 4
HS_WALL_KIDS = 5
HS_WALL_CONST = 6
HS_TILE = 7
HS_CEILING = 8
HS_DOOR_WOOD = 9
HS_DOOR_CLOSET = 10
HS_FRONT_DOOR = 11
HS_WINDOW_NIGHT = 12
HS_COUCH = 13
HS_POOL_FELT = 14
HS_WOOD_FURN = 15
HS_BED_QUILT = 16
HS_SUV_METAL = 17
HS_LIGHTER_METAL = 18
HS_FLAME = 19
HS_STALKER_COAT = 20
HS_ROBE_BLACK = 21
HS_GASMASK = 21  # backwards-compatible alias
HS_MACHETE = 22
HS_ITEM_KEY = 23
HS_LAMP_GLOW = 24

# --- 90s Suburban Bedroom Hub Texture Array Indices ---
HUB_CARPET = 0
HUB_RUG = 1
HUB_WALL = 2
HUB_CEIL = 3
HUB_WOOD = 4
HUB_QUILT = 5
HUB_COUCH = 6
HUB_TV_CASE = 7
HUB_TV_SCREEN = 8
HUB_VHS_BOX = 9
HUB_TAPE_BR = 10
HUB_TAPE_FR = 11
HUB_TAPE_HS = 12
HUB_POSTER_1 = 13
HUB_POSTER_2 = 14
HUB_WINDOW_GLASS = 15
HUB_SKY_DUSK = 16
HUB_NEIGHBOR_WALL = 17
HUB_ROOF_ROAD = 18
HUB_LAWN_LAMP = 19
HUB_TAPE_CV = 20
HUB_TAPE_ND = 21

# --- Tape 05: Nacht der Untoten (CoD: WaW Zombies) Texture Array Indices ---
ND_CONCRETE = 0
ND_WALL_BUNKER = 1
ND_WALL_BRICK = 2
ND_CEILING = 3
ND_WOOD_FLOOR = 4
ND_SANDBAG = 5
ND_AIRFIELD = 6
ND_PLANK = 7
ND_HELP_DOOR = 8
ND_DEBRIS = 9
ND_CHALK_BUY = 10
ND_MYSTERY_BOX = 11
ND_BOX_GLOW = 12
ND_LAMP_BULB = 13
ND_ZOMBIE_SKIN = 14
ND_ZOMBIE_UNIFORM = 15
ND_ZOMBIE_EYE = 16
ND_GUN_METAL = 17
ND_GUN_WOOD = 18
ND_RAYGUN_RED = 19
ND_PLASMA_GREEN = 20
ND_POWERUP = 21


def _surface_to_rgba_bottom_up(surf: pygame.Surface) -> np.ndarray:
    tobytes = getattr(pygame.image, "tobytes", pygame.image.tostring)
    raw = tobytes(surf, "RGBA", True)
    return np.frombuffer(raw, dtype=np.uint8).reshape((surf.get_height(), surf.get_width(), 4)).copy()


def _low_freq_noise(rng: np.random.Generator, size: int = TEX_SIZE, grid: int = 8) -> np.ndarray:
    """Tileable blocky-interpolated low-frequency grime noise in [0, 1]."""
    coarse = rng.random((grid, grid), dtype=np.float32)
    step = size / grid
    ys = (np.arange(size, dtype=np.float32) / step)
    xs = (np.arange(size, dtype=np.float32) / step)
    y0 = np.floor(ys).astype(int) % grid
    x0 = np.floor(xs).astype(int) % grid
    y1 = (y0 + 1) % grid
    x1 = (x0 + 1) % grid
    fy = (ys - np.floor(ys))[:, None]
    fx = (xs - np.floor(xs))[None, :]

    c00 = coarse[y0[:, None], x0[None, :]]
    c10 = coarse[y0[:, None], x1[None, :]]
    c01 = coarse[y1[:, None], x0[None, :]]
    c11 = coarse[y1[:, None], x1[None, :]]
    top = c00 * (1.0 - fx) + c10 * fx
    bot = c01 * (1.0 - fx) + c11 * fx
    return top * (1.0 - fy) + bot * fy


def _pack_rgba(rgb_float: np.ndarray, alpha: np.ndarray | None = None) -> np.ndarray:
    """Pack float RGB [0..1] (and optional alpha [0..1]) into uint8 (H, W, 4) with PS1 crunch."""
    h, w, _ = rgb_float.shape
    out = np.empty((h, w, 4), dtype=np.uint8)
    # Slight PS1 palette quantization baked into textures
    quant = np.floor(np.clip(rgb_float, 0.0, 1.0) * 28.0 + 0.5) / 28.0
    out[:, :, :3] = (quant * 255.0).astype(np.uint8)
    if alpha is None:
        out[:, :, 3] = 255
    else:
        out[:, :, 3] = (np.clip(alpha, 0.0, 1.0) * 255.0).astype(np.uint8)
    return out


def _make_classic_wallpaper(rng: np.random.Generator, tint=(0.82, 0.75, 0.41), baseboard=(0.35, 0.28, 0.14)) -> np.ndarray:
    S = TEX_SIZE
    y, x = np.mgrid[0:S, 0:S]
    img = np.zeros((S, S, 3), dtype=np.float32)
    img[:] = tint

    # Faint vertical wallpaper stripes
    stripe = (((x // 4) % 2) == 0).astype(np.float32) * 0.055
    # Repeating retro chevron / diamond motif
    mx = (x % 8) - 4
    my = (y % 12) - 6
    motif = ((np.abs(mx) + np.abs(my) // 2) == 3).astype(np.float32) * 0.06
    motif += ((np.abs(mx) <= 1) & (np.abs(my) <= 1)).astype(np.float32) * 0.04

    grime = _low_freq_noise(rng, S, 6) * 0.14
    speck = (rng.random((S, S), dtype=np.float32) - 0.5) * 0.07

    # Damp moisture seeping up from bottom (y=0 is bottom)
    damp = np.clip((18.0 - y) / 18.0, 0.0, 1.0) * (0.13 + _low_freq_noise(rng, S, 8) * 0.12)

    img -= (stripe + motif + grime + damp)[:, :, None]
    img += speck[:, :, None]

    # Wooden baseboard along bottom rows (y=0..4)
    img[0:5, :] = np.array(baseboard, dtype=np.float32) * (0.9 + rng.random((5, S, 1)) * 0.15)
    img[5, :] *= 0.65  # baseboard shadow seam
    # Subtle top molding edge (y=62..63)
    img[62:64, :] *= 0.72
    return _pack_rgba(img)


def build_backrooms_textures() -> np.ndarray:
    """Returns uint8 array of shape (N_LAYERS, 64, 64, 4)."""
    rng = np.random.default_rng(199801)
    S = TEX_SIZE
    y, x = np.mgrid[0:S, 0:S]
    layers = []

    # 0: BR_CARPET (damp mustard-brown woven carpet)
    stain = _low_freq_noise(rng, S, 5)
    weave = (((x + y) % 2) == 0).astype(np.float32) * 0.045
    grain = (rng.random((S, S), dtype=np.float32) - 0.5) * 0.13
    carpet = np.zeros((S, S, 3), dtype=np.float32)
    carpet[:] = (0.55, 0.48, 0.24)
    carpet -= stain[:, :, None] * np.array([0.19, 0.17, 0.10])
    carpet += (weave + grain)[:, :, None]
    layers.append(_pack_rgba(carpet))

    # 1: BR_WALLPAPER
    wp = _make_classic_wallpaper(rng)
    layers.append(wp)

    # 2: BR_CEILING_TILE (acoustic drop-ceiling grid with water stains)
    ceil = np.zeros((S, S, 3), dtype=np.float32)
    ceil[:] = (0.68, 0.64, 0.44)
    c_stain = _low_freq_noise(rng, S, 4)
    c_pits = (rng.random((S, S), dtype=np.float32) > 0.86).astype(np.float32) * 0.12
    c_noise = (rng.random((S, S), dtype=np.float32) - 0.5) * 0.06
    ceil -= c_stain[:, :, None] * np.array([0.14, 0.14, 0.11])
    ceil -= c_pits[:, :, None]
    ceil += c_noise[:, :, None]
    # T-bar metal grid on borders and mid-lines (2x2 tiles per 64x64)
    grid_mask = (x == 0) | (x == 31) | (x == 32) | (x == 63) | (y == 0) | (y == 31) | (y == 32) | (y == 63)
    ceil[grid_mask] = (0.38, 0.36, 0.26)
    layers.append(_pack_rgba(ceil))

    # 3: BR_LIGHT_PANEL (diffuser panel with warm cracked plastic grid)
    lp = np.zeros((S, S, 3), dtype=np.float32)
    lp[:] = (0.98, 0.96, 0.84)
    prismatic = (((x % 4) == 0) | ((y % 4) == 0)).astype(np.float32) * 0.07
    lp -= prismatic[:, :, None]
    lp -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.08
    border = (x < 3) | (x >= S - 3) | (y < 3) | (y >= S - 3)
    lp[border] = (0.55, 0.53, 0.42)
    layers.append(_pack_rgba(lp))

    # 4: BR_CONCRETE_FLOOR (stained industrial damp concrete with puddles)
    cf = np.zeros((S, S, 3), dtype=np.float32)
    cf[:] = (0.37, 0.39, 0.36)
    puddle = _low_freq_noise(rng, S, 4)
    fine = (rng.random((S, S), dtype=np.float32) - 0.5) * 0.12
    cf -= puddle[:, :, None] * np.array([0.13, 0.12, 0.10])
    cf += fine[:, :, None]
    # Slab expansion seam
    cf[(x == 0) | (y == 0)] *= 0.62
    layers.append(_pack_rgba(cf))

    # 5: BR_CONCRETE_WALL (grimy cinderblock with olive dado paint & rust streaks)
    cw = np.zeros((S, S, 3), dtype=np.float32)
    cw[:] = (0.48, 0.50, 0.46)
    # Lower institutional green-grey dado paint (y < 24)
    cw[0:24, :] = (0.31, 0.38, 0.33)
    cw[24:26, :] = (0.20, 0.23, 0.20)  # stripe divider
    # Block mortar grid
    row_shift = ((y // 8) % 2) * 8
    mortar = ((y % 8) == 0) | (((x + row_shift) % 16) == 0)
    cw[mortar] *= 0.76
    # Vertical rust / water streaks
    rust_col = _low_freq_noise(rng, S, 8)
    cw -= rust_col[:, :, None] * np.array([0.08, 0.11, 0.12])
    cw += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.08
    layers.append(_pack_rgba(cw))

    # 6: BR_CONCRETE_CEIL (dark raw concrete slabs with metal conduit)
    cc = np.zeros((S, S, 3), dtype=np.float32)
    cc[:] = (0.30, 0.32, 0.30)
    cc += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.09
    cc -= _low_freq_noise(rng, S, 5)[:, :, None] * 0.08
    # Exposed pipes/conduit strips
    cc[:, 14:18] = (0.22, 0.25, 0.23)
    cc[:, 46:50] = (0.24, 0.22, 0.20)
    cc[30:34, :] *= 0.75
    layers.append(_pack_rgba(cc))

    # 7: BR_OFFICE_CARPET (dark faded slate/teal low-pile commercial tile)
    oc = np.zeros((S, S, 3), dtype=np.float32)
    oc[:] = (0.24, 0.30, 0.31)
    speck = (rng.random((S, S), dtype=np.float32) - 0.5) * 0.12
    oc += speck[:, :, None]
    oc -= _low_freq_noise(rng, S, 5)[:, :, None] * 0.07
    oc[(x % 32 == 0) | (y % 32 == 0)] *= 0.78
    layers.append(_pack_rgba(oc))

    # 8: BR_OFFICE_CUBICLE (beige woven cubicle partition fabric + dark trim)
    cub = np.zeros((S, S, 3), dtype=np.float32)
    cub[:] = (0.56, 0.54, 0.45)
    fabric = (((x % 2) ^ (y % 2)) == 0).astype(np.float32) * 0.05
    cub -= fabric[:, :, None]
    cub += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.06
    cub -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.08
    # Dark plastic trim frame around panel
    trim = (x < 3) | (x >= S - 3) | (y < 4) | (y >= S - 4)
    cub[trim] = (0.22, 0.22, 0.21)
    layers.append(_pack_rgba(cub))

    # 9: BR_OFFICE_WALL (dingy institutional drywall with faded yellow-beige tone)
    ow = np.zeros((S, S, 3), dtype=np.float32)
    ow[:] = (0.72, 0.71, 0.62)
    ow -= _low_freq_noise(rng, S, 5)[:, :, None] * 0.12
    ow += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.06
    ow[0:5, :] = (0.22, 0.23, 0.22)  # dark rubber baseboard
    ow[28:30, :] *= 0.88  # chair rail scuff
    layers.append(_pack_rgba(ow))

    # 10: BR_TILE_FLOOR (damp cracked pool/liminal ceramic tiles)
    tf = np.zeros((S, S, 3), dtype=np.float32)
    tf[:] = (0.56, 0.66, 0.62)
    tile_var = _low_freq_noise(rng, S, 8) * 0.10
    tf -= tile_var[:, :, None]
    tf += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.06
    grout = ((x % 16) == 0) | ((y % 16) == 0)
    tf[grout] = (0.24, 0.29, 0.27)
    # Occasional grime tile
    tf[17:31, 33:47] *= 0.84
    layers.append(_pack_rgba(tf))

    # 11: BR_TILE_WALL (lower ceramic wainscot + stained upper plaster)
    tw = np.zeros((S, S, 3), dtype=np.float32)
    tw[0:32, :] = (0.58, 0.68, 0.64)
    tw[32:64, :] = (0.64, 0.66, 0.56)
    grout_w = (y < 32) & (((x % 8) == 0) | ((y % 8) == 0))
    tw[grout_w] = (0.28, 0.33, 0.30)
    tw[32:34, :] = (0.30, 0.35, 0.32)
    # Waterline mold stain
    mold = np.clip(1.0 - np.abs(y - 16.0) / 16.0, 0.0, 1.0) * _low_freq_noise(rng, S, 6) * 0.20
    tw -= mold[:, :, None]
    tw += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.06
    layers.append(_pack_rgba(tw))

    # 12: BR_RED_WALL (crimson-rotted Backrooms Level ! wallpaper)
    rw = _make_classic_wallpaper(rng, tint=(0.64, 0.22, 0.18), baseboard=(0.24, 0.08, 0.07))
    layers.append(rw)

    # 13: BR_RED_CARPET
    rc = np.zeros((S, S, 3), dtype=np.float32)
    rc[:] = (0.38, 0.15, 0.13)
    rc -= _low_freq_noise(rng, S, 5)[:, :, None] * 0.14
    rc += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.10
    layers.append(_pack_rgba(rc))

    # 14: BR_METAL_DOOR (rusted industrial bulkhead/utility door)
    md = np.zeros((S, S, 3), dtype=np.float32)
    md[:] = (0.30, 0.33, 0.31)
    rust = _low_freq_noise(rng, S, 6)
    md += (rust > 0.62)[:, :, None] * np.array([0.16, 0.05, -0.02])
    md += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.07
    # Heavy doorframe & inset panels
    frame = (x < 5) | (x >= S - 5) | (y < 4) | (y >= S - 5)
    md[frame] *= 0.62
    # Louvered vent slats on upper door
    for vy in range(40, 54, 3):
        md[vy:vy + 1, 16:48] = (0.10, 0.11, 0.11)
    # Handle plate
    md[26:34, 50:55] = (0.52, 0.50, 0.45)
    # Warning yellow/black stripe near bottom
    for sx in range(8, 56):
        if ((sx // 4) % 2) == 0:
            md[8:12, sx] = (0.62, 0.52, 0.16)
        else:
            md[8:12, sx] = (0.12, 0.12, 0.11)
    layers.append(_pack_rgba(md))

    def _make_exit_arrow_wall(direction: str) -> np.ndarray:
        """Gritty hand-stenciled / painted directional EXIT arrow mural on classic Backrooms wallpaper."""
        gw_arr = _make_classic_wallpaper(rng)
        topdown_bytes = np.ascontiguousarray(gw_arr[::-1, :, :]).tobytes()
        surf = pygame.image.frombuffer(topdown_bytes, (S, S), "RGBA").copy()
        # Slightly faded white painted signboard patch with distressed edges
        pygame.draw.rect(surf, (196, 186, 148, 255), (7, 13, 50, 32))
        pygame.draw.rect(surf, (62, 50, 32, 255), (7, 13, 50, 32), 2)
        ink = (142, 24, 20, 255)
        charcoal = (38, 30, 22, 255)
        # Bold unmistakable directional arrow
        if direction == "right":
            pygame.draw.rect(surf, ink, (13, 30, 26, 6))
            pygame.draw.polygon(surf, ink, [(37, 24), (51, 33), (37, 42)])
        else:
            pygame.draw.rect(surf, ink, (25, 30, 26, 6))
            pygame.draw.polygon(surf, ink, [(27, 24), (13, 33), (27, 42)])
        # Subtle paint drips beneath arrow
        for dx, dl in ((18, 5), (34, 7), (44, 4)):
            pygame.draw.line(surf, ink, (dx, 36), (dx, 36 + dl), 1)
        try:
            font = pygame.font.SysFont("consolas", 12, bold=True)
            txt = font.render("EXIT", False, charcoal)
            surf.blit(txt, ((S - txt.get_width()) // 2, 15))
        except Exception:
            pass
        return _surface_to_rgba_bottom_up(surf)

    # 15: BR_ARROW_RIGHT (EXIT -->)
    layers.append(_make_exit_arrow_wall("right"))

    # 16: BR_EXIT_SIGN (crisp retro institutional backlit EXIT box)
    esurf = pygame.Surface((S, S), pygame.SRCALPHA)
    esurf.fill((28, 26, 24, 255))
    pygame.draw.rect(esurf, (62, 58, 52, 255), (2, 10, 60, 44), 2)
    pygame.draw.rect(esurf, (195, 28, 22, 255), (5, 13, 54, 38))
    pygame.draw.rect(esurf, (242, 102, 82, 255), (7, 15, 50, 34), 2)
    try:
        efont = pygame.font.SysFont("consolas", 20, bold=True)
        etxt = efont.render("EXIT", False, (255, 240, 228))
        esurf.blit(etxt, ((S - etxt.get_width()) // 2, 21))
    except Exception:
        pygame.draw.rect(esurf, (255, 232, 216, 255), (14, 24, 36, 16))
    layers.append(_surface_to_rgba_bottom_up(esurf))

    # 17: BR_PROP_WOOD (worn office laminate desk / crate)
    pw = np.zeros((S, S, 3), dtype=np.float32)
    pw[:] = (0.44, 0.36, 0.24)
    grain_x = _low_freq_noise(rng, S, 8) * 0.12
    pw -= grain_x[:, :, None]
    pw += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.08
    pw[(x < 3) | (x >= S - 3) | (y < 3) | (y >= S - 3)] *= 0.72
    pw[30:33, :] *= 0.68
    layers.append(_pack_rgba(pw))

    # 18: BR_ARROW_LEFT (<-- EXIT)
    layers.append(_make_exit_arrow_wall("left"))

    # 19: BR_EXIT_GATE (Dead-by-Daylight style heavy rusted industrial barred exit gate!)
    eg = np.zeros((S, S, 3), dtype=np.float32)
    eg[:] = (0.08, 0.09, 0.08)  # dark void behind gate bars
    bars = ((x % 8) < 3) | (y < 7) | (y >= 56) | ((y >= 29) & (y <= 34))
    eg[bars] = (0.30, 0.29, 0.26)
    rust_eg = _low_freq_noise(rng, S, 6)
    eg[bars & (rust_eg > 0.56)] = (0.44, 0.22, 0.13)
    # Industrial yellow/black hazard header along top bar
    for hx in range(S):
        if ((hx // 5) % 2) == 0:
            eg[57:62, hx] = (0.76, 0.62, 0.16)
        else:
            eg[57:62, hx] = (0.12, 0.12, 0.11)
    eg += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.06
    layers.append(_pack_rgba(eg))

    # 20: BR_GATE_SWITCH (DbD Exit Gate steel switch box + 3 glowing indicator lamps)
    gs = np.zeros((S, S, 3), dtype=np.float32)
    gs[:] = (0.24, 0.26, 0.25)
    gs[(x < 4) | (x >= 60) | (y < 4) | (y >= 60)] = (0.14, 0.15, 0.14)
    # 3 glowing crimson/amber indicator bulbs near top!
    for lx in (16, 32, 48):
        d = np.hypot(x - lx, y - 48)
        gs[d < 5.0] = (0.98, 0.24, 0.16)
        gs[d < 2.5] = (1.0, 0.78, 0.55)
    # Heavy metallic pull lever slot
    gs[12:36, 28:36] = (0.07, 0.07, 0.07)
    gs[18:24, 20:44] = (0.68, 0.20, 0.16)  # red lever handle
    gs += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.05
    layers.append(_pack_rgba(gs))

    # 21: BR_CAMERA_BODY (retro 90s matte-black/silver 35mm handheld flash camera)
    cb = np.zeros((S, S, 3), dtype=np.float32)
    cb[:] = (0.16, 0.16, 0.18)
    cb[46:64, :] = (0.60, 0.61, 0.58)  # brushed silver top plate
    cb[10:42, 22:42] = (0.08, 0.09, 0.11)  # viewfinder glass window
    cb[12:40, 24:40] = (0.12, 0.18, 0.24)
    cb[:, 4:16] *= 0.72  # textured rubber grip
    cb += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.05
    layers.append(_pack_rgba(cb))

    # 22: BR_STALKER_DARK (It Steals pitch-black crawler flesh with two eerie pale pinprick eyes!)
    sd = np.zeros((S, S, 3), dtype=np.float32)
    sd[:] = (0.04, 0.04, 0.05)
    sd += (rng.random((S, S, 1), dtype=np.float32)) * 0.04
    # Two stark glowing pale pinprick eyes (centered on head front UV!)
    for ex in (22, 42):
        de = np.hypot(x - ex, y - 36)
        sd[de < 4.5] = (0.85, 0.88, 0.94)
        sd[de < 2.2] = (1.0, 1.0, 1.0)
    layers.append(_pack_rgba(sd))

    return np.ascontiguousarray(np.stack(layers, axis=0), dtype=np.uint8)


def _make_slender_page(page_idx: int, rng: np.random.Generator) -> np.ndarray:
    """Create a unique 64x64 PS1 handwritten horror page texture."""
    S = TEX_SIZE
    surf = pygame.Surface((S, S), pygame.SRCALPHA)
    # Crumpled dirty off-white paper
    surf.fill((218, 210, 190, 255))

    # Creases & yellowed grime borders
    for _ in range(18):
        x0, y0 = int(rng.integers(0, S)), int(rng.integers(0, S))
        x1, y1 = x0 + int(rng.integers(-18, 18)), y0 + int(rng.integers(-18, 18))
        pygame.draw.line(surf, (194, 184, 164, 255), (x0, y0), (x1, y1), 1)
    pygame.draw.rect(surf, (152, 140, 122, 255), (0, 0, S, S), 2)

    ink = (22, 18, 18, 255)
    red_ink = (125, 22, 20, 255)

    try:
        f_sm = pygame.font.SysFont("consolas", 9, bold=True)
        f_md = pygame.font.SysFont("consolas", 11, bold=True)
    except Exception:
        f_sm = f_md = None

    if page_idx == 0:
        # "ALWAYS WATCHES / NO EYES" + Operator circle/X
        pygame.draw.circle(surf, ink, (32, 26), 11, 2)
        pygame.draw.line(surf, ink, (18, 12), (46, 40), 2)
        pygame.draw.line(surf, ink, (46, 12), (18, 40), 2)
        if f_sm:
            surf.blit(f_sm.render("ALWAYS", False, ink), (14, 42))
            surf.blit(f_sm.render("WATCHES", False, ink), (11, 51))
    elif page_idx == 1:
        # Tall faceless figure among vertical tree lines
        for tx in (8, 15, 48, 55):
            pygame.draw.line(surf, ink, (tx, 6), (tx, 46), 2)
        pygame.draw.circle(surf, ink, (32, 16), 5, 2)
        pygame.draw.line(surf, ink, (32, 21), (32, 42), 3)
        pygame.draw.line(surf, ink, (32, 24), (21, 38), 2)
        pygame.draw.line(surf, ink, (32, 24), (43, 38), 2)
        if f_sm:
            surf.blit(f_sm.render("DONT LOOK", False, ink), (7, 50))
    elif page_idx == 2:
        # Frantic "NO NO NO"
        for ry in range(6, 56, 11):
            if f_md:
                surf.blit(f_md.render("NO NO NO", False, ink), (5 + (ry % 4), ry))
        pygame.draw.line(surf, red_ink, (6, 8), (58, 56), 2)
    elif page_idx == 3:
        # "FOLLOWS" + giant silhouette behind small stick figure
        pygame.draw.circle(surf, ink, (24, 15), 6)
        pygame.draw.line(surf, ink, (24, 21), (24, 46), 4)
        pygame.draw.line(surf, ink, (24, 25), (12, 36), 2)
        pygame.draw.line(surf, ink, (24, 25), (36, 34), 2)
        pygame.draw.circle(surf, ink, (46, 34), 3)
        pygame.draw.line(surf, ink, (46, 37), (46, 46), 2)
        if f_sm:
            surf.blit(f_sm.render("FOLLOWS", False, ink), (12, 51))
    elif page_idx == 4:
        # Tangled dark tendrils + "CANT RUN"
        for i in range(10):
            ang = i * 0.62
            ex = int(32 + np.cos(ang) * 26)
            ey = int(28 + np.sin(ang) * 20)
            pygame.draw.line(surf, ink, (32, 28), (ex, ey), 2)
        pygame.draw.circle(surf, ink, (32, 28), 6)
        if f_sm:
            surf.blit(f_sm.render("CANT RUN", False, ink), (9, 51))
    elif page_idx == 5:
        # Crossed-out blank head + "LEAVE ME"
        pygame.draw.ellipse(surf, ink, (18, 8, 28, 34), 2)
        pygame.draw.line(surf, ink, (14, 10), (50, 42), 2)
        pygame.draw.line(surf, ink, (50, 10), (14, 42), 2)
        if f_sm:
            surf.blit(f_sm.render("LEAVE ME", False, ink), (9, 49))
    elif page_idx == 6:
        # Red stain smear + "HELP ME"
        pygame.draw.circle(surf, red_ink, (44, 22), 11)
        pygame.draw.circle(surf, red_ink, (38, 30), 7)
        pygame.draw.line(surf, red_ink, (44, 30), (46, 48), 3)
        if f_md:
            surf.blit(f_md.render("HELP", False, ink), (8, 12))
            surf.blit(f_md.render("ME", False, ink), (12, 26))
        if f_sm:
            surf.blit(f_sm.render("IT IS HERE", False, ink), (5, 50))
    else:
        # Page 8: Giant eye / Operator + "BEHIND YOU"
        pygame.draw.ellipse(surf, ink, (8, 14, 48, 24), 2)
        pygame.draw.circle(surf, red_ink, (32, 26), 8)
        pygame.draw.circle(surf, ink, (32, 26), 4)
        if f_sm:
            surf.blit(f_sm.render("BEHIND YOU", False, ink), (4, 48))

    return _surface_to_rgba_bottom_up(surf)


def build_forest_textures() -> np.ndarray:
    """Returns uint8 array of shape (21, 64, 64, 4) for Dark Woods (PS1 Silent Hill / Slender style)."""
    rng = np.random.default_rng(199910)
    S = TEX_SIZE
    y, x = np.mgrid[0:S, 0:S]
    layers = []

    # 0: FOR_GROUND (mud, dead pine needles, patchy dark moss)
    n1 = _low_freq_noise(rng, S, 6)
    n2 = _low_freq_noise(rng, S, 16)
    g = np.zeros((S, S, 3), dtype=np.float32)
    g[:] = (0.19, 0.21, 0.13)
    g += n1[:, :, None] * np.array([0.07, 0.05, 0.02])
    g -= n2[:, :, None] * np.array([0.06, 0.04, 0.03])
    # Scattered dead pine needles / twigs
    needles = (rng.random((S, S), dtype=np.float32) > 0.88).astype(np.float32)
    g += needles[:, :, None] * np.array([0.11, 0.08, 0.03])
    g += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.08
    layers.append(_pack_rgba(g))

    # 1: FOR_TRAIL (subtle sparse damp dark gravel blended into forest floor — NOT an obvious bright road!)
    tr = np.zeros((S, S, 3), dtype=np.float32)
    tr[:] = (0.18, 0.19, 0.14)
    tr -= _low_freq_noise(rng, S, 5)[:, :, None] * 0.05
    # Sparse scattered damp grey-brown gravel chips (~10% density)
    pebble_r = rng.random((S, S), dtype=np.float32)
    pebbles_hi = (pebble_r > 0.93).astype(np.float32)
    pebbles_lo = ((pebble_r > 0.87) & (pebble_r <= 0.93)).astype(np.float32)
    tr += pebbles_hi[:, :, None] * np.array([0.11, 0.10, 0.09])
    tr += pebbles_lo[:, :, None] * np.array([0.05, 0.04, 0.03])
    tr += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.05
    layers.append(_pack_rgba(tr))

    # 2: FOR_BARK (rough dark furrowed vertical pine bark)
    bk = np.zeros((S, S, 3), dtype=np.float32)
    bk[:] = (0.24, 0.19, 0.15)
    # Vertical ridges
    ridge = np.sin(x * 0.85 + _low_freq_noise(rng, S, 8) * 3.5) * 0.08
    bk += ridge[:, :, None]
    bk += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.09
    # Dark cracks
    bk[(x % 7 == 0) & (rng.random((S, S)) > 0.35)] *= 0.55
    layers.append(_pack_rgba(bk))

    # 3: FOR_PINE_FOLIAGE (alpha-cutout jagged dark evergreen pine boughs)
    pf = np.zeros((S, S, 3), dtype=np.float32)
    pf[:] = (0.10, 0.17, 0.11)
    pf += _low_freq_noise(rng, S, 8)[:, :, None] * np.array([0.04, 0.07, 0.04])
    pf += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.08
    # Ragged bottom edge (y near 0) so pine skirt looks jagged & organic
    x1d = np.arange(S, dtype=np.float32)
    edge_h = 8.0 + np.sin(x1d * 0.9) * 5.0 + np.cos(x1d * 2.3) * 4.0 + rng.random((S,)) * 5.0
    alpha = (y > edge_h[None, :]).astype(np.float32)
    # Occasional gaps near bottom boughs
    gaps = (y < 22) & (rng.random((S, S)) > 0.72)
    alpha[gaps] = 0.0
    layers.append(_pack_rgba(pf, alpha))

    # 4: FOR_WOOD_PLANK (rotting weathered cabin timber planks)
    wp = np.zeros((S, S, 3), dtype=np.float32)
    wp[:] = (0.31, 0.25, 0.19)
    plank_id = y // 16
    plank_shift = ((plank_id % 2) * 24)
    plank_tint = (plank_id * 0.03 - 0.04)[:, :]
    wp += plank_tint[:, :, None]
    wp -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.10
    wp += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.07
    # Horizontal & vertical plank gaps
    wp[(y % 16) == 0] = (0.06, 0.05, 0.04)
    wp[((x + plank_shift) % 48) == 0] = (0.07, 0.06, 0.05)
    layers.append(_pack_rgba(wp))

    # 5: FOR_CONCRETE (mossy cracked washhouse / ruin concrete blocks)
    fc = np.zeros((S, S, 3), dtype=np.float32)
    fc[:] = (0.43, 0.44, 0.41)
    moss = np.clip((26.0 - y) / 26.0, 0.0, 1.0) * _low_freq_noise(rng, S, 6)
    fc += moss[:, :, None] * np.array([-0.10, 0.05, -0.09])
    fc -= _low_freq_noise(rng, S, 5)[:, :, None] * 0.12
    fc += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.09
    rshift = ((y // 8) % 2) * 8
    fc[((y % 8) == 0) | (((x + rshift) % 16) == 0)] *= 0.74
    layers.append(_pack_rgba(fc))

    # 6: FOR_RUST_METAL (rusted corrugated iron & oil tank plates)
    rm = np.zeros((S, S, 3), dtype=np.float32)
    rm[:] = (0.30, 0.28, 0.27)
    corrug = np.sin(x * 1.05) * 0.05
    rust = _low_freq_noise(rng, S, 6)
    rm += corrug[:, :, None]
    rm += np.clip(rust - 0.35, 0.0, 1.0)[:, :, None] * np.array([0.36, 0.11, -0.05])
    rm += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.08
    rm[(y % 32) == 0] *= 0.6
    layers.append(_pack_rgba(rm))

    # 7: FOR_WASH_TILE (dirty cracked Slender bathroom tile)
    wt = np.zeros((S, S, 3), dtype=np.float32)
    wt[:] = (0.64, 0.67, 0.62)
    wt -= _low_freq_noise(rng, S, 5)[:, :, None] * 0.20
    wt += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.07
    wt[((x % 8) == 0) | ((y % 8) == 0)] = (0.24, 0.25, 0.22)
    layers.append(_pack_rgba(wt))

    # 8: FOR_FENCE (alpha-cutout rusted chain-link perimeter fence)
    fn = np.zeros((S, S, 3), dtype=np.float32)
    fn[:] = (0.29, 0.25, 0.22)
    fn += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.08
    diag1 = ((x + y) % 8) <= 1
    diag2 = ((x - y) % 8) <= 1
    top_rail = (y >= S - 4) | (y <= 2)
    post = (x < 3) | (x >= S - 3)
    f_alpha = (diag1 | diag2 | top_rail | post).astype(np.float32)
    fn[top_rail | post] = (0.24, 0.22, 0.20)
    layers.append(_pack_rgba(fn, f_alpha))

    # 9: FOR_TRUCK (faded rusted dark-red truck sheet metal)
    tk = np.zeros((S, S, 3), dtype=np.float32)
    tk[:] = (0.44, 0.16, 0.14)
    tk_rust = _low_freq_noise(rng, S, 6)
    tk += (tk_rust > 0.58)[:, :, None] * np.array([0.04, 0.08, 0.04])
    tk -= (tk_rust < 0.35)[:, :, None] * 0.12
    tk += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.08
    # Dark panel seams & rusted wheel-trim line
    tk[0:6, :] = (0.14, 0.13, 0.12)
    tk[30:32, :] *= 0.6
    layers.append(_pack_rgba(tk))

    # 10..17: 8 Unique Hand-Scrawled Cursed Pages
    for i in range(8):
        layers.append(_make_slender_page(i, rng))

    # 18: FOR_ENTITY_BODY (pitch-dark tattered suit fabric with eerie static threads)
    eb = np.zeros((S, S, 3), dtype=np.float32)
    eb[:] = (0.05, 0.05, 0.06)
    eb += (rng.random((S, S, 1), dtype=np.float32)) * 0.05
    # Subtle pale shirt/tie V near center top
    shirt = (y > 40) & (np.abs(x - 32) < (y - 38) * 0.45)
    eb[shirt] = (0.58, 0.58, 0.55)
    tie = (y > 32) & (np.abs(x - 32) <= 2)
    eb[tie] = (0.08, 0.03, 0.03)
    layers.append(_pack_rgba(eb))

    # 19: FOR_ENTITY_HEAD (uncanny pale stretched featureless PS1 horror face)
    eh = np.zeros((S, S, 3), dtype=np.float32)
    eh[:] = (0.82, 0.80, 0.76)
    eh -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.12
    eh += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.07
    # Faint sunken featureless eye hollows (creepy Silent Hill / Slender uncanny valley)
    d_left = np.hypot((x - 22) * 1.1, (y - 36) * 1.4)
    d_right = np.hypot((x - 42) * 1.1, (y - 36) * 1.4)
    hollow = np.clip(1.0 - np.minimum(d_left, d_right) / 8.5, 0.0, 1.0)
    eh -= hollow[:, :, None] * 0.24
    # Chin shadow
    eh[0:10, :] *= 0.82
    layers.append(_pack_rgba(eh))

    # 20: FOR_BEACON (glowing crimson warning beacon lamp)
    bc = np.zeros((S, S, 3), dtype=np.float32)
    dist_c = np.hypot(x - 32, y - 32) / 32.0
    bc[:, :, 0] = np.clip(1.0 - dist_c * 0.35, 0.4, 1.0)
    bc[:, :, 1] = np.clip(0.32 - dist_c * 0.30, 0.04, 0.35)
    bc[:, :, 2] = np.clip(0.22 - dist_c * 0.20, 0.03, 0.25)
    layers.append(_pack_rgba(bc))

    return np.ascontiguousarray(np.stack(layers, axis=0), dtype=np.uint8)


def build_house_textures() -> np.ndarray:
    """Returns uint8 array of shape (24, 64, 64, 4) for Tape 03: The House (Puppet Combo PS1 style)."""
    rng = np.random.default_rng(19841013)
    S = TEX_SIZE
    y, x = np.mgrid[0:S, 0:S]
    layers = []

    # 0: HS_WOOD_FLOOR (dark creaky hardwood floorboards)
    wf = np.zeros((S, S, 3), dtype=np.float32)
    plank_id = y // 8
    wf[:] = (0.34, 0.22, 0.14)
    wf += (((plank_id * 17) % 5) * 0.018 - 0.035)[:, :, None]
    wf += np.sin(x * 0.35 + _low_freq_noise(rng, S, 8) * 3.0)[:, :, None] * 0.035
    wf -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.09
    wf += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.06
    wf[(y % 8) == 0] *= 0.45
    wf[((x + (plank_id % 2) * 28) % 48) == 0] *= 0.50
    layers.append(_pack_rgba(wf))

    # 1: HS_CARPET (worn dark burgundy suburban carpet)
    cp = np.zeros((S, S, 3), dtype=np.float32)
    cp[:] = (0.34, 0.16, 0.17)
    cp -= _low_freq_noise(rng, S, 5)[:, :, None] * 0.11
    cp += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.11
    layers.append(_pack_rgba(cp))

    # 2: HS_CONCRETE (oil-stained basement Garage / Gym concrete)
    cn = np.zeros((S, S, 3), dtype=np.float32)
    cn[:] = (0.36, 0.37, 0.36)
    cn -= _low_freq_noise(rng, S, 5)[:, :, None] * 0.14
    cn += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.10
    cn[(x == 0) | (y == 0)] *= 0.65
    layers.append(_pack_rgba(cn))

    # 3: HS_GARAGE_DOOR (iconic R6 House white paneled sectional garage door)
    gd = np.zeros((S, S, 3), dtype=np.float32)
    gd[:] = (0.76, 0.77, 0.75)
    gd -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.12
    gd += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.05
    # Horizontal sectional joints every 16px
    gd[(y % 16) == 0] = (0.28, 0.29, 0.28)
    # Recessed rectangular raised panels
    px_m = x % 16
    py_m = y % 16
    panel_edge = ((px_m == 2) | (px_m == 13)) & (py_m >= 3) & (py_m <= 12)
    panel_edge |= ((py_m == 3) | (py_m == 12)) & (px_m >= 2) & (px_m <= 13)
    gd[panel_edge] *= 0.78
    # Ground grime along bottom
    gd[0:6, :] *= 0.72
    layers.append(_pack_rgba(gd))

    # 4: HS_WALL_MAIN (dim vintage striped/floral suburban wallpaper + dark wood trim)
    wm = np.zeros((S, S, 3), dtype=np.float32)
    wm[:] = (0.58, 0.54, 0.45)
    wm -= (((x // 6) % 2) == 0).astype(np.float32)[:, :, None] * 0.055
    wm -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.12
    wm += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.06
    wm[0:6, :] = (0.26, 0.18, 0.11)  # wooden baseboard
    wm[61:64, :] = (0.34, 0.30, 0.25)  # crown molding
    layers.append(_pack_rgba(wm))

    # 5: HS_WALL_KIDS (iconic R6 House Kids Bedroom faded red/yellow painted wall)
    wk = np.zeros((S, S, 3), dtype=np.float32)
    wk[0:26, :] = (0.56, 0.24, 0.20)   # lower dusty red paint
    wk[26:29, :] = (0.76, 0.72, 0.62)  # white chair rail
    wk[29:64, :] = (0.68, 0.60, 0.34)  # upper faded mustard-yellow
    wk -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.12
    wk += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.07
    wk[0:5, :] = (0.28, 0.22, 0.16)
    layers.append(_pack_rgba(wk))

    # 6: HS_WALL_CONST (iconic R6 Construction Room unfinished drywall & wooden studs)
    wc = np.zeros((S, S, 3), dtype=np.float32)
    wc[:] = (0.48, 0.47, 0.43)  # raw unfinished drywall
    studs = ((x % 16) < 4) | (y < 4) | (y >= 60)
    wc[studs] = (0.46, 0.33, 0.20)  # timber studs
    wc[(x % 16) == 0] *= 0.65
    wc -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.11
    wc += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.08
    layers.append(_pack_rgba(wc))

    # 7: HS_TILE (Bathroom & Laundry grimy ceramic tile)
    tl = np.zeros((S, S, 3), dtype=np.float32)
    tl[:] = (0.60, 0.64, 0.63)
    tl -= _low_freq_noise(rng, S, 5)[:, :, None] * 0.16
    tl += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.06
    tl[((x % 8) == 0) | ((y % 8) == 0)] = (0.26, 0.29, 0.28)
    layers.append(_pack_rgba(tl))

    # 8: HS_CEILING (dim textured plaster ceiling)
    cl = np.zeros((S, S, 3), dtype=np.float32)
    cl[:] = (0.56, 0.54, 0.49)
    cl -= _low_freq_noise(rng, S, 5)[:, :, None] * 0.11
    cl += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.08
    layers.append(_pack_rgba(cl))

    # 9: HS_DOOR_WOOD (paneled wooden interior door with brass handle)
    dw = np.zeros((S, S, 3), dtype=np.float32)
    dw[:] = (0.38, 0.25, 0.15)
    dw -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.10
    dw += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.06
    # Outer door stile/rail frame + 2 inset panels
    dw[(x < 4) | (x >= 60) | (y < 4) | (y >= 60)] *= 0.72
    p_bot = (x >= 10) & (x <= 53) & (y >= 8) & (y <= 26)
    p_top = (x >= 10) & (x <= 53) & (y >= 34) & (y <= 54)
    dw[p_bot | p_top] *= 0.84
    # Brass doorknob on right edge
    dw[27:32, 52:57] = (0.76, 0.62, 0.26)
    layers.append(_pack_rgba(dw))

    # 10: HS_DOOR_CLOSET (see-through louvered slatted hiding closet door with alpha-cutout peek slits!)
    dc = np.zeros((S, S, 3), dtype=np.float32)
    dc[:] = (0.44, 0.34, 0.24)
    dc_alpha = np.ones((S, S), dtype=np.float32)
    # Horizontal louver slats across crouched & standing eye levels (y: 14..56), split by center stile!
    in_louver_panel = (x >= 9) & (x <= 54) & ~((x >= 30) & (x <= 33)) & (y >= 14) & (y <= 56)
    slit_gap = in_louver_panel & ((y % 5) == 1)
    slat_shadow = in_louver_panel & ((y % 5) == 0)
    dc[slat_shadow] = (0.20, 0.14, 0.09)
    dc_alpha[slit_gap] = 0.0  # Real alpha-cutout slits you can peek through while hiding!
    dc[(x < 5) | (x >= 59) | (y < 5) | (y >= 59)] *= 0.72
    dc[28:33, 53:57] = (0.76, 0.62, 0.26)
    dc += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.05
    layers.append(_pack_rgba(dc, dc_alpha))

    # 11: HS_FRONT_DOOR (heavy dark mahogany front exit door with deadbolt & upper glass)
    fd = np.zeros((S, S, 3), dtype=np.float32)
    fd[:] = (0.30, 0.14, 0.10)
    fd -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.09
    fd += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.05
    # Moonlit glass transom near top
    glass = (x >= 14) & (x <= 50) & (y >= 40) & (y <= 56)
    fd[glass] = (0.18, 0.25, 0.38)
    fd[glass & ((x == 32) | (y == 48))] = (0.20, 0.10, 0.08)
    # Heavy brass deadbolt & lockplate
    fd[26:36, 48:56] = (0.82, 0.68, 0.28)
    fd[(x < 4) | (x >= 60)] *= 0.65
    layers.append(_pack_rgba(fd))

    # 12: HS_WINDOW_NIGHT (moonlit midnight blue glass + wooden cross mullions)
    wn = np.zeros((S, S, 3), dtype=np.float32)
    grad = (y / float(S))[:, :, None]
    wn[:] = (0.09, 0.14, 0.24) + grad * np.array([0.07, 0.10, 0.18])
    wn += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.04
    frame = (x < 5) | (x >= 59) | (y < 5) | (y >= 59) | ((x >= 30) & (x <= 33)) | ((y >= 30) & (y <= 33))
    wn[frame] = (0.22, 0.18, 0.14)
    layers.append(_pack_rgba(wn))

    # 13: HS_COUCH (worn dark olive/brown 90s sofa fabric)
    co = np.zeros((S, S, 3), dtype=np.float32)
    co[:] = (0.30, 0.27, 0.20)
    weave = (((x + y) % 2) == 0).astype(np.float32) * 0.05
    co -= weave[:, :, None]
    co -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.10
    co += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.07
    layers.append(_pack_rgba(co))

    # 14: HS_POOL_FELT (iconic R6 Billiard Room green pool table felt + dark wood border)
    pf = np.zeros((S, S, 3), dtype=np.float32)
    pf[:] = (0.12, 0.40, 0.22)
    pf += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.06
    pf[(x < 5) | (x >= 59) | (y < 5) | (y >= 59)] = (0.30, 0.17, 0.10)
    # Corner pockets
    for px0, py0 in ((5, 5), (58, 5), (5, 58), (58, 58)):
        pf[np.hypot(x - px0, y - py0) < 4.5] = (0.04, 0.04, 0.04)
    layers.append(_pack_rgba(pf))

    # 15: HS_WOOD_FURN (varnished furniture wood for tables, stairs, desks, railings)
    fn = np.zeros((S, S, 3), dtype=np.float32)
    fn[:] = (0.36, 0.23, 0.13)
    fn += np.sin(y * 0.45 + _low_freq_noise(rng, S, 6) * 2.5)[:, :, None] * 0.04
    fn -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.09
    fn += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.06
    layers.append(_pack_rgba(fn))

    # 16: HS_BED_QUILT (muted plaid suburban bed quilt)
    bq = np.zeros((S, S, 3), dtype=np.float32)
    bq[:] = (0.34, 0.36, 0.44)
    bq[(x % 16) < 3] = (0.48, 0.24, 0.22)
    bq[(y % 16) < 3] = (0.48, 0.24, 0.22)
    bq[((x % 16) == 8) | ((y % 16) == 8)] *= 0.72
    bq += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.07
    layers.append(_pack_rgba(bq))

    # 17: HS_SUV_METAL (dark slate-blue parked Garage SUV)
    sv = np.zeros((S, S, 3), dtype=np.float32)
    sv[:] = (0.18, 0.22, 0.28)
    sv[0:10, :] = (0.10, 0.10, 0.11)  # bumper
    sv[44:60, 8:56] = (0.09, 0.12, 0.17)  # tinted window
    sv += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.06
    layers.append(_pack_rgba(sv))

    # 18: HS_LIGHTER_METAL (brushed scratched chrome/steel Zippo metal lighter)
    lm = np.zeros((S, S, 3), dtype=np.float32)
    lm[:] = (0.68, 0.69, 0.66)
    # Brushed horizontal sheen & metallic scratches
    lm += np.sin(x * 0.16)[:, :, None] * 0.14
    lm += (rng.random((S, 1, 1), dtype=np.float32) - 0.5) * 0.10
    lm += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.06
    lm[(x < 2) | (x >= 62) | (y < 2) | (y >= 62)] *= 0.62
    layers.append(_pack_rgba(lm))

    # 19: HS_FLAME (alpha-cutout bright Zippo orange-yellow-white teardrop flame!)
    fl = np.zeros((S, S, 3), dtype=np.float32)
    fx = (x - 32.0) / 16.0
    fy = (y - 24.0) / 28.0
    # Teardrop shape narrower at top (y near 56), rounded at bottom (y near 10)
    width_mod = np.clip(1.15 - fy * 0.72, 0.18, 1.35)
    r_flame = np.hypot(fx / width_mod, fy)
    f_alpha = (r_flame < 0.92).astype(np.float32)
    # White-hot inner core -> bright gold -> warm orange tip
    core = np.clip(1.0 - r_flame * 1.15, 0.0, 1.0)
    fl[:, :, 0] = 1.0
    fl[:, :, 1] = np.clip(0.38 + core * 0.62, 0.0, 1.0)
    fl[:, :, 2] = np.clip(core * 0.85 - 0.15, 0.0, 1.0)
    layers.append(_pack_rgba(fl, f_alpha))

    # 20: HS_STALKER_COAT (Jason-style heavy dark grimy work jacket & stained overalls)
    sc = np.zeros((S, S, 3), dtype=np.float32)
    sc[:] = (0.14, 0.15, 0.12)
    grime_s = _low_freq_noise(rng, S, 6)
    sc -= grime_s[:, :, None] * 0.07
    # Dried rust/blood splatters on dark canvas work jacket
    stain_m = (grime_s > 0.68) & (y < 42)
    sc[stain_m] = (0.24, 0.08, 0.07)
    sc[:, 30:34] *= 0.65  # jacket center seam
    sc += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.06
    layers.append(_pack_rgba(sc))

    # 21: HS_ROBE_BLACK (tattered black Ghostface hooded robe fabric with deep drapery folds)
    rb = np.zeros((S, S, 3), dtype=np.float32)
    rb[:] = (0.06, 0.06, 0.075)
    fold = np.sin(x * 0.42 + _low_freq_noise(rng, S, 6) * 2.4) * 0.035
    rb += fold[:, :, None]
    rb += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.035
    layers.append(_pack_rgba(rb))

    # 22: HS_MACHETE (glinting silver Ghostface hunting knife blade)
    mc = np.zeros((S, S, 3), dtype=np.float32)
    mc[:] = (0.64, 0.66, 0.70)
    mc[:, 0:16] = (0.90, 0.92, 0.95)  # bright honed blade edge
    mc -= _low_freq_noise(rng, S, 8)[:, :, None] * 0.14
    mc += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.06
    layers.append(_pack_rgba(mc))

    # 23: HS_ITEM_KEY (bright brass/crimson escape item glint)
    ik = np.zeros((S, S, 3), dtype=np.float32)
    ik[:] = (0.86, 0.72, 0.26)
    ik[(y % 12) < 3] = (0.74, 0.22, 0.18)
    ik += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.08
    layers.append(_pack_rgba(ik))

    # 24: HS_LAMP_GLOW (warm pleated amber nightlight / table lampshade glow)
    lg = np.zeros((S, S, 3), dtype=np.float32)
    lg[:] = (0.98, 0.76, 0.38)
    lg -= (((x // 4) % 2) == 0).astype(np.float32)[:, :, None] * 0.09  # vintage pleated shade ribs
    lg[0:4, :] = (0.52, 0.34, 0.14)
    lg[60:64, :] = (0.52, 0.34, 0.14)
    layers.append(_pack_rgba(lg))

    return np.ascontiguousarray(np.stack(layers, axis=0), dtype=np.uint8)


def build_hub_textures() -> np.ndarray:
    """Returns uint8 array of shape (20, 64, 64, 4) for the 3D 90s-2000s Suburban Bedroom Hub."""
    rng = np.random.default_rng(19980915)
    S = TEX_SIZE
    y, x = np.mgrid[0:S, 0:S]
    layers = []

    # 0: HUB_CARPET (cozy worn 90s bedroom beige/taupe carpet)
    hc = np.zeros((S, S, 3), dtype=np.float32)
    hc[:] = (0.46, 0.42, 0.36)
    hc -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.09
    hc += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.10
    layers.append(_pack_rgba(hc))

    # 1: HUB_RUG (retro 90s burgundy/teal geometric rug)
    hr = np.zeros((S, S, 3), dtype=np.float32)
    hr[:] = (0.44, 0.19, 0.20)
    border = (x < 6) | (x >= 58) | (y < 6) | (y >= 58)
    inner = ((x >= 10) & (x <= 53) & ((y == 10) | (y == 53))) | ((y >= 10) & (y <= 53) & ((x == 10) | (x == 53)))
    hr[border] = (0.20, 0.34, 0.36)
    hr[inner] = (0.74, 0.62, 0.34)
    hr += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.08
    layers.append(_pack_rgba(hr))

    # 2: HUB_WALL (late-90s suburban bedroom muted striped wallpaper + wood wainscot)
    hw = np.zeros((S, S, 3), dtype=np.float32)
    hw[:] = (0.56, 0.58, 0.54)
    hw -= (((x // 6) % 2) == 0).astype(np.float32)[:, :, None] * 0.05
    # Wood paneling on bottom third
    hw[0:20, :] = (0.38, 0.26, 0.16)
    hw[0:20, (x[0] % 8) == 0] *= 0.72
    hw[20:22, :] = (0.26, 0.18, 0.11)
    hw -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.08
    hw += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.05
    layers.append(_pack_rgba(hw))

    # 3: HUB_CEIL
    hcl = np.zeros((S, S, 3), dtype=np.float32)
    hcl[:] = (0.68, 0.65, 0.60)
    hcl += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.06
    layers.append(_pack_rgba(hcl))

    # 4: HUB_WOOD (warm oak TV stand, desk, door, window trim)
    wd = np.zeros((S, S, 3), dtype=np.float32)
    wd[:] = (0.44, 0.28, 0.16)
    wd += np.sin(y * 0.5 + _low_freq_noise(rng, S, 6) * 2.4)[:, :, None] * 0.045
    wd -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.08
    wd += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.05
    layers.append(_pack_rgba(wd))

    # 5: HUB_QUILT (nostalgic 90s blue/red plaid blanket)
    qt = np.zeros((S, S, 3), dtype=np.float32)
    qt[:] = (0.24, 0.30, 0.44)
    qt[(x % 16) < 4] = (0.52, 0.22, 0.20)
    qt[(y % 16) < 4] = (0.52, 0.22, 0.20)
    qt[((x % 16) == 9) | ((y % 16) == 9)] = (0.68, 0.62, 0.46)
    qt += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.06
    layers.append(_pack_rgba(qt))

    # 6: HUB_COUCH (comfy worn 90s maroon/brown armchair fabric)
    ch = np.zeros((S, S, 3), dtype=np.float32)
    ch[:] = (0.38, 0.23, 0.22)
    ch -= (((x + y) % 2) == 0).astype(np.float32)[:, :, None] * 0.05
    ch -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.09
    ch += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.06
    layers.append(_pack_rgba(ch))

    # 7: HUB_TV_CASE (dark charcoal CRT television / VCR plastic housing)
    tc = np.zeros((S, S, 3), dtype=np.float32)
    tc[:] = (0.16, 0.17, 0.19)
    tc += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.04
    # VCR tape slot & tiny red LED dot
    tc[26:36, 10:46] = (0.06, 0.06, 0.07)
    tc[29:33, 52:56] = (0.85, 0.18, 0.15)
    layers.append(_pack_rgba(tc))

    # 8: HUB_TV_SCREEN (glowing retro CRT blue-black AV-1 VCR screen!)
    tvs = pygame.Surface((S, S), pygame.SRCALPHA)
    tvs.fill((22, 42, 92, 255))
    pygame.draw.rect(tvs, (14, 24, 58, 255), (0, 0, S, S), 4)
    for sy in range(4, S - 4, 4):
        pygame.draw.line(tvs, (16, 30, 70, 255), (4, sy), (S - 4, sy))
    try:
        tf = pygame.font.SysFont("consolas", 11, bold=True)
        tvs.blit(tf.render("AV-1", False, (150, 245, 165)), (8, 8))
        tvs.blit(tf.render("PLAY", False, (235, 240, 245)), (14, 26))
        tvs.blit(tf.render("VHS", False, (220, 210, 140)), (20, 42))
    except Exception:
        pass
    layers.append(_surface_to_rgba_bottom_up(tvs))

    # 9: HUB_VHS_BOX (cardboard box with black marker "VHS TAPES")
    bx = pygame.Surface((S, S), pygame.SRCALPHA)
    bx.fill((142, 112, 74, 255))
    pygame.draw.rect(bx, (98, 74, 46, 255), (0, 0, S, S), 3)
    pygame.draw.line(bx, (112, 86, 54, 255), (0, 16), (S, 16), 2)
    try:
        bf = pygame.font.SysFont("consolas", 12, bold=True)
        bx.blit(bf.render("VHS", False, (26, 22, 18)), (18, 22))
        bx.blit(bf.render("TAPES", False, (26, 22, 18)), (11, 38))
    except Exception:
        pass
    layers.append(_surface_to_rgba_bottom_up(bx))

    # 10..12: Consistent Hue-Coded VHS Cassette Covers (Backrooms=Yellow, Slender=Blue, House=Purple!)
    tape_defs = [
        ((222, 190, 62),  "01", "LEVEL 0"),
        ((48, 110, 206),  "02", "WOODS"),
        ((134, 58, 194),  "03", "HOUSE"),
    ]
    for col_bg, num_s, lbl_s in tape_defs:
        ts = pygame.Surface((S, S), pygame.SRCALPHA)
        ts.fill((24, 24, 28, 255))
        pygame.draw.rect(ts, (*col_bg, 255), (5, 10, 54, 44))
        pygame.draw.rect(ts, (230, 226, 214, 255), (9, 16, 46, 32))
        try:
            f1 = pygame.font.SysFont("consolas", 10, bold=True)
            ts.blit(f1.render(num_s, False, (24, 22, 22)), (24, 18))
            ts.blit(f1.render(lbl_s, False, (24, 22, 22)), (11, 32))
        except Exception:
            pass
        layers.append(_surface_to_rgba_bottom_up(ts))

    # 13: HUB_POSTER_1 (Retro 90s VHS Horror Wall Poster)
    p1 = pygame.Surface((S, S), pygame.SRCALPHA)
    p1.fill((22, 18, 30, 255))
    pygame.draw.rect(p1, (165, 36, 32, 255), (4, 4, 56, 56), 2)
    pygame.draw.circle(p1, (215, 198, 120, 255), (32, 34), 14)
    pygame.draw.rect(p1, (14, 12, 18, 255), (27, 26, 10, 28))
    try:
        pf = pygame.font.SysFont("consolas", 10, bold=True)
        p1.blit(pf.render("DEAD", False, (230, 55, 45)), (17, 7))
        p1.blit(pf.render("SIGNAL", False, (235, 230, 215)), (11, 49))
    except Exception:
        pass
    layers.append(_surface_to_rgba_bottom_up(p1))

    # 14: HUB_POSTER_2 (Retro 90s Midnight Slasher Poster)
    p2 = pygame.Surface((S, S), pygame.SRCALPHA)
    p2.fill((16, 26, 34, 255))
    pygame.draw.rect(p2, (110, 156, 165, 255), (4, 4, 56, 56), 2)
    pygame.draw.polygon(p2, (12, 14, 18, 255), [(8, 56), (32, 18), (56, 56)])
    pygame.draw.circle(p2, (235, 92, 64, 255), (32, 22), 7)
    try:
        pf = pygame.font.SysFont("consolas", 10, bold=True)
        p2.blit(pf.render("OCT 98", False, (240, 200, 110)), (12, 46))
    except Exception:
        pass
    layers.append(_surface_to_rgba_bottom_up(p2))

    # 15: HUB_WINDOW_GLASS (alpha-cutout framed wooden window mullions — transparent center!)
    wg = np.zeros((S, S, 3), dtype=np.float32)
    wg[:] = (0.34, 0.24, 0.16)
    mullion = (x < 4) | (x >= 60) | (y < 4) | (y >= 60) | ((x >= 30) & (x <= 33)) | ((y >= 30) & (y <= 33))
    alpha_w = mullion.astype(np.float32)
    layers.append(_pack_rgba(wg, alpha_w))

    # 16: HUB_SKY_DUSK (nostalgic twilight dusk sky: deep indigo top -> mauve -> warm orange sunset!)
    sk = np.zeros((S, S, 3), dtype=np.float32)
    t_h = y / float(S - 1)  # 0 = horizon (bottom), 1 = zenith (top)
    # 3-stop dusk palette: horizon burnt peach -> mid twilight purple -> top deep indigo
    c_hor = np.array([0.88, 0.44, 0.26], dtype=np.float32)
    c_mid = np.array([0.36, 0.22, 0.42], dtype=np.float32)
    c_top = np.array([0.09, 0.09, 0.21], dtype=np.float32)
    lo = np.clip(t_h / 0.45, 0.0, 1.0)[:, :, None]
    hi = np.clip((t_h - 0.45) / 0.55, 0.0, 1.0)[:, :, None]
    sk = np.where(t_h[:, :, None] < 0.45, c_hor * (1.0 - lo) + c_mid * lo, c_mid * (1.0 - hi) + c_top * hi)
    # Faint dusk cloud bands near horizon
    cloud = _low_freq_noise(rng, S, 6)
    sk += (cloud > 0.58)[:, :, None] * np.array([0.10, 0.04, 0.02]) * (1.0 - t_h[:, :, None])
    layers.append(_pack_rgba(sk))

    # 17: HUB_NEIGHBOR_WALL (suburban clapboard house siding with warm lit dusk windows!)
    nw = np.zeros((S, S, 3), dtype=np.float32)
    nw[:] = (0.58, 0.56, 0.52)
    nw[(y % 6) == 0] *= 0.80  # horizontal clapboard siding
    # Two glowing amber neighbor windows!
    w1 = (x >= 10) & (x <= 24) & (y >= 26) & (y <= 46)
    w2 = (x >= 40) & (x <= 54) & (y >= 26) & (y <= 46)
    nw[w1 | w2] = (0.98, 0.78, 0.36)
    nw[(w1 | w2) & ((x == 17) | (x == 47) | (y == 36))] = (0.28, 0.24, 0.20)
    nw += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.05
    layers.append(_pack_rgba(nw))

    # 18: HUB_ROOF_ROAD (dark suburban asphalt street / roof shingles)
    rr = np.zeros((S, S, 3), dtype=np.float32)
    rr[:] = (0.18, 0.18, 0.21)
    rr += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.08
    rr[(y == 31) | (y == 32)] = (0.54, 0.46, 0.24)  # subtle faded center road stripe
    layers.append(_pack_rgba(rr))

    # 19: HUB_LAWN_LAMP (warm glowing amber dusk lamp / evening lawn grass — upper half warm glow, lower lawn)
    ll = np.zeros((S, S, 3), dtype=np.float32)
    ll[0:32, :] = (0.16, 0.26, 0.15)  # dusk evening grass (v = 0..0.5)
    ll[0:32, :] += (rng.random((32, S, 1), dtype=np.float32) - 0.5) * 0.07
    ll[32:64, :] = (1.00, 0.80, 0.42)  # warm glowing amber lampshade / streetlight (v = 0.5..1.0)
    ll[32:64, :] -= np.abs(y[32:64] - 48)[:, :, None] * 0.008
    layers.append(_pack_rgba(ll))

    # 20: HUB_TAPE_CV (Tape 04 Gothic Crimson RED Castlevania VHS Cover)
    tcv = pygame.Surface((S, S), pygame.SRCALPHA)
    tcv.fill((28, 16, 18, 255))
    pygame.draw.rect(tcv, (196, 38, 38, 255), (5, 10, 54, 44))
    pygame.draw.rect(tcv, (232, 218, 198, 255), (9, 16, 46, 32))
    try:
        fc = pygame.font.SysFont("consolas", 10, bold=True)
        tcv.blit(fc.render("04", False, (124, 18, 18)), (24, 18))
        tcv.blit(fc.render("KEEP", False, (148, 16, 18)), (17, 32))
    except Exception:
        pass
    layers.append(_surface_to_rgba_bottom_up(tcv))

    # 21: HUB_TAPE_ND (Tape 05 Greyish-Blue Nacht der Untoten VHS Cover — COVERED IN BLOOD SPLATTERS & DRIPS!)
    tnd = pygame.Surface((S, S), pygame.SRCALPHA)
    tnd.fill((22, 26, 32, 255))
    pygame.draw.rect(tnd, (84, 104, 128, 255), (5, 10, 54, 44))
    pygame.draw.rect(tnd, (206, 210, 214, 255), (9, 16, 46, 32))
    # Heavy dark dried & fresh arterial blood splatters + vertical drip trails across the tape!
    blood_dark = (108, 12, 14, 235)
    blood_fresh = (164, 18, 18, 245)
    for bx, by, br in ((14, 15, 7), (46, 18, 9), (26, 42, 8), (50, 44, 6), (18, 36, 5), (38, 24, 6)):
        pygame.draw.circle(tnd, blood_dark, (bx, by), br)
        pygame.draw.circle(tnd, blood_fresh, (bx + 1, by + 1), max(2, br - 2))
    for dx, dy0, dl, dw in ((13, 18, 34, 3), (22, 34, 24, 2), (38, 22, 34, 3), (47, 20, 38, 4), (53, 38, 20, 2)):
        pygame.draw.rect(tnd, blood_dark, (dx, dy0, dw, dl))
        pygame.draw.rect(tnd, blood_fresh, (dx, dy0, max(1, dw - 1), max(4, dl - 3)))
    for sx, sy in ((8, 24), (29, 13), (42, 35), (16, 48), (33, 52), (55, 15), (9, 44)):
        pygame.draw.circle(tnd, blood_fresh, (sx, sy), 2)
    try:
        fn = pygame.font.SysFont("consolas", 10, bold=True)
        tnd.blit(fn.render("05", False, (26, 32, 42)), (24, 18))
        tnd.blit(fn.render("NACHT", False, (42, 12, 12)), (13, 32))
    except Exception:
        pass
    layers.append(_surface_to_rgba_bottom_up(tnd))

    return np.ascontiguousarray(np.stack(layers, axis=0), dtype=np.uint8)


def build_realism_hub_textures() -> np.ndarray:
    """High-resolution smooth 256x256 procedural PBR-style textures for the detached Realism Bedroom Hub!

    Uses identical 22 HUB_* layer indices (0..21) so geometry & VHS sleeves swap seamlessly,
    uploaded with mipmapped GL_LINEAR_MIPMAP_LINEAR filtering and zero PS1 pixelation.
    """
    rng = np.random.default_rng(20261122)
    S = 256
    y, x = np.mgrid[0:S, 0:S]
    layers = []

    def _smooth_noise(scale_cells: int) -> np.ndarray:
        return _low_freq_noise(rng, S, scale_cells)

    def _pack_hd(rgb_float: np.ndarray, alpha: np.ndarray | None = None) -> np.ndarray:
        out = np.empty((S, S, 4), dtype=np.uint8)
        out[:, :, :3] = np.clip(rgb_float * 255.0, 0.0, 255.0).astype(np.uint8)
        if alpha is None:
            out[:, :, 3] = 255
        else:
            out[:, :, 3] = np.clip(alpha * 255.0, 0.0, 255.0).astype(np.uint8)
        return out

    # 0: HUB_CARPET -> Warm Natural Satin Oak Hardwood Planks
    fl = np.zeros((S, S, 3), dtype=np.float32)
    plank_id = y // 32
    fl[:] = (0.46, 0.31, 0.20)
    fl += (((plank_id * 19 + 3) % 7) * 0.014 - 0.042)[:, :, None]
    grain = np.sin(y * 0.42 + _smooth_noise(12) * 5.2 + np.sin(x * 0.03) * 2.0) * 0.032
    fine_g = _smooth_noise(48) * 0.035 - 0.017
    fl += (grain + fine_g)[:, :, None]
    # Clean plank bevel seams
    seam_h = (y % 32) <= 1
    seam_v = ((x + (plank_id % 3) * 86) % 192) <= 1
    fl[seam_h | seam_v] *= 0.52
    layers.append(_pack_hd(fl))

    # 1: HUB_RUG (Modern Warm Woven Cream & Slate Geometric Area Rug)
    rg = np.zeros((S, S, 3), dtype=np.float32)
    rg[:] = (0.64, 0.60, 0.54)
    weave = (np.sin(x * 1.4) * np.cos(y * 1.4)) * 0.030 + (_smooth_noise(32) - 0.5) * 0.045
    rg += weave[:, :, None]
    border_out = (x < 18) | (x >= S - 18) | (y < 18) | (y >= S - 18)
    border_in = ((x >= 22) & (x < 28) | (x >= S - 28) & (x < S - 22) | (y >= 22) & (y < 28) | (y >= S - 28) & (y < S - 22)) & ~border_out
    rg[border_out] = (0.30, 0.33, 0.38)
    rg[border_in] = (0.52, 0.36, 0.26)
    layers.append(_pack_hd(rg))

    # 2: HUB_WALL (Clean Modern Warm Eggshell Matte Drywall + Crisp White Baseboard & Molding)
    wl = np.zeros((S, S, 3), dtype=np.float32)
    wl[:] = (0.76, 0.73, 0.69)
    wl += (_smooth_noise(18) - 0.5)[:, :, None] * 0.028
    wl += (_smooth_noise(56) - 0.5)[:, :, None] * 0.016
    wl[0:14, :] = (0.88, 0.87, 0.85)    # crisp painted white baseboard
    wl[14:17, :] = (0.62, 0.60, 0.58)   # subtle shadow lip
    wl[S - 10:S, :] = (0.88, 0.87, 0.85)  # crown molding
    layers.append(_pack_hd(wl))

    # 3: HUB_CEIL (Clean Smooth Matte White Plaster Ceiling)
    ce = np.zeros((S, S, 3), dtype=np.float32)
    ce[:] = (0.86, 0.85, 0.83)
    ce += (_smooth_noise(24) - 0.5)[:, :, None] * 0.025
    layers.append(_pack_hd(ce))

    # 4: HUB_WOOD (Rich Varnished Mid-Century Walnut Furniture Wood)
    wd = np.zeros((S, S, 3), dtype=np.float32)
    wd[:] = (0.38, 0.24, 0.14)
    wd += np.sin(y * 0.28 + _smooth_noise(10) * 4.5)[:, :, None] * 0.042
    wd += (_smooth_noise(40) - 0.5)[:, :, None] * 0.028
    layers.append(_pack_hd(wd))

    # 5: HUB_QUILT (Soft Modern Folded Navy & Cream Linen Duvet)
    qt = np.zeros((S, S, 3), dtype=np.float32)
    qt[:] = (0.24, 0.30, 0.40)
    qt[196:256, :] = (0.82, 0.80, 0.76)  # folded cream top sheet cuff
    qt[192:196, :] = (0.16, 0.20, 0.28)  # cuff shadow crease
    stitched = ((x % 32) == 0) | ((y % 32) == 0)
    qt[stitched & (y < 192)] *= 0.90
    qt += (_smooth_noise(36) - 0.5)[:, :, None] * 0.030
    layers.append(_pack_hd(qt))

    # 6: HUB_COUCH (Textured Modern Charcoal-Slate Woven Sofa Fabric)
    co = np.zeros((S, S, 3), dtype=np.float32)
    co[:] = (0.28, 0.30, 0.34)
    twill = (((x + y) % 4) == 0).astype(np.float32) * 0.032 - (((x - y) % 4) == 0).astype(np.float32) * 0.018
    co += (twill + (_smooth_noise(28) - 0.5) * 0.035)[:, :, None]
    layers.append(_pack_hd(co))

    # 7: HUB_TV_CASE (Satin Dark Graphite ABS Plastic & Brushed VCR Faceplate)
    tc = np.zeros((S, S, 3), dtype=np.float32)
    tc[:] = (0.14, 0.145, 0.16)
    tc += (_smooth_noise(64) - 0.5)[:, :, None] * 0.016
    tc[(x < 6) | (x >= S - 6) | (y < 6) | (y >= S - 6)] *= 0.72
    # Subtle brushed VCR slot & glowing green digital clock dots
    tc[34:46, 36:150] = (0.04, 0.04, 0.05)
    tc[36:44, 178:224] = (0.05, 0.10, 0.06)
    tc[38:42, 184:218] = (0.22, 0.88, 0.46)
    layers.append(_pack_hd(tc))

    # 8: HUB_TV_SCREEN (Smooth Dark Curved Glass CRT Standby Screen with Subtle Glossy Sheen)
    ts_s = pygame.Surface((S, S), pygame.SRCALPHA)
    ts_s.fill((26, 46, 86, 255))
    for sy_i in range(0, S, 3):
        pygame.draw.line(ts_s, (20, 36, 68, 255), (0, sy_i), (S, sy_i), 1)
    # Properly alpha-blended diagonal glass glare (keeps alpha == 255 so shader never discards!)
    glare = pygame.Surface((S, S), pygame.SRCALPHA)
    pygame.draw.polygon(glare, (124, 158, 206, 38), [(14, 10), (112, 10), (44, 148), (10, 110)])
    ts_s.blit(glare, (0, 0))
    try:
        f_hi = pygame.font.SysFont("consolas", 26, bold=True)
        f_lo = pygame.font.SysFont("consolas", 18, bold=True)
        ts_s.blit(f_hi.render("VIDEO 1", True, (226, 240, 255)), (24, 24))
        ts_s.blit(f_lo.render("VCR STANDBY", True, (186, 214, 246)), (24, 58))
        ts_s.blit(f_lo.render("INSERT VHS TAPE", True, (210, 232, 255)), (44, 198))
    except Exception:
        pass
    layers.append(_surface_to_rgba_bottom_up(ts_s))

    # 9: HUB_VHS_BOX (Realistic Corrugated Storage Box with Crisp Marker Label)
    bx = pygame.Surface((S, S), pygame.SRCALPHA)
    bx.fill((158, 128, 90, 255))
    for sy_i in range(0, S, 4):
        pygame.draw.line(bx, (144, 114, 78, 255), (0, sy_i), (S, sy_i), 1)
    pygame.draw.rect(bx, (112, 86, 56, 255), (0, 0, S, S), 8)
    pygame.draw.rect(bx, (236, 230, 216, 255), (28, 72, 200, 108))
    pygame.draw.rect(bx, (192, 184, 168, 255), (28, 72, 200, 108), 3)
    try:
        bf = pygame.font.SysFont("consolas", 34, bold=True)
        bx.blit(bf.render("OLD VHS", True, (28, 26, 24)), (58, 86))
        bx.blit(bf.render("TAPES", True, (42, 36, 32)), (76, 130))
    except Exception:
        pass
    layers.append(_surface_to_rgba_bottom_up(bx))

    def _make_hd_vhs_cover(accent: tuple[int, int, int], num_s: str, title_s: str, sub_s: str, bloody: bool = False) -> np.ndarray:
        cv = pygame.Surface((S, S), pygame.SRCALPHA)
        cv.fill((20, 21, 24, 255))
        pygame.draw.rect(cv, (*accent, 255), (14, 18, 228, 220))
        pygame.draw.rect(cv, (236, 232, 222, 255), (28, 40, 200, 174))
        pygame.draw.rect(cv, (*accent, 255), (28, 40, 200, 32))
        if bloody:
            # Dense dramatic blood splatters, hand smears & vertical drips across the Nacht tape!
            b_dk = (98, 10, 12, 235)
            b_br = (164, 16, 16, 245)
            for bx0, by0, br0 in ((48, 52, 26), (186, 66, 34), (108, 168, 30), (202, 182, 24), (72, 136, 20), (154, 102, 22)):
                pygame.draw.circle(cv, b_dk, (bx0, by0), br0)
                pygame.draw.circle(cv, b_br, (bx0 + 3, by0 + 3), max(6, br0 - 6))
            for dx0, dy0, dl0, dw0 in ((44, 62, 140, 9), (86, 132, 104, 7), (152, 92, 138, 10), (188, 74, 158, 12), (212, 148, 86, 6)):
                pygame.draw.rect(cv, b_dk, (dx0, dy0, dw0, dl0))
                pygame.draw.rect(cv, b_br, (dx0 + 1, dy0, max(2, dw0 - 3), max(12, dl0 - 10)))
            for sx0, sy0, sr0 in ((34, 112, 6), (124, 48, 5), (168, 142, 7), (64, 198, 8), (138, 212, 6), (222, 62, 5)):
                pygame.draw.circle(cv, b_br, (sx0, sy0), sr0)
        try:
            fh = pygame.font.SysFont("consolas", 24, bold=True)
            fm = pygame.font.SysFont("consolas", 30, bold=True)
            fs = pygame.font.SysFont("consolas", 18, bold=True)
            cv.blit(fh.render(f"VHS // {num_s}", True, (246, 244, 240)), (44, 44))
            cv.blit(fm.render(title_s, True, (28, 24, 24)), (40, 96))
            cv.blit(fs.render(sub_s, True, (56, 52, 48)), (42, 146))
        except Exception:
            pass
        return _surface_to_rgba_bottom_up(cv)

    # 10..12: Backrooms (Yellow), Pinewoods (Blue), The House (Purple)
    layers.append(_make_hd_vhs_cover((226, 194, 60),  "01", "BACKROOMS", "LEVEL 00"))
    layers.append(_make_hd_vhs_cover((48, 114, 212),  "02", "PINEWOODS", "8 PAGES"))
    layers.append(_make_hd_vhs_cover((138, 60, 198),  "03", "THE HOUSE", "3-STORY"))

    # 13: HUB_POSTER_1 (Clean Framed Modern Sunset Coastal Art Print)
    p1 = pygame.Surface((S, S), pygame.SRCALPHA)
    p1.fill((22, 22, 24, 255))
    pygame.draw.rect(p1, (238, 234, 226, 255), (14, 14, 228, 228))
    for py_i in range(30, 170):
        t = (py_i - 30) / 140.0
        col = (int(44 + 178 * t), int(56 + 88 * t), int(106 + 18 * (1.0 - t)))
        pygame.draw.line(p1, col, (30, py_i), (226, py_i))
    pygame.draw.circle(p1, (252, 212, 134, 255), (128, 128), 32)
    pygame.draw.polygon(p1, (34, 42, 62, 255), [(30, 226), (30, 168), (94, 138), (154, 166), (226, 144), (226, 226)])
    layers.append(_surface_to_rgba_bottom_up(p1))

    # 14: HUB_POSTER_2 (Clean Framed Vintage Cinema / Botanical Poster)
    p2 = pygame.Surface((S, S), pygame.SRCALPHA)
    p2.fill((28, 24, 20, 255))
    pygame.draw.rect(p2, (236, 230, 218, 255), (14, 14, 228, 228))
    pygame.draw.rect(p2, (24, 42, 46, 255), (30, 30, 196, 196))
    pygame.draw.circle(p2, (226, 126, 86, 255), (128, 114), 48)
    pygame.draw.polygon(p2, (16, 24, 28, 255), [(30, 226), (92, 134), (156, 226)])
    pygame.draw.polygon(p2, (20, 32, 36, 255), [(104, 226), (170, 116), (226, 226)])
    layers.append(_surface_to_rgba_bottom_up(p2))

    # 15: HUB_WINDOW_GLASS (Crisp Painted White Window Frame & Mullions with Transparent Panes!)
    wg = np.zeros((S, S, 3), dtype=np.float32)
    wg[:] = (0.90, 0.89, 0.86)
    mullion = (x < 12) | (x >= S - 12) | (y < 12) | (y >= S - 12) | ((x >= 123) & (x <= 133)) | ((y >= 123) & (y <= 133))
    layers.append(_pack_hd(wg, mullion.astype(np.float32)))

    # 16: HUB_SKY_DUSK (Smooth High-Res Golden-Hour to Deep Indigo Twilight Sky with Soft Layered Clouds)
    t_h = y / float(S - 1)
    c_hor = np.array([0.92, 0.48, 0.28], dtype=np.float32)
    c_mid = np.array([0.38, 0.26, 0.48], dtype=np.float32)
    c_top = np.array([0.07, 0.09, 0.22], dtype=np.float32)
    lo = np.clip(t_h / 0.42, 0.0, 1.0)[:, :, None]
    hi = np.clip((t_h - 0.42) / 0.58, 0.0, 1.0)[:, :, None]
    sk = np.where(t_h[:, :, None] < 0.42, c_hor * (1.0 - lo) + c_mid * lo, c_mid * (1.0 - hi) + c_top * hi)
    cloud = np.clip((_smooth_noise(10) * 0.65 + _smooth_noise(24) * 0.35 - 0.50) * 3.0, 0.0, 1.0)
    sk += cloud[:, :, None] * np.array([0.22, 0.10, 0.08]) * np.clip(1.2 - t_h[:, :, None] * 1.4, 0.0, 1.0)
    layers.append(_pack_hd(sk))

    # 17: HUB_NEIGHBOR_WALL (Crisp Suburban Clapboard Siding with Warm Curtain-Lit Windows)
    nw = np.zeros((S, S, 3), dtype=np.float32)
    nw[:] = (0.64, 0.62, 0.58)
    nw[(y % 14) <= 1] *= 0.82
    w1 = (x >= 38) & (x <= 98) & (y >= 104) & (y <= 184)
    w2 = (x >= 158) & (x <= 218) & (y >= 104) & (y <= 184)
    nw[w1 | w2] = (1.00, 0.82, 0.46)
    nw[(w1 | w2) & ((np.abs(x - 68) <= 2) | (np.abs(x - 188) <= 2) | (np.abs(y - 144) <= 2))] = (0.88, 0.86, 0.82)
    nw += (_smooth_noise(32) - 0.5)[:, :, None] * 0.03
    layers.append(_pack_hd(nw))

    # 18: HUB_ROOF_ROAD (Realistic Charcoal Asphalt Street & Subtle Center Divider)
    rr = np.zeros((S, S, 3), dtype=np.float32)
    rr[:] = (0.19, 0.20, 0.22)
    rr += (_smooth_noise(48) - 0.5)[:, :, None] * 0.05
    rr[(y >= 125) & (y <= 130)] = (0.62, 0.52, 0.24)
    layers.append(_pack_hd(rr))

    # 19: HUB_LAWN_LAMP (Lower half: deep botanical foliage/lawn; Upper half: warm frosted linen lampshade!)
    ll = np.zeros((S, S, 3), dtype=np.float32)
    ll[0:128, :] = (0.16, 0.29, 0.16)
    ll[0:128, :] += (_smooth_noise(28)[0:128, :] - 0.5)[:, :, None] * 0.08
    ll[128:256, :] = (1.00, 0.84, 0.54)
    ll[128:256, :] -= np.abs(y[128:256] - 192)[:, :, None] * 0.002
    layers.append(_pack_hd(ll))

    # 20: HUB_TAPE_CV (Tape 04 Red Bloodkeep) & 21: HUB_TAPE_ND (Tape 05 Blood-Soaked Greyish-Blue Nacht!)
    layers.append(_make_hd_vhs_cover((202, 42, 42), "04", "BLOODKEEP", "STAGE 01"))
    layers.append(_make_hd_vhs_cover((84, 106, 134), "05", "NACHT", "UNDEAD", bloody=True))

    return np.ascontiguousarray(np.stack(layers, axis=0), dtype=np.uint8)


def build_nacht_textures() -> np.ndarray:
    """Returns uint8 array of shape (22, 64, 64, 4) for Tape 05: Nacht der Untoten (CoD: WaW Zombies)."""
    rng = np.random.default_rng(19450508)
    S = TEX_SIZE
    y, x = np.mgrid[0:S, 0:S]
    layers = []

    # 0: ND_CONCRETE (pocked weathered WWII airfield bunker floor)
    c0 = np.zeros((S, S, 3), dtype=np.float32)
    c0[:] = (0.34, 0.34, 0.31)
    c0 -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.14
    c0 += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.10
    c0[((x % 32) == 0) | ((y % 32) == 0)] *= 0.72
    layers.append(_pack_rgba(c0))

    # 1: ND_WALL_BUNKER (cracked bullet-scarred grey-olive bunker plaster & concrete)
    wb = np.zeros((S, S, 3), dtype=np.float32)
    wb[:] = (0.44, 0.43, 0.38)
    wb -= _low_freq_noise(rng, S, 5)[:, :, None] * 0.18
    wb += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.08
    wb[0:10, :] *= 0.68  # damp base grime
    wb[58:64, :] *= 0.76
    layers.append(_pack_rgba(wb))

    # 2: ND_WALL_BRICK (bombed WWII red-brown crumbling masonry)
    br = np.zeros((S, S, 3), dtype=np.float32)
    br[:] = (0.42, 0.25, 0.20)
    row = y // 8
    mortar = ((y % 8) == 0) | (((x + (row % 2) * 8) % 16) == 0)
    br[mortar] = (0.28, 0.27, 0.24)
    br -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.14
    br += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.08
    layers.append(_pack_rgba(br))

    # 3: ND_CEILING (soot-stained bunker ceiling concrete & rafters)
    cl = np.zeros((S, S, 3), dtype=np.float32)
    cl[:] = (0.28, 0.27, 0.24)
    cl[(x % 16) < 2] = (0.18, 0.16, 0.14)
    cl -= _low_freq_noise(rng, S, 5)[:, :, None] * 0.10
    layers.append(_pack_rgba(cl))

    # 4: ND_WOOD_FLOOR (upstairs dusty splintered WWII bunker timber planks)
    wf = np.zeros((S, S, 3), dtype=np.float32)
    wf[:] = (0.34, 0.26, 0.17)
    wf[(y % 8) == 0] *= 0.48
    wf -= _low_freq_noise(rng, S, 7)[:, :, None] * 0.11
    wf += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.07
    layers.append(_pack_rgba(wf))

    # 5: ND_SANDBAG (stacked burlap WWII defense sandbags)
    sb = np.zeros((S, S, 3), dtype=np.float32)
    sb[:] = (0.48, 0.43, 0.31)
    s_row = y // 12
    seam = ((y % 12) <= 1) | (((x + (s_row % 2) * 16) % 32) <= 1)
    sb[seam] *= 0.55
    sb += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.10
    layers.append(_pack_rgba(sb))

    # 6: ND_AIRFIELD (muddy dark moonlit German airfield grass & craters)
    af = np.zeros((S, S, 3), dtype=np.float32)
    af[:] = (0.18, 0.20, 0.14)
    af -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.10
    af += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.08
    layers.append(_pack_rgba(af))

    # 7: ND_PLANK (rough splintered window barricade timber plank with iron nails)
    pl = np.zeros((S, S, 3), dtype=np.float32)
    pl[:] = (0.46, 0.33, 0.20)
    pl += np.sin(x * 0.4 + _low_freq_noise(rng, S, 8) * 3.0)[:, :, None] * 0.04
    pl[(y < 4) | (y >= 60)] *= 0.55
    # Rusty iron nail heads at both ends
    pl[(np.hypot(x - 8, y - 32) < 4) | (np.hypot(x - 56, y - 32) < 4)] = (0.16, 0.14, 0.13)
    layers.append(_pack_rgba(pl))

    # 8: ND_HELP_DOOR (iconic Nacht der Untoten wooden door with crimson "HELP" painted on it!)
    hd = pygame.Surface((S, S), pygame.SRCALPHA)
    hd.fill((78, 56, 36, 255))
    for py_i in range(0, S, 10):
        pygame.draw.line(hd, (46, 32, 20, 255), (0, py_i), (S, py_i), 1)
    pygame.draw.rect(hd, (42, 28, 18, 255), (0, 0, S, S), 3)
    try:
        fh = pygame.font.SysFont("consolas", 18, bold=True)
        txt = fh.render("HELP", False, (176, 28, 24))
        hd.blit(txt, ((S - txt.get_width()) // 2, 22))
    except Exception:
        pass
    layers.append(_surface_to_rgba_bottom_up(hd))

    # 9: ND_DEBRIS (barricaded staircase couch/timber rubble pile)
    db = np.zeros((S, S, 3), dtype=np.float32)
    db[:] = (0.36, 0.28, 0.19)
    cross = ((np.abs((x - y) % 16) < 3) | (np.abs((x + y) % 16) < 3))
    db[cross] = (0.24, 0.18, 0.12)
    db += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.09
    layers.append(_pack_rgba(db))

    # 10: ND_CHALK_BUY (glowing chalk weapon outline plaque on concrete wall!)
    ck = pygame.Surface((S, S), pygame.SRCALPHA)
    ck.fill((0, 0, 0, 0))
    chalk = (224, 232, 238, 235)
    pygame.draw.rect(ck, (180, 194, 204, 120), (4, 12, 56, 40), 1)
    # Iconic chalk rifle silhouette
    pygame.draw.line(ck, chalk, (10, 32), (52, 32), 3)
    pygame.draw.line(ck, chalk, (10, 32), (16, 42), 3)
    pygame.draw.line(ck, chalk, (32, 32), (34, 44), 2)
    pygame.draw.line(ck, chalk, (44, 28), (54, 28), 2)
    layers.append(_surface_to_rgba_bottom_up(ck))

    # 11: ND_MYSTERY_BOX (wooden WWII ammo crate with two glowing golden "?" marks!)
    mb = pygame.Surface((S, S), pygame.SRCALPHA)
    mb.fill((74, 54, 34, 255))
    pygame.draw.rect(mb, (44, 32, 20, 255), (0, 0, S, S), 4)
    pygame.draw.rect(mb, (32, 32, 30, 255), (0, 28, S, 6))
    try:
        fq = pygame.font.SysFont("consolas", 24, bold=True)
        q1 = fq.render("?", False, (246, 208, 72))
        mb.blit(q1, (10, 18))
        mb.blit(q1, (38, 18))
    except Exception:
        pass
    layers.append(_surface_to_rgba_bottom_up(mb))

    # 12: ND_BOX_GLOW (radiant golden Mystery Box beam)
    bg = np.zeros((S, S, 3), dtype=np.float32)
    bg[:] = (1.0, 0.86, 0.38)
    b_alpha = np.clip(1.0 - np.abs(x - 32.0) / 30.0, 0.0, 1.0) * 0.72
    layers.append(_pack_rgba(bg, b_alpha))

    # 13: ND_LAMP_BULB (warm bare hanging bunker bulb)
    lb = np.zeros((S, S, 3), dtype=np.float32)
    lb[:] = (1.0, 0.84, 0.48)
    layers.append(_pack_rgba(lb))

    # 14: ND_ZOMBIE_SKIN (pallid decayed corpse grey-green with dark hollows)
    zs = np.zeros((S, S, 3), dtype=np.float32)
    zs[:] = (0.44, 0.46, 0.37)
    zs -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.16
    zs += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.08
    # Sunken dark jaw & blood smear
    zs[8:20, 20:44] *= 0.48
    zs[8:16, 24:40] += np.array([0.22, 0.02, 0.02])
    layers.append(_pack_rgba(zs))

    # 15: ND_ZOMBIE_UNIFORM (tattered blood-stained Wehrmacht feldgrau tunic)
    zu = np.zeros((S, S, 3), dtype=np.float32)
    zu[:] = (0.24, 0.27, 0.24)
    zu -= _low_freq_noise(rng, S, 5)[:, :, None] * 0.10
    zu[26:32, :] = (0.12, 0.11, 0.10)  # leather belt
    zu[34:54, 18:36] += np.array([0.18, 0.02, 0.02])  # grime/blood
    layers.append(_pack_rgba(zu))

    # 16: ND_ZOMBIE_EYE (iconic WaW Zombies burning yellow-orange eyes!)
    ze = np.zeros((S, S, 3), dtype=np.float32)
    ze[:] = (1.0, 0.72, 0.14)
    layers.append(_pack_rgba(ze))

    # 17: ND_GUN_METAL (blued dark WWII weapon steel)
    gm = np.zeros((S, S, 3), dtype=np.float32)
    gm[:] = (0.24, 0.25, 0.27)
    gm[(y % 12) == 0] *= 1.15
    gm += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.05
    layers.append(_pack_rgba(gm))

    # 18: ND_GUN_WOOD (oiled walnut rifle stock)
    gw = np.zeros((S, S, 3), dtype=np.float32)
    gw[:] = (0.44, 0.26, 0.13)
    gw += np.sin(y * 0.45)[:, :, None] * 0.04
    gw -= _low_freq_noise(rng, S, 6)[:, :, None] * 0.08
    layers.append(_pack_rgba(gw))

    # 19: ND_RAYGUN_RED (iconic metallic crimson/silver retro-futuristic Ray Gun chassis!)
    rg = np.zeros((S, S, 3), dtype=np.float32)
    rg[:] = (0.76, 0.16, 0.14)
    rg[24:36, :] = (0.78, 0.80, 0.82)  # chrome cooling fins stripe
    rg[48:56, :] = (0.86, 0.74, 0.22)  # brass dial accent
    rg += (rng.random((S, S, 1), dtype=np.float32) - 0.5) * 0.04
    layers.append(_pack_rgba(rg))

    # 20: ND_PLASMA_GREEN (radiant emerald Ray Gun plasma ring / muzzle!)
    pg = np.zeros((S, S, 3), dtype=np.float32)
    dc_p = np.hypot(x - 32.0, y - 32.0) / 30.0
    pg[:, :, 0] = np.clip(0.55 - dc_p * 0.45, 0.08, 0.85)
    pg[:, :, 1] = np.clip(1.0 - dc_p * 0.15, 0.65, 1.0)
    pg[:, :, 2] = np.clip(0.50 - dc_p * 0.35, 0.12, 0.80)
    p_alpha = np.clip(1.2 - dc_p, 0.0, 1.0)
    layers.append(_pack_rgba(pg, p_alpha))

    # 21: ND_POWERUP (spinning bright green Max Ammo / Insta-Kill drop aura)
    pu = np.zeros((S, S, 3), dtype=np.float32)
    pu[:] = (0.34, 0.98, 0.42)
    pu[(x < 6) | (x >= 58) | (y < 6) | (y >= 58)] = (0.88, 1.0, 0.72)
    layers.append(_pack_rgba(pu))

    return np.ascontiguousarray(np.stack(layers, axis=0), dtype=np.uint8)



"""Interactive PS1 / Puppet-Combo-style VHS Tape Deck Launcher."""

import pygame

from engine.audio import SoundBank
from engine.gl_core import AppSettings, DisplayManager, PostProcessor, is_fullscreen_shortcut


def _make_backrooms_thumb(w: int, h: int) -> pygame.Surface:
    """Procedural retro PS1 thumbnail preview of the multi-zone Backrooms."""
    s = pygame.Surface((w, h), pygame.SRCALPHA)
    s.fill((58, 50, 24, 255))
    cx, cy = w // 2, h // 2
    pygame.draw.polygon(s, (112, 102, 56), [(0, 0), (w, 0), (cx + 28, cy - 16), (cx - 28, cy - 16)])
    pygame.draw.polygon(s, (86, 72, 32), [(0, h), (w, h), (cx + 28, cy + 16), (cx - 28, cy + 16)])
    pygame.draw.polygon(s, (158, 142, 74), [(0, 0), (cx - 28, cy - 16), (cx - 28, cy + 16), (0, h)])
    pygame.draw.polygon(s, (132, 118, 62), [(w, 0), (cx + 28, cy - 16), (cx + 28, cy + 16), (w, h)])
    pygame.draw.rect(s, (92, 82, 42), (cx - 14, cy - 16, 12, 32))
    pygame.draw.polygon(s, (245, 238, 190), [(cx - 32, 6), (cx + 32, 6), (cx + 22, 16), (cx - 22, 16)])
    pygame.draw.polygon(s, (215, 204, 150), [(cx - 18, 24), (cx + 18, 24), (cx + 12, 30), (cx - 12, 30)])
    pygame.draw.rect(s, (195, 36, 28), (cx + 6, cy - 14, 16, 7))
    scan = pygame.Surface((w, h), pygame.SRCALPHA)
    for y in range(0, h, 3):
        pygame.draw.line(scan, (0, 0, 0, 65), (0, y), (w, y))
    s.blit(scan, (0, 0))
    pygame.draw.rect(s, (190, 175, 110, 230), (0, 0, w, h), 1)
    return s


def _make_forest_thumb(w: int, h: int) -> pygame.Surface:
    """Procedural retro PS1 thumbnail preview of Dark Woods / 8 Pages."""
    s = pygame.Surface((w, h), pygame.SRCALPHA)
    for y in range(h):
        t = y / max(h - 1, 1)
        c = (int(10 + 16 * (1 - t)), int(14 + 20 * (1 - t)), int(22 + 28 * (1 - t)), 255)
        pygame.draw.line(s, c, (0, y), (w, y))
    pygame.draw.rect(s, (16, 20, 16), (0, int(h * 0.62), w, h))
    cone = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.draw.polygon(cone, (215, 210, 165, 58), [(w // 2, h), (w // 2 - 58, 16), (w // 2 + 58, 16)])
    pygame.draw.ellipse(cone, (220, 215, 175, 48), (w // 2 - 34, 18, 68, 52))
    s.blit(cone, (0, 0))
    for tx, th in [(20, 82), (46, 74), (176, 84), (206, 76), (138, 66)]:
        base_y = int(h * 0.78)
        pygame.draw.rect(s, (8, 10, 10), (tx - 3, base_y - 18, 6, 24))
        for tier in range(3):
            ty = base_y - 14 - tier * 18
            tw = 18 - tier * 4
            pygame.draw.polygon(s, (10, 18, 14), [(tx, ty - 22), (tx - tw, ty), (tx + tw, ty)])
    ex, ey = w // 2 + 12, int(h * 0.66)
    pygame.draw.rect(s, (6, 6, 9), (ex - 5, ey - 32, 10, 32))
    pygame.draw.ellipse(s, (205, 200, 192), (ex - 4, ey - 42, 8, 11))
    pygame.draw.rect(s, (225, 220, 200), (43, int(h * 0.56), 7, 9))
    pygame.draw.circle(s, (230, 42, 32), (w - 30, 18), 3)
    scan = pygame.Surface((w, h), pygame.SRCALPHA)
    for y in range(0, h, 3):
        pygame.draw.line(scan, (0, 0, 0, 65), (0, y), (w, y))
    s.blit(scan, (0, 0))
    pygame.draw.rect(s, (125, 145, 150, 230), (0, 0, w, h), 1)
    return s


def _map_mouse_to_overlay(mx: int, my: int, win_w: int, win_h: int, ov_w: int, ov_h: int) -> tuple[int, int]:
    return int(mx * (ov_w / max(win_w, 1))), int(my * (ov_h / max(win_h, 1)))


def run_launcher(
    display: DisplayManager,
    post: PostProcessor,
    settings: AppSettings,
    audio: SoundBank,
) -> str:
    """Display interactive PS1 / VHS Tape Launcher. Returns 'backrooms', 'forest', or 'quit'."""
    pygame.display.set_caption("VHS ARCHIVE // PS1 HORROR LAUNCHER  (F11: Fullscreen)")
    pygame.mouse.set_visible(True)
    pygame.event.set_grab(False)

    # Guarantee zero lingering game audio on returning to launcher (no idle background noise!)
    audio.stop_all()

    ov_w, ov_h = post.overlay.w, post.overlay.h
    thumb_br = _make_backrooms_thumb(232, 92)
    thumb_fr = _make_forest_thumb(232, 92)

    fonts = {
        "title": pygame.font.SysFont("consolas", 22, bold=True),
        "head":  pygame.font.SysFont("consolas", 14, bold=True),
        "body":  pygame.font.SysFont("consolas", 11, bold=False),
        "tiny":  pygame.font.SysFont("consolas", 10, bold=False),
    }

    card_rects = [
        pygame.Rect(46, 78, 260, 198),   # 0: Backrooms
        pygame.Rect(334, 78, 260, 198),  # 1: Pinewoods Forest
    ]
    # 4 clickable settings buttons along the bottom deck
    btn_filter = pygame.Rect(46, 288, 148, 28)
    btn_res    = pygame.Rect(200, 288, 160, 28)
    btn_disp   = pygame.Rect(366, 288, 134, 28)
    btn_mute   = pygame.Rect(506, 288, 88, 28)

    selected = 0
    glitch_burst = 0.45
    launching_target: str | None = None
    launch_timer = 0.0

    clock = pygame.time.Clock()
    start_ms = pygame.time.get_ticks()

    def trigger_launch(target: str) -> None:
        nonlocal launching_target, launch_timer, glitch_burst
        if launching_target is not None:
            return
        launching_target = target
        launch_timer = 0.30
        glitch_burst = 0.90
        audio.play_oneshot("tape_insert", 0.90, settings.muted)

    try:
        while True:
            dt = min(clock.tick(60) / 1000.0, 0.05)
            elapsed = (pygame.time.get_ticks() - start_ms) / 1000.0
            glitch_burst = max(0.0, glitch_burst - dt * 2.2)

            if launching_target is not None:
                launch_timer -= dt
                if launch_timer <= 0.0:
                    return launching_target

            win_w, win_h = display.size
            mx_win, my_win = pygame.mouse.get_pos()
            mx, my = _map_mouse_to_overlay(mx_win, my_win, win_w, win_h, ov_w, ov_h)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return "quit"
                elif event.type == pygame.VIDEORESIZE:
                    display.handle_resize(event.w, event.h)
                elif is_fullscreen_shortcut(event):
                    display.toggle_fullscreen()
                    glitch_burst = 0.25
                elif event.type == pygame.MOUSEMOTION and launching_target is None:
                    for idx, r in enumerate(card_rects):
                        if r.collidepoint(mx, my) and selected != idx:
                            selected = idx
                            audio.play_oneshot("menu_move", 0.65, settings.muted)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and launching_target is None:
                    if card_rects[0].collidepoint(mx, my):
                        selected = 0
                        trigger_launch("backrooms")
                    elif card_rects[1].collidepoint(mx, my):
                        selected = 1
                        trigger_launch("forest")
                    elif btn_filter.collidepoint(mx, my):
                        settings.cycle_filter()
                        glitch_burst = 0.32
                        audio.play_oneshot("menu_select", 0.75, settings.muted)
                    elif btn_res.collidepoint(mx, my):
                        settings.cycle_resolution()
                        audio.play_oneshot("menu_select", 0.75, settings.muted)
                    elif btn_disp.collidepoint(mx, my):
                        display.toggle_fullscreen()
                        glitch_burst = 0.25
                        audio.play_oneshot("menu_select", 0.75, settings.muted)
                    elif btn_mute.collidepoint(mx, my):
                        settings.muted = not settings.muted
                        audio.play_oneshot("menu_select", 0.75, settings.muted)
                elif event.type == pygame.KEYDOWN and launching_target is None:
                    if event.key == pygame.K_ESCAPE:
                        return "quit"
                    elif event.key in (pygame.K_LEFT, pygame.K_a, pygame.K_UP, pygame.K_w):
                        selected = (selected - 1) % 2
                        audio.play_oneshot("menu_move", 0.65, settings.muted)
                    elif event.key in (pygame.K_RIGHT, pygame.K_d, pygame.K_DOWN, pygame.K_s):
                        selected = (selected + 1) % 2
                        audio.play_oneshot("menu_move", 0.65, settings.muted)
                    elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                        trigger_launch("backrooms" if selected == 0 else "forest")
                    elif event.key == pygame.K_1:
                        selected = 0
                        trigger_launch("backrooms")
                    elif event.key == pygame.K_2:
                        selected = 1
                        trigger_launch("forest")
                    elif event.key == pygame.K_v:
                        settings.cycle_filter()
                        glitch_burst = 0.32
                        audio.play_oneshot("menu_select", 0.75, settings.muted)
                    elif event.key == pygame.K_p:
                        settings.cycle_resolution()
                        audio.play_oneshot("menu_select", 0.75, settings.muted)
                    elif event.key == pygame.K_m:
                        settings.muted = not settings.muted

            win_w, win_h = display.size

            # Draw Launcher UI onto 640x360 RGBA overlay
            surf = post.overlay.surface
            surf.fill((0, 0, 0, 0))

            white = (234, 236, 226)
            dim = (165, 172, 168)
            amber = (240, 208, 108)
            crimson = (234, 54, 46)
            cyan = (146, 218, 222)
            green = (150, 228, 158)

            pygame.draw.rect(surf, (140, 148, 152, 95), (22, 16, ov_w - 44, ov_h - 32), 1)

            if int(elapsed * 2.0) % 2 == 0:
                pygame.draw.circle(surf, crimson, (42, 34), 5)
            surf.blit(fonts["title"].render("VHS ARCHIVE // TAPE SELECT", False, white), (56, 22))
            date_s = fonts["head"].render("SP  CH-03  1998", False, dim)
            surf.blit(date_s, (ov_w - date_s.get_width() - 36, 28))

            sub = fonts["body"].render("SELECT A TAPE TO PLAY/TEST  (CLICK, 1/2, OR ENTER)   |   N / F3 IN-GAME = DEBUG FLY", False, dim)
            surf.blit(sub, (46, 52))
            pygame.draw.line(surf, (130, 138, 142, 120), (46, 68), (ov_w - 46, 68), 1)

            tapes = [
                (
                    thumb_br,
                    "[1] TAPE 01: THE BACKROOMS",
                    "LEVEL 0+ // MULTI-ZONE MAZE",
                    [
                        "42x42 diverse liminal complex:",
                        "Maze, Pillar Hall, Utility Wing,",
                        "Office Annex, Flooded Tiles & Red Hall.",
                        "Lowered flicker + fluorescent light hum.",
                    ],
                    amber,
                ),
                (
                    thumb_fr,
                    "[2] TAPE 02: PINEWOODS",
                    "8 PAGES // SLENDER & TJOC FOREST",
                    [
                        "PS1 Silent Hill / Puppet Combo woods.",
                        "Explore 8 landmarks with flashlight,",
                        "collect all 8 cursed pages, and evade",
                        "the stalking entity & VHS static.",
                    ],
                    cyan,
                ),
            ]

            for idx, (thumb, title, tag, desc_lines, accent) in enumerate(tapes):
                r = card_rects[idx]
                is_sel = (selected == idx)
                bg_alpha = 215 if is_sel else 155
                bg_col = (24, 26, 34, bg_alpha) if is_sel else (14, 15, 20, bg_alpha)
                pygame.draw.rect(surf, bg_col, r)

                border_col = accent if is_sel else (92, 98, 106)
                pygame.draw.rect(surf, border_col, r, 2 if is_sel else 1)

                surf.blit(thumb, (r.x + 14, r.y + 12))
                t_col = accent if is_sel else white
                surf.blit(fonts["head"].render(title, False, t_col), (r.x + 14, r.y + 111))
                surf.blit(fonts["tiny"].render(tag, False, dim), (r.x + 14, r.y + 127))

                dy = r.y + 143
                for line in desc_lines:
                    surf.blit(fonts["tiny"].render(line, False, (206, 210, 204)), (r.x + 14, dy))
                    dy += 12

                if is_sel:
                    pulse_txt = ">> PLAY <<" if int(elapsed * 3.0) % 2 == 0 else "   PLAY   "
                    ps = fonts["tiny"].render(pulse_txt, False, accent)
                    surf.blit(ps, (r.right - ps.get_width() - 12, r.y + 112))

            def draw_btn(rect: pygame.Rect, label: str, val: str, accent_col):
                hovered = rect.collidepoint(mx, my)
                pygame.draw.rect(surf, (28, 32, 42, 210) if hovered else (16, 18, 24, 185), rect)
                pygame.draw.rect(surf, accent_col if hovered else (105, 112, 120), rect, 1)
                surf.blit(fonts["tiny"].render(label, False, dim), (rect.x + 6, rect.y + 3))
                surf.blit(fonts["tiny"].render(val, False, accent_col), (rect.x + 6, rect.y + 15))

            disp_val = "FULLSCREEN" if display.fullscreen else "WINDOWED"
            draw_btn(btn_filter, "[V] FILTER", settings.filter_name(), amber)
            draw_btn(btn_res, "[P] INTERNAL RES", settings.res_name(), cyan)
            draw_btn(btn_disp, "[F11] DISPLAY", f"{disp_val} {win_w}x{win_h}", green)
            draw_btn(btn_mute, "[M] AUDIO", "MUTED" if settings.muted else "ON", crimson if settings.muted else green)

            foot = fonts["tiny"].render("IN-GAME:  WASD Move | F Flashlight | V VHS | P Res | F11 Fullscreen | N/F3 Debug Fly | ESC Launcher", False, dim)
            surf.blit(foot, ((ov_w - foot.get_width()) // 2, ov_h - 30))

            if launching_target is not None:
                load_bg = pygame.Surface((ov_w, ov_h), pygame.SRCALPHA)
                load_bg.fill((8, 10, 16, 180))
                surf.blit(load_bg, (0, 0))
                lt = fonts["title"].render("LOADING TAPE...", False, white)
                surf.blit(lt, ((ov_w - lt.get_width()) // 2, ov_h // 2 - 12))

            post.present(
                win_w, win_h, elapsed, settings,
                static_intensity=0.22 if launching_target else 0.04,
                glitch_burst=glitch_burst,
                vignette_extra=0.05,
                overlay_only=True,
            )
            pygame.display.flip()
    finally:
        audio.stop_all()

"""Shared ESC Pause & Hub Settings Menu with clean Player Mode and opt-in Dev Mode."""

from __future__ import annotations

import pygame

from engine.audio import SoundBank
from engine.gl_core import AppSettings, DisplayManager, is_fullscreen_shortcut


class PauseMenu:
    """Reusable ESC Pause / Settings Menu drawn onto the 640x360 overlay surface.

    When `settings.dev_mode` is False (default player experience), all developer toggles
    (Hub Style, Models, Filter, Resolution, Debug Fly / Godmode / Weapon Debug) and
    dev controls are completely hidden and their hotkeys disabled.
    """

    def __init__(
        self,
        tape_title: str,
        controls: list[tuple[str, str]],
        debug_label: str = "[N] DEBUG FLY:",
        hub_mode: bool = False,
        dev_controls: list[tuple[str, str]] | None = None,
    ):
        self.tape_title = tape_title
        self.controls = controls
        self.dev_controls = dev_controls or []
        self.debug_label = debug_label
        self.hub_mode = hub_mode
        self.active = False

        self._f_xl = pygame.font.SysFont("consolas", 19, bold=True)
        self._f_md = pygame.font.SysFont("consolas", 12, bold=True)
        self._f_sm = pygame.font.SysFont("consolas", 10, bold=False)

    def _active_buttons(self, settings: AppSettings) -> list[tuple[str, pygame.Rect]]:
        """Build button hitboxes dynamically so Dev Mode cleanly reveals/hides dev tools."""
        bx, bw = 46, 242
        y0 = 76
        if self.hub_mode:
            if settings.dev_mode:
                bh, gap = 22, 4
                order = [
                    ("resume", 0), ("display", 0), ("audio", 0),
                    ("dev_mode", 4), ("hub_style", 0), ("models", 0), ("filter", 0), ("res", 0),
                    ("quit", 5),
                ]
            else:
                bh, gap = 26, 7
                order = [
                    ("resume", 0), ("display", 0), ("audio", 0), ("dev_mode", 8), ("quit", 10),
                ]
        else:
            if settings.dev_mode:
                bh, gap = 23, 4
                order = [
                    ("resume", 0), ("display", 0), ("audio", 0),
                    ("filter", 4), ("res", 0), ("debug", 0),
                    ("eject", 6), ("quit", 0),
                ]
            else:
                bh, gap = 26, 7
                order = [
                    ("resume", 0), ("display", 0), ("audio", 0), ("eject", 10), ("quit", 0),
                ]

        out: list[tuple[str, pygame.Rect]] = []
        cy = y0
        for bid, extra_gap in order:
            cy += extra_gap
            out.append((bid, pygame.Rect(bx, cy, bw, bh)))
            cy += bh + gap
        return out

    def open(self) -> None:
        self.active = True
        pygame.event.set_grab(False)
        pygame.mouse.set_visible(True)
        pygame.mouse.get_rel()

    def close(self, grab_mouse: bool = True) -> None:
        self.active = False
        if grab_mouse:
            pygame.mouse.set_visible(False)
            pygame.event.set_grab(True)
            pygame.mouse.get_rel()

    def handle_event(
        self,
        event: pygame.event.Event,
        display: DisplayManager,
        settings: AppSettings,
        audio: SoundBank,
        ov_size: tuple[int, int] = (640, 360),
    ) -> str:
        """Process input while paused.

        Returns: 'none' | 'resume' | 'toggle_debug' | 'hub_changed' | 'assets_changed' | 'dev_changed' | 'eject' | 'quit'
        """
        if event.type == pygame.QUIT:
            return "quit"
        if event.type == pygame.VIDEORESIZE:
            display.handle_resize(event.w, event.h)
            return "none"
        if is_fullscreen_shortcut(event):
            display.toggle_fullscreen()
            return "none"

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                audio.play_oneshot("menu_select", 0.65, settings.muted)
                return "resume"
            if event.key == pygame.K_m:
                settings.muted = not settings.muted
                return "none"
            if event.key == pygame.K_d and self.hub_mode:
                settings.toggle_dev_mode()
                audio.play_oneshot("menu_select", 0.68, settings.muted)
                return "dev_changed"
            if event.key == pygame.K_e and not self.hub_mode:
                audio.play_oneshot("tape_insert", 0.68, settings.muted)
                return "eject"
            if event.key == pygame.K_q:
                return "quit"
            # Developer / Experimental shortcuts (ONLY active when Dev Mode is enabled!)
            if settings.dev_mode:
                if event.key == pygame.K_h and self.hub_mode:
                    settings.cycle_hub_style()
                    audio.play_oneshot("menu_select", 0.70, settings.muted)
                    return "hub_changed"
                if event.key == pygame.K_g and self.hub_mode:
                    settings.toggle_detailed_models()
                    audio.play_oneshot("menu_select", 0.70, settings.muted)
                    return "assets_changed"
                if event.key == pygame.K_v:
                    settings.cycle_filter()
                    audio.play_oneshot("menu_select", 0.65, settings.muted)
                elif event.key == pygame.K_p:
                    settings.cycle_resolution()
                    audio.play_oneshot("menu_select", 0.65, settings.muted)
                elif event.key in (pygame.K_n, pygame.K_F3) and not self.hub_mode:
                    audio.play_oneshot("menu_select", 0.65, settings.muted)
                    return "toggle_debug"
            return "none"

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            win_w, win_h = display.size
            mx_w, my_w = event.pos
            mx = int(mx_w * (ov_size[0] / max(win_w, 1)))
            my = int(my_w * (ov_size[1] / max(win_h, 1)))
            for bid, rect in self._active_buttons(settings):
                if rect.collidepoint(mx, my):
                    if bid == "resume":
                        audio.play_oneshot("menu_select", 0.65, settings.muted)
                        return "resume"
                    if bid == "dev_mode":
                        settings.toggle_dev_mode()
                        audio.play_oneshot("menu_select", 0.68, settings.muted)
                        return "dev_changed"
                    if bid == "hub_style":
                        settings.cycle_hub_style()
                        audio.play_oneshot("menu_select", 0.70, settings.muted)
                        return "hub_changed"
                    if bid == "models":
                        settings.toggle_detailed_models()
                        audio.play_oneshot("menu_select", 0.70, settings.muted)
                        return "assets_changed"
                    if bid == "filter":
                        settings.cycle_filter()
                        audio.play_oneshot("menu_select", 0.65, settings.muted)
                    elif bid == "res":
                        settings.cycle_resolution()
                        audio.play_oneshot("menu_select", 0.65, settings.muted)
                    elif bid == "display":
                        display.toggle_fullscreen()
                        audio.play_oneshot("menu_select", 0.65, settings.muted)
                    elif bid == "audio":
                        settings.muted = not settings.muted
                        audio.play_oneshot("menu_select", 0.65, settings.muted)
                    elif bid == "debug":
                        audio.play_oneshot("menu_select", 0.65, settings.muted)
                        return "toggle_debug"
                    elif bid == "eject":
                        audio.play_oneshot("tape_insert", 0.68, settings.muted)
                        return "eject"
                    elif bid == "quit":
                        return "quit"
        return "none"

    def draw(
        self,
        surf: pygame.Surface,
        display: DisplayManager,
        settings: AppSettings,
        debug_fly: bool,
    ) -> None:
        w, h = surf.get_size()
        win_w, win_h = display.size
        mx_w, my_w = pygame.mouse.get_pos()
        mx = int(mx_w * (w / max(win_w, 1)))
        my = int(my_w * (h / max(win_h, 1)))

        # Clear previous frame's overlay FIRST so alpha NEVER accumulates into solid opaque black!
        surf.fill((8, 10, 16, 178))

        white = (240, 242, 236)
        dim = (176, 182, 178)
        amber = (246, 212, 112)
        cyan = (128, 226, 236)
        violet = (196, 142, 250)
        red = (242, 72, 64)
        green = (158, 234, 168)
        shadow = (6, 8, 10)

        def txt(font, text: str, x: int, y: int, col):
            surf.blit(font.render(text, False, shadow), (x + 1, y + 1))
            surf.blit(font.render(text, False, col), (x, y))

        # Outer border & header
        pygame.draw.rect(surf, (145, 152, 158, 185), (30, 22, w - 60, h - 44), 1)
        header = f"SETTINGS  //  {self.tape_title}" if self.hub_mode else f"|| PAUSED  //  {self.tape_title}"
        txt(self._f_xl, header, 46, 34, white)
        pygame.draw.line(surf, (130, 138, 144, 170), (46, 62), (w - 46, 62), 1)

        labels = {
            "resume":    ("[ESC] BACK TO BEDROOM" if self.hub_mode else "[ESC] RESUME TAPE", "", green),
            "display":   ("[F11] DISPLAY:", "FULLSCREEN" if display.fullscreen else "WINDOWED", cyan),
            "audio":     ("[M] AUDIO:", "MUTED" if settings.muted else "ENABLED", red if settings.muted else green),
            "dev_mode":  ("[D] DEV MODE:", "ON" if settings.dev_mode else "OFF", amber if settings.dev_mode else dim),
            "hub_style": ("[H] HUB STYLE:", settings.hub_style_name(), violet),
            "models":    ("[G] MODELS:", settings.model_style_name(), green if settings.detailed_models else amber),
            "filter":    ("[V] FILTER:", settings.filter_name(), amber),
            "res":       ("[P] RES:", settings.res_name(), cyan),
            "debug":     (self.debug_label, "ON" if debug_fly else "OFF", cyan if debug_fly else dim),
            "eject":     ("[E] EJECT TAPE", "", amber),
            "quit":      ("[Q] QUIT TO DESKTOP", "", red),
        }

        for bid, rect in self._active_buttons(settings):
            hovered = rect.collidepoint(mx, my)
            k_lbl, v_lbl, col = labels[bid]
            bg = (34, 40, 54, 246) if hovered else (18, 22, 32, 232)
            pygame.draw.rect(surf, bg, rect)
            pygame.draw.rect(surf, col if hovered else (106, 114, 126, 240), rect, 1)
            ty = rect.y + (rect.h - 12) // 2
            txt(self._f_md, k_lbl, rect.x + 8, ty, col if not v_lbl else white)
            if v_lbl:
                vw = self._f_sm.size(v_lbl)[0]
                txt(self._f_sm, v_lbl, rect.right - vw - 8, ty + 1, col)

        # Right-side Controls Reference Box
        c_rect = pygame.Rect(304, 76, 290, 244)
        pygame.draw.rect(surf, (16, 20, 28, 228), c_rect)
        pygame.draw.rect(surf, (110, 118, 130, 235), c_rect, 1)
        txt(self._f_md, "CONTROLS", c_rect.x + 12, c_rect.y + 9, amber)
        pygame.draw.line(surf, (95, 102, 112, 140), (c_rect.x + 10, c_rect.y + 26), (c_rect.right - 10, c_rect.y + 26), 1)

        cy = c_rect.y + 34
        for key_str, desc_str in self.controls:
            txt(self._f_sm, key_str, c_rect.x + 12, cy, cyan)
            txt(self._f_sm, desc_str, c_rect.x + 116, cy, white)
            cy += 16

        if settings.dev_mode and self.dev_controls:
            cy += 4
            pygame.draw.line(surf, (95, 102, 112, 120), (c_rect.x + 10, cy), (c_rect.right - 10, cy), 1)
            cy += 6
            txt(self._f_sm, "DEV MODE", c_rect.x + 12, cy, amber)
            cy += 14
            for key_str, desc_str in self.dev_controls:
                if cy + 12 > c_rect.bottom - 4:
                    break
                txt(self._f_sm, key_str, c_rect.x + 12, cy, violet)
                txt(self._f_sm, desc_str, c_rect.x + 116, cy, dim)
                cy += 15

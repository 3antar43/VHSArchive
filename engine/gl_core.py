"""OpenGL 3.3 Core helpers: shaders, texture arrays, PS1/Native FBO, DisplayManager, VHS post-processor, and OSD."""

import ctypes
from dataclasses import dataclass
import numpy as np
import pygame
from OpenGL.GL import *

from engine.shaders import POST_FRAG_SRC, POST_VERT_SRC

FILTER_NAMES = [
    "BODYCAM TAPE",
    "ANALOG VHS",
    "35MM FILM",
    "ARCADE CRT",
    "RAW SIGNAL",
]

# (label, internal_w, internal_h, snap_res, dither_levels)
# internal_w == 0 means NATIVE window/fullscreen resolution!
RES_PRESETS = [
    ("640x360 (STANDARD)", 640, 360, (320.0, 180.0), 30.0),
    ("800x450 (SHARP)",    800, 450, (384.0, 216.0), 32.0),
    ("480x270 (RETRO)",    480, 270, (220.0, 124.0), 26.0),
    ("320x180 (LO-FI)",    320, 180, (160.0, 90.0),  22.0),
    ("NATIVE FULL-RES",      0,   0, (480.0, 270.0), 32.0),
]


HUB_STYLES = ("menu", "box", "realism")
HUB_STYLE_LABELS = {
    "menu": "CLASSIC MENU",
    "box": "VHS BOX",
    "realism": "REALISM",
}


@dataclass
class AppSettings:
    filter_mode: int = 0   # 0: Bodycam Tape, 1: Analog VHS, 2: 35mm Film, 3: Arcade CRT, 4: Raw Signal
    res_preset: int = 0    # 0: 640x360 Standard default
    muted: bool = False
    vertex_snap: bool = True
    filter_override: bool = False  # True if user explicitly chose a filter via CLI
    hub_style: str = "menu"        # "menu" (default Classic) | "box" (Dev: 3D VHS box) | "realism" (HD Bedroom)
    detailed_models: bool = True   # True: Detailed (default) | False: Geometric (Dev Mode only)
    dev_mode: bool = False         # OFF by default: hides dev toggles, debug fly/godmode & filter/res hotkeys

    def toggle_dev_mode(self) -> bool:
        self.dev_mode = not self.dev_mode
        return self.dev_mode

    def cycle_filter(self) -> None:
        self.filter_mode = (self.filter_mode + 1) % len(FILTER_NAMES)

    def apply_game_default_filter(self, mode_idx: int) -> None:
        """Apply a tape's signature shader unless locked via explicit CLI --filter override."""
        if not self.filter_override:
            self.filter_mode = mode_idx % len(FILTER_NAMES)

    def cycle_resolution(self) -> None:
        self.res_preset = (self.res_preset + 1) % len(RES_PRESETS)

    def cycle_hub_style(self) -> str:
        idx = HUB_STYLES.index(self.hub_style) if self.hub_style in HUB_STYLES else 0
        self.hub_style = HUB_STYLES[(idx + 1) % len(HUB_STYLES)]
        return self.hub_style

    def hub_style_name(self) -> str:
        return HUB_STYLE_LABELS.get(self.hub_style, "CLASSIC MENU")

    def toggle_detailed_models(self) -> bool:
        self.detailed_models = not self.detailed_models
        return self.detailed_models

    def model_style_name(self) -> str:
        return "DETAILED" if self.detailed_models else "GEOMETRIC"

    def filter_name(self) -> str:
        return FILTER_NAMES[self.filter_mode]

    def res_name(self) -> str:
        return RES_PRESETS[self.res_preset][0]

    def internal_size(self, win_w: int = 1280, win_h: int = 720) -> tuple[int, int]:
        _, w, h, _, _ = RES_PRESETS[self.res_preset]
        if w <= 0 or h <= 0:
            return max(320, int(win_w)), max(180, int(win_h))
        # Match actual window aspect ratio cleanly (supports ultrawide / 16:10 / 16:9 fullscreen)
        aspect = max(0.5, float(win_w) / max(float(win_h), 1.0))
        adj_w = max(160, int(round(h * aspect)))
        return adj_w, h

    def snap_res(self) -> tuple[float, float]:
        return RES_PRESETS[self.res_preset][3]

    def dither_levels(self) -> float:
        return RES_PRESETS[self.res_preset][4]


def _build_vhs_window_icon() -> pygame.Surface:
    """Build a crisp 64x64 T-120 VHS videocassette runtime window icon (2x supersampled)."""
    import math
    surf = pygame.Surface((128, 128), pygame.SRCALPHA)
    surf.fill((0, 0, 0, 0))

    def r(x, y, w, h):
        return pygame.Rect(int(round(x * 0.5)), int(round(y * 0.5)), max(1, int(round(w * 0.5))), max(1, int(round(h * 0.5))))

    def pt(x, y):
        return (int(round(x * 0.5)), int(round(y * 0.5)))

    # Main VHS ABS shell + top dust-guard flap
    pygame.draw.rect(surf, (30, 33, 41, 255), r(8, 44, 240, 156), border_radius=4)
    pygame.draw.rect(surf, (78, 86, 104, 255), r(8, 44, 240, 156), width=2, border_radius=4)
    pygame.draw.rect(surf, (21, 24, 30, 255), r(11, 46, 234, 23), border_top_left_radius=3, border_top_right_radius=3)
    pygame.draw.line(surf, (8, 10, 14, 255), pt(10, 69), pt(246, 69), 2)
    pygame.draw.polygon(surf, (210, 216, 228, 255), [pt(128, 50), pt(121, 62), pt(135, 62)])

    # Dual separate clear acrylic reel windows
    left_win = r(18, 78, 76, 100)
    right_win = r(162, 78, 76, 100)
    pygame.draw.rect(surf, (12, 14, 19, 255), left_win, border_radius=5)
    pygame.draw.rect(surf, (12, 14, 19, 255), right_win, border_radius=5)

    for win, cx_f, tape_r_f in ((left_win, 57, 46), (right_win, 199, 31)):
        surf.set_clip(win)
        cx, cy = pt(cx_f, 128)
        tr = int(round(tape_r_f * 0.5))
        hr = int(round(21.5 * 0.5))
        pygame.draw.circle(surf, (20, 17, 21, 255), (cx, cy), tr)
        pygame.draw.circle(surf, (232, 235, 242, 255), (cx, cy), hr)
        for k in range(6):
            ang = k * (math.pi / 3.0) + 0.26
            x0 = cx + int(math.cos(ang) * (hr * 0.45))
            y0 = cy + int(math.sin(ang) * (hr * 0.45))
            x1 = cx + int(math.cos(ang) * (hr * 0.80))
            y1 = cy + int(math.sin(ang) * (hr * 0.80))
            pygame.draw.line(surf, (42, 46, 56, 255), (x0, y0), (x1, y1), 2)
        pygame.draw.circle(surf, (24, 27, 34, 255), (cx, cy), max(2, int(hr * 0.34)))
    surf.set_clip(None)
    pygame.draw.rect(surf, (74, 82, 98, 255), left_win, width=1, border_radius=5)
    pygame.draw.rect(surf, (74, 82, 98, 255), right_win, width=1, border_radius=5)

    # Center vertical bridge face label with T-120 stripes + [V|H|S] badge
    lbl = r(99, 78, 58, 100)
    pygame.draw.rect(surf, (242, 236, 218, 255), lbl, border_radius=2)
    pygame.draw.rect(surf, (212, 34, 42, 255), r(99, 78, 58, 11))
    pygame.draw.rect(surf, (238, 108, 30, 255), r(99, 89, 58, 9))
    pygame.draw.rect(surf, (244, 184, 38, 255), r(99, 98, 58, 9))
    pygame.draw.line(surf, (32, 35, 44, 255), pt(106, 115), pt(147, 115), 2)
    pygame.draw.line(surf, (196, 32, 40, 255), pt(106, 125), pt(139, 125), 2)
    pygame.draw.rect(surf, (24, 26, 32, 255), r(107, 155, 42, 17), width=1, border_radius=1)
    pygame.draw.rect(surf, (200, 36, 44, 255), r(24, 186, 12, 6), border_radius=1)
    return pygame.transform.smoothscale(surf, (64, 64))


class DisplayManager:
    """Manages Fullscreen <-> Resizable Windowed switching cleanly while keeping OpenGL 3.3 alive."""

    def __init__(self, start_fullscreen: bool = True, windowed_size: tuple[int, int] = (1280, 720)):
        info = pygame.display.Info()
        self.desktop_w = info.current_w if info.current_w > 0 else 1920
        self.desktop_h = info.current_h if info.current_h > 0 else 1080
        self.windowed_size = windowed_size
        self.fullscreen = False
        self.width = windowed_size[0]
        self.height = windowed_size[1]
        self._icon_surf = _build_vhs_window_icon()
        pygame.display.set_icon(self._icon_surf)

        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
        pygame.display.gl_set_attribute(pygame.GL_DOUBLEBUFFER, 1)

        self.set_fullscreen(start_fullscreen)
        pygame.display.set_icon(self._icon_surf)

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    def mode_label(self) -> str:
        return f"FULLSCREEN ({self.width}x{self.height})" if self.fullscreen else f"WINDOWED ({self.width}x{self.height})"

    def set_fullscreen(self, enable: bool) -> tuple[int, int]:
        self.fullscreen = bool(enable)
        if self.fullscreen:
            flags = pygame.DOUBLEBUF | pygame.OPENGL | pygame.FULLSCREEN
            pygame.display.set_mode((self.desktop_w, self.desktop_h), flags)
        else:
            flags = pygame.DOUBLEBUF | pygame.OPENGL | pygame.RESIZABLE
            pygame.display.set_mode(self.windowed_size, flags)
        surf = pygame.display.get_surface()
        if surf is not None:
            self.width, self.height = surf.get_size()
        glViewport(0, 0, self.width, self.height)
        return self.width, self.height

    def toggle_fullscreen(self) -> tuple[int, int]:
        return self.set_fullscreen(not self.fullscreen)

    def handle_resize(self, w: int, h: int) -> tuple[int, int]:
        if not self.fullscreen and w >= 320 and h >= 200:
            self.windowed_size = (w, h)
            self.width, self.height = w, h
            glViewport(0, 0, self.width, self.height)
        return self.width, self.height


def is_fullscreen_shortcut(event: pygame.event.Event) -> bool:
    if event.type != pygame.KEYDOWN:
        return False
    if event.key == pygame.K_F11:
        return True
    if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and (event.mod & pygame.KMOD_ALT):
        return True
    return False


def compile_shader_program(vert_src: str, frag_src: str) -> int:
    def _compile(src: str, shader_type: int) -> int:
        shader = glCreateShader(shader_type)
        glShaderSource(shader, src)
        glCompileShader(shader)
        if not glGetShaderiv(shader, GL_COMPILE_STATUS):
            log = glGetShaderInfoLog(shader)
            if isinstance(log, bytes):
                log = log.decode("utf-8", errors="replace")
            raise RuntimeError(f"Shader compile error ({shader_type}):\n{log}")
        return shader

    vs = _compile(vert_src, GL_VERTEX_SHADER)
    fs = _compile(frag_src, GL_FRAGMENT_SHADER)
    prog = glCreateProgram()
    glAttachShader(prog, vs)
    glAttachShader(prog, fs)
    glLinkProgram(prog)
    if not glGetProgramiv(prog, GL_LINK_STATUS):
        log = glGetProgramInfoLog(prog)
        if isinstance(log, bytes):
            log = log.decode("utf-8", errors="replace")
        raise RuntimeError(f"Shader link error:\n{log}")
    glDeleteShader(vs)
    glDeleteShader(fs)
    return prog


def create_texture_array(layers_rgba: np.ndarray, smooth: bool = False) -> int:
    """Upload (N, H, W, 4) uint8 RGBA array as GL_TEXTURE_2D_ARRAY (GL_NEAREST for PS1, mipmapped GL_LINEAR for Realism)."""
    arr = np.ascontiguousarray(layers_rgba, dtype=np.uint8)
    n_layers, h, w, channels = arr.shape
    assert channels == 4, f"Expected RGBA (4 channels), got {channels}"

    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D_ARRAY, tex)
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
    glTexImage3D(
        GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8,
        w, h, n_layers, 0,
        GL_RGBA, GL_UNSIGNED_BYTE, arr,
    )
    if smooth:
        glGenerateMipmap(GL_TEXTURE_2D_ARRAY)
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    else:
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_REPEAT)
    glBindTexture(GL_TEXTURE_2D_ARRAY, 0)
    return int(tex)


class Mesh:
    """Static/dynamic VAO+VBO wrapper using the engine's 11-float vertex layout."""

    FLOATS_PER_VERTEX = 11

    def __init__(self, verts: np.ndarray):
        data = np.ascontiguousarray(verts, dtype=np.float32)
        self.vertex_count = len(data) // self.FLOATS_PER_VERTEX
        self.vao = int(glGenVertexArrays(1))
        self.vbo = int(glGenBuffers(1))

        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STATIC_DRAW)

        stride = self.FLOATS_PER_VERTEX * 4
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))   # aPos
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(12))  # aNormal
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(24))  # aUV
        glEnableVertexAttribArray(2)
        glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(32))  # aTexLayer
        glEnableVertexAttribArray(3)
        glVertexAttribPointer(4, 1, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(36))  # aZone
        glEnableVertexAttribArray(4)
        glVertexAttribPointer(5, 1, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(40))  # aEmissive
        glEnableVertexAttribArray(5)

        glBindVertexArray(0)
        glBindBuffer(GL_ARRAY_BUFFER, 0)

    def draw(self) -> None:
        if self.vertex_count <= 0:
            return
        glBindVertexArray(self.vao)
        glDrawArrays(GL_TRIANGLES, 0, self.vertex_count)

    def delete(self) -> None:
        if self.vbo:
            glDeleteBuffers(1, [self.vbo])
            self.vbo = 0
        if self.vao:
            glDeleteVertexArrays(1, [self.vao])
            self.vao = 0


class LowResFBO:
    """Offscreen PS1/Native framebuffer with nearest-neighbor upscaling."""

    def __init__(self, width: int, height: int):
        self.w = 0
        self.h = 0
        self.fbo = 0
        self.color_tex = 0
        self.depth_rbo = 0
        self._allocate(width, height)

    def _allocate(self, width: int, height: int) -> None:
        self.delete()
        self.w = width
        self.h = height

        self.fbo = int(glGenFramebuffers(1))
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)

        self.color_tex = int(glGenTextures(1))
        glBindTexture(GL_TEXTURE_2D, self.color_tex)
        glTexImage2D(
            GL_TEXTURE_2D, 0, GL_RGBA8,
            width, height, 0,
            GL_RGBA, GL_UNSIGNED_BYTE, None,
        )
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, self.color_tex, 0)

        self.depth_rbo = int(glGenRenderbuffers(1))
        glBindRenderbuffer(GL_RENDERBUFFER, self.depth_rbo)
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, width, height)
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, self.depth_rbo)

        status = glCheckFramebufferStatus(GL_FRAMEBUFFER)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        if status != GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(f"LowResFBO incomplete: status={hex(status)}")

    def ensure_size(self, width: int, height: int, smooth: bool = False) -> None:
        if width != self.w or height != self.h:
            self._allocate(width, height)
        filt = GL_LINEAR if smooth else GL_NEAREST
        glBindTexture(GL_TEXTURE_2D, self.color_tex)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filt)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filt)
        glBindTexture(GL_TEXTURE_2D, 0)

    def bind(self) -> None:
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        glViewport(0, 0, self.w, self.h)

    def unbind(self, win_w: int, win_h: int) -> None:
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        glViewport(0, 0, win_w, win_h)

    def delete(self) -> None:
        if self.depth_rbo:
            glDeleteRenderbuffers(1, [self.depth_rbo])
            self.depth_rbo = 0
        if self.color_tex:
            glDeleteTextures(1, [self.color_tex])
            self.color_tex = 0
        if self.fbo:
            glDeleteFramebuffers(1, [self.fbo])
            self.fbo = 0


class OverlayTexture:
    """2D Pygame RGBA surface uploaded to OpenGL for VHS/Bodycam OSD and Launcher UI."""

    def __init__(self, width: int = 640, height: int = 360):
        self.w = width
        self.h = height
        self.surface = pygame.Surface((width, height), pygame.SRCALPHA)
        self.tex = int(glGenTextures(1))
        self._tobytes = getattr(pygame.image, "tobytes", pygame.image.tostring)

        glBindTexture(GL_TEXTURE_2D, self.tex)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        empty = np.zeros((height, width, 4), dtype=np.uint8)
        glTexImage2D(
            GL_TEXTURE_2D, 0, GL_RGBA8,
            width, height, 0,
            GL_RGBA, GL_UNSIGNED_BYTE, empty,
        )
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glBindTexture(GL_TEXTURE_2D, 0)

    def clear(self) -> None:
        self.surface.fill((0, 0, 0, 0))

    def upload(self) -> None:
        raw = self._tobytes(self.surface, "RGBA", True)
        glBindTexture(GL_TEXTURE_2D, self.tex)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, self.w, self.h, GL_RGBA, GL_UNSIGNED_BYTE, raw)
        glBindTexture(GL_TEXTURE_2D, 0)

    def delete(self) -> None:
        if self.tex:
            glDeleteTextures(1, [self.tex])
            self.tex = 0


class PostProcessor:
    """Manages PS1/Native FBO, OSD overlay, and VHS/Bodycam post-processing shader."""

    def __init__(self, settings: AppSettings, win_size: tuple[int, int] = (1280, 720)):
        w, h = settings.internal_size(*win_size)
        self.fbo = LowResFBO(w, h)
        self.overlay = OverlayTexture(640, 360)
        self.program = compile_shader_program(POST_VERT_SRC, POST_FRAG_SRC)
        self.dummy_vao = int(glGenVertexArrays(1))

        glUseProgram(self.program)
        glUniform1i(glGetUniformLocation(self.program, "uSceneTex"), 0)
        glUniform1i(glGetUniformLocation(self.program, "uOverlayTex"), 1)
        self.loc_time = glGetUniformLocation(self.program, "uTime")
        self.loc_res = glGetUniformLocation(self.program, "uResolution")
        self.loc_mode = glGetUniformLocation(self.program, "uFilterMode")
        self.loc_static = glGetUniformLocation(self.program, "uStaticIntensity")
        self.loc_glitch = glGetUniformLocation(self.program, "uGlitchBurst")
        self.loc_vig = glGetUniformLocation(self.program, "uVignetteExtra")
        self.loc_ov_only = glGetUniformLocation(self.program, "uOverlayOnly")
        glUseProgram(0)

    def begin_scene(self, settings: AppSettings, win_w: int = 1280, win_h: int = 720) -> None:
        w, h = settings.internal_size(win_w, win_h)
        self.fbo.ensure_size(w, h, smooth=False)
        self.fbo.bind()
        glEnable(GL_DEPTH_TEST)

    def begin_native_scene(self, win_w: int = 1280, win_h: int = 720) -> None:
        """Render at crisp native window resolution with linear filtering (for Realism Bedroom Hub)."""
        self.fbo.ensure_size(max(320, int(win_w)), max(180, int(win_h)), smooth=True)
        self.fbo.bind()
        glEnable(GL_DEPTH_TEST)

    def present(
        self,
        win_w: int,
        win_h: int,
        elapsed: float,
        settings: AppSettings,
        static_intensity: float = 0.0,
        glitch_burst: float = 0.0,
        vignette_extra: float = 0.0,
        overlay_only: bool = False,
        realism_bypass: bool = False,
    ) -> None:
        self.overlay.upload()
        self.fbo.unbind(win_w, win_h)
        glDisable(GL_DEPTH_TEST)

        glUseProgram(self.program)
        glUniform1f(self.loc_time, elapsed)
        glUniform2f(self.loc_res, float(win_w), float(win_h))
        glUniform1i(self.loc_mode, 5 if realism_bypass else int(settings.filter_mode))
        glUniform1f(self.loc_static, float(static_intensity))
        glUniform1f(self.loc_glitch, float(glitch_burst))
        glUniform1f(self.loc_vig, float(vignette_extra))
        glUniform1f(self.loc_ov_only, 1.0 if overlay_only else 0.0)

        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.fbo.color_tex)
        glActiveTexture(GL_TEXTURE1)
        glBindTexture(GL_TEXTURE_2D, self.overlay.tex)

        glBindVertexArray(self.dummy_vao)
        glDrawArrays(GL_TRIANGLES, 0, 3)

        glBindVertexArray(0)
        glUseProgram(0)
        glEnable(GL_DEPTH_TEST)

    def delete(self) -> None:
        self.fbo.delete()
        self.overlay.delete()
        if self.dummy_vao:
            glDeleteVertexArrays(1, [self.dummy_vao])
            self.dummy_vao = 0
        if self.program:
            glDeleteProgram(self.program)
            self.program = 0

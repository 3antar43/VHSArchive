# VHS ARCHIVE

**A Zero-Asset OpenGL 3.3 Core Engine & 5-Game Retro Horror Anthology**

**VHS Archive** is a real-time 3D graphics engine and playable horror anthology built from scratch in Python using **OpenGL 3.3 Core**, **GLSL `#version 330 core`**, **PyOpenGL**, **NumPy**, and **Pygame/SDL2**. Every 3D level, prop, character mesh, procedural texture layer, post-processing shader, and spatial audio cue is synthesized mathematically at runtime—with **zero external image, 3D model, or audio files**.

![Classic Bedroom Hub](report_assets/v6_hub_player_clean.png)

---

## Key OpenGL 3.3 Core Highlights

* **Dual-Pass Offscreen FBO Pipeline (`engine/gl_core.py`):** Renders 3D geometry to an aspect-adaptive offscreen framebuffer (`LowResFBO` — defaulting to `640×360` and scalable down to `320×180` or up to native display resolution), then streams a `640×360` RGBA HUD surface (`OverlayTexture`) into a bufferless fullscreen post-processing triangle (`POST_VERT_SRC`).
* **Single-Draw-Call Interleaved Batching & 3D Texture Arrays:** Packs 29 procedural RGBA material layers into `GL_TEXTURE_2D_ARRAY` (`GL_NEAREST` in retro mode; mipmapped `GL_LINEAR_MIPMAP_LINEAR` in Realism mode) and encodes `aTexLayer`, `aZone`, and `aEmissive` inside a unified **11-float (44-byte stride) interleaved VBO** so entire multi-story worlds render in minimal `glDrawArrays` calls.
* **PS1 Hardware Emulation (`engine/shaders.py`):** Reproduces PlayStation 1 GTE clip-space vertex snapping (`floor(ndc * uSnapRes + 0.5) / uSnapRes` with near-plane `smoothstep` blending) and 15-bit $4 \times 4$ ordered Bayer matrix dithering (`ps1Dither`).
* **Six Post-Processing Signal Profiles (`POST_FRAG_SRC`):**
  * `BODYCAM TAPE` (fisheye lens warp, scanlines, cool bodycam tint)
  * `ANALOG VHS` (curved CRT glass, rolling tracking bar, bottom head-switching skew, chroma smear, highlight halation, tape dropouts)
  * `35MM FILM` (two-scale organic film grain, cold desaturated tonal curve)
  * `ARCADE CRT` (Trinitron barrel curvature, 180-line scanlines, RGB subpixel aperture-grille mask)
  * `RAW SIGNAL` (unwarped sharp retro grit)
  * `REALISM BYPASS` (native full-resolution clean pass)
* **Interactive Linear-Space ACES Realism Shader (`HUB_REALISM_FRAG_SRC`):** Inspecting the framed bedroom poster toggles seamlessly between Classic PS1/VHS and Native HD photographic rendering (`pow(2.2)` sRGB-to-linear textures, analytical room-corner contact AO, 4-source Blinn-Phong specular + Fresnel sheen, and ACES Filmic tone mapping).
* **Unified 3D Navigation & Spatial Audio (`engine/nav3d.py`, `engine/audio.py`):** Multi-floor 8-way A\* with committed stair-climb state machines, 3D stairwell line-of-sight raycasting, 4-pass crowd separation, and 44.1 kHz NumPy DSP stereo panning + wall occlusion.

---

## Inside the Archive (Bedroom Hub + 5 Playable VHS Tapes)

| Module | Synopsis | Signature Visual & Systems Tech |
| :--- | :--- | :--- |
| **3D Dusk Bedroom Hub** | Roam a 90s suburban bedroom, inspect the wall poster for ACES Realism, sit on the couch to pick tapes, or interact with the bed to sleep & exit. | Real-time CRT TV phosphor bounce light, Ray-AABB 3D VHS box picking (Dev Mode), smoothstep camera transitions |
| **Tape 01: The Backrooms** | Bright fluorescent `36×36` multi-zone labyrinth with an 8-legged arachnid stalker and handheld Xenon flash camera. | Surface-adaptive Chameleon shader matching exact Floor/Wall/Ceiling diffuse ballast irradiance |
| **Tape 02: Pinewoods** | Pitch-black rolling woodland hills with 6 landmarks and analog interference when gazing at the stalker. | Analytical continuous heightfield normals, dual-cone tunnel-vision spotlight, `35MM FILM` grain |
| **Tape 03: The House** | Watertight 3-story manor (`Basement`, `1F`, `2F`) with `ESCAPE` (3 items) and `SURVIVE (3:00)` modes. | Alpha-cutout louver closets, 15 dynamic lights (Zippo + sconces), LKP memory & 3D stairwell LOS |
| **Tape 04: Bloodkeep** | Side-scrolling gothic action-platformer with Crusader & Rapier Duelist heroes, Upper Keep & Underground Sewers, and 2 bosses. | 2D sprite buffer composited through `ARCADE CRT` Trinitron curvature + RGB aperture grille |
| **Tape 05: Nacht der Untoten** | Two-story WWII airfield bunker survival with planked barricades, Mystery Box, 12 procedural 3D guns, and the Ray Gun. | Dynamic 3D A\* barrier unlocking, 4-pass zombie crowd separation, shoulder-pivoted melee swing & plasma lights |

---

## Visual Gallery

| Realism Bedroom (`HUB_REALISM_FRAG_SRC`) | The Backrooms (`Chameleon Ceiling Shader`) |
| :---: | :---: |
| ![Realism Bedroom](report_assets/v5_hub_realism.png) | ![Backrooms Ceiling Camo](report_assets/v5p_backrooms_ceiling_camo.png) |
| **Pinewoods (`Dual-Cone Spotlight`)** | **The House (`Zippo & Louver Closets`)** |
| ![Pinewoods](report_assets/v5p_forest_clean_static.png) | ![The House](report_assets/v5_house_clean_stalker.png) |
| **Bloodkeep (`Arcade CRT Sewers`)** | **Nacht der Untoten (`3D Ray Gun`)** |
| ![Bloodkeep](report_assets/v5_castlevania_sewers_duelist.png) | ![Nacht Ray Gun](report_assets/v4_nacht_raygun.png) |

---

## Quick Start

### Prerequisites
* Python **3.10+** (tested on Python 3.11)
* OpenGL **3.3 Core** compatible GPU/drivers

### Install & Run
```bash
pip install -r requirements.txt
python main.py
```

### Optional CLI Flags
```bash
python main.py --windowed                  # Launch in resizable 1280x720 window
python main.py --dev                       # Start with Dev Mode enabled
python main.py --game house                # Jump straight into a tape (backrooms|forest|house|castlevania|nacht)
python main.py --hub-style realism         # Start in menu | box | realism bedroom style
python main.py --filter bodycam            # Override shader (bodycam|puppet|silenthill|crt|clean)
```

*(Pre-built standalone Windows executables `VHS_Archive.exe` can be attached under GitHub **Releases**.)*

---

## Controls Reference

### Player Controls (Default Shipping Mode)
| Context | Input | Action |
| :--- | :--- | :--- |
| **Global** | `ESC` / `F11` / `M` | Settings / Pause Menu &bull; Fullscreen Toggle &bull; Mute |
| **Bedroom Hub** | `WASD` + `Mouse` / `E` / `Click` | Walk &bull; Sit on Couch &bull; **Inspect Poster (Classic ↔ Realism)** &bull; **Bed (Sleep Exit)** |
| **Seated on Couch** | `Arrows` or `1`–`5` / `T` / `ENTER` / `TAB` | Browse Tapes &bull; Toggle Tape Mode/Hero (Tapes 03–05) &bull; Play &bull; Stand Up |
| **Tapes 01–03** | `WASD` / `Shift` / `C` / `F` or `RMB` / `E` | Move / Sprint / Crouch (03) / Flash (01), Flashlight (02), Lighter (03) / Interact |
| **Tape 04 (Bloodkeep)** | `A`/`D` / `W`/`S` / `Space` / `J` / `K` / `Q` | Move / Stairs / Jump / Primary Attack / Sub-Weapon / Swap Sub-Weapon |
| **Tape 05 (Nacht)** | `WASD` / `LMB`/`RMB` / `R` / `1`–`2` / `F` / `Hold E` | Move / Fire & ADS / Reload / Swap Guns / Knife / Buy Doors & Mystery Box |

### Dev Mode Shortcuts (`ESC` → `[D] DEV MODE: ON` in Hub, or `--dev`)
* `V` / `P` — Cycle all 5 post-processing shaders & 5 offscreen FBO resolutions live
* `H` / `G` — Cycle Bedroom Hub Styles (`CLASSIC MENU`, `VHS BOX`, `REALISM`) & `DETAILED` vs `GEOMETRIC` meshes
* `N` / `F3` — Noclip Fly (Tapes 01–03), Godmode (Tape 04), Weapon Debug (Tape 05)
* `F4`–`F8` — Weapon cycle, `+50,000` points, Max Ammo, Godmode, Skip Round (Tape 05)

---

## Technical Documentation

For full OpenGL 3.3 Core pipeline diagrams, mathematical equations (MVP matrices, GTE clip-space snapping, Bayer dithering, Half-Lambert diffuse, Blinn-Phong + ACES tone mapping), GLSL snippets, and verification tables, see:
* [PROJECT_REPORT.md](PROJECT_REPORT.md)
* [PROJECT_REPORT.html](PROJECT_REPORT.html) / [PROJECT_REPORT.pdf](PROJECT_REPORT.pdf)

---

## Project Structure

```text
OpenGLproject/
├── main.py                  # Application entry point & CLI flags
├── requirements.txt         # Runtime dependencies (pygame, numpy, PyOpenGL)
├── PROJECT_REPORT.md        # Full OpenGL 3.3 Core engineering report
├── PROJECT_REPORT.html      # Print-ready HTML report
├── PROJECT_REPORT.pdf       # Exported PDF engineering report
├── report_assets/           # Hardware-captured OpenGL screenshots
├── engine/
│   ├── audio.py             # 44.1 kHz NumPy procedural DSP & 3D spatial mixer
│   ├── gl_core.py           # OpenGL 3.3 Core context, FBOs, VBOs, PostProcessor
│   ├── math3d.py            # Perspective, LookAt & TRS matrix builders
│   ├── mesh_primitives.py   # Procedural sculpted low-poly geometry builders
│   ├── nav3d.py             # Unified 3D multi-floor A*, stair state machine & crowd solver
│   ├── pause_menu.py        # Shared ESC Pause & Dev Mode gating overlay
│   ├── shaders.py           # All GLSL 330 Core vertex, scene & post-process shaders
│   └── textures.py          # Procedural RGBA 2D-array texture synthesizers
└── games/
    ├── hub_launcher.py      # 3D Dusk Bedroom Hub (Classic, VHS Box, ACES Realism)
    ├── backrooms.py         # Tape 01: The Backrooms
    ├── forest.py            # Tape 02: Pinewoods
    ├── house.py             # Tape 03: The House
    ├── castlevania.py       # Tape 04: Bloodkeep
    └── nacht.py             # Tape 05: Nacht der Untoten
```

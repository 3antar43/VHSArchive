"""Main entry point for the PS1 / VHS Horror Prototype Suite (3 Selectable Bedroom Hubs + 5 VHS Tapes).

Run `python main.py` to spawn inside the 3D Dusk Bedroom Hub (Classic Menu default, press [H] to cycle
between Classic Menu, Physical 3D VHS Box, and Native HD Realism Bedroom, or [G] for Detailed vs Geometric assets):
  - Sit on the couch (E / Click) to select a VHS tape:
      * Tape 01: The Backrooms (Bright Fluorescent Bodycam, 36x36 Map, 8-Legged Arachnid Chameleon Stalker)
      * Tape 02: Pinewoods (Near Pitch-Black Woods, Sparse Gravel Trails, Tunnel-Vision Flashlight, Sharp Static)
      * Tape 03: The House (Coherent 3-Story Manor, Unified 3D Stairwell Pathfinding, Lighter & Louver Closets)
      * Tape 04: Bloodkeep (2D Castlevania, Crusader Whip / Rapier Duelist, Underground Sewers Route, 2 Bosses)
      * Tape 05: Nacht der Untoten (CoD: WaW Bunker Zombies, Dynamic 3D A* Barriers, 12 Guns + Ray Gun)

Optional CLI shortcuts:
  python main.py --game backrooms | forest | house | castlevania | nacht
  python main.py --hub-style menu | box | realism
  python main.py --house-mode escape | timed
  python main.py --cv-char knight | duelist
  python main.py --nacht-mode classic | rampage
  python main.py --filter bodycam | puppet | silenthill | crt | clean
  python main.py --geometric
  python main.py --windowed
"""

import argparse
import sys
import pygame
from OpenGL.GL import *

from engine.audio import SoundBank
from engine.gl_core import AppSettings, DisplayManager, PostProcessor
from games.backrooms import run_backrooms
from games.castlevania import run_castlevania
from games.forest import run_forest
from games.house import run_house
from games.hub_launcher import run_hub_launcher
from games.nacht import run_nacht


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PS1 / VHS Horror Prototype Suite")
    parser.add_argument(
        "--game",
        choices=("launcher", "backrooms", "forest", "house", "castlevania", "nacht"),
        default="launcher",
        help="Start in the 3D Bedroom Hub (default) or jump directly into a tape.",
    )
    parser.add_argument(
        "--hub-style",
        choices=("menu", "box", "realism"),
        default="menu",
        help="Initial Bedroom Hub style: menu (Classic Menu default), box (Physical 3D VHS Box), realism (HD).",
    )
    parser.add_argument(
        "--house-mode",
        choices=("escape", "timed"),
        default="escape",
        help="Initial mode for Tape 03: The House (escape = 3 items, timed = 3:00 auto-unlock).",
    )
    parser.add_argument(
        "--cv-char",
        choices=("knight", "duelist"),
        default="knight",
        help="Initial playable character for Tape 04: Bloodkeep (knight = Crusader Whip, duelist = Rapier Duelist).",
    )
    parser.add_argument(
        "--nacht-mode",
        choices=("classic", "rampage"),
        default="classic",
        help="Initial mode for Tape 05: Nacht der Untoten (classic = 10s downtime, rampage = 2.5s + instant sprinters).",
    )
    parser.add_argument(
        "--filter",
        choices=("bodycam", "puppet", "silenthill", "crt", "clean", "vhs", "ps1"),
        default=None,
        help="Override all games with a fixed filter preset (default: each tape uses its signature shader).",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Start with Dev Mode enabled (exposes filter/resolution toggles, debug fly/godmode, and extra hub modes).",
    )
    parser.add_argument(
        "--geometric",
        action="store_true",
        help="Start with geometric block models instead of detailed models (also toggleable in Dev Mode).",
    )
    parser.add_argument(
        "--windowed",
        action="store_true",
        help="Start in a resizable 1280x720 window instead of fullscreen (toggle anytime with F11).",
    )
    parser.add_argument(
        "--mute",
        action="store_true",
        help="Start with audio muted.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    pygame.mixer.pre_init(44100, -16, 2, 1024)
    pygame.init()

    display = DisplayManager(start_fullscreen=not args.windowed, windowed_size=(1280, 720))
    glEnable(GL_DEPTH_TEST)

    filter_map = {
        "bodycam": 0,
        "puppet": 1, "vhs": 1,
        "silenthill": 2,
        "crt": 3,
        "clean": 4, "ps1": 4,
    }
    settings = AppSettings(
        filter_mode=filter_map[args.filter] if args.filter else 1,
        res_preset=0,
        muted=bool(args.mute),
        vertex_snap=True,
        filter_override=(args.filter is not None),
        hub_style=args.hub_style,
        detailed_models=not bool(args.geometric),
        dev_mode=bool(args.dev),
    )
    audio = SoundBank()
    post = PostProcessor(settings, display.size)

    state = args.game
    house_mode = args.house_mode
    cv_hero = args.cv_char
    nacht_mode = args.nacht_mode
    return_seated = False
    try:
        while state != "quit":
            if state == "launcher":
                state, house_mode, cv_hero, nacht_mode = run_hub_launcher(
                    display, post, settings, audio,
                    start_seated=return_seated,
                    house_mode=house_mode,
                    cv_hero=cv_hero,
                    nacht_mode=nacht_mode,
                )
            elif state == "backrooms":
                state = run_backrooms(display, post, settings, audio)
                return_seated = True
            elif state == "forest":
                state = run_forest(display, post, settings, audio)
                return_seated = True
            elif state == "house":
                state = run_house(display, post, settings, audio, mode=house_mode)
                return_seated = True
            elif state == "castlevania":
                state = run_castlevania(display, post, settings, audio, hero_id=cv_hero)
                return_seated = True
            elif state == "nacht":
                state = run_nacht(display, post, settings, audio, mode=nacht_mode)
                return_seated = True
            else:
                break
    finally:
        audio.stop_all()
        post.delete()
        pygame.quit()

    sys.exit(0)


if __name__ == "__main__":
    main()

"""Procedural NumPy horror audio synthesizer for Backrooms, Pinewoods, The House, and Bedroom Hub."""

import numpy as np
import pygame

SR = 44100


def _to_sound(left: np.ndarray, right: np.ndarray | None = None, gain: float = 0.35) -> pygame.mixer.Sound:
    if right is None:
        right = left
    peak = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-6)
    scale = (gain / peak) * 32767.0
    l16 = np.clip(left * scale, -32767, 32767).astype(np.int16)
    r16 = np.clip(right * scale, -32767, 32767).astype(np.int16)
    stereo = np.ascontiguousarray(np.column_stack((l16, r16)))
    return pygame.sndarray.make_sound(stereo)


def _fft_filter_loop(signal: np.ndarray, sr: int, response_fn) -> np.ndarray:
    """Periodic FFT filter that preserves seamless looping with zero edge clicks."""
    spec = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(len(signal), d=1.0 / sr)
    spec *= response_fn(freqs)
    return np.fft.irfft(spec, n=len(signal))


# =============================================================================
# 1. BACKROOMS AUDIO (Authentic Fluorescent Ballast Hum + Zone Sub-Drone)
# =============================================================================
def create_backrooms_hum(duration: float = 6.0, sr: int = SR) -> pygame.mixer.Sound:
    """Authentic Backrooms overhead fluorescent magnetic-ballast hum (zero wind noise)."""
    n = int(sr * duration)
    t = np.linspace(0.0, duration, n, endpoint=False)
    rng = np.random.default_rng(4040)

    f120_a = 719.0 / duration
    f120_b = 721.0 / duration
    f240_a = 1439.0 / duration
    f240_b = 1441.0 / duration

    hum_l = (
        0.38 * np.sin(2.0 * np.pi * 60.0 * t)
        + 0.44 * np.sin(2.0 * np.pi * f120_a * t)
        + 0.40 * np.sin(2.0 * np.pi * f120_b * t + 0.35)
        + 0.14 * np.sin(2.0 * np.pi * 180.0 * t + 0.6)
        + 0.16 * np.sin(2.0 * np.pi * f240_a * t + 0.2)
        + 0.10 * np.sin(2.0 * np.pi * f240_b * t + 1.1)
        + 0.06 * np.sin(2.0 * np.pi * 300.0 * t + 0.4)
        + 0.07 * np.sin(2.0 * np.pi * 360.0 * t + 0.9)
        + 0.025 * np.sin(2.0 * np.pi * 480.0 * t)
    )
    hum_r = (
        0.38 * np.sin(2.0 * np.pi * 60.0 * t + 0.22)
        + 0.40 * np.sin(2.0 * np.pi * f120_a * t + 0.85)
        + 0.44 * np.sin(2.0 * np.pi * f120_b * t)
        + 0.14 * np.sin(2.0 * np.pi * 180.0 * t + 1.2)
        + 0.10 * np.sin(2.0 * np.pi * f240_a * t + 0.9)
        + 0.16 * np.sin(2.0 * np.pi * f240_b * t + 0.1)
        + 0.06 * np.sin(2.0 * np.pi * 300.0 * t + 1.3)
        + 0.07 * np.sin(2.0 * np.pi * 360.0 * t + 0.2)
        + 0.025 * np.sin(2.0 * np.pi * 480.0 * t + 0.7)
    )

    hum_l = np.tanh(hum_l * 1.15)
    hum_r = np.tanh(hum_r * 1.15)

    air_l = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 2400.0) / 1200.0) ** 2))
    air_r = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 2400.0) / 1200.0) ** 2))
    air_l /= max(float(np.max(np.abs(air_l))), 1e-6)
    air_r /= max(float(np.max(np.abs(air_r))), 1e-6)

    return _to_sound(hum_l + air_l * 0.022, hum_r + air_r * 0.022, gain=0.28)


def create_backrooms_dread_drone(duration: float = 6.0, sr: int = SR) -> pygame.mixer.Sound:
    """Deep eerie electrical transformer sub-drone for Maintenance & Red Corridor."""
    n = int(sr * duration)
    t = np.linspace(0.0, duration, n, endpoint=False)
    sub_l = (
        0.55 * np.sin(2.0 * np.pi * (252.0 / duration) * t)
        + 0.42 * np.sin(2.0 * np.pi * (255.0 / duration) * t + 0.5)
        + 0.24 * np.sin(2.0 * np.pi * (504.0 / duration) * t)
        + 0.14 * np.sin(2.0 * np.pi * (507.0 / duration) * t + 0.9)
        + 0.09 * np.sin(2.0 * np.pi * (756.0 / duration) * t)
    )
    sub_r = (
        0.55 * np.sin(2.0 * np.pi * (252.0 / duration) * t + 0.3)
        + 0.42 * np.sin(2.0 * np.pi * (255.0 / duration) * t + 1.1)
        + 0.24 * np.sin(2.0 * np.pi * (504.0 / duration) * t + 0.4)
        + 0.14 * np.sin(2.0 * np.pi * (507.0 / duration) * t)
        + 0.09 * np.sin(2.0 * np.pi * (756.0 / duration) * t + 0.6)
    )
    return _to_sound(np.tanh(sub_l), np.tanh(sub_r), gain=0.24)


# =============================================================================
# 2. FOREST NOCTURNAL WOODLAND AUDIO (Crickets, Owls, Leaves, Twigs)
# =============================================================================
def _add_cricket_voice(
    buf: np.ndarray,
    t: np.ndarray,
    carrier_hz: float,
    chirp_times: list[float],
    pulses_per_chirp: int,
    pulse_rate: float,
    amp: float,
) -> None:
    """Render realistic field-cricket pulse-modulated trills onto a looping buffer."""
    dur = float(t[-1] + (t[1] - t[0]))
    carrier = (
        0.82 * np.sin(2.0 * np.pi * carrier_hz * t)
        + 0.18 * np.sin(2.0 * np.pi * (carrier_hz * 2.0) * t)
    )
    env = np.zeros_like(t)
    pulse_period = 1.0 / pulse_rate
    pulse_len = pulse_period * 0.52
    for t0 in chirp_times:
        for p in range(pulses_per_chirp):
            p_start = (t0 + p * pulse_period) % dur
            dt_p = (t - p_start) % dur
            active = dt_p < pulse_len
            if np.any(active):
                u = dt_p[active] / pulse_len
                env[active] += np.sin(np.pi * u) ** 1.4
    buf += carrier * np.minimum(env, 1.0) * amp


def create_forest_night_bed(duration: float = 12.0, sr: int = SR) -> pygame.mixer.Sound:
    """Nocturnal woodland ambience: stereo field crickets + whisper-quiet steady canopy air (NO beach waves)."""
    n = int(sr * duration)
    t = np.linspace(0.0, duration, n, endpoint=False)
    rng = np.random.default_rng(7721)

    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    # Voice 1 (Left-biased near cricket, 4.18 kHz, steady 3-pulse nocturnal chirps with natural pauses)
    c1_times = [0.25, 1.15, 2.02, 2.95, 4.30, 5.18, 6.08, 7.65, 8.55, 9.48, 10.75]
    v1 = np.zeros(n, dtype=np.float64)
    _add_cricket_voice(v1, t, 4180.0, c1_times, pulses_per_chirp=3, pulse_rate=27.0, amp=0.55)
    left += v1 * 0.90
    right += v1 * 0.32

    # Voice 2 (Right-biased cricket, 4.44 kHz, 4-pulse trills)
    c2_times = [0.70, 1.68, 3.25, 4.15, 5.05, 6.60, 7.50, 8.42, 9.95, 10.90]
    v2 = np.zeros(n, dtype=np.float64)
    _add_cricket_voice(v2, t, 4440.0, c2_times, pulses_per_chirp=4, pulse_rate=30.0, amp=0.48)
    left += v2 * 0.30
    right += v2 * 0.88

    # Voice 3 (Distant soft background tree-cricket, 4.72 kHz, centered)
    c3_times = [0.05, 1.55, 2.75, 4.65, 5.90, 7.20, 8.95, 10.20, 11.35]
    v3 = np.zeros(n, dtype=np.float64)
    _add_cricket_voice(v3, t, 4720.0, c3_times, pulses_per_chirp=3, pulse_rate=24.0, amp=0.24)
    left += v3 * 0.65
    right += v3 * 0.65

    # Whisper-quiet STEADY high-canopy pine needle night air (NO rhythmic wave swelling!)
    def canopy_resp(f):
        return np.exp(-((f - 1450.0) / 850.0) ** 2) * np.clip((f - 450.0) / 350.0, 0.0, 1.0)

    air_l = _fft_filter_loop(rng.standard_normal(n), sr, canopy_resp)
    air_r = _fft_filter_loop(rng.standard_normal(n), sr, canopy_resp)
    air_l /= max(float(np.max(np.abs(air_l))), 1e-6)
    air_r /= max(float(np.max(np.abs(air_r))), 1e-6)

    left += air_l * 0.14
    right += air_r * 0.14
    return _to_sound(left, right, gain=0.17)


def create_owl_hoot(variant: int = 0, sr: int = SR) -> pygame.mixer.Sound:
    """Distant haunting woodland owl hoot ('hoo... hoo-hoo... hooo') with soft forest echo."""
    dur = 2.6
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(510 + variant)

    base_f = 372.0 if variant == 0 else 328.0
    # (start_s, length_s, amp, pitch_drop_hz)
    notes = (
        [(0.05, 0.24, 0.72, 18.0), (0.55, 0.14, 0.60, 12.0), (0.76, 0.17, 0.68, 16.0), (1.16, 0.44, 0.85, 32.0)]
        if variant == 0
        else [(0.06, 0.30, 0.76, 22.0), (0.58, 0.16, 0.65, 14.0), (0.98, 0.48, 0.82, 28.0)]
    )

    sig = np.zeros(n, dtype=np.float64)
    breath_noise = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - base_f * 1.4) / 260.0) ** 2))
    breath_noise /= max(float(np.max(np.abs(breath_noise))), 1e-6)

    for start, length, amp, drop in notes:
        mask = (t >= start) & (t < start + length)
        if not np.any(mask):
            continue
        u = (t[mask] - start) / length
        env = np.sin(np.pi * u) ** 1.35 * amp
        # Instantaneous frequency glide downward
        inst_f = base_f - drop * (u ** 1.2)
        phase = 2.0 * np.pi * np.cumsum(inst_f) / sr
        tone = (
            0.84 * np.sin(phase)
            + 0.12 * np.sin(2.0 * phase)
            + 0.04 * np.sin(3.0 * phase)
            + breath_noise[mask] * 0.09
        )
        sig[mask] += tone * env

    # Subtle distant wooded multi-tap echo
    echo = np.zeros(n, dtype=np.float64)
    for delay_s, att in ((0.24, 0.30), (0.52, 0.16), (0.85, 0.08)):
        d_samp = int(delay_s * sr)
        if d_samp < n:
            echo[d_samp:] += sig[:-d_samp] * att
    full = sig + _fft_filter_loop(echo, sr, lambda f: 1.0 / (1.0 + (f / 700.0) ** 2))
    return _to_sound(full, np.roll(full, 140), gain=0.22)


def create_leaf_rustle(variant: int = 0, sr: int = SR) -> pygame.mixer.Sound:
    """Dry autumn/pine leaf rustle in branches (crisp high-mid irregular foliage flutter)."""
    dur = 1.25 if variant == 0 else 0.95
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(620 + variant)

    def leaf_resp(f):
        hp = np.clip((f - 1150.0) / 600.0, 0.0, 1.0)
        lp = 1.0 / (1.0 + (f / 5200.0) ** 2.2)
        return hp * lp

    raw_l = _fft_filter_loop(rng.standard_normal(n), sr, leaf_resp)
    raw_r = _fft_filter_loop(rng.standard_normal(n), sr, leaf_resp)
    raw_l /= max(float(np.max(np.abs(raw_l))), 1e-6)
    raw_r /= max(float(np.max(np.abs(raw_r))), 1e-6)

    # Irregular multi-burst rustling envelope
    env = np.zeros(n, dtype=np.float64)
    bursts = [(0.08, 0.28, 0.7), (0.28, 0.36, 1.0), (0.56, 0.40, 0.65), (0.82, 0.32, 0.38)]
    for b0, bl, ba in bursts:
        if b0 + bl > dur:
            bl = max(0.05, dur - b0)
        m = (t >= b0) & (t < b0 + bl)
        if np.any(m):
            u = (t[m] - b0) / bl
            flutter = 0.65 + 0.35 * np.sin(2.0 * np.pi * (11.0 + variant * 4.0) * t[m])
            env[m] += (np.sin(np.pi * u) ** 1.3) * ba * flutter

    return _to_sound(raw_l * env, raw_r * env, gain=0.19)


def create_twig_snap(sr: int = SR) -> pygame.mixer.Sound:
    """Sharp dry woodland twig snap in the dark."""
    dur = 0.26
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(744)
    crack_env = np.exp(-t * 95.0) * np.minimum(t / 0.002, 1.0)
    t2 = np.maximum(t - 0.022, 0.0)
    crack2 = (t >= 0.022) * np.exp(-t2 * 75.0) * 0.65
    wood = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 2200.0) / 1100.0) ** 2))
    wood /= max(float(np.max(np.abs(wood))), 1e-6)
    knock = np.sin(2.0 * np.pi * 480.0 * t) * np.exp(-t * 65.0) * 0.40
    sig = wood * (crack_env + crack2) + knock
    return _to_sound(sig, np.roll(sig, 28), gain=0.26)


# =============================================================================
# 3. THE HOUSE HORROR AUDIO (Lighter, Doors, Gas-Mask Stalker, F&H Piano, DbD Chase)
# =============================================================================
def create_lighter_open(sr: int = SR) -> pygame.mixer.Sound:
    """Crisp metallic Zippo flip-top clink + flint spark scrape + warm flame catch."""
    dur = 0.38
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(3101)

    # 1. Metallic flip-top lid clink at t=0.00s
    clink_env = np.exp(-t * 36.0) * np.minimum(t / 0.0015, 1.0)
    clink = (
        0.55 * np.sin(2.0 * np.pi * 3180.0 * t)
        + 0.40 * np.sin(2.0 * np.pi * 5040.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 6820.0 * t)
    ) * clink_env

    # 2. Flint wheel spark scrape at t=0.10s..0.16s
    tf = np.maximum(t - 0.10, 0.0)
    flint_env = (t >= 0.10) * np.exp(-tf * 55.0) * np.minimum(tf / 0.004, 1.0)
    spark = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.clip((f - 3200.0) / 1500.0, 0.0, 1.0))
    spark /= max(float(np.max(np.abs(spark))), 1e-6)

    # 3. Soft warm flame catch whoosh at t=0.14s..0.35s
    tw = np.maximum(t - 0.14, 0.0)
    flame_env = (t >= 0.14) * np.exp(-tw * 13.0) * np.minimum(tw / 0.025, 1.0)
    flame = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 290.0) / 210.0) ** 2))
    flame /= max(float(np.max(np.abs(flame))), 1e-6)

    sig = clink * 0.72 + spark * flint_env * 0.75 + flame * flame_env * 0.55
    return _to_sound(sig, sig, gain=0.30)


def create_lighter_close(sr: int = SR) -> pygame.mixer.Sound:
    """Crisp metallic Zippo lid snap shut."""
    dur = 0.18
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    e1 = np.exp(-t * 58.0) * np.minimum(t / 0.0015, 1.0)
    t2 = np.maximum(t - 0.022, 0.0)
    e2 = (t >= 0.022) * np.exp(-t2 * 72.0) * 0.75
    ping = (
        0.55 * np.sin(2.0 * np.pi * 2780.0 * t)
        + 0.40 * np.sin(2.0 * np.pi * 4520.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 1240.0 * t)
    )
    sig = ping * (e1 + e2)
    return _to_sound(sig, sig, gain=0.28)


def create_door_creak(sr: int = SR) -> pygame.mixer.Sound:
    """Haunted wooden door hinge creak + latch click."""
    dur = 0.54
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(3202)

    # Initial latch click
    latch = rng.standard_normal(n) * np.exp(-t * 140.0) * 0.45

    # Stick-slip wooden hinge squeak
    tc = np.maximum(t - 0.04, 0.0)
    creak_env = (t >= 0.04) * np.sin(np.pi * np.clip(tc / (dur - 0.05), 0.0, 1.0)) ** 1.1
    f_sweep = 270.0 + 165.0 * np.sin(np.pi * np.clip(tc / 0.46, 0.0, 1.0)) + 28.0 * np.sin(2.0 * np.pi * 19.0 * tc)
    phase = 2.0 * np.pi * np.cumsum(f_sweep) / sr
    creak = (0.50 * np.sin(phase) + 0.32 * np.sin(2.0 * phase) + 0.18 * np.sin(3.0 * phase)) * creak_env
    # Modulate creak with jerky stick-slip friction
    creak *= 0.65 + 0.35 * np.sin(2.0 * np.pi * 23.0 * tc)

    sig = latch + creak * 0.72
    return _to_sound(sig, sig, gain=0.26)


def create_deadbolt_unlock(sr: int = SR) -> pygame.mixer.Sound:
    """Heavy metallic front-door deadbolt unlock clunk."""
    dur = 0.42
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(3210)
    e1 = np.exp(-t * 55.0) * np.minimum(t / 0.002, 1.0)
    t2 = np.maximum(t - 0.14, 0.0)
    e2 = (t >= 0.14) * np.exp(-t2 * 38.0) * np.minimum(t2 / 0.003, 1.0)
    metal = (
        0.5 * np.sin(2.0 * np.pi * 420.0 * t)
        + 0.4 * np.sin(2.0 * np.pi * 1180.0 * t)
        + 0.3 * np.sin(2.0 * np.pi * 2350.0 * t)
    )
    grit = rng.standard_normal(n) * 0.35
    sig = (metal + grit) * (e1 * 0.7 + e2 * 1.0)
    return _to_sound(sig, sig, gain=0.34)


def create_stalker_step(muffled: bool = False, sr: int = SR) -> pygame.mixer.Sound:
    """Heavy menacing Jason-boot stomp (clear on same floor, low-passed muffled through ceilings)."""
    dur = 0.22
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(3301 if not muffled else 3302)

    env = np.exp(-t * 24.0) * np.minimum(t / 0.008, 1.0)
    thud = np.sin(2.0 * np.pi * (62.0 - 24.0 * t / dur) * t) * env
    impact = _fft_filter_loop(
        rng.standard_normal(n), sr,
        lambda f: (1.0 / (1.0 + (f / 180.0) ** 3.0)) if muffled else (1.0 / (1.0 + (f / 720.0) ** 2.0)),
    )
    impact /= max(float(np.max(np.abs(impact))), 1e-6)
    sig = thud * 0.82 + impact * env * (0.45 if muffled else 0.58)
    return _to_sound(sig, sig, gain=0.32 if not muffled else 0.26)


def create_gasmask_breath(sr: int = SR) -> pygame.mixer.Sound:
    """Slow eerie muffled exhale through a WW2 rubber 'elephant' gas-mask filter hose."""
    dur = 1.15
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(3350)

    def mask_formants(f):
        f1 = 0.80 * np.exp(-((f - 390.0) / 130.0) ** 2)
        f2 = 0.65 * np.exp(-((f - 980.0) / 220.0) ** 2)
        f3 = 0.35 * np.exp(-((f - 1950.0) / 380.0) ** 2)
        return f1 + f2 + f3

    breath = _fft_filter_loop(rng.standard_normal(n), sr, mask_formants)
    breath /= max(float(np.max(np.abs(breath))), 1e-6)
    # Slow exhale arc + faint rubber valve flutter
    env = (np.sin(np.pi * (t / dur)) ** 1.4) * (0.82 + 0.18 * np.sin(2.0 * np.pi * 14.0 * t))
    sig = breath * env
    return _to_sound(sig, sig, gain=0.22)


def create_detect_piano_sting(sr: int = SR) -> pygame.mixer.Sound:
    """Fear & Hunger (1)-inspired stark dissonant cavernous piano slam when spotted."""
    dur = 2.65
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(3404)

    # Unsettling minor-2nd & tritone piano slam cluster (C2, F#2, G2, C#4, D4, G#4)
    cluster = [
        (65.41,  0.90, 1.35),   # C2 deep slam
        (92.50,  0.72, 1.45),   # F#2 tritone dread
        (98.00,  0.65, 1.50),   # G2 harsh minor-2nd rub against F#2
        (277.18, 0.58, 1.95),   # C#4 stark upper sting
        (293.66, 0.62, 2.00),   # D4 shrieking minor-2nd clash with C#4
        (415.30, 0.42, 2.35),   # G#4 chilling cold overtone
    ]

    sig_l = np.zeros(n, dtype=np.float64)
    sig_r = np.zeros(n, dtype=np.float64)

    for idx, (freq, amp, decay) in enumerate(cluster):
        # Piano hammer strike: fast attack, rich inharmonic upper partials decaying quicker than fundamental
        att = np.minimum(t / 0.004, 1.0)
        f_detune = freq * (1.0 + (0.0028 if idx % 2 == 0 else -0.0025))
        note_l = (
            0.55 * np.sin(2.0 * np.pi * freq * t) * np.exp(-t * decay)
            + 0.30 * np.sin(2.0 * np.pi * f_detune * t + 0.3) * np.exp(-t * (decay * 1.15))
            + 0.24 * np.sin(2.0 * np.pi * (freq * 2.003) * t) * np.exp(-t * (decay * 2.1))
            + 0.16 * np.sin(2.0 * np.pi * (freq * 3.008) * t) * np.exp(-t * (decay * 3.2))
            + 0.10 * np.sin(2.0 * np.pi * (freq * 4.02) * t) * np.exp(-t * (decay * 4.5))
        ) * att * amp
        note_r = (
            0.55 * np.sin(2.0 * np.pi * f_detune * t + 0.1) * np.exp(-t * decay)
            + 0.30 * np.sin(2.0 * np.pi * freq * t + 0.5) * np.exp(-t * (decay * 1.15))
            + 0.24 * np.sin(2.0 * np.pi * (freq * 2.003) * t + 0.2) * np.exp(-t * (decay * 2.1))
            + 0.16 * np.sin(2.0 * np.pi * (freq * 3.008) * t) * np.exp(-t * (decay * 3.2))
        ) * att * amp
        sig_l += note_l
        sig_r += note_r

    # Sharp felt/wood piano hammer key-slam thump at t=0
    hammer = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 680.0) / 520.0) ** 2))
    hammer /= max(float(np.max(np.abs(hammer))), 1e-6)
    h_env = np.exp(-t * 75.0) * 0.55
    sig_l += hammer * h_env
    sig_r += hammer * h_env

    # Cold cavernous room reverb reflections
    rev_l = np.zeros(n, dtype=np.float64)
    rev_r = np.zeros(n, dtype=np.float64)
    for d_s, gain_r in ((0.085, 0.32), (0.19, 0.24), (0.34, 0.17), (0.55, 0.11), (0.82, 0.06)):
        ds = int(d_s * sr)
        if ds < n:
            rev_l[ds:] += sig_r[:-ds] * gain_r
            rev_r[ds:] += sig_l[:-ds] * gain_r
    rev_l = _fft_filter_loop(rev_l, sr, lambda f: 1.0 / (1.0 + (f / 1400.0) ** 2))
    rev_r = _fft_filter_loop(rev_r, sr, lambda f: 1.0 / (1.0 + (f / 1400.0) ** 2))

    return _to_sound(np.tanh((sig_l + rev_l) * 0.85), np.tanh((sig_r + rev_r) * 0.85), gain=0.40)


def create_terror_heartbeat(duration: float = 2.0, sr: int = SR) -> pygame.mixer.Sound:
    """Dead-by-Daylight style terror-radius low heartbeat + tense sub-pressure loop."""
    n = int(sr * duration)
    t = np.linspace(0.0, duration, n, endpoint=False)
    sig = np.zeros(n, dtype=np.float64)
    # Two heavy muffled lub-dub heartbeats in 2.0s (60 BPM tense pulse)
    for beat0 in (0.0, 1.0):
        t1 = (t - beat0) % duration
        e1 = np.exp(-t1 * 24.0) * np.minimum(t1 / 0.012, 1.0)
        t2 = (t - (beat0 + 0.22)) % duration
        e2 = np.exp(-t2 * 26.0) * np.minimum(t2 / 0.012, 1.0)
        sig += np.sin(2.0 * np.pi * 52.0 * t1) * e1 + 0.72 * np.sin(2.0 * np.pi * 45.0 * t2) * e2
    # Subtle brooding D1/Eb1 bass pressure
    pressure = 0.16 * np.sin(2.0 * np.pi * 36.5 * t) + 0.10 * np.sin(2.0 * np.pi * 39.0 * t)
    return _to_sound(sig * 0.85 + pressure, sig * 0.85 + pressure, gain=0.28)


def create_chase_dbd_loop(duration: float = 4.0, sr: int = SR) -> pygame.mixer.Sound:
    """Subdued Dead-by-Daylight inspired chase tension loop (taut muted bass/tom pulse + eerie low strings)."""
    n = int(sr * duration)
    t = np.linspace(0.0, duration, n, endpoint=False)
    rng = np.random.default_rng(3550)

    # 8 tight muted percussive bass/tom hits in 4.0s (120 BPM urgent heartbeat-like drive)
    perc = np.zeros(n, dtype=np.float64)
    step_len = duration / 8.0
    for i in range(8):
        dt_i = (t - i * step_len) % duration
        accent = 1.0 if (i % 2 == 0) else 0.62
        env = np.exp(-dt_i * 15.0) * np.minimum(dt_i / 0.008, 1.0) * accent
        f_drop = 68.0 if (i % 4 == 0) else 58.0
        perc += np.sin(2.0 * np.pi * (f_drop - 18.0 * np.minimum(dt_i * 4.0, 1.0)) * dt_i) * env

    # Subdued eerie bowed low-string minor-second motif (D2=73.4Hz <-> Eb2=77.8Hz, exact integer cycles in 4s!)
    f_d2 = 294.0 / duration    # 73.5 Hz
    f_eb2 = 311.0 / duration   # 77.75 Hz
    f_ab2 = 415.0 / duration   # 103.75 Hz (tritone tension)
    swell = 0.55 + 0.45 * np.sin(2.0 * np.pi * (1.0 / duration) * t)
    alt = 0.5 + 0.5 * np.sin(2.0 * np.pi * (2.0 / duration) * t)
    strings_l = (
        (0.50 * np.sin(2.0 * np.pi * f_d2 * t) + 0.18 * np.sin(2.0 * np.pi * (f_d2 * 2.0) * t)) * (1.0 - 0.5 * alt)
        + (0.45 * np.sin(2.0 * np.pi * f_eb2 * t + 0.3) + 0.16 * np.sin(2.0 * np.pi * (f_eb2 * 2.0) * t)) * alt
        + 0.18 * np.sin(2.0 * np.pi * f_ab2 * t) * swell
    )
    strings_r = (
        (0.50 * np.sin(2.0 * np.pi * f_d2 * t + 0.25) + 0.18 * np.sin(2.0 * np.pi * (f_d2 * 2.0) * t)) * (1.0 - 0.5 * alt)
        + (0.45 * np.sin(2.0 * np.pi * f_eb2 * t + 0.8) + 0.16 * np.sin(2.0 * np.pi * (f_eb2 * 2.0) * t)) * alt
        + 0.18 * np.sin(2.0 * np.pi * f_ab2 * t + 0.9) * swell
    )

    # Very subtle dark bowed-rosin shimmer (heavily restrained so it stays subdued & atmospheric!)
    rosin = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 620.0) / 240.0) ** 2))
    rosin /= max(float(np.max(np.abs(rosin))), 1e-6)

    left = perc * 0.65 + strings_l * 0.42 + rosin * 0.08 * swell
    right = perc * 0.65 + strings_r * 0.42 + np.roll(rosin, 500) * 0.08 * swell
    return _to_sound(left, right, gain=0.25)


def create_item_pickup(sr: int = SR) -> pygame.mixer.Sound:
    """Metallic key/tool clink + subtle dark relief chord."""
    dur = 0.65
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    j1 = np.exp(-t * 24.0) * (0.5 * np.sin(2.0 * np.pi * 2600.0 * t) + 0.4 * np.sin(2.0 * np.pi * 3950.0 * t))
    t2 = np.maximum(t - 0.06, 0.0)
    j2 = (t >= 0.06) * np.exp(-t2 * 20.0) * (0.5 * np.sin(2.0 * np.pi * 3100.0 * t2) + 0.4 * np.sin(2.0 * np.pi * 4650.0 * t2))
    chime = np.exp(-t * 4.5) * (0.45 * np.sin(2.0 * np.pi * 220.0 * t) + 0.35 * np.sin(2.0 * np.pi * 330.0 * t))
    sig = j1 * 0.55 + j2 * 0.50 + chime * 0.65
    return _to_sound(sig, sig, gain=0.28)


# =============================================================================
# 4. BEDROOM HUB DUSK AMBIENCE (Subtle Distant Suburban Evening)
# =============================================================================
def create_hub_dusk_ambience(duration: float = 12.0, sr: int = SR) -> pygame.mixer.Sound:
    """Quiet nostalgic 90s suburban dusk crickets muffled softly through a bedroom window."""
    n = int(sr * duration)
    t = np.linspace(0.0, duration, n, endpoint=False)

    # Soft distant crickets outside the bedroom window
    c_buf = np.zeros(n, dtype=np.float64)
    _add_cricket_voice(c_buf, t, 4120.0, [0.4, 1.9, 3.6, 5.2, 7.1, 8.8, 10.4], 3, 25.0, 0.45)
    _add_cricket_voice(c_buf, t, 4390.0, [1.1, 2.8, 4.5, 6.4, 8.0, 9.7, 11.2], 3, 28.0, 0.35)
    # Softly muffle through closed/cracked windowpane
    muffled = _fft_filter_loop(c_buf, sr, lambda f: 1.0 / (1.0 + (f / 3200.0) ** 2.2))

    # Ultra-faint warm 60Hz CRT bedroom television tube presence
    crt = 0.09 * np.sin(2.0 * np.pi * 60.0 * t) + 0.04 * np.sin(2.0 * np.pi * 120.0 * t)
    left = muffled * 0.72 + crt
    right = np.roll(muffled, 220) * 0.55 + crt
    return _to_sound(left, right, gain=0.09)


# =============================================================================
# 5. SHARED FOOTSTEPS, UI & SLENDER STINGS
# =============================================================================
def create_footstep(surface: str = "carpet", sr: int = SR) -> pygame.mixer.Sound:
    """Synthesize surface-appropriate muffled PS1 footsteps."""
    rng = np.random.default_rng(abs(hash(surface)) % 100000)
    if surface == "carpet":
        dur = 0.15
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        env = np.exp(-t * 28.0) * np.minimum(t / 0.012, 1.0)
        thump = np.sin(2.0 * np.pi * (72.0 - 25.0 * t / dur) * t) * env
        scuff = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: 1.0 / (1.0 + (f / 320.0) ** 2.4))
        scuff = scuff / max(float(np.max(np.abs(scuff))), 1e-6) * env * 0.45
        return _to_sound(thump * 0.75 + scuff, gain=0.22)

    if surface == "wood":
        dur = 0.16
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        env = np.exp(-t * 26.0) * np.minimum(t / 0.006, 1.0)
        knock = (0.65 * np.sin(2.0 * np.pi * 145.0 * t) + 0.35 * np.sin(2.0 * np.pi * 295.0 * t)) * env
        creak = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 620.0) / 360.0) ** 2))
        creak = creak / max(float(np.max(np.abs(creak))), 1e-6) * env * 0.50
        return _to_sound(knock * 0.70 + creak, gain=0.24)

    if surface == "concrete":
        dur = 0.13
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        env = np.exp(-t * 36.0) * np.minimum(t / 0.005, 1.0)
        tap = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 780.0) / 480.0) ** 2))
        tap = tap / max(float(np.max(np.abs(tap))), 1e-6) * env
        thump = np.sin(2.0 * np.pi * 110.0 * t) * np.exp(-t * 45.0)
        return _to_sound(tap * 0.65 + thump * 0.55, gain=0.24)

    if surface == "water":
        dur = 0.20
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        env = np.exp(-t * 17.0) * np.minimum(t / 0.008, 1.0)
        splash = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 1750.0) / 950.0) ** 2))
        splash = splash / max(float(np.max(np.abs(splash))), 1e-6) * env
        thud = np.sin(2.0 * np.pi * 95.0 * t) * np.exp(-t * 32.0)
        sig = splash * 0.68 + thud * 0.45
        return _to_sound(sig, np.roll(sig, 40), gain=0.24)

    # Default: "forest" (crunchy pine needles & damp dirt)
    dur = 0.18
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    env = np.exp(-t * 20.0) * np.minimum(t / 0.010, 1.0)
    crackle = (rng.random(n) > 0.92).astype(np.float64) * rng.standard_normal(n)
    crunch = _fft_filter_loop(
        rng.standard_normal(n) * 0.6 + crackle * 1.4,
        sr,
        lambda f: np.exp(-((f - 1250.0) / 900.0) ** 2) + 0.4 / (1.0 + (f / 280.0) ** 2),
    )
    crunch = crunch / max(float(np.max(np.abs(crunch))), 1e-6) * env
    thud = np.sin(2.0 * np.pi * 78.0 * t) * np.exp(-t * 34.0)
    return _to_sound(crunch * 0.70 + thud * 0.50, gain=0.22)


def create_flashlight_click(sr: int = SR) -> pygame.mixer.Sound:
    dur = 0.065
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(771)
    c1 = np.exp(-t * 220.0) * np.sin(2.0 * np.pi * 2400.0 * t)
    t2 = np.maximum(t - 0.018, 0.0)
    c2 = (t >= 0.018) * np.exp(-t2 * 260.0) * np.sin(2.0 * np.pi * 3100.0 * t2)
    burst = rng.standard_normal(n) * (np.exp(-t * 180.0) + (t >= 0.018) * np.exp(-t2 * 210.0)) * 0.35
    return _to_sound(c1 + 0.85 * c2 + burst, gain=0.28)


def create_menu_blip(pitch: float = 520.0, sr: int = SR) -> pygame.mixer.Sound:
    dur = 0.055
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    env = np.exp(-t * 48.0) * np.minimum(t / 0.003, 1.0)
    sig = (0.7 * np.sin(2.0 * np.pi * pitch * t) + 0.3 * np.sign(np.sin(2.0 * np.pi * pitch * t))) * env
    return _to_sound(sig, sig, gain=0.18)


def create_tape_insert(sr: int = SR) -> pygame.mixer.Sound:
    """VCR tape clunk + brief magnetic mechanical whirr."""
    dur = 0.36
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(909)
    clunk = np.sin(2.0 * np.pi * 110.0 * t) * np.exp(-t * 34.0)
    t_whir = np.maximum(t - 0.06, 0.0)
    whir = (t >= 0.06) * np.sin(2.0 * np.pi * (160.0 + 180.0 * t_whir) * t_whir) * np.exp(-t_whir * 7.5) * 0.35
    hiss = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 2200.0) / 1400.0) ** 2))
    hiss = hiss / max(float(np.max(np.abs(hiss))), 1e-6) * np.exp(-np.abs(t - 0.15) * 16.0) * 0.38
    return _to_sound(clunk * 0.75 + whir + hiss, gain=0.22)


def create_slender_drone(stage: int = 1, duration: float = 4.0, sr: int = SR) -> pygame.mixer.Sound:
    n = int(sr * duration)
    t = np.linspace(0.0, duration, n, endpoint=False)
    rng = np.random.default_rng(800 + stage)

    if stage == 1:
        beat_phase = (t * 1.0) % 1.0
        env = np.exp(-beat_phase * 5.8) * np.minimum(beat_phase / 0.015, 1.0)
        boom = np.sin(2.0 * np.pi * (52.0 - 14.0 * beat_phase) * t) * env
        sub = 0.25 * np.sin(2.0 * np.pi * 36.0 * t)
        return _to_sound(boom * 0.85 + sub, gain=0.26)

    if stage == 2:
        d1 = np.sin(2.0 * np.pi * 64.0 * t)
        d2 = np.sin(2.0 * np.pi * (361.0 / duration) * t)
        d3 = 0.25 * np.sin(2.0 * np.pi * (513.0 / duration) * t)
        scrape = _fft_filter_loop(
            rng.standard_normal(n), sr,
            lambda f: np.exp(-((f - 540.0) / 140.0) ** 2) + 0.5 * np.exp(-((f - 1120.0) / 180.0) ** 2),
        )
        scrape /= max(float(np.max(np.abs(scrape))), 1e-6)
        mod = 0.65 + 0.35 * np.sin(2.0 * np.pi * (1.0 / duration) * t)
        left = (d1 * 0.45 + d2 * 0.35 + d3 * 0.20) * mod + scrape * 0.22
        right = (d1 * 0.45 + d2 * 0.35 - d3 * 0.20) * mod + np.roll(scrape, 900) * 0.22
        return _to_sound(left, right, gain=0.24)

    beat_phase = (t * 1.75) % 1.0
    env = np.exp(-beat_phase * 7.5) * np.minimum(beat_phase / 0.01, 1.0)
    boom = np.sin(2.0 * np.pi * (58.0 - 18.0 * beat_phase) * t) * env
    grind = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 280.0) / 160.0) ** 2))
    grind /= max(float(np.max(np.abs(grind))), 1e-6)
    sig = boom * 0.85 + grind * 0.35
    return _to_sound(sig, np.roll(sig, 300), gain=0.28)


def create_vhs_static_loop(duration: float = 3.0, sr: int = SR) -> pygame.mixer.Sound:
    n = int(sr * duration)
    t = np.linspace(0.0, duration, n, endpoint=False)
    rng = np.random.default_rng(9991)

    def static_resp(f):
        return np.clip((f - 120.0) / 250.0, 0.0, 1.0) / (1.0 + (f / 4600.0) ** 2.0)

    sl = _fft_filter_loop(rng.standard_normal(n), sr, static_resp)
    sr_w = _fft_filter_loop(rng.standard_normal(n), sr, static_resp)
    sl /= max(float(np.max(np.abs(sl))), 1e-6)
    sr_w /= max(float(np.max(np.abs(sr_w))), 1e-6)
    buzz = 0.25 * np.sign(np.sin(2.0 * np.pi * 60.0 * t)) + 0.15 * np.sin(2.0 * np.pi * 120.0 * t)
    return _to_sound(sl * 0.72 + buzz * 0.28, sr_w * 0.72 + buzz * 0.28, gain=0.34)


def create_page_pickup(sr: int = SR) -> pygame.mixer.Sound:
    dur = 1.35
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(888)
    p_env = np.exp(-t * 14.0) * np.minimum(t / 0.015, 1.0)
    paper = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 2800.0) / 1400.0) ** 2))
    paper = paper / max(float(np.max(np.abs(paper))), 1e-6) * p_env * 0.70
    s_env = np.exp(-t * 2.2) * np.minimum(t / 0.025, 1.0)
    sting = (
        0.55 * np.sin(2.0 * np.pi * 55.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 77.8 * t)
        + 0.22 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 233.1 * t)
    ) * s_env
    return _to_sound(paper + sting * 0.85, gain=0.34)


def create_heartbeat(sr: int = SR) -> pygame.mixer.Sound:
    dur = 0.42
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    e1 = np.exp(-t * 28.0) * np.minimum(t / 0.01, 1.0)
    t2 = np.maximum(t - 0.14, 0.0)
    e2 = (t >= 0.14) * np.exp(-t2 * 30.0) * np.minimum(t2 / 0.01, 1.0)
    sig = np.sin(2.0 * np.pi * 54.0 * t) * e1 + 0.78 * np.sin(2.0 * np.pi * 48.0 * t2) * e2
    return _to_sound(sig, sig, gain=0.30)


def create_jumpscare_sting(sr: int = SR) -> pygame.mixer.Sound:
    dur = 1.25
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(6661)
    env = np.exp(-t * 2.0) * np.minimum(t / 0.008, 1.0)
    raw = rng.standard_normal(n)
    screech = (
        np.tanh(2.8 * np.sin(2.0 * np.pi * (410.0 + 95.0 * np.sin(2.0 * np.pi * 19.0 * t)) * t)) * 0.45
        + np.tanh(2.5 * np.sin(2.0 * np.pi * (615.0 - 120.0 * t) * t)) * 0.35
        + np.sin(2.0 * np.pi * 48.0 * t) * 0.55
        + raw * 0.45
    ) * env
    screech = np.tanh(screech * 1.8)
    return _to_sound(screech, np.roll(screech, 22), gain=0.42)


# =============================================================================
# 6. BACKROOMS V3 AUDIO (Camera Flash, DbD Hatch Exit Hum, Ceiling Skitter, Stun)
# =============================================================================
def create_camera_flash(sr: int = SR) -> pygame.mixer.Sound:
    """Vintage 35mm camera shutter clack + xenon flash pop + rising high-voltage capacitor whine."""
    dur = 2.05
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(4201)

    # 1. Crisp mechanical shutter clack at t=0
    shutter = rng.standard_normal(n) * np.exp(-t * 165.0) * 0.70
    shutter += np.sin(2.0 * np.pi * 1650.0 * t) * np.exp(-t * 140.0) * 0.55

    # 2. Bright crisp xenon flash tube pop at t=0.014s
    tp = np.maximum(t - 0.014, 0.0)
    pop_env = (t >= 0.014) * np.exp(-tp * 48.0) * np.minimum(tp / 0.002, 1.0)
    pop = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.clip((f - 500.0) / 1000.0, 0.0, 1.0))
    pop /= max(float(np.max(np.abs(pop))), 1e-6)

    # 3. Classic camera flash capacitor recharge whine sweeping 1600Hz -> 5100Hz (soft & eerie!)
    tw = np.maximum(t - 0.22, 0.0)
    w_u = np.clip(tw / 1.75, 0.0, 1.0)
    w_freq = 1650.0 + 3450.0 * (1.0 - np.exp(-w_u * 2.8))
    w_phase = 2.0 * np.pi * np.cumsum(w_freq) / sr
    w_env = (t >= 0.22) * np.minimum(tw / 0.06, 1.0) * ((1.0 - w_u) ** 1.35) * 0.19
    whine = np.sin(w_phase) * w_env

    sig = shutter + pop * pop_env * 0.85 + whine
    return _to_sound(sig, sig, gain=0.34)


def create_backrooms_exit_hum(duration: float = 8.0, sr: int = SR) -> pygame.mixer.Sound:
    """Gentle Dead-by-Daylight Hatch-inspired ethereal choral/crystalline beckoning hum."""
    n = int(sr * duration)
    t = np.linspace(0.0, duration, n, endpoint=False)
    rng = np.random.default_rng(4202)

    # Exact integer cycles in 8.0s for silky zero-click looping (A minor / ethereal open-fifth choir)
    f_a3 = 1760.0 / duration     # 220.0 Hz
    f_e4 = 2640.0 / duration     # 330.0 Hz
    f_a4 = 3520.0 / duration     # 440.0 Hz
    f_b4 = 3952.0 / duration     # 494.0 Hz (mystical add9 shimmer!)
    f_c5 = 4184.0 / duration     # 523.0 Hz

    breathe_l = 0.72 + 0.28 * np.sin(2.0 * np.pi * (2.0 / duration) * t)
    breathe_r = 0.72 + 0.28 * np.sin(2.0 * np.pi * (2.0 / duration) * t + 0.85)

    choir_l = (
        0.42 * np.sin(2.0 * np.pi * f_a3 * t)
        + 0.34 * np.sin(2.0 * np.pi * f_e4 * t + 0.4)
        + 0.28 * np.sin(2.0 * np.pi * f_a4 * t + 1.1)
        + 0.16 * np.sin(2.0 * np.pi * f_b4 * t)
        + 0.14 * np.sin(2.0 * np.pi * f_c5 * t + 0.6)
    ) * breathe_l
    choir_r = (
        0.42 * np.sin(2.0 * np.pi * f_a3 * t + 0.3)
        + 0.34 * np.sin(2.0 * np.pi * f_e4 * t + 1.2)
        + 0.28 * np.sin(2.0 * np.pi * f_a4 * t + 0.2)
        + 0.18 * np.sin(2.0 * np.pi * f_b4 * t + 0.9)
        + 0.12 * np.sin(2.0 * np.pi * f_c5 * t)
    ) * breathe_r

    # Airy halo shimmer around 750-1600Hz (soft windless angel-choir haze)
    halo = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 1050.0) / 360.0) ** 2))
    halo /= max(float(np.max(np.abs(halo))), 1e-6)
    left = choir_l + halo * 0.10 * breathe_l
    right = choir_r + np.roll(halo, 700) * 0.10 * breathe_r
    return _to_sound(left, right, gain=0.25)


def create_ceiling_skitter(sr: int = SR) -> pygame.mixer.Sound:
    """Creepy rapid scraping/tapping across acoustic drop-ceiling tiles overhead."""
    dur = 0.72
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(4203)
    env = np.zeros(n, dtype=np.float64)
    for t0 in (0.04, 0.14, 0.22, 0.33, 0.45, 0.56):
        dt0 = np.maximum(t - t0, 0.0)
        env += (t >= t0) * np.exp(-dt0 * 52.0) * np.minimum(dt0 / 0.004, 1.0)
    scrape = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 1550.0) / 850.0) ** 2))
    scrape /= max(float(np.max(np.abs(scrape))), 1e-6)
    sig = scrape * np.minimum(env, 1.2)
    return _to_sound(sig, np.roll(sig, 85), gain=0.26)


def create_stalker_stun(sr: int = SR) -> pygame.mixer.Sound:
    """Sharp inhuman recoil screech when blinded by the Backrooms flash camera."""
    dur = 0.85
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(4204)
    env = np.exp(-t * 3.6) * np.minimum(t / 0.012, 1.0)
    f_drop = 920.0 * np.exp(-t * 1.4) + 180.0 + 70.0 * np.sin(2.0 * np.pi * 24.0 * t)
    ph = 2.0 * np.pi * np.cumsum(f_drop) / sr
    shriek = (np.tanh(2.4 * np.sin(ph)) * 0.65 + rng.standard_normal(n) * 0.35) * env
    return _to_sound(shriek, np.roll(shriek, 35), gain=0.34)


def create_gate_open(sr: int = SR) -> pygame.mixer.Sound:
    """Heavy industrial DbD Exit Gate lever clunk + grinding steel door rise."""
    dur = 1.65
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(4205)
    lever = np.sin(2.0 * np.pi * 340.0 * t) * np.exp(-t * 45.0) * 0.8
    grind_env = (t >= 0.14) * np.sin(np.pi * np.clip((t - 0.14) / 1.45, 0.0, 1.0)) ** 0.7
    grind = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 310.0) / 190.0) ** 2) + 0.5 * np.exp(-((f - 980.0) / 340.0) ** 2))
    grind /= max(float(np.max(np.abs(grind))), 1e-6)
    motor = 0.45 * np.sin(2.0 * np.pi * 88.0 * t) + 0.25 * np.sin(2.0 * np.pi * 132.0 * t)
    sig = lever + (grind * 0.65 + motor * 0.40) * grind_env
    return _to_sound(sig, np.roll(sig, 50), gain=0.32)


def create_cloak_whisper(sr: int = SR) -> pygame.mixer.Sound:
    """Eerie quiet dark cloth rustle & hollow raspy void sigh for the hooded Ghostface Stalker."""
    dur = 0.95
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(4210)
    cloth = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 1150.0) / 680.0) ** 2))
    cloth /= max(float(np.max(np.abs(cloth))), 1e-6)
    env = (np.sin(np.pi * t / dur) ** 1.6) * (0.75 + 0.25 * np.sin(2.0 * np.pi * 9.0 * t))
    return _to_sound(cloth * env, np.roll(cloth * env, 120), gain=0.18)


# =============================================================================
# 7. CASTLEVANIA (TAPE 04: BLOODKEEP) — BLOODY TEARS RENDITION & RETRO SFX
# =============================================================================
def _midi_hz(midi_note: int) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))


def create_bloody_tears_bgm(sr: int = SR) -> pygame.mixer.Sound:
    """Energetic 16-bit gothic chiptune/harpsichord rendition of 'Bloody Tears' (D minor, 138 BPM)."""
    bpm = 138.0
    step_s = 60.0 / bpm / 4.0   # 16th-note duration (~0.1087s)
    total_steps = 128           # 8 full bars (4/4 = 16 sixteenth-notes per bar) -> ~13.91s seamless loop!
    dur = total_steps * step_s
    n = int(round(sr * dur))
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(1987)

    # MIDI helper: D4=62, E4=64, F4=65, G4=67, A4=69, Bb4=70, C5=72, C#5=73, D5=74, E5=76, F5=77, G5=79, A5=81
    # Classic Bloody Tears iconic D-minor lead theme (step_idx, duration_steps, midi_note)
    lead_notes = [
        # Bar 1-2: Iconic Dm -> Bb opening hook!
        (0, 2, 74), (2, 2, 69), (4, 2, 74), (6, 2, 76),
        (8, 3, 77), (11, 1, 76), (12, 2, 74), (14, 2, 72),
        (16, 4, 74), (20, 2, 70), (22, 2, 72),
        (24, 3, 74), (27, 1, 72), (28, 2, 70), (30, 2, 69),
        # Bar 3-4: Driving Gm -> A7 gothic answer
        (32, 2, 67), (34, 2, 70), (36, 2, 74), (38, 2, 79),
        (40, 3, 77), (43, 1, 76), (44, 2, 74), (46, 2, 72),
        (48, 3, 76), (51, 1, 74), (52, 2, 73), (54, 2, 76),
        (56, 4, 69), (60, 2, 73), (62, 2, 76),
        # Bar 5-6: Soaring high Dm -> Bb baroque climb!
        (64, 2, 77), (66, 2, 76), (68, 2, 74), (70, 2, 77),
        (72, 3, 81), (75, 1, 79), (76, 2, 77), (78, 2, 76),
        (80, 2, 74), (82, 2, 70), (84, 2, 74), (86, 2, 77),
        (88, 3, 79), (91, 1, 77), (92, 2, 76), (94, 2, 74),
        # Bar 7-8: Dramatic turnaround Gm -> C -> A7 -> Dm!
        (96, 2, 72), (98, 2, 74), (100, 2, 76), (102, 2, 72),
        (104, 2, 74), (106, 2, 70), (108, 2, 69), (110, 2, 67),
        (112, 2, 69), (114, 2, 73), (116, 2, 76), (118, 2, 81),
        (120, 3, 79), (123, 1, 77), (124, 2, 76), (126, 2, 73),
    ]

    # Chord progression per bar (8 bars): Dm, Bb, Gm, A7, Dm, Bb, C->Gm, A7
    bar_chords = [
        (50, [62, 65, 69]),  # Bar 1: Dm
        (46, [58, 62, 65]),  # Bar 2: Bb
        (43, [55, 58, 62]),  # Bar 3: Gm
        (45, [57, 61, 64]),  # Bar 4: A7
        (50, [62, 65, 69]),  # Bar 5: Dm
        (46, [58, 62, 65]),  # Bar 6: Bb
        (48, [60, 64, 67]),  # Bar 7: C
        (45, [57, 61, 64]),  # Bar 8: A7
    ]

    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    def pulse_wave(phase: np.ndarray, duty: float = 0.25) -> np.ndarray:
        return np.where((phase % 1.0) < duty, 1.0, -1.0)

    def saw_wave(phase: np.ndarray) -> np.ndarray:
        return 2.0 * (phase % 1.0) - 1.0

    # Channel 1: Bright Gothic Harpsichord / Castlevania Pulse Lead
    for st_i, len_s, midi in lead_notes:
        i0 = int(round(st_i * step_s * sr))
        i1 = min(n, int(round((st_i + len_s) * step_s * sr)))
        if i1 <= i0:
            continue
        lt = np.arange(i1 - i0, dtype=np.float64) / sr
        f = _midi_hz(midi)
        vib = 1.0 + 0.004 * np.sin(2.0 * np.pi * 6.0 * lt) * np.minimum(lt / 0.12, 1.0)
        ph = np.cumsum(f * vib) / sr
        env = np.minimum(lt / 0.005, 1.0) * np.exp(-lt * 2.8) * (1.0 - np.maximum(0.0, (lt - (len_s * step_s - 0.025)) / 0.025))
        env = np.clip(env, 0.0, 1.0)
        sig = (0.65 * pulse_wave(ph, 0.25) + 0.35 * saw_wave(ph)) * env * 0.42
        left[i0:i1] += sig * 1.05
        right[i0:i1] += sig * 0.92

    # Channel 2 & 3: Driving Octaved Gothic Bass + Crisp 16th-Note Baroque Harpsichord Arpeggio!
    for bar_idx, (bass_midi, arp_notes) in enumerate(bar_chords):
        for s_in_bar in range(16):
            g_step = bar_idx * 16 + s_in_bar
            i0 = int(round(g_step * step_s * sr))
            i1 = min(n, int(round((g_step + 1) * step_s * sr)))
            if i1 <= i0:
                continue
            lt = np.arange(i1 - i0, dtype=np.float64) / sr

            # 8th-note pumping octaved bass (D2 -> D3 -> D2 -> D3!)
            if s_in_bar % 2 == 0:
                b_m = bass_midi + (12 if (s_in_bar % 4 == 2) else 0)
                bf = _midi_hz(b_m)
                bi1 = min(n, int(round((g_step + 2) * step_s * sr)))
                bt = np.arange(bi1 - i0, dtype=np.float64) / sr
                b_env = np.minimum(bt / 0.004, 1.0) * np.exp(-bt * 6.5)
                b_sig = (0.60 * saw_wave(bf * bt) + 0.40 * np.sin(2.0 * np.pi * bf * bt)) * b_env * 0.40
                left[i0:bi1] += b_sig
                right[i0:bi1] += b_sig

            # 16th-note gothic castle harpsichord arpeggio
            af = _midi_hz(arp_notes[s_in_bar % 3] + (12 if (s_in_bar % 6 == 3) else 0))
            a_env = np.minimum(lt / 0.003, 1.0) * np.exp(-lt * 14.0)
            a_sig = pulse_wave(af * lt, 0.18) * a_env * 0.22
            left[i0:i1] += a_sig * 0.78
            right[i0:i1] += a_sig * 1.12

            # Channel 4: Punchy Retro Kick (beats 0, 8, 10) + Crisp Snare (beats 4, 12) + Hi-Hat (every even 16th)
            if s_in_bar in (0, 8, 10):
                k_env = np.exp(-lt * 32.0)
                kick = np.sin(2.0 * np.pi * (120.0 * np.exp(-lt * 18.0) + 42.0) * lt) * k_env * 0.45
                left[i0:i1] += kick
                right[i0:i1] += kick
            if s_in_bar in (4, 12):
                s_env = np.exp(-lt * 26.0)
                snare = (rng.standard_normal(len(lt)) * 0.65 + np.sin(2.0 * np.pi * 195.0 * lt) * 0.35) * s_env * 0.32
                left[i0:i1] += snare
                right[i0:i1] += snare
            elif s_in_bar % 2 == 0:
                hat = rng.standard_normal(len(lt)) * np.exp(-lt * 85.0) * 0.11
                left[i0:i1] += hat
                right[i0:i1] += hat

    # Soft retro CRT speaker warmth filter (rolls off harsh digital buzz above 6.5kHz)
    left = _fft_filter_loop(left, sr, lambda f: 1.0 / (1.0 + (f / 6200.0) ** 2.2))
    right = _fft_filter_loop(right, sr, lambda f: 1.0 / (1.0 + (f / 6200.0) ** 2.2))
    return _to_sound(left, right, gain=0.25)


def create_vampire_killer_bgm(sr: int = SR) -> pygame.mixer.Sound:
    """Driving 144 BPM Castlevania 1 'Vampire Killer'-inspired gothic chiptune theme (for Rapier Duelist!)."""
    bpm = 144.0
    step_s = 60.0 / bpm / 4.0  # 16th-note step
    total_steps = 128          # 8 full heroic bars
    dur = total_steps * step_s
    n = int(round(dur * sr))
    rng = np.random.default_rng(198609)

    # Energetic E-minor heroic staccato motif & soaring Castlevania 1 hook!
    # (step_idx, len_steps, midi_note)
    lead_notes = [
        # Bars 1-2: Iconic staccato driving march in E minor
        (0, 2, 76), (2, 2, 71), (4, 2, 76), (6, 2, 79), (8, 2, 78), (10, 2, 76), (12, 2, 74), (14, 2, 71),
        (16, 3, 72), (19, 1, 74), (20, 2, 76), (22, 2, 72), (24, 4, 71), (28, 2, 67), (30, 2, 71),
        # Bars 3-4: Heroic rising counter-phrase
        (32, 2, 76), (34, 2, 79), (36, 2, 83), (38, 2, 81), (40, 2, 79), (42, 2, 78), (44, 4, 76),
        (48, 2, 74), (50, 2, 78), (52, 2, 81), (54, 2, 79), (56, 4, 78), (60, 2, 74), (62, 2, 71),
        # Bars 5-6: Urgent rapid duelist flourish
        (64, 2, 79), (66, 2, 78), (68, 2, 76), (70, 2, 74), (72, 2, 76), (74, 2, 79), (76, 4, 83),
        (80, 2, 84), (82, 2, 83), (84, 2, 81), (86, 2, 79), (88, 4, 78), (92, 4, 75),
        # Bars 7-8: Climax resolution back into Em
        (96, 2, 76), (98, 2, 79), (100, 2, 83), (102, 2, 88), (104, 2, 86), (106, 2, 84), (108, 4, 83),
        (112, 2, 81), (114, 2, 79), (116, 2, 78), (118, 2, 75), (120, 6, 76), (126, 2, 71),
    ]
    bar_chords = [
        (52, [64, 67, 71]),  # Em
        (48, [60, 64, 67]),  # C
        (52, [64, 67, 71]),  # Em
        (50, [62, 66, 69]),  # D
        (48, [60, 64, 67]),  # C
        (47, [59, 63, 66]),  # B7
        (52, [64, 67, 71]),  # Em
        (47, [59, 63, 66]),  # B7
    ]

    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    def sq(phase: np.ndarray, duty: float = 0.5) -> np.ndarray:
        return np.where((phase % 1.0) < duty, 1.0, -1.0)

    def tri(phase: np.ndarray) -> np.ndarray:
        p = phase % 1.0
        return 4.0 * np.abs(p - 0.5) - 1.0

    # Lead square wave (punchy 25%/50% NES pulse lead)
    for st_i, len_s, midi in lead_notes:
        i0 = int(round(st_i * step_s * sr))
        i1 = min(n, int(round((st_i + len_s) * step_s * sr)))
        if i1 <= i0:
            continue
        lt = np.arange(i1 - i0, dtype=np.float64) / sr
        f = _midi_hz(midi)
        ph = np.cumsum(np.full(i1 - i0, f, dtype=np.float64)) / sr
        env = np.minimum(lt / 0.004, 1.0) * np.exp(-lt * 3.8)
        sig = (0.72 * sq(ph, 0.50) + 0.28 * sq(ph * 0.5, 0.25)) * env * 0.40
        left[i0:i1] += sig * 1.05
        right[i0:i1] += sig * 0.94

    # Bouncy NES triangle bass + crisp 16th-note pulse harmony + fast drums!
    for bar_idx, (bass_m, arp) in enumerate(bar_chords):
        for sb in range(16):
            gs = bar_idx * 16 + sb
            i0 = int(round(gs * step_s * sr))
            i1 = min(n, int(round((gs + 1) * step_s * sr)))
            if i1 <= i0:
                continue
            lt = np.arange(i1 - i0, dtype=np.float64) / sr

            # Bouncy pumping 8th-note bass (root -> octave -> fifth -> octave)
            if sb % 2 == 0:
                bm = bass_m + (12 if (sb % 4 == 2) else (7 if sb == 12 else 0))
                bf = _midi_hz(bm)
                bi1 = min(n, int(round((gs + 2) * step_s * sr)))
                bt = np.arange(bi1 - i0, dtype=np.float64) / sr
                b_sig = tri(bf * bt) * np.exp(-bt * 5.2) * 0.48
                left[i0:bi1] += b_sig
                right[i0:bi1] += b_sig

            # Crisp 16th-note staccato chord arpeggio
            af = _midi_hz(arp[sb % 3])
            a_sig = sq(af * lt, 0.15) * np.exp(-lt * 16.0) * 0.20
            left[i0:i1] += a_sig * 0.80
            right[i0:i1] += a_sig * 1.15

            # Energetic driving percussion
            if sb in (0, 6, 8, 14):
                kick = np.sin(2.0 * np.pi * (135.0 * np.exp(-lt * 20.0) + 46.0) * lt) * np.exp(-lt * 34.0) * 0.46
                left[i0:i1] += kick
                right[i0:i1] += kick
            if sb in (4, 12):
                snare = (rng.standard_normal(len(lt)) * 0.70 + np.sin(2.0 * np.pi * 210.0 * lt) * 0.30) * np.exp(-lt * 28.0) * 0.34
                left[i0:i1] += snare
                right[i0:i1] += snare
            elif sb % 2 == 1:
                hat = rng.standard_normal(len(lt)) * np.exp(-lt * 95.0) * 0.12
                left[i0:i1] += hat
                right[i0:i1] += hat

    left = _fft_filter_loop(left, sr, lambda f: 1.0 / (1.0 + (f / 6800.0) ** 2.0))
    right = _fft_filter_loop(right, sr, lambda f: 1.0 / (1.0 + (f / 6800.0) ** 2.0))
    return _to_sound(left, right, gain=0.26)


def create_cv_rapier(sr: int = SR) -> pygame.mixer.Sound:
    """Blazing crisp silver rapier thrust zing!"""
    dur = 0.13
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(1987)
    f = 4200.0 * np.exp(-t * 14.0) + 1900.0
    ph = 2.0 * np.pi * np.cumsum(f) / sr
    steel = (0.55 * np.sin(ph) + 0.35 * np.sin(ph * 1.62)) * np.exp(-t * 28.0)
    air = _fft_filter_loop(rng.standard_normal(n), sr, lambda fr: np.exp(-((fr - 3400.0) / 1400.0) ** 2))
    air /= max(float(np.max(np.abs(air))), 1e-6)
    sig = steel * 0.65 + air * np.exp(-t * 36.0) * 0.45
    return _to_sound(sig, sig, gain=0.28)


def create_cv_splash(sr: int = SR) -> pygame.mixer.Sound:
    """Sewer water splash burst (Mermen leaping or player water hazard!)."""
    dur = 0.38
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(1988)
    spray = _fft_filter_loop(rng.standard_normal(n), sr, lambda fr: np.exp(-((fr - 1450.0) / 1100.0) ** 2))
    spray /= max(float(np.max(np.abs(spray))), 1e-6)
    plunge = np.sin(2.0 * np.pi * (140.0 * np.exp(-t * 6.0) + 55.0) * t) * np.exp(-t * 11.0)
    sig = spray * np.minimum(t / 0.015, 1.0) * np.exp(-t * 7.5) * 0.78 + plunge * 0.52
    return _to_sound(sig, np.roll(sig, 35), gain=0.34)


def create_cv_acid(sr: int = SR) -> pygame.mixer.Sound:
    """Mutated Sewer Gator sizzling toxic acid spit!"""
    dur = 0.32
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(1989)
    sizzle = _fft_filter_loop(rng.standard_normal(n), sr, lambda fr: np.exp(-((fr - 3800.0) / 1600.0) ** 2))
    sizzle /= max(float(np.max(np.abs(sizzle))), 1e-6)
    glug = np.sin(2.0 * np.pi * (340.0 + 180.0 * np.sin(2.0 * np.pi * 22.0 * t)) * t) * np.exp(-t * 10.0)
    sig = sizzle * np.exp(-t * 8.0) * 0.70 + glug * 0.42
    return _to_sound(sig, sig, gain=0.32)


def create_cv_gator_roar(sr: int = SR) -> pygame.mixer.Sound:
    """Deep echoing mutated Sewer Gator bellow!"""
    dur = 0.78
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(1990)
    f = 92.0 * np.exp(-t * 1.4) + 46.0 + 12.0 * np.sin(2.0 * np.pi * 16.0 * t)
    ph = 2.0 * np.pi * np.cumsum(f) / sr
    rasp = _fft_filter_loop(rng.standard_normal(n), sr, lambda fr: np.exp(-((fr - 540.0) / 340.0) ** 2))
    rasp /= max(float(np.max(np.abs(rasp))), 1e-6)
    env = np.minimum(t / 0.06, 1.0) * np.exp(-np.maximum(t - 0.18, 0.0) * 3.4)
    sig = (np.tanh(2.8 * np.sin(ph)) * 0.65 + rasp * 0.50) * env
    return _to_sound(sig, np.roll(sig, 40), gain=0.38)


def create_cv_whip(sr: int = SR) -> pygame.mixer.Sound:
    """Richter Belmont metallic chain whip crack!"""
    dur = 0.22
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(1993)
    whoosh = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 1400.0) / 900.0) ** 2))
    whoosh /= max(float(np.max(np.abs(whoosh))), 1e-6)
    w_env = np.sin(np.pi * np.clip(t / 0.10, 0.0, 1.0)) * (t < 0.10)
    # Sharp metallic chain crack at t=0.065s!
    tc = np.maximum(t - 0.065, 0.0)
    c_env = (t >= 0.065) * np.exp(-tc * 48.0) * np.minimum(tc / 0.002, 1.0)
    chain = (0.55 * rng.standard_normal(n) + 0.45 * np.sin(2.0 * np.pi * 3650.0 * tc) + 0.30 * np.sin(2.0 * np.pi * 5400.0 * tc)) * c_env
    return _to_sound(whoosh * w_env * 0.55 + chain, gain=0.34)


def create_cv_hit(sr: int = SR) -> pygame.mixer.Sound:
    dur = 0.14
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(1994)
    env = np.exp(-t * 34.0)
    sig = (np.sign(np.sin(2.0 * np.pi * (240.0 * np.exp(-t * 10.0) + 70.0) * t)) * 0.55 + rng.standard_normal(n) * 0.45) * env
    return _to_sound(sig, sig, gain=0.30)


def create_cv_pickup(sr: int = SR) -> pygame.mixer.Sound:
    dur = 0.24
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    f = np.where(t < 0.08, 880.0, 1318.5)
    ph = 2.0 * np.pi * np.cumsum(f) / sr
    env = np.exp(-t * 10.0)
    sig = np.where((ph / (2.0 * np.pi)) % 1.0 < 0.25, 1.0, -1.0) * env
    return _to_sound(sig, sig, gain=0.24)


def create_cv_hurt(sr: int = SR) -> pygame.mixer.Sound:
    dur = 0.28
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    f = 320.0 * np.exp(-t * 5.0) + 75.0
    ph = 2.0 * np.pi * np.cumsum(f) / sr
    sig = np.sign(np.sin(ph)) * np.exp(-t * 8.5)
    return _to_sound(sig, sig, gain=0.32)


def create_cv_sub(sr: int = SR) -> pygame.mixer.Sound:
    dur = 0.18
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    f = 720.0 * np.exp(-t * 6.0) + 220.0
    ph = 2.0 * np.pi * np.cumsum(f) / sr
    sig = np.where((ph / (2.0 * np.pi)) % 1.0 < 0.3, 1.0, -1.0) * np.exp(-t * 14.0)
    return _to_sound(sig, sig, gain=0.25)


def create_cv_holy_water(sr: int = SR) -> pygame.mixer.Sound:
    dur = 0.42
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(1995)
    glass = (np.sin(2.0 * np.pi * 4200.0 * t) + np.sin(2.0 * np.pi * 5900.0 * t)) * np.exp(-t * 45.0) * 0.5
    fire = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 1100.0) / 850.0) ** 2))
    fire /= max(float(np.max(np.abs(fire))), 1e-6)
    return _to_sound(glass + fire * np.exp(-t * 6.0) * 0.75, gain=0.30)


def create_cv_quake(sr: int = SR) -> pygame.mixer.Sound:
    """Colossal Stone Golem floor-quake slam!"""
    dur = 0.85
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(1996)
    rumble = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: 1.0 / (1.0 + (f / 260.0) ** 2.2))
    rumble /= max(float(np.max(np.abs(rumble))), 1e-6)
    boom = np.sin(2.0 * np.pi * (82.0 * np.exp(-t * 3.5) + 32.0) * t) * np.exp(-t * 4.0)
    return _to_sound((boom * 0.70 + rumble * 0.65) * np.exp(-t * 2.4), gain=0.38)


def create_cv_clear(sr: int = SR) -> pygame.mixer.Sound:
    """Classic Castlevania Stage Clear gothic fanfare!"""
    dur = 2.0
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    notes = [(0.0, 0.16, 62), (0.16, 0.16, 66), (0.32, 0.16, 69), (0.48, 0.16, 74),
             (0.66, 0.22, 76), (0.90, 0.22, 78), (1.14, 0.82, 81)]
    sig = np.zeros(n, dtype=np.float64)
    for t0, ln, m in notes:
        i0, i1 = int(t0 * sr), min(n, int((t0 + ln) * sr))
        lt = np.arange(i1 - i0, dtype=np.float64) / sr
        f = _midi_hz(m)
        env = np.minimum(lt / 0.005, 1.0) * np.exp(-lt * 2.2)
        sig[i0:i1] += np.where((f * lt) % 1.0 < 0.25, 1.0, -1.0) * env * 0.55
        sig[i0:i1] += np.sin(2.0 * np.pi * (f * 0.5) * lt) * env * 0.35
    return _to_sound(sig, sig, gain=0.30)


# =============================================================================
# 8. BACKROOMS CHARGE CUE & TAPE 05: NACHT DER UNTOTEN (CoD: WaW Zombies) AUDIO
# =============================================================================
def create_backrooms_charge_cue(sr: int = SR) -> pygame.mixer.Sound:
    """Chilling raspy inhale + distorted rising metallic shriek cue warning of an unseen Stalker charge!"""
    dur = 0.85
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(4211)
    rasp = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 1900.0) / 850.0) ** 2))
    rasp /= max(float(np.max(np.abs(rasp))), 1e-6)
    env = np.minimum(t / 0.12, 1.0) * np.exp(-np.maximum(t - 0.18, 0.0) * 3.2)
    freq = 260.0 + 620.0 * (1.0 - np.exp(-t * 4.5))
    ph = 2.0 * np.pi * np.cumsum(freq) / sr
    shriek = np.tanh(2.6 * np.sin(ph) + 1.4 * np.sin(ph * 1.498))
    sig = (shriek * 0.58 + rasp * 0.48 + np.sin(2.0 * np.pi * 78.0 * t) * 0.35) * env
    return _to_sound(sig, np.roll(sig, 18), gain=0.40)


def create_nacht_ambience(duration: float = 8.0, sr: int = SR) -> pygame.mixer.Sound:
    """Haunting WaW night airfield sub-drone (subtle dark atmospheric tension, zero loud beach-wind!)."""
    n = int(sr * duration)
    t = np.linspace(0.0, duration, n, endpoint=False)
    rng = np.random.default_rng(19451)
    f0 = 360.0 / duration  # 45.0 Hz exact loop
    f1 = 536.0 / duration  # 67.0 Hz eerie tritone-ish fifth
    bed = (
        0.55 * np.sin(2.0 * np.pi * f0 * t)
        + 0.35 * np.sin(2.0 * np.pi * f1 * t + 0.6)
        + 0.18 * np.sin(2.0 * np.pi * (f0 * 2.0) * t)
    ) * (0.76 + 0.24 * np.sin(2.0 * np.pi * (1.0 / duration) * t))
    air = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 240.0) / 110.0) ** 2))
    air /= max(float(np.max(np.abs(air))), 1e-6)
    sig = bed * 0.65 + air * 0.22
    return _to_sound(sig, np.roll(sig, 200), gain=0.14)


def create_nacht_round_change(sr: int = SR) -> pygame.mixer.Sound:
    """Iconic WaW eerie dissonant minor descending chord + distant undead swell on new round!"""
    dur = 2.65
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    # Haunting WaW-inspired eerie descending tritone/minor piano-choir sting
    notes = [(0.0, 0.55, 64), (0.45, 0.55, 63), (0.90, 0.65, 58), (1.42, 1.20, 52)]
    sig = np.zeros(n, dtype=np.float64)
    for t0, ln, m in notes:
        i0, i1 = int(t0 * sr), min(n, int((t0 + ln) * sr))
        lt = np.arange(i1 - i0, dtype=np.float64) / sr
        f = _midi_hz(m)
        env = np.minimum(lt / 0.04, 1.0) * np.exp(-lt * 1.45)
        sig[i0:i1] += (0.55 * np.sin(2.0 * np.pi * f * lt)
                       + 0.30 * np.sin(2.0 * np.pi * (f * 2.0) * lt)
                       + 0.18 * np.sin(2.0 * np.pi * (f * 0.5) * lt)) * env
    return _to_sound(sig, np.roll(sig, 60), gain=0.34)


def create_nacht_gunshot(kind: str, sr: int = SR) -> pygame.mixer.Sound:
    """Punchy procedural WWII gunshots (pistol, rifle, smg, shotgun, lmg, magnum)."""
    cfg = {
        "pistol":  (0.24, 130.0, 2400.0, 28.0, 0.36),
        "rifle":   (0.42, 92.0,  2000.0, 14.0, 0.44),
        "smg":     (0.18, 150.0, 2600.0, 36.0, 0.32),
        "shotgun": (0.50, 68.0,  1500.0, 10.5, 0.48),
        "lmg":     (0.20, 115.0, 2200.0, 30.0, 0.35),
        "magnum":  (0.46, 84.0,  2100.0, 12.0, 0.46),
    }
    dur, bass_f, crack_f, decay, gain = cfg.get(kind, cfg["pistol"])
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(abs(hash(kind)) % 100000 + 7)
    crack = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - crack_f) / 1400.0) ** 2))
    crack /= max(float(np.max(np.abs(crack))), 1e-6)
    punch = np.sin(2.0 * np.pi * (bass_f * np.exp(-t * 14.0) + 38.0) * t)
    sig = np.tanh((crack * np.exp(-t * decay) * 1.15 + punch * np.exp(-t * (decay * 0.72)) * 0.95) * 1.6)
    return _to_sound(sig, np.roll(sig, 8), gain=gain)


def create_nacht_raygun(sr: int = SR) -> pygame.mixer.Sound:
    """Iconic retro-futuristic Ray Gun emerald plasma pew-bzzzt + harmonic zap!"""
    dur = 0.44
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    freq = 1580.0 * np.exp(-t * 9.5) + 195.0 + 75.0 * np.sin(2.0 * np.pi * 42.0 * t)
    ph = 2.0 * np.pi * np.cumsum(freq) / sr
    env = np.minimum(t / 0.004, 1.0) * np.exp(-t * 7.2)
    zap = (0.62 * np.sin(ph) + 0.32 * np.tanh(2.5 * np.sin(ph * 2.0)) + 0.24 * np.sin(ph * 0.5)) * env
    return _to_sound(zap, np.roll(zap, 14), gain=0.38)


def create_nacht_reload(sr: int = SR) -> pygame.mixer.Sound:
    """Crisp metallic magazine click-clack + bolt rack."""
    dur = 0.45
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(19452)
    sig = np.zeros(n, dtype=np.float64)
    for t0, freq in ((0.02, 1400.0), (0.18, 1950.0), (0.31, 2600.0)):
        lt = np.maximum(t - t0, 0.0)
        e = (t >= t0) * np.exp(-lt * 95.0)
        sig += (np.sin(2.0 * np.pi * freq * lt) * 0.55 + rng.standard_normal(n) * 0.45) * e
    return _to_sound(sig, sig, gain=0.28)


def create_nacht_knife(sr: int = SR) -> pygame.mixer.Sound:
    dur = 0.20
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(19453)
    swish = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - 2800.0) / 1400.0) ** 2))
    swish /= max(float(np.max(np.abs(swish))), 1e-6)
    sig = swish * np.minimum(t / 0.02, 1.0) * np.exp(-t * 18.0)
    return _to_sound(sig, sig, gain=0.30)


def create_nacht_plank(fix: bool, sr: int = SR) -> pygame.mixer.Sound:
    dur = 0.26
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(19454 if fix else 19455)
    f_wood = 320.0 if fix else 185.0
    thud = np.sin(2.0 * np.pi * f_wood * t) * np.exp(-t * 32.0)
    snap = _fft_filter_loop(rng.standard_normal(n), sr, lambda f: np.exp(-((f - (1500.0 if fix else 900.0)) / 700.0) ** 2))
    snap /= max(float(np.max(np.abs(snap))), 1e-6)
    sig = thud * 0.65 + snap * np.exp(-t * (26.0 if fix else 16.0)) * 0.55
    return _to_sound(sig, sig, gain=0.32)


def create_nacht_box_jingle(sr: int = SR) -> pygame.mixer.Sound:
    """Eerie WaW Mystery Box music-box melody!"""
    dur = 2.6
    n = int(sr * dur)
    sig = np.zeros(n, dtype=np.float64)
    # Creepy music-box minor arpeggio
    mel = [(0.0, 76), (0.22, 79), (0.44, 83), (0.66, 82), (0.88, 79), (1.10, 76),
           (1.32, 74), (1.54, 79), (1.76, 83), (1.98, 86), (2.22, 88)]
    for t0, m in mel:
        i0, i1 = int(t0 * sr), min(n, int((t0 + 0.36) * sr))
        lt = np.arange(i1 - i0, dtype=np.float64) / sr
        f = _midi_hz(m)
        env = np.minimum(lt / 0.004, 1.0) * np.exp(-lt * 7.5)
        sig[i0:i1] += (0.70 * np.sin(2.0 * np.pi * f * lt) + 0.25 * np.sin(2.0 * np.pi * (f * 3.0) * lt)) * env
    return _to_sound(sig, sig, gain=0.28)


def create_nacht_zombie_groan(sr: int = SR) -> pygame.mixer.Sound:
    dur = 0.85
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(19456)
    f = 118.0 - 28.0 * t + 14.0 * np.sin(2.0 * np.pi * 6.5 * t)
    ph = 2.0 * np.pi * np.cumsum(f) / sr
    rasp = _fft_filter_loop(rng.standard_normal(n), sr, lambda fr: np.exp(-((fr - 750.0) / 420.0) ** 2))
    rasp /= max(float(np.max(np.abs(rasp))), 1e-6)
    env = np.minimum(t / 0.14, 1.0) * np.exp(-np.maximum(t - 0.25, 0.0) * 3.2)
    sig = (np.tanh(2.2 * np.sin(ph)) * 0.55 + rasp * 0.45) * env
    return _to_sound(sig, sig, gain=0.30)


def create_nacht_zombie_hit(sr: int = SR) -> pygame.mixer.Sound:
    dur = 0.28
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(19457)
    sig = (np.sin(2.0 * np.pi * 72.0 * t) * 0.7 + rng.standard_normal(n) * 0.5) * np.exp(-t * 18.0)
    return _to_sound(sig, sig, gain=0.38)


def create_nacht_buy(sr: int = SR) -> pygame.mixer.Sound:
    """Cash-register / chalk purchase chime."""
    dur = 0.34
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    s1 = np.sin(2.0 * np.pi * 1046.5 * t) * np.exp(-t * 16.0)
    lt = np.maximum(t - 0.08, 0.0)
    s2 = (t >= 0.08) * np.sin(2.0 * np.pi * 1568.0 * lt) * np.exp(-lt * 12.0)
    return _to_sound(s1 * 0.6 + s2 * 0.7, s1 * 0.6 + s2 * 0.7, gain=0.28)


def create_nacht_powerup(sr: int = SR) -> pygame.mixer.Sound:
    """Radiant Max Ammo / Insta-Kill power-up pickup chime!"""
    dur = 0.80
    n = int(sr * dur)
    sig = np.zeros(n, dtype=np.float64)
    for t0, m in ((0.0, 69), (0.10, 73), (0.20, 76), (0.32, 81)):
        i0, i1 = int(t0 * sr), min(n, int((t0 + 0.42) * sr))
        lt = np.arange(i1 - i0, dtype=np.float64) / sr
        f = _midi_hz(m)
        sig[i0:i1] += np.sin(2.0 * np.pi * f * lt) * np.exp(-lt * 6.0) * 0.65
    return _to_sound(sig, sig, gain=0.30)


class SoundBank:
    """Lazy-cached procedural sound library with stereo panning & explicit loop-channel lifecycle."""

    def __init__(self):
        self.available = False
        self._cache: dict[str, pygame.mixer.Sound] = {}
        self._loops: dict[str, pygame.mixer.Channel] = {}
        self._loop_ids: dict[str, int] = {}
        self._loop_vols: dict[str, tuple[float, float]] = {}
        self._last_oneshot_ms: dict[str, int] = {}
        self._loop_chan_count = 8
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(SR, -16, 2, 1024)
            pygame.mixer.set_num_channels(24)
            # Reserve channels 0..7 exclusively for loops so one-shots NEVER collide with or steal loop channels!
            pygame.mixer.set_reserved(self._loop_chan_count)
            self.available = True
        except Exception as exc:
            print(f"[Audio] Mixer unavailable ({exc}); running silent.")

    def get(self, key: str) -> pygame.mixer.Sound | None:
        if not self.available:
            return None
        if key in self._cache:
            return self._cache[key]
        builders = {
            # Backrooms
            "backrooms_hum": create_backrooms_hum,
            "backrooms_dread": create_backrooms_dread_drone,
            "backrooms_exit_hum": create_backrooms_exit_hum,
            "camera_flash": create_camera_flash,
            "ceiling_skitter": create_ceiling_skitter,
            "stalker_stun": create_stalker_stun,
            "backrooms_charge_cue": create_backrooms_charge_cue,
            "gate_open": create_gate_open,
            # Pinewoods Forest (woodland crickets, owls, leaves, twigs)
            "forest_night_bed": create_forest_night_bed,
            "owl_0": lambda: create_owl_hoot(0),
            "owl_1": lambda: create_owl_hoot(1),
            "leaves_0": lambda: create_leaf_rustle(0),
            "leaves_1": lambda: create_leaf_rustle(1),
            "twig_snap": create_twig_snap,
            "slender_1": lambda: create_slender_drone(1),
            "slender_2": lambda: create_slender_drone(2),
            "slender_3": lambda: create_slender_drone(3),
            "vhs_static": create_vhs_static_loop,
            "page_pickup": create_page_pickup,
            # The House (Metal Lighter, Doors, Hooded Stalker, F&H Piano, DbD Chase)
            "lighter_open": create_lighter_open,
            "lighter_close": create_lighter_close,
            "door_creak": create_door_creak,
            "deadbolt_unlock": create_deadbolt_unlock,
            "stalker_step": lambda: create_stalker_step(False),
            "stalker_step_muffled": lambda: create_stalker_step(True),
            "gasmask_breath": create_gasmask_breath,
            "cloak_whisper": create_cloak_whisper,
            "detect_piano": create_detect_piano_sting,
            "terror_heartbeat": create_terror_heartbeat,
            "chase_dbd": create_chase_dbd_loop,
            "item_pickup": create_item_pickup,
            # Castlevania (Tape 04: Bloodkeep)
            "bloody_tears": create_bloody_tears_bgm,
            "vampire_killer": create_vampire_killer_bgm,
            "cv_whip": create_cv_whip,
            "cv_rapier": create_cv_rapier,
            "cv_hit": create_cv_hit,
            "cv_pickup": create_cv_pickup,
            "cv_hurt": create_cv_hurt,
            "cv_sub": create_cv_sub,
            "cv_holy_water": create_cv_holy_water,
            "cv_quake": create_cv_quake,
            "cv_splash": create_cv_splash,
            "cv_acid": create_cv_acid,
            "cv_gator_roar": create_cv_gator_roar,
            "cv_clear": create_cv_clear,
            # Nacht der Untoten (Tape 05: CoD WaW Zombies)
            "nacht_ambience": create_nacht_ambience,
            "nacht_round_change": create_nacht_round_change,
            "nacht_gun_pistol": lambda: create_nacht_gunshot("pistol"),
            "nacht_gun_rifle": lambda: create_nacht_gunshot("rifle"),
            "nacht_gun_smg": lambda: create_nacht_gunshot("smg"),
            "nacht_gun_shotgun": lambda: create_nacht_gunshot("shotgun"),
            "nacht_gun_lmg": lambda: create_nacht_gunshot("lmg"),
            "nacht_gun_magnum": lambda: create_nacht_gunshot("magnum"),
            "nacht_raygun": create_nacht_raygun,
            "nacht_reload": create_nacht_reload,
            "nacht_knife": create_nacht_knife,
            "nacht_plank_fix": lambda: create_nacht_plank(True),
            "nacht_plank_break": lambda: create_nacht_plank(False),
            "nacht_box_jingle": create_nacht_box_jingle,
            "nacht_zombie_groan": create_nacht_zombie_groan,
            "nacht_zombie_hit": create_nacht_zombie_hit,
            "nacht_buy": create_nacht_buy,
            "nacht_powerup": create_nacht_powerup,
            # Bedroom Hub
            "hub_dusk": create_hub_dusk_ambience,
            # Shared Footsteps & UI
            "step_carpet": lambda: create_footstep("carpet"),
            "step_wood": lambda: create_footstep("wood"),
            "step_concrete": lambda: create_footstep("concrete"),
            "step_water": lambda: create_footstep("water"),
            "step_forest": lambda: create_footstep("forest"),
            "flash_click": create_flashlight_click,
            "menu_move": lambda: create_menu_blip(480.0),
            "menu_select": lambda: create_menu_blip(720.0),
            "tape_insert": create_tape_insert,
            "heartbeat": create_heartbeat,
            "jumpscare": create_jumpscare_sting,
        }
        if key not in builders:
            return None
        snd = builders[key]()
        self._cache[key] = snd
        return snd

    def _alloc_loop_channel(self) -> tuple[int, pygame.mixer.Channel] | None:
        used_ids = set(self._loop_ids.values())
        for idx in range(self._loop_chan_count):
            if idx not in used_ids:
                return idx, pygame.mixer.Channel(idx)
        # Fallback to non-reserved pool if > 8 simultaneous loops ever exist
        for idx in range(self._loop_chan_count, pygame.mixer.get_num_channels()):
            if idx not in used_ids:
                ch = pygame.mixer.Channel(idx)
                if not ch.get_busy():
                    return idx, ch
        return None

    def start_loop(self, key: str, volume: float = 1.0, muted: bool = False) -> pygame.mixer.Channel | None:
        if not self.available:
            return None
        self.stop_loop(key)
        snd = self.get(key)
        if snd is None:
            return None
        alloc = self._alloc_loop_channel()
        if alloc is not None:
            idx, ch = alloc
            base_v = max(0.0, min(1.0, volume))
            v = 0.0 if muted else base_v
            ch.stop()
            # Use 1-arg Mix_Volume BEFORE play() so volume persists across ch.play() with ZERO 100% spike!
            ch.set_volume(v)
            ch.play(snd, loops=-1, fade_ms=30 if v > 0.0 else 0)
            ch.set_volume(v)
            self._loops[key] = ch
            self._loop_ids[key] = idx
            self._loop_vols[key] = (base_v, base_v)
            return ch
        return None

    def set_loop_volume(self, key: str, volume: float, muted: bool = False) -> None:
        ch = self._loops.get(key)
        if ch is not None:
            base_v = max(0.0, min(1.0, volume))
            self._loop_vols[key] = (base_v, base_v)
            ch.set_volume(0.0 if muted else base_v)

    def set_loop_pan(self, key: str, left_vol: float, right_vol: float, muted: bool = False) -> None:
        """Set stereo left/right volume on an active loop (e.g., Backrooms Exit Gate Hatch hum)."""
        ch = self._loops.get(key)
        if ch is not None:
            lv = max(0.0, min(1.0, left_vol))
            rv = max(0.0, min(1.0, right_vol))
            self._loop_vols[key] = (lv, rv)
            if muted or max(lv, rv) <= 0.001:
                ch.set_volume(0.0)
            else:
                ch.set_volume(lv, rv)

    def duck_all_loops(self, factor: float, muted: bool = False) -> None:
        """Temporarily scale active loops proportionally (silent 0.0 loops STAY strictly 0.0 while paused!)."""
        f = max(0.0, min(1.0, factor))
        for key, ch in self._loops.items():
            lv, rv = self._loop_vols.get(key, (0.0, 0.0))
            if muted or max(lv, rv) * f <= 0.001:
                ch.set_volume(0.0)
            elif abs(lv - rv) < 1e-3:
                ch.set_volume(lv * f)
            else:
                ch.set_volume(lv * f, rv * f)

    def stop_loop(self, key: str) -> None:
        self._loop_ids.pop(key, None)
        self._loop_vols.pop(key, None)
        ch = self._loops.pop(key, None)
        if ch is not None:
            ch.stop()

    def play_oneshot(self, key: str, volume: float = 1.0, muted: bool = False) -> None:
        if muted or not self.available:
            return
        now = pygame.time.get_ticks()
        if now - self._last_oneshot_ms.get(key, -9999) < 42:
            return
        self._last_oneshot_ms[key] = now
        snd = self.get(key)
        if snd is not None:
            ch = pygame.mixer.find_channel(False)
            if ch is not None:
                v = max(0.0, min(1.0, volume))
                # 1-arg Mix_Volume BEFORE play() guarantees zero 1.0-volume blast!
                ch.set_volume(v)
                ch.play(snd)

    def play_panned(self, key: str, left_vol: float, right_vol: float, muted: bool = False) -> None:
        """Play a directional stereo-panned one-shot (owls, leaves, Stalker footsteps)."""
        if muted or not self.available:
            return
        snd = self.get(key)
        if snd is not None:
            ch = pygame.mixer.find_channel(False)
            if ch is not None:
                lv = max(0.0, min(1.0, left_vol))
                rv = max(0.0, min(1.0, right_vol))
                if max(lv, rv) <= 0.001:
                    return
                # Start muted via 1-arg Mix_Volume(0) BEFORE play(), then apply exact stereo (lv, rv)!
                ch.set_volume(0.0)
                ch.play(snd)
                ch.set_volume(lv, rv)

    def stop_all(self) -> None:
        if not self.available:
            return
        for ch in list(self._loops.values()):
            try:
                ch.stop()
            except Exception:
                pass
        self._loops.clear()
        self._loop_ids.clear()
        self._loop_vols.clear()
        pygame.mixer.stop()

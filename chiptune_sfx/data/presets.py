"""Per-category preset generators: known-good (category, params) pairs.

The first eight are line-by-line Python ports of jsfxr's preset functions
(chr15m/jsfxr sfxr.js, Unlicense/public domain), which are themselves the original
sfxr generator recipes. Field names map jsfxr -> SfxrParams: p_freq_ramp ->
freq_slide, p_freq_dramp -> freq_delta_slide, p_duty_ramp -> duty_sweep,
p_pha_offset/p_pha_ramp -> phaser_offset/phaser_sweep, p_lpf_ramp -> lpf_sweep,
p_hpf_ramp -> hpf_sweep. Wave constants agree (square=0, saw=1, sine=2, noise=3).

The rest are hand-written in the same style for categories jsfxr has no preset
for (doors, ambient, teleport, magic, fanfare, game_over, error) — grounded in
how those sounds are typically dialed in on sfxr/bfxr, not verified against any
reference implementation.
"""

from __future__ import annotations

import random

from chiptune_sfx.params import (
    WAVE_NOISE,
    WAVE_SAWTOOTH,
    WAVE_SINE,
    WAVE_SQUARE,
    SfxrParams,
)


def _frnd(rng: random.Random, x: float) -> float:
    """jsfxr frnd(x): uniform float in [0, x)."""
    return rng.random() * x


def _rnd(rng: random.Random, n: int) -> int:
    """jsfxr rnd(n): uniform int in [0, n] inclusive."""
    return rng.randint(0, n)


def _rndr(rng: random.Random, start: float, end: float) -> float:
    """jsfxr rndr(from, to): uniform float in [from, to)."""
    return rng.random() * (end - start) + start


# --- jsfxr ports ---------------------------------------------------------


def coin(rng: random.Random) -> SfxrParams:
    p = SfxrParams(
        wave_type=WAVE_SAWTOOTH,
        base_freq=0.4 + _frnd(rng, 0.5),
        env_attack=0.0,
        env_sustain=_frnd(rng, 0.1),
        env_decay=0.1 + _frnd(rng, 0.4),
        env_punch=0.3 + _frnd(rng, 0.3),
    )
    if _rnd(rng, 1):
        p.arp_speed = 0.5 + _frnd(rng, 0.2)
        p.arp_mod = 0.2 + _frnd(rng, 0.4)
    return p


def laser(rng: random.Random) -> SfxrParams:
    p = SfxrParams()
    p.wave_type = _rnd(rng, 2)
    if p.wave_type == WAVE_SINE and _rnd(rng, 1):
        p.wave_type = _rnd(rng, 1)
    if _rnd(rng, 2) == 0:
        p.base_freq = 0.3 + _frnd(rng, 0.6)
        p.freq_limit = _frnd(rng, 0.1)
        p.freq_slide = -0.35 - _frnd(rng, 0.3)
    else:
        p.base_freq = 0.5 + _frnd(rng, 0.5)
        p.freq_limit = max(0.2, p.base_freq - 0.2 - _frnd(rng, 0.6))
        p.freq_slide = -0.15 - _frnd(rng, 0.2)
    if p.wave_type == WAVE_SAWTOOTH:
        p.duty = 1.0
    if _rnd(rng, 1):
        p.duty = _frnd(rng, 0.5)
        p.duty_sweep = _frnd(rng, 0.2)
    else:
        p.duty = 0.4 + _frnd(rng, 0.5)
        p.duty_sweep = -_frnd(rng, 0.7)
    p.env_attack = 0.0
    p.env_sustain = 0.1 + _frnd(rng, 0.2)
    p.env_decay = _frnd(rng, 0.4)
    if _rnd(rng, 1):
        p.env_punch = _frnd(rng, 0.3)
    if _rnd(rng, 2) == 0:
        p.phaser_offset = _frnd(rng, 0.2)
        p.phaser_sweep = -_frnd(rng, 0.2)
    p.hpf_freq = _frnd(rng, 0.3)
    return p


def explosion(rng: random.Random) -> SfxrParams:
    p = SfxrParams(wave_type=WAVE_NOISE)
    if _rnd(rng, 1):
        p.base_freq = (0.1 + _frnd(rng, 0.4)) ** 2
        p.freq_slide = -0.1 + _frnd(rng, 0.4)
    else:
        p.base_freq = (0.2 + _frnd(rng, 0.7)) ** 2
        p.freq_slide = -0.2 - _frnd(rng, 0.2)
    if _rnd(rng, 4) == 0:
        p.freq_slide = 0.0
    if _rnd(rng, 2) == 0:
        p.repeat_speed = 0.3 + _frnd(rng, 0.5)
    p.env_attack = 0.0
    p.env_sustain = 0.1 + _frnd(rng, 0.3)
    p.env_decay = _frnd(rng, 0.5)
    if _rnd(rng, 1):
        p.phaser_offset = -0.3 + _frnd(rng, 0.9)
        p.phaser_sweep = -_frnd(rng, 0.3)
    p.env_punch = 0.2 + _frnd(rng, 0.6)
    if _rnd(rng, 1):
        p.vib_strength = _frnd(rng, 0.7)
        p.vib_speed = _frnd(rng, 0.6)
    if _rnd(rng, 2) == 0:
        p.arp_speed = 0.6 + _frnd(rng, 0.3)
        p.arp_mod = 0.8 - _frnd(rng, 1.6)
    return p


def powerup(rng: random.Random) -> SfxrParams:
    p = SfxrParams()
    if _rnd(rng, 1):
        p.wave_type = WAVE_SAWTOOTH
        p.duty = 1.0
    else:
        p.duty = _frnd(rng, 0.6)
    p.base_freq = 0.2 + _frnd(rng, 0.3)
    if _rnd(rng, 1):
        p.freq_slide = 0.1 + _frnd(rng, 0.4)
        p.repeat_speed = 0.4 + _frnd(rng, 0.4)
    else:
        p.freq_slide = 0.05 + _frnd(rng, 0.2)
        if _rnd(rng, 1):
            p.vib_strength = _frnd(rng, 0.7)
            p.vib_speed = _frnd(rng, 0.6)
    p.env_attack = 0.0
    p.env_sustain = _frnd(rng, 0.4)
    p.env_decay = 0.1 + _frnd(rng, 0.4)
    return p


def hit(rng: random.Random) -> SfxrParams:
    p = SfxrParams()
    p.wave_type = _rnd(rng, 2)
    if p.wave_type == WAVE_SINE:
        p.wave_type = WAVE_NOISE
    if p.wave_type == WAVE_SQUARE:
        p.duty = _frnd(rng, 0.6)
    if p.wave_type == WAVE_SAWTOOTH:
        p.duty = 1.0
    p.base_freq = 0.2 + _frnd(rng, 0.6)
    p.freq_slide = -0.3 - _frnd(rng, 0.4)
    p.env_attack = 0.0
    p.env_sustain = _frnd(rng, 0.1)
    p.env_decay = 0.1 + _frnd(rng, 0.2)
    if _rnd(rng, 1):
        p.hpf_freq = _frnd(rng, 0.3)
    return p


def jump(rng: random.Random) -> SfxrParams:
    p = SfxrParams(
        wave_type=WAVE_SQUARE,
        duty=_frnd(rng, 0.6),
        base_freq=0.3 + _frnd(rng, 0.3),
        freq_slide=0.1 + _frnd(rng, 0.2),
        env_attack=0.0,
        env_sustain=0.1 + _frnd(rng, 0.3),
        env_decay=0.1 + _frnd(rng, 0.2),
    )
    if _rnd(rng, 1):
        p.hpf_freq = _frnd(rng, 0.3)
    if _rnd(rng, 1):
        p.lpf_freq = 1.0 - _frnd(rng, 0.6)
    return p


def ui_blip(rng: random.Random) -> SfxrParams:
    # jsfxr blipSelect, or its click preset (explosion/hit squashed to a high,
    # heavily high-passed tick) half the time for variety
    if _rnd(rng, 1):
        return _click(rng)
    p = SfxrParams()
    p.wave_type = _rnd(rng, 1)
    p.duty = _frnd(rng, 0.6) if p.wave_type == WAVE_SQUARE else 1.0
    p.base_freq = 0.2 + _frnd(rng, 0.4)
    p.env_attack = 0.0
    p.env_sustain = 0.1 + _frnd(rng, 0.1)
    p.env_decay = _frnd(rng, 0.2)
    p.hpf_freq = 0.1
    return p


def synth(rng: random.Random) -> SfxrParams:
    return SfxrParams(
        wave_type=_rnd(rng, 1),
        base_freq=[0.2723171360931539, 0.19255692561524382, 0.13615778746815113][
            _rnd(rng, 2)
        ],
        env_attack=_frnd(rng, 0.5) if _rnd(rng, 4) > 3 else 0.0,
        env_sustain=_frnd(rng, 1.0),
        env_punch=_frnd(rng, 1.0),
        env_decay=_frnd(rng, 0.9) + 0.1,
        arp_mod=[0, 0, 0, 0, -0.3162, 0.7454, 0.7454][_rnd(rng, 6)],
        arp_speed=_frnd(rng, 0.5) + 0.4,
        duty=_frnd(rng, 1.0),
        duty_sweep=_frnd(rng, 1.0) if _rnd(rng, 2) == 2 else 0.0,
        lpf_freq=[1.0, 0.9 * _frnd(rng, 1.0) * _frnd(rng, 1.0) + 0.1][_rnd(rng, 1)],
        lpf_sweep=_rndr(rng, -1.0, 1.0),
        lpf_resonance=_frnd(rng, 1.0),
        hpf_freq=_frnd(rng, 1.0) if _rnd(rng, 3) == 3 else 0.0,
        hpf_sweep=_frnd(rng, 1.0) if _rnd(rng, 3) == 3 else 0.0,
    )


def tone(rng: random.Random) -> SfxrParams:
    return SfxrParams(
        wave_type=WAVE_SINE,
        base_freq=0.2 + _frnd(rng, 0.6),
        env_attack=0.0,
        env_sustain=0.4 + _frnd(rng, 0.5),
        env_decay=_frnd(rng, 0.2),
        env_punch=0.0,
    )


def random_sfx(rng: random.Random) -> SfxrParams:
    p = SfxrParams()
    p.wave_type = _rnd(rng, 3)
    if _rnd(rng, 1):
        p.base_freq = (_frnd(rng, 2.0) - 1.0) ** 3 + 0.5
    else:
        p.base_freq = _frnd(rng, 1.0) ** 2
    p.freq_limit = 0.0
    p.freq_slide = (_frnd(rng, 2.0) - 1.0) ** 5
    if p.base_freq > 0.7 and p.freq_slide > 0.2:
        p.freq_slide = -p.freq_slide
    if p.base_freq < 0.2 and p.freq_slide < -0.05:
        p.freq_slide = -p.freq_slide
    p.freq_delta_slide = (_frnd(rng, 2.0) - 1.0) ** 3
    p.duty = _frnd(rng, 2.0) - 1.0
    p.duty_sweep = (_frnd(rng, 2.0) - 1.0) ** 3
    p.vib_strength = (_frnd(rng, 2.0) - 1.0) ** 3
    p.vib_speed = _rndr(rng, -1.0, 1.0)
    p.env_attack = _rndr(rng, -1.0, 1.0) ** 3
    p.env_sustain = _rndr(rng, -1.0, 1.0) ** 2
    p.env_decay = _rndr(rng, -1.0, 1.0)
    p.env_punch = _frnd(rng, 0.8) ** 2
    if p.env_attack + p.env_sustain + p.env_decay < 0.2:
        p.env_sustain += 0.2 + _frnd(rng, 0.3)
        p.env_decay += 0.2 + _frnd(rng, 0.3)
    p.lpf_resonance = _rndr(rng, -1.0, 1.0)
    p.lpf_freq = 1.0 - _frnd(rng, 1.0) ** 3
    p.lpf_sweep = (_frnd(rng, 2.0) - 1.0) ** 3
    if p.lpf_freq < 0.1 and p.lpf_sweep < -0.05:
        p.lpf_sweep = -p.lpf_sweep
    p.hpf_freq = _frnd(rng, 1.0) ** 5
    p.hpf_sweep = (_frnd(rng, 2.0) - 1.0) ** 5
    p.phaser_offset = (_frnd(rng, 2.0) - 1.0) ** 3
    p.phaser_sweep = (_frnd(rng, 2.0) - 1.0) ** 3
    p.repeat_speed = _frnd(rng, 2.0) - 1.0
    p.arp_speed = _frnd(rng, 2.0) - 1.0
    p.arp_mod = _frnd(rng, 2.0) - 1.0
    return p


def _click(rng: random.Random) -> SfxrParams:
    p = explosion(rng) if _rnd(rng, 1) else hit(rng)
    if _rnd(rng, 1):
        p.freq_slide = -0.5 + _frnd(rng, 1.0)
    if _rnd(rng, 1):
        p.env_sustain = (_frnd(rng, 0.4) + 0.2) * p.env_sustain
        p.env_decay = (_frnd(rng, 0.4) + 0.2) * p.env_decay
    if _rnd(rng, 3) == 0:
        p.env_attack = _frnd(rng, 0.3)
    p.base_freq = 1.0 - _frnd(rng, 0.25)
    p.hpf_freq = 1.0 - _frnd(rng, 0.1)
    return p


# --- hand-written, no jsfxr equivalent -----------------------------------


def footstep(rng: random.Random) -> SfxrParams:
    return SfxrParams(
        wave_type=WAVE_NOISE,
        base_freq=0.1 + _frnd(rng, 0.3),
        env_attack=0.0,
        env_sustain=_frnd(rng, 0.05),
        env_punch=_frnd(rng, 0.2),
        env_decay=0.05 + _frnd(rng, 0.15),
        lpf_freq=0.3 + _frnd(rng, 0.5),
        hpf_freq=_frnd(rng, 0.2),
    )


def teleport(rng: random.Random) -> SfxrParams:
    p = SfxrParams(
        wave_type=_rnd(rng, 2),
        duty=_frnd(rng, 0.6),
        base_freq=0.4 + _frnd(rng, 0.4),
        # warp-out slides down, warp-in slides up
        freq_slide=(0.2 + _frnd(rng, 0.3)) * (1 if _rnd(rng, 1) else -1),
        vib_strength=0.2 + _frnd(rng, 0.4),
        vib_speed=0.4 + _frnd(rng, 0.4),
        env_attack=0.0,
        env_sustain=0.2 + _frnd(rng, 0.3),
        env_decay=0.2 + _frnd(rng, 0.3),
        phaser_offset=0.2 + _frnd(rng, 0.4),
        phaser_sweep=-0.1 - _frnd(rng, 0.2),
    )
    if _rnd(rng, 2) == 0:
        p.freq_delta_slide = -_frnd(rng, 0.3)
    return p


def magic(rng: random.Random) -> SfxrParams:
    p = SfxrParams(
        wave_type=_rnd(rng, 1),
        duty=_frnd(rng, 0.6),
        base_freq=0.5 + _frnd(rng, 0.4),
        arp_mod=0.3 + _frnd(rng, 0.5),
        arp_speed=0.4 + _frnd(rng, 0.4),
        env_attack=0.0,
        env_sustain=0.1 + _frnd(rng, 0.3),
        env_punch=_frnd(rng, 0.3),
        env_decay=0.2 + _frnd(rng, 0.3),
        hpf_freq=_frnd(rng, 0.2),
    )
    if _rnd(rng, 1):
        p.repeat_speed = 0.4 + _frnd(rng, 0.4)
    if _rnd(rng, 1):
        p.vib_strength = _frnd(rng, 0.4)
        p.vib_speed = 0.3 + _frnd(rng, 0.4)
    return p


def fanfare(rng: random.Random) -> SfxrParams:
    return SfxrParams(
        wave_type=_rnd(rng, 1),
        duty=_frnd(rng, 0.5),
        base_freq=0.3 + _frnd(rng, 0.3),
        arp_mod=0.3 + _frnd(rng, 0.4),
        arp_speed=0.3 + _frnd(rng, 0.3),
        repeat_speed=0.3 + _frnd(rng, 0.4),
        env_attack=0.0,
        env_sustain=0.4 + _frnd(rng, 0.4),
        env_decay=0.3 + _frnd(rng, 0.3),
    )


def game_over(rng: random.Random) -> SfxrParams:
    return SfxrParams(
        wave_type=_rnd(rng, 1),
        duty=_frnd(rng, 0.5),
        base_freq=0.3 + _frnd(rng, 0.3),
        freq_slide=-0.02 - _frnd(rng, 0.08),
        arp_mod=-0.3 - _frnd(rng, 0.4),
        arp_speed=0.2 + _frnd(rng, 0.3),
        repeat_speed=0.2 + _frnd(rng, 0.3),
        env_attack=0.0,
        env_sustain=0.3 + _frnd(rng, 0.3),
        env_decay=0.4 + _frnd(rng, 0.4),
    )


def door_open(rng: random.Random) -> SfxrParams:
    # low tonal creak, slow upward slide — mirrors generate.py's door_open heuristic bucket
    return SfxrParams(
        wave_type=_rnd(rng, 1),
        duty=_frnd(rng, 0.5),
        base_freq=0.05 + _frnd(rng, 0.15),
        freq_slide=0.03 + _frnd(rng, 0.12),
        env_attack=0.05 + _frnd(rng, 0.1),
        env_sustain=0.3 + _frnd(rng, 0.3),
        env_decay=0.2 + _frnd(rng, 0.3),
        vib_strength=_frnd(rng, 0.15),
        vib_speed=_frnd(rng, 0.3),
    )


def door_close(rng: random.Random) -> SfxrParams:
    # low punchy thud with falling pitch — mirrors generate.py's door_close heuristic bucket
    return SfxrParams(
        wave_type=_rnd(rng, 1),
        duty=_frnd(rng, 0.5),
        base_freq=0.05 + _frnd(rng, 0.15),
        freq_slide=-0.1 - _frnd(rng, 0.25),
        env_attack=0.0,
        env_sustain=0.05 + _frnd(rng, 0.15),
        env_punch=0.2 + _frnd(rng, 0.3),
        env_decay=0.1 + _frnd(rng, 0.3),
        lpf_freq=0.2 + _frnd(rng, 0.4),
    )


def ambient_loop(rng: random.Random) -> SfxrParams:
    # long steady drone: soft attack, held sustain, no pitch movement, no pop —
    # mirrors generate.py's ambient_loop heuristic bucket
    return SfxrParams(
        wave_type=_rnd(rng, 2),
        duty=_frnd(rng, 0.5),
        base_freq=0.05 + _frnd(rng, 0.3),
        env_attack=0.15 + _frnd(rng, 0.3),
        env_sustain=0.6 + _frnd(rng, 0.4),
        env_punch=0.0,
        env_decay=0.2 + _frnd(rng, 0.3),
        vib_strength=_frnd(rng, 0.2),
        vib_speed=_frnd(rng, 0.3),
        lpf_freq=0.3 + _frnd(rng, 0.5),
    )


def error(rng: random.Random) -> SfxrParams:
    p = SfxrParams(
        wave_type=_rnd(rng, 1),
        duty=0.3 + _frnd(rng, 0.4),
        base_freq=0.15 + _frnd(rng, 0.2),
        env_attack=0.0,
        env_sustain=0.1 + _frnd(rng, 0.15),
        env_punch=_frnd(rng, 0.2),
        env_decay=0.1 + _frnd(rng, 0.15),
    )
    if _rnd(rng, 1):
        p.arp_mod = -0.2 - _frnd(rng, 0.3)
        p.arp_speed = 0.3 + _frnd(rng, 0.3)
    if _rnd(rng, 1):
        p.repeat_speed = 0.5 + _frnd(rng, 0.3)
    return p


PRESETS = {
    "coin": coin,
    "laser": laser,
    "explosion": explosion,
    "powerup": powerup,
    "hit": hit,
    "jump": jump,
    "ui_blip": ui_blip,
    "synth": synth,
    "tone": tone,
    "random": random_sfx,
    "footstep": footstep,
    "teleport": teleport,
    "magic": magic,
    "fanfare": fanfare,
    "game_over": game_over,
    "error": error,
    "door_open": door_open,
    "door_close": door_close,
    "ambient_loop": ambient_loop,
}


def preset_params(category: str, rng: random.Random) -> SfxrParams:
    """Generate known-good params for a category, clamped into valid range."""
    return PRESETS[category](rng).clamped()

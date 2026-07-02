"""sfxr-compatible synth parameter schema and the string format the model is trained on.

The parameter space mirrors sfxr/bfxr/jsfxr so generated strings can be rendered by any
existing sfxr-compatible synth. Serialization is deliberately terse and regular: short
uppercase keys, fixed-precision values, fixed field order — the easiest possible language
for a tiny model to learn.

Example serialized form:

    WAVE=1 FREQ=0.520 FLIM=0.000 FSLIDE=0.230 FDSLIDE=0.000 DUTY=0.400 DSWEEP=0.000
    VIB=0.000 VSPEED=0.000 ATK=0.000 SUS=0.120 PUNCH=0.350 DEC=0.280 ARP=0.000
    ASPEED=0.000 REPEAT=0.000 PHASE=0.000 PSWEEP=0.000 LPF=1.000 LPSWEEP=0.000
    LPRES=0.000 HPF=0.000 HPSWEEP=0.000
"""

from __future__ import annotations

from dataclasses import dataclass, fields

# sfxr wave shapes
WAVE_SQUARE = 0
WAVE_SAWTOOTH = 1
WAVE_SINE = 2
WAVE_NOISE = 3

CATEGORIES = [
    "jump",
    "hit",
    "coin",
    "explosion",
    "door_open",
    "door_close",
    "footstep",
    "powerup",
    "laser",
    "ui_blip",
    "ambient_loop",
    # mined from category names used across CC0 8-bit packs (OpenGameArt/itch.io)
    "teleport",
    "magic",
    "fanfare",
    "game_over",
    "error",
    "synth",
    "tone",
    "random",
]

CATEGORY_ALIASES = {
    "menu_select": "ui_blip",
    "menu_selection": "ui_blip",
    "menu_confirm": "ui_blip",
    "menu_back": "ui_blip",
    "select": "ui_blip",
    "click": "ui_blip",
    "pickup": "coin",
    "hurt": "hit",
    "damage": "hit",
    "shoot": "laser",
    "zap": "laser",
    "warp": "teleport",
    "gameover": "game_over",
    "victory": "fanfare",
    "win": "fanfare",
    "lose": "game_over",
}

# (field name, serialized key). Order here is the canonical serialization order.
_FIELD_KEYS = [
    ("wave_type", "WAVE"),
    ("base_freq", "FREQ"),
    ("freq_limit", "FLIM"),
    ("freq_slide", "FSLIDE"),
    ("freq_delta_slide", "FDSLIDE"),
    ("duty", "DUTY"),
    ("duty_sweep", "DSWEEP"),
    ("vib_strength", "VIB"),
    ("vib_speed", "VSPEED"),
    ("env_attack", "ATK"),
    ("env_sustain", "SUS"),
    ("env_punch", "PUNCH"),
    ("env_decay", "DEC"),
    ("arp_mod", "ARP"),
    ("arp_speed", "ASPEED"),
    ("repeat_speed", "REPEAT"),
    ("phaser_offset", "PHASE"),
    ("phaser_sweep", "PSWEEP"),
    ("lpf_freq", "LPF"),
    ("lpf_sweep", "LPSWEEP"),
    ("lpf_resonance", "LPRES"),
    ("hpf_freq", "HPF"),
    ("hpf_sweep", "HPSWEEP"),
]


@dataclass
class SfxrParams:
    """One sound effect, in jsfxr's normalized parameter space.

    All floats are in [0, 1] except the slide/sweep/mod fields, which are in [-1, 1].
    """

    wave_type: int = WAVE_SQUARE
    base_freq: float = 0.3
    freq_limit: float = 0.0
    freq_slide: float = 0.0
    freq_delta_slide: float = 0.0
    duty: float = 0.0
    duty_sweep: float = 0.0
    vib_strength: float = 0.0
    vib_speed: float = 0.0
    env_attack: float = 0.0
    env_sustain: float = 0.3
    env_punch: float = 0.0
    env_decay: float = 0.4
    arp_mod: float = 0.0
    arp_speed: float = 0.0
    repeat_speed: float = 0.0
    phaser_offset: float = 0.0
    phaser_sweep: float = 0.0
    lpf_freq: float = 1.0
    lpf_sweep: float = 0.0
    lpf_resonance: float = 0.0
    hpf_freq: float = 0.0
    hpf_sweep: float = 0.0

    def to_string(self) -> str:
        """Serialize to the canonical training-string format."""
        parts = []
        for field_name, key in _FIELD_KEYS:
            value = getattr(self, field_name)
            if field_name == "wave_type":
                parts.append(f"{key}={value:d}")
            else:
                parts.append(f"{key}={value:.3f}")
        return " ".join(parts)

    @classmethod
    def from_string(cls, text: str) -> "SfxrParams":
        """Parse a serialized parameter string.

        Ignores unknown keys, defaults missing ones, and skips values that fail to
        parse — model-generated strings are sampled token-by-token and can contain
        a malformed value (e.g. "WAVE=0.933"), which should fall back to the default
        rather than crash the caller.
        """
        key_to_field = {key: field_name for field_name, key in _FIELD_KEYS}
        kwargs = {}
        for token in text.split():
            if "=" not in token:
                continue
            key, _, raw = token.partition("=")
            field_name = key_to_field.get(key)
            if field_name is None:
                continue
            try:
                kwargs[field_name] = int(raw) if field_name == "wave_type" else float(raw)
            except ValueError:
                continue
        return cls(**kwargs)

    def clamped(self) -> "SfxrParams":
        """Return a copy with every field clamped into its valid range (for model output)."""
        signed = {
            "freq_slide", "freq_delta_slide", "duty_sweep", "arp_mod",
            "phaser_offset", "phaser_sweep", "lpf_sweep", "hpf_sweep",
        }
        kwargs = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name == "wave_type":
                kwargs[f.name] = min(max(int(value), WAVE_SQUARE), WAVE_NOISE)
            elif f.name in signed:
                kwargs[f.name] = min(max(float(value), -1.0), 1.0)
            else:
                kwargs[f.name] = min(max(float(value), 0.0), 1.0)
        return SfxrParams(**kwargs)


def make_example(category: str, description: str, params: SfxrParams) -> str:
    """Format one training example: prompt then parameter string, one line."""
    category = normalize_category(category)
    if category not in CATEGORIES:
        raise ValueError(f"unknown category {category!r}, expected one of {CATEGORIES}")
    return f"<|prompt|> {category}: {description} <|params|> {params.to_string()} <|end|>"


def normalize_category(category: str) -> str:
    """Return the canonical training category for a user/source label."""
    normalized = category.strip().lower().replace("-", "_").replace(" ", "_")
    return CATEGORY_ALIASES.get(normalized, normalized)

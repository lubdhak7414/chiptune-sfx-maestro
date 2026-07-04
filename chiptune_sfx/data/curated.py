"""Phase 1b: parse curated third-party sfxr parameter packs into training examples.

Real, human-labeled sfxr binary saves (.sfs, sfxr save format version 102 — verified
byte-for-byte against sample files, see data/raw/) downloaded from OpenGameArt.org.
Cleaner supervision than data/generate.py's heuristic labels, but far fewer examples
and uneven category coverage (see _CATEGORY_RULES).

Also parses bfxr's ".bfxrlibrary" text format. Field order verified against bfxr's own
serializer (increpare/bfxr, SfxrParams.as: `ParamData` order, `Serialize()`/
`Deserialize()`): 32 comma-separated values per sound, empty field = 0.0 (bfxr's
`to4DP` emits "" for near-zero values and AS3 `Number("")` is 0), trailing tokens are
locked-param names. bfxr wave types 0-3 (square/saw/sine/noise, confirmed in
SfxrSynth.as) match sfxr exactly; sounds using bfxr-only wave types (4+) are skipped.
bfxr-only params (compression, harmonics, pitch-jump 2, bit crush) have no sfxr
equivalent and are dropped — they only shade timbre for the sounds in data/raw/.
"""

from __future__ import annotations

import argparse
import glob
import os
import struct

from chiptune_sfx.params import SfxrParams, make_example, normalize_category

# (path fragment, category). Matched case-insensitively against the full path;
# first match wins. Only covers packs actually present in data/raw/ — extend when
# more curated sources are added.
_CATEGORY_RULES = [
    ("menu_", "ui_blip"),
    ("beeps/", "ui_blip"),
    ("blip", "ui_blip"),
    ("collect/", "coin"),
    ("pickup", "coin"),
    ("explosion", "explosion"),
    ("powerup", "powerup"),
    ("laser", "laser"),
    ("bump", "hit"),
    ("hurt", "hit"),
    ("jump", "jump"),
    ("alarms/", "error"),
    ("alert", "error"),
    ("score", "coin"),
    # categories added from CC0 pack naming conventions; no curated packs use these
    # names yet, but future downloads into data/raw/ will match automatically
    ("teleport", "teleport"),
    ("warp", "teleport"),
    ("magic", "magic"),
    ("spell", "magic"),
    ("fanfare", "fanfare"),
    ("jingle_win", "fanfare"),
    ("gameover", "game_over"),
    ("game_over", "game_over"),
    ("jingle_lose", "game_over"),
    ("error", "error"),
]

_SFS_VERSION = 102
_SFS_SIZE = 105

# bfxr settings-string field order, from bfxr's own SfxrParams.as `ParamData` array
# (which both Serialize() and Deserialize() iterate in order). None = no sfxr
# equivalent, value is dropped.
_BFXR_FIELDS: list[tuple[str, str | None]] = [
    ("waveType", "wave_type"),
    ("masterVolume", None),
    ("attackTime", "env_attack"),
    ("sustainTime", "env_sustain"),
    ("sustainPunch", "env_punch"),
    ("decayTime", "env_decay"),
    ("compressionAmount", None),
    ("startFrequency", "base_freq"),
    ("minFrequency", "freq_limit"),
    ("slide", "freq_slide"),
    ("deltaSlide", "freq_delta_slide"),
    ("vibratoDepth", "vib_strength"),
    ("vibratoSpeed", "vib_speed"),
    ("overtones", None),
    ("overtoneFalloff", None),
    ("changeRepeat", None),
    ("changeAmount", "arp_mod"),
    ("changeSpeed", "arp_speed"),
    ("changeAmount2", None),
    ("changeSpeed2", None),
    ("squareDuty", "duty"),
    ("dutySweep", "duty_sweep"),
    ("repeatSpeed", "repeat_speed"),
    ("flangerOffset", "phaser_offset"),
    ("flangerSweep", "phaser_sweep"),
    ("lpFilterCutoff", "lpf_freq"),
    ("lpFilterCutoffSweep", "lpf_sweep"),
    ("lpFilterResonance", "lpf_resonance"),
    ("hpFilterCutoff", "hpf_freq"),
    ("hpFilterCutoffSweep", "hpf_sweep"),
    ("bitCrush", None),
    ("bitCrushSweep", None),
]

# sfxr's four wave shapes; bfxr types 4+ (triangle, pink noise, tan, ...) don't exist
# in the sfxr param space and can't be rendered faithfully, so those sounds are skipped.
_BFXR_MAX_SFXR_WAVE = 3


def category_for(path: str) -> str | None:
    lower = path.lower()
    for fragment, category in _CATEGORY_RULES:
        if fragment in lower:
            return normalize_category(category)
    return None


def parse_sfs(path: str) -> SfxrParams:
    """Parse an sfxr binary save file (format version 102, little-endian, 105 bytes).

    Layout: int32 version, int32 wave_type, then floats sound_vol/base_freq/freq_limit/
    freq_ramp/freq_dramp/duty/duty_ramp/vib_strength/vib_speed/vib_delay/env_attack/
    env_sustain/env_decay/env_punch, a 1-byte filter_on bool, then floats lpf_resonance/
    lpf_freq/lpf_ramp/hpf_freq/hpf_ramp/pha_offset/pha_ramp/repeat_speed/arp_speed/arp_mod.
    """
    with open(path, "rb") as f:
        data = f.read()
    if len(data) != _SFS_SIZE:
        raise ValueError(f"{path}: expected {_SFS_SIZE} bytes, got {len(data)}")
    version, wave_type = struct.unpack_from("<ii", data, 0)
    if version != _SFS_VERSION:
        raise ValueError(f"{path}: unsupported sfxr save version {version}")
    (
        _sound_vol, base_freq, freq_limit, freq_ramp, freq_dramp,
        duty, duty_ramp, vib_strength, vib_speed,
    ) = struct.unpack_from("<9f", data, 8)
    _vib_delay, env_attack, env_sustain, env_decay, env_punch = struct.unpack_from("<5f", data, 44)
    # byte 64 is the filter_on bool; sfxr writes filter params either way, so ignore it.
    (
        lpf_resonance, lpf_freq, lpf_ramp, hpf_freq, hpf_ramp,
        pha_offset, pha_ramp, repeat_speed, arp_speed, arp_mod,
    ) = struct.unpack_from("<10f", data, 65)
    return SfxrParams(
        wave_type=wave_type,
        base_freq=base_freq,
        freq_limit=freq_limit,
        freq_slide=freq_ramp,
        freq_delta_slide=freq_dramp,
        duty=duty,
        duty_sweep=duty_ramp,
        vib_strength=vib_strength,
        vib_speed=vib_speed,
        env_attack=env_attack,
        env_sustain=env_sustain,
        env_punch=env_punch,
        env_decay=env_decay,
        arp_mod=arp_mod,
        arp_speed=arp_speed,
        repeat_speed=repeat_speed,
        phaser_offset=pha_offset,
        phaser_sweep=pha_ramp,
        lpf_freq=lpf_freq,
        lpf_sweep=lpf_ramp,
        lpf_resonance=lpf_resonance,
        hpf_freq=hpf_freq,
        hpf_sweep=hpf_ramp,
    ).clamped()


def parse_bfxr_settings(settings: str) -> SfxrParams | None:
    """Parse one bfxr settings string (comma-delimited, `_BFXR_FIELDS` order).

    Returns None for sounds that don't fit the sfxr param space (bfxr-only wave
    types) or strings that aren't a plain settings CSV (mixer entries, headers).
    Empty fields mean 0.0; tokens past the 32 values are locked-param names and
    are ignored, exactly as bfxr's own Deserialize() does.
    """
    fields = settings.split(",")
    if len(fields) < len(_BFXR_FIELDS):
        return None
    kwargs = {}
    for raw, (_, sfxr_field) in zip(fields, _BFXR_FIELDS):
        try:
            value = float(raw) if raw else 0.0
        except ValueError:
            return None
        if sfxr_field is not None:
            kwargs[sfxr_field] = value
    wave = kwargs["wave_type"]
    if wave != int(wave) or not 0 <= int(wave) <= _BFXR_MAX_SFXR_WAVE:
        return None
    kwargs["wave_type"] = int(wave)
    return SfxrParams(**kwargs).clamped()


def parse_bfxrlibrary(path: str) -> list[tuple[str, SfxrParams]]:
    """Parse a .bfxrlibrary file into (sound name, params) pairs.

    Library lines look like "Name:<settings csv>"; the csv's trailing tokens
    (locked-param names, item ids) fall past the 32 parameter fields and are
    ignored. Header lines, mixer entries, and bfxr-only sounds are skipped via
    parse_bfxr_settings() returning None.
    """
    sounds = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if ":" not in line:
                continue
            name, _, rest = line.partition(":")
            params = parse_bfxr_settings(rest)
            if params is not None:
                sounds.append((name, params))
    return sounds


def describe(category: str, stem: str) -> str:
    """Turn a filename stem like 'player_pickup_1up' into a short prompt description."""
    words = [w.lower() for w in stem.replace("-", "_").split("_") if not w.isdigit()]
    return " ".join(words) if words else category.replace("_", " ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out", default="data/curated_corpus.txt")
    args = parser.parse_args()

    kept, skipped = 0, 0
    with open(args.out, "w") as f:
        for path in sorted(glob.glob(os.path.join(args.raw_dir, "**/*.sfs"), recursive=True)):
            category = category_for(path)
            if category is None:
                skipped += 1
                continue
            params = parse_sfs(path)
            stem = os.path.splitext(os.path.basename(path))[0]
            f.write(make_example(category, describe(category, stem), params) + "\n")
            kept += 1
        for path in sorted(
            glob.glob(os.path.join(args.raw_dir, "**/*.bfxrlibrary"), recursive=True)
        ):
            for name, params in parse_bfxrlibrary(path):
                category = category_for(name)
                if category is None:
                    skipped += 1
                    continue
                f.write(make_example(category, describe(category, name), params) + "\n")
                kept += 1
    print(f"wrote {kept} curated examples to {args.out} ({skipped} skipped, no category match)")


if __name__ == "__main__":
    main()

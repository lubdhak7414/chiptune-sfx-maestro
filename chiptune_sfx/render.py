"""Phase 5: render SfxrParams to audio via a jsfxr-compatible synth.

Ports the classic sfxr/jsfxr wave-generation loop (DrPetter's original C++ synth, as
popularized by the public-domain jsfxr.js port): oscillator (square/saw/sine/noise) +
frequency envelope with slide/delta-slide/vibrato/arpeggio + duty cycle sweep +
low-pass and high-pass filters + phaser + volume envelope (attack/sustain/punch/decay),
8x oversampled per output sample. Field names here match SfxrParams directly (same
names data/curated.py's .sfs parser already produces).

Not validated byte-for-byte against a reference decoder — there's no bundled reference
implementation to diff against. Validated by ear and by the same acoustic invariants
data/generate.py's heuristics rely on (noise + long decay -> explosion-ish, sharp
attack + high freq + short decay -> jump/blip-ish).
"""

from __future__ import annotations

import argparse
import math
import random

import numpy as np

from chiptune_sfx.params import SfxrParams

SAMPLE_RATE = 44100
_OVERSAMPLING = 8
_MAX_SAMPLES = SAMPLE_RATE * 10  # safety cap; envelope normally ends well before this


def _frequency_state(p: SfxrParams) -> tuple:
    """State reset both at synth start and on every repeat_speed retrigger.

    As in sfxr/jsfxr, a repeat restarts pitch, slide, duty and arpeggio only; the
    envelope, filters, vibrato and phaser keep running.
    """
    period = 100.0 / (p.base_freq * p.base_freq + 0.001)
    max_period = 100.0 / (p.freq_limit * p.freq_limit + 0.001)
    slide = 1.0 - p.freq_slide**3 * 0.01
    delta_slide = -(p.freq_delta_slide**3) * 0.000001

    square_duty = 0.5 - p.duty * 0.5
    square_slide = -p.duty_sweep * 0.00005

    if p.arp_mod >= 0:
        arp_mult = 1.0 - p.arp_mod**2 * 0.9
    else:
        arp_mult = 1.0 + p.arp_mod**2 * 10.0
    arp_limit = 0 if p.arp_speed == 1 else int((1 - p.arp_speed) ** 2 * 20000 + 32)
    arp_time = 0
    return (
        period, max_period, slide, delta_slide, square_duty, square_slide,
        arp_mult, arp_time, arp_limit,
    )


def _filter_envelope_phaser_state(p: SfxrParams) -> dict:
    """State set up once at synth start."""
    flt_w = p.lpf_freq**3 * 0.1
    flt_dmp = min(5.0 / (1.0 + p.lpf_resonance**2 * 20.0) * (0.01 + flt_w), 0.8)
    phaser_offset = p.phaser_offset**2 * 1020
    if p.phaser_offset < 0:
        phaser_offset = -phaser_offset
    phaser_delta_offset = p.phaser_sweep**2
    if p.phaser_sweep < 0:
        phaser_delta_offset = -phaser_delta_offset
    return {
        "flt_p": 0.0,
        "flt_dp": 0.0,
        "flt_w": flt_w,
        "flt_w_d": 1.0 + p.lpf_sweep * 0.0001,
        "flt_dmp": flt_dmp,
        "flt_php": 0.0,
        "flt_hp": p.hpf_freq**2 * 0.1,
        "flt_hp_d": 1.0 + p.hpf_sweep * 0.0003,
        "vib_phase": 0.0,
        "vib_speed": p.vib_speed**2 * 0.01,
        "vib_amp": p.vib_strength * 0.5,
        "env_stage": 0,
        "env_time": 0,
        "env_vol": 0.0,
        "env_length": [
            int(p.env_attack**2 * 100000),
            int(p.env_sustain**2 * 100000),
            int(p.env_decay**2 * 100000) + 10,
        ],
        "phaser_offset": phaser_offset,
        "phaser_delta_offset": phaser_delta_offset,
        "phaser_pos": 0,
        "phaser_buffer": [0.0] * 1024,
        "noise_buffer": [random.uniform(-1.0, 1.0) for _ in range(32)],
    }


def render(params: SfxrParams, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Render params to a mono float32 waveform in [-1, 1]."""
    p = params

    (
        period, max_period, slide, delta_slide, square_duty, square_slide,
        arp_mult, arp_time, arp_limit,
    ) = _frequency_state(p)

    repeat_time = 0
    repeat_limit = 0 if p.repeat_speed == 0 else int((1 - p.repeat_speed) ** 2 * 20000 + 32)

    s = _filter_envelope_phaser_state(p)
    phase = 0
    samples: list[float] = []

    while len(samples) < _MAX_SAMPLES:
        repeat_time += 1
        if repeat_limit and repeat_time >= repeat_limit:
            repeat_time = 0
            (
                period, max_period, slide, delta_slide, square_duty, square_slide,
                arp_mult, arp_time, arp_limit,
            ) = _frequency_state(p)

        arp_time += 1
        if arp_limit and arp_time >= arp_limit:
            arp_limit = 0
            period *= arp_mult

        slide += delta_slide
        period *= slide
        if period > max_period:
            period = max_period
            if p.freq_limit > 0:
                break

        rfperiod = period
        if s["vib_amp"] > 0:
            s["vib_phase"] += s["vib_speed"]
            rfperiod = period * (1 + math.sin(s["vib_phase"]) * s["vib_amp"])
        iperiod = max(int(rfperiod), _OVERSAMPLING)

        if p.wave_type == 0:
            square_duty = min(max(square_duty + square_slide, 0.0), 0.5)

        s["env_time"] += 1
        env_length = s["env_length"]
        if s["env_time"] > env_length[s["env_stage"]]:
            s["env_time"] = 0
            s["env_stage"] += 1
            if s["env_stage"] >= 3:
                break
        stage, t = s["env_stage"], s["env_time"]
        if stage == 0:
            s["env_vol"] = t / env_length[0] if env_length[0] else 1.0
        elif stage == 1:
            frac = (1 - t / env_length[1]) if env_length[1] else 0.0
            s["env_vol"] = 1.0 + frac * 2.0 * p.env_punch
        else:
            s["env_vol"] = (1.0 - t / env_length[2]) if env_length[2] else 0.0

        s["phaser_offset"] += s["phaser_delta_offset"]
        iphase = min(abs(int(s["phaser_offset"])), 1023)

        if s["flt_hp_d"] != 0:
            s["flt_hp"] = min(max(s["flt_hp"] * s["flt_hp_d"], 0.00001), 0.1)

        ssample = 0.0
        noise_buffer = s["noise_buffer"]
        phaser_buffer = s["phaser_buffer"]
        for _ in range(_OVERSAMPLING):
            phase += 1
            if phase >= iperiod:
                phase %= iperiod
                if p.wave_type == 3:
                    noise_buffer = s["noise_buffer"] = [
                        random.uniform(-1.0, 1.0) for _ in range(32)
                    ]

            fp = phase / iperiod
            if p.wave_type == 0:
                sample = 0.5 if fp < square_duty else -0.5
            elif p.wave_type == 1:
                sample = 1.0 - fp * 2.0
            elif p.wave_type == 2:
                sample = math.sin(fp * 2.0 * math.pi)
            else:
                sample = noise_buffer[int(fp * 32) % 32]

            pp = s["flt_p"]
            s["flt_w"] = min(max(s["flt_w"] * s["flt_w_d"], 0.0), 0.1)
            if p.lpf_freq != 1:
                s["flt_dp"] += (sample - s["flt_p"]) * s["flt_w"]
                s["flt_dp"] -= s["flt_dp"] * s["flt_dmp"]
            else:
                s["flt_p"] = sample
                s["flt_dp"] = 0.0
            s["flt_p"] += s["flt_dp"]

            s["flt_php"] += s["flt_p"] - pp
            s["flt_php"] -= s["flt_php"] * s["flt_hp"]
            sample = s["flt_php"]

            phaser_buffer[s["phaser_pos"] & 1023] = sample
            sample += phaser_buffer[(s["phaser_pos"] - iphase + 1024) & 1023]
            s["phaser_pos"] = (s["phaser_pos"] + 1) & 1023

            ssample += sample * s["env_vol"]

        ssample = ssample / _OVERSAMPLING * 2.0
        samples.append(min(max(ssample, -1.0), 1.0))

    return np.array(samples, dtype=np.float32)


def write_wav(path: str, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write a mono float waveform to a 16-bit WAV file."""
    import wave

    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(pcm.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("params", nargs="?", help="literal param string, e.g. sample.py's output")
    parser.add_argument("--prompt", help="generate params from a checkpoint instead of a literal string")
    parser.add_argument("--checkpoint", default="checkpoints/model.pt")
    parser.add_argument("--tokenizer", default="data/tokenizer.json")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--out", default="out.wav")
    args = parser.parse_args()

    if args.prompt:
        import torch
        from tokenizers import Tokenizer

        from chiptune_sfx.model import GPT
        from chiptune_sfx.sample import sample_params

        device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model = GPT(ckpt["config"]).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        tokenizer = Tokenizer.from_file(args.tokenizer)
        params = sample_params(model, tokenizer, args.prompt, device, args.temperature)
    elif args.params:
        params = SfxrParams.from_string(args.params).clamped()
    else:
        parser.error("provide either a literal param string or --prompt")

    audio = render(params)
    write_wav(args.out, audio)
    print(f"wrote {len(audio) / SAMPLE_RATE:.2f}s to {args.out}  ({params.to_string()})")


if __name__ == "__main__":
    main()

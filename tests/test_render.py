import os
import wave

import numpy as np

from chiptune_sfx.params import SfxrParams
from chiptune_sfx.render import SAMPLE_RATE, render, write_wav


def test_render_produces_bounded_nonempty_audio():
    audio = render(SfxrParams(wave_type=1, base_freq=0.4, env_sustain=0.2, env_decay=0.3))
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert len(audio) > 0
    assert np.all(audio >= -1.0) and np.all(audio <= 1.0)
    assert np.any(audio != 0.0)


def test_render_respects_max_samples_cap():
    # env_sustain/env_decay near 1.0 would run away without the safety cap.
    audio = render(SfxrParams(env_attack=1.0, env_sustain=1.0, env_decay=1.0))
    assert len(audio) <= SAMPLE_RATE * 10


def test_render_different_wave_types_differ():
    base = dict(base_freq=0.4, env_sustain=0.2, env_decay=0.2)
    square = render(SfxrParams(wave_type=0, **base))
    noise = render(SfxrParams(wave_type=3, **base))
    n = min(len(square), len(noise))
    assert n > 0
    assert not np.allclose(square[:n], noise[:n])


def test_write_wav_roundtrip(tmp_path):
    audio = render(SfxrParams(wave_type=2, base_freq=0.5, env_sustain=0.1, env_decay=0.2))
    out_path = str(tmp_path / "out.wav")
    write_wav(out_path, audio)

    assert os.path.exists(out_path)
    with wave.open(out_path, "rb") as f:
        assert f.getnchannels() == 1
        assert f.getsampwidth() == 2
        assert f.getframerate() == SAMPLE_RATE
        assert f.getnframes() == len(audio)


def test_repeat_does_not_restart_envelope():
    params = SfxrParams(
        base_freq=0.3, env_sustain=0.4, env_decay=0.4, arp_mod=0.4, arp_speed=0.4,
        repeat_speed=0.5,
    )
    assert len(render(params)) < SAMPLE_RATE

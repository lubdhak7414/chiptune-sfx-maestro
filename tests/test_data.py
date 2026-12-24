import random

import pytest

from chiptune_sfx.data.curated import (
    category_for,
    parse_bfxr_settings,
    parse_bfxrlibrary,
)
from chiptune_sfx.data.generate import heuristic_label, random_params
from chiptune_sfx.data.presets import PRESETS, preset_params
from chiptune_sfx.data.validate import validate_corpus, validate_line
from chiptune_sfx.params import CATEGORIES, SfxrParams, make_example
from chiptune_sfx.render import SAMPLE_RATE, render

# real line from data/raw/8bit_platformer/bfxr_sounds/sfx.bfxrlibrary (Laser1),
# settings part only — cross-checked field by field against bfxr's SfxrParams.as
_LASER1 = (
    "1,0.5,,0.255,,0.405,0.295,0.75,0.2,-0.305,-0.01,,,0.33,0.035,,-0.03,,-0.045,,"
    "0.1307,0.1335,,,,1,0.01,,,,,,masterVolume"
)


def test_parse_bfxr_settings_field_mapping():
    params = parse_bfxr_settings(_LASER1)
    assert params is not None
    assert params.wave_type == 1
    assert abs(params.base_freq - 0.75) < 1e-6  # startFrequency
    assert abs(params.freq_limit - 0.2) < 1e-6  # minFrequency
    assert abs(params.freq_slide - (-0.305)) < 1e-6  # slide
    assert abs(params.env_sustain - 0.255) < 1e-6  # sustainTime
    assert abs(params.env_decay - 0.405) < 1e-6  # decayTime
    assert abs(params.duty - 0.1307) < 1e-6  # squareDuty
    assert abs(params.arp_mod - (-0.03)) < 1e-6  # changeAmount
    assert params.env_attack == 0.0  # empty field means 0.0
    assert params.lpf_freq == 1.0


def test_parse_bfxr_settings_rejects_non_sfxr_wave_types():
    # bfxr wave types 4+ (triangle, pink noise, ...) have no sfxr equivalent
    assert parse_bfxr_settings("7" + ",0" * 31) is None
    assert parse_bfxr_settings("6.9757" + ",0" * 31) is None
    assert parse_bfxr_settings("3" + ",0" * 31) is not None


def test_parse_bfxr_settings_rejects_non_settings_lines():
    assert parse_bfxr_settings("true,true,22,2") is None  # library header
    assert parse_bfxr_settings("-1>1>-1||0|1|false" + ",0" * 31) is None  # mixer entry


def test_parse_bfxrlibrary_smoke(tmp_path):
    lib = tmp_path / "test.bfxrlibrary"
    lib.write_text("104\n\ntrue,true,22,2\n\nLaser1:" + _LASER1 + ":8\n")
    sounds = parse_bfxrlibrary(str(lib))
    # the ":8" item-id suffix lands past the 32 fields and must not break parsing
    assert len(sounds) == 1
    name, params = sounds[0]
    assert name == "Laser1"
    assert params.wave_type == 1
    assert category_for(name) == "laser"


def test_heuristic_covers_door_and_ambient_categories():
    door_close = SfxrParams(
        base_freq=0.15, freq_slide=-0.3, env_punch=0.4, env_decay=0.3
    )
    assert heuristic_label(door_close) == "door_close"
    door_open = SfxrParams(
        wave_type=0, base_freq=0.15, freq_slide=0.1, env_sustain=0.5, env_decay=0.6
    )
    assert heuristic_label(door_open) == "door_open"
    ambient = SfxrParams(
        env_attack=0.4, env_sustain=0.8, freq_slide=0.0, env_punch=0.0
    )
    assert heuristic_label(ambient) == "ambient_loop"


def test_heuristic_yields_every_new_category():
    rng = random.Random(0)
    counts = {"door_open": 0, "door_close": 0, "ambient_loop": 0}
    for _ in range(20_000):
        label = heuristic_label(random_params(rng))
        if label in counts:
            counts[label] += 1
    for category, count in counts.items():
        assert count > 20, f"{category} starved: {count} in 20k samples"


def test_all_presets_are_valid_corpus_categories():
    assert set(PRESETS).issubset(CATEGORIES)
    rng = random.Random(0)
    for category in PRESETS:
        params = preset_params(category, rng)
        assert isinstance(params, SfxrParams)
        assert params == params.clamped()


def test_tone_preset_is_sine_and_sustained():
    params = preset_params("tone", random.Random(999))
    assert params.wave_type == 2  # sine
    assert params.env_attack == 0.0
    assert params.env_punch == 0.0
    assert params.base_freq > 0.0  # non-zero frequency
    assert params.env_sustain > 0.0  # sustained tone


def test_random_params_exercises_freq_limit():
    rng = random.Random(0)
    assert any(random_params(rng).freq_limit > 0 for _ in range(100))


def test_validate_corpus_accepts_good_lines_and_rejects_bad_lines(tmp_path):
    good = tmp_path / "good.txt"
    good.write_text(make_example("menu_select", "menu select click", SfxrParams()) + "\n")
    assert validate_corpus(str(good)) == []

    bad = "<|prompt|> unknown: nope <|params|> WAVE=0 FREQ=2.000 <|end|>"
    errors = validate_line(bad, 7)
    assert any("unknown category" in error for error in errors)
    assert any("missing param keys" in error for error in errors)
    assert any("out-of-range base_freq" in error for error in errors)


def test_preset_audio_smoke():
    rng = random.Random(1)
    for category in PRESETS:
        audio = render(preset_params(category, rng))
        assert len(audio) > 0, category
        assert len(audio) <= SAMPLE_RATE * 10, category
        assert audio.max() <= 1.0 and audio.min() >= -1.0, category
        assert (audio != 0.0).any(), category


def test_random_params_cutoff_stays_below_base_freq():
    rng = random.Random(0)
    for _ in range(2000):
        params = random_params(rng)
        assert params.freq_limit == 0.0 or params.freq_limit < params.base_freq


def test_enrich_limit_keeps_the_rest_of_the_corpus(tmp_path, monkeypatch):
    from chiptune_sfx.data import enrich

    path = tmp_path / "corpus.txt"
    path.write_text("".join(
        make_example("jump", f"hop number {i}", SfxrParams(base_freq=0.4)) + "\n"
        for i in range(30)
    ))
    before = path.read_text()
    monkeypatch.setattr(
        "sys.argv",
        ["enrich", "--provider", "none", "--limit", "10", "--corpus", str(path), "--out", str(path)],
    )
    enrich.main()
    assert path.read_text() == before


def test_enrich_keeps_originals_on_unreadable_reply(monkeypatch):
    from types import SimpleNamespace as NS

    anthropic = pytest.importorskip("anthropic")
    from chiptune_sfx.data import enrich

    def result(i, content):
        return NS(custom_id=f"chunk-{i}", result=NS(type="succeeded", message=NS(content=content)))

    class Batches:
        def create(self, requests):
            raise AssertionError("resume must not submit a new batch")

        def retrieve(self, batch_id):
            return NS(id=batch_id, processing_status="ended")

        def results(self, batch_id):
            return [result(0, []), result(1, [NS(type="text", text='{"desc')])]

    monkeypatch.setattr(anthropic, "Anthropic", lambda: NS(messages=NS(batches=Batches())))
    examples = [("jump", f"hop {i}", "") for i in range(25)]
    out = enrich.enrich_anthropic(examples, "stub-model", batch_id="stub-batch")
    assert out == [desc for _, desc, _ in examples]

import random

from chiptune_sfx.data.generate import heuristic_label, random_params
from chiptune_sfx.params import CATEGORIES, SfxrParams, make_example, normalize_category


def test_roundtrip():
    original = SfxrParams(wave_type=3, base_freq=0.52, freq_slide=-0.23, env_punch=0.35)
    restored = SfxrParams.from_string(original.to_string())
    assert restored == SfxrParams.from_string(restored.to_string())
    assert abs(restored.base_freq - 0.52) < 1e-3
    assert restored.wave_type == 3


def test_from_string_ignores_junk():
    params = SfxrParams.from_string("FREQ=0.500 BOGUS=1.0 notakv WAVE=2")
    assert params.base_freq == 0.5
    assert params.wave_type == 2


def test_from_string_skips_malformed_value():
    params = SfxrParams.from_string("WAVE=0.933 FREQ=0.500")
    assert params.wave_type == SfxrParams().wave_type
    assert params.base_freq == 0.5


def test_clamped():
    params = SfxrParams(wave_type=9, base_freq=1.7, freq_slide=-2.0).clamped()
    assert params.wave_type == 3
    assert params.base_freq == 1.0
    assert params.freq_slide == -1.0


def test_make_example_format():
    example = make_example("jump", "short high jump", SfxrParams())
    assert example.startswith("<|prompt|> jump: short high jump <|params|> ")
    assert example.endswith(" <|end|>")


def test_make_example_accepts_category_aliases():
    example = make_example("menu_select", "menu select click", SfxrParams())
    assert example.startswith("<|prompt|> ui_blip: menu select click <|params|> ")
    assert normalize_category("game-over") == "game_over"


def test_heuristic_labels_are_valid_categories():
    rng = random.Random(0)
    labeled = 0
    for _ in range(2000):
        label = heuristic_label(random_params(rng))
        if label is not None:
            assert label in CATEGORIES
            labeled += 1
    assert labeled > 100  # heuristics should keep a usable fraction

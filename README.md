# Chiptune SFX Maestro

A from-scratch NanoGPT-style model that generates 8-bit game sound effects (jump, hit, coin,
explosion, door open/close, footstep, powerup, laser, UI blip, teleport, game over, and more)
from a short text prompt.

Instead of generating audio waveforms directly, the model outputs a compact **synth parameter
string** (wave shape, base frequency, freq slide, ADSR envelope, vibrato, arpeggio, duty cycle,
filter cutoffs — the same parameter space used by sfxr/bfxr/jsfxr). That string is rendered to
audio by an existing sfxr-compatible synth, so the model only ever has to learn a short,
structured, highly repetitive sequence — a good fit for a tiny model trained cheaply.

## Why this over the alternatives
sfxr/bfxr already cover "random 8-bit sound," but game-jam devs still hand-tune parameters to hit
a specific cue (jump vs. hit vs. door). A text-prompted generator that outputs tuned params is a
real gap, not just a novelty.

## Plan

### Phase 1 — Dataset
- Generate/collect labeled sfxr-style parameter sets, tagged by use-case category
  (jump, hit, coin, explosion, door_open, door_close, footstep, powerup, laser, ui_blip,
  ambient_loop, teleport, magic, fanfare, game_over, error, plus jsfxr synth/tone/random presets).
- Two label sources to try:
  1. Heuristic auto-labeling of randomized params by acoustic features (e.g. sharp attack + high
     freq + short decay -> jump/blip; noise channel + long decay + low freq -> explosion).
  2. Curated, already-labeled sfxr/bfxr packs from itch.io / freesound (cleaner supervision).
- Serialize each (category + short text description, parameter string) pair as training examples.
- Validate generated corpora before tokenizer/training with `python -m chiptune_sfx.data.validate`.

### Phase 2 — Tokenizer
- Train a small BPE tokenizer (Hugging Face `tokenizers`) on the parameter-string corpus.
- Keep vocab tight (~1–2k tokens) — the parameter alphabet is far smaller than natural language.

### Phase 3 — Architecture
- Raw PyTorch decoder-only Transformer (nanoGPT-style): current default is n_layer=8,
  n_head=8, n_embd=512, block_size=256 to fit richer prompt text.
- Condition on prompt (category label + optional free-text description) -> generate parameter string.

### Phase 4 — Training
- Local smoke test (CPU/MPS) for a few dozen steps to confirm loss decreases, no NaNs.
- Cloud GPU (Vast.ai/RunPod, RTX 4090 or A10G) for the real run.
- Checkpoint to Hugging Face Hub periodically.

### Phase 5 — Rendering & Demo
- Render generated parameter strings to audio via a jsfxr-compatible synth (JS or Python port). Done —
  `render.py` ports the oscillator/envelope/filter/phaser loop; `python -m chiptune_sfx.render --prompt ...`
  goes straight from text prompt to WAV.
- Gradio UI: type a cue name or short description, get back a playable WAV + the raw params
  (so devs can tweak by hand afterward). Done — `python -m chiptune_sfx` launches the demo.

## Repo layout

```
chiptune_sfx/
  params.py         # sfxr parameter schema + training-string (de)serialization
  data/generate.py  # Phase 1: preset/random params + heuristic labeling -> corpus
  data/presets.py   # jsfxr public-domain preset ports + project-specific category presets
  data/validate.py  # corpus format/category/range validator
  tokenizer.py      # Phase 2: BPE tokenizer training
  model.py          # Phase 3: nanoGPT-style decoder-only Transformer
  train.py          # Phase 4: training loop
  sample.py         # prompt -> generated parameter string
  render.py         # Phase 5: params -> WAV (jsfxr synth port)
  app.py            # Gradio demo UI
  __main__.py       # python -m chiptune_sfx -> launches Gradio
tests/
```

## Getting started

```bash
pip install -e ".[dev,demo]"
pytest

python -m chiptune_sfx.data.generate --n 10000 --out data/corpus.txt
python -m chiptune_sfx.data.validate data/corpus.txt
python -m chiptune_sfx.tokenizer --corpus data/corpus.txt --out data/tokenizer.json
python -m chiptune_sfx.train --steps 8000         # real run: train/val split, early-stops, best-val -> checkpoints/model.pt
python -m chiptune_sfx.sample "jump: a short high-pitched jump sound"
python -m chiptune_sfx.render --prompt "jump: a short high-pitched jump sound" --out out.wav
python -m chiptune_sfx                             # launch Gradio demo UI
```

## Status
Pipeline works end to end, prompt to playable WAV. The synthetic corpus now combines
public-domain jsfxr preset ports, hand-written presets for filename-mined game categories,
and heuristic labels over randomized parameter samples. Training batches are sampled from
whole examples so prompt/parameter pairs do not bleed across line boundaries. Gradio demo
UI is live (`python -m chiptune_sfx`). Not done yet: fresh full training run after the
expanded categories/model defaults.

# Chiptune SFX Maestro

A from-scratch, nanoGPT-style transformer that turns a short text prompt into an 8-bit
game sound effect — jump, hit, coin, explosion, door open/close, footstep, powerup,
laser, UI blip, teleport, magic, fanfare, game over, error, and more.

```
"jump: a short high-pitched jump sound"  ->  WAVE=1 FREQ=0.520 FSLIDE=0.230 ...  ->  jump.wav
```

Instead of generating raw audio, the model outputs a compact **synth parameter string**
(wave shape, base frequency, pitch slide, ADSR envelope, vibrato, arpeggio, duty cycle,
filter cutoffs — the same parameter space sfxr/bfxr/jsfxr use). That string gets rendered
to audio by a built-in jsfxr-compatible synth. Learning a short, structured, highly
repetitive sequence like this is a good fit for a tiny (~11M param) model trained cheaply
on a laptop or a single cloud GPU, rather than a large audio model.

sfxr/bfxr already cover "give me a random 8-bit sound," but hitting a *specific* cue
(jump vs. hit vs. door) still means hand-tuning parameters yourself. A text-prompted
generator that outputs already-tuned params closes that gap.

![Gradio demo UI](docs/screenshot.png)

## Quickstart

Fastest path to hearing a sound. This trains a small toy model in a few minutes —
good for confirming the pipeline works, not for sound quality. See
[Full pipeline](#full-pipeline) below for a real training run.

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,demo]"

.venv/bin/python -m chiptune_sfx.data.generate --n 3000 --out data/corpus.txt
.venv/bin/python -m chiptune_sfx.tokenizer --corpus data/corpus.txt --out data/tokenizer.json --digit-tokenize
.venv/bin/python -m chiptune_sfx.train --steps 1500 --patience 5

.venv/bin/python -m chiptune_sfx.render --prompt "jump: a short high-pitched jump sound" --out out.wav
# or launch the browser demo instead of the line above:
.venv/bin/python -m chiptune_sfx
```

## Full pipeline

The real recipe: a much larger corpus, an optional fold-in of real curated sfxr/bfxr
packs, and a full training run with early stopping.

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,demo]"
.venv/bin/pytest

# 1. Dataset: heuristically-labeled random params + jsfxr/hand-written presets
.venv/bin/python -m chiptune_sfx.data.generate --n 30000 --out data/corpus.txt
.venv/bin/python -m chiptune_sfx.data.validate data/corpus.txt

# 1b. Optional: fold in real labeled sfxr/bfxr packs dropped into data/raw/
.venv/bin/python -m chiptune_sfx.data.curated --out data/curated_corpus.txt
cat data/curated_corpus.txt >> data/corpus.txt
.venv/bin/python -m chiptune_sfx.data.validate data/corpus.txt

# 1c. Optional: rewrite descriptions with an LLM for richer prompt variety
#     (needs `pip install -e ".[enrich]"` + ANTHROPIC_API_KEY)
.venv/bin/python -m chiptune_sfx.data.enrich --corpus data/corpus.txt --out data/corpus.txt

# 2. Tokenizer (BPE, digit-tokenize keeps numeric params consistent across contexts)
.venv/bin/python -m chiptune_sfx.tokenizer --corpus data/corpus.txt --out data/tokenizer.json --digit-tokenize

# 3-4. Train: train/val split, early stopping, best-val checkpoint -> checkpoints/model.pt
.venv/bin/python -m chiptune_sfx.train --steps 15000 --eval-every 300 --patience 10 --ema-decay 0.999

# 5. Generate + render + demo
.venv/bin/python -m chiptune_sfx.sample "jump: a short high-pitched jump sound"
.venv/bin/python -m chiptune_sfx.render --prompt "jump: a short high-pitched jump sound" --out out.wav
.venv/bin/python -m chiptune_sfx
```

`data/`, `checkpoints/`, and `training_runs/` are gitignored — a fresh clone has no
pretrained checkpoint included, so `chiptune_sfx.train` needs to run at least once
before `sample`/`render`/the demo will work.

## How it works

Five phases, glued together by one shared artifact: the training-string format
`<|prompt|> category: description <|params|> WAVE=... <|end|>` (`params.py::make_example`).

| Phase | Module | Does |
|---|---|---|
| 1. Dataset | `data/generate.py`, `data/presets.py`, `data/curated.py`, `data/validate.py` | Mix heuristically-labeled random params, jsfxr preset ports, and (optionally) real curated sfxr/bfxr packs into a validated text corpus |
| 2. Tokenizer | `tokenizer.py` | BPE tokenizer trained directly on the corpus (~1k vocab) |
| 3. Architecture | `model.py` | Raw PyTorch decoder-only transformer, nanoGPT-style (n_layer=8, n_head=8, n_embd=512) |
| 4. Training | `train.py` | Train/val split, EMA of weights, early stopping, per-category loss diagnostics |
| 5. Rendering & demo | `sample.py`, `render.py`, `app.py` | Prompt -> params -> jsfxr-compatible WAV, plus a Gradio browser UI |

## Repo layout

```
chiptune_sfx/
  params.py         # sfxr parameter schema + training-string (de)serialization
  data/generate.py  # heuristic random-param labeling -> corpus
  data/presets.py   # jsfxr public-domain preset ports + project-specific presets
  data/curated.py   # parses real labeled sfxr/bfxr packs from data/raw/
  data/enrich.py    # optional: LLM-rewritten prompt descriptions
  data/validate.py  # corpus format/category/range validator
  tokenizer.py      # BPE tokenizer training
  model.py          # nanoGPT-style decoder-only transformer
  train.py          # training loop
  sample.py         # prompt -> generated parameter string
  render.py         # params -> WAV (jsfxr synth port)
  app.py            # Gradio demo UI
  __main__.py       # python -m chiptune_sfx -> launches Gradio
tests/
```

## Status

Pipeline works end to end, prompt to playable WAV, with a promoted, evaluated
checkpoint (not shipped in this repo — see Quickstart/Full pipeline to train your
own). The corpus combines public-domain jsfxr preset ports, hand-written presets for
categories with no jsfxr equivalent, heuristic labels over randomized parameters, and
an optional fold-in of real curated sfxr/bfxr packs. Training uses an EMA of weights,
per-category eval diagnostics, and early stopping on val loss. Gradio demo UI is live
(`python -m chiptune_sfx`).

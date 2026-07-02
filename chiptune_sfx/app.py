"""Gradio demo UI for Chiptune SFX Maestro.

Loads the model once at startup; text prompt -> playable WAV + raw param string.
"""

from __future__ import annotations

import argparse
import os
import tempfile

import gradio as gr
import numpy as np
import torch
from tokenizers import Tokenizer

from chiptune_sfx.model import GPT
from chiptune_sfx.params import CATEGORIES, SfxrParams
from chiptune_sfx.render import SAMPLE_RATE, render, write_wav
from chiptune_sfx.sample import sample_params

# Canned descriptions for category quick-select buttons.
_CATEGORY_PROMPTS = {
    "jump": "jump: a short high-pitched jump sound",
    "hit": "hit: a sharp impact thud",
    "coin": "coin: a bright coin pickup ding",
    "explosion": "explosion: a deep blast boom",
    "door_open": "door_open: a low creaking door swing",
    "door_close": "door_close: a heavy door slamming shut",
    "footstep": "footstep: a quick foot tap on gravel",
    "powerup": "powerup: a rising energy boost chime",
    "laser": "laser: a pew pew laser shot",
    "ui_blip": "ui_blip: a short menu selection blip",
    "ambient_loop": "ambient_loop: a soft atmospheric drone hum",
    "teleport": "teleport: a swooping warp phase shift",
    "magic": "magic: a sparkling spell cast zap",
    "fanfare": "fanfare: a triumphant victory jingle",
    "game_over": "game_over: a sad defeat melody",
    "error": "error: a harsh denied buzzer beep",
    "synth": "synth: a retro arcade synth stab",
    "tone": "tone: a pure steady sine tone",
    "random": "random: a glitchy surprise chiptune noise",
}

# Wave type labels for display.
_WAVE_NAMES = {0: "square", 1: "sawtooth", 2: "sine", 3: "noise"}


def _load_model(checkpoint: str, tokenizer_path: str, device: str) -> tuple[GPT, Tokenizer]:
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = GPT(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tokenizer = Tokenizer.from_file(tokenizer_path)
    return model, tokenizer


def _format_params(params: SfxrParams) -> str:
    """Human-readable breakdown of the param string."""
    lines = [f"wave: {_WAVE_NAMES.get(params.wave_type, '?')}", ""]
    for field_name, key in [
        ("base_freq", "FREQ"), ("freq_slide", "FSLIDE"), ("env_attack", "ATK"),
        ("env_sustain", "SUS"), ("env_punch", "PUNCH"), ("env_decay", "DEC"),
        ("arp_mod", "ARP"), ("vib_strength", "VIB"), ("lpf_freq", "LPF"),
        ("hpf_freq", "HPF"), ("phaser_offset", "PHASE"), ("repeat_speed", "REPEAT"),
    ]:
        lines.append(f"{key} = {getattr(params, field_name):.3f}")
    return "\n".join(lines)


def build_app(model: GPT, tokenizer: Tokenizer, device: str) -> gr.Blocks:
    """Construct the Gradio Blocks app."""

    def generate(prompt: str, temperature: float) -> tuple:
        """Returns (audio_path, param_string, param_breakdown, duration_info)."""
        if not prompt.strip():
            return None, "", "", "Enter a prompt above"
        params = sample_params(model, tokenizer, prompt.strip(), device, temperature)
        audio = render(params)
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        write_wav(path, audio)
        duration = len(audio) / SAMPLE_RATE
        info = f"{duration:.2f}s  |  {len(audio)} samples  |  {SAMPLE_RATE} Hz"
        return path, params.to_string(), _format_params(params), info

    with gr.Blocks(title="Chiptune SFX Maestro") as demo:
        gr.Markdown("# 🎮 Chiptune SFX Maestro\nType a text prompt, get an 8-bit sound effect.")

        with gr.Row():
            with gr.Column(scale=2):
                prompt = gr.Textbox(
                    label="Prompt",
                    placeholder="jump: a short high-pitched jump sound",
                    lines=2,
                )
                temperature = gr.Slider(
                    minimum=0.1, maximum=2.0, value=0.8, step=0.05,
                    label="Temperature",
                )
                generate_btn = gr.Button("Generate", variant="primary")

                gr.Markdown("### Quick categories")
                with gr.Row():
                    for cat in CATEGORIES[:6]:
                        gr.Button(cat, size="sm").click(
                            lambda c=cat: _CATEGORY_PROMPTS[c], outputs=prompt
                        )
                with gr.Row():
                    for cat in CATEGORIES[6:12]:
                        gr.Button(cat, size="sm").click(
                            lambda c=cat: _CATEGORY_PROMPTS[c], outputs=prompt
                        )
                with gr.Row():
                    for cat in CATEGORIES[12:]:
                        gr.Button(cat, size="sm").click(
                            lambda c=cat: _CATEGORY_PROMPTS[c], outputs=prompt
                        )

            with gr.Column(scale=1):
                audio_out = gr.Audio(label="Output", type="filepath")
                duration_info = gr.Textbox(label="Info", interactive=False)
                param_string = gr.Textbox(label="Raw param string", interactive=False, lines=2)
                param_breakdown = gr.Textbox(label="Key params", interactive=False, lines=14)

        generate_btn.click(
            generate,
            inputs=[prompt, temperature],
            outputs=[audio_out, param_string, param_breakdown, duration_info],
        )
        prompt.submit(
            generate,
            inputs=[prompt, temperature],
            outputs=[audio_out, param_string, param_breakdown, duration_info],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/model.pt")
    parser.add_argument("--tokenizer", default="data/tokenizer.json")
    parser.add_argument("--device", default=None, help="cpu, cuda, or mps (auto-detected if omitted)")
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    if args.device:
        device = args.device
    else:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    print(f"loading model from {args.checkpoint} (device={device})")
    model, tokenizer = _load_model(args.checkpoint, args.tokenizer, device)
    print(f"model loaded: {model.num_params() / 1e6:.1f}M params, vocab={tokenizer.get_vocab_size()}")

    demo = build_app(model, tokenizer, device)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()

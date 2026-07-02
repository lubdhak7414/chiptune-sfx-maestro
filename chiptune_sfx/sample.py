"""Generate parameter strings from a trained checkpoint given a text prompt."""

from __future__ import annotations

import argparse

import torch
from tokenizers import Tokenizer

from chiptune_sfx.model import GPT
from chiptune_sfx.params import SfxrParams


def validate_tokenizer_for_model(model: GPT, tokenizer: Tokenizer) -> None:
    """Fail early when a checkpoint and tokenizer were not trained together."""
    tokenizer_vocab = tokenizer.get_vocab_size()
    model_vocab = model.config.vocab_size
    if tokenizer_vocab != model_vocab:
        raise ValueError(
            "checkpoint/tokenizer vocab mismatch: "
            f"checkpoint expects {model_vocab} tokens, tokenizer has {tokenizer_vocab}. "
            "Regenerate the tokenizer and retrain, or pass the tokenizer saved with this checkpoint."
        )


def sample_params(
    model: GPT, tokenizer: Tokenizer, prompt: str, device: str, temperature: float = 0.8
) -> SfxrParams:
    """prompt is e.g. 'jump: a short high-pitched jump sound'."""
    validate_tokenizer_for_model(model, tokenizer)
    text = f"<|prompt|> {prompt} <|params|>"
    idx = torch.tensor([tokenizer.encode(text).ids], device=device)
    eos = tokenizer.token_to_id("<|end|>")
    # a full 23-field param string is ~116 tokens under the byte-level tokenizer;
    # generate() clips to GPTConfig.block_size anyway, so it's safe to ask for more.
    out = model.generate(idx, max_new_tokens=150, temperature=temperature, eos_token=eos)
    # skip_special_tokens=False: sample_params below locates the <|params|>/<|end|>
    # markers in the decoded text, so they must survive decoding.
    decoded = tokenizer.decode(out[0].tolist(), skip_special_tokens=False)
    param_str = decoded.split("<|params|>")[-1].split("<|end|>")[0]
    return SfxrParams.from_string(param_str).clamped()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", help="e.g. 'jump: a short high-pitched jump sound'")
    parser.add_argument("--checkpoint", default="checkpoints/model.pt")
    parser.add_argument("--tokenizer", default="data/tokenizer.json")
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = GPT(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tokenizer = Tokenizer.from_file(args.tokenizer)
    params = sample_params(model, tokenizer, args.prompt, device, args.temperature)
    print(params.to_string())


if __name__ == "__main__":
    main()

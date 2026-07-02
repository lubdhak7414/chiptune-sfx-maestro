"""Phase 2: train a small BPE tokenizer on the parameter-string corpus."""

from __future__ import annotations

import argparse

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

SPECIAL_TOKENS = ["<|prompt|>", "<|params|>", "<|end|>", "<|pad|>"]


def train_tokenizer(corpus_path: str, vocab_size: int = 1500) -> Tokenizer:
    # ByteLevel (GPT-2 style) round-trips exact spacing losslessly, which the terse
    # KEY=0.000 param format depends on — Whitespace pre-tokenization fragments
    # "FREQ=0.251" into "FREQ", "=", "0", ".", "251" and can't reassemble it on decode.
    tokenizer = Tokenizer(BPE(unk_token=None))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS)
    tokenizer.train([corpus_path], trainer)
    return tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/corpus.txt")
    parser.add_argument("--vocab-size", type=int, default=1500)
    parser.add_argument("--out", default="data/tokenizer.json")
    args = parser.parse_args()

    tokenizer = train_tokenizer(args.corpus, args.vocab_size)
    tokenizer.save(args.out)
    print(f"saved tokenizer ({tokenizer.get_vocab_size()} tokens) to {args.out}")


if __name__ == "__main__":
    main()

"""Phase 2: train a small BPE tokenizer on the parameter-string corpus."""

from __future__ import annotations

import argparse

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Digits, Sequence
from tokenizers.trainers import BpeTrainer

SPECIAL_TOKENS = ["<|prompt|>", "<|params|>", "<|end|>", "<|pad|>"]


def train_tokenizer(
    corpus_path: str, vocab_size: int = 1500, digit_tokenize: bool = False
) -> Tokenizer:
    # ByteLevel (GPT-2 style) round-trips exact spacing losslessly, which the terse
    # KEY=0.000 param format depends on — Whitespace pre-tokenization fragments
    # "FREQ=0.251" into "FREQ", "=", "0", ".", "251" and can't reassemble it on decode.
    #
    # digit_tokenize additionally forces every digit into its own pre-token before BPE
    # ever sees it, so "0.520" is always exactly the same 5 tokens regardless of context
    # — plain ByteLevel BPE lets frequency-driven merges glue digits together
    # inconsistently (a given multi-digit run tokenizes differently depending on what
    # else was common in the training corpus), which forces the model to relearn
    # numeric structure per merge pattern instead of per digit.
    tokenizer = Tokenizer(BPE(unk_token=None))
    if digit_tokenize:
        tokenizer.pre_tokenizer = Sequence(
            [Digits(individual_digits=True), ByteLevel(add_prefix_space=False)]
        )
    else:
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    # seed all 256 bytes: with unk_token=None a byte unseen in the corpus is
    # silently dropped from the user's prompt
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet(),
    )
    tokenizer.train([corpus_path], trainer)
    return tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/corpus.txt")
    parser.add_argument("--vocab-size", type=int, default=1500)
    parser.add_argument("--out", default="data/tokenizer.json")
    parser.add_argument(
        "--digit-tokenize", action="store_true",
        help="force each digit into its own token instead of letting BPE merge them",
    )
    args = parser.parse_args()

    tokenizer = train_tokenizer(args.corpus, args.vocab_size, args.digit_tokenize)
    tokenizer.save(args.out)
    print(f"saved tokenizer ({tokenizer.get_vocab_size()} tokens) to {args.out}")


if __name__ == "__main__":
    main()

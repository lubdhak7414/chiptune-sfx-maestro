"""Phase 4: training loop with a line-level train/val split.

Examples are one-per-line, so the split shuffles whole lines (seeded) and holds out
a fraction for validation — a flat-tensor split would leak, since random blocks
straddle example boundaries. Keeps the checkpoint with the best val loss and can
stop early once val loss stops improving.

TODO(phase-4): checkpoint to Hugging Face Hub, lr schedule.
"""

from __future__ import annotations

import argparse
import math
import random
import time

import torch
from tokenizers import Tokenizer

from chiptune_sfx.model import GPT, GPTConfig


def load_split_corpus(
    corpus_path: str, tokenizer: Tokenizer, val_frac: float, seed: int
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Tokenize the corpus into per-example tensors, split by whole lines."""
    with open(corpus_path) as f:
        lines = [line for line in f if line.strip()]
    random.Random(seed).shuffle(lines)
    n_val = max(1, int(len(lines) * val_frac)) if val_frac > 0 else 0
    val_lines, train_lines = lines[:n_val], lines[n_val:]

    def encode_lines(chunk: list[str]) -> list[torch.Tensor]:
        return [torch.tensor(tokenizer.encode(line).ids, dtype=torch.long) for line in chunk]

    return encode_lines(train_lines), encode_lines(val_lines)


def get_batch(
    data: list[torch.Tensor], block_size: int, batch_size: int, device: str, pad_token: int
) -> tuple[torch.Tensor, torch.Tensor]:
    examples = []
    targets = []
    for _ in range(batch_size):
        example = data[torch.randint(len(data), ()).item()]
        if len(example) > block_size + 1:
            start = torch.randint(len(example) - block_size - 1, ()).item()
            window = example[start : start + block_size + 1]
        else:
            pad_len = block_size + 1 - len(example)
            window = torch.cat(
                [example, torch.full((pad_len,), pad_token, dtype=torch.long)]
            )
        x = window[:-1]
        y = window[1:].clone()
        y[x == pad_token] = -1
        y[y == pad_token] = -1
        examples.append(x)
        targets.append(y)
    x = torch.stack(examples)
    y = torch.stack(targets)
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_val_loss(
    model: GPT,
    data: list[torch.Tensor],
    batch_size: int,
    device: str,
    pad_token: int,
    batches: int = 32,
) -> float:
    model.eval()
    total = 0.0
    for _ in range(batches):
        x, y = get_batch(data, model.config.block_size, batch_size, device, pad_token)
        _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / batches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/corpus.txt")
    parser.add_argument("--tokenizer", default="data/tokenizer.json")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument(
        "--patience", type=int, default=8,
        help="stop after this many evals without val improvement (0 = never)",
    )
    parser.add_argument("--out", default="checkpoints/model.pt")
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()

    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    torch.manual_seed(args.seed)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    pad_token = tokenizer.token_to_id("<|pad|>")
    if pad_token is None:
        raise ValueError("tokenizer is missing required <|pad|> special token")
    config = GPTConfig(vocab_size=tokenizer.get_vocab_size())
    model = GPT(config).to(device)
    print(f"device={device}  params={model.num_params() / 1e6:.1f}M")

    train_data, val_data = load_split_corpus(args.corpus, tokenizer, args.val_frac, args.seed)
    train_tokens = sum(len(example) for example in train_data)
    val_tokens = sum(len(example) for example in val_data)
    print(
        f"train examples={len(train_data)} tokens={train_tokens}  "
        f"val examples={len(val_data)} tokens={val_tokens}"
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)

    def lr_schedule(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * step / max(args.warmup_steps, 1)
        progress = (step - args.warmup_steps) / max(args.steps - args.warmup_steps, 1)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))

    best_val = float("inf")
    evals_since_best = 0
    model.train()
    t0 = time.time()
    for step in range(1, args.steps + 1):
        lr = lr_schedule(step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = get_batch(train_data, config.block_size, args.batch_size, device, pad_token)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % args.log_every == 0:
            print(f"step {step:5d}  train loss {loss.item():.4f}  {time.time() - t0:.0f}s")
        if len(val_data) and (step % args.eval_every == 0 or step == args.steps):
            val_loss = estimate_val_loss(model, val_data, args.batch_size, device, pad_token)
            marker = ""
            if val_loss < best_val:
                best_val = val_loss
                evals_since_best = 0
                torch.save({"config": config, "model": model.state_dict()}, args.out)
                marker = "  (best, saved)"
            else:
                evals_since_best += 1
            print(f"step {step:5d}  val loss {val_loss:.4f}{marker}")
            if args.patience and evals_since_best >= args.patience:
                print(f"early stop: no val improvement in {args.patience} evals")
                break

    if not len(val_data):
        torch.save({"config": config, "model": model.state_dict()}, args.out)
    print(f"best val loss {best_val:.4f}  checkpoint: {args.out}")


if __name__ == "__main__":
    main()

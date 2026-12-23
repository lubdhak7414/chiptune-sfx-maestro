"""Phase 4: training loop with a line-level train/val split.

Examples are one-per-line, so the split shuffles whole lines (seeded) and holds out
a fraction for validation — a flat-tensor split would leak, since random blocks
straddle example boundaries. Keeps the checkpoint with the best val loss and can
stop early once val loss stops improving.

Logs, alongside train/val loss: perplexity, gradient norm (pre-clip, from
clip_grad_norm_'s return value), the scheduled lr, the train/val loss gap (an
overfitting signal), and the worst-3 categories by val loss each eval (val
examples are bucketed by the category parsed out of the prompt, so a category
with too little/curated data shows up as a lagging loss rather than staying
hidden inside the aggregate).

TODO(phase-4): checkpoint to Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import time

import torch
from tokenizers import Tokenizer

from chiptune_sfx.model import GPT, GPTConfig


def parse_category(line: str) -> str:
    """Pull the category label out of a `<|prompt|> category: description ...` line."""
    after_prompt = line.split("<|prompt|>", 1)[1]
    return after_prompt.split(":", 1)[0].strip()


Example = tuple[torch.Tensor, int]  # (token ids, index of the <|params|> token)


def load_split_corpus(
    corpus_path: str, tokenizer: Tokenizer, val_frac: float, seed: int
) -> tuple[list[Example], list[Example], list[str]]:
    """Tokenize the corpus into per-example tensors, split by whole lines."""
    with open(corpus_path) as f:
        lines = [line for line in f if line.strip()]
    random.Random(seed).shuffle(lines)
    n_val = max(1, int(len(lines) * val_frac)) if val_frac > 0 else 0
    val_lines, train_lines = lines[:n_val], lines[n_val:]

    params_token = tokenizer.token_to_id("<|params|>")
    if params_token is None:
        raise ValueError("tokenizer is missing required <|params|> special token")

    def encode_lines(chunk: list[str]) -> list[Example]:
        examples = []
        for line in chunk:
            ids = tokenizer.encode(line).ids
            params_idx = ids.index(params_token) if params_token in ids else len(ids)
            examples.append((torch.tensor(ids, dtype=torch.long), params_idx))
        return examples

    val_categories = [parse_category(line) for line in val_lines]
    return encode_lines(train_lines), encode_lines(val_lines), val_categories


def group_by_category(
    data: list[Example], categories: list[str]
) -> dict[str, list[Example]]:
    """Bucket validation examples by category, for per-category loss breakdowns."""
    groups: dict[str, list[Example]] = {}
    for example, category in zip(data, categories):
        groups.setdefault(category, []).append(example)
    return groups


def get_batch(
    data: list[Example],
    block_size: int,
    batch_size: int,
    device: str,
    pad_token: int,
    mask_prompt: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """mask_prompt additionally blanks targets up to the <|params|> tag, so loss (and
    the gradient it produces) only scores the generated params, not the echoed prompt."""
    examples = []
    targets = []
    for _ in range(batch_size):
        tensor, params_idx = data[torch.randint(len(data), ()).item()]
        if len(tensor) > block_size + 1:
            start = torch.randint(len(tensor) - block_size - 1, ()).item()
            window = tensor[start : start + block_size + 1]
            local_params_idx = max(0, params_idx - start)
        else:
            pad_len = block_size + 1 - len(tensor)
            window = torch.cat(
                [tensor, torch.full((pad_len,), pad_token, dtype=torch.long)]
            )
            local_params_idx = params_idx
        x = window[:-1]
        y = window[1:].clone()
        y[x == pad_token] = -1
        y[y == pad_token] = -1
        if mask_prompt:
            y[:local_params_idx] = -1
        examples.append(x)
        targets.append(y)
    x = torch.stack(examples)
    y = torch.stack(targets)
    return x.to(device), y.to(device)


class EMA:
    """Exponential moving average of model weights, evaluated/checkpointed instead
    of the raw training weights — usually a bit more robust at the same train loss."""

    def __init__(self, model: GPT, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def update(self, model: GPT) -> None:
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)


@torch.no_grad()
def estimate_val_loss(
    model: GPT,
    data: list[Example],
    batch_size: int,
    device: str,
    pad_token: int,
    batches: int = 32,
    mask_prompt: bool = False,
) -> float:
    model.eval()
    total = 0.0
    for _ in range(batches):
        x, y = get_batch(data, model.config.block_size, batch_size, device, pad_token, mask_prompt)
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
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument(
        "--ema-decay", type=float, default=0.0,
        help="exponential moving average decay for eval/checkpointing (0 = disabled)",
    )
    parser.add_argument(
        "--mask-prompt-loss", action="store_true",
        help="zero the loss on prompt tokens, training only on the params completion",
    )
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
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.manual_seed(args.seed)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    pad_token = tokenizer.token_to_id("<|pad|>")
    if pad_token is None:
        raise ValueError("tokenizer is missing required <|pad|> special token")
    config = GPTConfig(vocab_size=tokenizer.get_vocab_size())
    model = GPT(config).to(device)
    print(f"device={device}  params={model.num_params() / 1e6:.1f}M")

    train_data, val_data, val_categories = load_split_corpus(
        args.corpus, tokenizer, args.val_frac, args.seed
    )
    val_groups = group_by_category(val_data, val_categories)
    train_tokens = sum(len(tensor) for tensor, _ in train_data)
    val_tokens = sum(len(tensor) for tensor, _ in val_data)
    print(
        f"train examples={len(train_data)} tokens={train_tokens}  "
        f"val examples={len(val_data)} tokens={val_tokens}"
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ema = EMA(model, args.ema_decay) if args.ema_decay > 0 else None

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
        x, y = get_batch(
            train_data, config.block_size, args.batch_size, device, pad_token,
            args.mask_prompt_loss,
        )
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        optimizer.step()
        if ema is not None:
            ema.update(model)
        if step % args.log_every == 0:
            train_loss = loss.item()
            print(
                f"step {step:5d}  train loss {train_loss:.4f}  ppl {math.exp(train_loss):.2f}  "
                f"grad_norm {grad_norm:.3f}  lr {lr:.2e}  {time.time() - t0:.0f}s"
            )
        if len(val_data) and (step % args.eval_every == 0 or step == args.steps):
            if ema is not None:
                train_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema.shadow)
            val_loss = estimate_val_loss(
                model, val_data, args.batch_size, device, pad_token,
                mask_prompt=args.mask_prompt_loss,
            )
            marker = ""
            if val_loss < best_val:
                best_val = val_loss
                evals_since_best = 0
                torch.save({"config": config, "model": model.state_dict()}, args.out)
                marker = "  (best, saved)"
            else:
                evals_since_best += 1
            gap = val_loss - loss.item()
            print(
                f"step {step:5d}  val loss {val_loss:.4f}  ppl {math.exp(val_loss):.2f}  "
                f"gap {gap:+.4f}{marker}"
            )
            if val_groups:
                cat_losses = {
                    category: estimate_val_loss(
                        model, examples, min(args.batch_size, 16), device, pad_token,
                        batches=4, mask_prompt=args.mask_prompt_loss,
                    )
                    for category, examples in val_groups.items()
                }
                worst = sorted(cat_losses.items(), key=lambda kv: kv[1], reverse=True)[:3]
                worst_str = "  ".join(f"{category}={cat_loss:.2f}" for category, cat_loss in worst)
                print(f"           worst categories: {worst_str}")
            if ema is not None:
                model.load_state_dict(train_weights)
            if args.patience and evals_since_best >= args.patience:
                print(f"early stop: no val improvement in {args.patience} evals")
                break

    if not len(val_data):
        final_state = ema.shadow if ema is not None else model.state_dict()
        torch.save({"config": config, "model": final_state}, args.out)
    print(f"best val loss {best_val:.4f}  checkpoint: {args.out}")


if __name__ == "__main__":
    main()

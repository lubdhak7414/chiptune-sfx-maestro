"""Optional Phase-1 step: rewrite corpus prompt descriptions with an LLM.

Takes a corpus of make_example lines and asks Claude to write a vivid, varied
description for each (category, params) pair — richer conditioning text than the
rule-based describe() templates. Uses the Message Batches API (50% of standard
pricing, fine for an offline corpus job) and structured outputs so responses
parse deterministically. Lines whose batch request fails keep their original
description, so the output corpus always has the same number of lines.

Needs the `enrich` extra (pip install -e ".[enrich]") and Anthropic API
credentials (ANTHROPIC_API_KEY, or an `ant auth login` profile).

    .venv/bin/python -m chiptune_sfx.data.enrich --corpus data/corpus.txt --out data/corpus_rich.txt
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time

from chiptune_sfx.params import SfxrParams, make_example

_LINE_RE = re.compile(r"^<\|prompt\|> (\w+): (.*?) <\|params\|> (.*?) <\|end\|>$")

_CHUNK = 20  # examples rewritten per batch request

_SYSTEM = """You write prompt text for a text-to-sound-effect model trained on 8-bit \
game audio (sfxr synth). For each numbered item you get a category, the current short \
description, and the synth parameter string (WAVE 0=square 1=saw 2=sine 3=noise; FSLIDE \
is pitch slide, ARP arpeggio, VIB vibrato, PHASE phaser, REPEAT stutter, PUNCH attack \
pop, ATK/SUS/DEC envelope, LPF/HPF filters). Write one new description per item: 8-20 \
words, concrete and acoustic, mentioning what is actually audible in the params (slide \
direction, arpeggio, wave character, length). Vary sentence shape across items; \
occasionally use retro flavor like "NES style" or "Game Boy chiptune". Plain lowercase \
text, no quotes."""

_SCHEMA = {
    "type": "object",
    "properties": {
        "descriptions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["descriptions"],
    "additionalProperties": False,
}


def parse_corpus(path: str) -> list[tuple[str, str, str]]:
    """Read (category, description, param string) tuples from a corpus file."""
    examples = []
    with open(path) as f:
        for line in f:
            m = _LINE_RE.match(line.strip())
            if m:
                examples.append((m.group(1), m.group(2), m.group(3)))
    return examples


def _chunk_prompt(chunk: list[tuple[str, str, str]]) -> str:
    items = "\n".join(
        f"{i + 1}. category={cat} | current=\"{desc}\" | {params}"
        for i, (cat, desc, params) in enumerate(chunk)
    )
    return (
        f"Rewrite the description for each of these {len(chunk)} sound effects. "
        f"Return exactly {len(chunk)} descriptions, in order.\n\n{items}"
    )


def enrich_anthropic(
    examples: list[tuple[str, str, str]], model: str, batch_id: str | None = None
) -> list[str]:
    """Return one description per example, LLM-written by Anthropic batch requests."""
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    client = anthropic.Anthropic()
    chunks = [examples[i : i + _CHUNK] for i in range(0, len(examples), _CHUNK)]
    requests = [
        Request(
            custom_id=f"chunk-{i}",
            params=MessageCreateParamsNonStreaming(
                model=model,
                max_tokens=4096,
                system=_SYSTEM,
                output_config={"format": {"type": "json_schema", "schema": _SCHEMA}},
                messages=[{"role": "user", "content": _chunk_prompt(chunk)}],
            ),
        )
        for i, chunk in enumerate(chunks)
    ]

    if batch_id:
        batch = client.messages.batches.retrieve(batch_id)
        print(f"resuming batch {batch.id}")
    else:
        batch = client.messages.batches.create(requests=requests)
        print(f"batch {batch.id}: {len(requests)} requests for {len(examples)} examples")
    while True:
        batch = client.messages.batches.retrieve(batch.id)
        if batch.processing_status == "ended":
            break
        print(f"  {batch.processing_status}: {batch.request_counts.processing} processing")
        time.sleep(30)

    # default to the original description; overwrite where the LLM answered cleanly
    descriptions = [desc for _, desc, _ in examples]
    for result in client.messages.batches.results(batch.id):
        if result.result.type != "succeeded":
            print(f"  {result.custom_id}: {result.result.type}, keeping originals")
            continue
        index = int(result.custom_id.split("-")[1])
        try:
            text = next(b.text for b in result.result.message.content if b.type == "text")
            rewritten = json.loads(text)["descriptions"]
        except (StopIteration, ValueError, KeyError, TypeError):
            print(f"  {result.custom_id}: unreadable reply, keeping originals")
            continue
        chunk = chunks[index]
        if len(rewritten) != len(chunk):
            print(f"  {result.custom_id}: got {len(rewritten)}/{len(chunk)}, keeping originals")
            continue
        for offset, new_desc in enumerate(rewritten):
            descriptions[index * _CHUNK + offset] = " ".join(new_desc.split())
    return descriptions


def enrich(
    examples: list[tuple[str, str, str]], model: str, provider: str, batch_id: str | None = None
) -> list[str]:
    """Return one description per example using the selected enrichment provider."""
    if provider == "anthropic":
        return enrich_anthropic(examples, model, batch_id)
    if provider == "none":
        return [desc for _, desc, _ in examples]
    raise ValueError(f"unsupported provider {provider!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/corpus.txt")
    parser.add_argument("--out", default="data/corpus_rich.txt")
    parser.add_argument("--model", default="claude-opus-4-8")
    parser.add_argument(
        "--provider",
        choices=["anthropic", "none"],
        default="anthropic",
        help="LLM provider; use 'none' to parse/rewrite without changing descriptions",
    )
    parser.add_argument("--limit", type=int, default=0, help="only enrich the first N lines")
    parser.add_argument(
        "--batch-id",
        help="collect an already submitted batch instead of paying for a new one "
        "(use the same --corpus and --limit as the run that submitted it)",
    )
    args = parser.parse_args()

    if args.provider == "anthropic":
        try:
            import anthropic  # noqa: F401
        except ImportError:
            sys.exit('anthropic package missing — install with: pip install -e ".[enrich]"')

    examples = parse_corpus(args.corpus)
    if not examples:
        sys.exit(f"no parseable examples in {args.corpus}")
    selected = examples[: args.limit] if args.limit else examples
    descriptions = enrich(selected, args.model, args.provider, args.batch_id)
    # lines past --limit keep their description, so an in-place run loses nothing
    descriptions += [desc for _, desc, _ in examples[len(selected):]]
    with open(args.out, "w") as f:
        for (category, _, params), desc in zip(examples, descriptions):
            f.write(make_example(category, desc, SfxrParams.from_string(params)) + "\n")
    print(f"wrote {len(examples)} examples ({len(selected)} enriched) to {args.out}")


if __name__ == "__main__":
    main()

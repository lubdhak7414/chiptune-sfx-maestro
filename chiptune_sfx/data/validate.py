"""Validate generated corpus files before tokenizer/training steps."""

from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import fields

from chiptune_sfx.params import CATEGORIES, SfxrParams, normalize_category

LINE_RE = re.compile(r"^<\|prompt\|> ([\w-]+): (.*?) <\|params\|> (.*?) <\|end\|>$")


def validate_line(line: str, line_no: int) -> list[str]:
    errors = []
    m = LINE_RE.match(line.strip())
    if not m:
        return [f"{line_no}: does not match corpus format"]

    raw_category, description, param_text = m.groups()
    category = normalize_category(raw_category)
    if category not in CATEGORIES:
        errors.append(f"{line_no}: unknown category {raw_category!r}")
    if not description.strip():
        errors.append(f"{line_no}: empty description")

    params = SfxrParams.from_string(param_text)
    serialized_keys = {token.partition("=")[0] for token in param_text.split() if "=" in token}
    expected_keys = {token.partition("=")[0] for token in SfxrParams().to_string().split()}
    missing = sorted(expected_keys - serialized_keys)
    if missing:
        errors.append(f"{line_no}: missing param keys {', '.join(missing)}")

    clamped = params.clamped()
    for f in fields(params):
        value = getattr(params, f.name)
        if isinstance(value, float) and not math.isfinite(value):
            errors.append(f"{line_no}: non-finite {f.name}={value}")
        if getattr(clamped, f.name) != value:
            errors.append(f"{line_no}: out-of-range {f.name}={value}")
    if params.to_string() != SfxrParams.from_string(params.to_string()).to_string():
        errors.append(f"{line_no}: param string does not round-trip")
    return errors


def validate_corpus(path: str) -> list[str]:
    errors = []
    with open(path) as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                errors.extend(validate_line(line, line_no))
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", nargs="?", default="data/corpus.txt")
    parser.add_argument("--max-errors", type=int, default=20)
    args = parser.parse_args()

    errors = validate_corpus(args.corpus)
    for error in errors[: args.max_errors]:
        print(error)
    if len(errors) > args.max_errors:
        print(f"... {len(errors) - args.max_errors} more errors")
    if errors:
        sys.exit(f"{len(errors)} validation errors in {args.corpus}")
    print(f"{args.corpus}: valid")


if __name__ == "__main__":
    main()

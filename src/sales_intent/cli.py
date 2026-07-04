"""Tiny CLI: echo '<message>' | python -m sales_intent.cli  (or pass as argv)."""

from __future__ import annotations

import json
import sys

from .engine import IntentEngine, OllamaProvider


def main() -> None:
    text = " ".join(sys.argv[1:]) or sys.stdin.read()
    if not text.strip():
        print("usage: python -m sales_intent.cli 'پیام مشتری'", file=sys.stderr)
        raise SystemExit(2)
    result = IntentEngine(OllamaProvider()).analyze(text)
    print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

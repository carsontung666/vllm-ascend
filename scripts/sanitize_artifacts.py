#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rewrite host-identifying values in archived artifacts before publication.

Replaces private IPv4 addresses, the container hostname and absolute home
paths with stable placeholders, so the evidence stays re-checkable while the
machine it ran on stays private. Writes to a new tree; the original archive is
left untouched.
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

PRIVATE_IPV4 = re.compile(
    r"\b(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})\b"
)
TEXT_SUFFIXES = {".json", ".txt", ".log", ".md", ".yaml", ".yml", ".py", ".sh", ".patch"}


def scrub(text: str, extra: list[tuple[str, str]]) -> tuple[str, int]:
    count = 0
    text, n = PRIVATE_IPV4.subn("<host-ip>", text)
    count += n
    for needle, replacement in extra:
        if needle and needle in text:
            count += text.count(needle)
            text = text.replace(needle, replacement)
    return text, count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--replace", action="append", default=[], metavar="NEEDLE=PLACEHOLDER")
    args = parser.parse_args()

    extra = []
    for item in args.replace:
        needle, _, replacement = item.partition("=")
        extra.append((needle, replacement or "<redacted>"))

    src = Path(args.src)
    dst = Path(args.dst)
    if dst.exists():
        print(f"refusing to overwrite {dst}", file=sys.stderr)
        return 1
    shutil.copytree(src, dst)

    changed = 0
    for path in sorted(dst.rglob("*")):
        if not path.is_file() or path.suffix not in TEXT_SUFFIXES:
            continue
        try:
            original = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        scrubbed, count = scrub(original, extra)
        if count:
            path.write_text(scrubbed, encoding="utf-8")
            changed += 1
            print(f"{path.relative_to(dst)}: {count} replacement(s)")
    print(f"sanitised {changed} file(s) into {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

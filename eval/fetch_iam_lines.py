"""Download a fixed, reproducible subset of IAM test lines for evaluation.

The IAM Handwriting Database is free for non-commercial research. Its terms forbid redistribution, so
this script fetches lines at evaluation time into eval/data/iam_lines/ (gitignored) and nothing from
it is ever committed. Source: the Teklia/IAM-line mirror on Hugging Face (test split, 2,915 lines).

Usage:  uv run python eval/fetch_iam_lines.py --n 100
The subset is every k-th line of the test split (k = 2915 // n), so the same --n always gives the
same lines and results stay comparable between runs and machines.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

try:  # use the OS trust store (corporate proxies, uv-managed Pythons without system certs)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

API = "https://datasets-server.huggingface.co/rows"
DATASET = "Teklia/IAM-line"
TEST_SIZE = 2915
OUT = Path(__file__).resolve().parent / "data" / "iam_lines"


def _get(url: str) -> bytes:
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:  # 429: the datasets server rate-limits; wait and retry
            if attempt == 5 or e.code not in (429, 500, 502, 503):
                raise
            time.sleep(int(e.headers.get("Retry-After") or 5 * 2 ** attempt))
        except urllib.error.URLError:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def _detokenize_quotes(text: str, q: str) -> str:
    """Attach spaced quote tokens (`"` or `'`) to the word they open or close without disturbing
    intra-word apostrophes ("don't") or attached possessives ("Peasants'")."""
    other_q = "'" if q == '"' else '"'
    pattern = re.compile(rf"(?:(?<=^)|(?<=[\s(\[{other_q}])){re.escape(q)}(?=$|[\s.,;:?!)\]{other_q}])")
    matches = [m.start() for m in pattern.finditer(text)]
    if not matches:
        return text

    actions: list[tuple[int, str]] = []  # (index, "open" | "close")
    opened = False
    saw_close = False
    for k, pos in enumerate(matches):
        before = text[:pos].rstrip(" ")
        prev_char = before[-1] if before else ""
        after = text[pos + 1:].lstrip(" ")
        next_char = after[0] if after else ""
        has_more = k + 1 < len(matches)

        if opened:
            actions.append((pos, "close"))
            opened = False
            saw_close = True
        elif not next_char or next_char in ".,;:?!)]":
            actions.append((pos, "close"))
            saw_close = True
        elif has_more and after.startswith(q) and prev_char in ".?!":
            actions.append((pos, "close"))
            saw_close = True
        elif prev_char in ".?!" and not has_more and not saw_close:
            actions.append((pos, "close"))
            saw_close = True
        elif prev_char == "," and next_char.islower():
            actions.append((pos, "close"))
            saw_close = True
        elif (
            q == "'"
            and prev_char in ("s", "S")
            and len(before) >= 2
            and before[-2].isalpha()
            and (len(matches) - k) % 2 == 1
        ):
            actions.append((pos, "close"))
            saw_close = True
        else:
            actions.append((pos, "open"))
            opened = True

    chars = list(text)
    for pos, action in reversed(actions):
        if action == "open":
            if pos + 1 < len(chars) and chars[pos + 1] == " ":
                del chars[pos + 1]
        else:
            if pos > 0 and chars[pos - 1] == " ":
                del chars[pos - 1]
    return "".join(chars)


def detokenize(text: str) -> str:
    """IAM transcriptions separate punctuation by spaces ("affairs . The"); join it back the way it
    was written on the page ("affairs. The"), so raw CER doesn't punish engines for correct spacing."""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r" ([.,;:?!)])", r"\1", text)
    text = re.sub(r"\( ", "(", text)
    text = re.sub(r" ' (s|t|d|ll|re|ve|m)\b", r"'\1", text)   # "don ' t" -> "don't"
    text = re.sub(r" (n't|'s|'d|'ll|'re|'ve|'m)\b", r"\1", text, flags=re.IGNORECASE)
    text = _detokenize_quotes(text, '"')
    text = _detokenize_quotes(text, "'")
    return re.sub(r"\s+", " ", text).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="number of test lines (default 100)")
    args = ap.parse_args()
    stride = max(1, TEST_SIZE // args.n)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i in range(args.n):
        offset = i * stride
        name = f"iam_test_{offset:04d}"
        manifest.append({"id": name, "offset": offset})
        if (OUT / f"{name}.jpg").exists() and (OUT / f"{name}.txt").exists():
            continue
        q = urllib.parse.urlencode({"dataset": DATASET, "config": "default", "split": "test",
                                    "offset": offset, "length": 1})
        row = json.loads(_get(f"{API}?{q}"))["rows"][0]["row"]
        (OUT / f"{name}.jpg").write_bytes(_get(row["image"]["src"]))
        (OUT / f"{name}.txt").write_text(detokenize(row["text"]) + "\n", encoding="utf-8")
        time.sleep(0.5)
        print(f"\r{i + 1}/{args.n}", end="", file=sys.stderr)
    (OUT / "manifest.json").write_text(json.dumps({"dataset": DATASET, "split": "test", "stride": stride,
                                                   "lines": manifest}, indent=1), encoding="utf-8")
    print(f"\nwrote {args.n} lines to {OUT}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

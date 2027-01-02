"""Join reader profiles with saved evaluation output and mark dominated rows (spec 023).

    uv --directory backend run python ../eval/pareto_report.py profile.json --eval ../eval/cache/reader/*.json

Prints a Markdown table. It writes no file and types no number: time and size come from
eval/profile_reader.py, CER from eval/score_reader.py.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

# score_reader's set name -> (dataset, split)
SETS = {
    "iam_test": ("IAM", "test"),
    "iam_subset": ("IAM", "test subset"),
    "iam_val_a": ("IAM", "validation A"),
    "iam_val_b": ("IAM", "validation B"),
    "hard_ascii": ("hard ASCII", "test"),
    "hard_ascii_val": ("hard ASCII", "validation"),
}
NOT_MEASURED = "not measured"
CER_FIELDS = ("cer_dataset", "cer_split", "cer_decoder", "cer_view")
RUN_FIELDS = ("run_id", "width", "threads", "cpu", "ort_version")
KEYS = ("cer", "ms", "mib")


def attach_cer(rows: Sequence[dict], eval_files: Sequence[Path], *, set_name: str, decoder: str = "greedy",
               view: str = "joined") -> list[dict]:
    """Copies of ``rows`` whose CER is the one saved for exactly that model file, or None."""
    dataset, split = SETS[set_name]
    found: dict[str, dict] = {}
    for path in map(Path, eval_files):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("set") != set_name:
            continue
        entry = {"cer": float(data[decoder][view]["cer"]), "cer_dataset": dataset, "cer_split": split,
                 "cer_decoder": decoder, "cer_view": view, "cer_lines": data["lines"], "cer_source": path.name}
        before = found.setdefault(data["model_sha256"], entry)
        if (before["cer"], before["cer_lines"]) != (entry["cer"], entry["cer_lines"]):
            raise ValueError(f"{before['cer_source']} and {path.name} disagree about one model on {set_name}")
    out = []
    for row in rows:
        clean = {k: v for k, v in row.items() if k != "cer" and not k.startswith("cer_")}
        # the hash is of the model file alone, so it does not identify weights stored beside it
        identified = row.get("external_data") is False and not row.get("random_weights")
        match = found.get(row.get("sha256")) if identified else None
        out.append({**clean, **(match or {"cer": None})})
    return out


def pareto(rows: list[dict], keys: Sequence[str] = ("cer", "ms", "mib")) -> list[dict]:
    """Copies of ``rows`` with ``dominated`` (None if a key was not measured) and ``dominated_by``."""
    if not keys or set(keys) - set(KEYS):
        raise ValueError(f"keys must be from {', '.join(KEYS)}, got {', '.join(keys) or 'none'}")
    fields = RUN_FIELDS + (CER_FIELDS if "cer" in keys else ())

    def group(row: dict) -> tuple:
        return tuple(row.get(f) for f in fields)

    needed = ["run_id", *keys, *(("ms_p10", "ms_p90") if "ms" in keys else ())]

    def measured(row: dict) -> bool:
        return all(row.get(k) is not None for k in needed)

    def less(a: dict, b: dict, key: str) -> bool:
        # a time is lower only if the two p10-p90 ranges do not overlap; otherwise it is a tie
        return a["ms_p90"] < b["ms_p10"] if key == "ms" else a[key] < b[key]

    def beats(a: dict, b: dict) -> bool:
        return not any(less(b, a, k) for k in keys) and any(less(a, b, k) for k in keys)

    out = []
    for row in rows:
        if not measured(row):
            out.append({**row, "dominated": None, "dominated_by": []})
            continue
        by = [o["model"] for o in rows if group(o) == group(row) and measured(o) and beats(o, row)]
        out.append({**row, "dominated": bool(by), "dominated_by": by})
    return out


def render(rows: Sequence[dict], keys: Sequence[str] = KEYS) -> str:
    lines = ["| model | width | ms (median) | ms (p10-p90) | MiB | CER | CER from | dominated |",
             "|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["width"], r["ms"])):
        marks = [m for m, on in (("random weights", r.get("random_weights")),
                                 ("external weights", r.get("external_data"))) if on]
        name = f"{r['model']} ({', '.join(marks)})" if marks else r["model"]
        cer = NOT_MEASURED if r.get("cer") is None else f"{100 * r['cer']:.2f}%"
        source = "" if r.get("cer") is None else (
            f"{r['cer_dataset']} {r['cer_split']}, {r['cer_lines']} lines, {r['cer_decoder']}, {r['cer_view']}")
        verdict = {None: "not comparable", False: "no", True: "by " + ", ".join(r.get("dominated_by", []))}
        lines.append(f"| {name} | {r['width']} | {r['ms']} | {r.get('ms_p10')}-{r.get('ms_p90')} | {r['mib']} | "
                     f"{cer} | {source} | {verdict[r.get('dominated')]} |")
    runs = sorted({f"{r.get('cpu')}, ONNX Runtime {r.get('ort_version')}, threads {r.get('threads') or 'default'}"
                   for r in rows})
    lines += ["", f"Timed on: {'; '.join(runs) or 'nothing'}.",
              "ms is model inference on noise input only, without preprocessing or decoding.",
              f"Dominance was decided by: {', '.join(keys)}. Only rows of one run, width and machine are compared; "
              "ms counts as different only when the p10-p90 ranges do not overlap."]
    if any(r.get("external_data") for r in rows):
        lines.append("A model with external weights gets no CER: its file hash does not identify the weights.")
    if any(r.get("random_weights") for r in rows):
        lines.append("Timings of random weights say nothing about accuracy.")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("profiles", type=Path, nargs="+")
    ap.add_argument("--eval", type=Path, nargs="*", default=[], dest="eval_files")
    ap.add_argument("--set", choices=sorted(SETS), default="iam_val_b", dest="set_name")
    ap.add_argument("--decoder", choices=("greedy", "beam"), default="greedy")
    ap.add_argument("--view", choices=("joined", "spaced"), default="joined")
    ap.add_argument("--keys", default="cer,ms,mib")
    args = ap.parse_args()

    keys = tuple(k for k in args.keys.split(",") if k)
    if not keys or set(keys) - set(KEYS):
        ap.error(f"--keys must be from {','.join(KEYS)}")
    rows = [row for path in args.profiles for row in json.loads(path.read_text(encoding="utf-8"))]
    rows = attach_cer(rows, args.eval_files, set_name=args.set_name, decoder=args.decoder, view=args.view)
    print(render(pareto(rows, keys=keys), keys=keys))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

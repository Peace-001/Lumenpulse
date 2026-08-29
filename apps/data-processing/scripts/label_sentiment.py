#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sentiment Labelling CLI — Issue #1241
======================================
Allows submitting, correcting, listing, and seeding ground-truth labels
used by the sentiment evaluation pipeline.

Usage examples
--------------
  # Add a new label
  python scripts/label_sentiment.py add \
      --text "Bitcoin surges to all-time high" \
      --label positive \
      --labeller alice \
      --split eval

  # Correct an existing label (by id or by text)
  python scripts/label_sentiment.py update \
      --id 5 --label negative --labeller bob

  python scripts/label_sentiment.py update \
      --text "Bitcoin surges to all-time high" \
      --label neutral --labeller bob

  # List labels (optionally filter by split)
  python scripts/label_sentiment.py list
  python scripts/label_sentiment.py list --split eval

  # Delete a label
  python scripts/label_sentiment.py delete --id 3

  # Load seed file
  python scripts/label_sentiment.py seed \
      --file data/sentiment_seed_labels.json

  # Export a split to JSON
  python scripts/label_sentiment.py export --split eval --out /tmp/eval.json

  # Show store statistics
  python scripts/label_sentiment.py stats
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Make sure `src` is importable when running from the project root or the
# data-processing directory.
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _candidate in (_ROOT / "src", _ROOT):
    sys.path.insert(0, str(_candidate))

from src.ml.labels import LabelStore  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_store() -> LabelStore:
    db_url = os.getenv("SENTIMENT_LABELS_DB_URL")  # e.g. postgresql://...
    if db_url:
        return LabelStore(db_url)
    # Fall back to SQLite path (may also be overridden via SENTIMENT_LABELS_DB)
    return LabelStore()


def _print_rows(rows, *, verbose: bool = False) -> None:
    if not rows:
        print("(no labels found)")
        return
    header = f"{'id':>5}  {'split':6}  {'label':9}  {'labeller':20}  text"
    print(header)
    print("-" * len(header))
    for r in rows:
        text_preview = r.text[:60] + ("…" if len(r.text) > 60 else "")
        print(f"{r.id:>5}  {r.split:6}  {r.label:9}  {r.labeller:20}  {text_preview}")
        if verbose:
            print(f"       created={r.created_at}  updated={r.updated_at}")


# ---------------------------------------------------------------------------
# Sub-command handlers
# ---------------------------------------------------------------------------

def cmd_add(args) -> None:
    store = _get_store()
    try:
        row = store.add(
            args.text,
            args.label,
            labeller=args.labeller,
            split=args.split,
        )
        print(f"Added label id={row.id}  split={row.split}  label={row.label}")
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


def cmd_update(args) -> None:
    store = _get_store()
    key = args.id if args.id is not None else args.text
    if key is None:
        print("Error: provide --id or --text", file=sys.stderr)
        sys.exit(1)
    try:
        row = store.update(key, args.label, labeller=args.labeller)
        print(f"Updated label id={row.id}  split={row.split}  label={row.label}")
    except (KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


def cmd_delete(args) -> None:
    store = _get_store()
    key = args.id if args.id is not None else args.text
    if key is None:
        print("Error: provide --id or --text", file=sys.stderr)
        sys.exit(1)
    deleted = store.delete(key)
    if deleted:
        print(f"Deleted label for {key!r}")
    else:
        print(f"No label found for {key!r}", file=sys.stderr)
        sys.exit(1)


def cmd_list(args) -> None:
    store = _get_store()
    if args.split:
        rows = store.get_split(args.split)
    else:
        rows = store.get_all()
    _print_rows(rows, verbose=args.verbose)


def cmd_seed(args) -> None:
    store = _get_store()
    path = Path(args.file)
    if not path.exists():
        print(f"Error: seed file not found: {path}", file=sys.stderr)
        sys.exit(1)
    counts = store.load_seed_file(path, labeller=args.labeller)
    print(
        f"Seed load complete — added={counts['added']}  "
        f"skipped={counts['skipped']}  errors={counts['errors']}"
    )


def cmd_export(args) -> None:
    store = _get_store()
    data = store.export_split(args.split)
    out = Path(args.out) if args.out else None
    payload = json.dumps(data, indent=2, ensure_ascii=False)
    if out:
        out.write_text(payload, encoding="utf-8")
        print(f"Exported {len(data)} labels to {out}")
    else:
        print(payload)


def cmd_stats(args) -> None:
    store = _get_store()
    s = store.stats()
    print(f"Total labels : {s.get('total', 0)}")
    print(f"  train      : {s.get('train', 0)}")
    print(f"  eval       : {s.get('eval', 0)}")
    print()
    for key, val in sorted(s.items()):
        if key not in ("total", "train", "eval"):
            print(f"  {key:30s}: {val}")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="label_sentiment",
        description="Manage ground-truth sentiment labels for LumenPulse evaluation.",
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    sub.required = True

    # --- add ---
    p_add = sub.add_parser("add", help="Add a new labelled example")
    p_add.add_argument("--text", required=True, help="Text to label")
    p_add.add_argument(
        "--label",
        required=True,
        choices=["positive", "negative", "neutral"],
        help="Sentiment label",
    )
    p_add.add_argument("--labeller", default="cli", help="Labeller identifier")
    p_add.add_argument(
        "--split",
        default="train",
        choices=["train", "eval"],
        help="Dataset split (default: train)",
    )
    p_add.set_defaults(func=cmd_add)

    # --- update ---
    p_upd = sub.add_parser("update", help="Correct an existing label")
    grp = p_upd.add_mutually_exclusive_group(required=True)
    grp.add_argument("--id", type=int, help="Label id")
    grp.add_argument("--text", help="Original text")
    p_upd.add_argument(
        "--label",
        required=True,
        choices=["positive", "negative", "neutral"],
        help="New label",
    )
    p_upd.add_argument("--labeller", default=None, help="Labeller identifier")
    p_upd.set_defaults(func=cmd_update)

    # --- delete ---
    p_del = sub.add_parser("delete", help="Remove a label")
    grp2 = p_del.add_mutually_exclusive_group(required=True)
    grp2.add_argument("--id", type=int, help="Label id")
    grp2.add_argument("--text", help="Original text")
    p_del.set_defaults(func=cmd_delete)

    # --- list ---
    p_lst = sub.add_parser("list", help="List labels")
    p_lst.add_argument("--split", choices=["train", "eval"], help="Filter by split")
    p_lst.add_argument("--verbose", action="store_true", help="Show timestamps")
    p_lst.set_defaults(func=cmd_list)

    # --- seed ---
    p_seed = sub.add_parser("seed", help="Load a JSON seed file")
    p_seed.add_argument(
        "--file",
        default="data/sentiment_seed_labels.json",
        help="Path to seed JSON file",
    )
    p_seed.add_argument("--labeller", default="seed", help="Labeller for seed entries")
    p_seed.set_defaults(func=cmd_seed)

    # --- export ---
    p_exp = sub.add_parser("export", help="Export a split to JSON")
    p_exp.add_argument(
        "--split",
        required=True,
        choices=["train", "eval"],
        help="Split to export",
    )
    p_exp.add_argument("--out", help="Output file path (defaults to stdout)")
    p_exp.set_defaults(func=cmd_export)

    # --- stats ---
    p_stats = sub.add_parser("stats", help="Show label store statistics")
    p_stats.set_defaults(func=cmd_stats)

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

"""Build leakage-controlled clean semantic text from an existing text corpus.

The existing ``{ds}_{split}_text.csv`` files are aligned with the dataset
splits and were produced by an older template generator. Regenerating from
``{ds}_{split}.csv`` is not safe: the local raw split files are truncated or do
not match the cached corpora. This converter keeps the exact row alignment and
only strips fields that must not enter M0/M1:

  remove: duration clause, hop-count + pace clause
  keep:   coarse time, direction, road-class summary / transition,
          start/end road class, coarse turn category

Output: ``raw_data/{ds}/{ds}_{split}_text_clean.csv`` with columns
``traj_id,text`` and no numeric payload.
"""

import argparse
import re
from pathlib import Path

import pandas as pd


DUR_EN = re.compile(r",\s*for\s+[^,]+?\s+ride\b", re.IGNORECASE)
COVER_EN = re.compile(r",\s*covering\s+[^.]*\.\s*$", re.IGNORECASE)

# Chinese forms from older local corpora.
DUR_ZH = re.compile(r",\s*时长[^,]*")
COVER_ZH = re.compile(r",\s*共经过[^。]*。\s*$")


def clean_sentence(raw):
    """Return one clean semantic sentence with duration/hop/pace removed."""
    text = str(raw).split("\t", 1)[0].strip()
    text = DUR_EN.sub("", text)
    text = COVER_EN.sub(".", text)
    text = DUR_ZH.sub("", text)
    text = COVER_ZH.sub("。", text)
    text = re.sub(r"\s+,", ",", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def convert_one(ds, split, input_dir, output_dir):
    src = Path(input_dir) / f"{ds}_{split}_text.csv"
    dst = Path(output_dir) / f"{ds}_{split}_text_clean.csv"
    if not src.exists():
        print(f"[SKIP] missing {src}")
        return None

    df = pd.read_csv(src, encoding="utf-8")
    if "text" not in df.columns:
        raise ValueError(f"{src} has no 'text' column: {list(df.columns)}")

    df = df.copy()
    df["text"] = df["text"].map(clean_sentence)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False, encoding="utf-8")

    forbidden = df["text"].str.contains(
        r"\bfor\s+.*?\s+ride\b|\bcovering\b|\bpace\b|road segments|"
        r"时长|共经过",
        case=False, regex=True, na=False)
    print(
        f"[OK] {src} -> {dst} | rows={len(df)} | "
        f"unique={df['text'].nunique()} | forbidden_hits={int(forbidden.sum())}"
    )
    print(f"     example: {df['text'].iloc[0] if len(df) else ''}")
    return forbidden.sum()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["bj", "porto", "sf"])
    parser.add_argument("--splits", nargs="+", default=["train", "eval", "test"])
    parser.add_argument("--input_dir", default="raw_data")
    parser.add_argument("--output_dir", default=None,
                        help="defaults to the same per-dataset directory as input")
    args = parser.parse_args()

    total_bad = 0
    for ds in args.datasets:
        out_dir = args.output_dir or str(Path(args.input_dir) / ds)
        for split in args.splits:
            bad = convert_one(ds, split, str(Path(args.input_dir) / ds), out_dir)
            total_bad += int(bad or 0)
    if total_bad:
        raise SystemExit(f"clean text still contains forbidden fields: {total_bad}")
    print("All clean semantic corpora built successfully.")


if __name__ == "__main__":
    main()

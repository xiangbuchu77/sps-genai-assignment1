# /// script
# requires-python = ">=3.10"
# dependencies = ["pyarrow==22.0.0"]
# ///
"""Restore the educational Nectar subset from the pinned source parquet.

Run with: uv run assignment5/data/prepare_nectar.py
The selected IDs are single-turn, good-natured English questions with concise
rank-1 answers on general-interest topics. Preserve the original text, trimming
outer whitespace and removing only the Human/Assistant delimiters.
"""
import argparse
from bisect import bisect_left
import hashlib
import json
from pathlib import Path
import re
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import pyarrow.parquet as pq

DATA_DIR = Path(__file__).resolve().parent
MANIFEST = json.loads((DATA_DIR / "nectar_manifest.json").read_text(encoding="utf-8"))
SOURCE_URL = (
    f"https://huggingface.co/datasets/{MANIFEST['dataset']}/resolve/"
    f"{MANIFEST['revision']}/data/rlaif.parquet?download=true"
)


def sha256_file(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def extract_row(row_id, row):
    prompt = re.fullmatch(r"\s*Human:\s*(.*?)\s*Assistant:\s*", row["prompt"], re.DOTALL)
    if not prompt or row["turns"] != 1 or not row["good_natured"]:
        raise ValueError(f"Unexpected source record {row_id}")
    answer, = [response["answer"] for response in row["answers"] if response["rank"] == 1]
    return {"source_index": row_id, "question": prompt[1].strip(), "answer": answer.strip()}


def selected_rows(source):
    ids = MANIFEST["row_ids"]
    table = pq.ParquetFile(source)
    start = 0
    for group in range(table.num_row_groups):
        stop = start + table.metadata.row_group(group).num_rows
        ids_in_group = ids[bisect_left(ids, start):bisect_left(ids, stop)]
        if ids_in_group:
            rows = table.read_row_group(group, columns=["prompt", "answers", "turns", "good_natured"])
            selected = rows.take([i - start for i in ids_in_group]).to_pylist()
            for row_id, row in zip(ids_in_group, selected):
                yield extract_row(row_id, row)
        start = stop


def restore(output, source):
    if output.is_file() and sha256_file(output) == MANIFEST["sha256"]:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        if source is None:
            source = Path(temp) / "rlaif.parquet"
            with urlopen(SOURCE_URL, timeout=120) as response, source.open("wb") as dest:
                copyfileobj(response, dest)
        if sha256_file(source) != MANIFEST["parquet_sha256"]:
            raise ValueError("Source parquet checksum does not match the recorded revision.")
        staged = Path(temp) / "nectar.jsonl"
        with staged.open("w", encoding="utf-8", newline="\n") as target:
            for row in selected_rows(source):
                target.write(json.dumps(row, ensure_ascii=False) + "\n")
        if sha256_file(staged) != MANIFEST["sha256"]:
            raise ValueError("The reconstructed corpus differs from the training data.")
        staged.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "nectar.jsonl")
    parser.add_argument("--parquet", type=Path, help="Use an existing copy of the source parquet.")
    args = parser.parse_args()
    restore(args.output, args.parquet)
    print(f"Verified {len(MANIFEST['row_ids'])} Nectar rows in {args.output}")

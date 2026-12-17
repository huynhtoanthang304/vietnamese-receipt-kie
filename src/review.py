"""Recompute the benchmark locally from saved predictions."""
import json
import re
from pathlib import Path

import pandas as pd

from .data_utils import load_jsonl
from .metrics import build_comparison_dataframe, evaluate_predictions


def review(output_dir):
    output_dir = Path(output_dir)
    meta = {}
    for path in output_dir.glob("run_meta_*.json"):
        meta.update(json.loads(path.read_bytes()))
    results = {}
    reference = None
    test = output_dir.parent / "data/prepared/test.jsonl"
    if test.exists():
        reference = {r["img_id"]: r["target"] for r in load_jsonl(test)}
    for path in sorted(output_dir.glob("preds_*.jsonl")):
        records = load_jsonl(path)
        labels = {r["img_id"]: r["gt"] for r in records}
        if reference is None:
            reference = labels
        if len(labels) != len(records) or labels != reference:
            raise ValueError(f"Duplicate IDs or mismatched test set in {path}")
        results[path.stem.removeprefix("preds_")] = evaluate_predictions(records)
    if not results:
        raise FileNotFoundError(output_dir / "preds_*.jsonl")

    df = build_comparison_dataframe(results, meta)
    df.to_csv(output_dir / "benchmark_review.csv", index=False, encoding="utf-8-sig")
    rows = [df.columns.tolist(), ["---"] * len(df.columns), *df.fillna("").values.tolist()]
    table = "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)
    (output_dir / "benchmark_review.md").write_text(table + "\n", encoding="utf8")
    flagged = [
        (img_id, field, gt.get(field))
        for img_id, gt in reference.items()
        for field in ("TOTAL_COST", "TIMESTAMP")
        if not re.search("[0-9]", str(gt.get(field)))
    ]
    pd.DataFrame(flagged, columns=["img_id", "field", "label"]).to_csv(
        output_dir / "labels_to_review.csv", index=False, encoding="utf-8-sig"
    )
    return df, results


if __name__ == "__main__":
    print(review(Path(__file__).resolve().parents[1] / "outputs")[0].to_string(index=False))

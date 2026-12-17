"""Pure-Python evaluation metrics and benchmark aggregation for MC-OCR 2021 KIE."""

import json
import re
import unicodedata
from typing import Any

import pandas as pd

from .config import TARGET_FIELDS
from .prompts import parse_prediction_json

_CURRENCY_RE = re.compile(r"(?:vnđ|vnd|đ|d)\b", flags=re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")


def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute exact Levenshtein edit distance in O(min(len(s1), len(s2))) space."""
    if s1 == s2:
        return 0
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    if not s2:
        return len(s1)

    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (0 if c1 == c2 else 1)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def normalize_text(value: str | None) -> str:
    """Unicode NFC normalization, whitespace collapsing, and None-safe stripping."""
    if value is None:
        return ""
    text = unicodedata.normalize("NFC", str(value))
    return _SPACE_RE.sub(" ", text).strip()


def normalize_total_cost(value: str | None) -> str:
    """Normalize Vietnamese currency strings (e.g. '150.000 đ' -> '150000')."""
    text = normalize_text(value).lower()
    if not text:
        return ""
    text = _CURRENCY_RE.sub("", text)
    text = text.replace("đ", "")
    # Keep digits only when standard thousand separators are used
    digits_only = re.sub(r"[\s.,_]", "", text)
    # Strip trailing non-digit artifacts if digits exist
    numeric_chars = re.sub(r"[^0-9]", "", digits_only)
    return numeric_chars if numeric_chars else digits_only.strip()


def compute_cer(pred: str | None, ref: str | None) -> float:
    """Compute Character Error Rate between normalized prediction and reference."""
    p = normalize_text(pred)
    r = normalize_text(ref)
    if not r:
        return 0.0 if not p else 1.0
    return levenshtein_distance(p, r) / float(len(r))


def compute_normalized_edit_similarity(pred: str | None, ref: str | None) -> float:
    """Compute 1 - edit_distance / max(len(pred), len(ref)) in [0.0, 1.0]."""
    p = normalize_text(pred)
    r = normalize_text(ref)
    max_len = max(len(p), len(r))
    if max_len == 0:
        return 1.0
    return 1.0 - (levenshtein_distance(p, r) / float(max_len))


def evaluate_single(
    pred_fields: dict[str, Any] | None,
    gt_fields: dict[str, Any],
    is_valid_json: bool = True,
) -> dict[str, Any]:
    """Evaluate a single sample across all TARGET_FIELDS."""
    per_field: dict[str, dict[str, float]] = {}
    all_exact = bool(is_valid_json)

    for field in TARGET_FIELDS:
        gt_val = normalize_text(gt_fields.get(field))
        pred_val = normalize_text(pred_fields.get(field)) if (is_valid_json and pred_fields) else ""

        cer = compute_cer(pred_val, gt_val)
        sim = compute_normalized_edit_similarity(pred_val, gt_val)
        em = 1.0 if pred_val == gt_val else 0.0
        em_ci = 1.0 if pred_val.lower() == gt_val.lower() else 0.0

        if em < 1.0:
            all_exact = False

        field_metrics: dict[str, float] = {
            "cer": cer,
            "similarity": sim,
            "exact_match": em,
            "exact_match_ci": em_ci,
        }
        if field == "TOTAL_COST":
            gt_cost = normalize_total_cost(gt_fields.get(field))
            pred_cost = (
                normalize_total_cost(pred_fields.get(field))
                if (is_valid_json and pred_fields)
                else ""
            )
            field_metrics["normalized_em"] = 1.0 if pred_cost == gt_cost else 0.0

        per_field[field] = field_metrics

    overall_cer = sum(per_field[f]["cer"] for f in TARGET_FIELDS) / len(TARGET_FIELDS)
    overall_sim = sum(per_field[f]["similarity"] for f in TARGET_FIELDS) / len(TARGET_FIELDS)
    overall_em = sum(per_field[f]["exact_match"] for f in TARGET_FIELDS) / len(TARGET_FIELDS)

    return {
        "is_valid_json": bool(is_valid_json),
        "overall_cer": overall_cer,
        "overall_similarity": overall_sim,
        "overall_exact_match": overall_em,
        "all_fields_exact_match": 1.0 if all_exact else 0.0,
        "total_cost_normalized_em": per_field["TOTAL_COST"]["normalized_em"],
        "per_field": per_field,
    }


def _reject_constant(value):
    raise ValueError(value)


def raw_json_status(text: str) -> tuple[bool, bool]:
    """Check the unmodified response before any parser repairs."""
    try:
        obj = json.loads(text, parse_constant=_reject_constant)
    except (ValueError, TypeError):
        return False, False
    schema_ok = (
        isinstance(obj, dict)
        and set(obj) == set(TARGET_FIELDS)
        and all(v is None or isinstance(v, str) for v in obj.values())
    )
    return True, schema_ok


def evaluate_predictions(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate evaluation metrics over a list of prediction records.

    Each record is expected to contain `gt` (dict) and either `raw_prediction` (str)
    or `pred` (dict). Optional keys: `img_id`, `latency_sec`.
    """
    if not records:
        raise ValueError("Cannot evaluate empty prediction list.")

    sample_results: list[dict[str, Any]] = []
    latencies: list[float] = []

    for idx, rec in enumerate(records):
        gt_fields = rec.get("gt") or rec.get("target") or {}
        if "raw_prediction" in rec and rec["raw_prediction"] is not None:
            pred_fields, is_valid = parse_prediction_json(rec["raw_prediction"])
        elif "pred" in rec and isinstance(rec["pred"], dict):
            pred_fields, is_valid = rec["pred"], bool(rec.get("is_valid_json", True))
        else:
            pred_fields, is_valid = None, False

        single = evaluate_single(pred_fields, gt_fields, is_valid_json=is_valid)
        single["img_id"] = rec.get("img_id", f"sample_{idx}")
        single["gt"] = gt_fields
        single["pred"] = pred_fields
        single["raw_prediction"] = rec.get("raw_prediction")
        sample_results.append(single)

        if rec.get("latency_sec") is not None:
            latencies.append(float(rec["latency_sec"]))

    raw = [raw_json_status(r["raw_prediction"]) for r in records if r.get("raw_prediction") is not None]
    cost_samples = [s for s in sample_results if re.search(r"[0-9]", str(s["gt"].get("TOTAL_COST")))]
    n = float(len(sample_results))
    per_field_summary: dict[str, dict[str, float]] = {}
    for field in TARGET_FIELDS:
        field_summary = {
            "cer": sum(s["per_field"][field]["cer"] for s in sample_results) / n,
            "similarity": sum(s["per_field"][field]["similarity"] for s in sample_results) / n,
            "exact_match": sum(s["per_field"][field]["exact_match"] for s in sample_results) / n,
            "exact_match_ci": sum(s["per_field"][field]["exact_match_ci"] for s in sample_results) / n,
        }
        if field == "TOTAL_COST":
            field_summary["normalized_em"] = (
                sum(s["per_field"][field]["normalized_em"] for s in sample_results) / n
            )
        per_field_summary[field] = field_summary

    sorted_errors = sorted(
        sample_results,
        key=lambda item: (item["overall_similarity"], item["is_valid_json"]),
    )

    return {
        "num_samples": len(sample_results),
        "num_raw": len(raw),
        "raw_json_rate": sum(x[0] for x in raw) / len(raw) if raw else None,
        "raw_schema_rate": sum(x[1] for x in raw) / len(raw) if raw else None,
        "cost_digit_count": len(cost_samples),
        "cost_digit_em": (sum(s["total_cost_normalized_em"] for s in cost_samples)
                          / len(cost_samples) if cost_samples else None),
        "json_valid_rate": sum(1.0 for s in sample_results if s["is_valid_json"]) / n,
        "overall_cer": sum(s["overall_cer"] for s in sample_results) / n,
        "overall_similarity": sum(s["overall_similarity"] for s in sample_results) / n,
        "overall_exact_match": sum(s["overall_exact_match"] for s in sample_results) / n,
        "all_fields_exact_match": sum(s["all_fields_exact_match"] for s in sample_results) / n,
        "total_cost_normalized_em": sum(s["total_cost_normalized_em"] for s in sample_results) / n,
        "per_field": per_field_summary,
        "avg_latency_sec": (sum(latencies) / len(latencies)) if latencies else None,
        "per_sample_errors": sorted_errors,
    }


def _scaled(value, factor=1):
    return round(float(value) * factor, 2) if value is not None else None


def build_comparison_dataframe(
    results_by_run: dict[str, dict[str, Any]],
    meta_by_run: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Build a clean benchmark comparison DataFrame across multiple model runs."""
    rows: list[dict[str, Any]] = []
    meta_map = meta_by_run or {}

    for run_name, summary in results_by_run.items():
        meta = meta_map.get(run_name, {})
        per_field = summary["per_field"]

        model_name = meta.get("model_name")
        mode_name = meta.get("mode")
        if not model_name or not mode_name:
            if run_name.endswith("_zeroshot"):
                model_name = model_name or run_name[: -len("_zeroshot")]
                mode_name = mode_name or "Zero-shot"
            elif run_name.endswith("_finetuned"):
                model_name = model_name or run_name[: -len("_finetuned")]
                mode_name = mode_name or "QLoRA Finetuned"
            else:
                model_name = model_name or run_name
                mode_name = mode_name or "Unknown"

        latency = summary.get("avg_latency_sec")
        if latency is None:
            latency = meta.get("avg_latency_sec")
        peak_vram = meta.get("peak_vram_gb")
        inference = meta.get("eval_peak_vram_gb") if run_name.endswith("_finetuned") else peak_vram
        train = meta.get("train_peak_vram_gb", peak_vram if meta.get("train_runtime_sec") is not None else None)

        rows.append(
            {
                "Run": run_name,
                "Model": model_name,
                "Mode": mode_name,
                "Samples": summary["num_samples"],
                "Raw N": summary["num_raw"],
                "Raw JSON (%)": _scaled(summary["raw_json_rate"], 100),
                "Raw Schema (%)": _scaled(summary["raw_schema_rate"], 100),
                "Cost digit N": summary["cost_digit_count"],
                "Cost digit EM (%)": _scaled(summary["cost_digit_em"], 100),
                "Parse Success (%)": round(summary["json_valid_rate"] * 100, 2),
                "Avg Sim (%)": round(summary["overall_similarity"] * 100, 2),
                "Avg CER (%)": round(summary["overall_cer"] * 100, 2),
                "Exact Match (%)": round(summary["overall_exact_match"] * 100, 2),
                "All Fields EM (%)": round(summary["all_fields_exact_match"] * 100, 2),
                "TOTAL_COST Norm EM (%)": round(summary["total_cost_normalized_em"] * 100, 2),
                "SELLER Sim (%)": round(per_field["SELLER"]["similarity"] * 100, 2),
                "ADDRESS Sim (%)": round(per_field["ADDRESS"]["similarity"] * 100, 2),
                "TIMESTAMP Sim (%)": round(per_field["TIMESTAMP"]["similarity"] * 100, 2),
                "TOTAL_COST Sim (%)": round(per_field["TOTAL_COST"]["similarity"] * 100, 2),
                "Latency (s/img)": round(float(latency), 3) if latency is not None else None,
                "Inference Peak VRAM (GB)": _scaled(inference),
                "Train Peak VRAM (GB)": _scaled(train),
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by=["Avg Sim (%)", "Exact Match (%)"], ascending=[False, False]).reset_index(drop=True)
    return df

"""MC-OCR 2021 dataset discovery, parsing, spatial sorting, splitting, and image prep."""

import ast
import json
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

from .config import DEFAULT_SEED, TARGET_FIELDS

LABEL_NORMALIZATION_MAP: dict[Any, str] = {
    "SELLER": "SELLER",
    "ADDRESS": "ADDRESS",
    "SELLER_ADDRESS": "ADDRESS",
    "SELLER ADDRESS": "ADDRESS",
    "TIMESTAMP": "TIMESTAMP",
    "TIMESPAN": "TIMESTAMP",
    "TOTAL_COST": "TOTAL_COST",
    "TOTAL COST": "TOTAL_COST",
    15: "SELLER",
    "15": "SELLER",
    16: "ADDRESS",
    "16": "ADDRESS",
    17: "TIMESTAMP",
    "17": "TIMESTAMP",
    18: "TOTAL_COST",
    "18": "TOTAL_COST",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_EXCLUDED_IMAGE_DIR_TOKENS = (
    "visualize",
    "vis_",
    "debug",
    "text_detector",
    "rotation_corrector",
    "preprocessor",
    "crop",
    "data0_or_180",
)


def normalize_mcocr_label(raw_label: Any) -> str | None:
    """Map raw MC-OCR string or numeric category ID to a canonical TARGET_FIELDS name."""
    if raw_label is None:
        return None
    if isinstance(raw_label, float):
        if pd.isna(raw_label):
            return None
        if raw_label.is_integer():
            raw_label = int(raw_label)
    if isinstance(raw_label, (int, str)):
        if raw_label in LABEL_NORMALIZATION_MAP:
            return LABEL_NORMALIZATION_MAP[raw_label]
        upper = str(raw_label).strip().upper()
        return LABEL_NORMALIZATION_MAP.get(upper)
    return None


def _parse_delimited_or_list(value: Any) -> list[Any]:
    """Parse MC-OCR column value stored as `|||`, Python literal list, or JSON list."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, list):
        return value

    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return []

    if "|||" in text:
        return [part.strip() for part in text.split("|||")]

    if text.startswith("[") and text.endswith("]"):
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
                if isinstance(parsed, list):
                    return parsed
            except (ValueError, SyntaxError, json.JSONDecodeError):
                continue

    return [text]


def _maybe_parse_container(item: Any) -> Any:
    """Parse a stringified JSON or Python dict/list if needed."""
    if isinstance(item, str):
        stripped = item.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            for parser in (json.loads, ast.literal_eval):
                try:
                    return parser(stripped)
                except (ValueError, SyntaxError, json.JSONDecodeError):
                    continue
    return item


def _extract_label_from_polygon(poly_item: Any) -> Any:
    """Extract category_id / label from an anno_polygons dict entry."""
    item = _maybe_parse_container(poly_item)
    if isinstance(item, dict):
        for key in ("category_id", "label", "category"):
            if key in item and item[key] is not None:
                return item[key]
    return None


def _extract_polygon_bounds(poly_item: Any) -> tuple[float, float, float] | None:
    """Return (y_min, y_max, x_min) bounds for an OCR polygon/bbox item."""
    if poly_item is None or (isinstance(poly_item, float) and pd.isna(poly_item)):
        return None

    item = _maybe_parse_container(poly_item)

    if isinstance(item, dict):
        if "bbox" in item and isinstance(item["bbox"], (list, tuple)) and len(item["bbox"]) >= 2:
            bbox = item["bbox"]
            x_min = float(bbox[0])
            y_min = float(bbox[1])
            y_max = y_min + max(0.0, float(bbox[3])) if len(bbox) >= 4 else y_min
            return (y_min, y_max, x_min)
        if "segmentation" in item:
            item = item["segmentation"]

    if isinstance(item, (list, tuple)) and len(item) > 0:
        if isinstance(item[0], (list, tuple)):
            if item[0] and isinstance(item[0][0], (int, float)):
                if len(item[0]) == 2 and all(isinstance(pt, (list, tuple)) and len(pt) >= 2 for pt in item):
                    xs = [float(pt[0]) for pt in item]
                    ys = [float(pt[1]) for pt in item]
                    return (min(ys), max(ys), min(xs))
                item = item[0]
        if all(isinstance(v, (int, float)) for v in item) and len(item) >= 4:
            xs = [float(item[i]) for i in range(0, len(item) - 1, 2)]
            ys = [float(item[i]) for i in range(1, len(item), 2)]
            return (min(ys), max(ys), min(xs))

    return None


def _extract_polygon_sort_key(poly_item: Any) -> tuple[float, float]:
    """Return (y_center, x_min) to sort OCR boxes in top-to-bottom, left-to-right order."""
    bounds = _extract_polygon_bounds(poly_item)
    if bounds is None:
        return (0.0, 0.0)
    y_min, y_max, x_min = bounds
    return ((y_min + y_max) / 2.0, x_min)


def _sort_field_spans(items: list[tuple[tuple[float, float, float] | None, int, str]]) -> list[str]:
    """Group field spans into horizontal lines and sort top-to-bottom, left-to-right."""
    if not items:
        return []
    if any(bounds is None for bounds, _, _ in items):
        return [text for _, _, text in sorted(items, key=lambda it: it[1])]

    sorted_by_y = sorted(
        items,
        key=lambda it: ((it[0][0] + it[0][1]) / 2.0, it[0][2], it[1]),  # type: ignore[index]
    )

    lines: list[tuple[float, float, list[tuple[tuple[float, float, float], int, str]]]] = []
    for bounds, orig_idx, text in sorted_by_y:
        assert bounds is not None
        y_min, y_max, _ = bounds
        y_center = (y_min + y_max) / 2.0

        placed = False
        if lines:
            line_ymin, line_ymax, line_items = lines[-1]
            line_center = (line_ymin + line_ymax) / 2.0
            overlap = min(y_max, line_ymax) - max(y_min, line_ymin)
            shorter_h = max(1e-6, min(y_max - y_min, line_ymax - line_ymin))
            if (overlap / shorter_h >= 0.3) or (abs(y_center - line_center) <= 15.0):
                line_items.append((bounds, orig_idx, text))
                lines[-1] = (min(line_ymin, y_min), max(line_ymax, y_max), line_items)
                placed = True

        if not placed:
            lines.append((y_min, y_max, [(bounds, orig_idx, text)]))

    ordered_texts: list[str] = []
    for _, _, line_items in lines:
        line_items.sort(key=lambda it: (it[0][2], it[1]))
        ordered_texts.extend(it[2] for it in line_items)
    return ordered_texts


def discover_mcocr_paths(dataset_root: str | Path) -> tuple[Path, Path]:
    """Locate the MC-OCR training CSV and image directory recursively under dataset_root."""
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    csv_candidates = sorted(root.rglob("*.csv"))
    chosen_csv: Path | None = None
    for candidate in csv_candidates:
        if "mcocr_train" in candidate.name.lower():
            chosen_csv = candidate
            break
    if chosen_csv is None:
        for candidate in csv_candidates:
            try:
                cols = set(pd.read_csv(candidate, nrows=1).columns)
                if {"img_id", "anno_texts"}.issubset(cols):
                    chosen_csv = candidate
                    break
            except Exception:
                continue

    if chosen_csv is None:
        raise FileNotFoundError(
            f"Could not find MC-OCR training CSV (with img_id/anno_texts) under {root}"
        )

    # Match directories against actual img_id values in chosen_csv
    expected_names: set[str] = set()
    expected_stems: set[str] = set()
    try:
        img_series = pd.read_csv(chosen_csv, usecols=["img_id"])["img_id"].dropna()
        for val in img_series:
            name = str(val).strip()
            if name:
                expected_names.add(name)
                expected_stems.add(Path(name).stem)
    except Exception:
        pass

    dir_counts: dict[Path, int] = {}
    dir_matches: dict[Path, int] = {}
    for file_path in root.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
            parent = file_path.parent
            dir_counts[parent] = dir_counts.get(parent, 0) + 1
            if file_path.name in expected_names or file_path.stem in expected_stems:
                dir_matches[parent] = dir_matches.get(parent, 0) + 1

    if not dir_counts:
        raise FileNotFoundError(f"Could not find any receipt image files under {root}")

    def _score_dir(d: Path) -> tuple[bool, int, bool, bool, int, int]:
        rel_lower = str(d.relative_to(root)).replace("\\", "/").lower()
        is_clean = not any(tok in rel_lower for tok in _EXCLUDED_IMAGE_DIR_TOKENS)
        return (
            is_clean,
            dir_matches.get(d, 0),
            "train_images" in rel_lower,
            "train" in rel_lower,
            -len(rel_lower),
            dir_counts[d],
        )

    chosen_img_dir = max(dir_counts.keys(), key=_score_dir)
    if expected_names and dir_matches.get(chosen_img_dir, 0) == 0:
        return chosen_csv, root
    return chosen_csv, chosen_img_dir


def _build_image_index(image_dir: Path) -> dict[str, Path]:
    """Index image files recursively by exact filename and stem under image_dir."""
    index: dict[str, Path] = {}
    for file_path in image_dir.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
            index.setdefault(file_path.name, file_path)
            index.setdefault(file_path.stem, file_path)
    return index


def _resolve_image_path(
    img_id: str,
    image_dir: Path | None,
    image_index: dict[str, Path] | None = None,
) -> Path | None:
    """Resolve an image filename inside image_dir (trying common extensions and optional index)."""
    if image_dir is None:
        return None
    direct = image_dir / img_id
    if direct.is_file():
        return direct
    stem = Path(img_id).stem
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
        candidate = image_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    if image_index is not None:
        return image_index.get(img_id) or image_index.get(stem)
    return None


def parse_mcocr_row(
    row: dict[str, Any],
    image_dir: Path | None = None,
    check_image_exists: bool = True,
    drop_empty_targets: bool = True,
    image_index: dict[str, Path] | None = None,
) -> dict[str, Any] | None:
    """Parse a single MC-OCR CSV row into a standardized KIE record."""
    img_id = str(row.get("img_id", "")).strip()
    if not img_id:
        return None

    resolved_path: Path | None = _resolve_image_path(img_id, image_dir, image_index=image_index)
    if check_image_exists and image_dir is not None and resolved_path is None:
        return None

    texts = _parse_delimited_or_list(row.get("anno_texts"))
    labels = _parse_delimited_or_list(row.get("anno_labels"))
    polygons = _parse_delimited_or_list(row.get("anno_polygons"))

    if not labels and polygons:
        labels = [_extract_label_from_polygon(poly) for poly in polygons]

    grouped: dict[str, list[tuple[tuple[float, float, float] | None, int, str]]] = {
        field: [] for field in TARGET_FIELDS
    }

    count = min(len(texts), len(labels))
    for idx in range(count):
        canonical_label = normalize_mcocr_label(labels[idx])
        if canonical_label is None:
            continue
        text_val = str(texts[idx]).strip()
        if not text_val:
            continue
        bounds = _extract_polygon_bounds(polygons[idx]) if idx < len(polygons) else None
        grouped[canonical_label].append((bounds, idx, text_val))

    target: dict[str, str | None] = {}
    num_present_fields = 0
    for field in TARGET_FIELDS:
        items = grouped[field]
        if not items:
            target[field] = None
        else:
            ordered_texts = _sort_field_spans(items)
            joined = " ".join(ordered_texts).strip()
            if joined:
                target[field] = joined
                num_present_fields += 1
            else:
                target[field] = None

    if drop_empty_targets and num_present_fields == 0:
        return None

    raw_quality = row.get("anno_image_quality")
    image_quality: float | None = None
    if raw_quality is not None and not (isinstance(raw_quality, float) and pd.isna(raw_quality)):
        try:
            image_quality = float(raw_quality)
        except (TypeError, ValueError):
            image_quality = None

    image_path_str = (
        str(resolved_path)
        if resolved_path is not None
        else (str(image_dir / img_id) if image_dir is not None else img_id)
    )

    return {
        "img_id": img_id,
        "image_path": image_path_str,
        "image_quality": image_quality,
        "target": target,
        "num_present_fields": num_present_fields,
    }


def build_dataset_records(
    csv_path: str | Path,
    image_dir: str | Path | None = None,
    check_image_exists: bool = True,
    drop_empty_targets: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load an MC-OCR CSV and return parsed records plus summary filtering stats."""
    df = pd.read_csv(csv_path)
    img_dir_path = Path(image_dir) if image_dir is not None else None
    image_index = _build_image_index(img_dir_path) if img_dir_path is not None else None

    records: list[dict[str, Any]] = []
    dropped_missing_image = 0
    dropped_empty_target = 0

    for row in df.to_dict(orient="records"):
        img_id = str(row.get("img_id", "")).strip()
        if check_image_exists and img_dir_path is not None:
            if _resolve_image_path(img_id, img_dir_path, image_index=image_index) is None:
                dropped_missing_image += 1
                continue

        rec = parse_mcocr_row(
            row,
            image_dir=img_dir_path,
            check_image_exists=False,
            drop_empty_targets=drop_empty_targets,
            image_index=image_index,
        )
        if rec is None:
            dropped_empty_target += 1
            continue
        records.append(rec)

    stats = {
        "total_rows": int(len(df)),
        "kept_rows": int(len(records)),
        "dropped_missing_image": int(dropped_missing_image),
        "dropped_empty_targets": int(dropped_empty_target),
    }
    return records, stats


def stratified_split_records(
    records: list[dict[str, Any]],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split records into train/val/test, stratifying by image quality when possible."""
    if not records:
        raise ValueError("Cannot split empty records list.")
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")

    indices = list(range(len(records)))
    qualities = [rec.get("image_quality") for rec in records]
    strat_labels: list[int] | None = None

    valid_qualities = [q for q in qualities if q is not None]
    if len(valid_qualities) == len(records) and len(set(valid_qualities)) >= 4 and len(records) >= 40:
        try:
            bins = pd.qcut(pd.Series(valid_qualities), q=4, labels=False, duplicates="drop")
            counts = bins.value_counts()
            if len(counts) > 1 and int(counts.min()) >= 4:
                strat_labels = bins.tolist()
        except Exception:
            strat_labels = None

    holdout_ratio = val_ratio + test_ratio
    try:
        train_idx, holdout_idx = train_test_split(
            indices,
            test_size=holdout_ratio,
            random_state=seed,
            stratify=strat_labels,
        )
    except ValueError:
        train_idx, holdout_idx = train_test_split(
            indices,
            test_size=holdout_ratio,
            random_state=seed,
            stratify=None,
        )

    holdout_strat = [strat_labels[i] for i in holdout_idx] if strat_labels is not None else None
    val_share_of_holdout = val_ratio / holdout_ratio
    try:
        val_idx, test_idx = train_test_split(
            holdout_idx,
            train_size=val_share_of_holdout,
            random_state=seed,
            stratify=holdout_strat,
        )
    except ValueError:
        val_idx, test_idx = train_test_split(
            holdout_idx,
            train_size=val_share_of_holdout,
            random_state=seed,
            stratify=None,
        )

    return (
        [records[i] for i in train_idx],
        [records[i] for i in val_idx],
        [records[i] for i in test_idx],
    )


def resize_receipt_image(image_or_path: str | Path | Image.Image, max_size: int = 512) -> Image.Image:
    """Load/normalize EXIF orientation, convert to RGB, and resize preserving aspect ratio."""
    if isinstance(image_or_path, Image.Image):
        img = image_or_path
    else:
        with Image.open(image_or_path) as opened:
            img = opened.copy()

    img = ImageOps.exif_transpose(img).convert("RGB")
    width, height = img.size
    longest = max(width, height)
    if longest > max_size:
        scale = max_size / float(longest)
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return img


def save_jsonl(records: list[dict[str, Any]], path: str | Path) -> Path:
    """Write a list of dicts to a UTF-8 JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out_path


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dicts."""
    in_path = Path(path)
    records: list[dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records

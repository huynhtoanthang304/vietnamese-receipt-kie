"""Unit tests for MC-OCR 2021 Vietnamese Receipt KIE pipeline and notebooks."""

import ast
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.config import FAIR_IMAGE_SIZE, MODEL_REGISTRY, TARGET_FIELDS, get_model_config
from src.data_utils import (
    parse_mcocr_row,
    resize_receipt_image,
    save_jsonl,
    load_jsonl,
    stratified_split_records,
)
from src.metrics import (
    build_comparison_dataframe,
    compute_cer,
    compute_normalized_edit_similarity,
    evaluate_predictions,
    levenshtein_distance,
    normalize_total_cost,
)
from src.prompts import (
    build_conversation,
    format_target_json,
    parse_prediction_json,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestConfig(unittest.TestCase):
    def test_all_three_models_registered(self):
        self.assertEqual(FAIR_IMAGE_SIZE, 768)
        self.assertEqual(set(MODEL_REGISTRY.keys()), {"qwen3_4b", "qwen25_7b", "qwen3_8b"})
        for key in MODEL_REGISTRY:
            fair_cfg = get_model_config(key, fair_mode=True)
            native_cfg = get_model_config(key, fair_mode=False)
            self.assertEqual(fair_cfg["effective_batch_size"], 8)
            self.assertEqual(fair_cfg["max_image_size"], FAIR_IMAGE_SIZE)
            self.assertEqual(native_cfg["max_image_size"], MODEL_REGISTRY[key]["native_max_image_size"])

    def test_invalid_model_key_raises(self):
        with self.assertRaises(ValueError):
            get_model_config("unknown_model")


class TestPrompts(unittest.TestCase):
    def test_format_target_json_preserves_order_and_unicode(self):
        raw = {
            "TOTAL_COST": "150.000 đ",
            "SELLER": "Siêu thị Co.opmart",
            "TIMESTAMP": "15/12/2026 10:30",
            "ADDRESS": "123 Nguyễn Trãi, Q.1, TP.HCM",
        }
        formatted = format_target_json(raw)
        self.assertIn("Siêu thị Co.opmart", formatted)
        keys = list(json.loads(formatted).keys())
        self.assertEqual(tuple(keys), TARGET_FIELDS)

    def test_parse_prediction_variants(self):
        # 1. Clean JSON
        parsed, ok = parse_prediction_json(
            '{"SELLER": "WinMart", "ADDRESS": "Hà Nội", "TIMESTAMP": null, "TOTAL_COST": "50.000"}'
        )
        self.assertTrue(ok)
        self.assertEqual(parsed["SELLER"], "WinMart")
        self.assertIsNone(parsed["TIMESTAMP"])

        # 2. Markdown fenced + <think> block + trailing comma + surrounding prose
        noisy = (
            "<think>Đang đọc hóa đơn...</think>\n"
            "Kết quả trích xuất:\n"
            "```json\n"
            "{\n"
            '  "SELLER": "Highlands Coffee",\n'
            '  "ADDRESS": "45 Lê Lợi",\n'
            '  "TIMESTAMP": "01/05/2025",\n'
            '  "TOTAL_COST": "65.000 đ",\n'
            "}\n"
            "```\nHy vọng giúp ích!"
        )
        parsed, ok = parse_prediction_json(noisy)
        self.assertTrue(ok)
        self.assertEqual(parsed["SELLER"], "Highlands Coffee")
        self.assertEqual(parsed["TOTAL_COST"], "65.000 đ")

        # 3. Malformed text
        parsed, ok = parse_prediction_json("Không đọc được hóa đơn")
        self.assertFalse(ok)
        self.assertIsNone(parsed)

    def test_build_conversation_structure(self):
        img = Image.new("RGB", (64, 64), color="white")
        conv = build_conversation(img, {"SELLER": "ABC", "ADDRESS": None, "TIMESTAMP": None, "TOTAL_COST": "10k"})
        self.assertIn("messages", conv)
        self.assertEqual(len(conv["messages"]), 2)
        self.assertEqual(conv["messages"][0]["role"], "user")
        self.assertEqual(conv["messages"][1]["role"], "assistant")


class TestDataUtils(unittest.TestCase):
    def test_parse_pipe_delimited_row_with_spatial_sorting(self):
        # ADDRESS spans two boxes given out of vertical order in CSV
        row = {
            "img_id": "mcocr_001.jpg",
            "anno_texts": "TP. Hồ Chí Minh|||Cửa hàng Bách Hóa Xanh|||120 Nguyễn Văn Cừ,|||55.000",
            "anno_labels": "ADDRESS|||SELLER|||ADDRESS|||TOTAL_COST",
            "anno_polygons": (
                "[10, 120, 200, 120, 200, 140, 10, 140]|||"
                "[10, 20, 220, 20, 220, 45, 10, 45]|||"
                "[10, 80, 210, 80, 210, 100, 10, 100]|||"
                "[10, 300, 100, 300, 100, 320, 10, 320]"
            ),
            "anno_image_quality": 0.85,
        }
        rec = parse_mcocr_row(row, image_dir=None, check_image_exists=False)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["target"]["SELLER"], "Cửa hàng Bách Hóa Xanh")
        self.assertEqual(rec["target"]["ADDRESS"], "120 Nguyễn Văn Cừ, TP. Hồ Chí Minh")
        self.assertIsNone(rec["target"]["TIMESTAMP"])
        self.assertEqual(rec["target"]["TOTAL_COST"], "55.000")

    def test_parse_python_list_row_with_numeric_ids_and_aliases(self):
        row = {
            "img_id": "mcocr_002.jpg",
            "anno_texts": "['Circle K', '10 Hai Bà Trưng', '12/12/2024', '99,000 VND']",
            "anno_labels": "[15, 'SELLER ADDRESS', 17, 'TOTAL COST']",
            "anno_polygons": "[[0,0,10,0,10,10,0,10], [0,20,10,20,10,30,0,30], [0,40,10,40,10,50,0,50], [0,60,10,60,10,70,0,70]]",
            "anno_image_quality": 0.65,
        }
        rec = parse_mcocr_row(row, image_dir=None, check_image_exists=False)
        self.assertEqual(rec["target"]["SELLER"], "Circle K")
        self.assertEqual(rec["target"]["ADDRESS"], "10 Hai Bà Trưng")
        self.assertEqual(rec["target"]["TIMESTAMP"], "12/12/2024")
        self.assertEqual(rec["target"]["TOTAL_COST"], "99,000 VND")

    def test_stratified_split_deterministic_and_disjoint(self):
        records = [
            {
                "img_id": f"img_{i:03d}.jpg",
                "image_path": f"/tmp/img_{i:03d}.jpg",
                "image_quality": (i % 10) / 10.0,
                "target": {"SELLER": f"Shop {i}", "ADDRESS": None, "TIMESTAMP": None, "TOTAL_COST": "10000"},
            }
            for i in range(100)
        ]
        tr1, va1, te1 = stratified_split_records(records, seed=42)
        tr2, va2, te2 = stratified_split_records(records, seed=42)

        self.assertEqual([r["img_id"] for r in tr1], [r["img_id"] for r in tr2])
        self.assertEqual(len(tr1) + len(va1) + len(te1), 100)

        ids_tr = {r["img_id"] for r in tr1}
        ids_va = {r["img_id"] for r in va1}
        ids_te = {r["img_id"] for r in te1}
        self.assertTrue(ids_tr.isdisjoint(ids_va))
        self.assertTrue(ids_tr.isdisjoint(ids_te))
        self.assertTrue(ids_va.isdisjoint(ids_te))

    def test_resize_receipt_image_and_jsonl_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_path = tmp / "tall_receipt.jpg"
            Image.new("RGB", (1000, 2000), color="white").save(img_path)

            resized = resize_receipt_image(img_path, max_size=512)
            self.assertEqual(resized.size, (256, 512))

            jsonl_path = tmp / "sample.jsonl"
            payload = [{"img_id": "a.jpg", "target": {"SELLER": "Phở 24"}}]
            save_jsonl(payload, jsonl_path)
            loaded = load_jsonl(jsonl_path)
            self.assertEqual(loaded, payload)


class TestMetrics(unittest.TestCase):
    def test_levenshtein_cer_and_similarity(self):
        self.assertEqual(levenshtein_distance("phở", "phở"), 0)
        self.assertEqual(levenshtein_distance("abc", "axc"), 1)
        self.assertEqual(compute_cer("", ""), 0.0)
        self.assertEqual(compute_cer("abc", ""), 1.0)
        self.assertEqual(compute_normalized_edit_similarity("", ""), 1.0)
        self.assertAlmostEqual(compute_normalized_edit_similarity("abcd", "abce"), 0.75)

    def test_normalize_total_cost(self):
        self.assertEqual(normalize_total_cost("150.000 đ"), "150000")
        self.assertEqual(normalize_total_cost("150,000 VND"), "150000")
        self.assertEqual(normalize_total_cost("150000"), "150000")

    def test_evaluate_predictions_and_comparison_df(self):
        preds = [
            {
                "img_id": "1.jpg",
                "gt": {
                    "SELLER": "WinMart",
                    "ADDRESS": "Hà Nội",
                    "TIMESTAMP": "10/10/2025",
                    "TOTAL_COST": "150.000 đ",
                },
                "raw_prediction": '{"SELLER": "WinMart", "ADDRESS": "Hà Nội", "TIMESTAMP": "10/10/2025", "TOTAL_COST": "150,000 VND"}',
                "latency_sec": 0.8,
            },
            {
                "img_id": "2.jpg",
                "gt": {
                    "SELLER": "Phúc Long",
                    "ADDRESS": "TP.HCM",
                    "TIMESTAMP": "11/10/2025",
                    "TOTAL_COST": "55.000",
                },
                "raw_prediction": "not valid json",
                "latency_sec": 1.2,
            },
        ]
        summary = evaluate_predictions(preds)
        self.assertEqual(summary["num_samples"], 2)
        self.assertAlmostEqual(summary["json_valid_rate"], 0.5)
        self.assertAlmostEqual(summary["total_cost_normalized_em"], 0.5)
        self.assertAlmostEqual(summary["avg_latency_sec"], 1.0)

        df = build_comparison_dataframe(
            {"qwen3_4b_fair512_finetuned": summary},
            {
                "qwen3_4b_fair512_finetuned": {
                    "model_name": "Qwen3-VL-4B",
                    "mode": "QLoRA Finetuned",
                    "peak_vram_gb": 7.4,
                    "train_runtime_sec": 100,
                    "eval_peak_vram_gb": 5.2,
                }
            },
        )
        self.assertEqual(len(df), 1)
        self.assertEqual(df.loc[0, "Model"], "Qwen3-VL-4B")
        self.assertEqual(df.loc[0, "Train Peak VRAM (GB)"], 7.4)
        self.assertEqual(df.loc[0, "Inference Peak VRAM (GB)"], 5.2)

    def test_raw_and_repaired_json(self):
        from src.metrics import raw_json_status
        self.assertEqual(raw_json_status('{}'), (True, False))
        self.assertEqual(raw_json_status('NaN'), (False, False))
        result = evaluate_predictions([{"gt": {"TOTAL_COST": "Total"}, "raw_prediction": "```json\n{}\n```"}])
        self.assertEqual(result["raw_json_rate"], 0)
        self.assertEqual(result["json_valid_rate"], 1)
        self.assertIsNone(result["cost_digit_em"])


class TestNotebooks(unittest.TestCase):
    def test_eval_only_loads_adapter(self):
        import tempfile
        from unittest.mock import MagicMock
        path = PROJECT_ROOT / "notebooks/02_train_and_eval_colab.ipynb"
        cells = json.loads(path.read_bytes())["cells"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / "mock_fair768_adapter"
            adapter.mkdir()
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                (adapter / name).touch()
            loader = MagicMock()
            loader.from_pretrained.return_value = ("adapter", "tokenizer")
            evaluate = MagicMock(return_value=({"avg_latency_sec": 1}, 2, None))
            env = dict(json=json, OUTPUT_DIR=root, BASE_OUTPUT=root, FastVisionModel=loader,
                       torch=MagicMock(), run_inference_eval=evaluate, cleanup_gpu=MagicMock(),
                       train_records=[], val_records=[], test_records=[], cache_resized_images=MagicMock(),
                       get_model_config=lambda *a, **k: dict(display_name="mock", max_image_size=768))
            exec("".join(cells[3]["source"]), env)
            env["MODEL_KEYS"] = ["mock"]
            exec("".join(cells[11]["source"]), env)
            self.assertEqual(loader.from_pretrained.call_args.args[0], str(adapter))
            self.assertEqual(evaluate.call_args.args[0], "adapter")

    def test_notebooks_valid_json_and_python_syntax(self):
        expected = [
            "01_prepare_dataset.ipynb",
            "02_train_and_eval_colab.ipynb",
            "03_benchmark_and_report.ipynb",
        ]
        self.assertFalse((PROJECT_ROOT / "notebooks" / "02_train_and_eval_kaggle.ipynb").exists())
        for nb_name in expected:
            nb_path = PROJECT_ROOT / "notebooks" / nb_name
            self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
            with nb_path.open("r", encoding="utf-8") as f:
                nb = json.load(f)

            self.assertEqual(nb.get("nbformat"), 4)
            self.assertGreater(len(nb.get("cells", [])), 0)

            for idx, cell in enumerate(nb["cells"]):
                if cell.get("cell_type") != "code":
                    continue
                lines = [
                    line
                    for line in cell.get("source", [])
                    if not line.lstrip().startswith(("%", "!"))
                ]
                code_str = "".join(lines)
                ast.parse(code_str, filename=f"{nb_name}#cell_{idx}")

    def test_colab_setup_and_path_reresolution_in_notebook_02(self):
        nb_path = PROJECT_ROOT / "notebooks" / "02_train_and_eval_colab.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        full_src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        self.assertIn("drive.mount('/content/drive')", full_src)
        self.assertIn("kagglehub.dataset_download", full_src)
        self.assertIn("_resolve_image_path(rec['img_id']", full_src)


if __name__ == "__main__":
    unittest.main()

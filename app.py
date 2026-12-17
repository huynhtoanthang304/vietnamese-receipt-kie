"""Gradio demo app for Vietnamese Receipt KIE using Qwen2.5-VL / Qwen3-VL + QLoRA adapters."""

import gc
import json
import time
from typing import Any

from PIL import Image

from src.config import MODEL_REGISTRY, TARGET_FIELDS
from src.data_utils import resize_receipt_image
from src.prompts import build_user_message, parse_prediction_json

_MODEL_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


def _load_vision_model(model_id_or_path: str, adapter_path: str = ""):
    """Lazily load a 4-bit Qwen-VL model (and optional LoRA adapter) using Unsloth."""
    cache_key = (model_id_or_path.strip(), adapter_path.strip())
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    try:
        import torch
        from unsloth import FastVisionModel
    except ImportError as exc:
        raise RuntimeError(
            "Thiếu GPU environment (`torch` / `unsloth`). "
            "Hãy chạy demo này trên máy có GPU NVIDIA (CUDA >= 7.5) hoặc Kaggle/Colab T4."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("Không phát hiện GPU CUDA. VLM 4-bit inference cần GPU NVIDIA.")

    target_source = adapter_path.strip() if adapter_path.strip() else model_id_or_path.strip()
    if _MODEL_CACHE:
        _MODEL_CACHE.clear()
        gc.collect()
        torch.cuda.empty_cache()
    model, tokenizer = FastVisionModel.from_pretrained(
        target_source,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )
    FastVisionModel.for_inference(model)
    _MODEL_CACHE[cache_key] = (model, tokenizer)
    return model, tokenizer


def predict_receipt(
    image: Image.Image | None,
    model_key: str,
    adapter_path: str,
    max_image_size: int,
):
    """Run receipt extraction on an uploaded PIL image."""
    if image is None:
        return "{}", [["SELLER", ""], ["ADDRESS", ""], ["TIMESTAMP", ""], ["TOTAL_COST", ""]], "Vui lòng tải lên ảnh hóa đơn.", "0.00 s"

    base_hf_id = MODEL_REGISTRY[model_key]["hf_id"]
    try:
        import torch

        model, tokenizer = _load_vision_model(base_hf_id, adapter_path)
        resized = resize_receipt_image(image, max_size=int(max_image_size))
        messages = [build_user_message(resized)]
        input_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        inputs = tokenizer(
            resized,
            input_text,
            add_special_tokens=False,
            return_tensors="pt",
        ).to("cuda")

        t0 = time.perf_counter()
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                use_cache=True,
            )
        torch.cuda.synchronize()
        latency = time.perf_counter() - t0

        gen_ids = outputs[:, inputs["input_ids"].shape[1] :]
        raw_text = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
        parsed, is_valid = parse_prediction_json(raw_text)

        if is_valid and parsed is not None:
            pretty_json = json.dumps(parsed, ensure_ascii=False, indent=2)
            rows = [[field, parsed.get(field) or ""] for field in TARGET_FIELDS]
        else:
            pretty_json = json.dumps({"error": "Invalid JSON output"}, ensure_ascii=False, indent=2)
            rows = [[field, ""] for field in TARGET_FIELDS]

        return pretty_json, rows, raw_text, f"{latency:.3f} s"
    except Exception as exc:
        err_json = json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2)
        rows = [[field, ""] for field in TARGET_FIELDS]
        return err_json, rows, f"ERROR: {exc}", "N/A"


def build_demo():
    """Construct the Gradio Blocks interface."""
    import gradio as gr

    model_choices = [
        (f"{cfg['display_name']} ({key})", key) for key, cfg in MODEL_REGISTRY.items()
    ]

    with gr.Blocks(title="Vietnamese Receipt KIE — Qwen-VL QLoRA") as demo:
        gr.Markdown(
            "# Trích xuất thông tin hóa đơn tiếng Việt (MC-OCR 2021)\n"
            "Upload ảnh hóa đơn chụp bằng điện thoại để trích xuất tự động **4 trường**: "
            "`SELLER`, `ADDRESS`, `TIMESTAMP`, `TOTAL_COST`."
        )
        with gr.Row():
            with gr.Column(scale=1):
                img_input = gr.Image(type="pil", label="Ảnh hóa đơn (Receipt Image)")
                model_dropdown = gr.Dropdown(
                    choices=model_choices,
                    value="qwen3_4b",
                    label="Base Model",
                )
                adapter_input = gr.Textbox(
                    label="LoRA Adapter Path / HF Repo (để trống nếu chạy Zero-shot base model)",
                    placeholder="outputs/qwen3_4b_fair512_adapter hoặc username/repo",
                    value="",
                )
                size_slider = gr.Slider(
                    minimum=384,
                    maximum=1024,
                    step=64,
                    value=512,
                    label="Max Image Size (px)",
                )
                run_btn = gr.Button("Trích xuất thông tin", variant="primary")

            with gr.Column(scale=1):
                json_output = gr.Code(language="json", label="Extracted JSON")
                table_output = gr.Dataframe(
                    headers=["Field", "Value"],
                    datatype=["str", "str"],
                    label="Parsed Fields",
                )
                latency_output = gr.Textbox(label="Inference Latency")
                raw_output = gr.Textbox(label="Raw Model Output", lines=4)

        run_btn.click(
            fn=predict_receipt,
            inputs=[img_input, model_dropdown, adapter_input, size_slider],
            outputs=[json_output, table_output, raw_output, latency_output],
        )
    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(share=False)

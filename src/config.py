"""Experiment configuration and model registry for MC-OCR 2021 QLoRA benchmarking."""

from copy import deepcopy
from typing import Any

TARGET_FIELDS: tuple[str, ...] = ("SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST")
DEFAULT_SEED: int = 42
FAIR_IMAGE_SIZE: int = 768
DEFAULT_DRIVE_PROJECT_DIR: str = "/content/drive/MyDrive/mcocr_finetune"

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "qwen3_4b": {
        "hf_id": "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit",
        "display_name": "Qwen3-VL-4B",
        "native_max_image_size": 1024,
        "batch_size": 4,
        "grad_accum": 2,
        "lora_r": 16,
        "lora_alpha": 16,
        "finetune_vision_layers": True,
        "learning_rate": 2e-4,
        "num_train_epochs": 3,
    },
    "qwen25_7b": {
        "hf_id": "unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit",
        "display_name": "Qwen2.5-VL-7B",
        "native_max_image_size": 896,
        "batch_size": 2,
        "grad_accum": 4,
        "lora_r": 16,
        "lora_alpha": 16,
        "finetune_vision_layers": True,
        "learning_rate": 2e-4,
        "num_train_epochs": 3,
    },
    "qwen3_8b": {
        "hf_id": "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
        "display_name": "Qwen3-VL-8B",
        "native_max_image_size": 768,
        "batch_size": 2,
        "grad_accum": 4,
        "lora_r": 16,
        "lora_alpha": 16,
        "finetune_vision_layers": True,
        "learning_rate": 2e-4,
        "num_train_epochs": 3,
    },
}


def get_model_config(model_key: str, fair_mode: bool = True) -> dict[str, Any]:
    """Return a copy of a registered model config with resolved max_image_size."""
    if model_key not in MODEL_REGISTRY:
        valid = ", ".join(sorted(MODEL_REGISTRY.keys()))
        raise ValueError(f"Unknown model_key '{model_key}'. Choose from: {valid}")

    cfg = deepcopy(MODEL_REGISTRY[model_key])
    cfg["model_key"] = model_key
    cfg["fair_mode"] = fair_mode
    cfg["max_image_size"] = FAIR_IMAGE_SIZE if fair_mode else cfg["native_max_image_size"]
    cfg["effective_batch_size"] = cfg["batch_size"] * cfg["grad_accum"]
    return cfg

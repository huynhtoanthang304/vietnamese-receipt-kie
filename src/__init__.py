"""Vietnamese Receipt KIE (MC-OCR 2021) fine-tuning and benchmarking toolkit."""

from .config import (
    DEFAULT_DRIVE_PROJECT_DIR,
    DEFAULT_SEED,
    FAIR_IMAGE_SIZE,
    MODEL_REGISTRY,
    TARGET_FIELDS,
    get_model_config,
)
from .prompts import (
    SYSTEM_PROMPT,
    USER_PROMPT,
    build_conversation,
    build_user_message,
    format_target_json,
    parse_prediction_json,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "TARGET_FIELDS",
    "DEFAULT_SEED",
    "FAIR_IMAGE_SIZE",
    "DEFAULT_DRIVE_PROJECT_DIR",
    "MODEL_REGISTRY",
    "get_model_config",
    "SYSTEM_PROMPT",
    "USER_PROMPT",
    "format_target_json",
    "build_user_message",
    "build_conversation",
    "parse_prediction_json",
]

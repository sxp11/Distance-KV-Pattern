"""Resolve configured project and model paths."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FINALS = {
 "llama2_7b_32k": "budget20_step0060.pt",
 "llama31_8b_128k": "budget20_original_data_step0132.pt",
 "qwen25_7b_128k": "budget20_step0080.pt",
}

def resolve_path(value):
    if value == "project": return str(ROOT)
    if value.startswith("project/"):
        value = str(ROOT / value[len("project/"):])
    elif value.startswith("models/"):
        name = value.split("/", 1)[1]
        variable = {
          "Meta-Llama-3.1-8B-Instruct": "LLAMA31_MODEL_PATH",
          "Qwen2.5-7B-Instruct": "QWEN25_MODEL_PATH",
          "Llama-2-7B-32K-Instruct": "LLAMA2_MODEL_PATH",
          "Meta-Llama-3.1-8B-Instruct-MoA-MHA": "LLAMA31_MOA_MODEL_PATH",
          "Qwen2.5-7B-Instruct-MoA-MHA": "QWEN25_MOA_MODEL_PATH",
        }.get(name)
        value = os.environ.get(variable, "") if variable else ""
        if not value: value = str(Path(os.environ.get("MODELS_ROOT", str(ROOT / "models"))) / name)
    return value

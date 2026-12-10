"""Model adapters (framework interface; docs/architecture.md `ModelAdapter`). Qwen2.5-VL stays in colab/stage4_feasibility.py for now."""
from .base import ModelAdapter, Predictions, answer_forms, answer_table, build_prediction_record

__all__ = ["ModelAdapter", "Predictions", "answer_forms", "answer_table", "build_prediction_record"]

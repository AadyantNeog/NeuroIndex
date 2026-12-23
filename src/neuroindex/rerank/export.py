"""Export the chosen reranker to ONNX, in float32 and int8."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
INPUTS = ["input_ids", "attention_mask", "token_type_ids"]


class LogitsOnly(torch.nn.Module):
    def __init__(self, model) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask,
                          token_type_ids=token_type_ids).logits


def chosen_model() -> Path:
    config = yaml.safe_load((ROOT / "configs" / "stage2.yaml").read_text())
    return ROOT / "data" / "models" / config["model"]


def export(folder: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(
        folder, dtype=torch.float32, attn_implementation="eager").eval()
    sample = tokenizer(["a query", "another longer query"], ["a text", "some longer text here"],
                       padding=True, return_tensors="pt")
    batch, tokens = torch.export.Dim("batch"), torch.export.Dim("tokens", max=512)
    torch.onnx.export(LogitsOnly(model), tuple(sample[k] for k in INPUTS),
                      str(folder / "model.onnx"), input_names=INPUTS, output_names=["logits"],
                      dynamic_shapes=[{0: batch, 1: tokens}] * 3, dynamo=True,
                      external_data=False)
    quantize_dynamic(folder / "model.onnx", folder / "model.int8.onnx",
                     weight_type=QuantType.QInt8, per_channel=True)
    for name in ("model.safetensors", "model.onnx", "model.int8.onnx"):
        print(f"{name:18} {(folder / name).stat().st_size / 1e6:6.1f} MB")


if __name__ == "__main__":
    export(chosen_model())

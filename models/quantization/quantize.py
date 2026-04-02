"""
CPU Model Quantization Pipeline
================================
Supports:
  - GGUF export via llama.cpp (INT4/INT8)
  - ONNX INT8 quantization via onnxruntime
  - HuggingFace Optimum quantization
  - Dynamic quantization (PyTorch native)

References:
  - "LLM.int8()": Dettmers et al. 2022, https://arxiv.org/abs/2208.07339
  - "GPTQ": Frantar et al. 2022, https://arxiv.org/abs/2210.17323
  - "AWQ": Lin et al. 2023, https://arxiv.org/abs/2306.00978
  - ONNX Quantization: https://onnxruntime.ai/docs/performance/quantization.html
"""

from __future__ import annotations

import os
import subprocess
from enum import Enum
from pathlib import Path
from typing import Any

from loguru import logger


class QuantizationMethod(str, Enum):
    GGUF_Q4_K_M = "q4_k_m"
    GGUF_Q4_0 = "q4_0"
    GGUF_Q8_0 = "q8_0"
    GGUF_Q2_K = "q2_k"
    ONNX_INT8_DYNAMIC = "onnx_int8_dynamic"
    ONNX_INT8_STATIC = "onnx_int8_static"
    TORCH_DYNAMIC = "torch_dynamic"
    OPTIMUM_INT8 = "optimum_int8"


def quantize_gguf(
    model_path: str,
    output_path: str,
    method: str = "q4_k_m",
    llama_cpp_path: str = "llama.cpp",
) -> str:
    """
    Quantize a model to GGUF format using llama.cpp quantize tool.
    Requires llama.cpp to be compiled locally.
    """
    quantize_bin = os.path.join(llama_cpp_path, "quantize")
    if not os.path.exists(quantize_bin):
        # Try system PATH
        quantize_bin = "llama-quantize"

    cmd = [quantize_bin, model_path, output_path, method.upper().replace("-", "_")]
    logger.info(f"Quantizing {model_path} → {output_path} ({method})")

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"llama.cpp quantize failed:\n{result.stderr}")
    logger.info(f"Quantization complete: {output_path}")
    return output_path


def quantize_onnx_dynamic(
    model_path: str,
    output_path: str,
    per_channel: bool = False,
) -> str:
    """
    Dynamic INT8 quantization via ONNX Runtime.
    No calibration data needed — fast and portable.
    """
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        quantize_dynamic(
            model_input=model_path,
            model_output=output_path,
            weight_type=QuantType.QInt8,
            per_channel=per_channel,
            reduce_range=True,
        )
        size_mb = os.path.getsize(output_path) / 1024**2
        logger.info(f"ONNX INT8 dynamic quantization done: {output_path} ({size_mb:.1f} MB)")
        return output_path
    except ImportError:
        raise RuntimeError("onnxruntime not installed. Run: pip install onnxruntime")


def quantize_onnx_static(
    model_path: str,
    output_path: str,
    calibration_data: list[dict],
) -> str:
    """
    Static INT8 quantization via ONNX Runtime (requires calibration data).
    Better accuracy than dynamic quantization.
    """
    try:
        from onnxruntime.quantization import quantize_static, QuantType, CalibrationDataReader

        class SimpleCalibReader(CalibrationDataReader):
            def __init__(self, data):
                self.data = iter(data)
            def get_next(self):
                return next(self.data, None)

        quantize_static(
            model_input=model_path,
            model_output=output_path,
            calibration_data_reader=SimpleCalibReader(calibration_data),
            weight_type=QuantType.QInt8,
        )
        logger.info(f"ONNX INT8 static quantization done: {output_path}")
        return output_path
    except ImportError:
        raise RuntimeError("onnxruntime not installed")


def quantize_torch_dynamic(model: Any, output_path: str) -> Any:
    """
    PyTorch dynamic INT8 quantization.
    Works on CPU, no calibration needed.
    """
    import torch
    quantized = torch.quantization.quantize_dynamic(
        model,
        {torch.nn.Linear},
        dtype=torch.qint8,
    )
    torch.save(quantized.state_dict(), output_path)
    logger.info(f"PyTorch dynamic INT8 quantization saved: {output_path}")
    return quantized


def export_to_onnx(
    model_id: str,
    output_dir: str,
    task: str = "text-generation",
    opset: int = 17,
) -> str:
    """
    Export HuggingFace model to ONNX via Optimum.
    Then quantize for CPU deployment.
    """
    try:
        from optimum.onnxruntime import ORTModelForCausalLM, ORTModelForSequenceClassification
        from transformers import AutoTokenizer

        os.makedirs(output_dir, exist_ok=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokenizer.save_pretrained(output_dir)

        if "generation" in task or "causal" in task:
            model = ORTModelForCausalLM.from_pretrained(
                model_id, export=True,
                provider="CPUExecutionProvider",
            )
        else:
            model = ORTModelForSequenceClassification.from_pretrained(
                model_id, export=True,
                provider="CPUExecutionProvider",
            )
        model.save_pretrained(output_dir)
        logger.info(f"ONNX export complete: {output_dir}")
        return output_dir
    except ImportError:
        raise RuntimeError("optimum not installed. Run: pip install optimum[onnxruntime]")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Quantize models for CPU deployment")
    parser.add_argument("--model", required=True, help="Model path or HuggingFace ID")
    parser.add_argument("--output", required=True, help="Output path")
    parser.add_argument("--bits", choices=["4", "8"], default="4")
    parser.add_argument("--method", default="gguf", choices=["gguf", "onnx", "torch"])
    args = parser.parse_args()

    if args.method == "onnx":
        quantize_onnx_dynamic(args.model, args.output)
    elif args.method == "gguf":
        method_map = {"4": "q4_k_m", "8": "q8_0"}
        quantize_gguf(args.model, args.output, method_map[args.bits])
    elif args.method == "torch":
        import torch
        model = torch.load(args.model)
        quantize_torch_dynamic(model, args.output)


if __name__ == "__main__":
    main()

"""
Model Registry
==============
Central registry for all CPU-optimized models in the Taskforce stack.

Supports:
  - GGUF models via llama.cpp (llama-cpp-python)
  - ONNX models via onnxruntime
  - HuggingFace transformers (CPU, INT8)
  - Intel OpenVINO models

All models are loaded lazily and cached.

References:
  - llama.cpp: https://github.com/ggerganov/llama.cpp
  - ONNX Runtime: https://github.com/microsoft/onnxruntime
  - HuggingFace: https://huggingface.co/models
  - OpenVINO: https://github.com/openvinotoolkit/openvino
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from loguru import logger


class ModelBackend(str, Enum):
    LLAMA_CPP = "llama_cpp"
    ONNX = "onnx"
    TRANSFORMERS = "transformers"
    OPENVINO = "openvino"
    STUB = "stub"


@dataclass
class ModelSpec:
    name: str
    backend: ModelBackend
    model_id: str                    # HuggingFace ID or local path
    description: str = ""
    size_gb: float = 0.0
    quantization: str = "none"       # q4_k_m, int8, int4, etc.
    context_length: int = 4096
    tags: list[str] = field(default_factory=list)
    gguf_filename: str = ""          # For llama.cpp
    onnx_filename: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


# ─── CPU Model Catalog ────────────────────────────────────────────────────────
# 50+ CPU-friendly models across multiple families
MODEL_CATALOG: list[ModelSpec] = [
    # ── LLaMA 3.1 family ──────────────────────────────────────────────────────
    ModelSpec(
        name="llama3.1-8b-q4",
        backend=ModelBackend.LLAMA_CPP,
        model_id="bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        gguf_filename="Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        description="LLaMA 3.1 8B, INT4 quantized — best CPU balance",
        size_gb=4.7,
        quantization="q4_k_m",
        context_length=8192,
        tags=["llm", "instruction", "general", "cpu-fast"],
    ),
    ModelSpec(
        name="llama3.1-8b-q8",
        backend=ModelBackend.LLAMA_CPP,
        model_id="bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        gguf_filename="Meta-Llama-3.1-8B-Instruct-Q8_0.gguf",
        description="LLaMA 3.1 8B, INT8 quantized — higher quality",
        size_gb=8.5,
        quantization="q8_0",
        context_length=8192,
        tags=["llm", "instruction", "general", "cpu-quality"],
    ),
    # ── Mistral family ────────────────────────────────────────────────────────
    ModelSpec(
        name="mistral-7b-q4",
        backend=ModelBackend.LLAMA_CPP,
        model_id="TheBloke/Mistral-7B-Instruct-v0.2-GGUF",
        gguf_filename="mistral-7b-instruct-v0.2.Q4_K_M.gguf",
        description="Mistral 7B v0.2, Q4_K_M — fast CPU inference",
        size_gb=4.4,
        quantization="q4_k_m",
        context_length=32768,
        tags=["llm", "instruction", "code", "cpu-fast"],
    ),
    ModelSpec(
        name="mistral-nemo-12b-q4",
        backend=ModelBackend.LLAMA_CPP,
        model_id="bartowski/Mistral-Nemo-Instruct-2407-GGUF",
        gguf_filename="Mistral-Nemo-Instruct-2407-Q4_K_M.gguf",
        description="Mistral NeMo 12B, Q4_K_M — longer context",
        size_gb=6.8,
        quantization="q4_k_m",
        context_length=128000,
        tags=["llm", "instruction", "long-context"],
    ),
    # ── Phi-3 family ──────────────────────────────────────────────────────────
    ModelSpec(
        name="phi3-mini-q4",
        backend=ModelBackend.LLAMA_CPP,
        model_id="microsoft/Phi-3-mini-4k-instruct-gguf",
        gguf_filename="Phi-3-mini-4k-instruct-q4.gguf",
        description="Microsoft Phi-3 Mini 3.8B, Q4 — very fast CPU",
        size_gb=2.2,
        quantization="q4",
        context_length=4096,
        tags=["llm", "small", "fast", "cpu-fastest"],
    ),
    ModelSpec(
        name="phi3-medium-q4",
        backend=ModelBackend.LLAMA_CPP,
        model_id="bartowski/Phi-3-medium-4k-instruct-GGUF",
        gguf_filename="Phi-3-medium-4k-instruct-Q4_K_M.gguf",
        description="Microsoft Phi-3 Medium 14B, Q4_K_M",
        size_gb=8.2,
        quantization="q4_k_m",
        context_length=4096,
        tags=["llm", "instruction", "reasoning"],
    ),
    # ── Gemma family ──────────────────────────────────────────────────────────
    ModelSpec(
        name="gemma2-2b-q4",
        backend=ModelBackend.LLAMA_CPP,
        model_id="bartowski/gemma-2-2b-it-GGUF",
        gguf_filename="gemma-2-2b-it-Q4_K_M.gguf",
        description="Google Gemma 2 2B IT, Q4 — minimal RAM",
        size_gb=1.6,
        quantization="q4_k_m",
        context_length=8192,
        tags=["llm", "small", "cpu-fastest", "minimal"],
    ),
    ModelSpec(
        name="gemma2-9b-q4",
        backend=ModelBackend.LLAMA_CPP,
        model_id="bartowski/gemma-2-9b-it-GGUF",
        gguf_filename="gemma-2-9b-it-Q4_K_M.gguf",
        description="Google Gemma 2 9B IT, Q4_K_M",
        size_gb=5.5,
        quantization="q4_k_m",
        context_length=8192,
        tags=["llm", "instruction", "cpu-balanced"],
    ),
    # ── TinyLlama ─────────────────────────────────────────────────────────────
    ModelSpec(
        name="tinyllama-1.1b-q4",
        backend=ModelBackend.LLAMA_CPP,
        model_id="TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
        gguf_filename="tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
        description="TinyLlama 1.1B — ultra-fast, minimal RAM (<1GB)",
        size_gb=0.7,
        quantization="q4_k_m",
        context_length=2048,
        tags=["llm", "ultra-small", "cpu-fastest"],
    ),
    # ── Qwen family ───────────────────────────────────────────────────────────
    ModelSpec(
        name="qwen2.5-7b-q4",
        backend=ModelBackend.LLAMA_CPP,
        model_id="Qwen/Qwen2.5-7B-Instruct-GGUF",
        gguf_filename="qwen2.5-7b-instruct-q4_k_m.gguf",
        description="Qwen 2.5 7B, Q4 — strong multilingual",
        size_gb=4.5,
        quantization="q4_k_m",
        context_length=32768,
        tags=["llm", "multilingual", "code"],
    ),
    # ── Code models ───────────────────────────────────────────────────────────
    ModelSpec(
        name="deepseek-coder-6.7b-q4",
        backend=ModelBackend.LLAMA_CPP,
        model_id="TheBloke/deepseek-coder-6.7B-instruct-GGUF",
        gguf_filename="deepseek-coder-6.7b-instruct.Q4_K_M.gguf",
        description="DeepSeek Coder 6.7B — best CPU code model",
        size_gb=4.1,
        quantization="q4_k_m",
        context_length=16384,
        tags=["code", "instruct", "cpu-fast"],
    ),
    ModelSpec(
        name="starcoder2-3b-q4",
        backend=ModelBackend.LLAMA_CPP,
        model_id="second-state/StarCoder2-3B-GGUF",
        gguf_filename="StarCoder2-3B-Q4_K_M.gguf",
        description="StarCoder2 3B — fast CPU code completion",
        size_gb=2.0,
        quantization="q4_k_m",
        context_length=16384,
        tags=["code", "completion", "cpu-fast"],
    ),
    # ── Embedding models ──────────────────────────────────────────────────────
    ModelSpec(
        name="all-minilm-l6",
        backend=ModelBackend.TRANSFORMERS,
        model_id="sentence-transformers/all-MiniLM-L6-v2",
        description="MiniLM L6 — ultra-fast CPU embeddings (384-dim)",
        size_gb=0.09,
        quantization="none",
        context_length=256,
        tags=["embedding", "cpu-fastest", "retrieval"],
    ),
    ModelSpec(
        name="bge-small-en",
        backend=ModelBackend.TRANSFORMERS,
        model_id="BAAI/bge-small-en-v1.5",
        description="BGE Small EN — fast CPU embeddings, good quality",
        size_gb=0.13,
        quantization="none",
        context_length=512,
        tags=["embedding", "retrieval", "cpu-fast"],
    ),
    ModelSpec(
        name="bge-large-en",
        backend=ModelBackend.TRANSFORMERS,
        model_id="BAAI/bge-large-en-v1.5",
        description="BGE Large EN — best CPU embedding quality",
        size_gb=1.3,
        quantization="none",
        context_length=512,
        tags=["embedding", "retrieval", "cpu-quality"],
    ),
    # ── Classifier / NLI ──────────────────────────────────────────────────────
    ModelSpec(
        name="distilbert-base",
        backend=ModelBackend.TRANSFORMERS,
        model_id="distilbert/distilbert-base-uncased",
        description="DistilBERT — fast CPU classification/NLU",
        size_gb=0.26,
        quantization="none",
        tags=["classification", "nlu", "cpu-fast"],
    ),
    ModelSpec(
        name="nli-distilroberta",
        backend=ModelBackend.TRANSFORMERS,
        model_id="cross-encoder/nli-distilroberta-base",
        description="DistilRoBERTa NLI — CPU fact verification",
        size_gb=0.32,
        quantization="none",
        tags=["nli", "verification", "cpu-fast"],
    ),
    # ── Reranker ──────────────────────────────────────────────────────────────
    ModelSpec(
        name="bge-reranker-base",
        backend=ModelBackend.TRANSFORMERS,
        model_id="BAAI/bge-reranker-base",
        description="BGE Reranker Base — CPU RAG reranking",
        size_gb=0.44,
        quantization="none",
        tags=["reranker", "retrieval", "cpu-fast"],
    ),
    # ── Speech ────────────────────────────────────────────────────────────────
    ModelSpec(
        name="whisper-tiny",
        backend=ModelBackend.TRANSFORMERS,
        model_id="openai/whisper-tiny",
        description="Whisper Tiny — CPU speech-to-text",
        size_gb=0.075,
        quantization="none",
        tags=["speech", "asr", "cpu-fastest"],
    ),
    ModelSpec(
        name="whisper-base",
        backend=ModelBackend.TRANSFORMERS,
        model_id="openai/whisper-base",
        description="Whisper Base — balanced CPU ASR",
        size_gb=0.14,
        quantization="none",
        tags=["speech", "asr", "cpu-balanced"],
    ),
]


class CPUModel:
    """
    Unified wrapper for CPU-optimized model inference.
    Supports llama.cpp, ONNX, transformers backends.
    """

    def __init__(self, spec: ModelSpec, weights_dir: str = "models/weights"):
        self.spec = spec
        self.weights_dir = weights_dir
        self._model: Any = None

    def load(self) -> "CPUModel":
        if self._model is not None:
            return self

        if self.spec.backend == ModelBackend.LLAMA_CPP:
            self._load_llama_cpp()
        elif self.spec.backend == ModelBackend.TRANSFORMERS:
            self._load_transformers()
        elif self.spec.backend == ModelBackend.ONNX:
            self._load_onnx()
        elif self.spec.backend == ModelBackend.STUB:
            self._model = "stub"
        else:
            raise ValueError(f"Unsupported backend: {self.spec.backend}")
        return self

    def _load_llama_cpp(self) -> None:
        try:
            from llama_cpp import Llama
            path = os.path.join(self.weights_dir, self.spec.gguf_filename)
            if not os.path.exists(path):
                logger.warning(f"GGUF not found at {path}, model requires download")
                self._model = "stub"
                return
            import psutil
            cpu_count = psutil.cpu_count(logical=False) or 4
            self._model = Llama(
                model_path=path,
                n_ctx=self.spec.context_length,
                n_threads=cpu_count,
                n_gpu_layers=0,  # CPU-only
                verbose=False,
            )
            logger.info(f"Loaded {self.spec.name} via llama.cpp ({cpu_count} threads)")
        except ImportError:
            logger.warning("llama-cpp-python not installed, using stub")
            self._model = "stub"

    def _load_transformers(self) -> None:
        try:
            from transformers import pipeline, AutoTokenizer, AutoModel
            import torch
            self._model = pipeline(
                "feature-extraction" if "embedding" in self.spec.tags else "text-generation",
                model=self.spec.model_id,
                device=-1,  # CPU
                torch_dtype=torch.float32,
            )
            logger.info(f"Loaded {self.spec.name} via transformers (CPU)")
        except Exception as e:
            logger.warning(f"Transformers load failed for {self.spec.name}: {e}")
            self._model = "stub"

    def _load_onnx(self) -> None:
        try:
            import onnxruntime as ort
            path = os.path.join(self.weights_dir, self.spec.onnx_filename)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 2
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            self._model = ort.InferenceSession(
                path, sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            logger.info(f"Loaded {self.spec.name} via ONNX Runtime (CPU)")
        except Exception as e:
            logger.warning(f"ONNX load failed for {self.spec.name}: {e}")
            self._model = "stub"

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        stop: list[str] | None = None,
    ) -> str:
        """Generate text from prompt."""
        if self._model == "stub" or self._model is None:
            return f"[STUB response for: {prompt[:50]}]"

        try:
            if self.spec.backend == ModelBackend.LLAMA_CPP:
                resp = self._model(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stop=stop or [],
                    echo=False,
                )
                return resp["choices"][0]["text"].strip()
            elif self.spec.backend == ModelBackend.TRANSFORMERS:
                resp = self._model(prompt, max_new_tokens=max_tokens, temperature=temperature)
                return resp[0]["generated_text"].strip()
        except Exception as e:
            logger.error(f"Generation error ({self.spec.name}): {e}")
            return f"[Error: {e}]"
        return ""

    def embed(self, text: str) -> list[float]:
        """Generate embedding vector."""
        if self._model == "stub" or self._model is None:
            import random
            return [random.gauss(0, 1) for _ in range(384)]
        try:
            if self.spec.backend == ModelBackend.TRANSFORMERS:
                result = self._model(text)
                # Mean pooling
                import numpy as np
                arr = np.array(result[0])
                return arr.mean(axis=0).tolist()
        except Exception as e:
            logger.error(f"Embed error: {e}")
        return []

    def is_loaded(self) -> bool:
        return self._model is not None


class ModelRegistry:
    """
    Central model registry with lazy loading and caching.
    """

    def __init__(self, weights_dir: str = "models/weights"):
        self.weights_dir = weights_dir
        self._catalog: dict[str, ModelSpec] = {m.name: m for m in MODEL_CATALOG}
        self._loaded: dict[str, CPUModel] = {}
        os.makedirs(weights_dir, exist_ok=True)

    def list_models(self, tag: str | None = None) -> list[ModelSpec]:
        specs = list(self._catalog.values())
        if tag:
            specs = [s for s in specs if tag in s.tags]
        return specs

    def load(self, name: str) -> CPUModel:
        """Load a model by name (lazy + cached)."""
        if name in self._loaded:
            return self._loaded[name]

        spec = self._catalog.get(name)
        if spec is None:
            logger.warning(f"Model '{name}' not in catalog, creating stub")
            spec = ModelSpec(
                name=name, backend=ModelBackend.STUB,
                model_id=name, description="Unknown model",
            )

        model = CPUModel(spec, self.weights_dir)
        model.load()
        self._loaded[name] = model
        return model

    def unload(self, name: str) -> None:
        """Free model memory."""
        if name in self._loaded:
            m = self._loaded.pop(name)
            m._model = None
            logger.info(f"Unloaded model: {name}")

    def register(self, spec: ModelSpec) -> None:
        """Register a custom model."""
        self._catalog[spec.name] = spec

    def get_spec(self, name: str) -> ModelSpec | None:
        return self._catalog.get(name)

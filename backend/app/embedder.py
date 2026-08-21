from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

from .lexical import content_tokens


class FeatureHashEmbedder:
    """Small deterministic test double; never selected by production configuration."""

    dimension = 384
    is_real_model = False

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimension
            for token in content_tokens(text):
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                index = int.from_bytes(digest[:4], "little") % self.dimension
                sign = 1 if digest[4] & 1 else -1
                vector[index] += sign
            norm = math.sqrt(sum(value * value for value in vector)) or 1
            vectors.append([value / norm for value in vector])
        return vectors

    def encode_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(texts)

    def encode_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(texts)


class MultilingualOnnxEmbedder:
    """CPU-efficient multilingual E5 encoder backed by ONNX Runtime."""

    is_real_model = True

    def __init__(self, model_name: str, onnx_file: str) -> None:
        import numpy as np
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self._np = np
        model_path = hf_hub_download(repo_id=model_name, filename=onnx_file)
        tokenizer_path = hf_hub_download(repo_id=model_name, filename="tokenizer.json")
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.enable_truncation(max_length=512)
        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
        )
        output_shape = self.session.get_outputs()[0].shape
        self.dimension = int(output_shape[-1])
        self._input_names = {item.name for item in self.session.get_inputs()}
        # Warm both asymmetric E5 routes before latency measurements begin.
        self.encode_queries(["warm multilingual retrieval"])
        self.encode_documents(["warm multilingual passage"])

    def _encode(self, texts: Sequence[str], prefix: str) -> list[list[float]]:
        if not texts:
            return []
        encoded = self.tokenizer.encode_batch([f"{prefix}: {text}" for text in texts])
        max_length = max(len(item.ids) for item in encoded)
        pad_id = self.tokenizer.token_to_id("<pad>") or 1

        input_ids = []
        attention_mask = []
        token_type_ids = []
        for item in encoded:
            padding = max_length - len(item.ids)
            input_ids.append(item.ids + [pad_id] * padding)
            attention_mask.append(item.attention_mask + [0] * padding)
            token_type_ids.append(item.type_ids + [0] * padding)

        values = {
            "input_ids": self._np.asarray(input_ids, dtype=self._np.int64),
            "attention_mask": self._np.asarray(attention_mask, dtype=self._np.int64),
            "token_type_ids": self._np.asarray(token_type_ids, dtype=self._np.int64),
        }
        inputs = {name: values[name] for name in self._input_names if name in values}
        token_embeddings = self.session.run(None, inputs)[0]
        mask = values["attention_mask"][..., None].astype(self._np.float32)
        pooled = (token_embeddings * mask).sum(axis=1) / self._np.clip(mask.sum(axis=1), 1e-9, None)
        pooled /= self._np.clip(self._np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9, None)
        return pooled.tolist()

    def encode_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(texts, "passage")

    def encode_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(texts, "query")


def load_embedder(model_name: str, onnx_file: str):
    return MultilingualOnnxEmbedder(model_name, onnx_file)

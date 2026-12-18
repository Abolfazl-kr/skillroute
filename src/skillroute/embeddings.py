"""Local CPU inference for the quantized multilingual E5 small encoder."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from tokenizers import Padding, Tokenizer, Truncation


class Encoder(Protocol):
    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


class EncoderUnavailable(RuntimeError):
    """The local encoder could not be loaded or used."""


def _session(path: Path) -> Any:
    import onnxruntime as ort  # type: ignore[import-untyped]

    ort.disable_telemetry_events()
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


class LocalE5:
    def __init__(self, directory: Path) -> None:
        root = directory.expanduser()
        tokenizer = root / "tokenizer.json"
        model = root / "model_int8.onnx"
        if not (tokenizer.is_file() and model.is_file()):
            raise EncoderUnavailable(
                f"Expected tokenizer.json and model_int8.onnx in {root}. "
                "See README for the explicit encoder download."
            )
        try:
            self._tokenizer = Tokenizer.from_file(tokenizer).compile()
            self._model = _session(model)
        except Exception as exc:
            raise EncoderUnavailable(f"Cannot load local E5 files in {root}") from exc

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        try:
            for start in range(0, len(texts), 16):
                batch = self._tokenizer.encode_batch(
                    texts[start : start + 16],
                    padding=Padding(pad_id=1, pad_token="<pad>"),
                    truncation=Truncation(max_length=512),
                )
                mask = np.array([item.attention_mask for item in batch], dtype=np.int64)
                inputs = {
                    "input_ids": np.array([item.ids for item in batch], dtype=np.int64),
                    "attention_mask": mask,
                    "token_type_ids": np.zeros_like(mask),
                }
                feed = {
                    item.name: inputs[item.name] for item in self._model.get_inputs()
                }
                hidden = self._model.run(["last_hidden_state"], feed)[0]
                weights = mask[:, :, None]
                pooled = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
                vectors.extend(pooled.tolist())
        except Exception as exc:
            raise EncoderUnavailable("Local E5 inference failed") from exc
        return vectors

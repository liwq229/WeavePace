"""PaliGemma SentencePiece task-text tokenizer for continuous-state WeavePace policies."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import sentencepiece

from weavepace.training.hashing import file_sha256


class TaskTokenizer:
    """Deterministic PaliGemma SentencePiece tokenizer without discretized state tokens."""

    def __init__(self, max_len: int = 200, *, path: str | Path | None = None):
        if path is None:
            path = os.environ.get("WEAVEPACE_TOKENIZER_PATH")
        if path is None:
            path = Path(os.environ.get("WEAVEPACE_DATA_HOME", Path.home() / ".cache/weavepace")) / "paligemma_tokenizer.model"
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"PaliGemma SentencePiece tokenizer not found: {path}")
        self.path = path
        self.sha256 = file_sha256(path)
        self.max_len = max_len
        self.processor = sentencepiece.SentencePieceProcessor(model_proto=path.read_bytes())

    def tokenize(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        cleaned = text.strip().replace("_", " ").replace("\n", " ")
        ids = self.processor.encode(cleaned, add_bos=True) + self.processor.encode("\n")
        if len(ids) > self.max_len:
            raise ValueError(f"Task prompt ({len(ids)} tokens) exceeds max_len={self.max_len}")
        mask = np.arange(self.max_len) < len(ids)
        padded = np.pad(np.asarray(ids, dtype=np.int64), (0, self.max_len - len(ids)))
        return padded, mask

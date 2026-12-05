from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Readiness:
    ready: bool
    missing: tuple[str, ...] = ()


class RecognitionAdapter(ABC):
    """A dataset-specific boundary between uploaded input and a real model."""

    model_id: str

    @abstractmethod
    def readiness(self) -> Readiness: ...

    @abstractmethod
    def predict(self, input_path: Path, mode: str | None = None) -> dict[str, Any]: ...

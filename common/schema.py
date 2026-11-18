# common/schema.py
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Literal, Type, TypeVar

FailureType = Literal[
    "pass",
    "syntax_error",
    "runtime_exception",
    "wrong_output",
    "timeout",
]

T = TypeVar("T")


@dataclass
class SampleRecord:
    task_id: int
    model_size: str          # "0.5B" or "1.5B"
    sample_idx: int       
    prompt: str              # Exact formatted chat prompt sent to the model
    raw_output: str          # Raw completion text from vLLM
    extracted_code: str      # Python code extracted by extract_code()
    passed: bool
    failure_type: FailureType
    error_msg: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SampleRecord":
        return cls(**d)


@dataclass
class PreferencePair:
    task_id: int
    model_size: str                  # "0.5B" or "1.5B"
    pairing_strategy: str            # "nearest" or "random"
    prompt: str                      # Formatted chat prompt (x)
    chosen: str                      # Preferred completion (y_w)
    rejected: str                    # Dispreferred completion (y_l)
    chosen_code: str                 # Extracted code for y_w 
    rejected_code: str               # Extracted code for y_l 
    chosen_sample_idx: int
    rejected_sample_idx: int
    rejected_failure_type: FailureType
    edit_distance: int               #Token-level Levenshtein distance between codes

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PreferencePair":
        return cls(**d)


def write_jsonl(path: str | Path, records: Iterable[SampleRecord | PreferencePair]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path, cls: Type[T]) -> list[T]:
    path = Path(path)
    items: list[T] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(cls.from_dict(json.loads(line)))
    return items
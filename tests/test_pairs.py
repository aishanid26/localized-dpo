# tests/test_pairs.py
from common.schema import SampleRecord
from data_pipeline.build_pairs import build_preference_pairs, token_edit_distance


class _MockTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]


def _make_rec(task_id: int, idx: int, code: str, passed: bool) -> SampleRecord:
    return SampleRecord(
        task_id=task_id,
        model_size="0.5B",
        sample_idx=idx,
        prompt="PROMPT",
        raw_output=code,
        extracted_code=code,
        passed=passed,
        failure_type="pass" if passed else "wrong_output",
    )


def test_token_edit_distance():
    assert token_edit_distance([1, 2, 3], [1, 2, 3]) == 0
    assert token_edit_distance([1, 2, 3], [1, 9, 3]) == 1
    assert token_edit_distance([1, 2], [1, 2, 3, 4]) == 2


def test_nearest_pair_selects_closest_passing():
    tok = _MockTokenizer()
    records = [
        _make_rec(1, 0, "def f(x):\n    y = x * 100 + 999\n    return y", passed=True),
        _make_rec(1, 1, "def f(x):\n    return x + 1", passed=True),
        _make_rec(1, 2, "def f(x):\n    return x - 1", passed=False),
        _make_rec(2, 0, "def g(x): return x", passed=True),
        _make_rec(3, 0, "def h(x): return 0", passed=False),
    ]

    pairs = build_preference_pairs(records, tok, strategy="nearest", seed=42)
    assert len(pairs) == 1
    assert pairs[0].task_id == 1
    assert pairs[0].chosen_sample_idx == 1  # Picked the closest passing sample
    assert pairs[0].edit_distance == 1    
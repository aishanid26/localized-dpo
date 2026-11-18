from evaluation.bootstrap_ci import bootstrap_pass_at_1, paired_bootstrap_diff
from evaluation.eval_harness import filter_mbpp_problems, parse_mbpp_numeric_id


def test_parse_and_filter_mbpp_overlap():
    fake_mbpp_plus = {
        "Mbpp/11": {"prompt": "test problem"},
        "Mbpp/511": {"prompt": "val problem"},
        "Mbpp/601": {"prompt": "train problem"},
    }
    kept, dropped = filter_mbpp_problems(fake_mbpp_plus, {511, 601})
    assert parse_mbpp_numeric_id("Mbpp/601") == 601
    assert list(kept.keys()) == ["Mbpp/11"]
    assert set(dropped) == {"Mbpp/511", "Mbpp/601"}


def test_bootstrap_ci_bounds():
    outcomes = [1] * 60 + [0] * 40
    pt, lo, hi = bootstrap_pass_at_1(outcomes, n_boot=2000, seed=0)
    assert pt == 0.60
    assert 0.45 < lo < pt < hi < 0.75


def test_paired_bootstrap_diff():
    a = {f"t{i}": 1 for i in range(100)}
    b = {f"t{i}": (1 if i < 80 else 0) for i in range(100)}
    pt, lo, hi = paired_bootstrap_diff(a, b, n_boot=2000, seed=0)
    assert abs(pt - 0.20) < 1e-9
    assert lo > 0.0 and hi > lo

import json
from pathlib import Path

import pytest

from evalstats import (bootstrap_ci, difficulty_bands, mcnemar_exact, mean_pass_at_k, mean_pass_hat_k,
                       paired_bootstrap, pass_at_k, pass_hat_k)
from evalstats.cli import main
from evalstats.metrics import wilson_interval

EX = Path(__file__).resolve().parent.parent / "examples"


def test_pass_at_k_known_values():
    assert pass_at_k(5, 2, 2) == pytest.approx(0.7)      # 1 - C(3,2)/C(5,2)
    assert pass_at_k(10, 0, 3) == 0.0
    assert pass_at_k(10, 10, 3) == 1.0
    assert pass_at_k(5, 4, 2) == 1.0                      # fewer than k failures
    assert pass_at_k(7, 3, 1) == pytest.approx(3 / 7)    # k=1 is the plain rate


def test_pass_hat_k_known_values():
    assert pass_hat_k(5, 2, 2) == pytest.approx(0.1)      # C(2,2)/C(5,2)
    assert pass_hat_k(5, 1, 2) == 0.0
    assert pass_hat_k(5, 5, 5) == 1.0


def test_pass_hat_never_exceeds_pass_at():
    for n in range(1, 9):
        for c in range(n + 1):
            for k in range(1, n + 1):
                assert pass_hat_k(n, c, k) <= pass_at_k(n, c, k) + 1e-12


@pytest.mark.parametrize("n,c,k", [(3, 4, 1), (3, -1, 1), (3, 1, 0), (3, 1, 4)])
def test_bad_arguments_rejected(n, c, k):
    with pytest.raises(ValueError):
        pass_at_k(n, c, k)
    with pytest.raises(ValueError):
        pass_hat_k(n, c, k)


def test_mean_over_tasks_skips_short_tasks():
    res = {"a": [True, False, True, True], "b": [True]}
    assert mean_pass_at_k(res, 2) == pass_at_k(4, 3, 2)
    assert mean_pass_hat_k(res, 2) == pass_hat_k(4, 3, 2)
    with pytest.raises(ValueError):
        mean_pass_at_k(res, 5)


def test_bootstrap_ci_brackets_mean_and_is_deterministic():
    vals = [0, 0, 1, 1, 1, 0, 1, 0, 1, 1]
    m, lo, hi = bootstrap_ci(vals)
    assert lo <= m <= hi and (m, lo, hi) == bootstrap_ci(vals)
    assert bootstrap_ci([1, 1, 1, 1]) == (1.0, 1.0, 1.0)


def test_paired_bootstrap_detects_clear_gap_and_null():
    a = [1.0] * 20
    b = [0.0] * 20
    r = paired_bootstrap(a, b)
    assert r["diff"] == 1.0 and r["p_value"] < 0.01
    same = paired_bootstrap([0.5, 0.2, 0.9, 0.4], [0.5, 0.2, 0.9, 0.4])
    assert same["diff"] == 0 and same["p_value"] == 1.0


def test_mcnemar_exact_matches_hand_calculation():
    a = [True] * 8 + [False] + [True] * 5
    b = [False] * 8 + [True] + [True] * 5
    r = mcnemar_exact(a, b)
    assert (r["only_a"], r["only_b"]) == (8, 1)
    assert r["p_value"] == pytest.approx(20 / 512)
    assert mcnemar_exact([True, False], [True, False])["p_value"] == 1.0


def test_wilson_interval_known_value():
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)


def test_difficulty_bands():
    res = {"easy": [True] * 5, "mid": [True, False, True, False, True], "dead": [False] * 5}
    assert difficulty_bands(res) == {"solved": ["easy"], "frontier": ["mid"], "unsolved": ["dead"]}


def test_cli_on_synthetic_file(capsys):
    assert main([str(EX / "synthetic_attempts.json"), "-k", "4"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["tasks"] == 12 and 0 <= out["pass^4"] <= out["pass@4"] <= 1



@pytest.mark.parametrize("kwargs", [
    {"alpha": 0}, {"alpha": 1}, {"n_boot": 0},
])
def test_bootstrap_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        bootstrap_ci([0.2, 0.8], **kwargs)


def test_paired_bootstrap_rejects_invalid_sample_count_and_non_finite():
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [0.0], n_boot=0)
    with pytest.raises(ValueError):
        paired_bootstrap([float("nan")], [0.0])


@pytest.mark.parametrize("successes,n,z", [(-1, 10, 1.96), (11, 10, 1.96), (1, 10, 0)])
def test_wilson_interval_rejects_invalid_inputs(successes, n, z):
    with pytest.raises(ValueError):
        wilson_interval(successes, n, z)

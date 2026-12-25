"""Unit tests for Cohen's kappa, precision/recall/F1, and regression detection."""

import pytest

from evals.metrics import (
    binary_classification_metrics,
    cohens_kappa,
    detect_regressions,
    summarize_cost_delta_pct,
)


def test_cohens_kappa_perfect_agreement():
    assert cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)


def test_cohens_kappa_constant_perfect():
    assert cohens_kappa([1, 1, 1], [1, 1, 1]) == pytest.approx(1.0)


def test_cohens_kappa_partial_agreement():
    # Known example: 8/10 agree, p_e = 0.5*0.5 + 0.5*0.5 = 0.5 => kappa = (0.8-0.5)/0.5 = 0.6
    y_true = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 1, 0, 1, 0, 0, 0, 0]
    assert cohens_kappa(y_true, y_pred) == pytest.approx(0.6)


def test_cohens_kappa_length_mismatch():
    with pytest.raises(ValueError, match="Length mismatch"):
        cohens_kappa([1, 0], [1])


def test_binary_classification_metrics():
    y_true = [1, 1, 0, 0]
    y_pred = [1, 0, 0, 1]
    m = binary_classification_metrics(y_true, y_pred)
    assert (m.tp, m.fp, m.tn, m.fn) == (1, 1, 1, 1)
    assert m.accuracy == pytest.approx(0.5)
    assert m.precision == pytest.approx(0.5)
    assert m.recall == pytest.approx(0.5)
    assert m.f1 == pytest.approx(0.5)
    assert m.cohens_kappa == pytest.approx(0.0)


def test_detect_regressions_and_cost_delta():
    base = [
        {"id": "a", "passed": True, "cost_usd": 0.01},
        {"id": "b", "passed": True, "cost_usd": 0.01},
        {"id": "c", "passed": False, "cost_usd": 0.01},
    ]
    cand = [
        {"id": "a", "passed": True, "cost_usd": 0.01},
        {"id": "b", "passed": False, "cost_usd": 0.02},
        {"id": "c", "passed": True, "cost_usd": 0.01},
    ]
    report = detect_regressions(base, cand)
    assert report.regressed_ids == ["b"]
    assert report.improved_ids == ["c"]
    assert report.still_passing_ids == ["a"]
    assert report.regression_count == 1
    assert report.cost_delta_pct == pytest.approx(33.33, abs=0.01)


def test_summarize_cost_delta_zero_baseline():
    assert summarize_cost_delta_pct(0.0, 0.0) == 0.0
    assert summarize_cost_delta_pct(0.0, 0.01) == 100.0

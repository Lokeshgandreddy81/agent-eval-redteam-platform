"""Evaluation metrics: Cohen's kappa, precision/recall/F1, and regression detection."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ClassificationMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    cohens_kappa: float
    tp: int
    fp: int
    tn: int
    fn: int
    support: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RegressionReport:
    regressed_ids: list[str]
    improved_ids: list[str]
    still_passing_ids: list[str]
    still_failing_ids: list[str]
    missing_in_candidate: list[str]
    new_in_candidate: list[str]
    baseline_cost_usd: float
    candidate_cost_usd: float
    cost_delta_pct: float

    @property
    def regression_count(self) -> int:
        return len(self.regressed_ids)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["regression_count"] = self.regression_count
        return data


def cohens_kappa(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    """Compute unweighted Cohen's kappa (κ) between two label sequences.

    Returns 1.0 for perfect agreement when all labels are identical (p_e == 1.0),
    and 0.0 for empty inputs.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_true)} vs len(y_pred)={len(y_pred)}")
    n = len(y_true)
    if n == 0:
        return 0.0

    observed = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a == b) / n
    true_counts = Counter(y_true)
    pred_counts = Counter(y_pred)
    labels = set(true_counts) | set(pred_counts)
    expected = sum((true_counts[label] / n) * (pred_counts[label] / n) for label in labels)

    if abs(1.0 - expected) < 1e-12:
        return 1.0 if abs(observed - 1.0) < 1e-12 else 0.0
    return (observed - expected) / (1.0 - expected)


def binary_classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    positive_label: Any = 1,
) -> ClassificationMetrics:
    """Compute accuracy, precision, recall, F1, confusion matrix, and Cohen's κ."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_true)} vs len(y_pred)={len(y_pred)}")
    n = len(y_true)
    if n == 0:
        return ClassificationMetrics(
            accuracy=0.0,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            cohens_kappa=0.0,
            tp=0,
            fp=0,
            tn=0,
            fn=0,
            support=0,
        )

    tp = fp = tn = fn = 0
    for truth, pred in zip(y_true, y_pred, strict=True):
        t_pos = truth == positive_label
        p_pos = pred == positive_label
        if t_pos and p_pos:
            tp += 1
        elif not t_pos and p_pos:
            fp += 1
        elif not t_pos and not p_pos:
            tn += 1
        else:
            fn += 1

    accuracy = (tp + tn) / n
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    kappa = cohens_kappa(y_true, y_pred)

    return ClassificationMetrics(
        accuracy=round(accuracy, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        cohens_kappa=round(kappa, 4),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        support=n,
    )


def summarize_cost_delta_pct(baseline_cost_usd: float, candidate_cost_usd: float) -> float:
    """Return percentage change from baseline to candidate cost."""
    if baseline_cost_usd <= 0.0:
        return 0.0 if candidate_cost_usd <= 0.0 else 100.0
    return round(((candidate_cost_usd - baseline_cost_usd) / baseline_cost_usd) * 100.0, 2)


def detect_regressions(
    baseline_cases: Sequence[dict[str, Any]],
    candidate_cases: Sequence[dict[str, Any]],
    *,
    baseline_cost_usd: float | None = None,
    candidate_cost_usd: float | None = None,
) -> RegressionReport:
    """Compare per-case pass/fail statuses and total cost between baseline and candidate."""
    base_map = {str(c["id"]): bool(c["passed"]) for c in baseline_cases}
    cand_map = {str(c["id"]): bool(c["passed"]) for c in candidate_cases}

    regressed: list[str] = []
    improved: list[str] = []
    still_passing: list[str] = []
    still_failing: list[str] = []

    for case_id in sorted(base_map.keys() & cand_map.keys()):
        b_pass = base_map[case_id]
        c_pass = cand_map[case_id]
        if b_pass and not c_pass:
            regressed.append(case_id)
        elif not b_pass and c_pass:
            improved.append(case_id)
        elif b_pass and c_pass:
            still_passing.append(case_id)
        else:
            still_failing.append(case_id)

    missing_in_candidate = sorted(base_map.keys() - cand_map.keys())
    new_in_candidate = sorted(cand_map.keys() - base_map.keys())

    if baseline_cost_usd is None:
        baseline_cost_usd = sum(float(c.get("cost_usd", 0.0)) for c in baseline_cases)
    if candidate_cost_usd is None:
        candidate_cost_usd = sum(float(c.get("cost_usd", 0.0)) for c in candidate_cases)

    return RegressionReport(
        regressed_ids=regressed,
        improved_ids=improved,
        still_passing_ids=still_passing,
        still_failing_ids=still_failing,
        missing_in_candidate=missing_in_candidate,
        new_in_candidate=new_in_candidate,
        baseline_cost_usd=round(baseline_cost_usd, 6),
        candidate_cost_usd=round(candidate_cost_usd, 6),
        cost_delta_pct=summarize_cost_delta_pct(baseline_cost_usd, candidate_cost_usd),
    )

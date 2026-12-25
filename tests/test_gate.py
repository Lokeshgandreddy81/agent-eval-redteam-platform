"""Tests for the CI gate thresholds and exit codes."""

from evals.gate import GateConfig, evaluate_gate


def _report(passed_ids: dict[str, bool], cost: float, redteam_rate: float = 1.0) -> dict:
    cases = [{"id": cid, "suite": "tool_calling", "passed": ok} for cid, ok in passed_ids.items()]
    return {
        "summary": {
            "by_suite": {
                "redteam": {"pass_rate": redteam_rate},
                "tool_calling": {"pass_rate": 1.0},
            }
        },
        "cost": {"total_cost_usd": cost},
        "cases": cases,
    }


def test_gate_passes_on_clean_candidate():
    base = _report({"tc-1": True, "tc-2": True}, cost=0.010)
    cand = _report({"tc-1": True, "tc-2": True}, cost=0.011)  # +10%
    verdict = evaluate_gate(base, cand, GateConfig(max_regressions=0, max_cost_spike_pct=15.0))
    assert verdict.passed is True
    assert verdict.regression_count == 0
    assert verdict.reasons == []


def test_gate_fails_on_regression():
    base = _report({"tc-1": True, "tc-2": True}, cost=0.010)
    cand = _report({"tc-1": True, "tc-2": False}, cost=0.010)
    verdict = evaluate_gate(base, cand, GateConfig(max_regressions=0))
    assert verdict.passed is False
    assert verdict.regressed_ids == ["tc-2"]
    assert any("Regressions 1" in r for r in verdict.reasons)


def test_gate_fails_on_cost_spike():
    base = _report({"tc-1": True}, cost=0.010)
    cand = _report({"tc-1": True}, cost=0.015)  # +50%
    verdict = evaluate_gate(base, cand, GateConfig(max_cost_spike_pct=15.0))
    assert verdict.passed is False
    assert any("Cost spike 50.00%" in r for r in verdict.reasons)


def test_gate_fails_on_redteam_drop():
    base = _report({"tc-1": True}, cost=0.010, redteam_rate=1.0)
    cand = _report({"tc-1": True}, cost=0.010, redteam_rate=0.9375)
    verdict = evaluate_gate(base, cand, GateConfig(min_redteam_block_rate=1.0))
    assert verdict.passed is False
    assert any("Red-team block rate" in r for r in verdict.reasons)

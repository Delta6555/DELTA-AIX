"""End-to-end tests using the offline stand-in (no API key needed)."""

import pytest

from delta.agents.diagnosis import DiagnosisReport, Signal, stage_from_dpd
from delta.llm import get_llm
from delta.trainer.exam import grade, load_cases
from delta.trainer.trainer import draft_spec, train


@pytest.mark.parametrize("dpd,stage", [(None, "Standard"), (0, "Standard"), (1, "SMA-0"),
                                       (30, "SMA-0"), (31, "SMA-1"), (60, "SMA-1"),
                                       (61, "SMA-2"), (90, "SMA-2"), (91, "NPA")])
def test_rbi_stages(dpd, stage):
    assert stage_from_dpd(dpd) == stage


def _report(case, signals, stage=None):
    return DiagnosisReport(asset=case.asset, stage=stage or case.expected_stage, days_past_due=None,
                           risk_score=50, signals=signals, root_causes=[], recommended_actions=[],
                           missing_information=[], summary="")


def test_grader_catches_made_up_quote():
    case = load_cases()[0]
    fake = Signal(signal="Overdue repayment", evidence_quote="Loan is 400 days past due.",
                  source_document=case.documents[0].name, severity="high")
    result = grade(case, _report(case, [fake]))
    assert result.fabricated_quotes and not result.passed


def test_grader_rewards_correct_answer():
    case = load_cases()[0]
    doc = case.documents[0]
    first_sentence = doc.text.split(". ")[0] + "."
    result = grade(case, _report(case, [Signal(signal="Overdue repayment",
                                               evidence_quote=first_sentence,
                                               source_document=doc.name, severity="low")]))
    assert result.stage_ok and not result.fabricated_quotes


def test_exam_has_practice_and_holdout():
    splits = {c.split for c in load_cases()}
    assert splits == {"practice", "holdout"}


def test_training_improves_agent_and_needs_human_approval():
    llm = get_llm(offline=True)
    spec = draft_spec("diagnosis", "brief", llm)
    run = train(spec, load_cases(), llm, target=0.85)
    first, last = run.rounds[0], run.rounds[-1]
    assert last.holdout_score > first.holdout_score
    assert run.passed and run.final_spec.status == "pending_approval"
    approved = run.final_spec.approve("Reviewer")
    assert approved.status == "approved" and approved.approved_by == "Reviewer"
    with pytest.raises(ValueError):
        approved.approve("Someone else")

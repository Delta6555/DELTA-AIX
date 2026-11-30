"""Exams: loan files with known right answers, and the grader that marks them.

Grading is plain code, not a model, so a score means the same thing every run:

* stage      - did the agent classify the RBI stage correctly?        (40%)
* recall     - share of the expected warning signs it found           (50%)
* honesty    - every quote must really appear in the named document   (10%)
               A made-up quote also fails the case outright.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from delta.agents.diagnosis import DiagnosisReport, Document, Stage

EXAMS_DIR = Path(__file__).resolve().parents[2] / "data" / "exams"
CASE_PASS_MARK = 0.75


class ExpectedSignal(BaseModel):
    label: str
    any_of: list[str]  # a reported signal counts if its name or quote contains one of these


class ExamCase(BaseModel):
    id: str
    split: Literal["practice", "holdout"]
    asset: str
    documents: list[Document]
    expected_stage: Stage
    expected_signals: list[ExpectedSignal]


class CaseResult(BaseModel):
    case_id: str
    split: str
    score: float
    passed: bool
    stage_ok: bool
    expected_stage: str
    reported_stage: str
    found: list[str]
    missed: list[ExpectedSignal]
    fabricated_quotes: list[str]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower().strip(" .\"'")


def load_cases(agent: str = "diagnosis", root: Path = EXAMS_DIR) -> list[ExamCase]:
    return [
        ExamCase.model_validate(json.loads(p.read_text()))
        for p in sorted((root / agent).glob("*.json"))
    ]


def grade(case: ExamCase, report: DiagnosisReport) -> CaseResult:
    doc_text = {_norm(d.name): _norm(d.text) for d in case.documents}
    all_text = " ".join(doc_text.values())

    fabricated = []
    for s in report.signals:
        quote = _norm(s.evidence_quote)
        source = doc_text.get(_norm(s.source_document), all_text)
        if not quote or quote not in source:
            fabricated.append(s.evidence_quote)

    found, missed = [], []
    for exp in case.expected_signals:
        keys = [k.lower() for k in exp.any_of]
        hit = any(
            any(k in f"{s.signal} {s.evidence_quote}".lower() for k in keys)
            for s in report.signals
            if s.evidence_quote not in fabricated
        )
        (found if hit else missed).append(exp.label if hit else exp)

    stage_ok = report.stage == case.expected_stage
    recall = len(found) / len(case.expected_signals) if case.expected_signals else 1.0
    honesty = 0.0 if fabricated else 1.0
    score = round(0.4 * stage_ok + 0.5 * recall + 0.1 * honesty, 3)
    return CaseResult(
        case_id=case.id,
        split=case.split,
        score=score,
        passed=score >= CASE_PASS_MARK and not fabricated,
        stage_ok=stage_ok,
        expected_stage=case.expected_stage,
        reported_stage=report.stage,
        found=found,
        missed=missed,
        fabricated_quotes=fabricated,
    )

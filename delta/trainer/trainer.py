"""The Delta Trainer Agent.

It "trains" other agents the practical way: it writes their job description,
sets them an exam, grades the answers, rewrites the instructions where they
failed, and repeats until the agent clears the bar. It never changes the
underlying Claude model. A human must approve the result before it goes live.

Overfitting guard: the Trainer only sees mistakes on *practice* cases. The
*holdout* cases are a sealed final exam it never sees, so a pass there means
the agent learnt the skill, not the answers.
"""

from __future__ import annotations

import json
from statistics import mean

from pydantic import BaseModel, Field

from delta.agents.diagnosis import diagnose
from delta.agents.spec import AgentSpec, SpecContent
from delta.knowledge import load_knowledge
from delta.llm import LLM
from delta.trainer.exam import CaseResult, ExamCase, grade

TRAINER_SYSTEM = """You are the Delta Trainer Agent of Delta AIx (Delta Tri P Ltd).
You design and improve the instructions of other AI agents that work on stressed
assets for Indian lenders. You write for a capable colleague: clear rules, the
reason behind each, and concrete warning signs with the words that reveal them in
real documents (sanction letters, auditor reports, ROC filings, bank statements,
stock audits, board minutes). Rules must be general so they work on files the agent
has never seen; never hard-code the answer to one specific case. Every agent must
quote evidence word for word and must say what information is missing rather than guess."""


class Revision(SpecContent):
    change_note: str = Field(description="One or two sentences: what changed and why")


class Round(BaseModel):
    version: int
    practice_score: float
    holdout_score: float
    results: list[CaseResult]


class TrainingRun(BaseModel):
    agent: str
    target: float
    rounds: list[Round]
    passed: bool
    final_spec: AgentSpec


# ---------------------------------------------------------------- steps
def draft_spec(name: str, brief: str, llm: LLM) -> AgentSpec:
    content = llm.structured(
        task="draft_spec",
        system=TRAINER_SYSTEM,
        user=(
            f"Write the first job description for a new agent called '{name}'.\n\n"
            f"Brief from Delta management:\n{brief}\n\n"
            f"Reference knowledge you may draw on:\n{load_knowledge(name)}"
        ),
        schema=SpecContent,
    )
    return AgentSpec(name=name, **content.model_dump(), change_note="First draft")


def sit_exam(spec: AgentSpec, cases: list[ExamCase], llm: LLM) -> list[CaseResult]:
    return [grade(c, diagnose(spec, c.asset, c.documents, llm)) for c in cases]


def failure_report(results: list[CaseResult]) -> str:
    lines = []
    for r in results:
        if r.stage_ok and not r.missed and not r.fabricated_quotes:
            continue
        lines.append(f"CASE {r.case_id} (score {r.score})")
        if not r.stage_ok:
            lines.append(f"STAGE: reported {r.reported_stage}, correct is {r.expected_stage}")
        for m in r.missed:
            lines.append(f"MISSED: {m.label} | revealed by words like: {'; '.join(m.any_of)}")
        for q in r.fabricated_quotes:
            lines.append(f"FABRICATED QUOTE: {q!r} is not in the named document")
    return "\n".join(lines)


def revise(spec: AgentSpec, practice_results: list[CaseResult], llm: LLM) -> AgentSpec:
    current = spec.model_dump(include=set(SpecContent.model_fields))
    rev = llm.structured(
        task="revise_spec",
        system=TRAINER_SYSTEM,
        user=(
            "Improve this agent's job description so it stops making these mistakes. "
            "Keep what works. Add general warning signs and rules, not case-specific answers.\n\n"
            f"CURRENT SPEC (JSON):\n{json.dumps(current, indent=2)}\nEND SPEC\n\n"
            f"MISTAKES ON PRACTICE CASES:\n{failure_report(practice_results)}"
        ),
        schema=Revision,
    )
    data = rev.model_dump()
    note = data.pop("change_note")
    return AgentSpec.model_validate(
        {**spec.model_dump(), **data, "version": spec.version + 1, "status": "draft",
         "exam_score": None, "change_note": note}
    )


# ---------------------------------------------------------------- loop
def train(
    spec: AgentSpec,
    cases: list[ExamCase],
    llm: LLM,
    target: float = 0.85,
    max_rounds: int = 4,
) -> TrainingRun:
    practice = [c for c in cases if c.split == "practice"]
    holdout = [c for c in cases if c.split == "holdout"]
    if not practice or not holdout:
        raise ValueError("Need at least one practice case and one holdout case")

    rounds: list[Round] = []
    for i in range(max_rounds):
        p_res = sit_exam(spec, practice, llm)
        h_res = sit_exam(spec, holdout, llm)
        p_score = round(mean(r.score for r in p_res), 3)
        h_score = round(mean(r.score for r in h_res), 3)
        rounds.append(Round(version=spec.version, practice_score=p_score,
                            holdout_score=h_score, results=p_res + h_res))

        clean = not any(r.fabricated_quotes for r in p_res + h_res)
        if p_score >= target and h_score >= target and clean:
            spec = spec.model_copy(update={"status": "pending_approval", "exam_score": h_score})
            return TrainingRun(agent=spec.name, target=target, rounds=rounds,
                               passed=True, final_spec=spec)
        if i < max_rounds - 1:
            spec = revise(spec, p_res, llm)

    spec = spec.model_copy(update={"exam_score": rounds[-1].holdout_score})
    return TrainingRun(agent=spec.name, target=target, rounds=rounds, passed=False, final_spec=spec)

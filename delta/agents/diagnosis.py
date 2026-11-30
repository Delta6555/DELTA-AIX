"""The Diagnosis Agent: reads a borrower's file and reports how stressed the asset is."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from delta.agents.spec import AgentSpec
from delta.knowledge import load_knowledge
from delta.llm import LLM

Stage = Literal["Standard", "SMA-0", "SMA-1", "SMA-2", "NPA"]


class Document(BaseModel):
    name: str = Field(description="e.g. 'Sanction letter', 'Auditor report FY25'")
    kind: str = Field(description="borrower | lender | investor | field")
    text: str


class Signal(BaseModel):
    signal: str
    evidence_quote: str = Field(description="Exact words copied from one document")
    source_document: str
    severity: Literal["low", "medium", "high"]


class DiagnosisReport(BaseModel):
    asset: str
    stage: Stage = Field(description="RBI stage from days past due; 'Standard' if not overdue")
    days_past_due: int | None
    risk_score: int = Field(description="0 (healthy) to 100 (failing)")
    signals: list[Signal]
    root_causes: list[str]
    recommended_actions: list[str]
    missing_information: list[str] = Field(description="Documents or facts needed to be sure")
    summary: str


def stage_from_dpd(dpd: int | None) -> Stage:
    """RBI SMA classification for loans, by days past due."""
    if dpd is None or dpd <= 0:
        return "Standard"
    if dpd <= 30:
        return "SMA-0"
    if dpd <= 60:
        return "SMA-1"
    if dpd <= 90:
        return "SMA-2"
    return "NPA"


def render_file(asset: str, documents: list[Document]) -> str:
    parts = [f"Asset: {asset}", ""]
    for d in documents:
        parts += [f"=== {d.name} ({d.kind}) ===", d.text.strip(), ""]
    parts.append(
        "Diagnose this asset. Quote evidence word for word from the documents above "
        "and name the document each quote comes from."
    )
    return "\n".join(parts)


def diagnose(spec: AgentSpec, asset: str, documents: list[Document], llm: LLM) -> DiagnosisReport:
    report = llm.structured(
        task="diagnose",
        system=spec.as_system_prompt(load_knowledge("diagnosis")),
        user=render_file(asset, documents),
        schema=DiagnosisReport,
    )
    # Guard rails that do not depend on the model.
    report.risk_score = max(0, min(100, report.risk_score))
    return report

"""An agent's "job description": what the Trainer Agent writes and improves.

A spec is plain data saved as JSON under `agents/<name>.json`, so every change
to an agent is a reviewable diff in Git.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

AGENTS_DIR = Path(__file__).resolve().parents[2] / "agents"

Status = Literal["draft", "pending_approval", "approved"]


class WatchItem(BaseModel):
    """A warning sign the agent must look for."""

    signal: str = Field(description="Short name, e.g. 'Overdue on term loan'")
    look_for: list[str] = Field(description="Words or phrases in documents that indicate it")
    why_it_matters: str


class SpecContent(BaseModel):
    """The parts of a spec the model writes. Kept separate so it can be a structured output."""

    title: str = Field(description="Designation, e.g. 'Diagnosis Agent'")
    mission: str
    instructions: list[str] = Field(description="Numbered working rules the agent follows")
    never_do: list[str] = Field(description="Hard limits")
    watch_list: list[WatchItem]


class AgentSpec(SpecContent):
    name: str
    version: int = 1
    status: Status = "draft"
    exam_score: float | None = None
    approved_by: str | None = None
    approved_at: str | None = None
    change_note: str = ""

    # ---- persistence -------------------------------------------------
    def path(self, root: Path = AGENTS_DIR) -> Path:
        return root / f"{self.name}.json"

    def save(self, root: Path = AGENTS_DIR) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        p = self.path(root)
        p.write_text(json.dumps(self.model_dump(), indent=2, ensure_ascii=False) + "\n")
        return p

    @classmethod
    def load(cls, name: str, root: Path = AGENTS_DIR) -> "AgentSpec":
        return cls.model_validate_json((root / f"{name}.json").read_text())

    # ---- lifecycle ---------------------------------------------------
    def approve(self, approver: str) -> "AgentSpec":
        if self.status != "pending_approval":
            raise ValueError(f"{self.name} v{self.version} is '{self.status}', not pending approval")
        return self.model_copy(
            update={
                "status": "approved",
                "approved_by": approver,
                "approved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )

    def as_system_prompt(self, knowledge: str = "") -> str:
        lines = [f"You are the {self.title} of Delta AIx (Delta Tri P Ltd).", "", self.mission, ""]
        lines.append("How you work:")
        lines += [f"{i}. {rule}" for i, rule in enumerate(self.instructions, 1)]
        lines += ["", "Never:"] + [f"- {rule}" for rule in self.never_do]
        lines += ["", "Warning signs to check in every file:"]
        for w in self.watch_list:
            lines.append(f"- {w.signal}: look for {', '.join(w.look_for)}. {w.why_it_matters}")
        if knowledge:
            lines += ["", "Reference knowledge:", knowledge]
        return "\n".join(lines)

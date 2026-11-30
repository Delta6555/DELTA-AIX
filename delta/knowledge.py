"""Knowledge packs: reference notes each agent reads (data/knowledge/<agent>.md)."""

from pathlib import Path

KNOWLEDGE_DIR = Path(__file__).resolve().parents[1] / "data" / "knowledge"


def load_knowledge(agent: str) -> str:
    p = KNOWLEDGE_DIR / f"{agent}.md"
    return p.read_text() if p.exists() else ""

"""Command line for the Delta agents.

    python -m delta train diagnosis            # draft (if new), examine, improve
    python -m delta approve diagnosis --by "Name"
    python -m delta diagnose data/exams/diagnosis/p1-sunrise-textiles.json
    python -m delta show diagnosis

Add --offline to any command to run without an API key.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from delta.agents.diagnosis import Document, diagnose
from delta.agents.spec import AGENTS_DIR, AgentSpec
from delta.llm import get_llm
from delta.trainer.exam import ExamCase, load_cases
from delta.trainer.trainer import draft_spec, train

BRIEFS = {
    "diagnosis": (
        "Read a borrower's complete file (lender, borrower, investor and field documents) and "
        "diagnose how stressed the asset is: the RBI stage, every early warning sign with "
        "word-for-word evidence, the likely root causes, the next actions for the lender, and "
        "what information is missing. The report goes to bank credit officers, so it must be "
        "factual, short and cite its sources."
    ),
}


def cmd_train(a) -> int:
    llm = get_llm(a.offline)
    p = AGENTS_DIR / f"{a.agent}.json"
    if p.exists():
        spec = AgentSpec.load(a.agent)
        print(f"Loaded {a.agent} v{spec.version} ({spec.status})")
    else:
        spec = draft_spec(a.agent, BRIEFS[a.agent], llm)
        print(f"Drafted {a.agent} v1")
    run = train(spec, load_cases(a.agent), llm, target=a.target, max_rounds=a.rounds)
    for r in run.rounds:
        print(f"  v{r.version}: practice {r.practice_score:.0%}  final exam {r.holdout_score:.0%}")
    run.final_spec.save()
    verdict = "PASSED, waiting for human approval" if run.passed else "did not reach the target"
    print(f"{a.agent} v{run.final_spec.version} {verdict}. Saved to {run.final_spec.path()}")
    return 0 if run.passed else 1


def cmd_approve(a) -> int:
    spec = AgentSpec.load(a.agent).approve(a.by)
    spec.save()
    print(f"{a.agent} v{spec.version} approved by {spec.approved_by}")
    return 0


def cmd_diagnose(a) -> int:
    spec = AgentSpec.load("diagnosis")
    if spec.status != "approved" and not a.allow_unapproved:
        print("The Diagnosis Agent is not approved yet. Approve it, or pass --allow-unapproved.")
        return 2
    data = json.loads(Path(a.file).read_text())
    docs = [Document.model_validate(d) for d in data["documents"]]
    report = diagnose(spec, data["asset"], docs, get_llm(a.offline))
    print(report.model_dump_json(indent=2))
    return 0


def cmd_show(a) -> int:
    spec = AgentSpec.load(a.agent)
    print(f"{spec.title} v{spec.version} [{spec.status}]  exam score: {spec.exam_score}")
    print(spec.as_system_prompt())
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="delta")
    ap.add_argument("--offline", action="store_true", default=None,
                    help="use the offline stand-in instead of Claude")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train"); t.add_argument("agent", choices=BRIEFS)
    t.add_argument("--target", type=float, default=0.85); t.add_argument("--rounds", type=int, default=4)
    t.set_defaults(fn=cmd_train)

    ap_ = sub.add_parser("approve"); ap_.add_argument("agent"); ap_.add_argument("--by", required=True)
    ap_.set_defaults(fn=cmd_approve)

    d = sub.add_parser("diagnose"); d.add_argument("file")
    d.add_argument("--allow-unapproved", action="store_true"); d.set_defaults(fn=cmd_diagnose)

    s = sub.add_parser("show"); s.add_argument("agent"); s.set_defaults(fn=cmd_show)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

# Delta AIx

**AI agents that make stressed assets perform, paid only on results.**
Delta AIx is the agentic AI platform of Delta Tri P Ltd.

## What is here

| Part | What it does |
|---|---|
| `delta/trainer/` | **Delta Trainer Agent**: writes another agent's job description, sets it an exam, grades it, rewrites its instructions where it failed, and repeats until it clears the bar. |
| `delta/agents/diagnosis.py` | **Diagnosis Agent**, the first trainee: reads a borrower's file and reports the RBI stage, early warning signs with word-for-word evidence, root causes, next actions and missing information. |
| `data/knowledge/` | Knowledge packs each agent reads (RBI SMA stages, early warning signs, document types). |
| `data/exams/` | Exam cases: sample loan files with known right answers. `practice` cases teach; `holdout` cases are a sealed final exam the Trainer never sees. |
| `agents/` | Trained agent specs (JSON), versioned and approved like code. |

All sample companies and figures in `data/exams/` are made up for testing.

## How training works

1. **Draft**: the Trainer writes the agent's mission, rules, hard limits and watch list.
2. **Exam**: the agent diagnoses every practice and holdout case.
3. **Grade** (plain code, not AI): stage correct (40%), warning signs found (50%), and honesty (10%). Any quote that is not really in the document fails the case.
4. **Improve**: the Trainer sees only the practice mistakes and rewrites the spec.
5. **Repeat** until both practice and holdout scores reach the target (default 85%).
6. **Human approval**: the spec is saved as `pending_approval`. It cannot run on live files until a reviewer approves it.

"Training" here means improving the agent's instructions and knowledge. The underlying Claude model is not retrained.

## Run it

```bash
pip install -e ".[dev]"

# Offline: no API key, uses a simple rule-based stand-in to prove the plumbing
python -m delta --offline train diagnosis
python -m delta approve diagnosis --by "Your Name"
python -m delta --offline diagnose data/exams/diagnosis/h1-deccan-polymers.json

# With Claude (Claude Opus 5.5 by default; set DELTA_MODEL to change)
export ANTHROPIC_API_KEY=...
python -m delta train diagnosis

pytest
```

Offline scores show the pipeline works. They say nothing about how good the real agent is: run the
training with an API key to get real scores.

## Operating model

AI builds and runs the system. Delta's AI engineers police accuracy: they review every pull request,
approve every agent version before it goes live, and spot-check diagnosis reports.

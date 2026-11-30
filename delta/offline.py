"""Deterministic stand-in for Claude, so the whole pipeline runs with no API key.

It is deliberately simple. It is NOT a model of how good the real agents are;
it only proves the plumbing works: specs drive behaviour, the grader catches
gaps, and revisions close them.
"""

from __future__ import annotations

import json
import re

from delta.agents.diagnosis import DiagnosisReport, Signal, stage_from_dpd
from delta.agents.spec import SpecContent, WatchItem
from delta.trainer.trainer import Revision

_WATCH_LINE = re.compile(r"^- (?P<signal>[^:]+): look for (?P<keys>.+?)\. ", re.M)
_DPD = re.compile(r"(\d+)\s+days\s+past\s+due|overdue\s+(?:by|for)\s+(\d+)\s+days", re.I)
_DOC = re.compile(r"^=== (?P<name>.+?) \((?P<kind>\w+)\) ===\n(?P<body>.*?)(?=^=== |\Z)", re.M | re.S)

STARTER = SpecContent(
    title="Diagnosis Agent",
    mission=(
        "Read every document in a borrower's file and tell the lender, with evidence, "
        "how stressed the asset is and what to do next."
    ),
    instructions=[
        "Classify the RBI stage from days past due.",
        "Quote evidence word for word and name its document.",
        "List what is missing instead of guessing.",
    ],
    never_do=["Invent a fact, figure or quote.", "Give legal advice."],
    watch_list=[
        WatchItem(signal="Overdue repayment", look_for=["days past due", "overdue"],
                  why_it_matters="Sets the SMA stage."),
        WatchItem(signal="Cheque bounces", look_for=["returned unpaid", "bounced"],
                  why_it_matters="Shows a cash shortfall."),
    ],
)


class OfflineLLM:
    def structured(self, *, task, system, user, schema):
        if task == "diagnose":
            return self._diagnose(system, user)
        if task == "draft_spec":
            return STARTER.model_copy(deep=True)
        if task == "revise_spec":
            return self._revise(user)
        raise ValueError(f"OfflineLLM has no handler for task '{task}'")

    # -- diagnosis: scan sentences for the spec's watch-list words ------
    def _diagnose(self, system: str, user: str) -> DiagnosisReport:
        watch = [(m["signal"], [k.strip() for k in m["keys"].split(",")])
                 for m in _WATCH_LINE.finditer(system)]
        asset = user.splitlines()[0].removeprefix("Asset: ").strip()

        dpd, signals = None, []
        for doc in _DOC.finditer(user):
            for sentence in re.split(r"(?<=[.;])\s+", doc["body"].strip()):
                if m := _DPD.search(sentence):
                    dpd = max(dpd or 0, int(m.group(1) or m.group(2)))
                for name, keys in watch:
                    if any(k.lower() in sentence.lower() for k in keys) and \
                            not any(s.signal == name for s in signals):
                        signals.append(Signal(signal=name, evidence_quote=sentence,
                                              source_document=doc["name"], severity="medium"))
        stage = stage_from_dpd(dpd)
        return DiagnosisReport(
            asset=asset, stage=stage, days_past_due=dpd,
            risk_score=min(100, 10 * len(signals) + {"Standard": 0, "SMA-0": 10, "SMA-1": 25,
                                                     "SMA-2": 40, "NPA": 60}[stage]),
            signals=signals, root_causes=[], recommended_actions=[],
            missing_information=[], summary=f"{len(signals)} warning signs; stage {stage}.",
        )

    # -- revision: turn each MISSED line into a new watch-list item -----
    def _revise(self, user: str) -> Revision:
        spec_json = user.split("CURRENT SPEC (JSON):\n", 1)[1].split("\nEND SPEC", 1)[0]
        spec = SpecContent.model_validate(json.loads(spec_json))
        known = {w.signal for w in spec.watch_list}
        added = []
        for m in re.finditer(r"^MISSED: (.+?) \| revealed by words like: (.+)$", user, re.M):
            label, keys = m.group(1), [k.strip() for k in m.group(2).split(";")]
            if label not in known:
                spec.watch_list.append(WatchItem(signal=label, look_for=keys,
                                                 why_it_matters="Early warning sign."))
                known.add(label)
                added.append(label)
        return Revision(**spec.model_dump(),
                        change_note=f"Added warning signs: {', '.join(added) or 'none'}.")

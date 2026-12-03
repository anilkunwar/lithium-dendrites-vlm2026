"""Critic: a fast Qwen call without thinking reads the ledger (hypotheses, code verdicts, measured numbers) and the
theorist's summary, and looks for the weakest claims. Its targets are checked to exist; a "revise" verdict with
a high-severity issue sends the theorist back for one more round (see run_case.py)."""

from __future__ import annotations

import json
from typing import List, Literal

from pydantic import BaseModel, ConfigDict, Field


class Issue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: str = Field(max_length=16, description="hypothesis id (H..) or 'summary'")
    kind: Literal["unsupported_claim", "contradicts_measurement", "unit_or_scale", "overreach", "missing_rival",
                  "weak_test", "artifact_ignored", "other"]
    severity: Literal["low", "medium", "high"]
    explanation: str = Field(max_length=400)
    cites: List[str] = Field(max_length=8, description="probe ids (M..) that show the problem")


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    issues: List[Issue] = Field(max_length=10)
    weakest: str = Field(max_length=400, description="the single weakest claim and why")
    verdict: Literal["accept", "revise"]


PROMPT = """You review an analysis of a phase-field simulation of lithium electrodeposition (units: um, ms; c
normalized by the bulk value; current density A/m^2; field V/m). Hypotheses were tested by code: verdict
"supported" or "refuted" is the outcome of the stated test on the measured fields, "untestable" means the
quantity could not be measured; "preregistered": false means the test was written after its number was seen.

Hypotheses and tests:
{ledger}

Measurements cited (probe id: probe, args -> result):
{probes}

Artefact checks of the frames: {artifacts}

Theorist's summary: {summary}

Find problems: claims in the summary that no supported test backs, a summary that contradicts a refuted test,
tests too weak to separate rival mechanisms (e.g. a threshold any outcome passes), wrong units or scales,
explanations that ignore artefact flags, events explained by a single mechanism. Be specific and cite probe ids.
Verdict "revise" only if at least one issue is high severity. Write the text fields in {lang}."""


def review(qwen, model, rows, lab, summary, artifacts, lang="English"):
    ledger = "\n".join(
        f"  {r['id']} events {r['event_ids']} mechanism {r['mechanism']}: {r['statement']} | test "
        f"{r['test']['probe']}({json.dumps(r['test']['args'])}).{r['test']['key']} {r['test']['op']} "
        f"{r['test_result'].get('rhs')} (measured {r['test_result'].get('lhs')}) -> {r['verdict']}, "
        f"preregistered {r['preregistered']}" for r in rows)
    by_id = {rec["id"]: rec for rec in lab.log}
    cited = ({c for r in rows for c in r["cites"]} | {r["test_result"].get("lhs_id") for r in rows}
             | {r["test_result"].get("rhs_id") for r in rows})
    cited = sorted((c for c in cited if c in by_id), key=lambda s: int(s[1:]))
    probes = "\n".join(f"  {i}: {by_id[i]['probe']}({json.dumps(by_id[i]['args'])}) -> {json.dumps(by_id[i]['result'])}"
                       for i in cited if i in by_id)
    prompt = PROMPT.format(ledger=ledger or "  (none)", probes=probes or "  (none)", artifacts=json.dumps(artifacts),
                           summary=summary, lang=lang)
    ans, _ = qwen.ask(model, prompt, [], Review, think=False, tag="critic", num_predict=4096)
    if ans is None:
        return None, []
    known = {r["id"] for r in rows} | {"summary"}
    ids = lab.ids()
    problems = [f"issue target {i.target} unknown" for i in ans.issues if i.target not in known]
    problems += [f"issue cites unknown {c}" for i in ans.issues for c in i.cites if c not in ids]
    return ans, problems

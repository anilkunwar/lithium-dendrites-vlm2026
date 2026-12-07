"""Theorist: a Qwen thinking model explains the verified events with competing mechanisms.

It measures with the probes (tool calls), then submits hypotheses. Each hypothesis carries a test that code runs:
a probe, the number to read from its result, and a comparison stated in advance. Code, not Qwen, gives the
verdict (supported / refuted / untestable). `preregistered` records whether Qwen had already run the exact probe
call of the test before submitting it (a test written after seeing its number is weaker evidence).
Every event must get at least two hypotheses with different mechanisms, so one explanation is always tested
against a rival.
"""

from __future__ import annotations

import collections
import json
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from probes import PROBES, evaluate_test
from qwen_client import b64, submit_tool

Mechanism = Literal["ion_depletion", "field_focusing", "reaction_noise", "capillary_smoothing", "tip_competition",
                    "kinetic_limitation", "numerical_artifact", "other"]


class Ref(BaseModel):
    model_config = ConfigDict(extra="forbid")
    probe: str
    args: Dict[str, Any]
    key: str


class Test(BaseModel):
    model_config = ConfigDict(extra="forbid")
    probe: str = Field(description="probe name")
    args: Dict[str, Any] = Field(description="probe arguments")
    key: str = Field(description="numeric key of the probe result")
    op: Literal["<", ">", "<=", ">=", "between"]
    value: Optional[float] = Field(default=None, description="threshold (or use rhs, or low/high with between)")
    low: Optional[float] = None
    high: Optional[float] = None
    rhs: Optional[Ref] = Field(default=None, description="compare with another probe result instead of value")
    factor: Optional[float] = Field(default=None, description="multiplies rhs")


class Hypothesis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(max_length=8, description="H1, H2, ...")
    event_ids: List[str]
    mechanism: Mechanism
    statement: str = Field(max_length=300, description="the causal claim, one or two sentences")
    prediction: str = Field(max_length=300, description="what must be measured if the claim is true, in words")
    test: Test
    cites: List[str] = Field(max_length=10, description="probe ids (M..) that motivated the hypothesis")


class Theory(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hypotheses: List[Hypothesis] = Field(max_length=24)
    summary: str = Field(max_length=1500, description="the growth story of this case, citing H and M ids")
    open_questions: List[str] = Field(max_length=6)


MECHANISMS = """ion_depletion: Li+ is used up ahead of the front; protrusions reach fresher electrolyte (diffusion-limited
  instability). field_focusing: the electric field / current concentrates at tips. reaction_noise: the frozen random
  Butler-Volmer rate field xi (amplitude Noise) seeds where tips start. capillary_smoothing: interface energy (kappa,
  L1o) flattens short wavelengths or blunts tips. tip_competition: a leading tip shields its neighbours from current
  and ions. kinetic_limitation: growth set by the reaction rate, not transport (front stays flat).
  numerical_artifact: a feature caused by the numerics (ion pile-up, diffuse interface, bounds), not physics."""

PROMPT = """You are an electrochemist explaining a phase-field simulation of lithium electrodeposition. Electrode at
x = 0 (left), lithium grows towards +x; domain {Lx:g} x {Ly:g} um; time in ms; c is the Li+ concentration
normalized by the bulk value c_0 (c = 1 at the right boundary), pot the electric potential (V), eta the phase
(1 metal, 0 electrolyte).

Parameters of this case (params.json): {params}
Template constants: {consts}

Frames (index: time); you may use any frame index from 0 to {last}:
{table}

Morphology from code (step1 class and metrics per shown frame):
{morph}

Events seen by the vision model and checked by code:
{events}

{images_note}
Candidate mechanisms:
{mechanisms}

Task. Measure with the probes (tool calls) and explain the events {focus}. For each of these give at least two
hypotheses with DIFFERENT mechanisms (a claim and its rival); one hypothesis may cover several events. Other
events are context; you may explain them too. Each hypothesis must state a test that code will
run: one probe call, a numeric key of its result, and a comparison (e.g. tip_environment ... key E_ratio op > value
1.5, or key depletion_tip op > rhs depletion_valley). A good test is one whose outcome would differ between the
rival hypotheses. Prefer tests you state before measuring them; tests built from numbers you already saw count less.
Cite the probe ids (M..) you used. Treat refuted events as not having happened. When ready, call submit_theory.
Write the text fields in {lang}.{extra}"""


STATUS_RANK = {"verified": 0, "partial": 1, "unverifiable": 2}


def focus_events(events, max_events):
    """The events the theorist must explain: not refuted, verified first, then partial, unverifiable; within a
    status by confidence, then by frame."""
    kept = [e for e in events if e["status"] != "refuted"]
    kept.sort(key=lambda e: (STATUS_RANK.get(e["status"], 3), -e.get("confidence", 0), e["frame_used"]))
    return [e["id"] for e in kept[:max_events]]


def check_theory(case, lab, ev_ids, focus):
    def check(th):
        problems = []
        cover = collections.defaultdict(set)
        ids = lab.ids()
        for h in th.hypotheses:
            for e in h.event_ids:
                if e not in ev_ids:
                    problems.append(f"{h.id}: unknown event {e}")
                cover[e].add(h.mechanism)
            if h.test.probe not in PROBES:
                problems.append(f"{h.id}: unknown probe {h.test.probe}")
            if h.test.rhs and h.test.rhs.probe not in PROBES:
                problems.append(f"{h.id}: unknown rhs probe {h.test.rhs.probe}")
            bad = [c for c in h.cites if c not in ids]
            if bad:
                problems.append(f"{h.id}: cites unknown probe ids {bad}")
        lacking = [f"{e} ({', '.join(sorted(cover[e])) or 'none'})" for e in focus if len(cover[e]) < 2]
        if lacking:
            problems.append("events still needing a rival hypothesis with a different mechanism (mechanisms so far): "
                            + "; ".join(lacking))
        return problems
    return check


def theorize(qwen, case, lab, model, events, shown, think=True, images=True, lang="English", extra="",
             temperature=None, seed=None, max_calls=40, tag="theorist", max_events=6):
    """Returns (answer or None, thinking texts, focus event ids)."""
    kept = [e for e in events if e["status"] != "refuted"]
    ev_ids = {e["id"] for e in kept}
    focus = focus_events(events, max_events)
    ev_text = "\n".join(
        f"  {e['id']} [{e['status']}] {e['type']} at frame {e['frame_used']} (t = {case.times[e['frame_used']]:.6g} ms), "
        f"x = {e['x_um']:.1f} um, y = {e['y_um']:.1f} um: {e['description']} (code: {e['reason']})" for e in events)
    morph = "\n".join(f"  frame {i}: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                                     for k, v in case.morphology(i).items()}) for i in shown)
    consts = {k: v for k, v in case.consts.items() if k in ("Dl", "De", "S1o", "S2o", "L2o", "c_s", "c_0", "RT",
                                                          "Faraday", "alpha", "molar_vol")}
    imgs = []
    note = ""
    if images:
        key = [shown[len(shown) // 2], shown[-1]]
        for i in key:
            imgs += [case.render(i, v, size=384) for v in ("eta", "c", "pot")]
        note = ("Images: for frames " + ", ".join(str(i) for i in key) + " in that order, three images each: eta, c "
                "(viridis, 0 to max(1.2, 99.5th percentile)), pot (viridis, min to max). y is up, the electrode on the left.\n")
    prompt = PROMPT.format(Lx=case.domain_um[0], Ly=case.domain_um[1], params=json.dumps(case.params),
                           consts=json.dumps(consts), last=len(case) - 1, table=case.frame_table(shown), morph=morph,
                           events=ev_text or "  (none)", images_note=note, mechanisms=MECHANISMS,
                           focus=", ".join(focus) or "(none)", lang=lang, extra=("\n\n" + extra) if extra else "")
    messages = [{"role": "user", "content": prompt, **({"images": b64(imgs)} if imgs else {})}]
    tools = lab.tools() + [submit_tool("submit_theory", Theory, "Submit the hypotheses with their tests.")]
    dispatch = lambda name, args: lab.call(name, args, source=tag)
    answer, thoughts = qwen.session(model, messages, tools, dispatch, "submit_theory", Theory, think=think,
                                    max_calls=max_calls, check=check_theory(case, lab, ev_ids, focus), tag=tag,
                                    temperature=temperature, seed=seed)
    return answer, thoughts, focus


def judge(lab, theory, tag):
    """Run every hypothesis test; returns the ledger rows."""
    rows = []
    for h in theory.hypotheses:
        t = h.test.model_dump()
        pre = not lab.find(t["probe"], t["args"], source=tag)
        passed, rec = evaluate_test(lab, t)
        verdict = "untestable" if passed is None else ("supported" if passed else "refuted")
        rows.append({**h.model_dump(), "verdict": verdict, "preregistered": pre, "test_result": rec})
    return rows


def standing(rows):
    """Per event: mechanisms whose tests passed / failed."""
    out = collections.defaultdict(lambda: {"supported": [], "refuted": [], "untestable": []})
    for r in rows:
        for e in r["event_ids"]:
            out[e][r["verdict"]].append(r["mechanism"])
    return {e: {k: sorted(set(v)) for k, v in d.items()} for e, d in out.items()}


def agreement(standings):
    """Self-consistency over several theorist samples: per event, the share of samples whose set of supported
    mechanisms equals the most common set."""
    events = sorted({e for s in standings for e in s})
    out = {}
    for e in events:
        sets = [tuple(s.get(e, {}).get("supported", [])) for s in standings]
        common, n = collections.Counter(sets).most_common(1)[0]
        out[e] = {"majority_supported": list(common), "agreement": n / len(sets), "samples": len(sets)}
    return out

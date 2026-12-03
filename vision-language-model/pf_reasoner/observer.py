"""Observer: Qwen3-VL (instruct, no thinking) watches the eta frames in time order and reports grounded events;
code then checks every event against the npy fields.

Each event names a frame and a point (x, y in 0..1000 of the image, origin top-left). Verification by type:
  tip_emergence     a tip lies near the point at that frame, and none did at the previous frame shown
  tip_splitting     more tips near the point than at the previous frame shown
  tip_merging       fewer tips near the point than at the previous frame shown
  tip_shielding     a tip near the point, slower than half the leading tip until the next frame shown
  detachment        deposit not attached to the electrode near the point
  planar_front      step1 class uniform at that frame
  front_roughening  step1 class not uniform at that frame
  numerical_artifact artifact_check raises a flag and the point is near the flagged region
  side_branch, other  unverifiable by code (kept, marked as such)
An event whose point is far from the interface is refused for all interface types.
"""

from __future__ import annotations

from typing import List, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

EventType = Literal["tip_emergence", "tip_splitting", "tip_merging", "tip_shielding", "side_branch", "detachment",
                    "planar_front", "front_roughening", "numerical_artifact", "other"]
INTERFACE_TYPES = {"tip_emergence", "tip_splitting", "tip_merging", "tip_shielding", "side_branch", "detachment"}


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(max_length=8, description="E1, E2, ...")
    type: EventType
    frame: int = Field(description="frame index from the frame table where the event is first visible")
    x: float = Field(ge=0, le=1000, description="image x, 0 = left edge (electrode), 1000 = right edge")
    y: float = Field(ge=0, le=1000, description="image y, 0 = top edge, 1000 = bottom edge")
    description: str = Field(max_length=200, description="one sentence")
    confidence: int = Field(ge=1, le=5)


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    events: List[Event] = Field(max_length=12)
    narrative: str = Field(max_length=800, description="how the deposit evolves, in time order, citing event ids")


def lenient(data):
    """Keep the valid events of an answer (clipped to the schema already) and number them E1, E2, ...
    Returns (Observation or None, error text listing what was dropped)."""
    if not isinstance(data, dict) or not isinstance(data.get("events"), list):
        return None, "missing events list"
    kept, dropped = [], []
    for k, e in enumerate(data["events"]):
        try:
            kept.append(Event.model_validate({**e, "id": "E0"} if isinstance(e, dict) else e))
        except ValidationError as err:
            dropped.append(f"event {k + 1}: {str(err).splitlines()[1:3]}")
    for k, e in enumerate(kept, 1):
        e.id = f"E{k}"
    try:
        obs = Observation(events=kept, narrative=str(data.get("narrative", ""))[:800])
    except ValidationError as err:
        return None, str(err)[:1500]
    return obs, ("; ".join(dropped) or None)


PROMPT = """You are watching a phase-field simulation of lithium electrodeposition. Each image is the order parameter
eta on the whole domain (viridis colors, fixed range: yellow = lithium metal eta = 1, dark purple = electrolyte
eta = 0). The electrode is the left edge; lithium deposits there and grows to the right. The domain is
{Lx:g} um wide (x) and {Ly:g} um high (y).

The {n} images are frames of ONE simulation in time order:
{table}

Report every distinct event you can see, at the frame where it first appears:
tip_emergence (a protrusion grows out of the front), tip_splitting (a tip divides), tip_merging (two fingers join),
tip_shielding (a finger stops advancing behind its neighbours), side_branch, detachment (deposit separated from the
electrode), planar_front (the front is flat), front_roughening (a flat front becomes wavy), numerical_artifact
(something that looks unphysical: blurred or half-transparent deposit, speckles, stripes), other.
Give each event a point as x, y from 0 to 1000 across the image (0, 0 = top-left corner; x = 1000 right edge,
y = 1000 bottom edge) placed ON the feature itself, e.g. on the tip of the protrusion. Do not use the image
center as a default: the point is checked against the simulation. Only report what is visible; fewer correct
events are better than many guesses. Number events E1, E2, ...; description: one short sentence; narrative: at
most four sentences. Write the text fields in {lang}."""


def observe(qwen, case, model, frames, lang="English", size=512):
    images = [case.render(i, "eta", size=size) for i in frames]
    table = "\n".join(f"  image {k + 1}: frame {i}, t = {case.times[i]:.6g} ms" for k, i in enumerate(frames))
    prompt = PROMPT.format(Lx=case.domain_um[0], Ly=case.domain_um[1], n=len(frames), table=table, lang=lang)
    def parse(data):
        obs, note = lenient(data)
        if obs is not None and note:
            qwen.record({"tag": "observer", "dropped_events": note})
        return (obs, None) if obs is not None else (None, note)
    answer, _ = qwen.ask(model, prompt, images, Observation, think=False, tag="observer", parse=parse,
                         num_predict=4096)
    return answer


def verify(case, lab, obs, frames, tol_um=8.0, window_um=15.0):
    """Code check of each event; returns a list of dicts (event + status + evidence)."""
    out = []
    frames = sorted(frames)
    for ev in obs.events:
        rec = ev.model_dump()
        i = ev.frame
        if i not in frames:
            i = min(frames, key=lambda f: abs(f - ev.frame))
            rec["frame_snapped_to"] = i
        k = frames.index(i)
        prev = frames[k - 1] if k > 0 else None
        nxt = frames[k + 1] if k + 1 < len(frames) else None
        row, col = case.to_grid(ev.x, ev.y)
        x_um, y_um = case.um(row, col)
        # a point at the image center is often a default rather than a located feature
        rec.update(frame_used=i, x_um=x_um, y_um=y_um, at_center=bool(abs(ev.x - 500) < 15 and abs(ev.y - 500) < 15))
        ev_ = {}
        d_int = float(case.sample(case.interface_distance(i), row, col)[0])
        ev_["interface_distance_um"] = d_int
        status, why = "unverifiable", ""
        near = lambda f: [t for t in case.tips(f, lab.prominence_um)
                          if abs(t["y_um"] - y_um) <= window_um and abs(t["x_um"] - x_um) <= window_um + tol_um]
        if ev.type in INTERFACE_TYPES and d_int > tol_um + 2 * window_um:
            status, why = "refuted", "point is far from the interface"
        elif ev.type == "tip_emergence":
            now = [t for t in near(i) if np.hypot(t["x_um"] - x_um, t["y_um"] - y_um) <= tol_um + 5]
            before = near(prev) if prev is not None else []
            ev_.update(tips_near=len(now), tips_near_prev=len(before))
            status = "verified" if now and not before else ("partial" if now else "refuted")
            why = "tip found" + ("; already a tip at the previous frame" if now and before else "") if now else "no tip near the point"
        elif ev.type in ("tip_splitting", "tip_merging"):
            if prev is None:
                why = "no earlier frame shown"
            else:
                a, b = len(near(prev)), len(near(i))
                ev_.update(tips_near=b, tips_near_prev=a)
                ok = b > a if ev.type == "tip_splitting" else b < a
                status, why = ("verified" if ok else "refuted"), f"tips near the point: {a} -> {b}"
        elif ev.type == "tip_shielding":
            if nxt is None:
                why = "no later frame shown"
            elif not near(i):
                status, why = "refuted", "no tip near the point"
            else:
                tr = lab.call("tip_track", {"frame_from": i, "frame_to": nxt, "y_um": y_um}, source="verify")
                ratio = tr["result"].get("speed_ratio_to_lead")
                ev_.update(probe=tr["id"], speed_ratio_to_lead=ratio)
                if ratio is not None:
                    status, why = ("verified" if ratio < 0.5 else "refuted"), f"speed / leading tip = {ratio:.2f}"
        elif ev.type == "detachment":
            mask, att = case.deposit(i)
            det = mask & ~att
            if det.any():
                rr, cc = np.nonzero(det)
                d = np.min(np.hypot((rr - row) * case.dy, (cc - col) * case.dx))
                ev_["distance_to_detached_um"] = float(d)
                status, why = ("verified" if d <= tol_um else "refuted"), f"nearest detached deposit {d:.1f} um"
            else:
                status, why = "refuted", "no detached deposit"
        elif ev.type in ("planar_front", "front_roughening"):
            cls = case.morphology(i).get("class")
            ev_["class"] = cls
            ok = (cls == "uniform") if ev.type == "planar_front" else (cls in ("transitional", "dendritic"))
            status, why = ("verified" if ok else "refuted"), f"step1 class {cls}"
        elif ev.type == "numerical_artifact":
            a = lab.call("artifact_check", {"frame": i}, source="verify")
            flags = a["result"].get("flags", [])
            ev_.update(probe=a["id"], flags=flags)
            f = case.frame(i)
            r0, r1 = int(max(0, row - tol_um / case.dy)), int(row + tol_um / case.dy) + 1
            c0, c1 = int(max(0, col - tol_um / case.dx)), int(col + tol_um / case.dx) + 1
            local_mid = float(((f["eta"][r0:r1, c0:c1] > 0.3) & (f["eta"][r0:r1, c0:c1] < 0.7)).mean())
            ev_["local_diffuse_fraction"] = local_mid
            if case.absolute:  # c from JPGs is relative to the frame, so pile-up can only be checked on npy data
                local_c = float(f["c"][r0:r1, c0:c1].max())
                ev_["local_c_max"] = local_c
                ok = bool(flags) and (local_c > 1.5 or local_mid > 0.3)
            else:
                ok = bool(flags) and local_mid > 0.3
            status, why = ("verified" if ok else "refuted"), f"flags {flags}, local diffuse fraction {local_mid:.2f}"
        rec.update(status=status, reason=why, evidence=ev_)
        out.append(rec)
    return out

"""ScenarioAgent: video in, simulated futures + CAV advice + updated memory out.

    agent = ScenarioAgent("memory.db")                         # rules only, offline
    rep = agent.analyze_video("clip.mp4", Calibration(m_per_px=0.1),
                              description="night, wet road, 50 mph")
    print(rep.text); rep.save("out/")

Pipeline per critical event:
  recall similar past events -> infer the follower's driver state -> simulate futures
  for every state -> evaluate CAV actions on the same futures -> choose -> store -> explain.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

from .counterfactual import CAV_ACTIONS, FutureSpec, best_action, infer_driver_state, run_futures
from .events import Scenario, find_events, weave_baseline
from .impairment import STATES, default_prior
from .memory import ScenarioMemory
from .reasoner import RuleReasoner, make_reasoner

BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"


@dataclass
class EventReport:
    event_id: int
    scenario: Scenario
    inference: dict
    futures: dict
    best: str
    scores: dict
    recall: dict
    text: str
    lesson: str


@dataclass
class AgentReport:
    source: str
    context: dict
    n_tracks: int
    events: list = field(default_factory=list)

    @property
    def text(self) -> str:
        if not self.events:
            return f"{self.source}: {self.n_tracks} vehicles tracked, no critical event found."
        parts = [f"{self.source}: {self.n_tracks} vehicles tracked, {len(self.events)} critical event(s). "
                 f"Context used: {self.context}"]
        for e in self.events:
            parts.append(f"\n## Event {e.event_id}: {e.scenario.event_type}\n{e.text}\nLesson stored: {e.lesson}")
        return "\n".join(parts)

    def save(self, folder: str):
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "report.md"), "w") as f:
            f.write(f"# Scenario agent report\n\n{self.text}\n")
            for e in self.events:
                f.write(f"\n![event {e.event_id}](event_{e.event_id}.png)\n")
        for e in self.events:
            plot_event(e, os.path.join(folder, f"event_{e.event_id}.png"))
            with open(os.path.join(folder, f"event_{e.event_id}.json"), "w") as f:
                json.dump({"posterior": e.inference["posterior"], "prior": e.inference["prior"],
                           "mixture": e.futures["mixture"], "best": e.best, "scores": e.scores,
                           "by_state": e.futures["by_state"]}, f, indent=1, default=float)
        return folder


class ScenarioAgent:
    def __init__(self, db_path="scenario_memory.db", reasoner="rules", spec: FutureSpec | None = None,
                 prior=None, max_events: int = 3, **reasoner_kw):
        self.memory = ScenarioMemory(db_path)
        try:
            self.reasoner = make_reasoner(reasoner, **reasoner_kw) if isinstance(reasoner, str) else reasoner
        except Exception as ex:            # missing SDK or key: stay useful offline
            print(f"[agent] {reasoner} reasoner unavailable ({ex}); using rules")
            self.reasoner = RuleReasoner()
        self.spec = spec or FutureSpec()
        self.prior = prior
        self.max_events = max_events

    # ------------------------------------------------------------------ entry points
    def analyze_video(self, path, calibration, description: str = "", context: dict | None = None,
                      detector: str = "motion", **track_kw) -> AgentReport:
        from .video import extract_tracks
        tracks = extract_tracks(path, calibration, detector=detector, **track_kw)
        return self.analyze_tracks(tracks, source=os.path.basename(path), description=description, context=context)

    def analyze_tracks(self, tracks, source="tracks", description="", context=None) -> AgentReport:
        ctx = {"mu": 0.8, "speed_limit": 25.0, "night": 0}
        ctx.update(self.reasoner.context_from_text(description))
        ctx.update(context or {})
        ctx["weave_baseline"] = weave_baseline(tracks)
        rep = AgentReport(source, ctx, len(tracks))
        for sc in find_events(tracks, context=ctx)[: self.max_events]:
            rep.events.append(self.analyze_event(sc, source))
        return rep

    def analyze_event(self, sc: Scenario, source="event") -> EventReport:
        recall = self.memory.recommend(sc)
        prior = self.prior or default_prior(sc.context)
        inference = infer_driver_state(sc, prior=prior, seed=self.spec.seed)
        fut = run_futures(sc, inference["posterior"], self.spec)
        best, scores = best_action(fut)
        text = self.reasoner.explain(sc, inference, fut, best, recall)
        lesson = self.reasoner.lesson(sc, inference, fut, best)
        eid = self.memory.add_event(source, sc, inference["posterior"], fut, best, summary=text[:500])
        self.memory.add_lesson(eid, lesson, author=self.reasoner.name)
        return EventReport(eid, sc, inference, fut, best, scores, recall, text, lesson)

    def what_if(self, sc: Scenario, state: str, n: int = 1000) -> dict:
        """Force one driver state, e.g. agent.what_if(sc, 'alcohol_0.08')."""
        spec = FutureSpec(**{**self.spec.__dict__, "n": n})
        return run_futures(sc, {state: 1.0}, spec)


# ---------------------------------------------------------------------- figure
def plot_event(e: EventReport, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sc, m = e.scenario, e.futures["mixture"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1.1, 1, 1.25]})
    for a in ax:
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.spines["left"].set_color("#cccccc"); a.spines["bottom"].set_color("#cccccc")
        a.tick_params(colors=INK2, labelsize=9)

    a = ax[0]
    a.plot(sc.t, sc.leader_v * 3.6, color=BLUE, lw=2, label="leader")
    a.plot(sc.t, sc.follower_v * 3.6, color=ORANGE, lw=2, label="follower")
    if sc.event_type == "crash":
        a.axvline(sc.t[-1] + 0.5, color="#bbbbbb", lw=1, ls="--")
        a.text(sc.t[-1] + 0.5, a.get_ylim()[1], " impact", color=INK2, fontsize=9, va="top")
        a.set_xlim(right=sc.t[-1] + 1.0)
    a.set_xlabel("time [s]", color=INK2); a.set_ylabel("speed [km/h]", color=INK2)
    a.set_title(f"Observed {sc.event_type.replace('_', ' ')} (from video)", color=INK, fontsize=11, loc="left")
    a.legend(frameon=False, fontsize=9, labelcolor=INK)
    a.grid(axis="y", color="#eeeeee")

    a = ax[1]
    names = list(e.inference["posterior"])
    y = np.arange(len(names))
    a.barh(y + 0.2, [e.inference["prior"][k] for k in names], 0.38, color=BLUE, label="prior")
    a.barh(y - 0.2, [e.inference["posterior"][k] for k in names], 0.38, color=ORANGE, label="after watching")
    a.set_yticks(y); a.set_yticklabels(names, color=INK); a.invert_yaxis()
    a.set_xlim(0, 1); a.set_xlabel("probability", color=INK2)
    a.set_title("Who was the follower?", color=INK, fontsize=11, loc="left")
    a.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK)
    a.grid(axis="x", color="#eeeeee")

    a = ax[2]
    opts = [("primary", "original pair crashes"), ("human_behind", "human behind follower")] + \
           [(k, f"CAV behind: {k}") for k in CAV_ACTIONS] + \
           [("cav_in_seat_acc", "CAV instead of follower")]
    opts = [(k, l) for k, l in opts if k in m]
    vals = [m[k]["p_crash"] * 100 for k, _ in opts]
    worst = [m[k]["worst_p_crash"] * 100 for k, _ in opts]
    yy = np.arange(len(opts))
    a.barh(yy, vals, 0.6, color=BLUE)
    a.scatter(worst, yy, s=36, color=INK, marker="|", zorder=3, label="worst driver state")
    for i, (k, l) in enumerate(opts):
        a.text(max(vals[i], worst[i]) + max(worst + [1]) * 0.03, i, f"{vals[i]:.1f}%", va="center", fontsize=9, color=INK)
    a.set_yticks(yy)
    a.set_yticklabels([l + ("  ← chosen" if k == e.best else "") for k, l in opts], color=INK, fontsize=9)
    a.invert_yaxis(); a.set_xlabel("crash probability over simulated futures [%]", color=INK2)
    a.set_title(f"{e.futures['spec']['n']} futures per driver state", color=INK, fontsize=11, loc="left")
    a.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
    a.grid(axis="x", color="#eeeeee")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)

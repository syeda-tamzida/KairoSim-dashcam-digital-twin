"""Scenario memory: what the agent has seen, what it simulated, what worked.

SQLite file, no server. Three things are stored:
  events    one row per analysed event (type, signature vector, driver-state posterior, summary)
  outcomes  per event x CAV action: simulated crash probability, severity, headway
  feedback  real outcomes you add later (e.g. a field test or a labelled crash report)

Learning is Bayesian and transparent. For a new event, the agent finds the k most
similar past events (distance on standardised signatures), and for every CAV action
sums Beta pseudo-counts of "no crash" / "crash" weighted by similarity.
Simulated outcomes count as at most `sim_weight` pseudo-trials each, because they
are model output; real feedback counts in full.
"""
from __future__ import annotations

import json
import sqlite3
import time

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL, source TEXT, event_type TEXT,
  signature TEXT, posterior TEXT, chosen_action TEXT, summary TEXT, scenario TEXT);
CREATE TABLE IF NOT EXISTS outcomes(
  event_id INTEGER, action TEXT, p_crash REAL, p_severe REAL, worst_p_crash REAL,
  mean_headway REAL, n INTEGER, PRIMARY KEY(event_id, action));
CREATE TABLE IF NOT EXISTS feedback(
  id INTEGER PRIMARY KEY AUTOINCREMENT, event_id INTEGER, action TEXT, crashed INTEGER,
  note TEXT, created REAL);
CREATE TABLE IF NOT EXISTS lessons(
  id INTEGER PRIMARY KEY AUTOINCREMENT, event_id INTEGER, text TEXT, author TEXT, created REAL);
"""


class ScenarioMemory:
    def __init__(self, path: str = "scenario_memory.db"):
        self.path = path
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)

    # ------------------------------------------------------------------ write
    def add_event(self, source, scenario, posterior, futures, chosen_action, summary="") -> int:
        sig = scenario.signature().tolist()
        sc_json = scenario.to_json()
        cur = self.db.execute(
            "INSERT INTO events(created, source, event_type, signature, posterior, chosen_action, summary, scenario)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (time.time(), source, scenario.event_type, json.dumps(sig), json.dumps(posterior),
             chosen_action, summary, json.dumps(sc_json)))
        eid = cur.lastrowid
        for act, m in futures["mixture"].items():
            hw = np.mean([futures["by_state"][s][act].get("mean_headway_s", np.nan) for s in futures["by_state"]])
            self.db.execute("INSERT OR REPLACE INTO outcomes VALUES (?,?,?,?,?,?,?)",
                            (eid, act, m["p_crash"], m["p_severe"], m["worst_p_crash"],
                             None if np.isnan(hw) else float(hw), futures["spec"]["n"]))
        self.db.commit()
        return eid

    def add_feedback(self, event_id: int, action: str, crashed: bool, note: str = ""):
        """Record a real-world outcome for an action in a stored event (counts fully when learning)."""
        self.db.execute("INSERT INTO feedback(event_id, action, crashed, note, created) VALUES (?,?,?,?,?)",
                        (event_id, action, int(crashed), note, time.time()))
        self.db.commit()

    def add_lesson(self, event_id: int, text: str, author: str = "rules"):
        self.db.execute("INSERT INTO lessons(event_id, text, author, created) VALUES (?,?,?,?)",
                        (event_id, text, author, time.time()))
        self.db.commit()

    # ------------------------------------------------------------------ read
    def _all(self):
        rows = self.db.execute("SELECT id, event_type, signature, chosen_action FROM events").fetchall()
        return [(r[0], r[1], np.array(json.loads(r[2])), r[3]) for r in rows]

    def similar(self, scenario, k: int = 5, same_type_bonus: float = 0.5):
        """k most similar past events as (event_id, similarity in (0,1], event_type)."""
        rows = self._all()
        if not rows:
            return []
        S = np.stack([r[2] for r in rows])
        q = scenario.signature()
        scale = S.std(0) + np.maximum(np.abs(S.mean(0)) * 0.1, 0.5)   # robust when few events
        d = np.sqrt((((S - q) / scale) ** 2).mean(1))
        d = d - same_type_bonus * np.array([r[1] == scenario.event_type for r in rows])
        sim = np.exp(-np.maximum(d, 0))
        order = np.argsort(-sim)[:k]
        return [(rows[i][0], float(sim[i]), rows[i][1]) for i in order]

    def recommend(self, scenario, k: int = 5, sim_weight: float = 20.0, min_similarity: float = 0.3):
        """Recall-based recommendation before (or instead of) simulating.

        Returns dict action -> {mean_success, a, b, support}, plus 'best' and 'neighbours'.
        """
        nb = [z for z in self.similar(scenario, k) if z[1] >= min_similarity]
        stats = {}
        for eid, w, _ in nb:
            for act, p, n in self.db.execute("SELECT action, p_crash, n FROM outcomes WHERE event_id=?", (eid,)):
                m = min(n, sim_weight)
                s = stats.setdefault(act, {"a": 1.0, "b": 1.0, "support": 0.0})
                s["a"] += w * m * (1 - p); s["b"] += w * m * p; s["support"] += w
            for act, crashed in self.db.execute("SELECT action, crashed FROM feedback WHERE event_id=?", (eid,)):
                s = stats.setdefault(act, {"a": 1.0, "b": 1.0, "support": 0.0})
                s["a"] += w * (1 - crashed); s["b"] += w * crashed; s["support"] += w
        for s in stats.values():
            s["mean_success"] = s["a"] / (s["a"] + s["b"])
        cav = {a: v for a, v in stats.items() if not a.startswith(("primary", "human", "cav_in_seat"))}
        best = max(cav, key=lambda a: (cav[a]["mean_success"], -cav[a]["b"])) if cav else None
        lessons = []
        for eid, _, _ in nb:
            lessons += [r[0] for r in self.db.execute("SELECT text FROM lessons WHERE event_id=?", (eid,))]
        return {"actions": stats, "best": best, "neighbours": nb, "lessons": lessons[:5]}

    def count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM events").fetchone()[0]

    def close(self):
        self.db.close()

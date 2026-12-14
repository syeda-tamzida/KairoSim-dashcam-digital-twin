"""Reasoning layer: turns a text description into context, and results into words.

Three interchangeable back ends, all with the same three methods:
  RuleReasoner       offline, deterministic (default)
  AnthropicReasoner  Claude via the Anthropic API (pip install anthropic; ANTHROPIC_API_KEY)
  OllamaReasoner     a local model on your laptop, e.g. qwen2.5:7b (fits an 8 GB GPU)

The language model never produces probabilities. It may only (1) fill a small,
whitelisted context dictionary that is range-checked, and (2) write explanations
and one-sentence lessons from numbers the simulator computed.
"""
from __future__ import annotations

import json
import os
import re

CONTEXT_KEYS = {"night": (0, 1), "mu": (0.1, 1.0), "visibility": (0.05, 1.0), "speed_limit": (5.0, 40.0)}
SURFACE_MU = {"dry": 0.8, "wet": 0.5, "rain": 0.5, "snow": 0.3, "ice": 0.15, "icy": 0.15}


def _clean_context(d: dict) -> dict:
    out = {}
    for k, (lo, hi) in CONTEXT_KEYS.items():
        if k in d:
            try:
                out[k] = min(hi, max(lo, float(d[k])))
            except (TypeError, ValueError):
                pass
    return out


def _pct(x):
    return f"{100 * x:.1f}%"


class RuleReasoner:
    name = "rules"

    def context_from_text(self, text: str) -> dict:
        t = (text or "").lower()
        c = {}
        if re.search(r"\bnight|dark|midnight|2 ?am|3 ?am\b", t):
            c["night"] = 1
        for w, mu in SURFACE_MU.items():
            if re.search(rf"\b{w}\b", t):
                c["mu"] = min(c.get("mu", 1.0), mu)
        if re.search(r"\bfog|foggy|heavy rain|glare\b", t):
            c["visibility"] = 0.4
        m = re.search(r"(\d{2,3})\s*(km/?h|kph)", t)
        if m:
            c["speed_limit"] = float(m.group(1)) / 3.6
        m = re.search(r"(\d{2})\s*mph", t)
        if m:
            c["speed_limit"] = float(m.group(1)) * 0.447
        return _clean_context(c)

    def explain(self, sc, inference, fut, best, recall) -> str:
        post = inference["posterior"]
        top = sorted(post.items(), key=lambda z: -z[1])
        impaired = 1 - post.get("sober", 0)
        m = fut["mixture"]
        lines = [
            f"Event: {sc.event_type.replace('_', ' ')} at t={sc.t_event:.1f} s. The follower was doing "
            f"{sc.features['v_follower0'] * 3.6:.0f} km/h at a {sc.features['headway0']:.2f} s time gap; the leader "
            f"braked at up to {sc.features['leader_peak_decel']:.1f} m/s².",
        ]
        if sc.event_type == "crash":
            lines.append(f"Estimated closing speed at impact: {sc.impact_speed * 3.6:.0f} km/h.")
        lines.append(
            f"Driver state of the follower: most consistent with {top[0][0]} ({_pct(top[0][1])}), then "
            f"{top[1][0]} ({_pct(top[1][1])}). Probability the follower was impaired or distracted: {_pct(impaired)} "
            f"(prior {_pct(1 - inference['prior'].get('sober', 0))}). Video alone cannot tell alcohol from texting "
            f"from drowsiness with certainty; they leave similar traces (late reaction, short gaps).")
        lines.append(
            f"Re-running the event {fut['spec']['n']} times per driver state, the original pair crashes in "
            f"{_pct(m['primary']['p_crash'])} of futures (severe, >30 km/h: {_pct(m['primary']['p_severe'])}).")
        if "cav_in_seat_acc" in m:
            lines.append(f"If the follower had been a CAV (ACC), the crash rate would be "
                         f"{_pct(m['cav_in_seat_acc']['p_crash'])}.")
        lines.append(
            f"For a CAV driving behind the follower, the safest action is '{best}' "
            f"(secondary-crash risk {_pct(m[best]['p_crash'])}; an ordinary human driver in that spot: "
            f"{_pct(m.get('human_behind', {}).get('p_crash', float('nan')))}).")
        if recall.get("best"):
            agree = "agrees" if recall["best"] == best else "differs"
            lines.append(f"Memory recall from {len(recall['neighbours'])} similar past events suggested "
                         f"'{recall['best']}', which {agree} with the new simulation.")
        return "\n".join(lines)

    def lesson(self, sc, inference, fut, best) -> str:
        impaired = 1 - inference["posterior"].get("sober", 0)
        hw = sc.features["headway0"]
        return (f"When the vehicle ahead follows at ~{hw:.1f} s"
                + (f" and behaves impaired (p≈{impaired:.2f})" if impaired > 0.5 else "")
                + f" before a {sc.features['leader_peak_decel']:.0f} m/s² stop, prefer '{best}'.")


class _LLMReasoner(RuleReasoner):
    """Uses the language model for wording; falls back to rules on any failure."""

    def _ask(self, prompt: str) -> str:
        raise NotImplementedError

    def context_from_text(self, text: str) -> dict:
        base = super().context_from_text(text)
        if not text:
            return base
        prompt = ("Extract driving conditions from this description as JSON with only these optional keys: "
                  "night (0/1), mu (tyre-road friction 0.1-1.0; dry 0.8, wet 0.5, snow 0.3, ice 0.15), "
                  "visibility (0.05-1.0), speed_limit (m/s). Reply with JSON only.\n\nDescription: " + text)
        try:
            raw = self._ask(prompt)
            d = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
            base.update(_clean_context(d))
        except Exception:
            pass
        return base

    def explain(self, sc, inference, fut, best, recall) -> str:
        facts = super().explain(sc, inference, fut, best, recall)
        prompt = ("Rewrite these simulation results as a short, plain explanation for a traffic-safety "
                  "engineer. Do not add numbers that are not in the text and do not change any number.\n\n" + facts)
        try:
            return self._ask(prompt).strip() + "\n\n--- numbers as computed ---\n" + facts
        except Exception:
            return facts


class AnthropicReasoner(_LLMReasoner):
    name = "anthropic"

    def __init__(self, model: str | None = None):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("CTXSIM_LLM_MODEL", "claude-sonnet-5-5")

    def _ask(self, prompt):
        r = self.client.messages.create(model=self.model, max_tokens=600,
                                        messages=[{"role": "user", "content": prompt}])
        return r.content[0].text


class OllamaReasoner(_LLMReasoner):
    name = "ollama"

    def __init__(self, model: str = "qwen2.5:7b", host: str = "http://localhost:11434"):
        self.model, self.host = model, host

    def _ask(self, prompt):
        import urllib.request
        req = urllib.request.Request(f"{self.host}/api/generate",
                                     data=json.dumps({"model": self.model, "prompt": prompt, "stream": False}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())["response"]


def make_reasoner(kind: str = "rules", **kw):
    return {"rules": RuleReasoner, "anthropic": AnthropicReasoner, "ollama": OllamaReasoner}[kind](**kw)

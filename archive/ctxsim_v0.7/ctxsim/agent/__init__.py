"""ScenarioAgent: learn from traffic video by simulating what could have happened.

video -> tracks -> critical events -> driver-state inference (incl. alcohol, phone,
texting, drowsy) -> thousands of futures -> best CAV action -> memory -> explanation.
"""
from .video import Calibration, extract_tracks
from .events import Scenario, find_events, weave_baseline
from .impairment import STATES, DriverState, default_prior
from .counterfactual import FutureSpec, infer_driver_state, run_futures, best_action, CAV_ACTIONS
from .memory import ScenarioMemory
from .reasoner import RuleReasoner, AnthropicReasoner, OllamaReasoner, make_reasoner
from .agent import ScenarioAgent, AgentReport, EventReport, plot_event

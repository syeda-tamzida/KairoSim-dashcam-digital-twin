# Archive

Earlier exploration, kept for reference. It is not part of the current pipeline.

## ctxsim v0.7 with ScenarioAgent

A from-scratch, differentiable traffic simulator (PyTorch) built to study why driver models calibrated in one city
fail in another, plus a **ScenarioAgent** that goes from a video to events, infers possible driver impairment,
simulates alternative futures with and without CAV responses, and stores what it learned in a small database.

It was set aside because it works on abstract 2-D lanes rather than a reconstructed real street. Its ideas carry
over to the current work: weighted alternative futures and hidden driver states (reaction time, impairment).

- Code and tests: [ctxsim_v0.7/](ctxsim_v0.7/) (see its README and `docs/SCENARIO_AGENT.md`)
- Demo outputs: [synthetic drunk-driver crash](ctxsim_v0.7/media/ScenarioAgent_synthetic_drunk_crash.mp4),
  [event detection](ctxsim_v0.7/media/ScenarioAgent_demo_event.png). Both use synthetic data.

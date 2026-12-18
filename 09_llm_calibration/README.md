# Stage 9: Do LLMs know how road users behave? (in progress)

Stage 6 used a language model to propose behaviour distributions for one encounter. This stage tests whether
such proposals can be trusted, at scale: LLMs predict seven behaviour distributions for six US cities, and
the predictions are scored against what road users actually did in the Argoverse 2 motion-forecasting data.

## Pre-registration

The question sheet (`prompt.md`) and each model's answers (`predictions/`) are committed **before any
Argoverse 2 motion-forecasting data is downloaded or measured**. The commit history is the timestamp.

| File | SHA-256 |
|---|---|
| `prompt.md` | `b06c5ad9766d60e5bc1cc6abff1ffaf0825766e752a58ede17b557d46e3fca93` |
| `predictions/claude-opus-5-5.json` | `1d5bdc351b2a58c2b196327cd2765bb6ac7e8bec50b0ef510d980a2065199c9e` |

Claude's answers are not fully blind for pedestrian speed and start-up delay (see `conditions` in its file).

## Quantities

Pedestrian walking speed, cyclist speed, car-following time headway, queue jam spacing, queue start-up delay,
left-turn speed and stopping deceleration; 5th/25th/50th/75th/95th percentiles over individual road users,
for Austin, Detroit, Miami, Pittsburgh, Palo Alto and Washington DC.

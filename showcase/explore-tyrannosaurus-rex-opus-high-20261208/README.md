# T. rex from Claude Opus 5.5 High

| Measure | Value |
|---|---|
| Model | Claude Opus 5.5 High, Claude Code |
| Driver | Claude Code |
| Effort | high |
| Scope | One Claude subscription run with 19 scored sculpts and 5 rig submissions. Runtime is active time; it excludes about 389 minutes queued for CPU behind other jobs. The run stopped at the subscription's five-hour limit during rigging. The rig stage was rerun from the selected sculpt after the reset. |
| Completed | true |
| Evaluations | 19 |
| Runtime seconds | 17485.2 |
| Driver turns | unknown |
| Prompt tokens | 11218842 |
| Cached prompt tokens | 9108511 |
| Cache write tokens | 2109637 |
| Completion tokens | 1606468 |
| Reasoning tokens | 1062552 |
| Model calls | 55 |
| Cost USD (unavailable) | unknown |
| Numeric score | 0.6653 |
| Gates passed | 0 |
| Gates total | 0 |

Token counts use the report's provider conventions. Reasoning is included in completion tokens; cache counters are not extra prompt tokens. Estimated cost is not an invoiced charge.

All ten clips passed the rig contract and the reviewer delivered the fifth rig after rejecting three passing ones. The sculpt has a separate lower jaw but no teeth or tongue. Roar holds the mouth wide open and Bite snaps shut by 0.75 s.

a21 was kept by the visual reviewer. a19 scored highest at 0.6866.

The motion brief listed the ten clips and what each must show. It left the geometry to the model.

![Selected output](image-01.png)

[Download selected model](model-01.glb)

![Outline against the reference, front view: grey both, red only the reference, blue only the model](outline-front.png)

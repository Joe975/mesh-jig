# T. rex from Claude Haiku 5.5 High

| Measure | Value |
|---|---|
| Model | Claude Haiku 5.5 High, Claude Code |
| Driver | Claude Code |
| Effort | high |
| Scope | One Claude subscription run with 23 scored sculpts and 6 rig submissions. Runtime is active time; it excludes about 76 minutes queued for CPU behind another job. |
| Completed | false |
| Evaluations | 23 |
| Runtime seconds | 7320.5 |
| Driver turns | unknown |
| Prompt tokens | 3902792 |
| Cached prompt tokens | 2165476 |
| Cache write tokens | 1737012 |
| Completion tokens | 1469760 |
| Reasoning tokens | 1113592 |
| Model calls | 57 |
| Cost USD (unavailable) | unknown |
| Numeric score | 0.5876 |
| Gates passed | 0 |
| Gates total | 0 |

Token counts use the report's provider conventions. Reasoning is included in completion tokens; cache counters are not extra prompt tokens. Estimated cost is not an invoiced charge.

Experimental ten-clip rig. None of 6 submissions passed the full contract. Only Turn Right passed individually. Run stretched to 24.03× and Walk to 14.56× against a 2.60× limit. The selected sculpt is one mesh with no separate jaw, teeth or tongue, so Roar and Bite stretch the head.

a01 was kept by the visual reviewer. a21 scored highest at 0.6471.

The motion brief listed the ten clips and what each must show. It left the geometry to the model.

![Selected output](image-01.png)

[Download selected model](model-01.glb)

![Outline against the reference, front view: grey both, red only the reference, blue only the model](outline-front.png)

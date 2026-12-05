# Qwen4-35B-A3B, local IQ4_XS (high): chicken-lady

| Measure | Value |
|---|---|
| Model | Qwen4-35B-A3B, local IQ4_XS (high) |
| Driver | Mesh Jig local visual and rig agents |
| Effort | high |
| Scope | One modelling run and one rigging run on the frozen chicken-lady brief. |
| Completed | true |
| Evaluations | 5 |
| Runtime seconds | 2578.8 |
| Driver turns | unknown |
| Prompt tokens | 2957135 |
| Cached prompt tokens | unknown |
| Cache write tokens | unknown |
| Completion tokens | 264681 |
| Reasoning tokens | unknown |
| Model calls | 66 |
| Cost USD (unavailable) | unknown |
| Numeric score | 0.5713 |
| Gates passed | 1 |
| Gates total | 1 |

Token counts use the report's provider conventions. Reasoning is included in completion tokens; cache counters are not extra prompt tokens. Estimated cost is not an invoiced charge.

5 of 5 requested static evaluations. Selected rig passed its native checks. 3 of 12 rig submissions passed.

UD-IQ4_XS weights and F16 vision. The same frozen 64K modelling and 128K rig settings as the Q3 High run. All five body clips pass. Flap lifts about 92 mm and shows one-sided sleeve stretch (30.1 times at the worst edge). Run still has visible skin stretching.

Thinking caps per reply were 16,384 tokens for modelling and 12,288 for rigging and animation.

The mesh builder received 3 coordinator notes.

The rig builder received diagnostic feedback.

![Selected output](animation-01.gif)

![Selected output](image-01.png)

![Selected output](image-02.png)

![Selected output](image-03.png)

![Selected output](image-04.png)

![Selected output](image-05.png)

![Selected output](image-06.png)

[Download selected model](model-01.glb)

![Outline against the reference, front view: grey both, red only the reference, blue only the model](outline-front.png)

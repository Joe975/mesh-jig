# Unsteered Qwen4-35B-A3B T. rex continuation

| Measure | Value |
|---|---|
| Model | Qwen4-35B-A3B, local (unsteered) |
| Driver | Local Mesh Jig visual and rig agents |
| Effort | high |
| Scope | Continuation from the coached sculpt, with 19 new sculpt evaluations and 12 rig submissions. Runtime and tokens cover the unsteered modelling and rig stages. |
| Completed | false |
| Evaluations | 19 |
| Runtime seconds | 6333.4 |
| Driver turns | unknown |
| Prompt tokens | 8867914 |
| Cached prompt tokens | unknown |
| Cache write tokens | unknown |
| Completion tokens | 630605 |
| Reasoning tokens | unknown |
| Model calls | 241 |
| Cost USD (estimated) | 0.022071 |
| Numeric score | 0.545 |
| Gates passed | 0 |
| Gates total | 0 |

Token counts use the report's provider conventions. Reasoning is included in completion tokens; cache counters are not extra prompt tokens. Estimated cost is not an invoiced charge.

Experimental ten-clip rig. None of 12 submissions passed the full contract. Turn Left and Turn Right passed individually. Run stretched to 38.31× against a 2.60× limit. The selected sculpt has a separate jaw and no modelled teeth or tongue.

a18 was kept by the visual reviewer. a13 scored highest at 0.5731.

Animation requirements were supplied in text. No coordinator feedback was injected.

Cost estimates RTX 4090 electricity at US$0.035 per million completion tokens.

![Selected output](image-01.png)

[Download selected model](model-01.glb)

![Outline against the reference, front view: grey both, red only the reference, blue only the model](outline-front.png)

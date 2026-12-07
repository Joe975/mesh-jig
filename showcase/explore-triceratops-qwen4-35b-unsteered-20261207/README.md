# Unsteered Qwen4-35B-A3B Triceratops

| Measure | Value |
|---|---|
| Model | Qwen4-35B-A3B, local (unsteered) |
| Driver | Local Mesh Jig visual and rig agents |
| Effort | high |
| Scope | One fresh local run from the reference sheet with 27 scored sculpts and 20 rig submissions. Runtime and tokens cover the modelling and rig stages. |
| Completed | false |
| Evaluations | 27 |
| Runtime seconds | 9128.8 |
| Driver turns | unknown |
| Prompt tokens | 11577416 |
| Cached prompt tokens | unknown |
| Cache write tokens | unknown |
| Completion tokens | 873146 |
| Reasoning tokens | unknown |
| Model calls | 346 |
| Cost USD (estimated) | 0.03056 |
| Numeric score | 0.5673 |
| Gates passed | 0 |
| Gates total | 0 |

Token counts use the report's provider conventions. Reasoning is included in completion tokens; cache counters are not extra prompt tokens. Estimated cost is not an invoiced charge.

Experimental ten-clip rig. None of 20 submissions passed the full contract. The rig shown fails Walk and Run edge stretch (3.38× and 4.04× against 2.60×), Run surface stretch and Dodge travel (175 mm against 180 mm).

fresh-a24 was kept by the visual reviewer. fresh-a18 scored highest at 0.5927.

The motion brief listed the ten clips and what each must show. It left the geometry to the model. No coordinator feedback was injected.

Cost estimates RTX 4090 electricity at US$0.035 per million completion tokens.

![Selected output](image-01.png)

[Download selected model](model-01.glb)

![Outline against the reference, front view: grey both, red only the reference, blue only the model](outline-front.png)

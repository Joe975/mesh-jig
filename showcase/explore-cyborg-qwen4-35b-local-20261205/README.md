# Qwen4-35B-A3B, local: cyborg

| Measure | Value |
|---|---|
| Model | Qwen4-35B-A3B, local |
| Driver | Mesh Jig local visual and rig agents |
| Effort | low |
| Scope | One modelling run and one rigging run on the frozen cyborg brief. |
| Completed | true |
| Evaluations | 5 |
| Runtime seconds | 2087.8 |
| Driver turns | unknown |
| Prompt tokens | 3899861 |
| Cached prompt tokens | unknown |
| Cache write tokens | unknown |
| Completion tokens | 158008 |
| Reasoning tokens | unknown |
| Model calls | 75 |
| Cost USD (unavailable) | unknown |
| Numeric score | 0.4879 |
| Gates passed | 2 |
| Gates total | 2 |

Token counts use the report's provider conventions. Reasoning is included in completion tokens; cache counters are not extra prompt tokens. Estimated cost is not an invoiced charge.

5 of 5 requested static evaluations. Experimental rig failed its native checks. 0 of 12 rig submissions passed.

Angry Face passed individually, and every clip met the floor limit. The five body clips stretch the mesh by 4.79x to 23.73x against a 2.50x limit. The shoulders and arms pull apart in motion, and Punch raises the mechanical arm outward instead of reaching forward.

The mesh builder received 4 coordinator notes.

The rig builder received diagnostic feedback.

![Selected output](animation-01.gif)

![Selected output](image-01.png)

![Selected output](image-02.png)

![Selected output](image-03.png)

![Selected output](image-04.png)

![Selected output](image-05.png)

![Selected output](image-06.png)

![Selected output](image-07.png)

[Download selected model](model-01.glb)

![Outline against the reference, front view: grey both, red only the reference, blue only the model](outline-front.png)

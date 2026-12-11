# Gemini 4 Neon High: pirate cat, patience protocol, per-surface PBR materials and four clips

| Measure | Value |
|---|---|
| Model | gemini-4-neon |
| Driver | Antigravity subscription CLI through a file-only coordinator |
| Effort | high |
| Scope | One run on the pirate-cat contract with a script-painted 2048 px texture: 12 scored meshes under patience three with two ideation resets (stopped on the third plateau), a material stage, then the four-clip rig contract (idle, walk, run, jump): 1 of 3 rig submissions passed and was delivered. |
| Completed | true |
| Evaluations | 12 |
| Runtime seconds | 9731 |
| Driver turns | unknown |
| Prompt tokens | 28013568 |
| Cached prompt tokens | 26664490 |
| Cache write tokens | unknown |
| Completion tokens | 551433 |
| Reasoning tokens | 196363 |
| Model calls | unknown |
| Cost USD (estimated) | 16.32 |
| Numeric score | 0.7273 |
| Gates passed | 19 |
| Gates total | 19 |

Token counts use the report's provider conventions. Reasoning is included in completion tokens; cache counters are not extra prompt tokens. Estimated cost is not an invoiced charge.

Visual pick a12 (0.7273) passes all 19 gates; the numeric best was a09 (0.7280). Modelling stopped on the third three-miss plateau after both ideation rounds.

Neon bound seamless normal and ORM maps per surface (fur, cotton bandana, wool waistcoat, leather belt and patch, brass buckle with metallic 1) with tiling and normal strength, plus gloss on the eye and nose. The maps were generated with Nano Banana 3 from swatches matched to the reference sheet, outside the run.

Rig r03 holds the four-clip contract. Neon rigged the plain mesh; the harness then applied Neon's material list to the animated GLB by node name.

For the page the harness moved tiling from KHR_texture_transform into a second UV set and stored the material maps as 512 px JPEG.

Tokens are the builder conversation; the estimated cost values Antigravity's logged tokens at Gemini API rates.

![Selected output](image-01.png)

![Selected output](image-02.png)

[Download selected model](model-01.glb)

![Outline against the reference, front view: grey both, red only the reference, blue only the model](outline-front.png)

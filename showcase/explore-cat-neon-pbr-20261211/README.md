# Gemini 4 Neon High: pirate cat with per-surface PBR materials and four clips

| Measure | Value |
|---|---|
| Model | gemini-4-neon |
| Driver | Antigravity subscription CLI through a file-only coordinator |
| Effort | high |
| Scope | One run on the pirate-cat contract with a script-painted 2048 px texture: five scored meshes, a material stage in two sessions, then the four-clip rig contract (idle, walk, run, jump): 1 of 3 rig submissions passed and was delivered. |
| Completed | true |
| Evaluations | 5 |
| Runtime seconds | 7583 |
| Driver turns | unknown |
| Prompt tokens | 17148871 |
| Cached prompt tokens | 16151159 |
| Cache write tokens | unknown |
| Completion tokens | 378690 |
| Reasoning tokens | 190629 |
| Model calls | unknown |
| Cost USD (estimated) | 12.92 |
| Numeric score | 0.7103 |
| Gates passed | 15 |
| Gates total | 19 |

Token counts use the report's provider conventions. Reasoning is included in completion tokens; cache counters are not extra prompt tokens. Estimated cost is not an invoiced charge.

Visual pick a05 (0.7103) was also the numeric best of five. Neon wired seamless normal and ORM maps per surface: fur, cotton bandana, wool waistcoat, leather belt and eye patch, brass buckle (metallic 1), plus gloss on the eye and nose. The maps were generated with Nano Banana 3 from swatches matched to the reference sheet, outside the run; Neon chose the bindings, tiling and strengths.

The first material session bound maps once across the texture atlas: the waistcoat read coarse and the buckle read as plastic. The second added metallic, normal strength and tiling; the waistcoat now reads as twill and the buckle as brass.

Rig r03 (20 joints) holds the contract on all four clips: largest edge ratio 2.35x in run against the 3x limit, loops close at 0 mm, no ground drop. Neon rigged the plain mesh; the harness then applied Neon's second material list to the animated GLB by node name.

For the page the harness moved tiling from KHR_texture_transform into a second UV set and stored the material maps as 512 px JPEG; renders before and after match.

Tokens are the builder conversation; the estimated cost values Antigravity's logged tokens at Gemini API rates and includes the independent reviewer conversations.

![Selected output](image-01.png)

![Selected output](image-02.png)

![Selected output](image-03.png)

[Download selected model](model-01.glb)

![Outline against the reference, front view: grey both, red only the reference, blue only the model](outline-front.png)

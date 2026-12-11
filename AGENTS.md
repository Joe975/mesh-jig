# For agents

For gallery models built with video references, publish clip-matched GIFs under the viewer.

Republishing the reference site: follow the shared [reference-site publishing rules](skill/mesh-jig-publish-results/SKILL.md#reference-site-publishing).
In the private source checkout, publish runs with `tools/site/publish.py` as the "How" section of
`docs/REFERENCE_SITE.md` describes.

Generating or repairing a multi-view reference sheet: read `skill/mesh-jig-reference-sheet/SKILL.md`.

Making a reference sheet from a video or photos of a real object: read `skill/mesh-jig-video-reference/SKILL.md`.

Using mesh-jig to build a model: read `skill/mesh-jig/SKILL.md`. It is the whole loop.

Preparing a rigged character for animation blends and ground IK: read `docs/GAME_AGENT.md`.
The bounded game agent receives numeric checks and temporal scene renders. It must review those pictures before
revising or delivering. Final browser/game inspection remains separate from the CPU reference scenes.

For facial geometry requirements and controls, read `docs/FACE_CAPABILITIES.md` and `docs/FACE.md`.
For adding those controls to an animated body, read `docs/CHARACTER.md`.

Building with no fixed number of attempts (a task like "keep going until three attempts in a row show no
improvement"): read `skill/mesh-jig-keep-going/SKILL.md` as well. `mesh-jig streak <project>` says when to stop.

Working on mesh-jig itself: read `CLAUDE.md`.

Keep new runs under ignored `local-work/` or `experiments/`. To publish selected metrics, images or GLBs,
read `skill/mesh-jig-publish-results/SKILL.md`; raw runs stay private.

Improving mesh-jig by generations until changes stop helping (a goal like "iterate on the harness design until
three generations in a row show no improvement"): read `skill/mesh-jig-harness-loop/SKILL.md`.

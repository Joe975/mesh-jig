# Coastal scene recipe

`build.py` is a manually developed procedural shoreline recipe. `scene.example.json`
freezes its camera, role bounds, material ranges, budgets and dry support probes.
Copy both into an ignored trial directory, inspect your reference, and configure
its actual hash and appearance threshold before the first benchmark attempt.
The template deliberately has no private reference: appearance is unavailable
and overall diagnostic qualification is false until one is supplied.

`walk.example.json` illustrates the optional existing-character IK contract.
Its three zero hashes are placeholders. Joint names and source-region boxes are
for the development robot; inspect your own input and replace them. Do not infer
that an arbitrary animated character matches these bindings. The example route
uses deliberately broad dry shelves among visible rocks and water; it was not
recovered metrically from the photograph.

Use the CLI or confined Python authoring adapter described in
[the scene workflow](../../docs/SCENE.md). No raw runs, reference pixels or paid
API calls are included in this example.

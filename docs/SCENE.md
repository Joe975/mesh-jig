# Reference-led scenes and optional IK traversal

These are two independent stages. The scene stage builds a complete environment
in Blender from a reference and an explicit estimated camera/scale. The optional
traversal stage adapts an **existing animated, skinned GLB** to a timed route and
footholds on the exported scene. The original modelling, rig and terrain-v1
contracts and scores are unchanged.

To test code that responds during execution, use the separate
[runtime IK implementation benchmark](RUNTIME_IK.md). It does not infer runtime
behavior from the baked traversal described below.

## Scene construction

Start with `examples/coastal-scene/scene.example.json` and `build.py`. The example
is a procedural coastal blockout recipe, not a photoreal reconstruction. It does
not include the user's reference or raw run outputs. Before an appearance trial,
inspect the reference pixels, set `reference` to
`{"path":"reference.png","sha256":"<actual SHA256>","inspected":true,"notes":"<observations and scale assumptions>"}`,
and set `criteria.appearance_min`. Freeze the contract before the first attempt.
One image cannot determine physical scale or hidden geometry uniquely.

```sh
mesh-jig scene-info --contract trial/scene.json
mesh-jig scene-build --contract trial/scene.json --script trial/attempts/a01/scene.py --out trial/attempts/a01/out
mesh-jig scene-check --contract trial/scene.json --scene trial/attempts/a01/out/scene.glb --image trial/attempts/a01/out/scene.png --report trial/check.json
```

Use ignored `local-work/` for trial directories. Each output directory must be
new or empty. Builds preserve the source, contract, Blender log, GLB, `.blend`,
PNG and JSON report. Failed builds remain inspectable. The existing script
denylist runs before execution and again in the existing Blender runner.
`build()` may author meshes and procedural materials. The trusted render helper
replaces camera, lights and world, disables compositor/sequencer output, and
uses fixed-seed Cycles CPU with four threads. Render results can differ across
Blender versions; logs and renderer hashes identify that context.

Coordinates are Blender metres: X across, Y forward, Z up. Every exported mesh
node must match exactly one role's glob patterns. Roles declare `solid`, `water`
or `decor`; only solids may be walkable. Role bounds are axis-aligned world-space
minimum/maximum corners, not object local coordinates. Probe heights use actual
exported triangles. Water never supplies a foothold. Probes reject missing,
non-walkable, steep and submerged support. Inverted upper faces cannot hide
behind lower upward-facing faces.

| Evidence | Reading and gate | What it does not establish |
|---|---|---|
| Appearance diagnostic | Complete-frame RGB and edge agreement at 96×64; mean versus frozen minimum | Perceptual similarity, photorealism or physical scale; no foreground recrop |
| Spatial structure | Fraction of roles meeting minimum node count and world bounds | Correct visibility, detailed layout or hidden geometry |
| Material parameters | Fraction of primitives whose exported roughness lies in the role's range | Wetness, realistic shading, transparency or wave dynamics |
| Collision readiness | Fraction of frozen probes on suitably sloped, dry walkable solids at expected height | Manifoldness, continuous collision freedom, navmesh connectivity or overhang traversal |
| Technical validity | Static readable triangle GLB, no degenerate triangles, triangle/material budgets | Engine compatibility or procedural shader portability |

Reports retain separate values, gates and hashes. `qualified` means all these
diagnostic gates passed; it does **not** mean a reviewer accepted the appearance.
Missing reference/render evidence leaves appearance unavailable and qualification
false. A threshold of zero does not make unavailable evidence a pass.

The fixed visual rubric has five independent dimensions: composition;
landforms and scale; water and foam; surface materials; vegetation and distance.
Rate each 0 (absent), 1 (recognizable with severe errors), 2 (major errors),
3 (minor errors), or 4 (close agreement), with specific observed evidence.
`scene.visual_review(scene_path, spec, image_path, ratings)` validates and records
an attributed review with artifact hashes. It neither calls a model nor invents
a reviewer score. Keep author review distinct from fresh/blind review and from
objective geometry. A static water mesh cannot establish fluid realism.

## Agent/API boundary

Desktop agents can use the CLI. API integrations can expose the following
Python methods as their own transport's function tools:

```python
from mesh_jig.scene import Session, load
session = Session("local-work/coast", load("trial/scene.json"),
                  max_attempts=3, reference_root="trial")
brief = session.brief()
session.write("a01", source_text)   # writes only attempts/a01/scene.py
report = session.evaluate("a01")  # same gate, Blender runner and measurements
```

The session copies the contract, confines attempt names and writes, counts every
evaluation request toward its budget, and prevents edits to built attempts.
Supply the actual reference image and returned `out/scene.png` to the model;
the text brief alone does not provide image pixels. The caller controls model,
effort, turn/cost budgets, image transport and human review. No paid transport
is invoked here, and `agent --workflow scene` is not implemented. Do not expose
unrestricted filesystem or shell tools through this adapter. The script
denylist remains a best-effort safety gate, not an OS security sandbox.

## Optional existing-character traversal

Freeze the scene GLB hash, scene-contract hash and animated-input hash in a
`walk.json`. The [walk template](../examples/coastal-scene/walk.example.json)
shows every field; replace its hashes, names, bounds and footholds with inspected
source values. Stance times include an initial and final stance for each foot.
Each chain names direct hip→knee→ankle links, a world-space bend pole, a sole
offset in the identity bind frame, a source sole region, swing lift and allowed
internal knee angle. `body` selects rest-mesh vertices used to measure route
progress. Regions refer to **mesh** node names; chains refer to **skin joints**.

```sh
mesh-jig scene-walk-build --scene scene.glb --scene-contract scene.json --source animated-input.glb --contract walk.json --out attempts/w01/animated.glb
mesh-jig scene-walk-check --scene scene.glb --scene-contract scene.json --source animated-input.glb --contract walk.json --rig attempts/w01/animated.glb --report check.json
mesh-jig scene-walk-preview --scene scene.glb --scene-contract scene.json --contract walk.json --rig attempts/w01/animated.glb --out attempts/w01/preview
```

The solver fits finite samples across the sole to exported solid geometry,
reserves vertical clearance over sampled risers, interpolates swings, adjusts
root height, and solves two-bone IK. It appends a new clip while preserving source
geometry, materials, skin bindings and original clips. Failed candidates are
also written, with a `.walk.json` report; an existing output is never replaced.
Preflight refusals occur before output creation. Preserve their error logs too.

V1 supports uncompressed, single-buffer GLBs with identity bind-joint rotations
and scales, one scene-root skeleton, direct independent two-bone chains and
translation/rotation tracks. It does not perform arbitrary skeleton retargeting,
automatic route planning, automatic turning, toe articulation or obstacle
avoidance. Forward is +Y. Knee limits are measured, not solved as joint constraints;
an unreachable or limit-violating result fails. Other joint limits are not scored.

`fps` is the minimum authoring density; this baker uses twice that density plus
stance boundaries. Independent checks sample at `eval_hz >= 2*fps`, every exported
key and every adjacent-key midpoint, plus route/stance timing evidence. Continuous
motion can still fail between those finite samples. Triangle vertices, a declared
barycentric lattice and centroids measure penetration; sole-vertex correspondences
measure contact and slip. Internal sole samples used by the fitter may bridge a
small riser; they are obstacle samples, not additional load-bearing contacts.

| Separate traversal gate | Measurement |
|---|---|
| Route completion/error | Maximum horizontal body-region centroid error against timed route, including both endpoints |
| Foot contact | Maximum absolute sole-vertex height gap during declared stances |
| Stance support | Duration-weighted fraction with at least one stance and every declared stance foot on dry, walkable support within gap tolerance |
| Slipping | Maximum XY movement of any corresponding sole vertex within one stance |
| Penetration | Maximum sampled character-surface depth below the solid upper envelope |
| Reach | Distance beyond the chain's rest-length reachable interval |
| IK residual | Exported ankle distance from the frozen fitted target |
| Joint behavior | Excess internal knee angle outside the declared range |
| Stretch | Maximum change in either segment's length |

Each maximum also has a separate diagnostic `max(0,1-value/(2*limit))` score;
support's score is its measured fraction. There is no combined score hiding a
failed gate. Appearance/naturalness remain visual judgements. This is **offline
baked IK**, with no runtime IK, dynamic balance, friction, buoyancy, fluid dynamics
or engine playback certification. Collision uses a vertical upper envelope;
bridges, caves, overhangs and general 3D collision require a different method.

Preview GLBs combine the full exported scene and original skeletal animation.
CPU contact previews crop distant geometry and use exported material factors;
procedural Blender shaders may export as plain white. Inspect the scene `.blend`
and Blender render for the authored material appearance. A geometric playback
preview is not evidence of shader equivalence.

# Rough-terrain walking

For a reference-led Blender environment and optional IK adaptation of an
**already animated** character, use the separate [scene stages](SCENE.md).
This page describes the original heightfield trial, which remains compatible.

This stage takes a finished static GLB, an ordinary [rig script](RIGGING.md), and
a frozen `terrain.json` trial contract. It exports a rigged character that moves
through a finite heightfield. The original geometry, materials and textures stay
unchanged. A separate playback scene adds the ground.

## Workflow

Keep runs under ignored `local-work/`. A trial directory holds `source.glb`,
`terrain.json`, `brief.md`, and `attempts/<name>/rig.py`. The brief says what the
walk should look like, which parts bear weight, and any stylistic requirements.

1. Choose a static source with articulatable limbs. Use `rig-info` to inspect its
   node names, bounds, pieces and rest pose. An existing rig's skeleton and weights
   can be reused in the script; the input is the original static GLB, not the
   already animated delivery.
2. Adapt the [contract example](../examples/terrain-walk/terrain.example.json).
   Its node names, sole boxes, dimensions, timing and tolerances are illustrative,
   not defaults for other characters. Freeze the terrain, route, contacts,
   schedule and acceptance limits before comparing attempts. Select the complete
   sole surface and a stable torso region from the source, independently of the
   animation's weights. A box may select part of a fused mesh node.
3. Read `terrain-info` and `rig-info`. Author a normal `skeleton`, `weights`,
   `pose` script using math/numpy only. Root translation moves through the course;
   keep stance feet fixed in world space, lift swing feet over obstacles, and
   solve the legs and body height so those placements remain reachable. Scripts
   receive no extra globals or terrain API: use the frozen grid and schedule
   printed in the briefing. The existing script check stays in force.
4. Build each attempt separately. Failed terrain builds keep an existing delivery
   intact. `--failed` retains the rejected animation for inspection.
5. Inspect the scene, filmstrip, GIF and the worst times in the JSON report. Use
   explicit times around toe-off, landing and interpolation defects. Correct the
   animation, preserve earlier attempts, and rebuild. Never relax a contract to
   make an attempt pass. A new contract begins a new comparison.
6. Select a passing attempt by visual review. Verify leg articulation, weight
   shifts, lack of visible skating, and natural response to the terrain. Report
   numeric results and visual limitations separately.

```powershell
mesh-jig rig-info --source trial/source.glb --out trial/rest
mesh-jig terrain-info --source trial/source.glb --contract trial/terrain.json
mesh-jig terrain-build --source trial/source.glb --script trial/attempts/a01/rig.py --contract trial/terrain.json --out trial/attempts/a01/animated.glb --failed trial/attempts/a01/failed.glb --report trial/attempts/a01/report.json
mesh-jig terrain-check --source trial/source.glb --rig trial/attempts/a01/animated.glb --contract trial/terrain.json --report trial/attempts/a01/recheck.json
mesh-jig terrain-preview --rig trial/attempts/a01/animated.glb --contract trial/terrain.json --out trial/attempts/a01/preview
mesh-jig terrain-preview --rig trial/attempts/a01/failed.glb --contract trial/terrain.json --times 0.625 0.75 0.875 1 --out trial/attempts/a01/detail
mesh-jig terrain-preview --rig trial/attempts/a01/animated.glb --contract trial/terrain.json --times 2.5 2.8 3.1 --aim 0.23 1.4 0.3 --span 0.7 --out trial/attempts/a01/foot
```

`terrain-build` and `terrain-check` exit 0 on a passing contract, 1 on a measured
failure, and 2 on invalid inputs. A build writes `animated.terrain.json` beside
the delivery (or `failed.terrain.json` beside a rejected candidate). It includes
the frozen contract and source/script/animation/contract SHA-256 provenance.
Reports also fingerprint the measurement, rig, skin, GLB and render code plus
numpy's version, so local measurement edits cannot silently share a comparison.
`--report` writes all readings even when delivery fails. `terrain-preview` writes
individual PNGs, `filmstrip.png`, `walk.gif` and `scene.glb`. It draws a fixed
oblique view and a slightly raised side view so the ground is visible.
`--aim X Y Z --span M` makes a fixed close-up in Blender metres; choose the
position of the problem from the source and the posed course. Other parts may
leave a deliberately cropped close-up.

Use `animated.glb` for checks and the character asset. Use `scene.glb` to play the
character and ground together in a glTF animation viewer or game engine. The
preview GIF repeats for inspection; the traversal clip itself is non-looping and
retains its final pose. The ordinary results viewer remains a static model view.
This first version is driven by a coding agent through these commands; it does
not add a paid `agent --workflow terrain` loop or terrain MCP tools.

## Contract v1

Every top-level field and every numeric criterion is required. Unknown
top-level and criteria fields are rejected rather than silently ignored.

| Field | Meaning |
|---|---|
| `version` | `1`. |
| `rig` | Existing rig contract, including fps, weights/bone budgets and optional deformation gates. Exactly one non-loop clip. Avoid the flat `ground_drop_mm_max` gate on a course descending below the source ground. |
| `clip` | The name of that clip. |
| `terrain` | Increasing `x` and `y` coordinates (2–257 each); `heights` is a row per y, column per x. All are finite Blender metres, +Z up, +Y forward. Each cell is split along its lower-left to upper-right diagonal. The rendered triangles and measured surface agree. Vertical walls, overhangs, holes and moving platforms are not represented. |
| `body` | `{node, box: [lo, hi]}` selects source vertices in Blender world coordinates. Their mean is the route anchor. This is a geometric anchor, not a centre of mass. |
| `contacts` | At least two named soles, each with `region: {node, box}` and ordered `stances: [[start, end], ...]` in seconds. Each needs at least two positive-duration stances with gaps between them. Partial first/last stances are permitted. Regions must select vertices, be disjoint, and name unique source mesh nodes; two regions may select disjoint parts of one node. Select soles, not ankle joints. |
| `route` | Timed `[seconds, x, y]` waypoints, beginning at 0 and ending at the clip duration. The target between waypoints is linear. Start and end differ; the route must lie inside the terrain. |
| `sampling` | Integer `hz`, at least twice the rig fps and at most 240; integer `surface_divisions`, 1–8. Each character triangle gets a barycentric lattice with `(n+1)(n+2)/2` points. |
| `criteria` | The six explicit positive limits in the table below; support is at most 1. These are trial data, not package-wide character thresholds. |

Node identity and primitive topology must match the frozen source. Skinning is
sampled from the exported GLB, not by rerunning the authoring function. The time
grid also includes route times, stance endpoints and the midpoint of each
complete swing. Source regions cannot be silently inferred from bone names.
All character surface samples must remain inside the finite terrain: there is
no edge extrapolation to help a model that leaves the course.

## Measurements, gates and score

| Criterion | Reading and action when it fails |
|---|---|
| `penetration_mm_max` | Worst positive terrain height minus sampled character surface height, in mm, over all times. Includes the body and swing feet. Inspect `worst.penetration_mm`; correct sole placement, swing clearance or body reach. |
| `stance_gap_mm_max` | Worst absolute vertical distance from each selected sole vertex to the terrain during its declared stance. A sole bridging a crest can avoid penetration while leaving a gap. Fit its pitch/roll and foothold; do not merely raise the root. |
| `slip_mm_max` | Maximum XY displacement of any selected sole vertex from that stance's first sample. Rotation cannot cancel out by keeping the centroid still. Lock the planted target in world coordinates and check interpolation. |
| `path_error_mm_max` | Worst XY distance between the posed torso anchor and the timed route. Moving an unweighted root or waving limbs in place cannot satisfy it. |
| `support_fraction_min` | Fraction of duration with at least one declared stance sole within the gap tolerance. An interval counts only when both adjacent samples are supported. This is contact evidence, not dynamic stability. |
| `swing_clearance_mm_min` | Minimum across complete swings of each swing's peak lowest-sole-vertex clearance. Every foot must actually lift; one high step cannot hide another dragging step. Penetration separately checks the rest of the swing. Partial swings at clip boundaries are not included in this peak statistic. |

The report includes every gate's value and limit, per-frame feet/penetration/path
readings, each stance's slip and each complete swing's peak clearance. The score
is the equal mean of six diagnostic terms. For an upper limit L, the term is
`max(0, 1 - reading/(2*L))`; for a lower limit L it is
`min(1, reading/L)`. Thus an upper-limit boundary earns 0.5, and extra swing
height beyond the requirement earns no bonus. This is declared-tolerance
agreement, not a calibrated visual-quality score.

Any failed gate, off-terrain sample or original rig refusal makes `eligible`
false and `score` null. `diagnostic_score` remains available when geometry was
valid enough to measure, for diagnosis only. Compare scores only with identical
source, contract and measurement hashes. Existing modelling and ordinary rig results do not
change.

## Limits and verification

Finite temporal and surface samples can miss brief collisions and narrow rocks;
this is not continuous collision detection. Increase sampling when inspecting
fast motions or small features, and treat that as a different contract. Selected
source vertices define contact, so manually verify that the boxes cover the
intended soles. Gaps are vertical distances, not surface-normal distances.

The stage does not calculate forces, friction, centre of mass, balance, falls,
self-intersection, torque, joint limits, or natural walking style. It does not
provide runtime IK or an automatic path planner. The source can remain too rigid
or deform poorly despite correct contact measurements. Inspect the animation
and use the existing rig deformation gates as appropriate.

Tests use separate rigid-box fixtures and known defects, including a collision
that occurs between clear export keys, skating, floating, no progress, missing
swing, malformed contracts, empty/overlapping selectors, terrain boundaries,
world translation, deterministic reports and preservation of an earlier delivery.
The manually worked robot demonstrates this one course. Organic, quadrupedal,
blended-skin and game-engine transfer remain unmeasured.

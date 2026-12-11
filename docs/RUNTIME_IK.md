# Runtime IK implementation benchmark

This optional stage tests code that responds **during execution**. A controller
is called once for every frame, receives the current observations, returns a pose
and persistent state, and is measured immediately. Future events, scenario names,
contracts and previous evaluation results are not passed to the controller.
Traces and GIFs are outputs of that execution, not input animation timelines.

It is a **kinematic proxy-rig benchmark**, separate from [scene construction and
baked traversal](SCENE.md). No engine integration, physics, balance, friction or
full skinned-character collision is established. The trusted driver supplies
route/gait intent and ground observations; the submitted code must implement
the IK solve and runtime response. This does not test autonomous footstep planning
or navigation. V1 has two independent two-bone legs, a pelvis, level rectangular
soles with yaw, and fixed lengths. It does not retarget arbitrary skeletons or
support foot pitch/roll, toe joints or general joint constraints.

## Run a controller

The [baseline](../examples/runtime-ik/controller.py) implements vector arithmetic,
two-bone IK and bounded vertical response itself. There is no exposed host IK
helper. The [example contract](../examples/runtime-ik/runtime.example.json) uses
an analytic plane and controlled changes, so it runs without Blender or assets.

```sh
mesh-jig runtime-ik-info --contract examples/runtime-ik/runtime.example.json
mesh-jig runtime-ik-run --contract examples/runtime-ik/runtime.example.json --controller examples/runtime-ik/controller.py --out local-work/runtime/a01
mesh-jig runtime-ik-preview --contract examples/runtime-ik/runtime.example.json --trace local-work/runtime/a01/raised_turn.json --out local-work/runtime/preview
```

For a scene trial, set `scene.sha256` and `scene.contract_sha256`, freeze start
positions/scenarios and pass `--scene scene.glb --scene-contract scene.json` to
run and preview. Scene inputs use the existing solid/water/decor semantics;
water cannot support a foot. `scene: null` selects the declared analytic plane.
An event patch offsets the existing solid height within an XY rectangle; it does
not manufacture ground over open water. Patches may also remove walkability.
This is an explicit controlled terrain perturbation, not simulated geology.

Every new output directory preserves the submitted controller, frozen contract,
each case's observations/poses/measurements and a summary. Invalid outputs and
operation-budget failures record the frame and observation that caused them.
Preflight syntax/input refusals happen before creating an output directory.
Existing results are never replaced. Keep raw trials in ignored `local-work/`.

## Controller interface and confinement

Author a plain text `controller.py` with:

```python
def init(rig):
    return {'rig': rig}

def step(state, observation):
    # Implement a solve using current observations and state.
    return {'state': state, 'pose': pose}
```

The sketch above is an interface, not a runnable controller. `pose` must contain
`root: [x,y,z]`, `yaw` in radians, and `legs.left` / `legs.right`, each with
`knee: [x,y,z]`, `ankle: [x,y,z]`, and sole `yaw`. Coordinates are Blender metres:
+Z up, +Y forward. Hip positions are independently derived from the root, yaw and
contracted hip width; a controller cannot move a hip independently to hide stretch.

Observations include elapsed `time`, actual `dt`, root/heading intent, current
speed/heading command, and each foot's XY intent, yaw, swing lift, stance status,
stance ID and current ground probes. `changed` signals a newly delivered event.
Ground height is the maximum over a 5×5 sole grid. The driver freezes stance XY
anchors, plans swings and rate-limits turning; it supplies no knees or joint
rotations. Controller state is its only persistent storage.

`controller_vm` interprets an allowlisted Python-like AST. It does **not** call
Python `exec`, `eval`, import machinery or model-defined bytecode. Available
constructs are plain positional functions, numeric arithmetic, comparisons,
if/for/while, return, lists/dicts, subscripts and assignment. Named scalar calls:
`sqrt, sin, cos, acos, asin, atan2, floor, ceil, exp, abs, min, max, len, range`;
`pi` is a constant. Helpers are ordinary interpreted functions. No attributes,
imports, host objects, filesystem, sockets, subprocesses, reflection, classes,
comprehensions, exception handlers, decorators or arbitrary callable values are
exposed. The existing Blender denylist remains unchanged.

Limits bound source size (64 KiB), AST size, call depth, per-frame operations,
collection size, nesting, total value nodes and serialized input/output/state.
Numbers must remain finite within ±1e12; exponent and range sizes are bounded.
Inputs are copied before the controller sees them, so it cannot alter the
evaluator's observations. This deliberately limited interpreter is an execution
boundary, not an assertion that general Python is sandboxed. It has not received
an external security audit. Native engine performance cannot be inferred from it.

## Frozen scenarios and replay resistance

Each case declares duration, repeating frame-interval sequence, initial position,
speed/heading and ordered timed updates. Updates can change speed, heading and/or
the current terrain patch. Frames land exactly on event boundaries. The baseline
suite includes terrain raises/drops, turns, a stop/resume and variable time steps.

The steady and raised-world cases share their initial observation history and
then diverge. A test replays the exact successful steady-world pose sequence:
it passes that original case but fails target, penetration and recovery gates
in the changed world. The evaluated controller must react to feedback to pass
both. These are controlled counterfactuals, **not secret held-out data**. A real
model comparison should freeze the submitted source hash before an evaluator
reveals separately prepared challenge cases; development feedback turns a case
into development data. No paid model comparison or transfer claim accompanies
this implementation.

## Independent gates and scores

Every case must pass every gate; there is no opaque combined score. For maxima,
the diagnostic term is `max(0, 1 - value/(2*limit))`; support's term is its
duration fraction. Execution and repeated-trace equality are separate booleans.

| Gate | Independent reading |
|---|---|
| Execution | Schema, finite values, complete duration and bounded interpreter execution |
| Route and heading | Root XY error against current route intent; yaw error |
| Target response | Submitted ankle distance from current foot/ground/lift intent |
| Contact | Maximum absolute stance sole-corner height gap |
| Support | Duration fraction with a stance and every declared stance foot on dry walkable ground within tolerance |
| Slip | Maximum XY movement of corresponding sole corners within one stance ID, including yaw changes |
| Penetration | 5×5 sole grid and seven samples along each limb axis minus declared limb radius, against actual current solid height |
| Reach and lengths | Desired ankle outside the rest-length reachable interval; actual segment-length errors |
| Knee behavior | Internal knee angle outside its limits and bend-plane error against projected forward direction |
| Continuity | Maximum submitted foot and joint/root displacement divided by actual dt |
| Recovery | First good interval sustained for `recovery_hold_s` after each event, rather than one favorable frame |
| Runtime cost | Maximum interpreted operation count, including initialization; wall-clock p95/init timings reported separately |
| Reproducibility | Two fresh executions produce identical observation/pose/measurement traces, excluding wall-clock timings |

A sudden terrain rise can instantaneously intersect the old foot pose. The
contract explicitly separates **all-frame transient penetration**, which has
its own ceiling, from stricter post-grace penetration/contact/target gates.
`grace_s` is frozen, capped at 0.5 seconds and applies only just after declared
events. Every transient frame remains in the evidence. Recovery requires valid
support, contact/target, penetration and route readings for the frozen sustained
interval. Continuity, length, knee, slip, route and operation limits remain active
during grace. Do not describe a passing post-grace gate as zero total penetration.

These are finite vertical upper-envelope queries, not continuous 3D collision
proof. Proxy contacts are not forces, support is not balance, and observed
recovery is not dynamic stability. Timing depends on host/interpreter overhead;
operation counts are portable but do not price every scalar/native primitive
equally. Wall times cover controller interpretation, validation and copying;
ground queries, measurements and rendering are excluded. Changing sample density
or thresholds establishes a different contract.

## Agent/API workflow

Desktop coding agents may author a controller and call the CLI. A model transport
can expose the confined Python session as its function tools:

```python
from mesh_jig.runtime_ik import Session
session = Session('local-work/runtime', frozen_spec, max_attempts=3,
                  scene_path=scene_path, scene_spec=scene_spec)
brief = session.brief()             # interface, dimensions, limits; no future cases
session.write('a01', controller_source)
report = session.evaluate('a01')
```

The session copies the contract, confines paths, refuses evaluated-attempt edits
and caps evaluation requests. Expose only these methods through a transport, not
the Session object or arbitrary host calls. Transport, model/effort, spend limits,
challenge-case separation and feedback policy belong to the caller. No dedicated
paid `agent --workflow runtime-ik` loop is added. The provided baseline and
[defect fixtures](../examples/runtime-ik/make_defects.py) make the interface and
failure evidence inspectable before commissioning a model to implement it.

Preview HTML provides a frame slider and timestamp-aware playback of recorded
controller outputs; GIFs and before/disturbance/recovered PNGs provide quick
inspection. Scene triangles are drawn with semantic diagnostic colours and
joint proxies are overlaid for visibility. This is not a photoreal render or a
skinned-model/engine test.

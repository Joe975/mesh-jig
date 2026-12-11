# A game-ready character stage (plan)

Status: 4 December 2026. Slices 1 to 4 are built: the package (1), the reference runtime and checker (2), the
Godot addon (3, ported from the reference at 871e2ba4; every in-test and real-model scenario gives the reference's
gate values) and the porting page (4). Slice 5 is part built: the rig stage's ground readings and brief; its
locomotion-set brief section and the choice of rig gates remain. The cross-engine v2 roadmap below was revised on
4 December 2026 after a joint review (Claude, Codex and Gemini): prove the Godot drop-in in a real windowed and
exported build first, harden the neutral contract, then expand the graph in small gated steps without blocking
other engines. See [GAME_READY.md](GAME_READY.md) for what exists
and [GAME_READY_ENGINES.md](GAME_READY_ENGINES.md) for porting it.
The trials on real models are in [KNOWN_GAPS.md](KNOWN_GAPS.md). This page keeps the decisions and the slices still
to do; built detail lives in those pages, not here.

Goal: a stage that takes a rigged, animated GLB and writes a package a game can use with little work: the model, its
clips, a blend graph and IK that adapts to the ground at run time.

The bounded [game agent](GAME_AGENT.md) is implemented for two-bone ground characters, with immutable owner criteria and independent scenarios. A four-legged horse trial found frozen run-slip and minimum-reach defects; it correctly withheld game-ready delivery. Broader positive transfer to other bodies and solver capabilities remains to be measured.

## Decided

1. **Godot is the built target.** Other engines get the neutral sidecar, the reference runtime, the trace checker
   and the porting page. Their users have an AI write the engine side and prove it with `game-check`.
2. **Any model, not only bipeds.** The contract is optional blocks (blend graph, limbs, ground adaptation, aims,
   sockets). Writing `character.json` for an unusual body is itself a benchmark of the model that writes it.
3. **Blending and IK only.** The game owns movement, input, physics and navigation. The runtime never moves the root.
4. **Frozen input, contract, build, independent check, preview.** No combined score; separate gates; exit codes 0
   held, 1 measured failure, 2 invalid input. Every limit a gate uses is a criteria key; unknown keys are refused.
5. **glTF carries what it can; the sidecar carries the rest.** Mesh, skin and clips go through the engine's glTF
   import. The graph, IK, contacts and clip meanings go in `character.runtime.json`, in glTF axes. No authoring
   tool transfers IK or animation trees to an engine; every engine rebuilds them, so they are described once,
   neutrally, and tested by trace.
6. **The reference runtime is the specification.** Runtimes are not compared pose for pose (engines blend
   differently); each must hold the gates on its own trace. Only single-clip playback compares poses.

Decisions made while building, kept here because later slices depend on them:

- The ground a clip is measured against is the rest pose's lowest vertex, as `rig-check` uses. A stance needs at
  least `stance_s_min`; shorter touches are grazes. Travel speed is the median of planted samples; skate is the
  RMS difference from it.
- In a synced blend, phases align at each clip's measured touchdown, cycle frequencies lerp, and a clip in which no
  leg touches down (an idle) runs on its own clock.
- The planted-foot lock is a drift correction, not a pinned point: it cancels the world drift of the contact points
  still on the animation's ground, holds while any contact point touches, is capped at `relock_m`, and fades after
  lift-off.
- A foot keeps its contact's animated clearance above the real ground, and its clearance points (the rest of the
  foot) out of it; a swinging foot looks ahead `lookahead_s`, counting rise above the continued slope.
- A scenario's hash is the SHA-256 of its file's bytes, so any runtime can reproduce it.
- **Only spec what the reference runs and `game-check` verifies** (4 December 2026 review). No unverified
  runtime hints (e.g. inertialization) and no parallel asset format (no FBX export: `character.glb` stays the
  single byte-for-byte source of truth; Unity `glTFast` and Unreal `Interchange` both import glTF).
- **Fail loudly on unsupported features.** v2 adds `version` and a `requires` list that runtimes refuse on,
  rather than warning and playing a wrong pose.
- **Declare axes, facing, handedness and units explicitly.** `-Z` facing is a mesh-jig/Godot convention
  (glTF's spec is `+Z`), and Unreal is Z-up, left-handed and in centimetres. Carry all four in the runtime file
  and cover basis + scale conversion in [GAME_READY_ENGINES.md](GAME_READY_ENGINES.md).
- **Keep `godot/` in place and keep exact-track `clips.json` optional.** Any engine whose importer resamples or
  drops keys may opt into a GLB-hashed `character.clips.json` sidecar without renaming `godot/`.
- **Root motion stays read-only.** If leaps, dodges or attacks need root travel later, emit measured root-delta
  curves as read-only data for the host controller; the runtime still never moves the root.

## Remaining slices

5. **Clips worth packaging, the rest.** The rig stage now reads ground contact as a game would and its brief says
   what makes a clip set packageable. Still to do: a locomotion-set brief section with worked keys (idle, in-place
   gaits, jump) and, once readings have been watched on a few rigs, a decision on which of them become rig gates.
6. **Prove the Godot drop-in and transfer.** Ship a playable windowed and exported Godot sample with a
   game-owned controller, close the observed armour slip/transition failures (walk toe-off skate, turning slip,
   walk/run blend slip), and transfer to real models with no code changes (a second biped, a caterpillar, the
   octopus, the gunship) before `mesh-jig agent --workflow game`.
   *4 December 2026 checkpoint:* the armour package was dropped unmodified into a freshly scaffolded flatscreen
   Godot 4.7.2 project (`CharacterBody3D` over a 1-in-10 slope, `grip.R` socket prop, head aim, slash one-shot).
   Windowed GL Compatibility renders (1280x720) ran with zero errors (~1.5 ms/frame ground-ON, ~0.22 ms ground-OFF)
   and showed the planted sole tracking the slope instead of clipping into it; `--export-pack` packed `character.glb`,
   `character.runtime.json`, `character.clips.json` and `character.tscn` with default `all_resources`, and running
   the isolated `.pck` passed (90 frames, 1.14 ms mean step, 0 warnings, `body_offset_m` up to 33.8 mm, `grip.R`
   tracking live). Remaining in slice 6: fix the armour's clip/blend slip (0.27 m/s walk skate, 0.85 m/s walk/run
   blend slip, turning slip) and run the transfer models.
7. **Contract hardening (pre-v2).** Add `version` + `requires` refusal (with an old-addon test), explicit
   facing/up/handedness/unit fields, and an optional GLB-hashed `character.clips.json` at the package root.
8. **v2a: Typed state conditions and event delivery.** Bool/float parameter conditions on `states` (unlocking
   `grounded` -> jump/fall/land), explicit transition priority and interrupted-fade semantics, and delivering
   measured foot touchdowns as named events (`leg.L_down`, etc.) with loop-wrap, variable-dt and deduplication
   tests. Each feature lands in `game_runtime.py` + `test_game_check.py` first, then ports to Godot by diff.
9. **v2b: Additive layers, then `blend2d` prototype.** Additive layers with an explicit reference pose, no stance
   voting and fade gates across base states. Prototype one directional `blend2d` gait set with vector travel and
   diagonal-slip measurement only after the rig stage authors directional/turn clips.
10. **Later.** Sole pitch and roll to the ground normal, footstep choice off edges, keeping shins and bodies out
    of risers, turn in place, read-only root-delta curves for one-shots, face merged into the body skeleton
    (morph/face stage), spring-bone secondary motion, a merged-skin copy, and web/Unity/Unreal runtimes or native
    importers.

Each slice ends with something that runs and tests that fail without it.

## Not planned

Physics (balance, ragdoll, pushes; contacts stay geometric), root motion, Humanoid retargeting, mocap, navigation,
a player controller.

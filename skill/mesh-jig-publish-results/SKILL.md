---
name: mesh-jig-publish-results
description: Keep mesh-jig runs private by default and prepare selected public showcases with runtime, token usage, cost, chosen images and GLB models. Use when sharing results, publishing a benchmark or deciding which run artifacts may be committed.
---

# Share selected results

## Publish benchmark failures

These results benchmark what the model produced. When publishing a run, include its available model,
animations and IK/game scene even when they are messy or fail qualification. A renderable failed runtime can
be shown as an **experimental diagnostic**; it must not be described as an accepted game-ready delivery.
Keep specific failed checks, incomplete attempt counts and cost limitations visible beside the selected result.
Do not silently omit a failed stage, hand-repair its output or relax its gates to make the benchmark look better.

Use the model's existing candidate package. Prepare and seal the anonymous runtime sidecar against the exact
sanitized public GLB, then review actual scene playback and controls. Verify browser/reference agreement
separately from animation/contact quality: physical failures remain failed and are evidence worth showing.
Privacy, export validation and unsupported runtime capabilities still apply. If the output cannot render,
show the available native clips or diagnostic images and explain that limitation; do not present an invented
or repaired scene as the model's result. Keep any necessary harness repair separate from the model's work.

## Reference-site publishing

For a clip intended to loop, check the packaged GIF and animated model through three consecutive wraps at
normal speed. Look for held frames and abrupt changes in speed as well as matching poses. Label
user-directed manual seam repairs and keep the original benchmark outputs and measurements identifiable.

For every model listed in the gallery that used video to author an animation, publish a reviewed GIF and still poster under its viewer. Map the selected model and actual clip label to the take used. Reuse a sealed reference across models only when their run records confirm the same input. Manual selection, All animations and each comparison viewer follow their own active clip. Omit the panel for unmapped clips and models outside the gallery. Keep source videos and run records private.

Each section opens with the heading, then the reference sheet. By default, the explorer is the sheet's immediate next element.
One short `sheet_link` to the subject's companion demo may sit between them, as with the horse meadow and cyborg gym.
Put result-specific playback links (`result_link`) below the explorer. Keep selected-model metrics and
warnings visible in its caption, with aggregate scores and provenance in collapsed context below.

Keep the page introduction under 35 words.

Keep Joe's page decisions listed in the private guide's "Page rules from Joe's notes" (`docs/REFERENCE_SITE.md`):
the two top-three leaderboards, best-result and three-quarter defaults, the Contract and Cost lines, one-line
stage cards, the GIF button in the viewer bar, linked honorable mentions, and no gunship, sky-whale, static
motion strips or download rows. Regenerate from the generator; do not restore removed blocks.

Start from the latest authoritative source and fetched public commit. Check leases and concurrent work; use isolated
worktrees and preserve all current selections, GLBs, framing, clip labels, links, comparison and GIF controls.
Change the generator and regenerate the page: a shortened data note, CSS hiding rule or generated-HTML-only edit
cannot enforce this invariant. Run source regression tests with a long-note fixture, public checks for every section,
browser checks at desktop/mobile sizes and the privacy/pre-push guards. In the browser, open any changed links and
verify the intended subject, model and clip. Check that the embedded reference follows the active clip when one
is available. Review the narrow diff, publish only when authorized, then verify the exact remote commit,
Pages deployment and live layout. Keep private tools/docs and raw artifacts out of the public inventory.
In the private source checkout, the "How" section of `docs/REFERENCE_SITE.md` is the whole procedure for
publishing runs: `tools/site/publish.py add`, `build`, `check` and `ship` (or `dry-run`), with each run's facts
read from its `publish.json` record. Read that section and the page rules beside it; nothing else is needed.

## Selected result packages

Keep the complete run private. Publish a small, newly generated package under `showcase/<slug>/`.
The helper copies only explicitly selected inputs; it never copies a run directory, transcript or raw report.
It does not commit or push.

## Keep ordinary runs out of Git

Before a new run, use `local-work/<run>/` or another ignored directory. Check the planned path with
`git check-ignore`; check `git ls-files` too, because an ignore rule does not protect already tracked files.
The public repository ignores `local-work/`, `experiments/`, `private/`, attempt and agent directories.
Never force-add raw runs. Keep full private records in a separate private repository or normal backup.

If private material is already committed, preserve it locally and inspect the history before publishing.
Deleting it in a later commit or adding .gitignore does not remove its ancestors. Do not merge private
research history into the public branch. A fresh clone of the public repository is a suitable publication
checkout; no history rewrite is needed for an ordinary new showcase.

On a fresh public clone, create/install its virtual environment and enable the local push guard once:

```text
<venv-python> <checkout>/skill/mesh-jig-publish-results/scripts/curate.py protect --repo <public-checkout>
```

Git does not clone hooks. `protect` uses the active virtual environment and preserves an existing custom
hook; integrate the guard into such a hook deliberately. Reinstall after moving the checkout or environment.

## Prepare the selected package

Ask only for missing choices that affect what is shared: run/scope, cost provenance and selected visual assets.
A request to create this skill is not permission to publish a real run. A request to publish selected results
authorizes preparing and reviewing that selection; resolve unknown sources or scope before making claims.

Use the checkout's virtual-environment Python and absolute paths. Replace the symbolic paths below with
absolute paths for that machine:

```text
<venv-python> <checkout>/skill/mesh-jig-publish-results/scripts/curate.py prepare --report <private-report.json> --out <private-draft-directory> --title "Haiku 5.5: first five attempts" --driver "mesh-jig API agent via OpenRouter" --scope "Five successful evaluations, one run" --cost-kind reported --effort low --evaluation <selected-eval.json> --image <selected-render.png> --glb <selected-model.glb>
```

`--image`, `--glb` and `--note` may repeat. Without visual arguments it produces a metrics-only package.
With `--evaluation`, the package also carries that build's front outline overlap as `outline-front.png`
(eval.json `overlays.front`: grey both, red only the reference, blue only the model). `--outline` names a different
front overlap PNG. Packages sealed before 24 Nov 2026 have none and are not redone.
`--animation` selects a short animated GIF. It is rebuilt from RGB frames without comments or source metadata,
limited to 10 MB, 180 frames, 15 seconds and 1280 pixels per side. Review its visible content before sealing.
The output directory must be new. Output filenames are generic, not the source filenames.

The helper extracts a fixed set of model, usage, runtime, completion and evaluation fields. It excludes
project paths/names, endpoints, timestamps, prompts, freeform agent summaries/errors and per-call logs.
Missing metrics remain unknown. Supply public context with `--scope` and short `--note` arguments;
these are intentional public prose, so review them too.

- Label cost `reported`, `estimated`, or `unavailable`. A subscription/list-price estimate is not an invoice.
- Runtime is the selected report's wall time. Say whether the report covers a fresh run or a continuation.
  Do not pair continuation tokens/cost with total-run runtime or the wrong model's result.
- Input/cache counters are provider-defined. Completion tokens include reasoning where the report says so;
  reasoning is a subset, not extra output to add again. Do not infer model calls from driver turns.
- Choose the evaluation and model from the stated scope. The tool cannot prove that arbitrary selected files
  belong together. Verify model/driver/effort, successful attempt count and evaluation/model pairing locally.
- Preserve relevant limitations: one run is not a general ranking; different drivers/prompts are different
  workflows; a changing checkout is not a frozen benchmark. Numeric score is not finished visual quality.

Images are decoded to a fresh RGB/RGBA PNG, removing EXIF, text and other metadata. Animated GIFs use bounded,
fresh RGB frames and canonical encoding; the guard refuses changed bytes or extra metadata. GLBs retain core glTF 2
geometry/materials/animation, remove names/extras/generator metadata, repack referenced buffer views and
normalize embedded images. External URIs, unknown fields and glTF extensions are refused. Do not bypass a
refusal: export a supported self-contained GLB or omit it. `.blend` and raw scripts/logs are never allowed.

## Review and seal

Read the generated README and summary, inspect every output image for visible personal data, and render
or view each sanitized model. Compare it with the selected original for geometry, materials and animation
as applicable. Metadata removal does not remove sensitive text baked into pixels, textures or geometry.
Keep references private unless the user explicitly selected them for sharing.

After that review:

```text
<venv-python> <checkout>/skill/mesh-jig-publish-results/scripts/curate.py seal --package <private-draft-directory>
```

This writes `release.json`, pinning the exact public bytes by SHA-256. It is a record of the reviewed bytes,
not proof that their visible content is non-sensitive. If anything changes, review and seal a new package.

## Install and publish

Install only that sealed package into a clean public checkout:

```text
<venv-python> <checkout>/skill/mesh-jig-publish-results/scripts/curate.py install --package <private-draft-directory> --repo <public-checkout> --slug haiku-55-first-five
<venv-python> <public-checkout>/tools/check_publication.py HEAD
```

For several already reviewed and sealed packages, run a single explicit batch:

```text
<venv-python> <checkout>/skill/mesh-jig-publish-results/scripts/curate.py install-many --repo <public-checkout> --package first-result <first-private-package> --package second-result <second-private-package>
```

Each `--package` takes a slug and absolute package path. All inputs are validated before writes; one full
baseline audit covers the batch. The inventory is updated once. Do not edit that checkout concurrently.
The command does not commit or push, and it does not replace the post-commit or pre-push audits below.
On failure, inspect the reported state before retrying. The [publication policy](../../docs/PUBLICATION.md)
explains locking and recovery limits.

`install` refuses a dirty public checkout or an existing showcase name, validates all files, copies the
package and adds only its exact paths to `PUBLIC_FILES.txt`. Review the diff, then stage the explicit
`showcase/<slug>/` path and inventory file. Commit with the public checkout's normal attribution settings,
rerun the guard against the new commit, and push only the intended public branch if publishing is authorized.
Do not use `git add .`, `--all`, `--mirror`, disable the guard or import private commits.

The guard checks each historical showcase against its own manifest. It permits selected PNG/GLB files only
inside a valid sealed showcase, rejects altered bytes and catches raw artifacts elsewhere. Existing software
files still use the public inventory. See [publication policy](../../docs/PUBLICATION.md).

When reporting, distinguish prepared/committed/pushed state, list what was included, and confirm the private
run stayed untouched. Give the public metrics with their scope and cost provenance. Link to the showcase
only after it exists; never expose the source run paths in public prose.

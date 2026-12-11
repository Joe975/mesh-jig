"""Generate and audit a six-view sheet before a person or agent reviews its anatomy and cameras."""
from __future__ import annotations

import base64
import contextlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageOps

from . import llm, project, reference_audit, sheet, silhouette


CANVAS = (1536, 1024)
GRID = [["front", "side", "top"], ["rear", "right", "underside"]]
AXES = {"front": ("width", "height"), "side": ("depth", "height"), "top": ("width", "depth")}
PAIRS = [[above, below] for above, below in zip(*GRID)]
MIN_IOU = 0.95
MAX_SPREAD = 5.0
ATTEMPTS = 3
MARGIN = 0.07
IMAGE_MODEL = "gpt-image-2"
Generator = Callable[[str, tuple[Path, ...]], bytes]

PROJECTION_PROMPT = """Create one landscape 3:2 production reference sheet with two rows of three views. Put
front, anatomical left profile, and top in the first row; rear, anatomical right profile, and underside below.
Use six orthographic cameras around one fixed pose. The left profile faces page left and the right profile
faces page right. Look straight down for top and straight up for underside, with the subject's front pointing
down the page in both. Opposite views show the same projected outline after a horizontal flip. Show the
surfaces and occlusion appropriate to each camera. Use one pixel scale across the sheet, wide blank gutters,
and a flat white background. Keep every silhouette inside its cell. No labels, lines, shadows, or extra views."""


def openai_generator(size: tuple[int, int] = CANVAS) -> Generator:
    """Resolve an image client once. Call only the official OpenAI endpoint with the configured key."""
    try:
        from openai import OpenAI, OpenAIError
    except ImportError:
        raise ValueError('from the Mesh Jig checkout, install the image extra with pip install -e ".[images]"') from None
    settings = dict(os.environ)
    llm.load_env_file(env=settings)
    if not settings.get("OPENAI_API_KEY"):
        llm.load_env_file(str(Path.home() / ".config" / "llm.env"), env=settings)
    key = settings.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("reference generation needs OPENAI_API_KEY in the environment or configured key file")
    client = OpenAI(api_key=key, base_url="https://api.openai.com/v1", timeout=240, max_retries=0)

    def image_call(prompt: str, inputs: tuple[Path, ...]) -> bytes:
        options = {"model": IMAGE_MODEL, "prompt": prompt, "n": 1, "quality": "medium",
                   "size": f"{size[0]}x{size[1]}", "output_format": "png"}
        try:
            if inputs:
                with contextlib.ExitStack() as stack:
                    files = [stack.enter_context(path.open("rb")) for path in inputs]
                    response = client.images.edit(image=files, **options)
            else:
                response = client.images.generate(**options)
        except OpenAIError as error:
            status = getattr(error, "status_code", None)
            detail = f"HTTP {status}" if status else type(error).__name__
            raise ValueError(f"OpenAI image request failed ({detail})") from None
        encoded = response.data[0].b64_json if response.data else None
        if not encoded:
            raise ValueError("OpenAI returned no reference image")
        return base64.b64decode(encoded, validate=True)

    return image_call


def guide_dimensions(boxes: dict[str, tuple[int, int]], canvas: tuple[int, int] = CANVAS) -> dict[str, int]:
    """Use the most elongated master axis, then size the other two from the views sharing it."""
    def elongation(view: str) -> float:
        w, h = boxes[view]
        return max(w, h) / min(w, h)

    master = max(AXES, key=elongation)
    width, height = boxes[master]
    primary = AXES[master][0 if width >= height else 1]
    proportions = {primary: 1.0}
    for view, axes in AXES.items():
        if primary in axes:
            index = axes.index(primary)
            proportions[axes[1 - index]] = boxes[view][1 - index] / boxes[view][index]

    frame_width, frame_height = canvas
    usable_w = math.floor((frame_width // 3) * (1 - 2 * MARGIN))
    usable_h = math.floor((frame_height // 2) * (1 - 2 * MARGIN))
    if min(usable_w, usable_h) < 1:
        raise ValueError("reference canvas is too small for the six-view guide")
    limits = {"width": usable_w, "height": usable_h, "depth": min(usable_w, usable_h)}
    scale = min(limits[axis] / ratio for axis, ratio in proportions.items())
    return {axis: max(1, round(proportions[axis] * scale)) for axis in limits}


def guide(image: Image.Image, panels: dict[str, list[int]]) -> tuple[Image.Image, dict[str, int]]:
    """Build a silhouette conditioning image. The returned sheet itself will still come from the generator."""
    masters = {}
    for name in AXES:
        pixels = np.asarray(image.crop(panels[name]).convert("RGBA"), dtype=np.int16)
        mask = reference_audit.opaque_outline(pixels, 24)
        box = silhouette.bbox(mask)
        if box is None:
            raise ValueError(f"no foreground in {name} to guide the next reference image")
        masters[name] = Image.fromarray(mask).crop(box)
    dimensions = guide_dimensions({name: mask.size for name, mask in masters.items()})
    canvas = Image.new("RGB", CANVAS, "white")
    cell_w, cell_h = CANVAS[0] // 3, CANVAS[1] // 2
    for column, (name, (x_axis, y_axis)) in enumerate(AXES.items()):
        width, height = dimensions[x_axis], dimensions[y_axis]
        mask = masters[name].resize((width, height), Image.Resampling.NEAREST).convert("L")
        x = column * cell_w + (cell_w - width) // 2
        for row in range(2):
            y = row * cell_h + (cell_h - height) // 2
            canvas.paste((100, 106, 114), (x, y, x + width, y + height), mask)
            mask = ImageOps.mirror(mask)
    return canvas, dimensions


def _json(path: Path, data: dict) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def _measure(path: Path) -> dict:
    with Image.open(path) as image:
        try:
            panels = sheet.grid_crops(image, GRID)
        except ValueError:
            panels = sheet.grid_crops(image, GRID, find_gutters=True)
        projection_axes = {view: AXES[pair[0]] for pair in PAIRS for view in pair}
        comparisons = [{"name": axis, "dimensions": [[view, ("width", "height")[axes.index(axis)]]
                                                      for view, axes in projection_axes.items() if axis in axes]}
                       for axis in ("width", "depth", "height")]
        config = {"mode": "background", "panels": panels, "comparisons": comparisons,
                  "outline_pairs": PAIRS, "tolerance_pct": MAX_SPREAD}
        report, aligned = reference_audit.inspect_sheet(image, config)
    for index, masks in aligned.items():
        item = report["outline_comparisons"][index - 1]
        name = f"outline-{index:02}.png"
        reference_audit.outline_overlay(item, *masks).save(path.parent / name)
        item["overlay"] = name
    _json(path.parent / "audit-config.json", config)
    _json(path.parent / "audit.json", report)
    overlaps = [item["iou"] or 0 for item in report["outline_comparisons"]]
    spreads = [item["spread_pct"] for item in report["comparisons"]]
    passed = sum(value >= MIN_IOU and not item["touches_panel_edge"]
                 for value, item in zip(overlaps, report["outline_comparisons"]))
    passed += sum(item["within_tolerance"] for item in report["comparisons"])
    shortfall = sum(max(0, MIN_IOU - value) for value in overlaps)
    shortfall += sum(max(0, value - MAX_SPREAD) for value in spreads) / 100
    return {"panels": panels, "checks_passed": passed, "shortfall": shortfall}


def _handoff(root: Path, candidate: Path, measurement: dict, prompt: str | None,
             height: float | None, length: float | None) -> None:
    top = next(shot for shot in sheet.STANDING_SHOTS if shot["name"] == "top")
    shots = [shot for shot in sheet.STANDING_SHOTS if shot["name"] != "hero"]
    shots.append({**top, "name": "underside", "cam_pos": [0, -3, 0]})
    model = {"shots": shots, "join": False}
    if height is not None:
        model.update(height_m=height, stage_scale=1 / height)
    if length is not None:
        model.update(length_m=length, forward="-Z")
    crops = {name: {"box": box} for name, box in measurement["panels"].items()}
    shutil.copyfile(candidate, root / "sheet.png")
    _json(root / "jig.json", {"name": root.name, "model": model,
                             "criteria": {"views": {name: 1 for name in crops}, "light": "camera"},
                             "sheet": {"source": "sheet.png", "crops": crops}})
    (root / "brief.md").write_text((prompt or "Match the design, pose, and materials shown in the reference views.")
                                  + "\n", encoding="utf-8")
    sheet.write_refs(project.load(root))


def run(*, image: Path | None = None, prompt: str | None = None, height: float | None = None,
        length: float | None = None, out: Path | None = None, generate: Generator | None = None) -> tuple[Path, dict]:
    """Run the measured image loop. Numeric passes still go to visual review."""
    prompt = prompt.strip() if prompt else None
    if bool(image) == bool(prompt):
        raise ValueError("give one image or one nonempty description")
    if height is not None and length is not None:
        raise ValueError("give only one physical dimension")
    for scale in (height, length):
        if scale is not None and (not math.isfinite(scale) or scale <= 0):
            raise ValueError("physical size must be a positive finite number of metres")
    original = None
    if image is not None:
        with Image.open(image) as opened:
            oriented = ImageOps.exif_transpose(opened)
            mode = "RGBA" if "A" in oriented.getbands() or "transparency" in oriented.info else "RGB"
            original = oriented.convert(mode)
    model = IMAGE_MODEL if generate is None else None
    generate = generate if generate is not None else openai_generator()
    if out is None:
        parent = Path.cwd() / "local-work"
        parent.mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="reference-", dir=parent))
    else:
        out = out.resolve()
        out.mkdir(parents=True)
    sources = ()
    if original is not None:
        source = out / "source.png"
        original.save(source)
        sources = (source,)
    identity = f"Subject description:\n{prompt}" if prompt else "Use the supplied source image for the subject's design."
    initial_prompt = f"{identity}\n\n{PROJECTION_PROMPT}"
    report = {"state": "needs_repair", "visual_review": "pending", "model": model,
              "physical_size_m": {name: value for name, value in (("height", height), ("length", length))
                                  if value is not None},
              "contract": {"min_outline_iou": MIN_IOU, "max_dimension_spread_pct": MAX_SPREAD,
                           "attempt_limit": ATTEMPTS}, "attempts": [], "selected": None}
    best = None
    for index in range(1, ATTEMPTS + 1):
        folder = out / f"attempt-{index:02}"
        folder.mkdir()
        entry = {"attempt": index, "directory": folder.name}
        report["attempts"].append(entry)
        inputs = sources
        instruction = initial_prompt
        if best is not None:
            previous, measurement = best
            with Image.open(previous) as candidate:
                conditioning, dimensions = guide(candidate, measurement["panels"])
            entry["guide_dimensions_px"] = dimensions
            guide_path = folder / "guide.png"
            conditioning.save(guide_path)
            inputs = (guide_path, *(sources or (previous,)))
            instruction = ("The first image is the calibrated sheet silhouette guide. Fill the interior of each "
                           "existing silhouette with the appropriately visible surfaces. Preserve its exact outer "
                           f"shape, placement, and scale. The subject is {dimensions['width']} px wide, "
                           f"{dimensions['depth']} px from front to back, and {dimensions['height']} px high. "
                           "The second image guides identity and materials.\n\n"
                           f"{initial_prompt}")
        elif index > 1:
            instruction += "\nKeep uninterrupted white strips between the three columns and two rows."
        (folder / "prompt.txt").write_text(instruction + "\n", encoding="utf-8")
        entry["inputs"] = [path.relative_to(out).as_posix() for path in inputs]
        candidate = folder / "sheet.png"
        try:
            candidate.write_bytes(generate(instruction, inputs))
        except (OSError, ValueError) as error:
            entry["error"] = str(error)
            break
        try:
            measurement = _measure(candidate)
        except (OSError, ValueError) as error:
            entry["error"] = str(error)
            _json(out / "result.json", report)
            continue
        entry["checks_passed"] = measurement["checks_passed"]
        rank = (measurement["checks_passed"], -measurement["shortfall"])
        if best is None or rank > (best[1]["checks_passed"], -best[1]["shortfall"]):
            best = (candidate, measurement)
            report["selected"] = folder.name
        _json(out / "result.json", report)
        if measurement["checks_passed"] == 6:
            report["state"] = "review"
            break
    if best is not None:
        _handoff(out, *best, prompt, height, length)
    _json(out / "result.json", report)
    return out, report

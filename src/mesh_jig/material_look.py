"""Pictures of a material finish: a base GLB and its finished copy rendered in Blender's Cycles under a warm raking
key and a cool fill (`material_look_blender`), then put on sheets. The modelling renderer shades base colour only;
these are where normal maps, roughness, AO and metal can be judged.

Writes OUT/base_<view>.png and OUT/finished_<view>.png (front, hero, side, rear, closeup), OUT/showcase.png (the
finished views in a row) and OUT/flat_vs_finished.png (base and finished hero, then base and finished close-up).
"""
from __future__ import annotations

from pathlib import Path
import subprocess

from PIL import Image

from . import build, cpu

VIEWS = ("front", "hero", "side", "rear", "closeup")
SCRIPT = Path(__file__).with_name("material_look_blender.py")
OK_MARK = "MESH_JIG_MATERIAL_LOOK_OK"
TIMEOUT_S = 1800


def command(blender: str, base: Path, finished: Path, out: Path, closeup=None, samples: int = 32,
            threads: list[str] | None = None) -> list[str]:
    argv = [blender, "--background", "--factory-startup", *(threads or []), "--python", str(SCRIPT), "--",
            "--out", str(out), "--samples", str(samples), "--glb", "base", str(base), "--glb", "finished", str(finished)]
    if closeup:
        argv += ["--closeup", *map(str, closeup)]
    return argv


def row(paths: list[Path]) -> Image.Image:
    images = [Image.open(p).convert("RGB") for p in paths]
    canvas = Image.new("RGB", (sum(i.width for i in images), max(i.height for i in images)))
    x = 0
    for image in images:
        canvas.paste(image, (x, 0))
        x += image.width
    return canvas


def sheets(out: Path) -> dict:
    found = {}
    finished = [out / f"finished_{v}.png" for v in VIEWS]
    if all(p.is_file() for p in finished):
        row(finished).save(out / "showcase.png")
        found["showcase"] = str(out / "showcase.png")
    pair = [out / n for n in ("base_hero.png", "finished_hero.png", "base_closeup.png", "finished_closeup.png")]
    if all(p.is_file() for p in pair):
        row(pair).save(out / "flat_vs_finished.png")
        found["flat_vs_finished"] = str(out / "flat_vs_finished.png")
    return found


def render(base: str | Path, finished: str | Path, out: str | Path, *, closeup=None, samples: int = 32,
           blender: str | None = None, runner=subprocess.run) -> tuple[dict, str]:
    """-> (pictures by name, '' or the error). `closeup`: (x, y, z, r) in Blender metres, +Z up, front +Y."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    blender = blender or build.find_blender()
    if not blender:
        return {}, f"Blender not found: set {build.BLENDER_ENV} to the executable"
    limit = cpu.govern()
    argv = command(blender, Path(base).resolve(), Path(finished).resolve(), out.resolve(), closeup, samples,
                   cpu.blender_threads(limit))
    try:
        done = runner(argv, capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return {}, f"the material render took longer than {TIMEOUT_S} s"
    log = (done.stdout or "") + (done.stderr or "")
    if OK_MARK not in log:
        return {}, "the material render failed: " + log[-1500:]
    return sheets(out), ""

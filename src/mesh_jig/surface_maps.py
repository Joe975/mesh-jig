"""Surface maps for the material stage: a tangent-space normal map and a glTF ORM map per surface, seamless so an
entry of `material_review` can `tile` them.

Two sources, one output:

- code (`from_script`): a script names its surfaces in `SURFACES = {name: tile_mm}` and defines
  `surface(name, u, v)`, returning a height field in millimetres and optional roughness, AO and metallic over one
  periodic tile (`surface_run`). Normals come from the height's gradient at the tile's real size; AO defaults to
  the height's cavities. Run twice in a child process; the two runs must agree.
- image (`from_image`, optional): an image model draws a flat swatch of the surface from the reference pictures,
  then a normal, a roughness and an AO map of that swatch (the Nano Banana technique of the stone statue and the
  pirate cat). The maps are made seamless by a half-offset cross-fade. Needs an image API key.

Both write `<out>/<name>-normal.png` (OpenGL, +Y up), `<out>/<name>-orm.png` (linear R = AO, G = roughness,
B = metallic) and `<out>/<name>-preview.png` (the maps lit from the upper left and tiled 2 x 2, so a seam or a
wrong-handed relief shows), and `<out>/maps-sheet.png` with every surface in a row.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from typing import Callable

import numpy as np
from PIL import Image

from . import llm, script_check

ALLOWED_IMPORTS = {"math", "random", "numpy"}
RUN_TIMEOUT_S = 120
SIZE = 512
LIGHT = np.array([-0.55, 0.55, 0.63])       # tangent space: from the upper left, as the showcase's key light
CONTRACT = (
    "A surface-map script imports only math, random and numpy. It sets SURFACES = {name: tile_mm}, the width of one "
    "square tile on the model in millimetres, and defines surface(name, u, v). u and v are square arrays of tile "
    "coordinates in [0, 1), u across and v down; the tile repeats, so build patterns from whole periods of u and v "
    "(np.sin(2 * np.pi * k * u) with integer k, or noise summed over integer frequencies) and it tiles with no seam. "
    "Return {'height': millimetres (required), 'roughness': 0..1, 'ao': 0..1, 'metallic': 0..1}; each optional "
    "channel is an array or a number. Normals come from the height at the tile's real size, so a 0.3 mm weave rib "
    "on a 12 mm tile reads as fine relief. AO defaults to the height's cavities, roughness to 0.8, metallic to 0. "
    "In material_review, set an entry's tile to (atlas span on the model in mm) / tile_mm, roughly.")


@dataclass
class Result:
    surfaces: dict = field(default_factory=dict)      # name -> {"tile_mm", "normal", "orm", "preview"}
    problems: list = field(default_factory=list)
    sheet: str | None = None

    @property
    def ok(self) -> bool:
        return bool(self.surfaces) and not self.problems

    def lines(self) -> list[str]:
        out = [f"{name}: tile {s['tile_mm']:g} mm -> {s['normal']}, {s['orm']}" for name, s in self.surfaces.items()]
        out += [f"problem: {p}" for p in self.problems]
        if self.sheet:
            out.append(f"sheet: {self.sheet}")
        return out


# -- from height to maps ----------------------------------------------------------------------------------------------

def normals(height_mm: np.ndarray, tile_mm: float) -> np.ndarray:
    """Tangent-space unit normals of a periodic height field, OpenGL convention: +X right, +Y up the image."""
    step = tile_mm / height_mm.shape[1]
    gx = (np.roll(height_mm, -1, axis=1) - np.roll(height_mm, 1, axis=1)) / (2 * step)
    gy = (np.roll(height_mm, -1, axis=0) - np.roll(height_mm, 1, axis=0)) / (2 * step)   # rows run down
    n = np.stack([-gx, gy, np.ones_like(gx)], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def cavity_ao(height_mm: np.ndarray, strength: float = 0.6) -> np.ndarray:
    """AO from how far each point sits below its periodic neighbourhood's mean height."""
    size = height_mm.shape[0]
    k = np.fft.fftfreq(size)
    sigma = size / 48
    kernel = np.exp(-2 * (np.pi * sigma) ** 2 * (k[:, None] ** 2 + k[None, :] ** 2))
    blurred = np.real(np.fft.ifft2(np.fft.fft2(height_mm) * kernel))
    depth = blurred - height_mm
    scale = np.percentile(np.abs(depth), 99) or 1.0
    return 1 - strength * np.clip(depth / scale, 0, 1)


def seamless(arr: np.ndarray) -> np.ndarray:
    """Cross-fade with a half-offset copy, which is continuous across the wrap and takes over at the edges."""
    h, w = arr.shape[:2]
    ramp = lambda n: 1 - np.abs(np.linspace(-1, 1, n))
    weight = np.clip(np.outer(ramp(h), ramp(w)) * 2.5, 0, 1)
    weight = weight[..., None] if arr.ndim == 3 else weight
    return arr * weight + np.roll(arr, (h // 2, w // 2), axis=(0, 1)) * (1 - weight)


def to_png(arr01: np.ndarray, path: Path) -> None:
    Image.fromarray(np.round(np.clip(arr01, 0, 1) * 255).astype(np.uint8)).save(path)


def lit(n: np.ndarray, ao: np.ndarray, rough: np.ndarray, metal: np.ndarray) -> np.ndarray:
    """A grey (or gold, where metallic) swatch under one light from the upper left: Lambert and a Blinn highlight."""
    light = LIGHT / np.linalg.norm(LIGHT)
    half = light + np.array([0, 0, 1.0])
    half /= np.linalg.norm(half)
    diffuse = np.clip(n @ light, 0, 1)
    shine = 2 / np.maximum(rough, 0.05) ** 4
    spec = np.clip(n @ half, 0, 1) ** shine[...] * (1 - rough) ** 2
    base = np.array([0.55, 0.55, 0.55]) * (1 - metal[..., None]) + np.array([0.85, 0.62, 0.25]) * metal[..., None]
    colour = base * (0.15 + 0.85 * diffuse[..., None]) * ao[..., None] * (1 - 0.4 * metal[..., None])
    colour += (spec[..., None] * (0.25 + 0.75 * metal[..., None]) * (base * metal[..., None] + (1 - metal[..., None])))
    return np.clip(colour, 0, 1)


def write_maps(name: str, n: np.ndarray, ao: np.ndarray, rough: np.ndarray, metal: np.ndarray, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    files = {"normal": out / f"{name}-normal.png", "orm": out / f"{name}-orm.png", "preview": out / f"{name}-preview.png"}
    to_png((n + 1) / 2, files["normal"])
    to_png(np.stack([ao, rough, metal], axis=-1), files["orm"])
    swatch = lit(n, ao, rough, metal)
    to_png(np.tile(swatch, (2, 2, 1)), files["preview"])
    return {key: str(path) for key, path in files.items()}


def sheet(result: Result, out: Path, cell: int = 256) -> str | None:
    rows = [(name, s) for name, s in result.surfaces.items()]
    if not rows:
        return None
    canvas = Image.new("RGB", (cell * 3, cell * len(rows)), "white")
    for i, (_, s) in enumerate(rows):
        for j, key in enumerate(("normal", "orm", "preview")):
            canvas.paste(Image.open(s[key]).convert("RGB").resize((cell, cell)), (j * cell, i * cell))
    path = out / "maps-sheet.png"
    canvas.save(path)
    return str(path)


# -- code ------------------------------------------------------------------------------------------------------------

def check_script(script: str | Path) -> list[str]:
    source = Path(script).read_text(encoding="utf-8")
    return [p.replace("(the runner calls surface() then exports)", "(the runner calls surface(name, u, v))")
            for p in script_check.check_script(source, required=("surface",), allowed_imports=ALLOWED_IMPORTS)]


def run(script: str | Path, out: Path, size: int = SIZE, python: str = sys.executable) -> dict:
    """Run the script once into `out`. -> surface_run's record, with "error" on a failure."""
    out.mkdir(parents=True, exist_ok=True)
    runner = Path(__file__).with_name("surface_run.py")
    with tempfile.TemporaryDirectory() as cwd:
        try:
            done = subprocess.run([python, "-I", "-B", str(runner), str(Path(script).resolve()), str(size),
                                   str(out.resolve())], cwd=cwd, capture_output=True, text=True, errors="replace",
                                  timeout=RUN_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return {"error": f"the script did not finish within {RUN_TIMEOUT_S} s", "surfaces": {}, "problems": []}
    record_path = out / "run.json"
    if not record_path.is_file():
        tail = "\n".join((done.stderr or done.stdout).strip().splitlines()[-8:])
        return {"error": f"the runner exited with code {done.returncode}:\n{tail}", "surfaces": {}, "problems": []}
    return json.loads(record_path.read_text(encoding="utf-8"))


def from_script(script: str | Path, out: str | Path, size: int = SIZE, python: str = sys.executable) -> Result:
    """Refuse, run twice, compare, and write each surface's maps into `out`."""
    out = Path(out)
    res = Result()
    refused = check_script(script)
    if refused:
        res.problems += [f"refused before running: {p}" for p in refused]
        return res
    with tempfile.TemporaryDirectory() as scratch:
        runs = [Path(scratch) / "run1", Path(scratch) / "run2"]
        records = [run(script, folder, size, python) for folder in runs]
        first = records[0]
        if first.get("error"):
            res.problems.append(first["error"])
            return res
        res.problems += first.get("problems", [])
        for name, info in first["surfaces"].items():
            raw = {}
            for channel in info["channels"]:
                a, b = (np.fromfile(folder / f"{name}.{channel}.f32", dtype="<f4").reshape(size, size) for folder in runs)
                if not np.array_equal(a, b):
                    res.problems.append(f"{name}.{channel}: two runs differ; seed any randomness")
                raw[channel] = a.astype(np.float64)
            height = raw["height"]
            n = normals(height, info["tile_mm"])
            ao = raw.get("ao", cavity_ao(height))
            rough = raw.get("roughness", np.full_like(height, 0.8))
            metal = raw.get("metallic", np.zeros_like(height))
            res.surfaces[name] = {"tile_mm": info["tile_mm"], **write_maps(name, n, ao, rough, metal, out)}
    res.sheet = sheet(res, out)
    return res


# -- image -----------------------------------------------------------------------------------------------------------

Generator = Callable[[str, tuple[Path, ...]], bytes]
GEMINI_MODEL = "gemini-nano-banana-3"
SWATCH = ("Generate a flat, dead-straight orthographic surface texture swatch filling the entire square frame "
          "edge-to-edge (no border, no perspective, camera perpendicular to the surface). Even neutral diffuse "
          "lighting, crisp detail, no objects, no text. Use the attached reference pictures as the material reference. "
          "Show {tile_mm:g} mm of surface across the frame. Material: {prompt}")
NORMAL = ("Convert this flat texture swatch into a pixel-aligned OpenGL tangent-space normal map (+Y up) filling the "
          "square edge-to-edge. Keep every detail in exact pixel alignment. Flat surface is neutral lavender-blue "
          "#8080FF; right-facing slopes pink-red, left-facing cyan-green, upward-facing bright green, downward-facing "
          "purple-magenta. Strip all colour, stains and shadows.")
ROUGH = ("Convert this flat texture swatch into a pixel-aligned grayscale PBR roughness map filling the square "
         "edge-to-edge: white is fully rough and matte, black is mirror smooth. Strictly neutral grayscale, no lighting.")
AO = ("Convert this flat texture swatch into a pixel-aligned grayscale ambient occlusion map filling the square "
      "edge-to-edge: near-white on exposed surface, grey in fine gaps, darker only in the deepest creases. No colour.")


def gemini_generator(model: str = GEMINI_MODEL) -> Generator:
    """Nano Banana through the Gemini API, with GEMINI_API_KEY from the environment or the configured key file."""
    settings = dict(os.environ)
    llm.load_env_file(env=settings)
    if not settings.get("GEMINI_API_KEY"):
        llm.load_env_file(str(Path.home() / ".config" / "llm.env"), env=settings)
    key = settings.get("GEMINI_API_KEY")
    if not key:
        raise ValueError("image surface maps need GEMINI_API_KEY in the environment or configured key file")

    def image_call(prompt: str, inputs: tuple[Path, ...]) -> bytes:
        parts = [{"text": prompt}] + [{"inlineData": {"mimeType": "image/png" if p.suffix.lower() == ".png" else "image/jpeg",
                                                      "data": base64.b64encode(p.read_bytes()).decode("ascii")}}
                                      for p in inputs]
        payload = {"contents": [{"role": "user", "parts": parts}],
                   "generationConfig": {"responseModalities": ["TEXT", "IMAGE"],
                                        "imageConfig": {"imageSize": "1K", "aspectRatio": "1:1"}}}
        request = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            data=json.dumps(payload).encode(), headers={"Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(request, timeout=240) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise ValueError(f"Gemini image request failed (HTTP {error.code})") from None
        for part in (data.get("candidates") or [{}])[0].get("content", {}).get("parts", []):
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and inline.get("data"):
                return base64.b64decode(inline["data"])
        raise ValueError("Gemini returned no image")

    return image_call


def generator(provider: str) -> Generator:
    if provider == "gemini":
        return gemini_generator()
    if provider == "openai":
        from .reference_sheet import openai_generator
        return openai_generator(size=(1024, 1024))
    raise ValueError("provider must be gemini or openai")


def _read(data: bytes, size: int, mode: str) -> np.ndarray:
    from io import BytesIO
    with Image.open(BytesIO(data)) as im:
        arr = np.asarray(im.convert(mode).resize((size, size), Image.Resampling.LANCZOS), dtype=np.float64) / 255
    return arr


def from_image(name: str, prompt: str, references: list[Path], out: str | Path, *, tile_mm: float,
               metallic: float = 0.0, generate: Generator, size: int = SIZE) -> Result:
    """One surface through an image model: swatch, then its normal, roughness and AO, made seamless."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    res = Result()
    if not name.replace("-", "").replace("_", "").isalnum():
        res.problems.append(f"surface name {name!r}: use letters, digits, - and _")
        return res
    swatch = out / f"{name}-swatch.png"
    swatch.write_bytes(generate(SWATCH.format(tile_mm=tile_mm, prompt=prompt), tuple(references)))
    normal_rgb = _read(generate(NORMAL, (swatch,)), size, "RGB") * 2 - 1
    rough = _read(generate(ROUGH, (swatch,)), size, "L")
    ao = _read(generate(AO, (swatch,)), size, "L")
    normal_rgb[..., :2] -= normal_rgb[..., :2].mean(axis=(0, 1))     # generated maps drift; zero the mean tilt
    normal_rgb[..., 2] = np.clip(normal_rgb[..., 2], 0.2, 1)
    n = seamless(normal_rgb)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    metal = np.full((size, size), float(metallic))
    res.surfaces[name] = {"tile_mm": float(tile_mm), "swatch": str(swatch),
                          **write_maps(name, n, seamless(ao), seamless(rough), metal, out)}
    res.sheet = sheet(res, out)
    return res

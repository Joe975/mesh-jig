"""Run one surface-map script: `python -I -B surface_run.py SCRIPT SIZE OUT_DIR`.

The script names its surfaces in a top-level `SURFACES = {name: tile_mm}` (the width of one square tile on the
model, in millimetres) and defines `surface(name, u, v)`. u and v are SIZE x SIZE arrays of tile coordinates in
[0, 1), u across and v down the image; the tile repeats, so a pattern built from whole periods of u and v is
seamless. It returns a dict: "height" (millimetres, required), and optional "roughness", "ao" and "metallic"
(0..1), each an array of that shape or a single number.

Writes each channel as OUT_DIR/<name>.<channel>.f32 (little-endian float32, SIZE x SIZE), and OUT_DIR/run.json
with the surfaces, their tile sizes and what went wrong. Standard library and numpy only, and no import from
the package: it runs in a child process with `-I`. `surface_maps.check_script` refuses the script before this
runs it; a script that loops forever is stopped by the parent's timeout.
"""
import importlib.util
import json
import sys
import traceback

import numpy as np

CHANNELS = ("height", "roughness", "ao", "metallic")


def main(script, size, out):
    size = int(size)
    record = {"surfaces": {}, "problems": []}
    v, u = np.meshgrid((np.arange(size) + 0.5) / size, (np.arange(size) + 0.5) / size, indexing="ij")
    try:
        spec = importlib.util.spec_from_file_location("surface_script", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        surfaces = getattr(module, "SURFACES", None)
        if not isinstance(surfaces, dict) or not surfaces:
            raise ValueError("SURFACES must be a non-empty dict of surface name -> tile width in millimetres")
        for name, tile in surfaces.items():
            if not isinstance(name, str) or not name.replace("-", "").replace("_", "").isalnum():
                raise ValueError(f"surface name {name!r}: use letters, digits, - and _")
            if type(tile) not in (int, float) or not 0 < tile <= 10000:
                raise ValueError(f"{name}: tile width must be a number of millimetres above 0")
        made = {name: module.surface(name, u.copy(), v.copy()) for name in surfaces}
    except Exception as e:
        frames = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == script]
        where = "".join(f"  line {f.lineno}, in {f.name}: {f.line}\n" for f in frames)
        record["error"] = f"{type(e).__name__}: {e}\n{where}".rstrip()
        made = {}
    for name, result in made.items():
        if not isinstance(result, dict) or "height" not in result:
            record["problems"].append(f"{name}: surface() must return a dict with at least 'height'")
            continue
        unknown = set(result) - set(CHANNELS)
        if unknown:
            record["problems"].append(f"{name}: unknown channels {sorted(unknown)} (use {', '.join(CHANNELS)})")
        written = []
        for channel in CHANNELS:
            if channel not in result:
                continue
            try:
                x = np.broadcast_to(np.asarray(result[channel], dtype=np.float64), (size, size))
            except (TypeError, ValueError) as e:
                record["problems"].append(f"{name}.{channel}: not a number or a {size}x{size} array ({e})")
                continue
            if not np.isfinite(x).all():
                record["problems"].append(f"{name}.{channel}: has NaN or infinite values")
                continue
            if channel != "height" and (x.min() < 0 or x.max() > 1):
                record["problems"].append(f"{name}.{channel}: values outside 0..1 were clipped")
                x = np.clip(x, 0, 1)
            x.astype("<f4").tofile(f"{out}/{name}.{channel}.f32")
            written.append(channel)
        if "height" in written:
            record["surfaces"][name] = {"tile_mm": float(surfaces[name]), "channels": written}
    with open(f"{out}/run.json", "w", encoding="utf-8") as f:
        json.dump(record, f)


if __name__ == "__main__":
    main(*sys.argv[1:4])

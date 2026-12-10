"""Audit projection dimensions and opposing silhouettes on a reference sheet."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


OUTLINE_GRID = 384
OUTLINE_COLORS = {"background": (248, 249, 250), "both": (85, 93, 105),
                  "first": (12, 107, 187), "second": (207, 95, 19)}


def outline_pairs(config: dict, panels: dict) -> list[list[str]]:
    if "outline_pairs" in config:
        pairs = config["outline_pairs"]
    else:
        pairs = [[first, second] for first, second in (
            ("front", "rear" if "rear" in panels else "back"),
            ("left" if "left" in panels else "side", "right"),
        ) if first in panels and second in panels]
    if not isinstance(pairs, list):
        raise ValueError("outline_pairs must be a list of view pairs")
    for pair in pairs:
        if (not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
                or any(not isinstance(name, str) or name not in panels for name in pair)):
            raise ValueError("each outline pair needs two distinct configured views")
    return pairs


def aligned_outline(mask: np.ndarray) -> np.ndarray:
    """Center the tight mask and scale its longest dimension, preserving its aspect ratio."""
    y, x = np.nonzero(mask)
    crop = mask[y.min():y.max() + 1, x.min():x.max() + 1]
    height, width = crop.shape
    scale = OUTLINE_GRID / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    scaled = np.asarray(Image.fromarray(crop).resize(size, Image.Resampling.NEAREST))
    x0, y0 = (OUTLINE_GRID - size[0]) // 2, (OUTLINE_GRID - size[1]) // 2
    result = np.zeros((OUTLINE_GRID, OUTLINE_GRID), dtype=bool)
    result[y0:y0 + size[1], x0:x0 + size[0]] = scaled
    return result


def opaque_outline(crop: np.ndarray, distance: int) -> np.ndarray:
    rgb = crop[:, :, :3]
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    background = np.median(border, axis=0)
    foreground = np.max(np.abs(rgb - background), axis=2) > distance
    # Flood from an added border to keep only the outside. Enclosed pale paint is inside the outline.
    padded = Image.fromarray(np.pad(foreground, 1).astype(np.uint8)).copy()
    ImageDraw.floodfill(padded, (0, 0), 2)
    return np.asarray(padded)[1:-1, 1:-1] != 2


def background_distance(config: dict) -> int:
    distance = config.get("outline_background_distance", 24)
    if type(distance) is not int or not 0 <= distance < 255:
        raise ValueError("outline_background_distance must be an integer from 0 to 254")
    return distance


def compare_outlines(rgba: np.ndarray, config: dict, panels: dict, mode: str, min_alpha: int
                     ) -> tuple[list[dict], dict[int, tuple[np.ndarray, np.ndarray]]]:
    pairs = outline_pairs(config, panels)
    if not pairs:
        return [], {}
    distance = background_distance(config)
    masks = {}
    edge_views = set()
    for name in dict.fromkeys(name for pair in pairs for name in pair):
        x0, y0, x1, y1 = panels[name]
        crop = rgba[y0:y1, x0:x1]
        mask = crop[:, :, 3] > min_alpha if mode == "alpha" else opaque_outline(crop, distance)
        if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
            edge_views.add(name)
        masks[name] = mask

    readings = []
    aligned = {}
    for index, pair in enumerate(pairs, 1):
        first, second = (masks[name] for name in pair)
        empty = [name for name in pair if not masks[name].any()]
        reading = {"views": pair, "iou": None, "touches_panel_edge": [name for name in pair if name in edge_views]}
        if empty:
            reading["empty_views"] = empty
        else:
            first = aligned_outline(first)
            second = aligned_outline(second[:, ::-1])
            union = int(np.count_nonzero(first | second))
            reading["iou"] = round(int(np.count_nonzero(first & second)) / union, 6) if union else 0.0
            aligned[index] = (first, second)
        readings.append(reading)
    return readings, aligned


def outline_overlay(reading: dict, first: np.ndarray, second: np.ndarray) -> Image.Image:
    pixels = np.full((*first.shape, 3), OUTLINE_COLORS["background"], dtype=np.uint8)
    pixels[first & second] = OUTLINE_COLORS["both"]
    pixels[first & ~second] = OUTLINE_COLORS["first"]
    pixels[second & ~first] = OUTLINE_COLORS["second"]
    overlay = Image.new("RGB", (OUTLINE_GRID + 48, OUTLINE_GRID + 120), OUTLINE_COLORS["background"])
    overlay.paste(Image.fromarray(pixels), (24, 68))
    draw = ImageDraw.Draw(overlay)
    text_font = ImageFont.load_default(size=16)
    title_font = ImageFont.load_default(size=22)
    a, b = (view.replace("_", " ").capitalize() for view in reading["views"])
    if (a, b) == ("Side", "Right"):
        a = "Left"
    draw.text((24, 16), f"{a} / {b}", font=title_font, fill="#192433")
    draw.text((408, 16), f"{reading['iou']:.1%} IoU", font=title_font, fill="#192433", anchor="rt")
    if reading["touches_panel_edge"]:
        draw.text((24, 44), "Foreground touches a crop edge", font=text_font, fill="#894112")
    for x, color, label in ((24, "both", "Both"), (114, "first", f"{a} only"),
                            (242, "second", f"{b} only (flipped)")):
        draw.rectangle((x, 468, x + 13, 481), fill=OUTLINE_COLORS[color])
        draw.text((x + 20, 465), label, font=text_font, fill="#192433")
    return overlay


def audit(image: Image.Image, config: dict) -> dict:
    return inspect_sheet(image, config)[0]


def inspect_sheet(image: Image.Image, config: dict) -> tuple[dict, dict[int, tuple[np.ndarray, np.ndarray]]]:
    mode = config.get("mode", "chroma")
    if mode not in ("chroma", "alpha", "background"):
        raise ValueError("mode must be chroma, alpha or background")
    distance = background_distance(config) if mode == "background" else None
    tolerance = float(config.get("tolerance_pct", 3))
    if not math.isfinite(tolerance) or not 0 <= tolerance <= 100:
        raise ValueError("tolerance_pct must be finite and between 0 and 100")
    thresholds = {"min_chroma": 35, "max_min_channel": 210, "min_alpha": 127}
    for key, default in thresholds.items():
        value = config.get(key, default)
        if type(value) is not int or not 0 <= value <= 255:
            raise ValueError(f"{key} must be an integer from 0 to 255")
        thresholds[key] = value
    panels = config.get("panels")
    if not isinstance(panels, dict) or not panels:
        raise ValueError("panels must be a nonempty mapping of names to rectangles")
    rgba = np.asarray(image.convert("RGBA"), dtype=np.int16)
    if mode == "alpha" and np.all(rgba[:, :, 3] == 255):
        raise ValueError("alpha mode needs a transparent background, not an opaque sheet")
    views = {}
    for name, box in panels.items():
        if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box):
            raise ValueError(f"{name}: panel must be four integer coordinates")
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
            raise ValueError(f"{name}: panel is outside the sheet or has no area")
        crop = rgba[y0:y1, x0:x1]
        mask = crop[:, :, 3] > thresholds["min_alpha"] if distance is None else opaque_outline(crop, distance)
        if mode == "chroma":
            rgb = crop[:, :, :3]
            mask &= (rgb.max(2) - rgb.min(2) > thresholds["min_chroma"])
            mask &= rgb.min(2) < thresholds["max_min_channel"]
        y, x = np.where(mask)
        if not len(x):
            raise ValueError(f"{name}: no foreground under the configured mask")
        xmin, xmax, ymin, ymax = int(x.min()), int(x.max()), int(y.min()), int(y.max())
        views[name] = {
            "panel": box,
            "subject_bbox": [x0 + xmin, y0 + ymin, x0 + xmax + 1, y0 + ymax + 1],
            "width": xmax - xmin + 1,
            "height": ymax - ymin + 1,
            "touches_panel_edge": xmin == 0 or ymin == 0 or xmax == x1-x0-1 or ymax == y1-y0-1,
        }
    comparisons = []
    for check in config.get("comparisons", []):
        dimensions = check.get("dimensions")
        if dimensions is None:
            dimensions = [[name, check.get("axis")] for name in check.get("views", [])]
        if not isinstance(dimensions, list) or len(dimensions) < 2:
            raise ValueError("each comparison needs at least two view/dimension pairs")
        values = []
        for pair in dimensions:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("comparison dimensions must be [view, width-or-height] pairs")
            name, axis = pair
            if name not in views or axis not in ("width", "height"):
                raise ValueError(f"unknown view or dimension in comparison: {pair}")
            values.append(views[name][axis])
        spread = 100 * (max(values) - min(values)) / max(values)
        comparisons.append({"name": check.get("name", ""), "dimensions": dimensions,
                            "values": values, "spread_pct": round(spread, 6),
                            "within_tolerance": spread <= tolerance})
    outlines, aligned = compare_outlines(rgba, config, panels, mode, thresholds["min_alpha"])
    result = {"size": [image.width, image.height], "mode": mode, "thresholds": thresholds,
              "tolerance_pct": tolerance, "views": views, "comparisons": comparisons,
              "within_tolerance": all(c["within_tolerance"] for c in comparisons) if comparisons else None,
              "outline_comparisons": outlines,
              "scope": "Coarse dimension and silhouette diagnostics for a visually reviewed sheet."}
    return result, aligned


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--overlays", type=Path, help="directory for opposing-outline PNGs")
    args = parser.parse_args()
    try:
        inputs = {args.sheet.resolve(), args.config.resolve()}
        if args.out.resolve() in inputs:
            raise ValueError("output must not overwrite the input sheet or config")
        config = json.loads(args.config.read_text(encoding="utf-8"))
        with Image.open(args.sheet) as image:
            result, aligned = inspect_sheet(image, config)
        result["sheet"] = str(args.sheet.resolve())
        if args.overlays and aligned:
            outputs = {index: args.overlays / f"outline-{index:02}.png" for index in aligned}
            if any(path.resolve() in inputs | {args.out.resolve()} for path in outputs.values()):
                raise ValueError("overlays must not overwrite the input sheet, config, or report")
            args.overlays.mkdir(parents=True, exist_ok=True)
            for index, masks in aligned.items():
                reading = result["outline_comparisons"][index - 1]
                path = outputs[index]
                outline_overlay(reading, *masks).save(path)
                reading["overlay"] = path.name
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, TypeError, AttributeError) as error:
        parser.error(str(error))
    print(f"Coarse dimension audit: {result['within_tolerance']}; output: {args.out.resolve()}")
    return 1 if result["within_tolerance"] is False else 0


if __name__ == "__main__":
    raise SystemExit(main())

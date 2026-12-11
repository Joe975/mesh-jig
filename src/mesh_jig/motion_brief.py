"""The planned rig's clips and the geometry they need in the modelling brief."""

import json
import math
from pathlib import Path


def inputs(root: Path, setting: dict) -> dict[str, Path]:
    if not isinstance(setting, dict) or set(setting) != {"rig", "geometry"}:
        raise ValueError("needs 'rig' and 'geometry' file paths")
    paths = {}
    for name, value in setting.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must name a file relative to the project")
        path = Path(value)
        candidate = root / path
        try:
            inside = candidate.resolve().is_relative_to(root.resolve())
        except (OSError, RuntimeError) as error:
            raise ValueError(f"cannot resolve {name} file {value!r}") from error
        if path.anchor or ".." in path.parts or not inside:
            raise ValueError(f"{name} must name a file inside the project")
        paths[name] = candidate
    return paths


def _read(path: Path, label: str, root: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as error:
        raise ValueError(f"cannot read {label} file {path.relative_to(root).as_posix()!r}") from error


def text(root: Path, setting: dict) -> str:
    paths = inputs(root, setting)
    source = _read(paths["rig"], "rig", root)
    try:
        contract = json.loads(source)
        clips = contract.get("clips") if isinstance(contract, dict) else None
        if not isinstance(clips, dict) or not clips:
            raise ValueError("clips must map names to clip settings")
        clip_lines = []
        for name, clip in clips.items():
            if not name.strip() or not isinstance(clip, dict):
                raise ValueError("clips must map names to clip settings")
            seconds = clip.get("seconds")
            loop = clip.get("loop", False)
            if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                    or not 0 < seconds < math.inf or not isinstance(loop, bool)):
                raise ValueError(f"{name} needs positive finite seconds and a boolean loop setting")
            clip_lines.append(f"- {name}: {seconds:g} s ({'loop' if loop else 'one-shot'})")
    except ValueError as error:
        raise ValueError(f"rig file {setting['rig']!r}: {error}") from error
    geometry = _read(paths["geometry"], "geometry", root)
    if not geometry:
        raise ValueError(f"geometry file {setting['geometry']!r} is empty")
    clip_list = "\n".join(clip_lines)
    return (
        "MOTION REQUIREMENTS (plan these before the first model build):\n"
        "Required clips from the planned rig contract:\n"
        f"{clip_list}\n\n"
        "Geometry and pose checks before freezing the mesh:\n"
        f"{geometry}"
    )

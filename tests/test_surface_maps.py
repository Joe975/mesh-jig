from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from mesh_jig import surface_maps

BUMP = """import numpy as np
SURFACES = {"bump": 10.0, "brass": 20}

def surface(name, u, v):
    if name == "bump":
        return {"height": 0.5 * np.exp(-((u - 0.5) ** 2 + (v - 0.5) ** 2) / 0.02), "roughness": 0.9}
    return {"height": 0.1 * np.sin(2 * np.pi * 3 * u) * np.sin(2 * np.pi * 2 * v), "roughness": 0.3, "metallic": 1}
"""


def pixels(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.int32)


def test_script_maps_are_written_right_handed_and_seamless(tmp_path):
    script = tmp_path / "maps.py"
    script.write_text(BUMP)
    res = surface_maps.from_script(script, tmp_path / "out", size=64)
    assert res.ok, res.problems
    assert set(res.surfaces) == {"bump", "brass"}
    n = pixels(res.surfaces["bump"]["normal"])
    # A bump at the centre: right of it the surface faces right (red up), above it faces up (green up).
    assert n[32, 40, 0] > 140 and n[24, 32, 1] > 140
    assert n[32, 24, 0] < 116 and n[40, 32, 1] < 116
    orm = pixels(res.surfaces["brass"]["orm"])
    assert abs(orm[..., 1].mean() - 0.3 * 255) < 2 and orm[..., 2].min() == 255
    assert pixels(res.surfaces["bump"]["orm"])[..., 2].max() == 0
    # Whole periods of u and v tile: the first column continues the last as smoothly as any neighbours.
    brass = pixels(res.surfaces["brass"]["normal"]).astype(float)
    assert np.abs(brass[:, 0] - brass[:, -1]).mean() <= np.abs(np.diff(brass, axis=1)).mean() * 1.5
    assert res.sheet and Image.open(res.sheet).size == (768, 512)


def test_relief_scales_with_tile_size(tmp_path):
    height = np.sin(2 * np.pi * 4 * (np.arange(64)[None, :] + 0.5) / 64).repeat(64, axis=0)
    fine, coarse = surface_maps.normals(height, 10), surface_maps.normals(height, 100)
    assert np.abs(fine[..., 0]).max() > np.abs(coarse[..., 0]).max() * 3


def test_unseeded_randomness_and_forbidden_code_are_reported(tmp_path):
    noisy = tmp_path / "noisy.py"
    noisy.write_text("import numpy as np\nSURFACES = {'n': 5}\n"
                     "def surface(name, u, v):\n    return {'height': np.random.random(u.shape)}\n")
    res = surface_maps.from_script(noisy, tmp_path / "a", size=16)
    assert any("two runs differ" in p for p in res.problems)
    bad = tmp_path / "bad.py"
    bad.write_text("import os\nSURFACES = {'n': 5}\ndef surface(name, u, v):\n    return {'height': 0}\n")
    res = surface_maps.from_script(bad, tmp_path / "b", size=16)
    assert not res.surfaces and any("refused" in p for p in res.problems)


@pytest.mark.parametrize("body,reason", [
    ("SURFACES = {}\ndef surface(name, u, v):\n    return {'height': 0}\n", "SURFACES"),
    ("SURFACES = {'x': 5}\ndef surface(name, u, v):\n    return {'roughness': 1}\n", "height"),
    ("SURFACES = {'x': 5}\ndef surface(name, u, v):\n    return {'height': u / 0 }\n", "NaN"),
])
def test_bad_results_are_explained(tmp_path, body, reason):
    script = tmp_path / "s.py"
    script.write_text("import numpy as np\n" + body)
    with np.errstate(all="ignore"):
        res = surface_maps.from_script(script, tmp_path / "o", size=16)
    assert not res.ok and any(reason in p for p in res.problems), res.problems


def test_image_route_makes_seamless_maps_from_four_calls(tmp_path):
    calls = []

    def fake(prompt, inputs):
        calls.append((prompt, inputs))
        ramp = np.linspace(40, 215, 32)[None, :, None].repeat(32, axis=0).repeat(3, axis=2)   # jumps at the wrap
        buffer = BytesIO()
        Image.fromarray(ramp.astype(np.uint8)).save(buffer, "PNG")
        return buffer.getvalue()

    ref = tmp_path / "front.png"
    Image.new("RGB", (8, 8)).save(ref)
    res = surface_maps.from_image("wool", "teal twill", [ref], tmp_path / "out", tile_mm=15, metallic=0,
                                  generate=fake, size=32)
    assert res.ok and len(calls) == 4
    assert calls[0][1] == (ref,) and "15 mm" in calls[0][0] and "teal twill" in calls[0][0]
    assert all(c[1] == (tmp_path / "out" / "wool-swatch.png",) for c in calls[1:])
    for key in ("normal", "orm"):
        m = pixels(res.surfaces["wool"][key]).astype(float)
        assert np.abs(m[:, 0] - m[:, -1]).mean() < 40, key      # the ramp jumped 175 levels here

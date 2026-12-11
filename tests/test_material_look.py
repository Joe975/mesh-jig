from PIL import Image
import numpy as np
import pytest

from glbkit import textured_glb
from mesh_jig import glb, material_look, material_review, rig, surface_maps


def uv_glb(path):
    source = textured_glb(path, image=False, size=(0.3, 0.5, 0.3))
    doc, binary = glb.read_glb(source)
    blob = bytearray(binary)
    for material in doc.get("materials", []):
        material.setdefault("pbrMetallicRoughness", {})["baseColorFactor"] = [0.6, 0.6, 0.6, 1]
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    attrs["TEXCOORD_0"] = rig.append_accessor(doc, blob, glb.accessor(doc, blob, attrs["POSITION"])[:, :2], "VEC2")
    rig.write_glb(source, doc, blob)
    return source


def test_command_names_both_glbs_and_the_closeup(tmp_path):
    argv = material_look.command("blender", tmp_path / "a.glb", tmp_path / "b.glb", tmp_path, (0, 0.2, -0.1, 0.15))
    assert argv[argv.index("--glb") + 1:argv.index("--glb") + 3] == ["base", str(tmp_path / "a.glb")]
    assert argv[-5:] == ["--closeup", "0", "0.2", "-0.1", "0.15"]


def test_sheets_need_every_view(tmp_path):
    for view in material_look.VIEWS:
        Image.new("RGB", (8, 10)).save(tmp_path / f"finished_{view}.png")
    assert set(material_look.sheets(tmp_path)) == {"showcase"}
    for view in ("hero", "closeup"):
        Image.new("RGB", (8, 10)).save(tmp_path / f"base_{view}.png")
    found = material_look.sheets(tmp_path)
    assert Image.open(found["flat_vs_finished"]).size == (32, 10)


@pytest.mark.blender
def test_a_finished_glb_renders_differently_from_its_base(tmp_path, blender):
    base = uv_glb(tmp_path / "base.glb")
    script = tmp_path / "maps.py"
    script.write_text("import numpy as np\nSURFACES = {'ribs': 10}\n"
                      "def surface(name, u, v):\n    return {'height': 0.4 * np.sin(2 * np.pi * 6 * u), 'metallic': 1}\n")
    assert surface_maps.from_script(script, tmp_path / "textures", size=64).ok
    row = dict(region="ribs", cue="ribbed metal", check="turn the light", nodes=["K"],
               channels={"metallic": 1.0, "normal_map": True, "roughness_map": True},
               maps={"normal_map": "textures/ribs-normal.png", "roughness_map": "textures/ribs-orm.png"}, tile=2)
    finished = tmp_path / "finished.glb"
    material_review.apply(base, finished, tmp_path, [row])
    pictures, err = material_look.render(base, finished, tmp_path / "look", samples=4, blender=blender)
    assert not err, err
    assert set(pictures) == {"showcase", "flat_vs_finished"}
    plain, done = (np.asarray(Image.open(tmp_path / "look" / f"{k}_hero.png").convert("RGB"), dtype=float)
                   for k in ("base", "finished"))
    assert np.abs(plain - done).mean() > 1.0

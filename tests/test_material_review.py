import json
import numpy as np

from PIL import Image
import pytest

from glbkit import textured_glb
from mesh_jig import cli, glb, material_review, readiness, rig, sheet


def decision(channels, **fields):
    return dict(region="shell", cue="polished shell", check="inspect the highlight", nodes=["K"],
                channels=channels, **fields)


def test_new_contract_requires_decision_at_surface_stage(tmp_path):
    sheet.init(tmp_path)
    source = textured_glb(tmp_path / "base.glb")
    args = ["materials", str(tmp_path), str(source)]
    assert cli.main(args) == 2
    contract = tmp_path / "jig.json"
    data = json.loads(contract.read_text())
    data["material_review"] = [decision({})]
    contract.write_text(json.dumps(data))
    assert cli.main(args) == 0
    data["material_review"] = [decision({"roughness": 0.22})]
    contract.write_text(json.dumps(data))
    assert cli.main(args) == 1
    out = tmp_path / "finished.glb"
    assert cli.main(args + ["--out", str(out)]) == 0
    assert cli.main(["materials", str(tmp_path), str(out)]) == 0
    cost = readiness.measure(out)["cost"]
    assert cost["used_materials"] == 1
    assert cost["materials"] == 2


def test_apply_checks_bound_images_uvs_and_preserves_geometry(tmp_path):
    source = textured_glb(tmp_path / "base.glb", image=False)
    doc, binary = glb.read_glb(source)
    blob = bytearray(binary)
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    pos = glb.accessor(doc, blob, attrs["POSITION"])
    attrs["TEXCOORD_0"] = rig.append_accessor(doc, blob, pos[:, :2], "VEC2")
    doc["nodes"].append(dict(name="Untreated", mesh=0))
    doc["scenes"][0]["nodes"].append(1)
    rig.write_glb(source, doc, blob)
    Image.new("RGB", (4, 4), (120, 160, 240)).save(tmp_path / "map.png")
    maps = {key: "map.png" for key in material_review.MAPS}
    row = decision(dict.fromkeys(maps, True) | {"roughness": 0.3, "emission": True},
                   maps=maps, emission_rgb=[1, 0, 0])
    out = tmp_path / "finish.glb"
    material_review.apply(source, out, tmp_path, [row])
    assert material_review.check(out, [row]) == []
    result, after = glb.read_glb(out)
    assert after.startswith(blob)
    assert len(result["textures"]) == 1
    assert result["meshes"][result["nodes"][1]["mesh"]]["primitives"][0]["material"] == 0
    assert material_review.check(source, [row])
    row["nodes"] = ["absent"]
    before = out.read_bytes()
    with pytest.raises(ValueError, match="expected one mesh node"):
        material_review.apply(source, out, tmp_path, [row])
    assert out.read_bytes() == before


@pytest.mark.parametrize("uvs,reason", [(False, "TEXCOORD_0"), (True, "UVs cover no triangle")])
def test_reject_missing_or_collapsed_uvs(tmp_path, uvs, reason):
    path = textured_glb(tmp_path / "base.glb", uvs=uvs, image=False)
    Image.new("RGB", (4, 4)).save(tmp_path / "normal.png")
    row = decision({"normal_map": True}, maps={"normal_map": "normal.png"})
    with pytest.raises(ValueError, match=reason):
        material_review.apply(path, tmp_path / "finish.glb", tmp_path, [row])
    assert not (tmp_path / "finish.glb").exists()


def test_metallic_normal_strength_and_tiling_are_applied_and_checked(tmp_path):
    source = textured_glb(tmp_path / "base.glb", image=False)
    doc, binary = glb.read_glb(source)
    blob = bytearray(binary)
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    attrs["TEXCOORD_0"] = rig.append_accessor(doc, blob, glb.accessor(doc, blob, attrs["POSITION"])[:, :2], "VEC2")
    rig.write_glb(source, doc, blob)
    Image.new("RGB", (4, 4), (128, 128, 255)).save(tmp_path / "normal.png")
    Image.new("RGB", (4, 4), (255, 120, 255)).save(tmp_path / "orm.png")
    row = decision({"metallic": 1.0, "roughness": 0.6, "normal_map": True, "roughness_map": True},
                   maps={"normal_map": "normal.png", "roughness_map": "orm.png"}, normal_strength=0.4, tile=6)
    out = tmp_path / "finish.glb"
    material_review.apply(source, out, tmp_path, [row])
    assert material_review.check(out, [row]) == []
    doc, _ = glb.read_glb(out)
    mat = doc["materials"][doc["meshes"][0]["primitives"][0]["material"]]
    assert mat["pbrMetallicRoughness"]["metallicFactor"] == 1.0
    assert mat["normalTexture"]["scale"] == 0.4
    for slot in (mat["normalTexture"], mat["pbrMetallicRoughness"]["metallicRoughnessTexture"]):
        assert slot["extensions"]["KHR_texture_transform"]["scale"] == [6, 6]
    assert "KHR_texture_transform" in doc["extensionsUsed"]
    # A finish that differs from the decision is reported, field by field.
    for change in ({"channels": {**row["channels"], "metallic": 0.0}}, {"normal_strength": 1.5}, {"tile": 2}):
        issues = material_review.check(out, [{**row, **change}])
        assert issues, change


@pytest.mark.parametrize("fields", [
    {"channels": {"metallic": 1.5}},
    {"channels": {"roughness": 0.5}, "normal_strength": 0.5},
    {"channels": {"normal_map": True}, "maps": {"normal_map": "n.png"}, "normal_strength": 0},
    {"channels": {"roughness": 0.5}, "tile": 4},
    {"channels": {"normal_map": True}, "maps": {"normal_map": "n.png"}, "tile": -1},
])
def test_reject_bad_metallic_strength_or_tile(fields):
    with pytest.raises(ValueError):
        material_review.validate([decision(**fields) if "channels" not in fields
                                  else dict(decision(fields["channels"]), **fields)])


def test_tiling_moves_into_a_second_uv_set_for_core_gltf(tmp_path):
    source = textured_glb(tmp_path / "base.glb", image=False)
    doc, binary = glb.read_glb(source)
    blob = bytearray(binary)
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    attrs["TEXCOORD_0"] = rig.append_accessor(doc, blob, glb.accessor(doc, blob, attrs["POSITION"])[:, :2], "VEC2")
    rig.write_glb(source, doc, blob)
    Image.new("RGB", (4, 4), (128, 128, 255)).save(tmp_path / "normal.png")
    row = decision({"normal_map": True}, maps={"normal_map": "normal.png"}, tile=6, normal_strength=0.5)
    material_review.apply(source, tmp_path / "tiled.glb", tmp_path, [row])
    material_review.core_uvs(tmp_path / "tiled.glb", tmp_path / "core.glb")
    doc, blob = glb.read_glb(tmp_path / "core.glb")
    assert "extensionsUsed" not in doc and "KHR_texture_transform" not in json.dumps(doc)
    prim = doc["meshes"][0]["primitives"][0]
    slot = doc["materials"][prim["material"]]["normalTexture"]
    assert slot["texCoord"] == 1 and slot["scale"] == 0.5
    uv0, uv1 = (glb.accessor(doc, blob, prim["attributes"][k]) for k in ("TEXCOORD_0", "TEXCOORD_1"))
    assert np.allclose(uv1, uv0 * 6)

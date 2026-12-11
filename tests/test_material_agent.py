import json

from PIL import Image

from glbkit import textured_glb
from mesh_jig import glb, material_agent, rig, sheet
from mesh_jig import project as project_mod

MAPS = """import numpy as np
SURFACES = {"ribs": 10}

def surface(name, u, v):
    return {"height": 0.2 * np.sin(2 * np.pi * 5 * u), "metallic": 1}
"""


def project_with_build(tmp_path):
    sheet.init(tmp_path)
    proj = project_mod.load(tmp_path)
    out = proj.attempts_dir / "a01" / "out"
    out.mkdir(parents=True)
    base = textured_glb(out / glb.judged_glb(proj.spec), image=False)
    doc, binary = glb.read_glb(base)
    blob = bytearray(binary)
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    attrs["TEXCOORD_0"] = rig.append_accessor(doc, blob, glb.accessor(doc, blob, attrs["POSITION"])[:, :2], "VEC2")
    rig.write_glb(base, doc, blob)
    return proj, base


def call(name, n, **args):
    return {"id": f"c{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def scripted(*turns):
    sent = []

    def chat(messages, tools):
        sent.append((messages[:], [t["function"]["name"] for t in tools]))
        return {"role": "assistant", "content": "", "tool_calls": turns[len(sent) - 1]}, {}
    return chat, sent


def fake_look(base, finished, out, closeup=None):
    out.mkdir(parents=True, exist_ok=True)
    pictures = {}
    for key in ("showcase", "flat_vs_finished"):
        Image.new("RGB", (8, 8)).save(out / f"{key}.png")
        pictures[key] = str(out / f"{key}.png")
    return pictures, ""


def test_the_builder_writes_maps_and_a_review_then_sees_the_finish(tmp_path):
    proj, base = project_with_build(tmp_path)
    folder = proj.attempts_dir / "a01-material"
    review = [{"region": "ribs", "nodes": ["K"], "cue": "ribbed metal", "check": "turn the light",
               "channels": {"metallic": 1, "normal_map": True, "roughness_map": True},
               "maps": {"normal_map": "attempts/a01-material/textures/ribs-normal.png",
                        "roughness_map": "attempts/a01-material/textures/ribs-orm.png"}, "tile": 4}]
    chat, sent = scripted(
        [call("write_file", 1, path="maps.py", text=MAPS),
         call("write_file", 2, path="attempts/a01-material/material_review.json", text=json.dumps(review))],
        [call("make_maps", 3)],
        [call("finish", 4)],
        [call("write_file", 5, path="../a01/out/model.py", text="x"), call("done", 6, summary="ribs read as metal")])
    record = material_agent.run(proj, chat, base, folder, rounds=2, look=fake_look, log=lambda *_: None)
    assert record["done"] and record["summary"] == "ribs read as metal" and not record["error"]
    assert (folder / "textures" / "ribs-normal.png").is_file()
    [finish] = record["finishes"]
    assert finish["issues"] == [] and (folder / "finished" / "f01" / "finished.glb").is_file()
    assert "image_map" not in sent[0][1]                        # no image model unless the person names one
    # the builder saw the maps, then the finish, as pictures
    assert any(part.get("type") == "image_url" for part in sent[2][0][-1]["content"])
    assert any(part.get("type") == "image_url" for part in sent[3][0][-1]["content"])
    # only its two files, in its own directory
    assert not (proj.attempts_dir / "a01" / "out" / "model.py").exists()
    assert json.loads((folder / "material.json").read_text())["done"]


def test_finishes_are_capped(tmp_path):
    proj, base = project_with_build(tmp_path)
    folder = proj.attempts_dir / "a01-material"
    review = [{"region": "shell", "nodes": ["K"], "cue": "gloss", "check": "look", "channels": {"roughness": 0.2}}]
    chat, sent = scripted(
        [call("write_file", 1, path="material_review.json", text=json.dumps(review))],
        [call("finish", 2)], [call("finish", 3)], [call("done", 4, summary="ok")])
    record = material_agent.run(proj, chat, base, folder, rounds=1, look=fake_look, log=lambda *_: None)
    assert len(record["finishes"]) == 1
    refused = [m["content"] for m in sent[3][0] if m.get("role") == "tool"][-1]
    assert refused.startswith("REFUSED")

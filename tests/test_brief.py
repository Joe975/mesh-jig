"""mesh_jig.brief.reading_facts: which views count, which outline table a project has and how a row of it reads are
written from the project, so the skill and the agent's system prompt never state them for a subject they do not fit."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mesh_jig import agent, brief, cli, project, render

FRONT = {"name": "front", "cam_pos": [0, 0, -3], "cam_target": [0, 0, 0], "ortho": 1.3}
SIDE = {"name": "side", "cam_pos": [-3, 0, 0], "cam_target": [0, 0, 0], "ortho": 1.3}
REAR = {"name": "rear", "cam_pos": [0, 0, 3], "cam_target": [0, 0, 0], "ortho": 1.3}
RIGHT = {"name": "right", "cam_pos": [3, 0, 0], "cam_target": [0, 0, 0], "ortho": 1.3}
TOP = {"name": "top", "cam_pos": [0, 3, 0], "cam_target": [0, 0, 0], "cam_up": [0, 0, 1], "ortho": 1.3}
HERO = {"name": "hero", "cam_pos": [-2.4, 1.35, -3.7], "cam_target": [0, 0, 0], "ortho": 1.3}
SKILL = Path(__file__).resolve().parents[1] / "skill" / "mesh-jig" / "SKILL.md"
# what was true of the first subject (a craft scored on three named views) and was told to every builder since
CRAFT_ONLY = ("wing", "top, side and rear", "length, span and height", "ahead of centre")


def make(root: Path, views: dict[str, tuple[int, int]], model: dict, **over) -> project.Project:
    (root / "refs").mkdir(parents=True)
    for name, (w, h) in views.items():
        im = Image.new("RGB", (w + 40, h + 40), (235, 234, 230))
        im.paste((150, 55, 45), (20, 20, 20 + w, 20 + h))
        im.save(root / "refs" / f"{name}.png")
    (root / "jig.json").write_text(json.dumps({"name": "thing", "model": model, **over}))
    return project.load(root)


def test_motion_is_in_the_initial_modelling_briefs(tmp_path, capsys):
    proj = make(tmp_path / "trex", {"hero": (120, 80)}, {"shots": [HERO]},
                motion_brief={"rig": "rig.json", "geometry": "motion-brief.md"})
    (proj.root / "brief.md").write_text("A closed-mouth reference sheet.", encoding="utf-8")
    clips = {"Idle": {"seconds": 3.2, "loop": True}, "Roar": {"seconds": 2.6}, "Bite": {"seconds": 1.5}}
    (proj.root / "rig.json").write_text(json.dumps({"clips": clips}), encoding="utf-8")
    (proj.root / "motion-brief.md").write_text("Model a hinged jaw and show the teeth in an open-jaw preview.",
                                              encoding="utf-8")
    assert proj.problems() == []

    assert cli.main(["brief", str(proj.root)]) == 0
    cli_brief = capsys.readouterr().out
    api_brief = agent.opening(proj)[0]["text"]
    for text in (cli_brief, api_brief):
        assert text.index("A closed-mouth reference sheet.") < text.index("MOTION REQUIREMENTS")
        assert all(f"- {name}: " in text for name in clips)
        assert "Roar: 2.6 s (one-shot)" in text and "Bite: 1.5 s (one-shot)" in text
        assert "Idle: 3.2 s (loop)" in text
        assert "Model a hinged jaw and show the teeth in an open-jaw preview." in text


@pytest.mark.parametrize(("settings", "rig_text", "geometry", "expected"), [
    ({"rig": "missing.json", "geometry": "brief.md"}, "{}", "pose check", "cannot read rig file"),
    ({"rig": "rig.json", "geometry": "brief.md"}, "{", "pose check", "rig file 'rig.json'"),
    ({"rig": "rig.json", "geometry": "brief.md"}, '{"clips": []}', "pose check",
     "rig file 'rig.json': clips must map names"),
    ({"rig": "rig.json", "geometry": "brief.md"}, '{"clips": {"Bite": {"seconds": 1}}}', "  ",
     "geometry file 'brief.md' is empty"),
    ({"rig": "rig.json", "geometry": "../outside.md"}, '{}', "pose check", "geometry must name a file inside"),
])
def test_invalid_planned_motion_inputs_are_project_problems(tmp_path, settings, rig_text, geometry, expected):
    proj = make(tmp_path / "p", {"hero": (120, 80)}, {"shots": [HERO]}, motion_brief=settings)
    (proj.root / "rig.json").write_text(rig_text, encoding="utf-8")
    (proj.root / "brief.md").write_text(geometry, encoding="utf-8")
    problems = proj.problems()
    assert len(problems) == 1 and problems[0].startswith(f"motion_brief: {expected}")
    assert "MOTION REQUIREMENTS" not in brief.text(proj)


def test_a_craft_is_told_its_three_views_and_its_station_table(tmp_path):
    proj = make(tmp_path / "p", {"hero": (120, 80), "top": (100, 200), "side": (200, 50), "rear": (100, 50)},
                {"length_m": 0.08, "forward": "-Z"}, palette={"red": "#96372d"})
    assert brief.scored_views(proj) == (["top", "side", "rear"], ["hero"])
    said = brief.reading_facts(proj)
    assert "MOTION REQUIREMENTS" not in brief.text(proj)
    assert "taken over top, side, rear ONLY. hero is compared for you to look at and does not count." in said
    assert "against the craft table above" in said and "`y+40:+7`" in said
    assert "only gets the overall length, span and height right" in said
    assert "- zones: the share of cells" in said and said in brief.text(proj)


def test_a_project_with_its_own_scoring_is_told_those_views_and_never_the_craft_ones(tmp_path):
    tall = (100, 200)
    views = {"front": tall, "side": tall, "rear": tall, "right": tall, "top": (100, 100), "hero": tall}
    proj = make(tmp_path / "p", views, {"shots": [FRONT, SIDE, REAR, RIGHT, HERO, TOP]},
                scoring={"preset": "character"})
    assert brief.scored_views(proj) == (["front", "side", "rear", "right", "top"], ["hero"])
    said = brief.reading_facts(proj)
    assert "taken over front, side, rear, right, top ONLY. hero is compared" in said
    assert "which is read through the orthographic cameras" in said and "`z+364:+149/+177`" in said
    assert "the overall extents the outline table opens with" in said
    assert "zones: not measured" in said, "no palette: the zone term is left out and the brief says so"
    assert not any(phrase in said for phrase in CRAFT_ONLY)
    weighted = make(tmp_path / "q", views, {"shots": [FRONT, SIDE, HERO]}, scoring={"views": {"front": 2, "side": 1}})
    assert "taken over front, side (weights: front 2, side 1) ONLY. hero is" in brief.reading_facts(weighted)
    assert "AGGREGATE SCORING VIEW WEIGHTS: front 2, side 1. Hero only" in brief.text(weighted)


def test_a_project_with_no_outline_table_and_one_view_is_told_so(tmp_path):
    proj = make(tmp_path / "p", {"hero": (120, 80)}, {})
    assert proj.reference_profile() == {} and brief.scored_views(proj) == (["hero"], [])
    said = brief.reading_facts(proj)
    assert "taken over hero." in said and "ONLY" not in said, "one perspective view: it is the measure"
    assert "outline error (mm): none." in said and "the overall proportions of the reference views" in said
    assert "against the outline numbers" not in said
    assert brief.reading_facts(make(tmp_path / "q", {}, {})) == "", "nothing is compared: nothing to say"


def test_the_agents_prompt_and_the_skill_leave_the_projects_facts_to_the_brief(tmp_path):
    proj = make(tmp_path / "p", {"front": (100, 200)}, {"shots": [FRONT]})
    prompt = agent.system_prompt(proj, attempts=5, max_turns=40, judge=False)
    loop = SKILL.read_text(encoding="utf-8").split("## Script rules")[0]
    for text in (prompt, loop):
        assert "HOW THIS PROJECT IS MEASURED" in text
        assert not any(phrase in text for phrase in CRAFT_ONLY), [p for p in CRAFT_ONLY if p in text]


def test_the_brief_and_the_skill_agree_on_what_a_preview_is_for(tmp_path):
    """The skill says the numbers diagnose and do not choose a winner. The brief every builder reads went on telling
    it to "edit, build and preview an attempt until it is ahead of your best one", the numeric climb that blind
    reviews ranked last, and the skill's own sentence could be read either way."""
    proj = make(tmp_path / "p", {"front": (100, 200)}, {"shots": [FRONT]})
    loop = brief.text(proj).split("THE LOOP:")[1]
    assert "until it is ahead of your best" not in loop
    assert "not to push its numeric" in loop and "decide what to change from the comparison pictures" in loop
    skill = " ".join(SKILL.read_text(encoding="utf-8").split())
    assert "do not repeat previews until" not in skill
    assert "do not run preview after preview on a candidate just to push its numeric score past the previous" in skill
    assert "use numbers to diagnose defects, not choose a visual winner" in skill


def test_the_agents_prompt_gives_the_renderers_conversion_where_a_palette_is_painted_on_corners(tmp_path):
    views, model = {"front": (100, 200)}, {"shots": [FRONT]}
    painted = agent.system_prompt(make(tmp_path / "p", views, model, palette={"red": "#96372d"}), 5, 40, False)
    formula = agent.TO_LINEAR
    assert formula in painted and "the conversion is settled, not something to tune" in painted
    assert "type='FLOAT_COLOR', domain='CORNER'" in painted, "the attribute the linear values go through"
    for c in (0.0, 0.03, 0.04045, 0.2, 0.59, 1.0):       # the formula quoted is the one the renders are drawn with
        assert eval(formula, {"c": c}) == pytest.approx(float(render.srgb_to_linear(np.array(c))))
    # the line that reads a hex colour reads it the same with its '#' and without: two first scripts of the loop
    # sliced one character off
    assert agent.HEX_CHANNELS in painted and "a slice one character off is the usual cause" in painted
    for h in ("#96372d", "96372d"):
        scope = {"h": h}
        exec(agent.HEX_CHANNELS, scope)
        assert [round(scope[k] * 255) for k in "rgb"] == [0x96, 0x37, 0x2d]
    plain = agent.system_prompt(make(tmp_path / "q", views, model), 5, 40, False)
    atlas = agent.system_prompt(make(tmp_path / "r", views, {**model, "textured": True}, palette={"red": "#96372d"}),
                                5, 40, False)
    assert "COLOUR:" not in plain and "COLOUR:" not in atlas, "no palette, or colour from a painted atlas"
    for text in (painted, plain, atlas):
        assert "An evaluation is one of your 5 attempts and is for a whole model meant to beat your best" in text


def test_the_agents_prompt_says_what_a_station_spans_and_to_write_the_script_once(tmp_path):
    prompt = agent.system_prompt(make(tmp_path / "p", {"front": (100, 200)}, {"shots": [FRONT]}), 5, 40, False)
    assert "a station is the whole silhouette at that position" in prompt and "and not the trunk" in prompt
    assert "WRITE THE SCRIPT ONCE" in prompt and "write_file the script for the first attempt only" in prompt
    # Record losses as plateau evidence, under the same preview policy the tools enforce.
    assert "copying the BEST measured attempt and editing one idea" in prompt
    assert "leave `views` out" in prompt and "configured numeric score and its components" in prompt
    assert "Evaluate even a losing preview" in prompt
    assert "at most 2 successful previews per candidate, across restarts" in prompt
    assert "0.02 of overlap" not in prompt and "up to four previews" not in prompt
    assert "Plan briefly" in prompt
    assert "KEEP EDITS SMALL" in prompt and "in named constants or one table near the top of the script" in prompt
    assert "At most four edits a call" in prompt
    assert not any(phrase in prompt for phrase in CRAFT_ONLY)


def test_a_contract_that_checks_no_size_says_what_size_the_cameras_are_set_for(tmp_path):
    tall = (100, 200)
    views = {"front": tall, "side": tall}
    unsized = make(tmp_path / "p", views, {"shots": [FRONT, SIDE], "stage_scale": 0.25})
    assert ("- The contract checks no size. Renders are drawn at stage_scale 0.25, so a model 4 m long or tall is one "
            "unit to the cameras") in brief.text(unsized)
    for n, sized in enumerate(({"height_m": 4.0, "stage_scale": 0.25}, {"axis_extents_m": {"X": 0.9, "Z": 0.85}})):
        said = brief.text(make(tmp_path / f"s{n}", views, {"shots": [FRONT, SIDE], **sized}))
        assert "checks no size" not in said and "{" not in said.split("HOW A MODEL IS BUILT")[1].split("BLENDER")[0]
    craft = make(tmp_path / "c", {"top": (100, 200), "side": (200, 50), "rear": (100, 50)},
                 {"length_m": 0.08, "forward": "-Z"})
    assert "checks no size" not in brief.text(craft)


def test_a_contract_whose_script_paints_its_texture_is_told_the_function_it_owes(tmp_path):
    """`texture_from: "script"`: the brief gives `paint`'s signature, what it is handed and that PALETTE needs no
    conversion, names no atlas plan in its loop, and a project that misstates the contract is told."""
    from mesh_jig import project
    model = {"glb": "cat.glb", "textured": True, "texture_from": "script", "texture_size": 512, "blend": True}
    said = brief.model_facts(dict(model, script="model.py"))
    assert "YOUR SCRIPT PAINTS THE TEXTURE" in said and "def texture(name, position, normal):" in said
    assert "one 512 px atlas" in said and "with NO conversion" in said and "Author no UVs" in said
    assert "write a paint PLAN" not in said and "COLOUR IS VERTEX COLOUR" not in said
    # paint in the shape's own coordinates, normals as soft weights: a hard normal test was the brief's one example
    # and gave the textured whale its hard-edged slabs (docs/run-notes/textured-creatures-20261108.md)
    assert "the coordinates you built the shape in" in said and "soft weight" in said
    assert "normal[:, 1] > " not in said
    (tmp_path / "refs").mkdir()
    proj = project.Project(tmp_path, {"model": model})
    assert "atlas_plan.json" not in brief.text(proj) and "--paint" not in brief.text(proj)
    plan = project.Project(tmp_path, {"model": {"glb": "cat.glb", "textured": True}})
    assert "write a paint PLAN" in brief.text(plan) and "--paint" in brief.text(plan)
    # the plan's v runs down and Blender's UV v up: a builder that copied plan v painted every region upside down
    assert "(u, 1 - v)" in brief.text(plan)

    def problems(**change):
        return project.Project(tmp_path, {"model": {**model, **change}}).problems()
    assert any("texture_from must be one of plan, script" in p for p in problems(texture_from="bake"))
    assert any("texture_from needs `textured`" in p for p in problems(textured=False))
    assert any("texture_size must be a whole number of pixels from 256 to 4096" in p for p in problems(texture_size=100))
    assert any('texture_mode "multiply" needs vertex colours' in p for p in problems(texture_mode="multiply"))
    assert not any("texture" in p for p in problems())


def test_the_brief_says_which_paints_read_as_another_under_the_stage_light(monkeypatch):
    from types import SimpleNamespace
    from mesh_jig import brief as brief_mod
    zones = (("I", "iron", (57, 58, 54)), ("B", "brass", (167, 130, 75)), ("C", "copper", (167, 99, 57)),
             ("T", "trim", (200, 168, 108)))
    side = {"name": "side", "cam_pos": [-3, 0, 0], "cam_target": [0, 0, 0], "ortho": 1.0}
    monkeypatch.setattr(brief_mod, "scored_views", lambda p: (["side"], []))
    stage = SimpleNamespace(zones=zones, spec={"shots": [side]})
    said = brief_mod.lit_reading(stage)
    assert said.startswith("- paint under this light") and "side: brass reads copper" in said
    camera = SimpleNamespace(zones=zones, spec={"shots": [side], "light": "camera"})
    assert brief_mod.lit_reading(camera) == "", "under the camera light every paint reads as itself"


def test_the_palette_is_given_ready_to_paste_as_the_linear_values_a_float_colour_stores():
    """Builders reading the hex themselves slipped (int("9a"), a character off) and lost attempts to it."""
    import numpy as np

    from mesh_jig import palette, render
    hexes = {"brown": "#9a5432", "ivory": "#e9d2bb", "black": "#161718"}
    text = brief.linear_palette(hexes)
    scope: dict = {}
    exec(text[text.index("PALETTE = {"):], scope)                  # the block runs as it is pasted
    assert list(scope["PALETTE"]) == list(hexes)
    for name, value in hexes.items():
        back = render.linear_to_srgb(np.array(scope["PALETTE"][name][:3])) * 255
        assert np.abs(back - palette.hex_rgb(value)).max() < 0.6 and scope["PALETTE"][name][3] == 1.0

"""Reference generation with a replayable image provider and pixel geometry of known size."""
import base64
import io
import json
import sys
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from mesh_jig import cli, project, reference_sheet


def turnaround(*, inconsistent=False):
    image = Image.new("RGB", (600, 400), "white")
    draw = ImageDraw.Draw(image)
    for index, (width, height) in enumerate(((55, 48), (150, 48), (55, 150)) * 2):
        if inconsistent and index == 3:
            width = 93
        x, y = (index % 3) * 200 + 100, (index // 3) * 200 + 100
        left, top = x - width // 2, y - height // 2
        draw.rectangle((left, top, left + width - 1, top + height - 1), fill="#626266")
    data = io.BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


def test_guide_derives_wide_and_tall_targets_from_the_available_canvas():
    dolphin = {"front": (231, 200), "side": (617, 189), "top": (151, 443)}
    upright = {"front": (352, 458), "side": (134, 458), "top": (352, 134)}
    assert reference_sheet.guide_dimensions(dolphin) == {"width": 150, "height": 135, "depth": 440}
    assert reference_sheet.guide_dimensions(upright) == {"width": 338, "height": 440, "depth": 129}
    assert reference_sheet.guide_dimensions(dolphin, (1200, 1000))["depth"] == 344


def test_image_run_retries_with_a_measured_guide_and_passes_height_to_handoff(tmp_path):
    source = tmp_path / "input.png"
    Image.new("RGB", (100, 100), "white").save(source)
    calls = []

    def generate(prompt, inputs):
        calls.append((prompt, inputs))
        if len(calls) == 1:
            assert [path.name for path in inputs] == ["source.png"]
            return turnaround(inconsistent=True)
        assert "calibrated sheet silhouette guide" in prompt
        guide, subject = inputs
        assert guide.name == "guide.png" and subject.name == "source.png"
        return guide.read_bytes()

    root, result = reference_sheet.run(image=source, height=2, out=tmp_path / "run", generate=generate)
    assert result["state"] == "review" and result["visual_review"] == "pending"
    assert result["selected"] == "attempt-02" and len(calls) == 2
    assert result["attempts"][0]["checks_passed"] < 6
    assert result["attempts"][1]["checks_passed"] == 6
    assert result["attempts"][1]["guide_dimensions_px"]["depth"] == 440
    assert (root / "sheet.png").read_bytes() == calls[1][1][0].read_bytes()
    jig = project.load(root)
    assert jig.spec["height_m"] == 2 and jig.spec["stage_scale"] == 0.5
    assert set(jig.references) == {view for row in reference_sheet.GRID for view in row}
    underside = next(shot for shot in jig.spec["shots"] if shot["name"] == "underside")
    assert underside["cam_pos"][1] < 0 and underside["cam_up"] == [0, 0, 1]


def test_text_only_cli_passes_without_input_images_or_a_physical_size(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def generate(prompt, inputs):
        assert "a slate-grey dolphin" in prompt
        assert not inputs
        return turnaround()

    monkeypatch.setattr(reference_sheet, "openai_generator", lambda: generate)
    assert cli.main(["reference", "--prompt", "a slate-grey dolphin"]) == 0
    root, = (tmp_path / "local-work").iterdir()
    report = json.loads((root / "result.json").read_text())
    assert report["state"] == "review" and len(report["attempts"]) == 1
    model = json.loads((root / "jig.json").read_text())["model"]
    assert "height_m" not in model and "length_m" not in model


def test_runner_reports_the_best_failed_sheet_when_the_retry_budget_is_spent(tmp_path):
    outputs = iter([b"invalid image", turnaround(inconsistent=True), turnaround(inconsistent=True)])
    root, report = reference_sheet.run(prompt="dolphin", length=2, out=tmp_path / "run",
                                       generate=lambda *_: next(outputs))
    assert report["state"] == "needs_repair" and report["selected"] == "attempt-02"
    assert len(report["attempts"]) == 3 and "error" in report["attempts"][0]
    assert "guide_dimensions_px" in report["attempts"][2]
    assert (root / "sheet.png").read_bytes() == turnaround(inconsistent=True)
    assert json.loads((root / "jig.json").read_text())["model"]["length_m"] == 2


def test_invalid_physical_size_fails_before_the_first_model_call(tmp_path):
    def never_generate(*_):
        pytest.fail("invalid inputs reached the model")

    with pytest.raises(ValueError, match="positive finite number"):
        reference_sheet.run(prompt="dolphin", height=float("inf"), out=tmp_path / "bad", generate=never_generate)
    assert not (tmp_path / "bad").exists()


def test_image_provider_routes_text_and_image_requests_to_the_official_endpoints(tmp_path, monkeypatch):
    calls = []
    reply = SimpleNamespace(data=[SimpleNamespace(b64_json=base64.b64encode(b"a png").decode())])

    def generate(**options):
        calls.append(("generate", options))
        return reply

    def edit(*, image, **options):
        calls.append(("edit", options))
        assert [item.read() for item in image] == [b"source"]
        return reply

    def client(**options):
        assert options["api_key"] == "test-key" and options["base_url"] == "https://api.openai.com/v1"
        return SimpleNamespace(images=SimpleNamespace(generate=generate, edit=edit))

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=client, OpenAIError=RuntimeError))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    source = tmp_path / "source.png"
    source.write_bytes(b"source")
    api = reference_sheet.openai_generator()
    assert api("dolphin", ()) == api("dolphin", (source,)) == b"a png"
    assert [kind for kind, _ in calls] == ["generate", "edit"]
    assert all(options["size"] == "1536x1024" and options["n"] == 1 for _, options in calls)

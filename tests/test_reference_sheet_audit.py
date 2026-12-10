"""Observable dimension and outline checks for the reference skill helper."""
import copy
import json
from pathlib import Path
import runpy
import subprocess
import sys

from PIL import Image, ImageDraw
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "skill" / "mesh-jig-reference-sheet" / "scripts" / "audit_sheet.py"
audit = runpy.run_path(str(SCRIPT))["audit"]


def fixture_sheet():
    image = Image.new("RGB", (80, 40), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((4, 10, 13, 29), fill=(220, 100, 30))  # 10 x 20
    draw.rectangle((44, 10, 53, 29), fill=(220, 100, 30))
    draw.rectangle((0, 0, 79, 2), fill="black")  # neutral title, not subject
    config = {"panels": {"front": [0, 0, 40, 40], "rear": [40, 0, 80, 40]},
              "comparisons": [{"name": "height", "axis": "height", "views": ["front", "rear"]}]}
    return image, config


def test_bounds_ignore_background_and_neutral_title_and_are_repeatable():
    image, config = fixture_sheet()
    result = audit(image, config)
    assert result == audit(image, config)
    assert result["views"]["front"]["subject_bbox"] == [4, 10, 14, 30]
    assert result["views"]["rear"]["subject_bbox"] == [44, 10, 54, 30]
    assert result["within_tolerance"] is True
    assert result["comparisons"][0]["spread_pct"] == 0


def test_mismatching_projection_fails_and_cross_axis_comparison_works():
    image, config = fixture_sheet()
    draw = ImageDraw.Draw(image)
    draw.rectangle((44, 10, 53, 29), fill="white")
    draw.rectangle((44, 10, 63, 19), fill=(220, 100, 30))  # top footprint, 20 x 10
    assert audit(image, config)["within_tolerance"] is False
    config["comparisons"] = [{"name": "world depth", "dimensions": [["front", "height"], ["rear", "width"]]}]
    assert audit(image, config)["within_tolerance"] is True
    draw.rectangle((44, 20, 63, 24), fill=(220, 100, 30))
    config["comparisons"] = [{"axis": "height", "views": ["front", "rear"]}]
    result = audit(image, config)
    assert result["comparisons"][0]["spread_pct"] == 25
    config["tolerance_pct"] = 25
    assert audit(image, config)["within_tolerance"] is True
    config["tolerance_pct"] = 24.999
    assert audit(image, config)["within_tolerance"] is False


def test_alpha_measures_neutral_parts_but_not_invisible_colored_pixels():
    image = Image.new("RGBA", (20, 20), (220, 100, 30, 0))
    ImageDraw.Draw(image).rectangle((3, 4, 9, 11), fill=(80, 80, 80, 255))
    config = {"mode": "alpha", "panels": {"top": [0, 0, 20, 20]}}
    result = audit(image, config)
    assert result["views"]["top"]["subject_bbox"] == [3, 4, 10, 12]
    assert result["within_tolerance"] is None  # measured, no comparisons requested
    with pytest.raises(ValueError, match="no foreground"):
        audit(image, {**config, "mode": "chroma"})
    with pytest.raises(ValueError, match="transparent background"):
        audit(image.convert("RGB"), config)


@pytest.mark.parametrize("box", [[0, 0, 100, 40], [4, 4, 4, 10], [0, 0, 40.0, 40], [-1, 0, 40, 40]])
def test_bad_panels_rejected(box):
    image, config = fixture_sheet()
    config["panels"]["front"] = box
    with pytest.raises(ValueError):
        audit(image, config)


def test_empty_mask_unknown_dimension_and_clipping_flag():
    image, config = fixture_sheet()
    with pytest.raises(ValueError, match="no foreground"):
        audit(Image.new("RGB", image.size, "white"), config)
    invalid = copy.deepcopy(config)
    invalid["comparisons"][0]["axis"] = "depth"
    with pytest.raises(ValueError, match="unknown view or dimension"):
        audit(image, invalid)
    config["panels"]["front"] = [4, 10, 14, 30]
    assert audit(image, config)["views"]["front"]["touches_panel_edge"] is True


def test_mirrored_outline_matches_despite_offset_scale_and_neutral_geometry():
    image = Image.new("RGB", (150, 90), "white")
    # The neutral protrusion belongs to the outline even though chroma omits it.
    front = Image.new("RGB", (20, 30), "white")
    draw = ImageDraw.Draw(front)
    draw.rectangle((6, 0, 19, 29), fill=(220, 100, 30))
    draw.rectangle((0, 4, 5, 9), fill="black")
    rear = front.transpose(Image.Transpose.FLIP_LEFT_RIGHT).resize((40, 60), Image.Resampling.NEAREST)
    image.paste(front, (5, 17))
    image.paste(rear, (98, 7))
    config = {"panels": {"front": [0, 0, 75, 90], "rear": [75, 0, 150, 90]},
              "comparisons": [{"axis": "height", "views": ["front", "rear"]}]}
    result = audit(image, config)
    assert result["within_tolerance"] is False
    assert result["outline_comparisons"] == [
        {"views": ["front", "rear"], "iou": 1.0, "touches_panel_edge": []},
    ]
    # Bright paint inside a closed opaque outline shouldn't count as missing shape.
    ImageDraw.Draw(image).rectangle((13, 26, 21, 35), fill="white")
    assert audit(image, config)["outline_comparisons"] == result["outline_comparisons"]

    # Put the rear protrusion on the wrong side without changing any coarse bounds.
    image.paste(rear.transpose(Image.Transpose.FLIP_LEFT_RIGHT), (98, 7))
    wrong = audit(image, config)
    assert wrong["comparisons"] == result["comparisons"]
    assert wrong["outline_comparisons"][0]["iou"] < 0.8


def test_outline_uses_alpha_and_reports_a_clipped_view():
    image = Image.new("RGBA", (80, 50), (255, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 5, 9, 29), fill=(60, 60, 60, 255))
    draw.rectangle((52, 10, 61, 34), fill=(220, 220, 220, 255))
    config = {"mode": "alpha", "panels": {"left": [0, 0, 40, 50], "right": [40, 0, 80, 50]}}
    assert audit(image, config)["outline_comparisons"] == [
        {"views": ["left", "right"], "iou": 1.0, "touches_panel_edge": ["left"]},
    ]
    assert audit(image, {**config, "outline_pairs": []})["outline_comparisons"] == []
    with pytest.raises(ValueError, match="two distinct configured views"):
        audit(image, {**config, "outline_pairs": [["left", "hero"]]})


def test_background_mode_uses_neutral_silhouettes_for_both_dimensions_and_overlap():
    image = Image.new("RGB", (60, 30), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((5, 6, 16, 21), fill="#aaaaaa")
    draw.rectangle((42, 6, 53, 21), fill="#666666")
    config = {"mode": "background", "panels": {"top": [0, 0, 30, 30], "underside": [30, 0, 60, 30]},
              "outline_pairs": [["top", "underside"]],
              "comparisons": [{"axis": "width", "views": ["top", "underside"]}]}
    result = audit(image, config)
    assert result["comparisons"][0]["values"] == [12, 12]
    assert result["outline_comparisons"][0]["iou"] == 1.0


def test_cli_writes_overlay_with_agreement_and_both_mismatch_colors(tmp_path):
    image, config = fixture_sheet()
    draw = ImageDraw.Draw(image)
    draw.rectangle((4, 10, 8, 14), fill="white")
    draw.rectangle((44, 10, 48, 14), fill="white")
    # Leave only the subjects in the crops so the background mask can use their borders.
    config["panels"] = {"front": [0, 4, 40, 40], "rear": [40, 4, 80, 40]}
    sheet, settings, report = (tmp_path / name for name in ("sheet.png", "config.json", "report.json"))
    image.save(sheet)
    settings.write_text(json.dumps(config), encoding="utf-8")
    before = sheet.read_bytes()
    result = subprocess.run([sys.executable, str(SCRIPT), "--sheet", str(sheet), "--config", str(settings),
                             "--out", str(report), "--overlays", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    outline = json.loads(report.read_text())["outline_comparisons"][0]
    assert 0 < outline["iou"] < 1
    with Image.open(tmp_path / outline["overlay"]) as overlay:
        colors = {color for _, color in overlay.getcolors(maxcolors=10_000)}
        assert {(85, 93, 105), (12, 107, 187), (207, 95, 19)} <= colors
    assert sheet.read_bytes() == before


def test_cli_writes_report_returns_failure_and_preserves_inputs(tmp_path):
    image, config = fixture_sheet()
    ImageDraw.Draw(image).rectangle((44, 30, 53, 34), fill=(220, 100, 30))
    sheet = tmp_path / "sheet.png"
    settings = tmp_path / "config.json"
    output = tmp_path / "report.json"
    image.save(sheet)
    settings.write_text(json.dumps(config), encoding="utf-8")
    before = (sheet.read_bytes(), settings.read_bytes())
    command = [sys.executable, str(SCRIPT), "--sheet", str(sheet), "--config", str(settings), "--out"]
    result = subprocess.run(command + [str(output)], capture_output=True, text=True)
    assert result.returncode == 1, result.stderr
    assert json.loads(output.read_text())["within_tolerance"] is False
    assert before == (sheet.read_bytes(), settings.read_bytes())
    for input_path in (sheet, settings):
        result = subprocess.run(command + [str(input_path)], capture_output=True, text=True)
        assert result.returncode == 2
        assert "must not overwrite" in result.stderr
        assert before == (sheet.read_bytes(), settings.read_bytes())

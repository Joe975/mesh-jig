"""The reference page names only files the Pages workflow deploys, and every viewer faces the model's front."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "site" / "index.html"
PUBLIC = set((ROOT / "PUBLIC_FILES.txt").read_text(encoding="utf-8").split())


def test_gallery_repeats_selected_clips_even_without_a_seam_contract():
    page = PAGE.read_text(encoding="utf-8")
    player = page.split("const nativePlay=", 1)[1].split("const buildClips =", 1)[0]
    assert player.startswith("()=>viewer.play({repetitions:Infinity});")
    assert "viewer.currentTime = 0;\n    nativePlay();" in player
    assert "if(viewer.paused)nativePlay()" in player
    assert player.count("viewer.play(") == 1


def test_cloud_canyon_reuses_gallery_glbs_and_umami_property():
    import base64
    import gzip
    import html
    import json
    import math

    page = PAGE.read_text(encoding='utf-8')
    section = page.split('<section id="swallowtail-orchard">')[1].split('</section>')[0]
    assert section.count('href="cloud-canyon/" data-umami-event="cloud-canyon-open"') == 1
    picks = json.loads(html.unescape(re.search(r'data-explore="([^"]+)"', section)[1]))
    scene = ROOT / 'site/cloud-canyon'
    tracker = re.search(r'<script defer src="https://cloud\.umami\.is/script\.js"[^>]+></script>', page)[0]
    assert (scene / 'index.html').read_text(encoding='utf-8').count(tracker) == 1
    roster = json.loads((scene / 'flock.json').read_text(encoding='utf-8'))
    assert len(roster) == 10
    local_names = {'Qwen4-35B-A3B, local', 'Qwen3.8 Flash Next, local'}
    later = {'Opus 5.6 High, Claude Code', 'Sonnet 5.6 High, Claude Code'}     # the flock is a reviewed ten
    flock_picks = [pick for pick in picks if pick['model'] not in local_names | later]
    assert {member['src'] for member in roster} == {'../' + pick['src'] for pick in flock_picks}
    assert all((ROOT / member['src'][3:]).is_file() for member in roster)
    cloud_data = json.loads((scene / 'clouds.json').read_text(encoding='utf-8'))
    grid = gzip.decompress(base64.b64decode(cloud_data['gzip'], validate=True))
    layout = json.loads((scene / 'scene.json').read_text(encoding='utf-8'))
    assert len(grid) == 2*math.prod(layout['cells'])
    assert (scene / 'clouds.json').stat().st_size < 1_000_000
    assert all(path.relative_to(ROOT).as_posix() in PUBLIC for path in scene.iterdir() if path.is_file())


def test_swordsman_card_uses_a_square_reference_thumbnail():
    from PIL import Image
    page = PAGE.read_text(encoding='utf-8')
    card = re.search(r'<a href="#anime-swordsman"><img src="([^"]+)"', page).group(1)
    assert card == 'showcase/reference-anime-swordsman-nav/image-01.png'
    with Image.open(ROOT / card) as image:
        assert image.size == (280, 280)
    assert card != 'showcase/reference-anime-swordsman/image-02.png'


def test_dinosaur_cards_use_their_square_reference_thumbnails():
    from PIL import Image

    page = PAGE.read_text(encoding='utf-8')
    cards = {'tyrannosaurus-rex': 'image-01.png', 'triceratops': 'image-02.png'}
    for subject, name in cards.items():
        card = re.search(rf'<a href="#{subject}"><img src="([^"]+)"', page).group(1)
        assert card == f'showcase/reference-dinosaurs-nav/{name}'
        assert card in PUBLIC
        with Image.open(ROOT / card) as image:
            assert image.size == (280, 280)


def test_horse_reference_library_uses_two_reviewed_gallops():
    import html
    import json

    page = PAGE.read_text(encoding='utf-8')
    section = page.split('<section id="horse">', 1)[1].split('</section>', 1)[0]
    assert re.search(r'<img class="sheet"[^>]+>\s*(?:<p class=\"sheet-link\">.*?</p>\s*)?<div class="explore"', section)
    assert section.index('id="horse-reference-animations"') > section.rindex('</figure></div></div>')
    assert section.index('id="horse-reference-animations"') < section.index('Scores and build context')
    refs = [json.loads(html.unescape(value)) for value in re.findall(r'data-reference-preview="([^"]+)"', section)]
    assert len(refs) == 2
    assert 'Six-view gallop' in refs[0]['caption'] and 'Side-view gallop' in refs[1]['caption']
    for ref in refs:
        assert 'AI-generated with MiniMax H3' in ref['caption']
        assert all(ref[key] in PUBLIC and (ROOT / ref[key]).is_file() for key in ('gif', 'poster'))
    models = json.loads(html.unescape(re.search(r'data-explore="([^"]+)"', section)[1]))
    flash = next(model for model in models if model['model'] == 'Qwen3.8 Flash Next, local')
    # At least the six gallop users so far (the GPT-6.3 Astra horse is the sixth); a later build from the same
    # gallop input adds to them.
    assert sum('motionRefs' in model for model in models if model is not flash) >= 6
    if flash['animated']:
        assert set(flash['motionRefs']) == {'run'}
        assert flash['clipLabels'] == ['idle', 'walk', 'run', 'jump', 'rear_up']
    else:
        assert 'No playable rig' in flash['warning'] and 'motionRefs' not in flash
    qwen = next(model for model in models
                if model['src'] == 'showcase/explore-horse-qwen4-35b-local-20261204/model-01.glb')
    assert set(qwen['motionRefs']) == {'run'}
    assert qwen['clipLabels'] == ['idle', 'walk', 'run', 'jump', 'rear_up']
    assert qwen['facts']['stages']['rig']['passed'] is False
    assert all('reference-horse-gallop-20261115/' in model['motionRefs']['run']['gif']
               for model in models if 'motionRefs' in model)
    for path, count, score, best in (
            ('showcase/explore-horse-astra-62-high-ideation-20261128/model-01.glb', 17, .8377, .8393),
            ('showcase/explore-horse-sol-62-high-ideation-20261128/model-01.glb', 14, .8357, .8365),
            ('showcase/explore-horse-astra63-high-20261212/model-01.glb', 9, .8355, .8355)):
        model = next(p for p in models if p['src'] == path)
        assert (model['builds'], model['score'], model['best']) == (count, score, best)
        assert set(model['motionRefs']) == {'run'} and model['facts']['stages']['rig']['passed']


def test_cyborg_library_shows_both_approved_views_of_five_motions():
    import html
    import json

    page = PAGE.read_text(encoding='utf-8')
    section = page.split('<section id="cyborg">', 1)[1].split('</section>', 1)[0]
    assert re.search(r'<img class="sheet"[^>]+>\s*(?:<p class=\"sheet-link\">.*?</p>\s*)?<div class="explore"', section)
    assert section.index('id="cyborg-reference-animations"') > section.rindex('</figure></div></div>')
    refs = [json.loads(html.unescape(value)) for value in re.findall(r'data-reference-preview="([^"]+)"', section)]
    assert len(refs) == 10
    for i, clip in enumerate(('Idle', 'Walk', 'Run', 'Jump', 'Punch'), 1):
        grid, single = refs[2 * (i - 1):2 * i]
        assert grid['gif'] == f'showcase/reference-cyborg-motion/animation-{i:02}.gif'
        assert single['gif'] == f'showcase/reference-cyborg-single-motion-20261129/animation-{i:02}.gif'
        for ref in (grid, single):
            assert ref['caption'].startswith(clip) and 'AI-generated with MiniMax H3' in ref['caption']
            assert all(ref[key] in PUBLIC and (ROOT / ref[key]).is_file() for key in ('gif', 'poster'))
    models = json.loads(html.unescape(re.search(r'data-explore="([^"]+)"', section)[1]))
    for model in models:
        assert 'angry_face' not in model.get('motionRefs', {})
        assert all('showcase/reference-cyborg-motion/' in ref['gif'] for ref in model.get('motionRefs', {}).values())


def test_four_cyborg_high_benchmarks_keep_native_clips_and_approved_grids():
    import html
    import json
    from mesh_jig import glb

    section = PAGE.read_text(encoding="utf-8").split('<section id="cyborg">', 1)[1].split('</section>', 1)[0]
    picks = json.loads(html.unescape(re.search(r'data-explore="([^"]+)"', section)[1]))
    clips = ["idle", "walk", "run", "jump", "punch", "angry_face"]
    cases = {
        "astra": (19, .6086, .6115, 2),
        "sol": (17, .6240, .6240, 3),
        "terra": (15, .5232, .5253, 0),
        "luna": (13, .5387, .5387, 1),
    }
    for builder, (count, score, best, diagnostics) in cases.items():
        package = f"showcase/explore-cyborg-{builder}-high-ideation-20261129"
        pick, = [p for p in picks if p["src"] == f"{package}/model-01.glb"]
        assert (pick["builds"], pick["score"], pick["best"]) == (count, score, best)
        assert pick["clipLabels"] == clips and pick["facts"]["stages"]["rig"]["passed"]
        animated, static = (glb.read_glb(ROOT / package / f"model-{i:02}.glb")[0] for i in (1, 2))
        assert [a["name"] for a in animated["animations"]] == clips
        assert not static.get("animations")
        assert list(pick["motionRefs"]) == clips[:-1]
        for i, clip in enumerate(clips[:-1], 1):
            assert pick["motionRefs"][clip]["gif"] == f"showcase/reference-cyborg-motion/animation-{i:02}.gif"
        assert len(list((ROOT / package).glob("image-*.png"))) == 2 + diagnostics
    terra = next(p for p in picks if "explore-cyborg-terra-high-ideation" in p["src"])
    assert "lack planted feet" in terra["warning"] and "separate" in terra["warning"]


def test_changelog_has_three_recent_and_twenty_collapsed_publishes():
    page = PAGE.read_text(encoding='utf-8')
    recent = page.split('<ol class="publish-recent"', 1)[1].split('</ol>', 1)[0]
    archive = page.split('<details class="publish-archive">', 1)[1].split('</details>', 1)[0]
    assert recent.count('<li>') == 3
    assert archive.count('<li>') == 20
    assert '<summary>Last 20 publishes</summary>' in archive
    assert 'tabindex="0" role="region" aria-label="Last 20 publishes"' in archive
    assert '.publish-scroll { max-height:320px; overflow-y:auto;' in page
    assert page.index('id="changelog"') < page.index('<nav aria-label="Sections">')
    assert recent.count('<a ') == 3 and archive.count('<a ') == 20
    assert 'class="publish-title" href="?subject=' in recent
    row_pattern = r'<li><time datetime="[^"]+">[^<]+</time><a class="publish-title" href="(\?subject=[^"]+)">([^<]+)</a></li>'
    recent_rows = re.findall(row_pattern, recent)
    archive_rows = re.findall(row_pattern, archive)
    assert len(recent_rows) == 3 and len(archive_rows) == 20
    assert recent_rows == archive_rows[:3]
    assert all('model=' in link and '#' in link and title.strip() for link, title in archive_rows)
    workflow = (ROOT / '.github/workflows/pages.yml').read_text(encoding='utf-8')
    assert 'fetch-depth: 0' in workflow
    assert 'tools/build_publish_history.py --repo' in workflow


def test_ember_cat_and_cyborg_keep_failed_native_clips_and_no_ik():
    import html
    import json
    picks=[p for s in re.findall(r'data-explore="([^"]*)"',PAGE.read_text(encoding='utf-8')) for p in json.loads(html.unescape(s))]
    for subject,cost,count in [('cyborg',.241716,6),('cat',.268819,4)]:
        pick=next(p for p in picks if f'explore-{subject}-muse-ember-high-20261117/' in p['src'])
        assert pick['animated'] and len(pick['clipLabels'])==count and not pick.get('terrain')
        assert 'all 12 submissions failed' in pick['warning'] and 'IK was not reached' in pick['warning']
        assert not pick['facts']['stages']['rig']['passed']
        assert pick['facts']['stages']['rig']['passing_candidates']==0
        assert pick['facts']['stages']['efficiency']['total_usd']==cost


def test_ember_failed_ik_is_available_with_qualification_visible():
    import html
    import json
    picks=[json.loads(html.unescape(s)) for s in re.findall(r'data-explore="([^"]*)"',PAGE.read_text(encoding='utf-8'))]
    pick=next(p for rows in picks for p in rows if 'explore-horror-muse-ember-high-20261117/' in p['src'])
    assert pick['terrain']=='horror-muse-ember-high-v1' and pick['builds']==5
    assert 'qualification failed' in pick['warning'] and 'six foot-contact clusters' in pick['warning']
    assert 'No accepted game-ready package' in pick['warning']
    assert pick['facts']['stages']['rig']['submissions']==8
    assert pick['facts']['stages']['efficiency']['total_usd']==.137802


def test_carbon_partial_run_keeps_visual_and_browser_failures_visible():
    import html
    import json
    page=(ROOT/'site/index.html').read_text(encoding='utf-8')
    choices=[json.loads(html.unescape(s)) for s in re.findall(r'data-explore="([^"]*)"',page)]
    pick=next(p for rows in choices for p in rows if p['model']=='Gemini 4 Carbon high, OpenRouter')
    assert pick['terrain']=='horror-carbon-high-v1'
    assert '2 of 5 reviewed attempts' in pick['warning'] and '0.40 gate' in pick['warning']
    assert 'still fails slip (1.73 m/s)' in pick['warning']
    assert pick['facts']['stages']['rig']['submissions']==4
    assert pick['facts']['stages']['efficiency']['total_usd']==7.995875


def test_qwen4_horror_retains_failed_game_status_and_unpriced_cost_scope():
    import html
    import json
    section = PAGE.read_text(encoding='utf-8').split('<section id="horror">', 1)[1].split('</section>', 1)[0]
    picks = json.loads(html.unescape(re.search(r'data-explore="([^"]+)"', section).group(1)))
    pick = next(p for p in picks if p['model'] == 'Qwen4 Max high, OpenRouter')
    assert pick['provider'] == 'Alibaba (Qwen)' and pick['clipLabels'] == ['sprint', 'leap']
    assert pick['score'] == .3938 and pick['best'] == .4207 and pick['builds'] == 5
    assert pick['terrain']=='horror-qwen4-high-v1' and 'No accepted game-ready package' in pick['warning']
    assert 'Experimental terrain demo; qualification failed' in pick['warning']
    assert 'All three game proposals failed' in pick['warning']
    assert pick['facts']['stages']['rig']['passed']
    assert pick['facts']['stages']['rig']['passing_candidates'] == 3
    efficiency = pick['facts']['stages']['efficiency']
    assert efficiency['total_usd'] == 1.570083 and 'unpriced' in efficiency['kind']


def test_swordsman_shows_the_shared_reference_tier_builds():
    import html
    import json
    import struct
    page = PAGE.read_text(encoding='utf-8')
    section = page.split('<section id="anime-swordsman">', 1)[1].split('</section>', 1)[0]
    sheet = 'showcase/reference-anime-swordsman-20261210/image-01.png'
    assert f'<img class="sheet" src="{sheet}" width="1536" height="2096"' in section and sheet in PUBLIC
    picks = json.loads(html.unescape(re.search(r'data-explore="([^"]+)"', section)[1]))
    expected = [  # model, cap, score, best, evaluations, triangles, minutes, approximate
        ('Opus 5.6 High, Claude Code (50k)', 50000, .7733, .7798, 10, 49548, 91.1, False),
        ('Gemini 4 Neon High, Antigravity CLI (25k)', 25000, .7637, .7637, 30, 16624, 296, False),
        ('Gemini 4 Neon High, Antigravity CLI (50k)', 50000, .7594, .7594, 30, 41856, 375, False),
        ('Gemini 4 Neon High, Antigravity CLI (10k)', 10000, .7435, .7435, 23, 9368, 273, False),
        ('Sonnet 5.6 High, Claude Code (50k)', 50000, .7426, .7426, 12, 48176, 94.2, False),
        ('Opus 5.5 High, Claude Code (50k)', 50000, .724, .724, 21, 46114, 520, True),
        ('GPT-6.2 Astra High, Codex CLI (50k)', 50000, .7169, .7243, 15, 24680, 230, True),
        ('GPT-6.2 Astra High, Codex CLI (25k)', 25000, .7123, .7131, 17, 21032, 210, True),
        ('GPT-6.2 Astra High, Codex CLI (10k)', 10000, .7112, .712, 23, 9990, 200, True),
        ('Opus 5.5 High, Claude Code (10k)', 10000, .7047, .7047, 29, 9280, 460, True),
        ('Opus 5.5 High, Claude Code (25k)', 25000, .6932, .6935, 13, 24796, 405, True),
    ]
    assert [p['model'] for p in picks] == [row[0] for row in expected]
    assert 'data-start="0"' in section, 'opens on the highest score'
    names = ['idle', 'walk', 'run', 'taunt', 'overhead_chop', 'horizontal_slash']
    motion = {'run', 'taunt', 'overhead_chop', 'horizontal_slash'}
    for pick, (model, cap, score, best, builds, triangles, minutes, approx) in zip(picks, expected):
        facts = pick['facts']
        assert (pick['score'], pick['best'], pick['builds'], pick['effort']) == (score, best, builds, 'high')
        assert (facts['triangles'], facts['stages']['model']['triangle_limit']) == (triangles, cap)
        assert triangles <= cap and facts['cost'] == 'not reported (subscription)'
        assert facts['minutes'] == minutes and bool(facts.get('minutes_approx')) == approx
        assert pick['clipLabels'] == names and pick['animated']
        assert facts['stages']['rig']['passed'] is True
        clips = facts['stages']['clips']
        assert set(clips) == set(names) and all(clip['passed'] for clip in clips.values())
        assert [clips[name]['metrics']['seconds'] for name in names] == [2, 1, .6, 4.4, 3, 3]
        assert [name for name in names if clips[name]['metrics']['loop']] == ['idle', 'walk', 'run']
        assert set(pick['motionRefs']) == motion and 'terrain' not in pick
        for ref in pick['motionRefs'].values():
            assert ref['gif'] in PUBLIC and ref['poster'] in PUBLIC and 'MiniMax H3' in ref['caption']
        assert pick['src'] in PUBLIC and pick['outline'] in PUBLIC
        raw = (ROOT / pick['src']).read_bytes()
        length = struct.unpack_from('<I', raw, 12)[0]
        assert [a['name'] for a in json.loads(raw[20:20 + length])['animations']] == names
        assert 'Sampled checks do not certify clearance' in pick['warning']
    assert 'Eleven builds from three subscription drivers' in section
    for slug in ('explore-anime-swordsman-sol-high-20261126', 'explore-anime-swordsman-astra-high-20261126',
                 'explore-anime-swordsman-qwen4-35b-local-20261205'):
        # Replaced in the gallery; the sealed packages stay in the repository.
        assert f'showcase/{slug}/' not in section and (ROOT / 'showcase' / slug / 'release.json').is_file()
    assert 'showcase/reference-anime-swordsman/' not in section, 'the replaced sheet package stays, unshown'
    for slug in ('explore-anime-swordsman-astra-high-20261116',
                 'explore-anime-swordsman-sol62-high-20261118',
                 'explore-anime-swordsman-qwen38-local-high-20261119',
                 'reference-anime-swordsman-motion'):
        assert f'showcase/{slug}/' not in section and not (ROOT / 'showcase' / slug).exists()
    assert not (ROOT / 'site/terrain/swordsman-qwen38.json').exists()
    registry = json.loads((ROOT / 'site/terrain/characters.json').read_text(encoding='utf-8'))
    assert 'swordsman-qwen38-high-v1' not in registry['characters']


def test_terrain_characters_are_lazy_anonymous_and_bound_to_their_public_models():
    import hashlib
    import json
    page=PAGE.read_text(encoding='utf-8')
    assert 'All animations' in page and 'main.play(defaultAnimation(' in page
    assert "import('./terrain/viewer.js?v=2')" in page
    assert '<script type="module" src="terrain/viewer.js"' not in page
    registry=json.loads((ROOT/'site/terrain/characters.json').read_text(encoding='utf-8'))
    assert {'horror-v1','horse-astra-v1','horse-fable-v1',
            'cyborg-astra62-high-video-v1'} <= set(registry['characters'])
    expected_legs = {'cyborg': 2, 'horse': 4, 'horror': 6, 'swordsman': 2, 'cat': 2, 'tyrannosaurus': 2, 'triceratops': 4}
    for key, row in registry['characters'].items():
        raw=(ROOT/'site/terrain'/row['data']).read_bytes();data=json.loads(raw)
        assert data['version']==2
        assert hashlib.sha256(raw).hexdigest()==row['sha256']
        assert hashlib.sha256((ROOT/row['model']).read_bytes()).hexdigest()==data['glb_sha256']==row['glb_sha256']
        subject = key.split('-', 1)[0]
        assert len(data['runtime']['limbs']) == expected_legs[subject]
        assert all(j['name']=='j'+str(j['node']) for j in data['runtime']['skeleton']['joints'])
        assert not any(s in json.dumps(data) for s in ('local-work','C:\\','contract_sha256','provenance'))
    assert all('site/'+p.relative_to(ROOT/'site').as_posix() in PUBLIC for p in (ROOT/'site/terrain').rglob('*') if p.is_file())


def test_stage_scorecards_and_the_leaderboard_preserve_missing_data():
    import html
    import json
    page = PAGE.read_text(encoding='utf-8')
    assert page.index('</nav>') < page.index('class="leaderboards"') < page.index('<main')
    board = page[page.index('class="leaderboards"'):page.index('</aside>', page.index('class="leaderboards"'))]
    assert board.count('<li>') == 6, 'three for quality, three for price/quality'
    assert page.count('class="stage-scorecard"') == page.count('<model-viewer')
    picks = [p for data in re.findall(r'data-explore="([^"]+)"',page) for p in json.loads(html.unescape(data))]
    kimi = next(p for p in picks if p['model']=='Kimi K3.1 Pro High, OpenRouter')
    stages = kimi['facts']['stages']
    assert stages['model']['metrics']['numeric_score'] == .4568
    assert stages['model']['triangle_limit'] == 32000
    assert stages['rig']['passed'] is False and stages['rig']['passing_candidates'] == 0
    assert stages['clips']['sprint']['passed'] is True and stages['clips']['leap']['passed'] is False
    assert stages['efficiency']['total_usd'] == 3.5591478
    assert 'interrupted startup calls unpriced' in page
    assert 'Not measured' in page and 'Unavailable' in page


def test_horse_sheet_links_the_meadow_right_under_the_sheet():
    section = PAGE.read_text(encoding='utf-8').split('<section id="horse">', 1)[1].split('</section>', 1)[0]
    assert re.search(r'<img class="sheet"[^>]+>\s*<p class="sheet-link"><a href="https://ourweirdfuture\.dev/experiments/'
                     r'mesh-jig/horses/" data-umami-event="horse-meadow-open">Same horse, different rigs', section)
    assert PAGE.read_text(encoding='utf-8').count('class="sheet-link"') == 5


def test_cyborg_sheet_links_the_sparring_gym_right_under_the_sheet():
    section = PAGE.read_text(encoding='utf-8').split('<section id="cyborg">', 1)[1].split('</section>', 1)[0]
    assert re.search(r'<img class="sheet"[^>]+>\s*<p class="sheet-link"><a href="https://ourweirdfuture\.dev/experiments/'
                     r'mesh-jig/cyborgs/" data-umami-event="cyborg-gym-open">See them in the gym</a>', section)


def test_every_reference_sheet_leads_directly_to_its_explorer():
    sections = re.findall(r'<section id="([^"]+)">(.*?)</section>', PAGE.read_text(encoding='utf-8'), re.S)
    assert sections
    for name, body in sections:
        assert re.match(r'\s*<h2>[^<]+</h2>\s*<img class="sheet"', body), f'{name}: content before the sheet'
        gap = re.search(r'<img class="sheet"[^>]*>(.*?)<div class="explore"', body, re.S)
        # only a one-line link to a page built on the subject may sit here (sheet_link in selection.json)
        between = re.sub(r'^\s*<p class="sheet-link"><a [^>]+>[^<]+</a></p>', '', gap.group(1)) if gap else None
        assert gap and not between.strip(), f'{name}: a block was inserted between the sheet and viewer'
        context = re.search(r'<details class="section-context">.*?</details>', body, re.S)
        if context:
            assert body.index(context.group(0)) > body.index('</figure></div></div>'), name
        outside_context = body.replace(context.group(0), '') if context else body
        assert '<table' not in outside_context and 'class="cohort"' not in outside_context, name
    intro = re.search(r'<p class="lede">(.*?)</p>', PAGE.read_text(encoding='utf-8'), re.S).group(1)
    assert len(re.sub(r'<[^>]+>', '', intro).split()) <= 35


def test_public_agent_entry_points_share_site_publishing_rules():
    target = 'skill/mesh-jig-publish-results/SKILL.md#reference-site-publishing'
    for filename in ('AGENTS.md', 'CLAUDE.md'):
        assert target in (ROOT / filename).read_text(encoding='utf-8')
    assert '## Reference-site publishing' in (ROOT / 'skill/mesh-jig-publish-results/SKILL.md').read_text(encoding='utf-8')


def test_gif_export_assets_are_bundled_and_each_viewer_has_its_own_controls():
    page = PAGE.read_text(encoding='utf-8')
    assert page.count('class="gif-export"') == page.count('<model-viewer')
    assert page.count('class="gif-cancel"') == page.count('<model-viewer')
    for name in ('gif-export.js', 'gif-core.js', 'gif-worker.js', 'vendor/gifenc.js', 'vendor/gifenc.LICENSE'):
        assert 'site/' + name in PUBLIC
        assert (ROOT / 'site' / name).is_file()
    exporter = (ROOT / 'site/gif-export.js').read_text()
    assert 'idealAspect: false' in exporter
    assert 'visibilitychange' in exporter
    assert "{type: 'module'}" in exporter


def test_every_file_the_page_names_is_published_and_deployed():
    text = PAGE.read_text(encoding="utf-8")
    names = re.findall(r'(?:src|href)="([^":#]+)"', text)
    assert names
    deployed = ("showcase/reference-", "showcase/explore-")      # what .github/workflows/pages.yml copies
    for name in names:
        repo_path = name if name.startswith("showcase/") else "site/" + name
        if repo_path.endswith('/'):
            repo_path += 'index.html'
        assert not name.startswith("showcase/") or name.startswith(deployed), f"{name} is not deployed"
        assert repo_path in PUBLIC, f"the page names {name}, which is not published"
        assert (ROOT / repo_path).is_file(), name


def test_every_viewer_starts_front_three_quarter_loads_lazily_and_takes_touch_drags():
    """mesh-jig models face Blender +Y, which is glTF -Z: 180deg faces them, and the page opens at 215deg, a front
    three-quarter view (Joe, 25 Nov). With touch-action pan-y a vertical swipe scrolled the page instead of turning
    the model."""
    viewers = re.findall(r"<model-viewer[^>]*>", PAGE.read_text(encoding="utf-8"))
    assert viewers
    assert all('camera-orbit="215deg' in v and 'loading="lazy"' in v and 'touch-action="none"' in v for v in viewers)


def test_every_viewer_is_lit_by_the_studio_key_light():
    """Every viewer uses the published studio HDR at exposure 0.45, not model-viewer's neutral default (Joe, 11 Dec
    2026). The HDR is a small 512 x 256 Radiance file, published and deployed with the page."""
    viewers = re.findall(r"<model-viewer[^>]*>", PAGE.read_text(encoding="utf-8"))
    assert viewers
    for v in viewers:
        assert re.findall(r'environment-image="([^"]*)"', v) == ["studio.hdr"], v
        assert re.findall(r'exposure="([^"]*)"', v) == ["0.45"], v
    hdr = ROOT / "site" / "studio.hdr"
    assert "site/studio.hdr" in PUBLIC and hdr.is_file()
    data = hdr.read_bytes()
    header = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 256 +X 512\n"
    assert data.startswith(header) and len(data) == len(header) + 512 * 256 * 4 == 524_337


def _shown_bytes(page, root):
    shown = re.findall(r'src="(showcase/[^"]+)"', page)
    return sum((root / s).stat().st_size for s in shown)


def test_the_page_stays_light():
    """Lazy gallery growth is bounded without giving older sections extra room."""
    page = PAGE.read_text(encoding="utf-8")
    octopus = re.search(r'<section id="octopus">.*?</section>', page, re.S)
    added = octopus.group(0) if octopus else ''
    cyborg = re.search(r'<section id="cyborg">.*?</section>', page, re.S)
    cyborg_section = cyborg.group(0) if cyborg else ''
    dinosaur_sections = re.findall(r'<section id="(?:tyrannosaurus-rex|triceratops)">.*?</section>', page, re.S)
    mech = re.search(r'<section id="mech">.*?</section>', page, re.S).group(0)
    other = page.replace(added, '').replace(cyborg_section, '').replace(mech, '')
    for section in dinosaur_sections:
        other = other.replace(section, '')
    assert len(dinosaur_sections) == 2
    # Count the shepherd's opening model, sheet and navigation portrait together.
    shepherd = re.search(r'<section id="cyber-shepherd">.*?</section>', page, re.S).group(0)
    portrait = 'src="showcase/reference-cyber-shepherd/image-02.png"'
    assert other.count(portrait) == 1
    other = other.replace(shepherd, '').replace(portrait, '')
    # The top-scoring Opus model includes a 4K atlas and ten clips (21.7 MB).
    shepherd_bytes = _shown_bytes(shepherd + portrait, ROOT)
    assert shepherd_bytes < 25_000_000
    assert _shown_bytes(other, ROOT) < 46_500_000
    # The mech opens on its best score, Opus 5.6 High: 6.5 MB with its atlas and four clips.
    assert _shown_bytes(mech, ROOT) < 9_000_000
    # Both opening GLBs include all ten clips; the T. rex opens on Opus 5.6 High (2.6 MB).
    assert _shown_bytes(''.join(dinosaur_sections), ROOT) < 6_500_000
    assert _shown_bytes(added, ROOT) < 15_000_000
    assert _shown_bytes(cyborg_section, ROOT) < 6_000_000
    total = _shown_bytes(page, ROOT)
    assert total - shepherd_bytes < 66_500_000
    assert total < 91_500_000


def test_gallery_byte_accounting_counts_only_shown_assets(tmp_path):
    (tmp_path / 'showcase').mkdir()
    (tmp_path / 'showcase' / 'shown.png').write_bytes(b'12345')
    (tmp_path / 'showcase' / 'download.glb').write_bytes(b'123456789')
    page = '<img src="showcase/shown.png"><a href="showcase/download.glb">Download</a>'
    assert _shown_bytes(page, tmp_path) == 5


def test_every_example_sheet_is_published():
    """An example's jig.json names its sheet; the exporter carries no images, so it must be a published showcase file."""
    import json
    for jig in sorted((ROOT / "examples").glob("*/jig.json")):
        source = json.loads(jig.read_text(encoding="utf-8")).get("sheet", {}).get("source")
        if source:
            sheet = (jig.parent / source).resolve()
            assert sheet.is_file(), (jig, source)
            assert sheet.relative_to(ROOT.resolve()).as_posix() in PUBLIC, (jig, source)


def test_every_model_the_explorer_can_load_is_published():
    import html
    import json
    blocks = re.findall(r'data-explore="([^"]+)"', PAGE.read_text(encoding="utf-8"))
    assert blocks
    for block in blocks:
        for pick in json.loads(html.unescape(block)):
            assert pick["src"].startswith("showcase/explore-") and pick["src"] in PUBLIC, pick["src"]
            assert (ROOT / pick["src"]).is_file(), pick["src"]


def test_original_astra62_cyborg_is_withdrawn_and_video_version_remains():
    import html
    import json
    page = PAGE.read_text(encoding='utf-8')
    picks = [p for block in re.findall(r'data-explore="([^"]+)"', page)
             for p in json.loads(html.unescape(block))]
    old = 'showcase/explore-cyborg-astra62-high-20261118'
    video = 'showcase/explore-cyborg-astra62-high-video-20261118'
    assert not any(p['src'].startswith(old + '/') for p in picks)
    assert not (ROOT / old).exists()
    assert any(p['src'].startswith(video + '/') for p in picks)
    registry = json.loads((ROOT / 'site/terrain/characters.json').read_text())['characters']
    assert 'cyborg-astra62-high-v1' not in registry
    assert 'cyborg-astra62-high-video-v1' in registry
    assert not (ROOT / 'site/terrain/cyborg-astra62.json').exists()
    assert not (ROOT / 'site/terrain/cyborg-astra62.release.json').exists()
    assert 'subject=cyborg&amp;model=gpt-6-2-astra-high-codex#cyborg' not in page
    assert 'was withdrawn from the live gallery' in (ROOT / video / 'README.md').read_text()


def test_astra_horror_replacement_and_fable_keep_their_estimated_costs():
    import html
    import json
    page = PAGE.read_text(encoding='utf-8')
    picks = [p for block in re.findall(r'data-explore="([^"]+)"', page)
             for p in json.loads(html.unescape(block))]
    old = 'showcase/explore-horror-astra62-high-20261118'
    replacement = 'showcase/explore-horror-astra62-high-timebox-20261120'
    astra, = (p for p in picks if p['src'].startswith(replacement + '/'))
    fable, = (p for p in picks if p['src'].startswith('showcase/explore-horror-fable-api-20261110/'))
    assert 'US$11.60 estimated (subscription equivalent)' == astra['facts']['cost']
    assert 'US$17.46 estimated (incomplete, one call unpriced)' == fable['facts']['cost']
    assert (astra['score'], astra['builds']) == (0.5485, 10)
    assert not any(p['src'].startswith(old + '/') for p in picks)
    assert not (ROOT / old).exists()
    assert 'horror-astra62-high-v1' not in json.loads((ROOT / 'site/terrain/characters.json').read_text())['characters']
    for name in ('horror-astra62.json', 'horror-astra62.release.json'):
        assert not (ROOT / 'site/terrain' / name).exists()


def test_neon_horror_replacement_keeps_alias_and_metered_cost():
    import html
    import json
    old = 'showcase/explore-horror-neon-high-20261119'
    new = 'showcase/explore-horror-neon-high-timebox-20261120'
    page = PAGE.read_text(encoding='utf-8')
    picks = [p for block in re.findall(r'data-explore="([^"]+)"', page)
             for p in json.loads(html.unescape(block))]
    neon, = (p for p in picks if p['src'] == new + '/model-01.glb')
    assert neon['linkAliases'] == ['gemini-4-neon-high-antigravity-19-nov']
    assert neon['facts']['cost'] == 'US$17.82 estimated (subscription equivalent)'
    assert (neon['score'], neon['builds']) == (0.5486, 8)
    assert neon['facts']['passed'] is True
    assert not any(p['src'].startswith(old + '/') for p in picks)
    assert not (ROOT / old).exists()


def test_sol62_comparisons_keep_prior_models_and_matching_native_clips():
    import html
    import json
    import struct
    page = PAGE.read_text(encoding='utf-8')
    cases = {
        'ninja': 'showcase/explore-ninja-sol-high-20261112/model-01.glb',
        'mech': 'showcase/explore-mech-sol-high-20261111/model-01.glb',
        'caterpillar': 'showcase/explore-caterpillar/model-06.glb',
        'horse': 'showcase/explore-horse-openai-20261112/model-02.glb',
        'cat': 'showcase/explore-cat-sol-high-20261112/model-01.glb',
    }
    for subject, old_src in cases.items():
        section = page.split(f'<section id="{subject}"', 1)[1].split('</section>', 1)[0]
        picks = json.loads(html.unescape(re.search(r'data-explore="([^"]+)"', section).group(1)))
        old = next(p for p in picks if p['src'] == old_src)
        new = next(p for p in picks if p['src'].startswith(f'showcase/explore-{subject}-sol62-high-20261118/'))
        assert new['effort'] == 'high' and new['provider'] == 'OpenAI'
        assert new['model'].startswith('GPT-6.2 Sol high, Codex')
        def clips(src):
            raw = (ROOT / src).read_bytes()
            size = struct.unpack_from('<I', raw, 12)[0]
            return [a['name'] for a in json.loads(raw[20:20+size]).get('animations', [])]
        assert new['clipLabels'] == clips(new['src'])
        assert old['animated'] and set(new['clipLabels']) == set(clips(old_src))
        assert new['facts']['stages']['rig']['passed']


def test_head62_comparisons_preserve_prior_choices_and_eight_native_clips():
    import html
    import json
    import struct
    page = PAGE.read_text(encoding='utf-8')
    section = page.split('<section id="huge-head"', 1)[1].split('</section>', 1)[0]
    picks = json.loads(html.unescape(re.search(r'data-explore="([^"]+)"', section).group(1)))
    old = {
        'showcase/explore-huge-head-animated-astra-high-20261115/model-01.glb',
        'showcase/explore-huge-head-hydrogen-high-20261114/model-01.glb',
        'showcase/explore-huge-head-fable-high-20261114/model-01.glb',
    }
    assert old <= {p['src'] for p in picks}
    names = ['idle', 'walk', 'run', 'jump', 'bite', 'grin', 'yell', 'look']
    for family in ('Sol', 'Astra'):
        new = next(p for p in picks if p['model'] == f'GPT-6.2 {family} high, Codex')
        assert new['provider'] == 'OpenAI' and new['effort'] == 'high' and new['animated']
        assert new['builds'] == 5
        assert new['src'].startswith(f'showcase/explore-huge-head-{family.lower()}62-high-20261118/')
        assert new['src'] in PUBLIC
        raw = (ROOT / new['src']).read_bytes()
        size = struct.unpack_from('<I', raw, 12)[0]
        native = [a['name'] for a in json.loads(raw[20:20+size]).get('animations', [])]
        assert native == new['clipLabels']
        assert len(native) == len(names) and set(native) == set(names)
        stages = new['facts']['stages']
        assert stages['model']['triangle_limit'] == 60000
        assert set(stages['clips']) == set(names)
        # Structural failure remains publishable evidence, never inferred away by animation presence.
        assert isinstance(stages['rig']['passed'], bool)


def test_motion_reference_media_belong_to_selected_models_and_clips():
    import html
    import json
    from PIL import Image
    page = PAGE.read_text(encoding='utf-8')
    for section in page.split('<section id="')[1:]:
        subject = section.split('"', 1)[0]
        data = re.search(r'data-explore="([^"]+)"', section)
        if not data:
            continue
        picks = json.loads(html.unescape(data[1]))
        for pick in picks:
            refs = pick.get('motionRefs', {})
            if refs:
                assert pick['animated']
            for clip, ref in refs.items():
                if pick.get('clipLabels'):
                    assert clip in pick['clipLabels']
                for key in ('gif', 'poster'):
                    assert ref[key] in PUBLIC
                    with Image.open(ROOT / ref[key]) as image:
                        assert list(image.size) == ref['size']
                        if key == 'gif':
                            assert image.is_animated


def test_caterpillar_models_use_the_approved_reference_for_both_native_clips():
    import html
    import json
    page = PAGE.read_text(encoding='utf-8')
    section = page.split('<section id="caterpillar">', 1)[1].split('</section>', 1)[0]
    picks = json.loads(html.unescape(re.search(r'data-explore="([^"]+)"', section)[1]))
    expected = {'Gemini 4 Neon High, Antigravity, 25 Nov', 'Qwen4-35B-A3B, local',
                'Opus 5.6 High, Claude Code', 'Sonnet 5.6 High, Claude Code'}
    referenced = [pick for pick in picks if pick.get('motionRefs')]
    assert {pick['model'] for pick in referenced} == expected
    assert len(referenced) == len(expected)
    clips = ['inchworm', 'inchworm_travel']
    for entry in referenced:
        assert entry['clipLabels'] == clips
        assert set(entry['motionRefs']) == set(clips)
        for ref in entry['motionRefs'].values():
            assert ref['gif'] == 'showcase/reference-caterpillar-inchworm-20261125/animation-01.gif'
            assert ref['poster'] == 'showcase/reference-caterpillar-inchworm-20261125/image-01.png'
    assert picks[int(re.search(r'data-start="(\d+)"', section)[1])]['model'] == 'Gemini 4 Argon'


def test_removed_sections_and_download_rows_stay_off_the_page():
    """Joe, 24-25 Nov: no gunship or sky-whale section (their packages stay published), no download-link rows."""
    page = PAGE.read_text(encoding='utf-8')
    assert '<section id="cannon-gunship"' not in page and '<section id="sky-whale"' not in page
    assert 'showcase/explore-cannon-gunship-sol62-high-20261118/model-01.glb' in PUBLIC
    assert 'class="model-downloads"' not in page


def test_fable52_open_cat_shows_native_clips_and_bound_terrain():
    import json
    from html.parser import HTMLParser
    class Picks(HTMLParser):
        choices=[]
        def handle_starttag(self,tag,attrs):
            attrs=dict(attrs)
            if 'data-explore' in attrs:self.choices.extend(json.loads(attrs['data-explore']))
    parser=Picks();parser.feed(PAGE.read_text(encoding='utf-8'))
    slug='explore-cat-fable52-high-open-20261120'
    pick=next(p for p in parser.choices if slug in p['src'])
    assert pick['clipLabels']==['idle','walk','run','jump']
    assert pick['facts']['stages']['rig']['passing_candidates']==5
    assert pick['facts']['stages']['rig']['submissions']==13
    assert pick['terrain']=='cat-fable52-high-open-v1'
    assert 'colour gates missed' in pick['warning'] and 'stairs and ridges are not qualified' in pick['warning']
    assert 'a sole sinks up to 14 mm in the run and 8 mm in the walk' in pick['warning']
    assert 'motionRefs' not in pick
    registry=json.loads((ROOT/'site/terrain/characters.json').read_text(encoding='utf-8'))['characters']
    assert registry['cat-fable52-high-open-v1']['model']==f'showcase/{slug}/model-01.glb'
    summary=json.loads((ROOT/f'showcase/{slug}/summary.json').read_text())
    assert summary['completed'] is True and summary['cost']['kind']=='unavailable'
    assert summary['result']=={'gates_passed':16,'gates_total':19,'numeric_score':.7133}


def test_swallowtail_gallery_maps_each_clip_in_native_order():
    import html
    import json
    import struct

    page = PAGE.read_text(encoding='utf-8')
    section = page.split('<section id="swallowtail-orchard">', 1)[1].split('</section>', 1)[0]
    assert re.search(r'<img class="sheet"[^>]+>\s*<div class="explore"', section)
    picks = json.loads(html.unescape(re.search(r'data-explore="([^"]+)"', section)[1]))
    clips = ('fly', 'barrel-roll', 'loop-the-loop', 'feed', 'smile-wink')
    assert len(picks) >= 10
    for pick in picks:
        path = pick['src']
        assert path in PUBLIC
        if pick['model'] in {'Qwen4-35B-A3B, local', 'Qwen3.8 Flash Next, local'} and not pick['animated']:
            assert 'No playable rig' in pick['warning'] and 'motionRefs' not in pick
            continue
        raw = (ROOT / path).read_bytes()
        size = struct.unpack_from('<I', raw, 12)[0]
        native = [animation['name'] for animation in json.loads(raw[20:20+size])['animations']]
        assert pick['clipLabels'] == native
        expected = set(clips) - ({'feed'} if 'Haiku' in pick['model'] else set())
        assert set(native) == expected == set(pick['motionRefs'])
        for index, name in enumerate(clips):
            if name not in pick['motionRefs']:
                continue
            ref = pick['motionRefs'][name]
            if name == 'fly':
                prefix = 'showcase/reference-swallowtail-orchard-fly-pacing-20261126/'
                assert ref['gif'] == prefix + 'animation-01.gif'
                assert ref['poster'] == prefix + 'image-01.png'
            else:
                assert ref['gif'].endswith(f'/animation-{index+1:02d}.gif')
                assert ref['poster'].endswith(f'/image-{index+3:02d}.png')
    hydrogen, = [pick for pick in picks if 'Hydrogen' in pick['model']]
    assert 'Full-gape cavity continuity remains unverified' in hydrogen['warning']
    neon, = [pick for pick in picks if 'Neon' in pick['model']]
    assert 'Feed still stretches 6.93%' in neon['warning']
    terra, = [pick for pick in picks if 'Terra' in pick['model']]
    assert 'Incomplete prototype' in terra['warning']
    assert 'Full-gape cavity attachment' in terra['warning']
    haiku, = [pick for pick in picks if 'Haiku' in pick['model']]
    assert 'Experimental diagnostic' in haiku['warning'] and 'no feed clip' in haiku['warning']
    for name in ('Fable 5.2', 'Opus 5.5', 'Sonnet 5.5', 'Opus 5.6', 'Sonnet 5.6'):
        built, = [pick for pick in picks if name in pick['model']]
        assert built['clipLabels'] == list(clips)
    sonnet, = [pick for pick in picks if 'Sonnet 5.5' in pick['model']]
    assert sonnet['facts']['triangles'] == 21351


def test_swallowtail_fly_loop_closes_and_preserves_the_other_clips():
    import numpy as np
    from PIL import Image
    from mesh_jig import glb

    reference = ROOT / 'showcase/reference-swallowtail-orchard-fly-loop/animation-01.gif'
    with Image.open(reference) as gif:
        assert gif.n_frames == 72 and gif.info['loop'] == 0
        intervals = []
        for i in range(gif.n_frames):
            gif.seek(i)
            intervals.append(gif.info['duration'])
        assert set(intervals) == {40, 50} and sum(intervals) == 3000
    packages = list((ROOT / 'showcase').glob('explore-swallowtail-orchard-*-fly-loop'))
    assert len(packages) == 6
    for fixed in packages:
        legacy = fixed.with_name(fixed.name.removesuffix('-fly-loop'))
        a, a_bin = glb.read_glb(legacy / 'model-01.glb')
        b, b_bin = glb.read_glb(fixed / 'model-01.glb')
        for key in ('meshes', 'materials', 'nodes', 'skins'):
            assert a[key] == b[key]
        for i, (original, revised) in enumerate(zip(a['animations'], b['animations'], strict=True)):
            assert original['name'] == revised['name']
            if revised['name'] == 'fly':
                for channel in revised['channels']:
                    s = revised['samplers'][channel['sampler']]
                    times = glb.accessor(b, b_bin, s['input']).ravel()
                    values = glb.accessor(b, b_bin, s['output']).reshape(len(times), -1)
                    left, right = values[0], values[-1]
                    if channel['target']['path'] == 'rotation' and left @ right < 0:
                        right = -right
                    np.testing.assert_allclose(left, right, rtol=0, atol=6e-7)
                continue
            assert original == revised, i
            for s in original['samplers']:
                for field in ('input', 'output'):
                    np.testing.assert_array_equal(glb.accessor(a, a_bin, s[field]),
                                                  glb.accessor(b, b_bin, s[field]))


def test_swallowtail_fly_pacing_keeps_its_duration_and_other_tracks():
    import numpy as np
    from PIL import Image
    from mesh_jig import glb

    ref = ROOT / 'showcase/reference-swallowtail-orchard-fly-pacing-20261126/animation-01.gif'
    with Image.open(ref) as image:
        assert image.n_frames == 64 and image.info['loop'] == 0
        durations = []
        for index in range(image.n_frames):
            image.seek(index)
            durations.append(image.info['duration'])
        assert sum(durations) == 3000 and set(durations) == {40, 50}

    models = list((ROOT / 'showcase').glob('explore-swallowtail-orchard-*-fly-paced'))
    assert len(models) >= 10
    for output in models:
        frozen = output.with_name(output.name.removesuffix('-fly-paced'))
        before, original = glb.read_glb(frozen / 'model-01.glb')
        after, revised = glb.read_glb(output / 'model-01.glb')
        for key in ('meshes', 'materials', 'nodes', 'skins'):
            assert before.get(key) == after.get(key)
        for a, b in zip(before['animations'], after['animations'], strict=True):
            assert a['name'] == b['name']
            if b['name'] == 'fly':
                stop_a = max(glb.accessor(before, original, s['input']).max() for s in a['samplers'])
                stop_b = max(glb.accessor(after, revised, s['input']).max() for s in b['samplers'])
                assert stop_a == stop_b
                for sampler in b['samplers']:
                    assert np.all(np.diff(glb.accessor(after, revised, sampler['input']).ravel()) > 0)
                continue
            assert a == b
            for sampler in a['samplers']:
                for key in ('input', 'output'):
                    np.testing.assert_array_equal(glb.accessor(before, original, sampler[key]),
                                                  glb.accessor(after, revised, sampler[key]))


def test_chicken_lady_feathers_play_inside_each_native_viewer():
    import html
    import json

    from PIL import Image

    page = PAGE.read_text(encoding='utf-8')
    section = page.split('<section id="chicken-lady">', 1)[1].split('</section>', 1)[0]
    picks = json.loads(html.unescape(re.search(r'data-explore="([^"]+)"', section)[1]))
    tracks = json.loads((ROOT / 'site/chicken-feathers.json').read_text(encoding='utf-8'))
    local_names = {f'Qwen4-35B-A3B, local ({effort})' for effort in ('low', 'medium', 'high', 'xhigh')}
    local_names.add('Qwen3.8 Flash Next, local')
    local_names.add('Qwen4-35B-A3B, local IQ4_XS (high)')
    budgets = {'showcase/explore-chicken-lady-astra-high-10k-20261210/model-01.glb': (9914, 10000),
               'showcase/explore-chicken-lady-astra63-high-20k-20261212/model-01.glb': (19668, 20000),
               'showcase/explore-chicken-lady-opus56-high-10k-20261222/model-01.glb': (9964, 10000),
               'showcase/explore-chicken-lady-sonnet56-high-10k-20261222/model-01.glb': (9916, 10000)}
    budget_picks = [pick for pick in picks if pick['src'] in budgets]
    assert len(budget_picks) == len(budgets)
    for pick in budget_picks:
        assert (pick['facts']['triangles'], pick['facts']['stages']['model']['triangle_limit']) == budgets[pick['src']]
    # Five-clip rigs whose briefs did not request the separate loose-feather effect.
    plain_rigs = {
        'showcase/explore-chicken-lady-mistral-5-flash-high-20261218/model-01.glb': 'Mistral',
        'showcase/explore-chicken-lady-mistral-5-nano-high-20261218/model-01.glb': 'Mistral',
        'showcase/explore-chicken-lady-gemini-helium-high-2026-12-19/model-01.glb': 'Google',
        'showcase/explore-chicken-lady-muse-glimmer-1-5-30b-int4-default-2026-12-19/model-01.glb': 'Meta',
    }
    plain_picks = [pick for pick in picks if pick['src'] in plain_rigs]
    assert {pick['src'] for pick in plain_picks} == set(plain_rigs)
    for pick in plain_picks:
        assert pick['provider'] == plain_rigs[pick['src']]
        assert pick['src'] in PUBLIC and pick['src'] not in tracks
        assert pick['animated'] and pick['facts']['stages']['rig']['passed']
        clips = pick['facts']['stages']['clips']
        assert [clips[name]['metrics']['seconds'] for name in ('idle', 'walk', 'run', 'jump', 'flap')] == [2, 1, .7, 1.1, 1.8]
        assert set(clips) == {'idle', 'walk', 'run', 'jump', 'flap'}
    original_picks = [pick for pick in picks if pick['src'] not in budgets and pick['model'] not in local_names
                      and '-api-repairs-20261207/' not in pick['src'] and pick['src'] not in plain_rigs]
    local_picks = [pick for pick in picks if pick['model'] in local_names]
    effect_picks = [*original_picks, *budget_picks]
    assert set(tracks) == {p['src'] for p in effect_picks}
    assert len({pick['src'] for pick in picks}) == len(picks)
    assert len({pick['model'] for pick in local_picks}) == len(local_picks)
    for pick in local_picks:
        assert pick['provider'] == 'Alibaba (Qwen)' and pick['src'] in PUBLIC
        if pick['animated']:
            clips = pick['facts']['stages']['clips']
            assert set(clips) == {'idle', 'walk', 'run', 'jump', 'flap'}
            assert [clips[name]['metrics']['seconds'] for name in ('idle', 'walk', 'run', 'jump', 'flap')] == [2, 1, .7, 1.1, 1.8]
        else:
            assert 'No playable rig' in pick['warning']
    assert 'Watch flap with loose feathers' not in page and 'flapPreview' not in page
    assert "import('./chicken-feathers.js')" in page
    assert len(original_picks) == 11
    slug = r'explore-chicken-lady-([a-z]+)-high(?:-2026120[24])?'
    assert {re.fullmatch(fr'showcase/{slug}/model-01\.glb', pick['src'])[1] for pick in original_picks} == {
        'astra', 'carbon', 'fable', 'haiku', 'hydrogen', 'luna', 'neon', 'opus', 'sol', 'sonnet', 'terra',
    }
    for pick in effect_picks:
        assert pick['animated'] and pick['facts']['stages']['rig']['passed']
        dialogue = pick['src'] in budgets or re.fullmatch(fr'showcase/{slug}/model-01\.glb',pick['src'])[1] in {'astra','carbon','fable'}
        expected = {'idle', 'walk', 'run', 'jump', 'flap'}
        if dialogue:
            expected.add('talk')
            assert pick['toon']['selected'] == ('cel' if '56-high-10k-' in pick['src'] else 'ink')
            assert {p['kind'] for p in pick['toon']['looks']} == {'cel','wash','ink'}
            assert pick['facts']['triangles'] <= 60000
            assert set(pick['motionRefs']) == {'talk'}
        assert set(pick['facts']['stages']['clips']) == expected
        prefix = pick['src'].rsplit('/', 1)[0]
        effect = tracks[pick['src']]
        assert {pick['src'], effect['texture'], prefix + '/release.json'} <= PUBLIC
        with Image.open(ROOT / effect['texture']) as image:
            assert image.mode == 'RGBA'
        assert len(effect['tracks']) == 3
        for keys in effect['tracks']:
            assert len(keys) >= 2 and .39 <= keys[0][0] < keys[-1][0] <= 1.8
            assert all(a[0] < b[0] for a,b in zip(keys,keys[1:]))
            assert all(k[4] > 0 and k[5] > 0 and 0 <= k[7] <= 1 for k in keys)
        if not dialogue:
            assert not pick.get('toon') and not pick.get('motionRefs')


def test_dinosaur_gallery_offers_reviewed_animation_sets():
    import html
    import json
    import struct

    page = PAGE.read_text(encoding='utf-8')
    common = {'idle', 'walk', 'run', 'recoil', 'charge-aim', 'dodge', 'turn-left', 'turn-right'}
    sol_label = 'GPT-6.2 Sol High, Codex'
    neon_label = 'Gemini 4 Neon High, Antigravity'
    astra_label = 'GPT-6.2 Astra High, Codex'
    fable_label = 'Claude Fable 5.2 High, Claude Code'
    glimmer_local = 'Muse Glimmer 1.5 30B STQ 3.5-bit High, API'
    qwen_local = 'Qwen4-35B-A3B High, API, NVFP4'
    fable_alias = 'claude-fable-5-2-high-claude-code-with-clearing-clips'
    sol_alias = 'gpt-6-2-sol-high-codex-with-clearing-upgrades'
    for subject, action, attack in (('tyrannosaurus-rex', 'roar', 'bite'), ('triceratops', 'head-toss', 'sweep')):
        section = page.split(f'<section id="{subject}">', 1)[1].split('</section>', 1)[0]
        assert 'https://ourweirdfuture.dev/experiments/mesh-jig/dinosaurs/' in section
        assert section.count('class="glb-download" download>Download GLB') == 2
        picks = json.loads(html.unescape(re.search(r'data-explore="([^"]*)"', section).group(1)))
        picks = [pick for pick in picks if '-api-repairs-20261207/' not in pick['src']]
        mistral = [pick for pick in picks if '-mistral-5-' in pick['src']]   # plain API runs, held below
        picks = [pick for pick in picks if pick not in mistral]
        if subject == 'tyrannosaurus-rex':
            assert sorted(pick['model'] for pick in mistral) == ['Mistral 5 Flash High, API', 'Mistral 5 Nano High, API']
            for pick in mistral:
                with (ROOT / pick['src']).open('rb') as model:
                    _, _, _, size, _ = struct.unpack('<4sIII4s', model.read(20))
                    names = {animation['name'] for animation in json.loads(model.read(size))['animations']}
                assert names == common | {action, attack}
                assert pick['facts']['stages']['rig']['passed'] is True
        else:
            assert mistral == []
        sol_path = f'showcase/explore-{subject}-sol-run-20261205/model-01.glb'
        neon_path = (
            'showcase/explore-tyrannosaurus-rex-neon-native-20261205/model-01.glb'
            if subject == 'tyrannosaurus-rex'
            else f'showcase/explore-{subject}-neon-clearing-20261205/model-01.glb'
        )
        expected = [
            (sol_label, sol_path, sol_alias),
            (fable_label, f"showcase/explore-{subject}-fable-{'mouth' if subject == 'tyrannosaurus-rex' else 'clearing'}-20261206/model-01.glb", fable_alias),
            (neon_label, neon_path, 'gemini-4-neon-high-antigravity-with-clearing-clips'),
        ]
        if subject == 'tyrannosaurus-rex':
            neon = next(pick for pick in picks if pick['model'] == neon_label)
            assert 'All 10 clips are native Neon builds' in neon['warning']
        if subject == 'triceratops':
            expected.append((astra_label,
                             'showcase/explore-triceratops-astra-clearing-20261205/model-01.glb',
                             'gpt-6-2-astra-high-codex-with-clearing-clips'))
            neon = next(pick for pick in picks if pick['model'] == neon_label)
            assert 'Idle, Walk and Head Toss are native Neon clips' in neon['warning']
        else:
            expected.append((astra_label, 'showcase/explore-tyrannosaurus-rex-astra-native-20261205/model-01.glb'))
            expected.append(('Qwen4-35B-A3B, local', 'showcase/explore-tyrannosaurus-rex-qwen4-35b-local-20261206/model-01.glb'))
            expected.append(('Qwen4-35B-A3B, local (unsteered)', 'showcase/explore-tyrannosaurus-rex-qwen4-35b-unsteered-20261206/model-01.glb'))
        expected.append(('Claude Haiku 5.5 High, Claude Code', f'showcase/explore-{subject}-haiku-high-20261207/model-01.glb'))
        expected.append(('Claude Sonnet 5.5 High, Claude Code', f'showcase/explore-{subject}-sonnet-high-20261207/model-01.glb'))
        if subject == 'triceratops':
            expected.append(('Qwen4-35B-A3B, local (unsteered)', 'showcase/explore-triceratops-qwen4-35b-unsteered-20261207/model-01.glb'))
        expected.append(('Claude Opus 5.5 High, Claude Code', f'showcase/explore-{subject}-opus-high-20261208/model-01.glb'))
        if subject == 'tyrannosaurus-rex':
            for effort in ('low', 'medium', 'high'):    # the 12 Dec Neon effort sweep, 10k quads with PBR maps
                expected.append((f'Gemini 4 Neon {effort.capitalize()}, Antigravity, 10k PBR, 12 Dec',
                                 f'showcase/explore-tyrannosaurus-rex-gemini-4-neon-{effort}-20261212/model-01.glb'))
        if subject == 'triceratops':                    # Neon High again, 10k quads with PBR maps
            expected.append(('Gemini 4 Neon High, Antigravity, 10k PBR, 26 Dec',
                             'showcase/explore-triceratops-gemini-4-neon-high-20261226/model-01.glb'))
        if subject == 'tyrannosaurus-rex':              # the two local models, 28 Dec
            expected.append((glimmer_local, 'showcase/explore-tyrannosaurus-rex-muse-glimmer-1-5-30b-stq-3-5-bit-high-20261228/model-01.glb'))
            expected.append((qwen_local, 'showcase/explore-tyrannosaurus-rex-qwen4-35b-a3b-nvfp4-high-20261228/model-01.glb'))
        for tier in ('Opus', 'Sonnet'):
            expected.append((f'Claude {tier} 5.6 High, Claude Code',
                             f'showcase/explore-{subject}-{tier.lower()}56-high-20261223/model-01.glb'))
        assert sorted((pick['model'], pick['src'], *pick.get('linkAliases', [])) for pick in picks) == sorted(expected)
        opening = sol_path
        if subject == 'tyrannosaurus-rex':              # opens on its best score
            opening = 'showcase/explore-tyrannosaurus-rex-opus56-high-20261223/model-01.glb'
        assert re.search(r'<model-viewer[^>]+ src="([^"]+)"', section).group(1) == opening
        for pick in picks:
            assert 'clearing' not in pick['warning'].lower()
            assert pick['src'] in PUBLIC
            with (ROOT / pick['src']).open('rb') as model:
                magic, _, _, size, chunk = struct.unpack('<4sIII4s', model.read(20))
                assert magic == b'glTF' and chunk == b'JSON'
                animations = json.loads(model.read(size))['animations']
            clips = common | {action, attack}
            if pick['model'] == astra_label and subject == 'triceratops':
                clips.remove('run')
            if pick['model'] == astra_label and subject == 'tyrannosaurus-rex':
                assert 'All ten native Astra clips passed' in pick['warning']
                assert 'Roar failed visual review' not in pick['warning']
            if pick['model'] == 'Qwen4-35B-A3B, local':
                clips = {'roar', 'bite'}
                assert 'two provisional jaw clips' in pick['warning']
            assert len(animations) == len(clips)
            assert {animation['name'] for animation in animations} == clips
            stages = pick['facts']['stages']
            assert set(stages['clips']) == clips
            if pick['model'] == fable_label:
                added = {name for name, clip in stages['clips'].items() if clip.get('added')}
                if subject == 'tyrannosaurus-rex':
                    assert added == set()
                    assert 'upper and lower teeth' in pick['warning']
                    assert 'Fable authored all ten clips' in pick['warning']
                else:
                    assert added == {'run', attack, 'recoil', 'turn-left', 'turn-right'}
                    assert 'authored later for the fight scene' in pick['warning']
            if pick['model'] == 'Claude Haiku 5.5 High, Claude Code':
                assert stages['rig']['passed'] is False
                assert stages['rig']['passing_candidates'] == 0
                assert stages['rig']['submissions'] == 6
                failing = {'tyrannosaurus-rex': clips - {'turn-right'}, 'triceratops': {'dodge'}}[subject]
                assert {clip for clip, record in stages['clips'].items() if not record['passed']} == failing
                assert 'Experimental ten-clip rig' in pick['warning']
            elif pick['model'] == 'Qwen4-35B-A3B, local (unsteered)' and subject == 'triceratops':
                assert stages['rig']['passed'] is False
                assert stages['rig']['passing_candidates'] == 0
                assert stages['rig']['submissions'] == 20
                assert {clip for clip, record in stages['clips'].items() if not record['passed']} == {'walk', 'run', 'dodge'}
                assert 'Experimental ten-clip rig' in pick['warning']
            elif pick['model'] == 'Qwen4-35B-A3B, local (unsteered)':
                assert stages['rig']['passed'] is False
                assert stages['rig']['passing_candidates'] == 0
                assert stages['rig']['submissions'] == 12
                assert {clip for clip, record in stages['clips'].items() if record['passed']} == {'turn-left', 'turn-right'}
                assert 'Experimental ten-clip rig' in pick['warning']
            elif pick['model'] == qwen_local:
                assert stages['rig']['passed'] is False
                assert stages['rig']['passing_candidates'] == 0
                assert stages['rig']['submissions'] == 23
                assert {clip for clip, record in stages['clips'].items() if not record['passed']} == {'run'}
                assert 'Run just misses' in pick['warning']
            else:
                assert stages['rig']['passed'] is True
            assert {name for name, clip in stages['clips'].items() if clip['metrics']['loop']} == clips & {'idle', 'walk', 'run'}


def test_chicken_sheet_links_to_the_parkour_circuit():
    page = PAGE.read_text(encoding='utf-8')
    section = page.split('<section id="chicken-lady">', 1)[1].split('</section>', 1)[0]
    assert re.search(
        r'<img class="sheet"[^>]+>\s*<p class="sheet-link"><a '
        r'href="https://ourweirdfuture\.dev/experiments/mesh-jig/chickens/" '
        r'data-umami-event="chicken-circuit-open">'
        r'Watch the Chicken Lady parkour circuit</a></p>\s*<div class="explore"',
        section,
    )



def test_hosted_repair_trial_keeps_playable_results_and_native_gate_status():
    import html
    import json
    import struct

    page = PAGE.read_text(encoding='utf-8')
    for subject, clips in {
        'tyrannosaurus-rex': {'idle', 'walk', 'run', 'roar', 'bite', 'recoil', 'charge-aim', 'dodge',
                             'turn-left', 'turn-right'},
        'chicken-lady': {'idle', 'walk', 'run', 'jump', 'flap', 'talk'},
    }.items():
        section = page.split(f'<section id="{subject}">', 1)[1].split('</section>', 1)[0]
        choices = json.loads(html.unescape(re.search(r'data-explore="([^"]+)"', section)[1]))
        additions = {pick['src']: pick for pick in choices if '-api-repairs-20261207/' in pick['src']}
        for provider, model, alias in (
            ('OpenAI', 'GPT-6 Luna', 'luna'), ('Anthropic', 'Claude Haiku 5.5', 'haiku'),
        ):
            src = f'showcase/explore-{subject}-{alias}-api-repairs-20261207/model-01.glb'
            pick = additions.pop(src)
            assert pick['model'] == f'{model} High, {provider} API' and pick['provider'] == provider
            assert src in PUBLIC and pick['score'] <= pick['best']
            with (ROOT / src).open('rb') as stream:
                magic, _, _, size, chunk = struct.unpack('<4sIII4s', stream.read(20))
                assert magic == b'glTF' and chunk == b'JSON'
                animations = json.loads(stream.read(size)).get('animations', [])
            stages = pick['facts']['stages']
            assert stages['model']['metrics']['numeric_score'] == pick['score']
            if not pick['animated']:
                assert not animations and 'No playable rig' in pick['warning']
                continue
            assert {animation['name'] for animation in animations} == set(stages['clips']) == clips
            assert stages['rig']['submissions'] >= 1
            if not stages['rig']['passed']:
                assert stages['rig']['passing_candidates'] == 0
                assert 'Experimental rig' in pick['warning']
        assert not additions

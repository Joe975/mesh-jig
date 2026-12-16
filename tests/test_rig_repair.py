"""Synthetic examples for opt-in repair."""
import json

import numpy as np
import pytest

from glbkit import box, write_glb
from mesh_jig import cli, glb, rig, skin, rig_repair as trial


def test_only_connected_endpoints_move_and_masses_stay_normalised():
    # A second layer lies even closer to vertex zero than its own neighbour.
    points = np.array([[0., 0, 0], [.01, 0, 0], [.001, 0, 0], [.011, 0, 0]])
    weights = np.eye(2)[[0, 1, 0, 0]]
    mats = np.tile(np.eye(4)[:3], (2, 2, 1, 1))
    mats[1, 1, 0, 3] = .10
    edges = np.array([[0, 1], [2, 3]])
    new = trial.relax(points, weights, edges, mats, 1.9, 2)
    assert new.min() >= 0
    np.testing.assert_allclose(new.sum(axis=1), 1)
    np.testing.assert_array_equal(new[2:], weights[2:])
    pose = trial.posed(points, new, trial.matrix(mats))
    assert np.linalg.norm(pose[0, 1]-pose[1, 1]) < .02
    np.testing.assert_array_equal(trial.relax(points, weights, edges, mats, 1.9, 2), new)


def test_removing_motion_fails_even_if_contract_passes():
    before = dict(clips={'jump': {'max_displacement_mm': 500}})
    after = dict(issues=[], clips={'jump': {'max_displacement_mm': 474}})
    assert not trial.evaluate(before, after, [])['screened']
    after['clips']['jump']['max_displacement_mm'] = 500
    assert trial.evaluate(before, after, [])['screened']
    pts = np.arange(24).reshape(8, 3)/100.
    w = np.eye(2)[[0]*4+[1]*4]
    mats = np.tile(np.eye(4)[:3], (2, 2, 1, 1))
    mats[1, 1, 0, 3] = .10
    flags = trial.travel(pts, w, np.eye(2)[[0]*8], ['root', 'hand'], {'jump': mats})
    assert flags[0][:2] == ['jump', 'hand']
    assert not trial.evaluate(before, after, flags)['screened']


def test_weight_only_export_matches_sampler_and_preserves_animation(tmp_path):
    source = write_glb(tmp_path/'source.glb', [('body', box((.4, .3, .2)), (.3, 0, 0))])
    script = tmp_path/'rig.py'
    script.write_text('''def skeleton(model):
    return [dict(name="root", head=(0,0,0), tail=(0,0,.1), parent=None),
            dict(name="arm", head=(.2,0,0), tail=(.4,0,0), parent="root")]
def weights(name, position, piece):
    return "arm"
def pose(clip, t):
    return {"arm": [("Z", t*90)]}
''')
    contract = {'fps': 4, 'clips': {'turn': {'seconds': 1}}}
    asset = tmp_path/'original.glb'
    rig.build(source, script, contract, asset)
    doc, blob = glb.read_glb(asset)
    pts, w, edges, mapping = trial.graph(doc, blob)
    w[:] = [.25, .75]
    a, b = tmp_path/'a.glb', tmp_path/'b.glb'
    for target in (a, b):
        trial.export(asset, target, w, mapping, 2)
    assert a.read_bytes() == b.read_bytes()
    with pytest.raises(FileExistsError):
        trial.export(asset, a, w, mapping, 2)
    assert not rig.check(source, a, contract)['issues']
    before = rig.check(source, asset, contract)
    detail = trial.diagnose(doc, blob, asset, a, contract, before)
    assert detail['node'] == 'body'
    assert detail['before_weights'] == [{'arm': 1.}, {'arm': 1.}]
    assert detail['after_weights'] == [{'root': .25, 'arm': .75}]*2
    assert detail['before_mm'] == pytest.approx(detail['rest_mm'], abs=1e-4)
    mats = dict(trial.transforms(doc, blob, contract))['turn']
    p = trial.posed(pts, w, trial.matrix(mats))
    tri = doc['meshes'][doc['nodes'][0]['mesh']]['primitives'][0]
    idx = glb.accessor(doc, blob, tri['indices']).astype(int).reshape(-1, 3)
    for i in range(5):
        np.testing.assert_allclose(p[mapping[0][idx], i], skin.posed(a, 'turn', i/4).tris, atol=1e-6)


def test_jaw_split_follows_connected_layers_despite_overlapping_heights():
    pts = np.array([[0, -.1, -.7], [0, .01, -.9], [0, -.01, -.9], [0, .15, -1.]])
    edges = np.array([[0, 1], [2, 3]])
    w = np.eye(2)[[1, 0, 1, 0]]
    names = ['Head', 'Jaw']
    split = trial.jaw_branches(pts, edges, w, names, np.zeros(3))
    np.testing.assert_array_equal(split, np.eye(2)[[1, 1, 0, 0]])
    # A single continuous layer is ambiguous.
    joined = np.vstack([edges, [1, 2]])
    np.testing.assert_array_equal(trial.jaw_branches(pts, joined, w, names, np.zeros(3)), w)


def test_contact_guard_ignores_originally_separate_motion_and_finds_new_drift():
    pytest.importorskip('scipy.spatial')
    doc = {'nodes': [{'name': 'a', 'mesh': 0}, {'name': 'b', 'mesh': 1}],
           'meshes': [{'primitives': [{}]}, {'primitives': [{}]}]}
    mapping = [np.array([0, 1]), np.array([2, 3])]
    pts = np.array([[0, 0, 0], [1, 0, 0], [.005, 0, 0], [1.005, 0, 0]])
    old = np.eye(2)[[0, 0, 0, 1]]
    new = np.eye(2)[[0, 0, 1, 1]]
    mats = np.tile(np.eye(4)[:3], (2, 2, 1, 1))
    mats[1, 1, 0, 3] = .02
    links, _, _ = trial.tethers(doc, mapping, pts, old, mats)
    np.testing.assert_array_equal(links, [[0, 2]])
    stats = trial.nearby_audit(doc, mapping, pts, old, new, {'jump': mats})
    assert stats['a/b'] == dict(pairs=2, stable=1, flagged=1, max_rise_mm=20.)
    assert trial.new_gaps({'a': {'jump': [0, 20], 'run': [20, 21]}}) == [('a', 'jump', 0, 20)]


def test_submillimetre_bevel_does_not_share_weights_across_unconnected_surfaces():
    points = np.array([[0, 0, 0], [.0001, 0, 0], [.1, 0, 0], [0, .0001, 0], [.2, 0, 0]])
    edges = np.array([[0, 1], [1, 2], [2, 4]])
    weights = np.eye(2)[[0, 1, 1, 0, 1]]
    new = trial.close_pairs(points, edges, weights)
    np.testing.assert_array_equal(new[:2], [[.5, .5], [.5, .5]])
    np.testing.assert_array_equal(new[2:], weights[2:])


@pytest.mark.parametrize('offset', [.022, -.018])
def test_attachment_limits_apply_in_both_directions_and_leave_sliders_free(offset):
    pytest.importorskip('scipy.spatial')
    doc = {'nodes': [{'mesh': 0}, {'mesh': 1}],
           'meshes': [{'primitives': [{}]}, {'primitives': [{}]}]}
    ids = [np.array([0, 1]), np.array([2, 3])]
    pts = np.array([[0, 0, 0], [1, 0, 0], [.028, 0, 0], [1.028, 0, 0]])
    original = np.eye(2)[[0, 0, 0, 1]]
    seed = np.eye(2)[[0, 0, 1, 1]]
    mats = np.tile(np.eye(4)[:3], (2, 2, 1, 1))
    mats[1, 1, 0, 3] = offset
    pairs, high, low = trial.tethers(doc, ids, pts, original, mats)
    np.testing.assert_array_equal(pairs, [[0, 2]])
    new = trial.relax(pts, seed, pairs, mats, high, 2, minimum=low)
    posed = trial.posed(pts, new, trial.matrix(mats))[:, 1]
    assert .0219 <= np.linalg.norm(posed[0]-posed[2]) <= .0321
    np.testing.assert_array_equal(new[[1, 3]], original[[1, 3]])
    # An explicit split assigning the two ends to opposite branches takes priority.
    assert len(trial.tethers(doc, ids, pts, original, mats, seed)[0]) == 0


def test_midpoint_check_finds_arc_below_floor_between_passing_keys(tmp_path):
    pytest.importorskip('scipy.spatial')
    source = write_glb(tmp_path/'source.glb', [('tip', box((.1, .1, .1)), (0, 0, 1))])
    script = tmp_path/'rig.py'
    script.write_text('''def skeleton(model):
    return [dict(name="root", head=(0,0,0), tail=(0,0,.1), parent=None),
            dict(name="arm", head=(0,0,0), tail=(.4,0,0), parent="root")]
def weights(name, position, piece):
    return "arm"
def pose(clip, t):
    return {"arm": [("X", t*170)]}
''')
    contract = {'fps': 1, 'clips': {'turn': {'seconds': 1, 'ground_drop_mm_max': 250}}}
    asset = tmp_path/'original.glb'
    rig.build(source, script, contract, asset)
    assert not rig.check(source, asset, contract)['issues']
    audit = trial.midpoint_audit(*glb.read_glb(asset), contract, asset)
    assert audit['frames'] == 1
    assert audit['excursions'][0][:2] == ['turn', 'ground_drop_mm_max']
    assert audit['excursions'][0][2] > 900


def test_sole_only_redirects_distant_weights_on_supported_components():
    strip = np.array([[0, 0, 0], [.01, 0, 0], [.02, .01, 0], [.03, .09, 0]])
    pts = np.vstack([strip, strip+[1, 0, 0], [0, 1, 0]])
    heads = np.array([[0, .08, 0], [0, .3, 0], [0, .6, 0]])
    edges = np.array([[0, 1], [1, 2], [2, 3], [4, 5], [5, 6], [6, 7], [3, 8], [8, 7]])
    w = np.eye(3)[[0, 0, 0, 0, 0, 1, 2, 2, 2]]
    w[2] = [.2, .1, .7]
    new = trial.sole_weights(pts, w, edges, heads)
    np.testing.assert_allclose(new[2], [.9, .1, 0])
    np.testing.assert_array_equal(new[3:], w[3:])
    np.testing.assert_allclose(new.sum(axis=1), 1)
    np.testing.assert_allclose(trial.sole_weights(pts, new, edges, heads), new)


def test_arc_preserves_loop_seam_and_horizontal_travel():
    times = np.array([0., .5, 1.])
    v = np.array([[0., 2., 0.], [1., 3., 2.], [0., 2., 0.]])
    t, new = trial.arc_keys(times, v, np.array([0., 10., 0., 3., 0.]), 8)
    np.testing.assert_array_equal(new[np.searchsorted(t, times)], v)
    np.testing.assert_allclose(new[4], [.5, 2.51, 1.])
    for j in (0, 2):
        np.testing.assert_allclose(new[:, j], np.interp(t, times, v[:, j]))
    assert np.all(np.diff(t) > 0) and len(t) == 10
    with pytest.raises(ValueError, match='passing keys'):
        trial.arc_keys(times, v, np.array([0., 10., 9., 3., 0.]), 8)


def test_between_key_correction_round_trips_without_changing_the_authored_poses(tmp_path):
    source = write_glb(tmp_path/'source.glb', [('tip', box((.1, .1, .1)), (0, 0, 1))])
    script = tmp_path/'rig.py'
    script.write_text('''def skeleton(model):
    return [dict(name="root", head=(0,0,0), tail=(0,0,.1), parent=None),
            dict(name="arm", head=(0,0,0), tail=(.4,0,0), parent="root")]
def weights(name, position, piece):
    return "arm"
def pose(clip, t):
    return {"arm": [("X", t*170)]}
''')
    spec = {'fps': 1, 'clips': {'turn': {'seconds': 1, 'ground_drop_mm_max': 250}}}
    asset = tmp_path/'original.glb'
    rig.build(source, script, spec, asset)
    before = trial.sample_floor(asset, spec, 2)
    assert before['turn'][1] > 900
    out = tmp_path/'candidate.glb'
    assert trial.ground_pass(asset, out, spec, before) == 'arc'
    assert not rig.check(source, out, spec)['issues']
    assert trial.sample_floor(out, spec)['turn'].max() < 250
    a, b = (skin.TriangleSampler(*glb.read_glb(f)) for f in (asset, out))
    for t in (0, 1):
        np.testing.assert_array_equal(a.triangles('turn', t), b.triangles('turn', t))
    with pytest.raises(FileExistsError):
        trial.ground_pass(asset, asset, spec, before)
    copy = tmp_path/'copy.glb'
    assert trial.ground_pass(out, copy, spec, trial.sample_floor(out, spec, 2)) == 'unchanged'
    assert copy.read_bytes() == out.read_bytes()


def test_repair_command_is_repeatable_keeps_inputs_and_refuses_reuse(tmp_path):
    pytest.importorskip('scipy.spatial')
    source = write_glb(tmp_path/'figure.glb', [('body', box((.4, .3, .2)), (.3, 0, 0))])
    script = tmp_path/'pose.py'
    script.write_text("""def skeleton(model):
    return [dict(name="root", head=(0,0,0), tail=(0,0,.1), parent=None),
            dict(name="arm", head=(.2,0,0), tail=(.4,0,0), parent="root")]
def weights(name, position, piece):
    return {"arm": (position[:,0] > .3).astype(float), "root": (position[:,0] <= .3).astype(float)}
def pose(clip, t):
    return {"arm": {"move": (t,0,0)}}
""")
    spec = {'fps': 4, 'clips': {'reach': {'seconds': 1, 'max_edge_ratio': 2}}}
    contract = tmp_path/'spec.json'
    contract.write_text(json.dumps(spec))
    asset = tmp_path/'failed.glb'
    with pytest.raises(rig.ContractError):
        rig.build(source, script, spec, tmp_path/'delivery.glb', failed=asset)
    inputs = [asset, source, contract]
    before = [f.read_bytes() for f in inputs]
    args = ['rig-repair', '--source', str(source), '--rig', str(asset), '--contract', str(contract), '--out']
    out = tmp_path/'one'
    code = cli.main(args+[str(out)])
    report = json.loads((out/'report.json').read_bytes())
    assert report['before']['issues'] and not report['after']['issues']
    assert code == int(bool(report['warnings']))
    assert report['changed_vertices'] > 0
    assert cli.main(args+[str(out)]) == 2
    assert cli.main(args+[str(tmp_path/'two')]) == code
    for name in ('report.json', 'candidate.glb'):
        assert (out/name).read_bytes() == (tmp_path/'two'/name).read_bytes()
    assert before == [f.read_bytes() for f in inputs]
    clean = tmp_path/'clean'
    repeat = trial.run(source, out/'candidate.glb', spec, clean)
    assert repeat['input_sha256'] == repeat['output_sha256']
    with pytest.raises(ValueError, match='unsupported issues'):
        trial.run(source, asset, {'fps': 4, 'clips': {'missing': {'seconds': 1}}}, tmp_path/'missing')
    assert not (tmp_path/'missing').exists()


def test_missing_optional_dependency_does_not_create_output(tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'scipy.spatial', None)
    out = tmp_path/'result'
    with pytest.raises(ValueError, match='repair extra'):
        trial.run(tmp_path/'source.glb', tmp_path/'asset.glb', {}, out)
    assert not out.exists()


def test_unresolved_floor_problem_is_flagged_and_retained_for_review(tmp_path):
    pytest.importorskip('scipy.spatial')
    source = write_glb(tmp_path/'source.glb', [('body', box((.4, .3, .2)), (.3, 0, 0))])
    script = tmp_path/'pose.py'
    script.write_text("""def skeleton(model):
    return [dict(name="root", head=(0,0,0), tail=(0,0,.1), parent=None)]
def weights(name, position, piece):
    return "root"
def pose(clip, t):
    return {"root": {"move": (0,0,-t)}}
""")
    spec = {'fps': 2, 'clips': {'sink': {'seconds': 1, 'ground_drop_mm_max': 5}}}
    contract = tmp_path/'spec.json'
    contract.write_text(json.dumps(spec))
    asset = tmp_path/'failed.glb'
    with pytest.raises(rig.ContractError):
        rig.build(source, script, spec, tmp_path/'delivery.glb', failed=asset)
    out = tmp_path/'review'
    assert cli.main(['rig-repair', '--source', str(source), '--rig', str(asset),
                     '--contract', str(contract), '--out', str(out)]) == 1
    report = json.loads((out/'report.json').read_bytes())
    assert report['after']['issues']
    assert 'contract failed' in report['warnings']
    assert report['floor']['sink']['quarter_mm'] > 5
    assert (out/'candidate.glb').exists()

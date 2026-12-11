"""The Godot addon on the packages built in-test: every scenario the reference runtime is held to, played by the real
Godot headless (engines/godot/harness/play_scenario.gd) and held by game-check to the same gates the reference's trace
gets. A copy of the addon with ground adaptation broken fails contact gap and penetration, so these tests can fail.
The Godot tests are skipped when Godot is not found ($MESH_JIG_GODOT, else godot on PATH); the files game-build
writes for Godot are tested without it."""
import json
import shutil

import numpy as np
import pytest

import gamekit as K
from mesh_jig import game_check, game_godot, game_runtime, game_scenario
from test_game import BIPED_GAITS, BIPED_LEGS, QUAD_LEGS, QUAD_RUN, QUAD_WALK, biped_contract, legged, quad_contract
from test_game_runtime import TERRAINS, arm, biped, package, turret  # noqa: F401  (fixtures)


@pytest.fixture(scope='module')
def godot():
    exe = game_godot.find_godot()
    if not exe:
        pytest.skip('Godot is not found: set MESH_JIG_GODOT')
    return exe


@pytest.fixture(scope='module')
def quad(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('godot-quad')
    glb = legged(tmp, QUAD_LEGS, {'walk': QUAD_WALK, 'run': QUAD_RUN}, (.5, .8, .25))
    return package(tmp, glb, quad_contract(glb))


def both(pkg, spec, tmp, name, harness=game_godot.HARNESS):
    """The scenario written to a file and played by Godot and by the reference; both traces checked."""
    path = tmp/f'{name}.scenario.json'
    path.write_text(json.dumps(spec, sort_keys=True))
    scenario, sha = game_scenario.load(path)
    out = game_godot.run(pkg, path, tmp/f'{name}.godot.json', harness=harness)
    trace = json.loads(out.read_text())
    assert trace['runtime']['name'] == game_godot.RUNTIME_NAME and trace['hashes']['scenario_sha256'] == sha
    godot_report = game_check.check(pkg, scenario, trace, sha)
    ref_trace = game_runtime.run(pkg, scenario, sha)
    reference = game_check.check(pkg, scenario, ref_trace, sha)
    assert set(godot_report['gates']) == set(reference['gates'])       # the same gates apply to both
    ours = np.array([f['joints'] for f in trace['frames']])[:, :, 12:15]
    theirs = np.array([f['joints'] for f in ref_trace['frames']])[:, :, 12:15]
    godot_report['follow_m'] = float(np.linalg.norm(ours-theirs, axis=2).max())   # the port, joint for joint
    return godot_report, reference, trace


def changing(runtime, duration=3.6):
    """Stand, jump on the spot, salute, then speed up to a walk and on toward a run; the root follows the speed."""
    walk, run = runtime['clips']['walk']['travel_speed_mps'], runtime['clips']['run']['travel_speed_mps']

    def speed(t):
        return float(np.interp(t, [0, 1.6, 2.1, 2.6, 3.1, 9], [0, 0, walk, walk, (walk+run)/2, (walk+run)/2]))
    ts = np.arange(0, duration+1e-9, .01)
    z = -np.concatenate([[0], np.cumsum([(speed(a)+speed(b))/2*(b-a) for a, b in zip(ts, ts[1:])])])
    keys = [[round(float(t), 6), 0.0, 0.0, float(zz), 0.0] for t, zz in zip(ts, z)][::5]
    keys[-1] = [duration, 0.0, 0.0, float(z[-1]), 0.0]
    events = [{'time': .3, 'type': 'trigger', 'name': 'jump'}, {'time': 1.2, 'type': 'play', 'name': 'salute'}]
    events += [{'time': round(float(t), 2), 'type': 'set_parameter', 'name': 'speed', 'value': round(speed(t), 6)}
               for t in np.arange(1.6, 3.15, .05)]
    spec = {'version': 1, 'terrain': K.field([-1, 0, 1], np.linspace(z[-1]-1.5, 1, 30), lambda x, z: 0.0), 'dt': [1/60],
            'duration': duration, 'root': keys, 'events': sorted(events, key=lambda e: e['time']), 'criteria': {}}
    return K.limits(spec, runtime)


def runtime_joints(runtime):
    return [j['name'] for j in runtime['skeleton']['joints']]


# --- the files game-build writes for Godot (no Godot needed) --------------------------------------------------------

def test_the_package_carries_the_scene_the_addon_and_the_clips(biped):
    pkg, runtime = biped
    scene = (pkg/'godot'/'character.tscn').read_text()
    # the fixture stands on its soles at model height 0 (rig.py's rest), so the model is not raised
    assert game_godot.rest_ground(pkg/'character.glb') == pytest.approx(0, abs=1e-6)
    assert scene == game_godot.scene_text(0.0) and 'Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0)' in scene
    assert 'path="../character.glb"' in scene and 'path="../character.runtime.json"' in scene
    assert 'path="res://addons/mesh_jig_character/mesh_jig_character.gd"' in scene
    for f in game_godot.addon_files():
        assert (pkg/'godot'/'addons'/'mesh_jig_character'/f.name).read_bytes() == f.read_bytes()
    assert 'path="character.clips.json"' in scene and 'clips_file = ExtResource' in scene
    # the clips go to Godot key for key: the biped is keyed at 60 Hz, which Godot's import would resample at 30
    assert game_godot.key_rate(pkg/'character.glb') == 60
    clips = json.loads((pkg/'godot'/'character.clips.json').read_text())
    walk = clips['clips']['walk']['thigh.L']['rotation']
    assert walk['interpolation'] == 'LINEAR' and len(walk['times']) == 61 and len(walk['values']) == 4*61
    assert set(clips['clips']) == set(runtime['clips']) and set(clips['clips']['walk']) <= set(runtime_joints(runtime))
    from mesh_jig import game_measure
    channel = next(c for c in game_measure.Body(pkg/'character.glb').clips['walk'].channels
                   if c[1] == 'rotation' and c[0] == game_measure.Body(pkg/'character.glb').node['thigh.L'])
    assert np.array(walk['values'], np.float32).tolist() == np.asarray(channel[3], np.float32).ravel().tolist()


def test_the_godot_files_are_the_same_bytes_every_time(biped, tmp_path):
    pkg, _ = biped
    copy = tmp_path/'copy'
    copy.mkdir()
    shutil.copyfile(pkg/'character.glb', copy/'character.glb')
    written = game_godot.write(copy)
    godot_files = {p.relative_to(pkg).as_posix() for p in (pkg/'godot').rglob('*') if p.is_file()}
    assert set(written) == godot_files
    for name in written:
        assert (copy/name).read_bytes() == (pkg/name).read_bytes(), name
    scene = game_godot.scene_text(1.1000004)
    assert scene == game_godot.scene_text(1.1) and '\r' not in scene and 'uid' not in scene
    assert 'transform = Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1.1, 0)' in scene


def test_a_key_rate_off_every_whole_rate_falls_back_to_120(biped, monkeypatch):
    pkg, _ = biped
    real = game_godot.glb.accessor
    monkeypatch.setattr(game_godot.glb, 'accessor', lambda doc, blob, i: real(doc, blob, i)*1.0001)
    assert game_godot.key_rate(pkg/'character.glb') == 120


def test_scenario_numbers_go_to_godot_as_their_exact_bits():
    """Godot's JSON parser reads 0.016666666666666666 one unit in the last place low; the harness is given the bits."""
    bits = game_godot.exact_numbers({'dt': [1/60], 'events': [{'time': 0, 'enabled': True, 'name': 'x'}]})
    assert bits['dt'] == ['111111111111913f'] and bits['events'][0] == {'time': '0000000000000000', 'enabled': True,
                                                                           'name': 'x'}


def test_godot_is_found_from_the_environment_first(monkeypatch):
    assert game_godot.find_godot({game_godot.GODOT_ENV: 'X:/my/godot.exe'}) == 'X:/my/godot.exe'
    monkeypatch.setattr(game_godot.shutil, 'which', lambda name: None)
    monkeypatch.delenv(game_godot.GODOT_ENV, raising=False)
    assert game_godot.find_godot() is None
    with pytest.raises(ValueError, match='MESH_JIG_GODOT'):
        game_godot.run('pkg', 'scenario.json', 'trace.json')


# --- Godot plays the scenarios ------------------------------------------------------------------------------------

@pytest.mark.godot
def test_flat_playback_matches_the_clip_with_the_ground_off(godot, biped, tmp_path):
    pkg, runtime = biped
    report, reference, _ = both(pkg, K.walk(runtime, ground=False), tmp_path, 'flat')
    assert report['passed'], report['issues']
    assert report['gates']['playback_mm']['value'] < .01                 # the reference: 0.0001 mm


@pytest.mark.godot
@pytest.mark.parametrize('kind', sorted(TERRAINS))
def test_ground_adaptation_holds_on_a_slope_a_step_and_a_raise(godot, biped, tmp_path, kind):
    pkg, runtime = biped
    report, reference, _ = both(pkg, K.walk(runtime, **TERRAINS[kind]), tmp_path, kind)
    assert reference['passed'] and report['passed'], report['issues']
    assert report['gates']['contact_gap_mm']['value'] <= 2.0 and report['gates']['penetration_mm']['value'] < .1
    if kind == 'raise':
        assert report['gates']['recovery_mm']['passed']


@pytest.mark.godot
def test_the_port_follows_the_reference_joint_for_joint(godot, biped, tmp_path):
    """Not a gate (runtimes are held to gates, not to each other), but the measure of the port: on the raise every
    joint stays within 0.01 mm of the reference. Single-precision dot products once put the shin 0.15 mm off."""
    pkg, runtime = biped
    report, _, _ = both(pkg, K.walk(runtime, **TERRAINS['raise']), tmp_path, 'follow')
    assert report['follow_m'] < 1e-5


@pytest.mark.godot
def test_variable_dt_and_a_slower_root_hold(godot, biped, tmp_path):
    pkg, runtime = biped
    report, _, _ = both(pkg, K.walk(runtime, dt=(1/30, 1/90, 1/45, 1/120, 1/60), **TERRAINS['slope']), tmp_path, 'dt')
    assert report['passed'], report['issues']
    report, _, _ = both(pkg, K.walk(runtime, root_speed=.5), tmp_path, 'slow')
    assert report['passed'] and report['gates']['slip_mps']['value'] < .02


@pytest.mark.godot
def test_a_parameter_change_a_trigger_and_a_oneshot_mid_run(godot, biped, tmp_path):
    pkg, runtime = biped
    report, reference, _ = both(pkg, changing(runtime), tmp_path, 'changing')
    assert reference['passed'] and report['passed'], report['issues']


@pytest.mark.godot
def test_four_legs_tilt_on_a_cross_slope(godot, quad, tmp_path):
    pkg, runtime = quad
    report, reference, _ = both(pkg, K.walk(runtime, height=lambda x, z: -.08*z+.1*x, duration=2.4), tmp_path, 'tilt')
    assert reference['passed'] and report['passed'], report['issues']


@pytest.mark.godot
def test_a_limb_target_is_reached_and_an_unreachable_one_clamped(godot, arm, tmp_path):
    pkg, runtime = arm
    ramp = lambda point: [{'time': .1+.05*k, 'type': 'set_limb_target', 'name': 'arm', 'point': point,
                           'weight': round(.05*(k+1), 2)} for k in range(20)]
    report, _, _ = both(pkg, K.limits(K.still(2.2, events=ramp([.1, .2, -.3])), runtime), tmp_path, 'reach')
    assert report['passed'], report['issues']
    assert report['gates']['limb_target_error_mm']['value'] < 1
    far = K.limits(K.still(2.2, events=ramp([0, .9, -1.5])), runtime, joint_speed_mps_max=20)
    report, _, trace = both(pkg, far, tmp_path, 'far')
    assert report['passed'] and report['gates']['stretch_mm']['value'] < .01
    tip = game_scenario.matrix(trace['frames'][-1]['joints'][trace['joints'].index('a5')])[:3, 3]
    assert tip == pytest.approx([0, .9, -.8], abs=.002)                   # straight at it


@pytest.mark.godot
def test_aim_limits_and_turn_rate(godot, turret, tmp_path):
    pkg, runtime = turret
    at = lambda yaw, pitch: (np.array([0, .3, 0])+3*game_scenario.aim_direction(yaw, pitch, [0, 0, -1])).tolist()
    events = [{'time': .2, 'type': 'set_aim', 'name': 'gun', 'point': at(60, 5)},
              {'time': 1.5, 'type': 'set_aim', 'name': 'gun', 'point': at(150, 30)}]
    report, _, trace = both(pkg, K.limits(K.still(3.0, events=events), runtime, settle_s=.9), tmp_path, 'aim')
    assert report['passed'], report['issues']
    axes = [game_scenario.matrix(f['joints'][trace['joints'].index('turret')])[:3, :3] @ [0, 0, -1] for f in trace['frames']]
    angles = np.array([game_scenario.aim_angles(a, [0, 0, -1]) for a in axes])
    at_time = lambda t: angles[int(np.argmin(np.abs(np.array([f['time'] for f in trace['frames']])-t)))]
    assert at_time(1.0) == pytest.approx([60, 5], abs=.01)
    assert angles[-1] == pytest.approx([90, 10], abs=.01)                  # clamped to the limits


@pytest.mark.godot
def test_a_broken_addon_fails_contact_gap_and_penetration(godot, biped, tmp_path):
    """The same addon with its ground query ignored (the reference's 'ignores terrain' defect), and the real addon
    with the ground turned off, both fail on a slope: the tests above can fail."""
    pkg, runtime = biped
    broken = tmp_path/'engine'
    shutil.copytree(game_godot.ENGINE, broken)
    source = broken/'addons'/'mesh_jig_character'/'mesh_jig_runtime.gd'
    text = source.read_text()
    good = 'func ground_height(ground: Callable, x: float, z: float) -> float:\n\treturn ground.call(x, z)["height"]'
    assert good in text
    source.write_text(text.replace(good, good.replace('ground.call(x, z)["height"]', '0.0')))
    report, _, _ = both(pkg, K.walk(runtime, **TERRAINS['slope']), tmp_path, 'broken',
                        harness=broken/'harness'/'play_scenario.gd')
    assert not report['gates']['contact_gap_mm']['passed'] and not report['gates']['penetration_mm']['passed']
    report, _, _ = both(pkg, K.walk(runtime, ground=False, **TERRAINS['slope']), tmp_path, 'off')
    assert not report['gates']['contact_gap_mm']['passed'] and not report['gates']['penetration_mm']['passed']


@pytest.mark.godot
def test_the_cli_runs_godot(godot, biped, tmp_path, monkeypatch):
    from mesh_jig import cli
    pkg, runtime = biped
    scenario = tmp_path/'s.json'
    scenario.write_text(json.dumps(K.walk(runtime, duration=.5, **TERRAINS['step'])))
    base = ['--package', str(pkg), '--scenario', str(scenario)]
    monkeypatch.setenv(game_godot.GODOT_ENV, godot)
    assert cli.main(['game-run', *base, '--runtime', 'godot', '--out', str(tmp_path/'t.json')]) == 0
    assert cli.main(['game-run', *base, '--runtime', 'godot', '--out', str(tmp_path/'t.json')]) == 2   # never overwritten
    assert cli.main(['game-check', *base, '--trace', str(tmp_path/'t.json')]) == 0


# --- the reference's newer scenarios (commit 871e2ba4): foot clearance, chain legs, ground toggles, aim then reach ---

FOLLOW_M = 1e-5        # every joint within 0.01 mm of the reference


@pytest.mark.godot
def test_a_toe_cap_is_kept_out_of_a_step(godot, tmp_path):
    glb = legged(tmp_path, BIPED_LEGS, BIPED_GAITS, (.4, .25, .3), toes=True)
    pkg, runtime = package(tmp_path, glb, biped_contract(glb))
    assert runtime['limbs'][0]['clearance']['points'] and runtime['ground']['lookahead_s'] > 0
    report, reference, _ = both(pkg, K.walk(runtime, **TERRAINS['step']), tmp_path, 'toes')
    for gate in ('penetration_mm', 'joint_speed_mps'):
        assert report['gates'][gate]['passed'] and reference['gates'][gate]['passed'], report['gates'][gate]
    assert report['follow_m'] < FOLLOW_M, report['follow_m']


@pytest.mark.godot
@pytest.mark.parametrize('kind', ['slope', 'step'])
def test_a_leg_may_be_a_chain_of_four_joints(godot, tmp_path, kind):
    glb = legged(tmp_path, BIPED_LEGS, BIPED_GAITS, (.4, .25, .3), hipj=True)
    spec = biped_contract(glb)
    for limb, (name, _, _) in zip(spec['limbs'], BIPED_LEGS):
        limb.update(joints=['hip.'+name, 'thigh.'+name, 'shin.'+name, 'foot.'+name], solver='chain', bend_degrees_max=130)
        del limb['pole'], limb['bend_degrees']
    pkg, runtime = package(tmp_path, glb, spec)
    report, reference, _ = both(pkg, K.walk(runtime, **TERRAINS[kind]), tmp_path, 'chain')
    assert reference['passed'] and report['passed'], report['issues']
    assert report['follow_m'] < FOLLOW_M, report['follow_m']


TOGGLE = [{'time': 1.1, 'type': 'set_ground_enabled', 'enabled': False},
          {'time': 1.8, 'type': 'set_ground_enabled', 'enabled': True}]


@pytest.mark.godot
def test_turning_the_ground_off_and_on_mid_walk_does_not_pop(godot, tmp_path):
    glb = legged(tmp_path, BIPED_LEGS, BIPED_GAITS, (.4, .25, .3), toej=True)
    pkg, runtime = package(tmp_path, glb, biped_contract(glb))
    spec = K.circle(runtime, .75, lambda x, z: -.1*z, events=TOGGLE)
    spec['criteria']['joint_speed_mps_max'] = 2.5          # the reference's test: steady 1.74 m/s, a snap reads 3.8
    report, reference, _ = both(pkg, spec, tmp_path, 'toggle')
    assert reference['gates']['joint_speed_mps']['passed'] and report['gates']['joint_speed_mps']['passed']
    assert report['follow_m'] < FOLLOW_M, report['follow_m']


@pytest.mark.godot
def test_turning_the_ground_off_and_on_with_tilt_does_not_pop(godot, tmp_path):
    glb = legged(tmp_path, QUAD_LEGS, {'walk': QUAD_WALK, 'run': QUAD_RUN}, (.5, .8, .25), toej=True)
    pkg, runtime = package(tmp_path, glb, quad_contract(glb))
    spec = K.walk(runtime, height=lambda x, z: -.08*z+.1*x, duration=2.4, events=TOGGLE)
    spec['criteria']['joint_speed_mps_max'] = 3.0          # the reference's test: steady 1.67 m/s, a reset reads 7
    report, reference, _ = both(pkg, spec, tmp_path, 'tilt-toggle')
    assert reference['gates']['joint_speed_mps']['passed'] and report['gates']['joint_speed_mps']['passed']
    assert report['follow_m'] < FOLLOW_M, report['follow_m']


@pytest.mark.godot
def test_an_aim_that_carries_a_limb_does_not_pull_it_off_its_target(godot, tmp_path):
    from glbkit import write_glb
    from mesh_jig import rig, terrain
    from test_game import part
    glb, spec = K.arm(tmp_path, part, rig, terrain, write_glb)
    spec['aims'] = [{'name': 'look', 'joints': ['body'], 'axis': [0, 1, 0], 'yaw_degrees': [-60, 60],
                     'pitch_degrees': [-20, 20], 'degrees_per_s': 90}]
    pkg, runtime = package(tmp_path, glb, spec)
    side = (np.array([0, 1, 0])+3*game_scenario.aim_direction(40, 0, [0, 0, -1])).tolist()
    events = [{'time': .2, 'type': 'set_aim', 'name': 'look', 'point': side}]
    events += [{'time': round(.1+.05*k, 6), 'type': 'set_limb_target', 'name': 'arm', 'point': [.1, .2, -.3],
                'weight': round(.05*(k+1), 2)} for k in range(20)]
    report, reference, _ = both(pkg, K.limits(K.still(2.2, events=sorted(events, key=lambda e: e['time'])), runtime),
                                tmp_path, 'aim-reach')
    assert reference['passed'] and report['passed'], report['issues']
    assert report['gates']['limb_target_error_mm']['value'] < 1 and report['gates']['aim_error_deg']['value'] < 1
    assert report['follow_m'] < FOLLOW_M, report['follow_m']


@pytest.mark.godot
def test_the_socket_helper_and_a_ground_query_nobody_else_holds(godot, biped):
    """engines/godot/tests/test_addon.gd: socket() follows its joint as posed, and a heightfield passed inline as the
    ground query stays alive (a Callable holds no reference to its object; the character keeps one)."""
    import subprocess
    pkg, _ = biped
    script = game_godot.ENGINE/'tests'/'test_addon.gd'
    done = subprocess.run([godot, '--headless', '--xr-mode', 'off', '--script', script.as_posix(), '--', pkg.as_posix(),
                           'crest'], cwd=script.parent, capture_output=True, text=True, timeout=300)
    out = done.stdout+done.stderr
    assert done.returncode == 0 and 'FAIL' not in out and 'SCRIPT ERROR' not in out, out[-3000:]


@pytest.mark.godot
def test_limb_target_pole_rotation_and_pull_body_matches_reference(godot, biped, tmp_path):
    """Godot addon matches the Python reference joint-for-joint on extended set_limb_target (rotation, pole, pull_body)."""
    import math
    pkg, runtime = biped
    quat_90y = [0.0, math.sin(math.pi/4), 0.0, math.cos(math.pi/4)]
    hip_rest = np.array([j['rest_position'] for j in runtime['skeleton']['joints'] if j['name'] == 'thigh.L'][0])
    reach = sum(next(l for l in runtime['limbs'] if l['name'] == 'leg.L')['segment_lengths_m'])
    target = (hip_rest+np.array([0.0, -(reach*0.75), -(reach*0.75)])).tolist()
    events = [{'time': 0.0, 'type': 'set_ground_enabled', 'enabled': False},
              {'time': 0.05, 'type': 'set_limb_target', 'name': 'leg.L', 'point': target, 'weight': 1.0,
               'rotation': quat_90y, 'pole': [-1.0, 0.0, 0.0], 'pull_body': True}]
    spec = K.limits(K.still(0.3, events=events), runtime, joint_speed_mps_max=40.0, settle_s=0.1)
    report, reference, _ = both(pkg, spec, tmp_path, 'parkour-ik')
    assert report['gates']['stretch_mm']['value'] < 0.01
    assert report['gates']['limb_target_error_mm']['value'] < 1.0
    assert reference['gates']['limb_target_error_mm']['value'] < 1.0
    assert report['follow_m'] < FOLLOW_M, report['follow_m']

import copy
import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest
from mesh_jig import controller_vm as vm, runtime_ik as runtime, cli
from test_scene import coast

ROOT=Path(__file__).resolve().parents[1]
SOURCE=(ROOT/'examples/runtime-ik/controller.py').read_text()
def recipe(name):
    p=ROOT/'examples/runtime-ik'/name; s=importlib.util.spec_from_file_location(p.stem,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


@pytest.fixture
def spec():
    s=recipe('make_contract.py').contract()
    for c in s['cases']: c['seconds']=2; c['events']=[e for e in c['events'] if e['at']<2]
    return s


@pytest.mark.parametrize('source',[
    'import os\ndef init(c): return {}\ndef step(s,o): return open("x")',
    'def init(c): return c.__class__\ndef step(s,o): return {}',
    'def init(c): return {}\ndef step(s,o): return __import__("os")',
    'def init(c): return {}\ndef step(s,o): return [x for x in range(4)]',
    'def init(c): return {}\ndef step(s,o): return eval("1")',
    'def init(c): return {}\ndef step(s,o): return globals()'])
def test_host_escape_capabilities_are_not_available(source):
    with pytest.raises(vm.Refused):
        c=vm.Controller(source); state=c.call('init',{}); c.call('step',state,{})


@pytest.mark.parametrize('body',[
    'while True:\n        pass',
    'return step(s,o)',
    'return 2**10000000',
    'return range(100000000)',
    "a={}\n    a['cycle']=a\n    return a",
    "a=[0]\n    for i in range(24):\n        a=[a,a]\n    return a",
    "return 'x'*100000000"])
def test_time_memory_and_recursion_abuse_are_bounded(body):
    c=vm.Controller('def init(c): return {}\ndef step(s,o):\n    '+body,fuel=1000)
    with pytest.raises(vm.Refused): c.call('step',{}, {})


def test_interpreter_receives_only_copied_json_data():
    c=vm.Controller("def init(c): return {}\ndef step(s,o):\n    o['value']=8\n    return o")
    observation={'value':1}; assert c.call('step',{},observation)=={'value':8}; assert observation=={'value':1}


def test_baseline_runs_and_repeats_after_runtime_changes(spec,tmp_path):
    p=tmp_path/'controller.py'; p.write_text(SOURCE)
    report=runtime.run(p,spec,tmp_path/'run')
    assert report['qualified'],[(c['name'],c['measurements']) for c in report['cases']]
    assert all(c['gates']['reproducibility'] for c in report['cases'])
    raised=report['cases'][1]
    assert 20<raised['measurements']['transient_penetration_mm']<100
    assert raised['measurements']['penetration_mm']==0
    assert 0<raised['measurements']['recovery_s']<.1
    assert raised['measurements']['segment_error_mm']<1e-8
    assert (tmp_path/'run/controller.py').read_text()==SOURCE
    with pytest.raises(ValueError,match='new'): runtime.run(p,spec,tmp_path/'run')


def test_counterfactual_cases_share_history_then_diverge_without_future_input(spec):
    a=runtime.execute(SOURCE,spec,spec['cases'][0],runtime.Ground(spec))
    b=runtime.execute(SOURCE,spec,spec['cases'][1],runtime.Ground(spec))
    before_a=[f for f in a['frames'] if f['time']<1.2-1e-9]; before_b=[f for f in b['frames'] if f['time']<1.2-1e-9]
    assert [f['observation'] for f in before_a]==[f['observation'] for f in before_b]
    assert [f['pose'] for f in before_a]==[f['pose'] for f in before_b]
    assert b['frames'][-1]['pose']['legs']['left']['ankle'][2]-a['frames'][-1]['pose']['legs']['left']['ankle'][2]==pytest.approx(.08)
    for f in b['frames']: assert 'events' not in f['observation'] and 'name' not in f['observation']


def test_exact_recorded_replay_passes_original_case_but_fails_changed_world(spec,monkeypatch):
    base=runtime.execute(SOURCE,spec,spec['cases'][0],runtime.Ground(spec))
    class Replay:
        def __init__(self,*a,**kw): self.index=0; self.used=1
        def call(self,name,*args):
            if name=='init': return {}
            p=copy.deepcopy(base['frames'][self.index]['pose']); self.index+=1
            return {'state':{},'pose':p}
    monkeypatch.setattr(runtime.controller_vm,'Controller',Replay)
    original=runtime.execute('replay fixture',spec,spec['cases'][0],runtime.Ground(spec))
    changed=runtime.execute('replay fixture',spec,spec['cases'][1],runtime.Ground(spec))
    assert original['qualified']
    assert not changed['qualified'] and not changed['gates']['target_error_mm'] and not changed['gates']['penetration_mm']
    assert changed['measurements']['recovery_s']>spec['limits']['recovery_s_max']


@pytest.mark.parametrize('name,gate',[('ignore_ground','penetration_mm'),('unreachable_root','reach_error_mm'),('wrong_bend','pole_error_deg'),('frozen_observation','route_error_mm')])
def test_deliberate_defects_fail_relevant_independent_gate(spec,name,gate):
    source=recipe('make_defects.py').variants(SOURCE)[name]
    r=runtime.execute(source,spec,spec['cases'][1],runtime.Ground(spec))
    assert not r['qualified'] and not r['gates'][gate],r


def test_cost_and_init_failure_are_evidence_not_a_hang(spec,tmp_path):
    p=tmp_path/'controller.py'; p.write_text('def init(c):\n    while True:\n        pass\ndef step(s,o): return {}')
    spec['fuel']=500
    r=runtime.run(p,spec,tmp_path/'failed')
    assert not r['qualified']
    assert all('operation budget' in c['error']['message'] and not c['gates']['execution'] for c in r['cases'])


def test_measured_pose_cannot_claim_good_contacts(spec):
    c=spec['cases'][0]; ground=runtime.Ground(spec); driver=runtime.Driver(c,spec,ground)
    obs,_=driver.observe(0,0); controller=vm.Controller(SOURCE); state=controller.call('init',spec['rig'])
    p=controller.call('step',state,obs)['pose']; p['legs']['left']['ankle'][2]-=.1
    values,supported,_=runtime.measure(p,obs,ground,spec,None,{})
    assert values['penetration_mm']>90 and values['segment_error_mm']>10 and not supported


def test_timestep_change_keeps_final_motion_close(spec):
    case=spec['cases'][0]; a=runtime.execute(SOURCE,spec,case,runtime.Ground(spec))
    other=copy.deepcopy(case); other['dt']=[1/40,1/80,1/60]
    b=runtime.execute(SOURCE,spec,other,runtime.Ground(spec))
    assert a['qualified'] and b['qualified']
    np.testing.assert_allclose(a['frames'][-1]['pose']['root'],b['frames'][-1]['pose']['root'],atol=.001)
    for n in ('left','right'): np.testing.assert_allclose(a['frames'][-1]['pose']['legs'][n]['ankle'],b['frames'][-1]['pose']['legs'][n]['ankle'],atol=.012)


def test_api_confines_attempts_copies_contract_and_has_budget(spec,tmp_path):
    session=runtime.Session(tmp_path,spec,max_attempts=1); spec['rig']['upper_m']=2
    assert session.brief()['rig']['upper_m']==.47 and 'cases' not in session.brief()
    with pytest.raises(ValueError,match='unsafe'): session.write('../outside',SOURCE)
    session.write('a01',SOURCE); assert session.evaluate('a01')['qualified']
    with pytest.raises(ValueError,match='immutable'): session.write('a01',SOURCE)
    with pytest.raises(ValueError,match='budget'): session.evaluate('a02')


def test_runtime_commands_parse():
    assert cli.parser().parse_args(['runtime-ik-info','--contract','runtime.json']).cmd=='runtime-ik-info'
    assert cli.parser().parse_args(['runtime-ik-run','--contract','runtime.json','--controller','controller.py','--out','out']).cmd=='runtime-ik-run'


def test_full_speed_turn_stop_resume_case_is_actually_executed():
    s=recipe('make_contract.py').contract(); c=s['cases'][1]
    r=runtime.execute(SOURCE,s,c,runtime.Ground(s)); assert r['qualified']
    stopped=[f for f in r['frames'] if 3.3<f['time']<3.6]
    np.testing.assert_allclose(stopped[0]['pose']['root'][:2],stopped[-1]['pose']['root'][:2],atol=1e-10)
    assert max(f['pose']['yaw'] for f in r['frames'])>.2
    assert r['frames'][-1]['pose']['root'][1]>stopped[-1]['pose']['root'][1]+.2


def test_temporal_jump_and_excessive_cost_have_separate_gates(spec):
    bad=SOURCE.replace("root=[target[0],target[1],state['root_z']]","root=[target[0]+0.1*sin(100*observation['time']),target[1],state['root_z']]")
    r=runtime.execute(bad,spec,spec['cases'][0],runtime.Ground(spec))
    assert not r['gates']['joint_speed_mps']
    spec['limits']['operations_max']=1000
    r=runtime.execute(SOURCE,spec,spec['cases'][0],runtime.Ground(spec))
    assert r['gates']['execution'] and not r['gates']['operations']


def test_documented_commands_and_committed_example_parse():
    import shlex
    from test_readme import commands
    for line in commands((ROOT/'docs/RUNTIME_IK.md').read_text()): cli.parser().parse_args(shlex.split(line)[1:])
    runtime.contract(json.loads((ROOT/'examples/runtime-ik/runtime.example.json').read_text()))


def test_foot_yaw_jump_is_visible_to_continuity_measure(spec):
    c=vm.Controller(SOURCE); ground=runtime.Ground(spec); driver=runtime.Driver(spec['cases'][0],spec,ground)
    o,_=driver.observe(0,0); first=c.call('step',c.call('init',spec['rig']),o)
    p=copy.deepcopy(first['pose']); p['legs']['left']['yaw']+=1.5
    o['dt']=1/60
    values,_,_=runtime.measure(p,o,ground,spec,first['pose'],{})
    assert values['foot_speed_mps']>10


def test_preview_is_bound_to_trace_and_slider_executes(spec,tmp_path):
    import re,shutil,subprocess
    from mesh_jig.runtime_ik_look import preview
    spec['cases']=spec['cases'][:1]; spec['cases'][0]['seconds']=.3
    script=tmp_path/'controller.py'; script.write_text(SOURCE); runtime.run(script,spec,tmp_path/'run')
    html=preview(tmp_path/'run/steady.json',spec,tmp_path/'preview')
    assert (tmp_path/'preview/runtime.gif').is_file() and (tmp_path/'preview/disturbance.png').is_file()
    changed=copy.deepcopy(spec); changed['rig']['upper_m']=.5
    with pytest.raises(ValueError,match='contract'): preview(tmp_path/'run/steady.json',changed,tmp_path/'wrong')
    if shutil.which('node'):
        js=re.search(r'<script>(.*)</script>',html.read_text(),re.S).group(1)
        runner=tmp_path/'check-preview.cjs'
        runner.write_text("const vm=require('vm');let callback;const elements={};const context={clearRect(){},beginPath(){},moveTo(){},lineTo(){},closePath(){},fill(){},stroke(){}};for(let key of ['#view','#frame','#time','#metrics','#play'])elements[key]={value:0,getContext:()=>context};const sandbox={document:{querySelector:k=>elements[k]},requestAnimationFrame:fn=>{callback=fn},performance:{now:()=>0}};vm.runInNewContext("+json.dumps(js)+",sandbox);elements['#frame'].value=elements['#frame'].max;elements['#frame'].oninput();if(elements['#time'].textContent!='0.300 s')throw Error('slider failed');elements['#play'].onclick();callback(100);if(!elements['#metrics'].textContent.includes('operations'))throw Error('metrics missing');")
        result=subprocess.run([shutil.which('node'),str(runner)],capture_output=True,text=True,timeout=15)
        assert result.returncode==0,result.stderr


def test_runtime_terrain_updates_recheck_water_and_never_create_support(spec,coast):
    from mesh_jig import terrain
    path,ss=coast; spec['scene']={'sha256':terrain.digest(path),'contract_sha256':terrain.spec_digest(ss)}
    ground=runtime.Ground(spec,path,ss)
    assert ground.hit([0,0])['walkable']
    ground.patches.append({'bounds':[[-4,-4],[4,4]],'delta_m':-.25,'walkable':True})
    assert not ground.hit([0,0])['walkable']
    ground.patches.append({'bounds':[[-4,-4],[4,4]],'delta_m':.25,'walkable':True})
    assert ground.hit([0,0])['walkable']
    assert ground.hit([3,0])=={'height':None,'walkable':False}


def test_failed_frame_keeps_submitted_output_and_actual_operation_cost(spec):
    source='def init(c): return {}\ndef step(s,o):\n    while True:\n        pass'
    r=runtime.execute(source,spec,spec['cases'][0],runtime.Ground(spec))
    assert r['measurements']['operations']==spec['fuel']+1
    assert not r['gates']['operations'] and r['error']['time']==0
    bad='def init(c): return {}\ndef step(s,o): return {\'state\':{},\'pose\':{\'wrong\':7}}'
    r=runtime.execute(bad,spec,spec['cases'][0],runtime.Ground(spec))
    assert r['error']['submitted_output']=={'wrong':7}


@pytest.mark.parametrize('scale',[.65,1.25])
def test_runtime_solve_uses_declared_dimensions_on_scaled_analytic_control(spec,scale):
    for key in spec['rig']:
        if key.endswith('_m'): spec['rig'][key]*=scale
    spec['gait']['stride_m']*=scale; spec['gait']['lift_m']*=scale
    case=spec['cases'][1]; case['speed']*=scale
    case['events'][0]['patch']['delta_m']*=scale
    report=runtime.execute(SOURCE,spec,case,runtime.Ground(spec))
    assert report['qualified'],report['measurements']
    assert report['measurements']['segment_error_mm']<1e-8

"""Known-answer terrain controls on exported GLBs, independent of the discovery robot."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from glbkit import box, write_glb
from mesh_jig import cli, glb, rig, skin, terrain, terrain_look


SCRIPT = '''import math
def skeleton(model):
    return [dict(name='root',head=(0,0,0),tail=(0,0,.1),parent=None),
            dict(name='left',head=(-.2,0,.05),tail=(-.2,0,.15),parent='root'),
            dict(name='right',head=(.2,0,.05),tail=(.2,0,.15),parent='root')]
def weights(name,position,piece):
    return 'root' if name=='body' else name
def foot(t,p):
    u=t+p; k=math.floor(u); f=u-k
    y=.4*(k+.3-p)
    if f<=.6: return y,0.
    v=(f-.6)/.4
    return y+.4*v,.2*math.sin(math.pi*v)**2
def pose(clip,t):
    out={'root':{'move':(0,.4*t,0)}}
    for name,p in [('left',0),('right',.5)]:
        y,z=foot(t,p)
        out[name]={'move':(0,y-.4*t,z)}
    return out
'''


def specification():
    return {'version':1, 'rig':{'fps':20,'rigid':True,'max_influences':1,
                              'clips':{'walk':{'seconds':2,'loop':False}}},
            'clip':'walk', 'terrain':{'x':[-1,1],'y':[-1,2],'heights':[[0,0],[0,0]]},
            'body':{'node':'body','box':[[-.3,-.3,.6],[.3,.3,1.]]},
            'contacts':{
                'L':{'region':{'node':'left','box':[[-.31,-.2,-.001],[-.09,.2,.001]]},
                     'stances':[[0,.6],[1,1.6]]},
                'R':{'region':{'node':'right','box':[[.09,-.2,-.001],[.31,.2,.001]]},
                     'stances':[[0,.1],[.5,1.1],[1.5,2]]}},
            'route':[[0,0,0],[2,0,.8]],'sampling':{'hz':40,'surface_divisions':2},
            'criteria':{'penetration_mm_max':1,'stance_gap_mm_max':5,'slip_mm_max':1,
                        'path_error_mm_max':5,'support_fraction_min':.99,'swing_clearance_mm_min':150}}


@pytest.fixture
def trial(tmp_path):
    source=write_glb(tmp_path/'source.glb',[
        ('body',box((.4,.3,.3)),(0,.8,0)),
        ('left',box((.2,.1,.24)),(-.2,.05,0)),
        ('right',box((.2,.1,.24)),(.2,.05,0))])
    script=tmp_path/'rig.py'; script.write_text(SCRIPT)
    out=tmp_path/'walk.glb'
    spec=specification()
    rig.build(source,script,spec['rig'],out)
    return source,script,out,spec


def test_good_walk_has_known_contact_progress_lift_and_deterministic_report(trial):
    source,_,out,spec=trial
    report=terrain.check(source,out,spec)
    assert not report['issues']
    assert report['eligible'] and report['score'] > .999
    assert report['measurements']['swing_clearance_mm']==pytest.approx(200,abs=.01)
    assert report['measurements']['support_fraction']==1
    assert report['measurements']['slip_mm'] < .001
    assert report['measurements']['path_error_mm'] < .001
    assert report['sample_count'] >= 81
    assert report['hashes']['measurement']==terrain.measurement_digest()
    assert json.dumps(report,sort_keys=True)==json.dumps(terrain.check(source,out,spec),sort_keys=True)


def test_height_uses_rendered_triangle_diagonal_and_finite_boundary():
    field={'x':[0,2], 'y':[0,2], 'heights':[[0,0],[0,2]]}
    np.testing.assert_allclose(terrain.height(field,[[1.5,.5],[.5,1.5],[1,1],[2,2]]),[.5,.5,1,2])
    assert np.isnan(terrain.height(field,[[-.01,1]])).all()
    mesh=terrain_look.mesh(field)
    # Every triangle's planar centroid has the same height as the measurement query.
    p=terrain_look.rig_look.to_blender(mesh.tris.mean(axis=1))
    np.testing.assert_allclose(terrain.height(field,p[:,:2]),p[:,2])


@pytest.mark.parametrize('edit,failed',[
    (lambda s: s.replace("out[name]={'move':(0,y-.4*t,z)}", "out[name]={'move':(0,0,z)}"),'slip_mm'),
    (lambda s: s.replace("(0,.4*t,0)","(0,.4*t,.1)"),'stance_gap_mm'),
    (lambda s: s.replace("(0,.4*t,0)","(0,.4*t,-.1)"),'penetration_mm'),
    (lambda s: s.replace("(0,.4*t,0)","(0,0,0)"),'path_error_mm'),
    (lambda s: s.replace('.2*math.sin(math.pi*v)**2','0.'),'swing_clearance_mm'),
])
def test_visible_defects_fail_and_cannot_receive_an_eligible_score(trial,edit,failed):
    source,script,out,spec=trial
    script.write_text(edit(SCRIPT)); rig.build(source,script,spec['rig'],out)
    result=terrain.check(source,out,spec)
    assert not result['gates'][failed]['passed']
    assert result['score'] is None and not result['eligible']
    assert result['diagnostic_score'] >= 0


def test_flat_walk_fails_raised_terrain_and_off_course_has_no_extrapolated_ground(trial):
    source,_,out,spec=trial
    spec['terrain']['heights']=[[.1,.1],[.1,.1]]
    report=terrain.check(source,out,spec)
    assert report['measurements']['penetration_mm']==pytest.approx(100,abs=.01)
    spec['terrain']['x']=[-.1,.1]
    report=terrain.check(source,out,spec)
    assert report['outside_samples'] > 0 and report['score'] is None
    assert 'outside' in report['issues'][0]


def test_surface_lattice_catches_ridge_between_foot_vertices(trial):
    source,_,out,spec=trial
    spec['terrain']={'x':[-1,-.3,-.2,-.1,.1,.2,.3,1], 'y':[-1,2],
                     'heights':[[0,0,.1,0,0,.1,0,0],[0,0,.1,0,0,.1,0,0]]}
    spec['sampling']['surface_divisions']=1
    corners=terrain.check(source,out,spec)
    assert corners['measurements']['penetration_mm'] < .01
    spec['sampling']['surface_divisions']=2
    sampled=terrain.check(source,out,spec)
    assert sampled['measurements']['penetration_mm']==pytest.approx(100,abs=.01)
    assert not sampled['gates']['penetration_mm']['passed']


def test_stance_rotation_cannot_hide_slip_in_a_stationary_centroid(trial):
    source,script,out,spec=trial
    script.write_text(SCRIPT.replace("out[name]={'move':(0,y-.4*t,z)}",
                                    "out[name]={'move':(0,y-.4*t,z),'rotate':[('Z',90*t)]}"))
    rig.build(source,script,spec['rig'],out)
    report=terrain.check(source,out,spec)
    assert report['measurements']['slip_mm'] > 100
    assert not report['gates']['slip_mm']['passed']


def test_between_keyframes_are_actually_measured(trial):
    source,script,out,spec=trial
    spec['rig']['fps']=1
    spec['sampling']['hz']=2
    spec['terrain']['heights']=[[.1,.1],[.1,.1]]
    script.write_text(SCRIPT[:SCRIPT.index('def pose')]+'''def pose(clip,t):
    return {'root':{'rotate':[('X',-60 if int(t)%2==0 else 60)]}}
''')
    script.write_text(script.read_text().replace("head=(0,0,0),tail=(0,0,.1)","head=(0,0,.5),tail=(0,0,.6)"))
    rig.build(source,script,spec['rig'],out)
    assert all(skin.posed(out,'walk',t).tris[...,1].min() > .1 for t in (0,1,2))
    report=terrain.check(source,out,spec)
    assert report['measurements']['penetration_mm'] > 99
    assert report['worst']['penetration_mm'] not in (0,1,2)


def test_world_translation_does_not_change_metrics(trial,tmp_path):
    source,script,out,spec=trial
    baseline=terrain.check(source,out,spec)
    doc,blob=glb.read_glb(source)
    for node in doc['nodes']:
        node['translation']=(np.array(node.get('translation',[0,0,0]))+[2,.3,-4]).tolist()
    moved=tmp_path/'moved.glb'; rig.write_glb(moved,doc,bytearray(blob))
    shift=np.array([2,4,.3])
    for region in [spec['body'],*[f['region'] for f in spec['contacts'].values()]]:
        region['box']=(np.asarray(region['box'])+shift).tolist()
    spec['terrain']['x']=(np.array(spec['terrain']['x'])+2).tolist()
    spec['terrain']['y']=(np.array(spec['terrain']['y'])+4).tolist()
    spec['terrain']['heights']=(np.array(spec['terrain']['heights'])+.3).tolist()
    spec['route']=(np.array(spec['route'])+[0,2,4]).tolist()
    rig.build(moved,script,spec['rig'],out)
    result=terrain.check(moved,out,spec)
    assert not result['issues']
    for key,value in baseline['measurements'].items():
        assert result['measurements'][key]==pytest.approx(value,abs=.001)


@pytest.mark.parametrize('mutate',[
    lambda s:s.update(version=2),
    lambda s:s.update(rig=None),
    lambda s:s.update(typo=1),
    lambda s:s['sampling'].update(hz=20),
    lambda s:s['sampling'].update(surface_divisions=0),
    lambda s:s['terrain'].update(x=[1,1]),
    lambda s:s['terrain'].update(heights=[[float('nan'),0],[0,0]]),
    lambda s:s['criteria'].update(penetration_mm_max=-1),
    lambda s:s['criteria'].update(support_fraction_min=1.1),
    lambda s:s['rig']['clips']['walk'].update(loop=True),
    lambda s:s.update(route=[[0,0,0],[2,0,0]]),
    lambda s:s['contacts']['L'].update(stances=[[0,.5],[.4,1]]),
    lambda s:s['contacts']['L'].update(stances=[[0,2]]),
])
def test_invalid_contracts_fail_early(mutate):
    spec=specification(); mutate(spec)
    with pytest.raises(ValueError): terrain.contract(spec)


def test_empty_or_overlapping_source_regions_are_refused(trial):
    source,_,out,spec=trial
    spec['contacts']['L']['region']['node']='missing'
    with pytest.raises(ValueError,match='selects no vertices'): terrain.check(source,out,spec)
    spec=specification()
    spec['contacts']['R']['region']=copy.deepcopy(spec['contacts']['L']['region'])
    with pytest.raises(ValueError,match='overlap'): terrain.check(source,out,spec)


def test_build_preserves_previous_delivery_and_source_on_failure(trial,tmp_path):
    source,script,_,spec=trial
    out=tmp_path/'delivery.glb'; failed=tmp_path/'failed.glb'
    good=terrain.build(source,script,spec,out)
    assert good['eligible'] and out.with_suffix('.terrain.json').exists()
    before=out.read_bytes(); original=source.read_bytes()
    script.write_text(SCRIPT.replace('(0,.4*t,0)','(0,.4*t,-.2)'))
    report=terrain.build(source,script,spec,out,failed=failed)
    assert report['issues'] and failed.is_file()
    assert out.read_bytes()==before and source.read_bytes()==original
    assert not list(tmp_path.glob('terrain-*'))
    with pytest.raises(ValueError,match='distinct'): terrain.build(source,script,spec,source)
    with pytest.raises(ValueError,match='distinct'): terrain.build(source,script,spec,out,failed=source)


def test_original_rig_gate_cannot_be_bypassed_by_terrain_build(trial,tmp_path):
    source,script,out,spec=trial
    before=out.read_bytes()
    spec['rig']['clips']['walk']['min_displacement_mm']=10000
    failed=tmp_path/'rig-refused.glb'
    result=terrain.build(source,script,spec,out,failed=failed)
    assert not result['eligible'] and result['score'] is None
    assert any('does not move enough' in issue for issue in result['issues'])
    assert result['rig']['issues'] and failed.is_file()
    assert out.read_bytes()==before
    assert result['hashes']['source']==terrain.digest(source)


def test_cli_and_preview_scene_preserve_animation_and_include_terrain(trial,tmp_path,capsys):
    source,script,out,spec=trial
    contract=tmp_path/'terrain.json'; contract.write_text(json.dumps(spec))
    args=['--source',str(source),'--contract',str(contract)]
    assert cli.main(['terrain-info',*args])==0
    assert 'ROUGH-TERRAIN TRIAL' in capsys.readouterr().out
    report=tmp_path/'report.json'
    assert cli.main(['terrain-check',*args,'--rig',str(out),'--report',str(report)])==0
    assert json.loads(report.read_text())['eligible']
    before=out.read_bytes()
    preview=tmp_path/'preview'
    sheet=terrain_look.preview(out,spec,preview,phases=3,size=128)
    assert sheet.is_file() and (preview/'scene.glb').is_file()
    original,_=glb.read_glb(out); scene,_=glb.read_glb(preview/'scene.glb')
    assert len(scene['meshes'])==len(original['meshes'])+1
    assert scene['animations']==original['animations']
    assert out.read_bytes()==before
    assert skin.posed(preview/'scene.glb','walk',.8).tris.shape[0] > skin.posed(out,'walk',.8).tris.shape[0]


def test_shipped_contract_and_documented_commands():
    import shlex
    from test_readme import commands
    root=Path(__file__).resolve().parents[1]
    terrain.contract(json.loads((root/'examples/terrain-walk/terrain.example.json').read_text()))
    for command in commands((root/'docs/TERRAIN.md').read_text()):
        cli.parser().parse_args(shlex.split(command)[1:])

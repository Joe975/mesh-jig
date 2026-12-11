"""Frozen scene semantics, full-frame diagnostics and safe authoring controls."""
import copy
import json
import numpy as np
import pytest
from PIL import Image
from glbkit import box,write_glb
from mesh_jig import scene,scene_walk,scene_walk_look,glb,rig,terrain,cli


def specification():
    return {'version':1,'reference':None,
        'render':{'size':[96,64],'samples':1,'camera':{'eye':[3,-5,2],'target':[0,0,0],'lens_mm':35},
                  'sun':{'direction':[0,0,-1],'energy':2,'angle_deg':5},'world_color':[.5,.6,.8],'world_strength':.5},
        'budget':{'max_triangles':1000,'max_materials':5},
        'roles':{'rock':{'patterns':['Rock*'],'kind':'solid','walkable':True,'min_nodes':1,'bounds':[[-5,-5,-1],[5,5,2]],'roughness':[0,1]},
                 'water':{'patterns':['Sea*'],'kind':'water','walkable':False,'min_nodes':1,'bounds':[[-5,-5,-1],[5,5,1]],'roughness':[0,1]}},
        'probes':[{'name':'start','xy':[0,0],'height':[.1,.3],'max_slope_deg':35,'dry_clearance_m':.05}],
        'criteria':{'appearance_min':None,'structure_min':1,'materials_min':1,'collision_min':1}}


@pytest.fixture
def coast(tmp_path):
    def outward(size):
        v,f=box(size); return v,f[:,::-1]
    path=write_glb(tmp_path/'scene.glb',[('Rock',outward((4,.4,4)),(0,0,0)),('Sea',outward((8,.1,8)),(0,-.05,0))])
    return path,specification()


def test_solid_water_gap_and_probe_scores(coast):
    path,spec=coast; surface=scene.Surface(path,spec)
    assert surface.support([0,0])['ok']
    assert surface.top([0,0])['height']==pytest.approx(.2)
    assert surface.top([0,0],'water')['height']==pytest.approx(0,abs=1e-8)
    assert not surface.support([3,0])['ok']  # visible sea has no solid
    assert surface.top([6,6]) is None
    report=scene.check(path,spec)
    assert report['scores']=={'appearance':None,'structure':1,'materials':1,'collision':1}
    assert report['gates']['appearance'] is None and not report['qualified']
    assert json.dumps(report,sort_keys=True)==json.dumps(scene.check(path,spec),sort_keys=True)


def test_submerged_and_nonwalkable_are_not_support(coast):
    path,spec=coast; surface=scene.Surface(path,spec)
    assert not surface.support([0,0],dry_clearance_m=.3)['ok']
    spec['roles']['rock']['walkable']=False
    assert not scene.Surface(path,spec).support([0,0])['ok']


def test_slope_uses_exported_triangles(coast):
    path,spec=coast; doc,blob=glb.read_glb(path)
    doc['nodes'][0]['rotation']=[0,0,np.sin(np.pi/8),np.cos(np.pi/8)]
    rig.write_glb(path,doc,bytearray(blob))
    assert not scene.Surface(path,spec).support([0,0],max_slope_deg=35)['ok']


def test_each_node_has_exactly_one_role(coast):
    path,spec=coast; spec['roles']['water']['patterns']=['*']
    with pytest.raises(ValueError,match='exactly one'): scene.Surface(path,spec)


def test_separate_structure_material_and_technical_failures(coast):
    path,spec=coast; spec['roles']['rock']['min_nodes']=2; spec['roles']['water']['roughness']=[.1,.2]
    spec['budget']['max_triangles']=1
    report=scene.check(path,spec)
    assert not report['gates']['structure'] and not report['gates']['materials']
    assert report['gates']['collision'] and not report['technical']['ok']


def test_reference_hash_and_no_foreground_recrop(coast,tmp_path):
    path,spec=coast
    a=Image.new('RGB',(96,64),'blue'); a.paste('green',(0,0,40,64))
    b=Image.new('RGB',(96,64),'blue'); b.paste('green',(56,0,96,64))
    assert scene.frame_score(a,a)['mean']==1
    assert scene.frame_score(a,b)['mean']<.9
    ref=tmp_path/'reference.png'; a.save(ref); out=tmp_path/'render.png'; b.save(out)
    spec['reference']={'path':'reference.png','sha256':terrain.digest(ref),'inspected':True,'notes':'test pixels'}
    spec['criteria']['appearance_min']=.99
    assert not scene.check(path,spec,reference_root=tmp_path,image=out)['gates']['appearance']
    b.save(ref)
    with pytest.raises(ValueError,match='hash changed'): scene.check(path,spec,reference_root=tmp_path,image=out)


@pytest.mark.parametrize('edit',[
    lambda s:s['roles']['water'].update(walkable=True),lambda s:s.update(version=True),
    lambda s:s['budget'].update(max_triangles=True),lambda s:s['render'].update(samples=0),
    lambda s:s['roles']['rock'].update(bounds=[[0,0,0],[0,1,1]]),lambda s:s.update(probes=[]),
    lambda s:s['criteria'].update(collision_min=float('nan'))])
def test_contract_rejects_ambiguous_or_nonfinite_controls(edit):
    spec=specification(); edit(spec)
    with pytest.raises(ValueError): scene.contract(spec)


def test_api_freezes_contract_confines_writes_and_caps_builds(tmp_path,monkeypatch):
    spec=specification(); session=scene.Session(tmp_path,spec,max_attempts=1); spec['budget']['max_triangles']=3
    assert '1000' in session.brief()
    with pytest.raises(ValueError,match='unsafe'): session.write('../escape','def build(): pass')
    with pytest.raises(ValueError,match='refused'): session.write('a','import os\ndef build(): pass')
    session.write('a','import bpy\ndef build(): pass')
    def fake(script,spec,out,**kwargs): out.mkdir(); return {'scores':{'collision':1}}
    monkeypatch.setattr(scene,'build',fake)
    assert session.evaluate('a')['scores']['collision']==1
    with pytest.raises(ValueError,match='immutable'): session.write('a','def build(): pass')
    with pytest.raises(ValueError,match='budget'): session.evaluate('b')


SCRIPT='''import math
def skeleton(model):
    return [dict(name='root',head=(0,0,0),tail=(0,0,.1),parent=None),
            dict(name='hip',head=(0,0,1),tail=(0,0,.55),parent='root'),
            dict(name='knee',head=(0,0,.55),tail=(0,0,.1),parent='hip'),
            dict(name='ankle',head=(0,0,.1),tail=(0,0,.2),parent='knee')]
def weights(name,position,piece): return 'ankle' if name=='foot' else 'root'
def pose(clip,t): return {'root':{'move':(0,.2*t,0)}}
'''


@pytest.fixture
def walker(coast,tmp_path):
    scene_path,ss=coast
    static=write_glb(tmp_path/'source.glb',[('body',box((.3,.3,.3)),(0,1.2,0)),('foot',box((.16,.2,.2)),(0,.1,0))])
    script=tmp_path/'rig.py'; script.write_text(SCRIPT)
    animated=tmp_path/'animated.glb'; rig.build(static,script,{'fps':12,'rigid':True,'clips':{'walk':{'seconds':2}}},animated)
    spec={'version':1,'scene_sha256':terrain.digest(scene_path),'scene_contract_sha256':terrain.spec_digest(ss),'animation_sha256':terrain.digest(animated),
        'clip':'walk','output_clip':'ik','fps':12,'eval_hz':24,'seconds':2,'root':'root','body':{'node':'body','box':[[-1,-1,1],[1,1,2]]},
        'chains':{'leg':{'hip':'hip','knee':'knee','ankle':'ankle','pole':[0,1,0],'sole_offset':[0,0,-.1],
                         'region':{'node':'foot','box':[[-1,-1,-.001],[1,1,.001]]},
                         'stances':[{'start':0,'end':.4,'xy':[0,0]},{'start':1,'end':2,'xy':[0,.3]}],
                         'lift_m':.1,'knee_deg':[20,179]}},
        'route':[[0,0,0],[2,0,.3]],'root_lowering_m':.1,'max_slope_deg':35,'dry_clearance_m':.05,'surface_divisions':1,
        'criteria':{**{k+'_max':5 for k in scene_walk.LIMITS},'stretch_mm_max':.1,'joint_violation_deg_max':.1,'support_fraction_min':.5}}
    # Single-legged fixture deliberately has unsupported swing; physical balance is not claimed.
    return scene_path,ss,animated,spec,tmp_path/'ik.glb'


@pytest.mark.parametrize('a,b', [([1,0,0],[0,1,0]),([0,1,0],[0,-1,0]),([1,1,1],[-1,0,1])])
def test_rotations_and_quaternions_include_antiparallel(a,b):
    r=scene_walk.rotation(a,b); np.testing.assert_allclose(r@scene_walk.unit(a),scene_walk.unit(b),atol=1e-8)
    np.testing.assert_allclose(glb.node_matrix({'rotation':scene_walk.quaternion(r).tolist()})[:3,:3],r,atol=1e-8)


def test_two_bone_lengths_and_unreachable_reporting():
    a=np.zeros(3); b,c,error=scene_walk.two_bone(a,[0,0,-1],.7,.7,[0,1,0])
    assert np.linalg.norm(b)==pytest.approx(.7) and np.linalg.norm(c-b)==pytest.approx(.7) and error==0
    _,c,error=scene_walk.two_bone(a,[0,0,-2],.7,.7,[0,1,0])
    assert error==pytest.approx(.6) and np.linalg.norm(c)<1.4


def test_baked_ik_preserves_input_and_independently_measures_export(walker):
    path,ss,source,spec,out=walker
    r=scene_walk.bake(path,ss,source,spec,out)
    assert r['qualified'],r['measurements']
    assert r['measurements']['contact_gap_mm']<.4 and r['measurements']['slip_mm']<.1
    assert r['measurements']['stretch_mm']<.001 and r['sample_count']>2*spec['fps']*spec['seconds']
    assert r==scene_walk.check(path,ss,source,out,spec)
    d,b=glb.read_glb(source); dd,bb=glb.read_glb(out)
    assert bb[:len(b)]==b and dd['animations'][0]==d['animations'][0]
    with pytest.raises(ValueError,match='new'): scene_walk.bake(path,ss,source,spec,out)


def test_joint_limits_and_reach_fail_separately(walker):
    path,ss,source,spec,out=walker; spec['chains']['leg']['knee_deg']=[170,179]
    r=scene_walk.bake(path,ss,source,spec,out)
    assert not r['gates']['joint_violation_deg'] and r['gates']['route_error_mm']
    spec['chains']['leg']['stances'][-1]['xy']=[0,1.5]
    r=scene_walk.bake(path,ss,source,spec,out.with_name('reach.glb'))
    assert not r['gates']['reach_error_mm'] and not r['gates']['ik_error_mm']


def test_water_foothold_and_changed_source_refused(walker):
    path,ss,source,spec,out=walker; spec['chains']['leg']['stances'][-1]['xy']=[3,0]
    with pytest.raises(ValueError,match='foothold'): scene_walk.bake(path,ss,source,spec,out)
    spec['animation_sha256']='0'*64
    with pytest.raises(ValueError,match='hash changed'): scene_walk.bake(path,ss,source,spec,out)


def test_combined_playback_preserves_animation_and_scene_coordinates(walker):
    path,ss,source,spec,out=walker; scene_walk.bake(path,ss,source,spec,out)
    combined=out.with_name('combined.glb'); scene_walk_look.combine_glb(out,path,combined)
    d,b=glb.read_glb(out); dd,bb=glb.read_glb(combined)
    assert dd['animations']==d['animations'] and dd['skins']==d['skins']
    mesh=scene_walk_look.skin.posed(combined,'ik',.5)
    assert len(mesh.tris)>len(scene_walk_look.skin.posed(out,'ik',.5).tris)
    assert len([n for n in dd['nodes'] if n.get('name')=='Sea'])==1


def test_cli_commands_registered():
    assert cli.parser().parse_args(['scene-info','--contract','scene.json']).cmd=='scene-info'
    assert cli.parser().parse_args(['scene-walk-build','--contract','walk.json','--scene-contract','scene.json','--scene','s.glb','--source','a.glb','--out','o.glb']).cmd=='scene-walk-build'


def test_attributed_visual_review_is_distinct_from_diagnostics(coast,tmp_path):
    path,spec=coast; image=tmp_path/'frame.png'; Image.new('RGB',(96,64)).save(image)
    ratings={'reviewer':'author','dimensions':{k:{'score':2,'evidence':'Observed stylized blockout.'} for k in scene.VISUAL_DIMENSIONS}}
    r=scene.visual_review(path,spec,image,ratings)
    assert r['kind']=='subjective visual review' and r['hashes']['render']==terrain.digest(image)
    ratings['dimensions']['composition']['score']=True
    with pytest.raises(ValueError): scene.visual_review(path,spec,image,ratings)


def test_scene_documentation_commands_and_example_contracts_parse():
    import shlex
    from pathlib import Path
    from test_readme import commands
    root=Path(__file__).resolve().parents[1]
    for line in commands((root/'docs/SCENE.md').read_text()): cli.parser().parse_args(shlex.split(line)[1:])
    scene.load(root/'examples/coastal-scene/scene.example.json')
    scene_walk.contract(json.loads((root/'examples/coastal-scene/walk.example.json').read_text()))


@pytest.mark.parametrize('axis,offset,gate',[(1,-.05,'penetration_mm'),(1,.10,'contact_gap_mm'),(0,.10,'route_error_mm')])
def test_exported_pose_defects_fail_independent_measurements(walker,axis,offset,gate):
    path,ss,source,spec,out=walker; scene_walk.bake(path,ss,source,spec,out)
    d,b=glb.read_glb(out); b=bytearray(b)
    root=next(i for i,n in enumerate(d['nodes']) if n.get('name')=='root')
    animation=d['animations'][-1]
    channel=next(c for c in animation['channels'] if c['target']=={'node':root,'path':'translation'})
    accessor=animation['samplers'][channel['sampler']]['output']
    values=glb.accessor(d,b,accessor).astype(np.float32); values[:,axis]+=offset
    a=d['accessors'][accessor]; view=d['bufferViews'][a['bufferView']]; start=view.get('byteOffset',0)+a.get('byteOffset',0)
    b[start:start+values.nbytes]=values.tobytes(); rig.write_glb(out,d,b)
    report=scene_walk.check(path,ss,source,out,spec)
    assert not report['gates'][gate] and not report['qualified']


def test_inward_winding_does_not_hide_the_highest_surface(coast):
    path,spec=coast; d,b=glb.read_glb(path); b=bytearray(b)
    a=d['meshes'][0]['primitives'][0]['indices']; values=glb.accessor(d,b,a).astype(glb.COMPONENT[d['accessors'][a]['componentType']]).reshape(-1,3)[:,::-1].copy()
    view=d['bufferViews'][d['accessors'][a]['bufferView']]; start=view.get('byteOffset',0)
    b[start:start+values.nbytes]=values.tobytes(); rig.write_glb(path,d,b)
    surface=scene.Surface(path,spec)
    assert surface.top([0,0])['height']==pytest.approx(.2)
    assert not surface.support([0,0])['ok']


def test_sliding_stance_is_measured_even_with_preserved_source(walker):
    path,ss,source,spec,out=walker; scene_walk.bake(path,ss,source,spec,out)
    d,b=glb.read_glb(out); b=bytearray(b); animation=d['animations'][-1]
    ankle=next(i for i,n in enumerate(d['nodes']) if n.get('name')=='ankle')
    channel=next(c for c in animation['channels'] if c['target']=={'node':ankle,'path':'translation'})
    sampler=animation['samplers'][channel['sampler']]; times=glb.accessor(d,b,sampler['input']).ravel()
    values=glb.accessor(d,b,sampler['output']).astype(np.float32); values[:,0]+=.1*times
    a=d['accessors'][sampler['output']]; view=d['bufferViews'][a['bufferView']]; start=view.get('byteOffset',0)+a.get('byteOffset',0)
    b[start:start+values.nbytes]=values.tobytes(); rig.write_glb(out,d,b)
    report=scene_walk.check(path,ss,source,out,spec)
    assert not report['gates']['slip_mm'] and report['measurements']['slip_mm']>90


@pytest.mark.blender
def test_real_blender_scene_runs_through_existing_gate(blender,tmp_path):
    script=tmp_path/'scene.py'
    script.write_text('''import bpy
def build():
    for name,scale,z in [('Rock',(2,2,.2),0),('Sea',(4,4,.05),-.05)]:
        bpy.ops.mesh.primitive_cube_add(size=2,location=(0,0,z))
        obj=bpy.context.object; obj.name=name; obj.scale=scale
''')
    report=scene.build(script,specification(),tmp_path/'out',blender=blender)
    assert report['technical']['ok'] and report['gates']['collision'] and report['gates']['structure']
    assert (tmp_path/'out/scene.png').is_file() and (tmp_path/'out/scene.blend').is_file()
    assert report['render_provenance']['blender']

"""Reference-led Blender scenes with explicit solid/water/decor semantics.

Appearance is full-frame comparison; no foreground recropping. Collision queries
use the exported triangles' vertical upper envelope, not a visual water plane.
"""
from __future__ import annotations
import fnmatch
import hashlib
import json
import math
import subprocess
import copy
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from PIL import __version__ as pillow_version

from . import build as model_build, glb, rig, script_check, terrain

VISUAL_DIMENSIONS=('composition','landforms_and_scale','water_and_foam','surface_materials','vegetation_and_distance')


def load(path):
    path=Path(path)
    spec=json.loads(path.read_text(encoding='utf-8'))
    contract(spec)
    return spec


def contract(spec):
    try:
        if set(spec)!={'version','reference','render','budget','roles','probes','criteria'} or type(spec['version']) is not int or spec['version']!=1:
            raise ValueError('scene v1 requires version, reference, render, budget, roles, probes and criteria')
        r=spec['render']
        if set(r)!={'size','samples','camera','sun','world_color','world_strength'}:
            raise ValueError('incomplete scene render contract')
        if len(r['size'])!=2 or any(isinstance(x,bool) or not isinstance(x,int) or not 64<=x<=2048 for x in r['size']):
            raise ValueError('render size must be two integers 64..2048')
        if isinstance(r['samples'],bool) or not isinstance(r['samples'],int) or not 1<=r['samples']<=256:
            raise ValueError('samples must be 1..256')
        eye,target=rig.vector(r['camera']['eye']),rig.vector(r['camera']['target'])
        if np.linalg.norm(eye-target)<1e-6: raise ValueError('camera eye equals target')
        terrain.finite(r['camera']['lens_mm'],'lens',positive=True)
        if np.linalg.norm(rig.vector(r['sun']['direction']))<1e-6: raise ValueError('zero sun direction')
        for key in ('energy','angle_deg'): terrain.finite(r['sun'][key],key,positive=True)
        if ((rig.vector(r['world_color'])<0)|(rig.vector(r['world_color'])>1)).any(): raise ValueError('world color outside 0..1')
        terrain.finite(r['world_strength'],'world strength',positive=True)
        for key in ('max_triangles','max_materials'):
            if type(spec['budget'][key]) is not int or spec['budget'][key]<=0: raise ValueError('positive integer budgets required')
        if not spec['roles']: raise ValueError('scene needs semantic roles')
        for name,role in spec['roles'].items():
            if set(role)!={'patterns','kind','walkable','min_nodes','bounds','roughness'}: raise ValueError(f'{name}: unknown/missing role field')
            if role['kind'] not in ('solid','water','decor') or not isinstance(role['walkable'],bool): raise ValueError('invalid role kind/walkable')
            if role['walkable'] and role['kind']!='solid': raise ValueError('only solid roles can be walkable')
            if not isinstance(role['patterns'],list) or not role['patterns'] or not all(isinstance(p,str) and p for p in role['patterns']): raise ValueError('role patterns required')
            if type(role['min_nodes']) is not int or role['min_nodes']<1: raise ValueError('min_nodes must be positive')
            box=np.asarray(role['bounds'],float)
            if box.shape!=(2,3) or not np.isfinite(box).all() or (box[1]<=box[0]).any(): raise ValueError('role bounds need lo < hi')
            low,high=role['roughness']
            if not 0<=low<=high<=1: raise ValueError('roughness range must lie in 0..1')
        for p in spec['probes']:
            if set(p)!={'name','xy','height','max_slope_deg','dry_clearance_m'}: raise ValueError('invalid support probe fields')
            if len(p['xy'])!=2 or not np.isfinite(p['xy']).all(): raise ValueError('finite probe xy required')
            if len(p['height'])!=2 or not np.isfinite(p['height']).all() or p['height'][0]>p['height'][1]: raise ValueError('ordered height range required')
            if not 0<p['max_slope_deg']<90 or not 0<=p['dry_clearance_m']<100: raise ValueError('invalid support limits')
        if not spec['probes']: raise ValueError('scene needs collision-readiness probes')
        if set(spec['criteria'])!={'appearance_min','structure_min','materials_min','collision_min'}: raise ValueError('unknown/missing scene criterion')
        for key,value in spec['criteria'].items():
            if key=='appearance_min' and value is None: continue
            if not 0<=terrain.finite(value,key)<=1: raise ValueError('scene score limits must be 0..1')
        ref=spec['reference']
        if ref is not None:
            if set(ref)!={'path','sha256','inspected','notes'} or ref['inspected'] is not True:
                raise ValueError('reference requires actual pixel inspection and frozen hash')
            if not isinstance(ref['path'],str) or not re.fullmatch('[0-9a-f]{64}',ref['sha256']): raise ValueError('invalid reference identity')
    except (TypeError,KeyError,IndexError) as e:
        raise ValueError(f'invalid scene contract: {e}') from e


class Surface:
    def __init__(self,path,spec):
        contract(spec)
        self.path,self.spec=Path(path),spec
        self.doc,self.blob=glb.read_glb(path)
        if self.doc.get('animations') or self.doc.get('skins'): raise ValueError('scene must be static')
        _,data=rig.model_data(self.doc,self.blob)
        self.nodes=[]; triangles=[]; roles=[]; self.issues=[]
        for ni,name,prims,_,_ in data:
            matches=[k for k,v in spec['roles'].items() if any(fnmatch.fnmatchcase(name,p) for p in v['patterns'])]
            if len(matches)!=1: raise ValueError(f'{name}: must match exactly one semantic role, got {matches}')
            role=matches[0]; points=[]; materials=[]; count=0
            for primitive,pts in prims:
                ids=glb.accessor(self.doc,self.blob,primitive['indices']).astype(int).ravel() if 'indices' in primitive else np.arange(len(pts))
                tri=pts[ids.reshape(-1,3)]; triangles.extend(tri); roles.extend([role]*len(tri)); points.extend(pts)
                materials.append(primitive.get('material')); count+=len(tri)
            points=np.asarray(points)
            self.nodes.append({'name':name,'role':role,'lo':points.min(axis=0).tolist(),'hi':points.max(axis=0).tolist(),
                               'triangles':count,'materials':materials})
        self.tri=np.asarray(triangles,float); self.roles=np.asarray(roles)
        n=np.cross(self.tri[:,1]-self.tri[:,0],self.tri[:,2]-self.tri[:,0])
        lengths=np.linalg.norm(n,axis=1)
        self.normals=np.divide(n,lengths[:,None],out=np.zeros_like(n),where=lengths[:,None]>1e-12)
        self.degenerate=int((lengths<1e-10).sum())
        self.kinds=np.array([spec['roles'][r]['kind'] for r in self.roles])
        self.walkable=np.array([spec['roles'][r]['walkable'] for r in self.roles])
        self.grid={}; self.broad=[]
        for i,t in enumerate(self.tri):
            if self.kinds[i]=='decor': continue
            lo=np.floor(t[:,:2].min(axis=0)/2).astype(int); hi=np.floor(t[:,:2].max(axis=0)/2).astype(int)
            if np.prod(hi-lo+1)>4096:
                self.broad.append(i); continue
            for x in range(lo[0],hi[0]+1):
                for y in range(lo[1],hi[1]+1): self.grid.setdefault((x,y),[]).append(i)

    def top(self,xy,kind='solid'):
        """Highest triangle hit. Downward winding cannot hide an upper obstruction."""
        x,y=np.asarray(xy,float)
        ids=np.array(self.grid.get(tuple(np.floor(np.array([x,y])/2).astype(int)),[])+self.broad,int)
        if not len(ids): return None
        t=self.tri[ids]
        a,b,c=t[:,0],t[:,1],t[:,2]
        d=(b[:,1]-c[:,1])*(a[:,0]-c[:,0])+(c[:,0]-b[:,0])*(a[:,1]-c[:,1])
        valid=(self.kinds[ids]==kind)&(np.abs(d)>1e-12)
        u=np.divide((b[:,1]-c[:,1])*(x-c[:,0])+(c[:,0]-b[:,0])*(y-c[:,1]),d,out=np.full(len(t),-10.),where=valid)
        v=np.divide((c[:,1]-a[:,1])*(x-c[:,0])+(a[:,0]-c[:,0])*(y-c[:,1]),d,out=np.full(len(t),-10.),where=valid)
        valid &= (u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)
        if not valid.any(): return None
        heights=u*a[:,2]+v*b[:,2]+(1-u-v)*c[:,2]
        k=int(np.argmax(np.where(valid,heights,-np.inf))); i=int(ids[k])
        return {'height':float(heights[k]),'normal':self.normals[i].tolist(),'role':str(self.roles[i]),
                'walkable':bool(self.walkable[i]),'triangle':i}

    def support(self,xy,max_slope_deg=40,dry_clearance_m=.02):
        solid,water=self.top(xy),self.top(xy,'water')
        reasons=[]
        if solid is None: return {'ok':False,'reasons':['no solid support'],'solid':None,'water':water}
        if not solid['walkable']: reasons.append('solid role is not walkable')
        if solid['normal'][2]<math.cos(math.radians(max_slope_deg)): reasons.append('support too steep')
        if water is not None and solid['height']<water['height']+dry_clearance_m: reasons.append('support is submerged or too close to water')
        return {'ok':not reasons,'reasons':reasons,'solid':solid,'water':water}


def frame_score(reference,candidate):
    """Fixed full-frame diagnostic, never foreground-normalized silhouette IoU."""
    if reference.size!=candidate.size: candidate=candidate.resize(reference.size,Image.Resampling.LANCZOS)
    a=reference.convert('RGB').resize((96,64),Image.Resampling.BOX)
    b=candidate.convert('RGB').resize((96,64),Image.Resampling.BOX)
    color=1-float(np.abs(np.asarray(a,float)-np.asarray(b,float)).mean()/255)
    ea=np.asarray(a.convert('L').filter(ImageFilter.FIND_EDGES),float)[1:-1,1:-1]
    eb=np.asarray(b.convert('L').filter(ImageFilter.FIND_EDGES),float)[1:-1,1:-1]
    edges=1-float(np.abs(ea-eb).mean()/255)
    return {'color':color,'edges':edges,'mean':(color+edges)/2}


def check(path,spec,*,reference_root=None,image=None):
    surface=Surface(path,spec)
    technical=[]
    if len(surface.tri)>spec['budget']['max_triangles']: technical.append('triangle budget exceeded')
    if len(surface.doc.get('materials',[]))>spec['budget']['max_materials']: technical.append('material budget exceeded')
    if surface.degenerate: technical.append(f'{surface.degenerate} degenerate triangles')
    structure=[]; materials=[]
    for name,role in spec['roles'].items():
        nodes=[n for n in surface.nodes if n['role']==name]
        in_bounds=all(np.all(np.array(n['lo'])>=np.array(role['bounds'][0])-.001) and
                      np.all(np.array(n['hi'])<=np.array(role['bounds'][1])+.001) for n in nodes)
        structure.append({'role':name,'count':len(nodes),'count_ok':len(nodes)>=role['min_nodes'],'bounds_ok':in_bounds})
        for node in nodes:
            for index in node['materials']:
                material=surface.doc.get('materials',[])[index] if index is not None else {}
                value=material.get('pbrMetallicRoughness',{}).get('roughnessFactor',1.)
                materials.append({'node':node['name'],'roughness':value,'ok':role['roughness'][0]<=value<=role['roughness'][1]})
    probes=[]
    for p in spec['probes']:
        q=surface.support(p['xy'],p['max_slope_deg'],p['dry_clearance_m'])
        if q['solid'] is not None and not p['height'][0]<=q['solid']['height']<=p['height'][1]:
            q['ok']=False; q['reasons'].append('height outside declared range')
        probes.append({'name':p['name'],**q})
    scores={'structure':float(np.mean([n['count_ok'] and n['bounds_ok'] for n in structure])),
            'materials':float(np.mean([m['ok'] for m in materials])) if materials else 0.,
            'collision':float(np.mean([p['ok'] for p in probes])),'appearance':None}
    appearance=None; reference_status='not supplied'; hashes={'scene':terrain.digest(path),'contract':terrain.spec_digest(spec),
        'measurement':measurement_digest()}
    if spec['reference'] is not None:
        ref=Path(spec['reference']['path'])
        if not ref.is_absolute(): ref=Path(reference_root or '.')/ref
        if not ref.is_file(): raise ValueError('frozen reference is unavailable')
        if terrain.digest(ref)!=spec['reference']['sha256']: raise ValueError('frozen reference hash changed')
        hashes['reference']=terrain.digest(ref)
        reference_status='verified, render unavailable'
        if image is not None:
            appearance=frame_score(Image.open(ref),Image.open(image))
            scores['appearance']=appearance['mean']; reference_status='measured'
            hashes['render']=terrain.digest(image)
    gates={}
    for name,value in scores.items():
        limit=spec['criteria'][name+'_min']
        gates[name]=None if value is None or limit is None else bool(value>=limit)
    return {'version':1,'technical':{'ok':not technical,'issues':technical,'triangles':len(surface.tri)},
            'scores':scores,'gates':gates,'appearance':appearance,'reference_status':reference_status,
            'structure':structure,'materials':materials,'probes':probes,'nodes':surface.nodes,'hashes':hashes,
            'qualified':not technical and all(v is True for v in gates.values()),
            'visual_review_status':'unreviewed; diagnostic qualification does not imply visual acceptance',
            'limits':['full-frame diagnostics are not calibrated perceptual quality',
                      'collision readiness is a finite set of vertical upper-envelope probes',
                      'GLB cannot preserve every procedural Blender shader']}


def build(script,spec,out,*,reference_root=None,blender=None):
    contract(spec); script,out=Path(script),Path(out)
    if out.exists() and any(out.iterdir()): raise ValueError('scene attempt output must be new or empty')
    refused=script_check.check_script(script.read_text(encoding='utf-8'))
    if refused: raise ValueError('scene script refused: '+'; '.join(refused))
    exe=blender or model_build.find_blender()
    if not exe: raise ValueError('Blender not found')
    out.mkdir(parents=True,exist_ok=True)
    (out/'scene.py').write_text(script.read_text(encoding='utf-8'),encoding='utf-8')
    (out/'contract.json').write_text(json.dumps(spec,indent=2,allow_nan=False),encoding='utf-8')
    (out/'render.json').write_text(json.dumps(spec['render']),encoding='utf-8')
    command=[exe,'--background','--factory-startup','--python',str(model_build.RUNNER),'--',
             '--script',str(script.resolve()),'--out',str((out/'scene.glb').resolve()),
             '--blend',str((out/'scene.blend').resolve()),'--scene-render',str((out/'render.json').resolve()),
             '--scene-image',str((out/'scene.png').resolve())]
    try:
        result=subprocess.run(command,capture_output=True,text=True,timeout=600)
    except subprocess.TimeoutExpired as error:
        partial=(error.stdout or b'')+(error.stderr or b'') if isinstance(error.stdout or error.stderr,bytes) else (error.stdout or '')+(error.stderr or '')
        (out/'blender.log').write_text(partial.decode('utf-8',errors='replace') if isinstance(partial,bytes) else partial,encoding='utf-8')
        (out/'build-error.txt').write_text('Blender exceeded 600 seconds',encoding='utf-8')
        raise ValueError('scene Blender build timed out; failed attempt retained') from error
    (out/'blender.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    if model_build.OK_MARK not in result.stdout: raise ValueError('Blender scene build failed; inspect blender.log')
    report=check(out/'scene.glb',spec,reference_root=reference_root,image=out/'scene.png')
    report.update(contract=spec,script_sha256=terrain.digest(script),blend_sha256=terrain.digest(out/'scene.blend'))
    report['render_provenance']={'runner':terrain.digest(model_build.RUNNER),
        'snapshot':terrain.digest(Path(__file__).with_name('scene_render.py')),
        'blender':[line for line in result.stdout.splitlines() if line.startswith('Blender ')]}
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    return report


def info(spec):
    contract(spec)
    return ('SCENE CONSTRUCTION: author build() in scene.py using the existing Blender script rules.\n'
            'Use named meshes matching the frozen roles; solids, water and decor are distinct.\n'
            'The trusted runner controls camera, light and Cycles CPU render. Materials and procedural shaders may be authored.\n'
            'Do not import the reference or change the camera/contract. Inspect the complete rendered scene, not isolated crops.\n'
            'Scores remain separate: appearance, structure, material parameters, collision readiness, technical validity.\n'
            +json.dumps(spec,indent=2))


def measurement_digest():
    h=hashlib.sha256()
    for module in (glb,rig,terrain): h.update(Path(module.__file__).read_bytes())
    h.update(Path(__file__).read_bytes()); h.update(np.__version__.encode()); h.update(pillow_version.encode())
    return h.hexdigest()


def visual_review(path,spec,image,ratings):
    """Record an explicitly attributed visual judgement, never infer one from MAE.

    Fixed 0..4 rubric: absent, recognizable with severe errors, major errors,
    minor errors, close agreement. Physical realism remains a reviewer judgement.
    """
    contract(spec)
    if set(ratings)!={'reviewer','dimensions'} or not isinstance(ratings['reviewer'],str) or not ratings['reviewer'].strip(): raise ValueError('attributed reviewer required')
    if set(ratings['dimensions'])!=set(VISUAL_DIMENSIONS): raise ValueError('all visual dimensions required')
    for value in ratings['dimensions'].values():
        if set(value)!={'score','evidence'} or type(value['score']) is not int or not 0<=value['score']<=4 or not isinstance(value['evidence'],str) or not value['evidence'].strip(): raise ValueError('visual ratings require 0..4 and concrete evidence')
    return {'version':1,'kind':'subjective visual review','ratings':copy.deepcopy(ratings),
            'hashes':{'scene':terrain.digest(path),'render':terrain.digest(image),'contract':terrain.spec_digest(spec),
                      'reference':spec['reference']['sha256'] if spec['reference'] else None},
            'limits':'Attribution and artifact identity only; this record does not verify the reviewer saw the images.'}


class Session:
    """Small model/API tool boundary. The caller owns transport and spending limits.

    Contract is copied at session creation. Only safe attempt names and scene.py
    are writable; build() uses the same denylist and trusted runner as the CLI.
    """
    def __init__(self,root,spec,*,max_attempts=3,reference_root=None):
        contract(spec)
        if type(max_attempts) is not int or max_attempts<1: raise ValueError('positive attempt budget required')
        self.root=Path(root).resolve(); self._spec=copy.deepcopy(spec)
        self.maximum=max_attempts; self.used=0; self.reference_root=reference_root

    def brief(self): return info(copy.deepcopy(self._spec))

    def write(self,name,source):
        if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,63}',name): raise ValueError('unsafe attempt name')
        p=self.root/'attempts'/name
        if not p.resolve().is_relative_to(self.root): raise ValueError('attempt escapes session root')
        if not (p/'scene.py').resolve().is_relative_to(self.root): raise ValueError('script escapes session root')
        if (p/'out').exists(): raise ValueError('built attempts are immutable; use a new name')
        refused=script_check.check_script(source)
        if refused: raise ValueError('scene script refused: '+'; '.join(refused))
        p.mkdir(parents=True,exist_ok=True); (p/'scene.py').write_text(source,encoding='utf-8')
        return str(p/'scene.py')

    def evaluate(self,name):
        if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,63}',name): raise ValueError('unsafe attempt name')
        if self.used>=self.maximum: raise ValueError('scene attempt budget exhausted')
        p=self.root/'attempts'/name
        if not p.resolve().is_relative_to(self.root): raise ValueError('attempt escapes session root')
        if not (p/'scene.py').resolve().is_relative_to(self.root) or not (p/'out').resolve().is_relative_to(self.root): raise ValueError('attempt files escape session root')
        self.used+=1
        return build(p/'scene.py',copy.deepcopy(self._spec),p/'out',reference_root=self.reference_root)


def command(a):
    spec=load(a.contract)
    if a.cmd=='scene-info': print(info(spec)); return 0
    report=(build(a.script,spec,a.out,reference_root=a.contract.parent) if a.cmd=='scene-build'
            else check(a.scene,spec,reference_root=a.contract.parent,image=a.image))
    if a.report: a.report.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('technical','scores','gates','qualified')},indent=2))
    return 0 if report['qualified'] else 1


def add_commands(subs):
    for name in ('scene-info','scene-build','scene-check'):
        p=subs.add_parser(name,help='reference-led Blender scene stage')
        p.add_argument('--contract',type=Path,required=True)
        if name=='scene-build':
            p.add_argument('--script',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
        if name=='scene-check':
            p.add_argument('--scene',type=Path,required=True); p.add_argument('--image',type=Path)
        if name!='scene-info': p.add_argument('--report',type=Path)
        p.set_defaults(fn=command)

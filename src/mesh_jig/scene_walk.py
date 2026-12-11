"""Optional offline two-bone IK over a frozen scene's exported solid triangles.

Preserves the animated input and appends a clip. This is a finite geometric test,
not a physics solver, runtime controller, or universal skeleton retargeter.
"""
from __future__ import annotations
import copy
import json
import math
from pathlib import Path
import numpy as np
from . import glb, rig, skin, scene, terrain

C=np.array([[1.,0,0],[0,0,1],[0,-1,0]])  # Blender -> glTF
LIMITS=('route_error_mm','contact_gap_mm','slip_mm','penetration_mm','reach_error_mm','ik_error_mm','joint_violation_deg','stretch_mm')


def unit(x):
    x=np.asarray(x,float); length=np.linalg.norm(x)
    if length<1e-10: raise ValueError('zero direction')
    return x/length


def rotation(a,b):
    a,b=unit(a),unit(b); v=np.cross(a,b); d=float(np.clip(a@b,-1,1))
    if d>1-1e-12: return np.eye(3)
    if d<-1+1e-9:
        axis=unit(np.cross(a,np.eye(3)[np.argmin(np.abs(a))]))
        return 2*np.outer(axis,axis)-np.eye(3)
    k=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
    return np.eye(3)+k+k@k/(1+d)


def quaternion(r):
    # Symmetric eigenproblem avoids the trace singularity near 180 degrees.
    x,y,z=r[0],r[1],r[2]
    k=np.array([[x[0]-y[1]-z[2],x[1]+y[0],x[2]+z[0],z[1]-y[2]],
                [x[1]+y[0],y[1]-x[0]-z[2],y[2]+z[1],x[2]-z[0]],
                [x[2]+z[0],y[2]+z[1],z[2]-x[0]-y[1],y[0]-x[1]],
                [z[1]-y[2],x[2]-z[0],y[0]-x[1],x[0]+y[1]+z[2]]])/3
    _,vec=np.linalg.eigh(k); q=vec[:,-1]
    return q if q[3]>=0 else -q


def two_bone(a,target,l1,l2,pole):
    delta=np.asarray(target)-a; distance=np.linalg.norm(delta)
    d=unit(delta); r=float(np.clip(distance,abs(l1-l2)+1e-6,l1+l2-1e-6))
    side=np.asarray(pole)-d*np.dot(pole,d)
    if np.linalg.norm(side)<1e-8: raise ValueError('IK pole parallel to target')
    u=(l1*l1+r*r-l2*l2)/(2*l1*r)
    knee=a+d*(l1*u)+unit(side)*(l1*math.sqrt(max(0,1-u*u)))
    return knee,a+d*r,max(0.,distance-l1-l2,abs(l1-l2)-distance)


def contract(spec):
    required={'version','scene_sha256','scene_contract_sha256','animation_sha256','clip','output_clip','fps','eval_hz',
              'seconds','root','body','chains','route','root_lowering_m','max_slope_deg','dry_clearance_m','surface_divisions','criteria'}
    if set(spec)!=required or type(spec['version']) is not int or spec['version']!=1: raise ValueError('invalid scene-walk v1 fields')
    for k in ('scene_sha256','scene_contract_sha256','animation_sha256'):
        if not isinstance(spec[k],str) or len(spec[k])!=64 or any(c not in '0123456789abcdef' for c in spec[k]): raise ValueError('invalid frozen hash')
    for k in ('fps','eval_hz','surface_divisions'):
        if type(spec[k]) is not int: raise ValueError('integer sample settings required')
    if not 1<=spec['fps']<=60 or not 2*spec['fps']<=spec['eval_hz']<=240 or not 1<=spec['surface_divisions']<=4: raise ValueError('invalid sample settings')
    seconds=terrain.finite(spec['seconds'],'seconds',positive=True)
    if seconds>30 or abs(seconds*spec['fps']-round(seconds*spec['fps']))>1e-7: raise ValueError('duration <=30s and whole export frames required')
    if not 0<=terrain.finite(spec['root_lowering_m'],'root lowering')<=.5: raise ValueError('root lowering must be 0..0.5m')
    if not 0<spec['max_slope_deg']<60 or not 0<=spec['dry_clearance_m']<=1: raise ValueError('invalid support limits')
    route=np.asarray(spec['route'],float)
    if route.ndim!=2 or route.shape[1]!=3 or len(route)<2 or not np.isfinite(route).all() or route[0,0]!=0 or route[-1,0]!=seconds or (np.diff(route[:,0])<=0).any(): raise ValueError('route must cover the duration in increasing time')
    if not spec['output_clip'] or spec['clip']==spec['output_clip']: raise ValueError('distinct input/output clips required')
    if not spec['chains']: raise ValueError('IK chains required')
    for name,c in spec['chains'].items():
        if set(c)!={'hip','knee','ankle','pole','sole_offset','region','stances','lift_m','knee_deg'}: raise ValueError('invalid chain fields')
        unit(rig.vector(c['pole'])); rig.vector(c['sole_offset'])
        if not 0<terrain.finite(c['lift_m'],'lift')<=1: raise ValueError('lift must be 0..1m')
        if len(c['knee_deg'])!=2 or not 0<=c['knee_deg'][0]<c['knee_deg'][1]<=180: raise ValueError('invalid knee limits')
        previous=-1
        for stance in c['stances']:
            if set(stance)!={'start','end','xy'} or not 0<=stance['start']<stance['end']<=seconds or stance['start']<=previous: raise ValueError('ordered nonoverlapping stances required')
            if np.asarray(stance['xy']).shape!=(2,) or not np.isfinite(stance['xy']).all(): raise ValueError('finite foothold required')
            previous=stance['end']
        if len(c['stances'])<2 or c['stances'][0]['start']!=0 or c['stances'][-1]['end']!=seconds: raise ValueError('each chain needs initial/final stance and a swing')
    if set(spec['criteria'])!={k+'_max' for k in LIMITS}|{'support_fraction_min'}: raise ValueError('unknown/missing traversal criteria')
    for k,v in spec['criteria'].items(): terrain.finite(v,k,positive=True)
    if spec['criteria']['support_fraction_min']>1: raise ValueError('support fraction <=1 required')


def skeleton(doc,spec):
    joints=set(j for s in doc.get('skins',[]) for j in s['joints'])
    if not joints or not doc.get('animations'): raise ValueError('input must already be skinned and animated')
    names={}
    for j in joints:
        name=doc['nodes'][j].get('name')
        if name in names: raise ValueError('ambiguous joint names')
        names[name]=j
    parents={c:i for i,n in enumerate(doc['nodes']) for c in n.get('children',[])}
    root=names.get(spec['root'])
    if root is None or root in parents: raise ValueError('root must be a scene-root skin joint')
    chains={}; occupied=set()
    for name,c in spec['chains'].items():
        try: ids=[names[c[k]] for k in ('hip','knee','ankle')]
        except KeyError as e: raise ValueError('missing IK joint') from e
        if parents.get(ids[1])!=ids[0] or parents.get(ids[2])!=ids[1]: raise ValueError('two-bone chains must be direct hip/knee/ankle links')
        if occupied.intersection(ids): raise ValueError('IK chains must not overlap')
        occupied.update(ids); chains[name]=ids
    world=skin.worlds(doc)
    for j in joints:
        # Deliberately narrow v1: axis-aligned bind joints, no scale animation.
        if not np.allclose(world[j][:3,:3],np.eye(3),atol=1e-6): raise ValueError('v1 requires identity bind joint rotations and scale')
        ancestor=j
        while ancestor in parents: ancestor=parents[ancestor]
        if ancestor!=root: raise ValueError('all skin joints must descend from the declared root')
    for a in doc['animations']:
        for ch in a['channels']:
            if ch['target']['path'] not in ('translation','rotation'): raise ValueError('only translation/rotation animation supported')
    if spec['clip'] not in [a.get('name') for a in doc['animations']]: raise ValueError('input clip missing')
    if spec['output_clip'] in [a.get('name') for a in doc['animations']]: raise ValueError('output clip already exists')
    return root,chains,parents,world


def foothold(surface,c,stance,spec,footprint=None):
    q=surface.support(stance['xy'],spec['max_slope_deg'],spec['dry_clearance_m'])
    if not q['ok']: raise ValueError('invalid frozen foothold: '+', '.join(q['reasons']))
    up=unit(q['solid']['normal']); forward=unit(np.array([0,1,0])-up*up[1]); right=unit(np.cross(forward,up))
    r=C@np.stack((right,forward,up),axis=1)@C.T
    contact=C@np.array([*stance['xy'],q['solid']['height']])
    ankle=contact-r@(C@rig.vector(c['sole_offset']))
    if footprint is not None:
        # Fit the whole declared sole, then lift it above every sampled support.
        # A centre ray alone let the first worked example's toe enter the next rock.
        for _ in range(2):
            points=(footprint@r.T+ankle)@C
            hits=[surface.support(p[:2],spec['max_slope_deg'],spec['dry_clearance_m']) for p in points]
            # Interior samples detect risers/obstacles, not additional contact
            # points. The exported sole vertices must still pass support checks.
            acceptable=lambda h: h['solid'] is not None and all(r=='support too steep' for r in h['reasons'])
            if not all(acceptable(h) for h in hits):
                bad=next((p,h) for p,h in zip(points,hits) if not acceptable(h))
                raise ValueError(f'foothold {stance["xy"]} footprint leaves dry walkable support at {bad[0].tolist()}: {bad[1]["reasons"]}')
            heights=np.array([h['solid']['height'] for h in hits])
            coefficients=np.linalg.lstsq(np.c_[points[:,:2],np.ones(len(points))],heights,rcond=None)[0]
            up=unit([-coefficients[0],-coefficients[1],1])
            if up[2]<math.cos(math.radians(spec['max_slope_deg'])): raise ValueError('fitted sole exceeds slope limit')
            forward=unit(np.array([0,1,0])-up*up[1]); right=unit(np.cross(forward,up))
            r=C@np.stack((right,forward,up),axis=1)@C.T
            ankle=contact-r@(C@rig.vector(c['sole_offset']))
            points=(footprint@r.T+ankle)@C
            hits=[surface.top(p[:2]) for p in points]
            if any(h is None for h in hits): raise ValueError('rotated footprint leaves solid support')
            ankle[1]+=max(h['height']-p[2] for h,p in zip(hits,points))+.0003
    return ankle,r


def target_at(targets,c,t):
    for i,s in enumerate(c['stances']):
        if s['start']-1e-9<=t<=s['end']+1e-9: return *targets[i],True,i
        if i and t<s['start']:
            a,b=c['stances'][i-1]['end'],s['start']; u=(t-a)/(b-a); v=u*u*(3-2*u)
            p=targets[i-1][0]*(1-v)+targets[i][0]*v; p=p.copy(); p[1]+=c['lift_m']*math.sin(math.pi*u)**2
            q=skin.slerp(quaternion(targets[i-1][1]),quaternion(targets[i][1]),v)
            return p,glb.node_matrix({'rotation':q.tolist()})[:3,:3],False,-1
    raise ValueError('time outside stance coverage')


def rotate_subtree(doc,world,node,r):
    origin=world[node][:3,3].copy(); transform=np.eye(4); transform[:3,:3]=r; transform[:3,3]=origin-r@origin
    def visit(i):
        world[i]=transform@world[i]
        for child in doc['nodes'][i].get('children',[]): visit(child)
    visit(node)


def prepare(scene_path,scene_spec,animated,spec):
    contract(spec)
    if terrain.digest(scene_path)!=spec['scene_sha256'] or terrain.spec_digest(scene_spec)!=spec['scene_contract_sha256'] or terrain.digest(animated)!=spec['animation_sha256']: raise ValueError('frozen scene, scene contract or animation hash changed')
    surface=scene.Surface(scene_path,scene_spec); doc,blob=glb.read_glb(animated)
    if len(doc.get('buffers',[]))!=1 or doc.get('extensionsRequired') or any('sparse' in a for a in doc['accessors']): raise ValueError('uncompressed single-buffer input required')
    root,chains,parents,rest=skeleton(doc,spec)
    animation=next(a for a in doc['animations'] if a.get('name')==spec['clip'])
    clocks=[glb.accessor(doc,blob,s['input']).ravel() for s in animation['samplers']]
    if not clocks or min(t.min() for t in clocks)>0 or max(t.max() for t in clocks)<spec['seconds']-1e-6:
        raise ValueError('input clip must cover the declared duration')
    regions={'body':spec['body'],'contacts':{n:{'region':c['region']} for n,c in spec['chains'].items()}}
    selections,entries=terrain.source_regions(doc,blob,regions)
    points=np.concatenate([skin.primitive_positions(doc,blob,ni,doc['meshes'][doc['nodes'][ni]['mesh']]['primitives'][pi],rest)[0] for ni,pi,_ in entries])
    faces=np.concatenate([e[2] for e in entries]); targets={}
    for n,c in spec['chains'].items():
        ids=selections['foot:'+n]; sole_faces=faces[np.isin(faces,ids).all(axis=1)]
        footprint=points[ids]
        if len(sole_faces): footprint=np.r_[footprint,np.einsum('kj,tjd->tkd',terrain.barycentrics(4),points[sole_faces]).reshape(-1,3)]
        footprint=np.unique(footprint,axis=0)-rest[chains[n][2]][:3,3]
        targets[n]=[foothold(surface,c,s,spec,footprint) for s in c['stances']]
    return surface,doc,blob,root,chains,parents,rest,targets


def bake(scene_path,scene_spec,animated,spec,out):
    out=Path(out)
    if out.exists(): raise ValueError('traversal output must be new; preserve previous attempts')
    surface,doc,binary,root,chains,parents,rest,targets=prepare(scene_path,scene_spec,animated,spec)
    source=copy.deepcopy(doc); blob=bytearray(binary)
    times=np.unique(np.r_[np.linspace(0,spec['seconds'],round(spec['seconds']*spec['fps']*2)+1),
                          [t for c in spec['chains'].values() for s in c['stances'] for t in (s['start'],s['end'])]])
    channels={j:{'translation':[],'rotation':[]} for j in skin.worlds(doc)}; route=np.asarray(spec['route'])
    for t in times:
        world=skin.sample(source,binary,spec['clip'],t)
        wanted={n:target_at(targets[n],spec['chains'][n],t) for n in chains}
        route_xy=np.array([np.interp(t,route[:,0],route[:,k]) for k in (1,2)])
        old=C.T@world[root][:3,3]
        dz=np.mean([wanted[n][0][1]-world[ids[2]][1,3] for n,ids in chains.items()])-spec['root_lowering_m']
        shift=C@np.r_[route_xy-old[:2],dz]
        def move(i):
            world[i]=world[i].copy(); world[i][:3,3]+=shift
            for child in doc['nodes'][i].get('children',[]): move(child)
        move(root)
        for name,(a,b,c) in chains.items():
            l1=np.linalg.norm(rest[b][:3,3]-rest[a][:3,3]); l2=np.linalg.norm(rest[c][:3,3]-rest[b][:3,3])
            knee,ankle,_=two_bone(world[a][:3,3],wanted[name][0],l1,l2,C@rig.vector(spec['chains'][name]['pole']))
            rotate_subtree(doc,world,a,rotation(world[b][:3,3]-world[a][:3,3],knee-world[a][:3,3]))
            rotate_subtree(doc,world,b,rotation(world[c][:3,3]-world[b][:3,3],ankle-world[b][:3,3]))
            rotate_subtree(doc,world,c,wanted[name][1]@world[c][:3,:3].T)
        for j in channels:
            local=np.linalg.inv(world[parents[j]])@world[j] if j in parents else world[j]
            if not np.allclose(local[:3,:3].T@local[:3,:3],np.eye(3),atol=1e-5): raise ValueError('scaled/sheared pose unsupported')
            channels[j]['translation'].append(local[:3,3]); channels[j]['rotation'].append(quaternion(local[:3,:3]))
    anim={'name':spec['output_clip'],'channels':[],'samplers':[]}
    clock=rig.append_accessor(doc,blob,times,'SCALAR')
    for j,parts in channels.items():
        for path,values in parts.items():
            if path=='rotation':
                for i in range(1,len(values)):
                    if values[i]@values[i-1]<0: values[i]=-values[i]
            acc=rig.append_accessor(doc,blob,values,'VEC4' if path=='rotation' else 'VEC3')
            anim['channels'].append({'sampler':len(anim['samplers']),'target':{'node':j,'path':path}})
            anim['samplers'].append({'input':clock,'output':acc,'interpolation':'LINEAR'})
    doc['animations'].append(anim); out.parent.mkdir(parents=True,exist_ok=True); rig.write_glb(out,doc,blob)
    report=check(scene_path,scene_spec,animated,out,spec)
    out.with_suffix('.walk.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    return report


def check(scene_path,scene_spec,source,animated,spec):
    surface,sd,sb,root,chains,parents,rest,targets=prepare(scene_path,scene_spec,source,spec)
    doc,blob=glb.read_glb(animated)
    if blob[:len(sb)]!=sb or doc['nodes']!=sd['nodes'] or any(doc.get(k)!=sd.get(k) for k in ('meshes','skins','materials','images','textures')) or doc.get('animations',[])[:-1]!=sd['animations'] or doc['animations'][-1].get('name')!=spec['output_clip']:
        raise ValueError('output must preserve input geometry, skin, nodes and original animations')
    for k in ('accessors','bufferViews'):
        if doc[k][:len(sd[k])]!=sd[k]: raise ValueError('output changed source accessors')
    regions={'body':spec['body'],'contacts':{n:{'region':c['region']} for n,c in spec['chains'].items()}}
    selections,entries=terrain.source_regions(sd,sb,regions)
    faces=np.concatenate([e[2] for e in entries]); bary=np.r_[terrain.barycentrics(spec['surface_divisions']),[[1/3]*3]]
    times=np.unique(np.r_[np.linspace(0,spec['seconds'],math.ceil(spec['seconds']*spec['eval_hz'])+1),
                          [t for c in spec['chains'].values() for s in c['stances'] for t in (s['start'],s['end'])]])
    keys=np.unique(np.concatenate([glb.accessor(doc,blob,s['input']).ravel() for s in doc['animations'][-1]['samplers']]))
    times=np.unique(np.r_[times,keys,(keys[:-1]+keys[1:])/2,np.asarray(spec['route'])[:,0]])
    metrics={k:0. for k in LIMITS}; frames=[]; anchors={}; supported=[]; route=np.asarray(spec['route'])
    for t in times:
        world=skin.sample(doc,blob,spec['output_clip'],t)
        pos=terrain.posed_vertices(doc,blob,entries,spec['output_clip'],t)
        if not np.isfinite(pos).all() or not all(np.isfinite(w).all() for w in world.values()): raise ValueError('nonfinite exported pose')
        target=np.array([np.interp(t,route[:,0],route[:,k]) for k in (1,2)])
        body=pos[selections['body']].mean(axis=0)
        row={'time':float(t),'route_error_mm':float(np.linalg.norm(body[:2]-target)*1000),'feet':{}}
        metrics['route_error_mm']=max(metrics['route_error_mm'],row['route_error_mm'])
        samples=np.unique(np.einsum('kj,tjd->tkd',bary,pos[faces]).reshape(-1,3),axis=0)
        penetration=0.
        for p in samples:
            hit=surface.top(p[:2])
            if hit is not None: penetration=max(penetration,(hit['height']-p[2])*1000)
        metrics['penetration_mm']=max(metrics['penetration_mm'],penetration); row['penetration_mm']=penetration
        supports=[]
        for name,(a,b,c) in chains.items():
            chain=spec['chains'][name]; wanted,_,stance,index=target_at(targets[name],chain,t)
            aa,bb,cc=(world[j][:3,3] for j in (a,b,c))
            l1,l2=(np.linalg.norm(rest[j][:3,3]-rest[i][:3,3]) for i,j in ((a,b),(b,c)))
            length=np.linalg.norm(wanted-aa); reach=max(0.,length-l1-l2,abs(l1-l2)-length)*1000
            ik=float(np.linalg.norm(cc-wanted)*1000)
            angle=math.degrees(math.acos(float(np.clip(unit(aa-bb)@unit(cc-bb),-1,1))))
            violation=max(0.,chain['knee_deg'][0]-angle,angle-chain['knee_deg'][1])
            stretch=max(abs(np.linalg.norm(bb-aa)-l1),abs(np.linalg.norm(cc-bb)-l2))*1000
            for key,value in [('reach_error_mm',reach),('ik_error_mm',ik),('joint_violation_deg',violation),('stretch_mm',stretch)]: metrics[key]=max(metrics[key],float(value))
            foot=pos[selections['foot:'+name]]; valid=True; gap=0.; slip=0.
            if stance:
                for p in foot:
                    q=surface.support(p[:2],spec['max_slope_deg'],spec['dry_clearance_m'])
                    valid &= q['ok']
                    if q['solid'] is not None: gap=max(gap,abs(p[2]-q['solid']['height'])*1000)
                key=(name,index); anchors.setdefault(key,foot.copy())
                slip=float(np.linalg.norm(foot[:,:2]-anchors[key][:,:2],axis=1).max()*1000)
                metrics['contact_gap_mm']=max(metrics['contact_gap_mm'],gap); metrics['slip_mm']=max(metrics['slip_mm'],slip)
                supports.append(valid and gap<=spec['criteria']['contact_gap_mm_max'])
            row['feet'][name]={'stance':stance,'valid_support':bool(valid) if stance else None,'gap_mm':gap if stance else None,
                               'slip_mm':slip,'ik_error_mm':ik,'reach_error_mm':reach,'knee_deg':angle}
        # Every declared stance must hold, with at least one stance foot supporting.
        supported.append(bool(supports) and all(supports)); frames.append(row)
    metrics['support_fraction']=float(np.sum(np.diff(times)*(np.array(supported[:-1])&np.array(supported[1:])))/spec['seconds'])
    gates={k:bool(v<=spec['criteria'][k+'_max']) for k,v in metrics.items() if k in LIMITS}
    gates['support_fraction']=metrics['support_fraction']>=spec['criteria']['support_fraction_min']
    scores={k:max(0.,1-v/(2*spec['criteria'][k+'_max'])) for k,v in metrics.items() if k in LIMITS}
    scores['support_fraction']=metrics['support_fraction']
    return {'version':1,'qualified':all(gates.values()),'measurements':metrics,'gates':gates,'scores':scores,'frames':frames,
            'sample_count':len(times),'contract':copy.deepcopy(spec),
            'fitted_targets':{n:[{'ankle_blender':(C.T@p).tolist(),'rotation_gltf_xyzw':quaternion(r).tolist()} for p,r in rows] for n,rows in targets.items()},
            'hashes':{'scene':terrain.digest(scene_path),'source':terrain.digest(source),'output':terrain.digest(animated),
                      'contract':terrain.spec_digest(spec),'measurement':terrain.spec_digest({'scene':scene.measurement_digest(),'walk':terrain.digest(__file__)})},
            'limits':['offline baked two-bone IK; no runtime, dynamics or balance claim','vertical upper envelope only; no overhang traversal',
                      'finite temporal and triangle-surface samples cannot prove continuous collision freedom','appearance and naturalness require visual review']}


def command(a):
    spec=json.loads(a.contract.read_text(encoding='utf-8')); ss=scene.load(a.scene_contract)
    if a.cmd=='scene-walk-preview':
        from .scene_walk_look import preview
        contract(spec)
        if terrain.digest(a.scene)!=spec['scene_sha256'] or terrain.spec_digest(ss)!=spec['scene_contract_sha256']: raise ValueError('frozen scene changed')
        print(preview(a.rig,a.scene,spec,a.out,size=a.size,phases=a.phases)); return 0
    report=(bake(a.scene,ss,a.source,spec,a.out) if a.cmd=='scene-walk-build' else check(a.scene,ss,a.source,a.rig,spec))
    if a.report: a.report.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('qualified','measurements','gates')},indent=2)); return 0 if report['qualified'] else 1


def add_commands(subs):
    for name in ('scene-walk-build','scene-walk-check','scene-walk-preview'):
        p=subs.add_parser(name,help='optional offline IK adaptation of an existing animated GLB')
        for arg in ('contract','scene-contract','scene'): p.add_argument('--'+arg,type=Path,required=True)
        if name!='scene-walk-preview': p.add_argument('--source',type=Path,required=True); p.add_argument('--report',type=Path)
        p.add_argument('--out' if name.endswith('build') else '--rig',type=Path,required=True)
        if name=='scene-walk-preview':
            p.add_argument('--out',type=Path,required=True); p.add_argument('--size',type=int,default=360); p.add_argument('--phases',type=int,default=9)
        p.set_defaults(fn=command)

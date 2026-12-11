"""Frame-by-frame kinematic IK implementation benchmark, separate from baked clips."""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import time
import numpy as np
from . import controller_vm, scene, terrain

MAXIMA=('route_error_mm','heading_error_deg','target_error_mm','contact_gap_mm','slip_mm','penetration_mm',
        'transient_penetration_mm','reach_error_mm','segment_error_mm','knee_violation_deg',
        'pole_error_deg','foot_speed_mps','joint_speed_mps','recovery_s','operations')


def contract(spec):
    controller_vm.data(spec)
    if set(spec)!={'version','scene','plane_height','rig','gait','limits','cases','fuel','grace_s','recovery_hold_s'} or type(spec['version']) is not int or spec['version']!=1: raise ValueError('invalid runtime-IK v1 fields')
    if type(spec['fuel']) is not int or not 100<=spec['fuel']<=100000: raise ValueError('fuel must be 100..100000')
    terrain.finite(spec['plane_height'],'plane_height')
    if not 0<=spec['grace_s']<=.5: raise ValueError('grace_s must be 0..0.5')
    if not .02<=spec['recovery_hold_s']<=.5: raise ValueError('recovery_hold_s must be .02..0.5')
    if spec['scene'] is not None:
        if set(spec['scene'])!={'sha256','contract_sha256'} or any(not isinstance(v,str) or not re.fullmatch('[0-9a-f]{64}',v) for v in spec['scene'].values()): raise ValueError('frozen scene hashes required')
    rig=spec['rig']
    if set(rig)!={'upper_m','lower_m','hip_width_m','hip_height_m','sole_width_m','sole_length_m','ankle_height_m','limb_radius_m','knee_deg'}: raise ValueError('invalid runtime rig fields')
    for k,v in rig.items():
        if k!='knee_deg' and not 0<terrain.finite(v,k)<=3: raise ValueError('rig dimensions must be positive, <=3m')
    if len(rig['knee_deg'])!=2 or not 0<=rig['knee_deg'][0]<rig['knee_deg'][1]<=180: raise ValueError('invalid knee range')
    gait=spec['gait']
    if set(gait)!={'stride_m','stance_fraction','lift_m','turn_rate_rps'} or not .05<=gait['stride_m']<=1 or not .5<gait['stance_fraction']<.9 or not .01<=gait['lift_m']<=.5 or not .1<=gait['turn_rate_rps']<=3: raise ValueError('invalid gait controls')
    if set(spec['limits'])!={k+'_max' for k in MAXIMA}|{'support_fraction_min'}: raise ValueError('unknown/missing runtime limits')
    for k,v in spec['limits'].items(): terrain.finite(v,k,positive=True)
    if spec['limits']['support_fraction_min']>1: raise ValueError('support fraction >1')
    if not 1<=len(spec['cases'])<=16: raise ValueError('one to sixteen cases required')
    names=set()
    for c in spec['cases']:
        if set(c)!={'name','seconds','dt','start','heading','speed','events'}: raise ValueError('invalid scenario fields')
        if not re.fullmatch('[A-Za-z0-9_-]{1,64}',c['name']) or c['name'] in names: raise ValueError('unique safe case names required')
        names.add(c['name'])
        if not .2<=c['seconds']<=20 or len(c['start'])!=2 or not 1<=len(c['dt'])<=16 or any(not 1/240<=d<=.1 for d in c['dt']): raise ValueError('invalid duration, start or dt schedule')
        if not 0<=c['speed']<=.8 or abs(c['heading'])>math.pi: raise ValueError('invalid initial command')
        previous=0
        if len(c['events'])>16: raise ValueError('event budget exceeded')
        for e in c['events']:
            if set(e)!={'at','speed','heading','patch'} or not previous<e['at']<c['seconds']: raise ValueError('ordered event times required')
            previous=e['at']
            if e['speed'] is not None and not 0<=e['speed']<=.8: raise ValueError('invalid speed update')
            if e['heading'] is not None and abs(e['heading'])>math.pi: raise ValueError('invalid heading update')
            p=e['patch']
            if p is not None:
                if set(p)!={'bounds','delta_m','walkable'} or type(p['walkable']) is not bool: raise ValueError('invalid terrain patch')
                b=np.asarray(p['bounds'])
                if b.shape!=(2,2) or (b[1]<=b[0]).any() or abs(p['delta_m'])>.25: raise ValueError('patch bounds/delta invalid')


def yaw_vector(yaw): return np.array([-math.sin(yaw),math.cos(yaw)])
def side_vector(yaw): return np.array([math.cos(yaw),math.sin(yaw)])
def angle_delta(a,b): return (a-b+math.pi)%(2*math.pi)-math.pi


class Ground:
    def __init__(self,spec,scene_path=None,scene_spec=None):
        self.height=spec['plane_height']; self.surface=None; self.patches=[]
        if spec['scene'] is not None:
            if scene_path is None or scene_spec is None or terrain.digest(scene_path)!=spec['scene']['sha256'] or terrain.spec_digest(scene_spec)!=spec['scene']['contract_sha256']: raise ValueError('frozen runtime scene changed or missing')
            self.surface=scene.Surface(scene_path,scene_spec)

    def hit(self,xy):
        water=None
        if self.surface is None: h=float(self.height); valid=True
        else:
            q=self.surface.support(xy,max_slope_deg=40,dry_clearance_m=.02)
            if q['solid'] is None: return {'height':None,'walkable':False}
            h=q['solid']['height']; water=q['water']
            valid=q['solid']['walkable'] and q['solid']['normal'][2]>=math.cos(math.radians(40))
        for p in self.patches:
            if np.all(np.asarray(xy)>=p['bounds'][0]) and np.all(np.asarray(xy)<=p['bounds'][1]): h+=p['delta_m']; valid=valid and p['walkable']
        if water is not None and h<water['height']+.02: valid=False
        return {'height':float(h),'walkable':bool(valid)}


def corners(xy,yaw,rig):
    return [np.asarray(xy)+side_vector(yaw)*x+yaw_vector(yaw)*y
            for x in (-rig['sole_width_m']/2,rig['sole_width_m']/2) for y in (-rig['sole_length_m']/2,rig['sole_length_m']/2)]


def sole_samples(xy,yaw,rig):
    return [np.asarray(xy)+side_vector(yaw)*x+yaw_vector(yaw)*y
            for x in np.linspace(-rig['sole_width_m']/2,rig['sole_width_m']/2,5)
            for y in np.linspace(-rig['sole_length_m']/2,rig['sole_length_m']/2,5)]


class Driver:
    """Trusted intent/gait source, NOT an IK solver. Never supplies knees or joint rotations."""
    def __init__(self,c,spec,ground):
        self.c=c; self.spec=spec; self.ground=ground; self.xy=np.array(c['start'],float)
        self.yaw=c['heading']; self.command_yaw=self.yaw; self.speed=c['speed']; self.phase=0.; self.feet={}; self.event_index=0; self.last_event=-10.
        for name,sign,phase in [('left',-1,0.),('right',1,.5)]:
            p=self.xy+side_vector(self.yaw)*sign*spec['rig']['hip_width_m']/2
            self.feet[name]={'anchor':p,'yaw':self.yaw,'previous_phase':phase,'start':p,'end':p,'end_yaw':self.yaw,'stance_id':0,'swing':False}

    def observe(self,t,dt):
        # Apply only events that have arrived; future events never enter observation.
        changed=False
        while self.event_index<len(self.c['events']) and self.c['events'][self.event_index]['at']<=t+1e-9:
            e=self.c['events'][self.event_index]; self.event_index+=1; self.last_event=t; changed=True
            if e['speed'] is not None: self.speed=e['speed']
            if e['heading'] is not None: self.command_yaw=e['heading']
            if e['patch'] is not None: self.ground.patches.append(copy.deepcopy(e['patch']))
        turn=np.clip(angle_delta(self.command_yaw,self.yaw),-self.spec['gait']['turn_rate_rps']*dt,self.spec['gait']['turn_rate_rps']*dt)
        self.yaw+=float(turn); self.xy+=yaw_vector(self.yaw)*self.speed*dt
        self.phase+=self.speed*dt/self.spec['gait']['stride_m']; feet={}; heights=[]
        for name,sign,offset in [('left',-1,0.),('right',1,.5)]:
            f=self.feet[name]; phase=(self.phase+offset)%1; stance=phase<=self.spec['gait']['stance_fraction']
            if not stance and not f['swing']:
                f['swing']=True; f['start']=f['anchor'].copy()
                f['end']=self.xy+yaw_vector(self.yaw)*self.spec['gait']['stride_m']*.5+side_vector(self.yaw)*sign*self.spec['rig']['hip_width_m']/2
                f['end_yaw']=self.yaw
            if stance and f['swing']:
                f['swing']=False; f['anchor']=f['end'].copy(); f['yaw']=f['end_yaw']; f['stance_id']+=1
            if stance: xy=f['anchor']; lift=0.; yaw=f['yaw']
            else:
                u=(phase-self.spec['gait']['stance_fraction'])/(1-self.spec['gait']['stance_fraction']); smooth=u*u*(3-2*u)
                xy=f['start']*(1-smooth)+f['end']*smooth; lift=self.spec['gait']['lift_m']*math.sin(math.pi*u)**2
                yaw=f['yaw']+angle_delta(f['end_yaw'],f['yaw'])*smooth
            probes=[self.ground.hit(p) for p in sole_samples(xy,yaw,self.spec['rig'])]
            height=max((p['height'] for p in probes if p['height'] is not None),default=self.ground.height)
            heights.append(height)
            feet[name]={'xy':xy.tolist(),'yaw':yaw,'lift':lift,'stance':stance,'stance_id':f['stance_id'],
                        'ground_height':height,'ground_valid':all(p['walkable'] for p in probes),'probes':probes}
        return {'time':t,'dt':dt,'root_target':[float(self.xy[0]),float(self.xy[1]),float(np.mean(heights)+self.spec['rig']['hip_height_m'])],
                'heading':self.yaw,'command':{'speed':self.speed,'heading':self.command_yaw},'feet':feet,'changed':changed}, t-self.last_event<self.spec['grace_s']-1e-9


def times(case):
    t=0.; i=0; yield t,0.
    boundaries=[e['at'] for e in case['events']]+[case['seconds']]
    while t<case['seconds']-1e-9:
        end=min(t+case['dt'][i%len(case['dt'])],next(b for b in boundaries if b>t+1e-9))
        yield end,end-t; t=end; i+=1


def pose(value):
    if not isinstance(value,dict) or set(value)!={'root','yaw','legs'} or set(value['legs'])!={'left','right'}: raise ValueError('pose requires root, yaw and two legs')
    if np.asarray(value['root']).shape!=(3,): raise ValueError('root must be XYZ')
    terrain.finite(value['yaw'],'yaw')
    for leg in value['legs'].values():
        if set(leg)!={'knee','ankle','yaw'} or np.asarray(leg['knee']).shape!=(3,) or np.asarray(leg['ankle']).shape!=(3,): raise ValueError('each leg requires knee/ankle XYZ and foot yaw')
        terrain.finite(leg['yaw'],'foot yaw')
    controller_vm.data(value)


def measure(output,obs,ground,spec,previous,anchors):
    """Independent geometry, using submitted joints, never the controller's status."""
    pose(output); r=spec['rig']; root=np.array(output['root']); yaw=output['yaw']
    metrics={k:0. for k in MAXIMA}; metrics['route_error_mm']=float(np.linalg.norm(root[:2]-np.asarray(obs['root_target'])[:2])*1000)
    metrics['heading_error_deg']=abs(math.degrees(angle_delta(yaw,obs['heading'])))
    support=[]; details={}
    for name,sign in [('left',-1),('right',1)]:
        leg=output['legs'][name]; knee=np.array(leg['knee']); ankle=np.array(leg['ankle'])
        hip=root+np.r_[side_vector(yaw)*sign*r['hip_width_m']/2,0]
        l1=np.linalg.norm(knee-hip); l2=np.linalg.norm(ankle-knee)
        if min(l1,l2)<1e-8: raise ValueError('collapsed limb segment')
        length=np.linalg.norm(ankle-hip); target_length=np.linalg.norm(np.r_[obs['feet'][name]['xy'],obs['feet'][name]['ground_height']+r['ankle_height_m']+obs['feet'][name]['lift']]-hip)
        desired=np.r_[obs['feet'][name]['xy'],obs['feet'][name]['ground_height']+r['ankle_height_m']+obs['feet'][name]['lift']]
        metrics['target_error_mm']=max(metrics['target_error_mm'],float(np.linalg.norm(ankle-desired)*1000))
        metrics['reach_error_mm']=max(metrics['reach_error_mm'],max(0,target_length-r['upper_m']-r['lower_m'],abs(r['upper_m']-r['lower_m'])-target_length)*1000)
        metrics['segment_error_mm']=max(metrics['segment_error_mm'],abs(l1-r['upper_m'])*1000,abs(l2-r['lower_m'])*1000)
        angle=math.degrees(math.acos(float(np.clip((hip-knee)@(ankle-knee)/(l1*l2),-1,1))))
        metrics['knee_violation_deg']=max(metrics['knee_violation_deg'],max(0,r['knee_deg'][0]-angle,angle-r['knee_deg'][1]))
        axis=(ankle-hip)/max(length,1e-10); bend=knee-hip-axis*np.dot(knee-hip,axis)
        pole=np.r_[yaw_vector(yaw),0]; pole-=axis*np.dot(pole,axis)
        if min(np.linalg.norm(bend),np.linalg.norm(pole))<1e-8: raise ValueError('undefined knee bend plane')
        metrics['pole_error_deg']=max(metrics['pole_error_deg'],math.degrees(math.acos(float(np.clip(bend@pole/(np.linalg.norm(bend)*np.linalg.norm(pole)),-1,1)))))
        foot=np.array([np.r_[xy,ankle[2]-r['ankle_height_m']] for xy in corners(ankle[:2],leg['yaw'],r)])
        hits=[ground.hit(p[:2]) for p in foot]; valid=all(h['walkable'] for h in hits)
        gaps=[p[2]-h['height'] for p,h in zip(foot,hits) if h['height'] is not None]
        penetration=max([0.]+[-g*1000 for g in gaps])
        for xy in sole_samples(ankle[:2],leg['yaw'],r):
            hit=ground.hit(xy)
            if hit['height'] is not None: penetration=max(penetration,(hit['height']-(ankle[2]-r['ankle_height_m']))*1000)
        # Finite limb capsule-axis samples, separate from full skinned-mesh collision.
        for a,b in ((hip,knee),(knee,ankle)):
            for u in np.linspace(0,1,7):
                point=a*(1-u)+b*u; hit=ground.hit(point[:2])
                if hit['height'] is not None: penetration=max(penetration,(hit['height']+r['limb_radius_m']-point[2])*1000)
        metrics['penetration_mm']=max(metrics['penetration_mm'],penetration)
        gap=max([0.]+[abs(g)*1000 for g in gaps]); slip=0.; stance=obs['feet'][name]['stance']
        if stance:
            key=(name,obs['feet'][name]['stance_id']); anchors.setdefault(key,foot.copy())
            slip=float(np.linalg.norm(foot[:,:2]-anchors[key][:,:2],axis=1).max()*1000)
            metrics['slip_mm']=max(metrics['slip_mm'],slip); metrics['contact_gap_mm']=max(metrics['contact_gap_mm'],gap)
            support.append(valid and gap<=spec['limits']['contact_gap_mm_max'])
        if previous is not None and obs['dt']>1e-9:
            old=previous['legs'][name]
            old_foot=np.array([np.r_[xy,old['ankle'][2]-r['ankle_height_m']] for xy in corners(old['ankle'][:2],old['yaw'],r)])
            speed=float(max(np.linalg.norm(ankle-np.asarray(old['ankle'])),np.linalg.norm(foot-old_foot,axis=1).max())/obs['dt'])
            metrics['foot_speed_mps']=max(metrics['foot_speed_mps'],speed)
            metrics['joint_speed_mps']=max(metrics['joint_speed_mps'],float(np.linalg.norm(knee-np.asarray(old['knee']))/obs['dt']),float(np.linalg.norm(root-np.asarray(previous['root']))/obs['dt']))
        details[name]={'stance':stance,'valid_support':valid,'gap_mm':gap,'slip_mm':slip,'penetration_mm':penetration,'knee_deg':angle,'hip':hip.tolist()}
    return {k:float(v) for k,v in metrics.items()},bool(support) and all(support),details


def execute(source,spec,case,ground):
    vm=controller_vm.Controller(source,fuel=spec['fuel']); config=copy.deepcopy(spec['rig'])
    driver=Driver(case,spec,ground); frames=[]; anchors={}; previous=None; error=None
    started=time.perf_counter()
    try: state=vm.call('init',config)
    except ValueError as e: state=None; error={'time':0.,'observation':None,'message':'init: '+str(e)}
    init_ms=(time.perf_counter()-started)*1000; init_operations=vm.used
    for t,dt in times(case):
        if error is not None: break
        obs,grace=driver.observe(t,dt)
        started=time.perf_counter(); result=None
        try:
            result=vm.call('step',state,obs); cost=(time.perf_counter()-started)*1000
            if not isinstance(result,dict) or set(result)!={'state','pose'}: raise ValueError('step must return state and pose')
            output=result['pose']; values,supported,details=measure(output,obs,ground,spec,previous,anchors)
            values['operations']=vm.used; values['transient_penetration_mm']=values['penetration_mm']
            frames.append({'time':t,'dt':dt,'observation':obs,'pose':copy.deepcopy(output),'measurements':values,'supported':supported,
                           'grace':grace,'feet':details,'wall_ms':cost,'patches':copy.deepcopy(ground.patches)})
            previous=copy.deepcopy(output); state=result['state']
        except (ValueError,TypeError,KeyError,IndexError,OverflowError) as e:
            error={'time':t,'observation':obs,'message':str(e),'operations':vm.used,
                   'wall_ms':(time.perf_counter()-started)*1000,
                   'submitted_output':copy.deepcopy(result.get('pose') if isinstance(result,dict) else result)}; break
    metrics={k:0. for k in MAXIMA}; support_time=eligible_time=0.
    metrics['operations']=max(init_operations,error.get('operations',0) if error else 0)
    for f in frames:
        for k,v in f['measurements'].items():
            if f['grace'] and k in ('contact_gap_mm','penetration_mm','target_error_mm'): continue
            metrics[k]=max(metrics[k],v)
        if not f['grace']:
            eligible_time+=f['dt']; support_time+=f['dt']*f['supported']
    recoveries=[]
    for event in case['events']:
        after=[f for f in frames if f['time']>=event['at']-1e-9]
        recovery=None
        # Sustained wall-time interval, so changing dt cannot shorten recovery proof.
        start=None
        for f in after:
            good=f['supported'] and f['measurements']['penetration_mm']<=spec['limits']['penetration_mm_max'] and f['measurements']['target_error_mm']<=spec['limits']['target_error_mm_max'] and f['measurements']['route_error_mm']<=spec['limits']['route_error_mm_max']
            if not good: start=None
            elif start is None: start=f['time']
            elif f['time']-start>=spec['recovery_hold_s']-1e-9:
                recovery=start-event['at']; break
        if recovery is None: recovery=case['seconds']-event['at']+1
        recoveries.append({'at':event['at'],'seconds':recovery}); metrics['recovery_s']=max(metrics['recovery_s'],recovery)
    metrics['support_fraction']=support_time/eligible_time if eligible_time else 0.
    gates={k:bool(v<=spec['limits'][k+'_max']) for k,v in metrics.items() if k in MAXIMA}
    gates['support_fraction']=metrics['support_fraction']>=spec['limits']['support_fraction_min']
    gates['execution']=error is None and bool(frames) and abs(frames[-1]['time']-case['seconds'])<1e-8
    scores={k:max(0.,1-v/(2*spec['limits'][k+'_max'])) for k,v in metrics.items() if k in MAXIMA}; scores['support_fraction']=metrics['support_fraction']
    payload=[{k:v for k,v in f.items() if k!='wall_ms'} for f in frames]
    return {'name':case['name'],'qualified':all(gates.values()),'measurements':metrics,'gates':gates,'scores':scores,'frames':frames,'error':error,
            'recoveries':recoveries,'trace_sha256':terrain.spec_digest(payload),'init_operations':init_operations,'init_wall_ms':init_ms,
            'wall_ms_p95':float(np.percentile([f['wall_ms'] for f in frames],95)) if frames else None}


def run(script,spec,out,*,scene_path=None,scene_spec=None):
    spec=copy.deepcopy(spec); contract(spec); script=Path(script); out=Path(out)
    if out.exists(): raise ValueError('runtime output must be new; preserve failed trials')
    source=script.read_text(encoding='utf-8'); controller_vm.Controller(source,fuel=spec['fuel'])
    Ground(spec,scene_path,scene_spec)  # validate inputs before creating output
    out.mkdir(parents=True); (out/'controller.py').write_text(source,encoding='utf-8')
    (out/'contract.json').write_text(json.dumps(spec,indent=2,allow_nan=False),encoding='utf-8')
    results=[]
    for case in spec['cases']:
        first=execute(source,spec,case,Ground(spec,scene_path,scene_spec))
        second=execute(source,spec,case,Ground(spec,scene_path,scene_spec))
        first['gates']['reproducibility']=first['trace_sha256']==second['trace_sha256']; first['repeat_trace_sha256']=second['trace_sha256']
        first['contract_sha256']=terrain.spec_digest(spec); first['controller_sha256']=terrain.digest(out/'controller.py')
        first['qualified']=all(first['gates'].values()); results.append(first)
        (out/(case['name']+'.json')).write_text(json.dumps(first,indent=2,allow_nan=False),encoding='utf-8')
    h=hashlib.sha256()
    for module in (controller_vm,scene,terrain): h.update(Path(module.__file__).read_bytes())
    h.update(Path(__file__).read_bytes()); h.update(np.__version__.encode())
    report={'version':1,'qualified':all(r['qualified'] for r in results),'cases':[{k:v for k,v in r.items() if k!='frames'} for r in results],
            'hashes':{'controller':terrain.digest(out/'controller.py'),'contract':terrain.spec_digest(spec),'measurement':h.hexdigest()},
            'limits':['kinematic proxy rig, not physics, balance or an engine integration','controller interprets current observations frame by frame; traces are replay evidence only',
                      'trusted gait/route intent is supplied; this tests IK implementation, not autonomous navigation','finite foot-box and capsule-axis samples, not full skin collision',
                      'wall time is machine-dependent interpreter latency; operation counts are the portable budget']}
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8'); return report


def info(spec):
    contract(spec)
    return {'interface':'init(rig) -> state; step(state, observation) -> {state, pose}',
        'language':'Function definitions, numeric arithmetic, scalar math, bounded loops, JSON lists/dicts. No imports, attributes or host calls.',
        'pose':'root XYZ, yaw radians, legs left/right each {knee:XYZ, ankle:XYZ, yaw:radians}; Blender metres +Z up, +Y forward',
        'observations':'time/dt, root_target, heading, current command, feet XY/yaw/lift/stance/id/ground probes, changed flag; no future events or scenario name',
        'rig':copy.deepcopy(spec['rig']),'limits':copy.deepcopy(spec['limits']),'fuel':spec['fuel'],'grace_s':spec['grace_s'],'recovery_hold_s':spec['recovery_hold_s']}


class Session:
    def __init__(self,root,spec,*,max_attempts=3,scene_path=None,scene_spec=None):
        contract(spec)
        if type(max_attempts) is not int or max_attempts<1: raise ValueError('positive attempt budget required')
        self.root=Path(root).resolve(); self.spec=copy.deepcopy(spec); self.maximum=max_attempts; self.used=0
        self.scene_path=scene_path; self.scene_spec=copy.deepcopy(scene_spec)
    def brief(self): return info(self.spec)
    def path(self,name):
        if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,63}',name): raise ValueError('unsafe attempt name')
        p=self.root/'attempts'/name
        if any(not x.resolve().is_relative_to(self.root) for x in (p,p/'controller.py',p/'out')): raise ValueError('attempt escapes root')
        return p
    def write(self,name,source):
        p=self.path(name)
        if (p/'out').exists(): raise ValueError('evaluated attempts are immutable')
        controller_vm.Controller(source,fuel=self.spec['fuel']); p.mkdir(parents=True,exist_ok=True)
        (p/'controller.py').write_text(source,encoding='utf-8'); return str(p/'controller.py')
    def evaluate(self,name):
        p=self.path(name)
        if self.used>=self.maximum: raise ValueError('attempt budget exhausted')
        self.used+=1
        return run(p/'controller.py',copy.deepcopy(self.spec),p/'out',scene_path=self.scene_path,scene_spec=self.scene_spec)


def command(a):
    spec=json.loads(a.contract.read_text(encoding='utf-8'))
    if a.cmd=='runtime-ik-info': print(json.dumps(info(spec),indent=2)); return 0
    ss=scene.load(a.scene_contract) if a.scene_contract else None
    if a.cmd=='runtime-ik-preview':
        from .runtime_ik_look import preview
        print(preview(a.trace,spec,a.out,scene_path=a.scene,scene_spec=ss)); return 0
    r=run(a.controller,spec,a.out,scene_path=a.scene,scene_spec=ss)
    print(json.dumps({c['name']:{'qualified':c['qualified'],'measurements':c['measurements'],'error':c['error']} for c in r['cases']},indent=2))
    return 0 if r['qualified'] else 1


def add_commands(subs):
    for name in ('runtime-ik-info','runtime-ik-run','runtime-ik-preview'):
        p=subs.add_parser(name,help='bounded frame-by-frame kinematic IK implementation benchmark')
        p.add_argument('--contract',type=Path,required=True)
        if name!='runtime-ik-info':
            p.add_argument('--controller' if name.endswith('run') else '--trace',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
            p.add_argument('--scene',type=Path); p.add_argument('--scene-contract',type=Path)
        p.set_defaults(fn=command)

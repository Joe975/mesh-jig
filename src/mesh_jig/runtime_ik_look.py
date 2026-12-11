"""Inspectable runtime traces: a diagnostic proxy rig over actual scene triangles."""
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from . import runtime_ik,scene,terrain


def preview(trace_path,spec,out,*,scene_path=None,scene_spec=None):
    runtime_ik.contract(spec); result=json.loads(Path(trace_path).read_text(encoding='utf-8')); frames=result['frames']
    if result.get('contract_sha256')!=terrain.spec_digest(spec): raise ValueError('preview contract does not match frozen trace')
    if terrain.spec_digest([{k:v for k,v in f.items() if k!='wall_ms'} for f in frames])!=result['trace_sha256']: raise ValueError('runtime trace hash changed')
    if not frames: raise ValueError('no successful runtime frames to preview')
    out=Path(out)
    if out.exists(): raise ValueError('runtime preview output must be new')
    out.mkdir(parents=True)
    roots=np.array([f['pose']['root'] for f in frames]); lo=roots[:,:2].min(axis=0)-1.4; hi=roots[:,:2].max(axis=0)+1.4
    if spec['scene'] is not None:
        surface=runtime_ik.Ground(spec,scene_path,scene_spec).surface
        centers=surface.tri.mean(axis=1); keep=((centers[:,:2]>=lo)&(centers[:,:2]<=hi)).all(axis=1)&(centers[:,2]<2)&(surface.kinds!='decor')
        triangles=surface.tri[keep]; kinds=surface.kinds[keep].tolist()
    else:
        z=spec['plane_height']; a,b=lo,hi
        triangles=np.array([[[a[0],a[1],z],[b[0],a[1],z],[b[0],b[1],z]],[[a[0],a[1],z],[b[0],b[1],z],[a[0],b[1],z]]]); kinds=['solid','solid']
    center=np.r_[(lo+hi)/2,0.5]; scale=105.; width,height=900,600
    def project(p):
        x,y,z=np.asarray(p)-center
        return (450+scale*(.866*x+.5*y),270+scale*(.25*x-.433*y-z))
    def draw(index):
        f=frames[index]; image=Image.new('RGB',(width,height),'#10202b'); d=ImageDraw.Draw(image)
        world=triangles.copy()
        for patch in f['patches']:
            selected=((world[:,:,:2]>=patch['bounds'][0])&(world[:,:,:2]<=patch['bounds'][1])).all(axis=2)&(np.array(kinds)[:,None]=='solid')
            world[:,:,2]+=selected*patch['delta_m']
        order=np.argsort(world.mean(axis=1)[:,1])[::-1]
        for i in order: d.polygon([project(p) for p in world[i]],fill='#295d76' if kinds[i]=='water' else '#657479',outline='#506167')
        p=f['pose']; root=np.array(p['root']); hips=[]
        for name,sign in [('left',-1),('right',1)]:
            hip=root+np.r_[runtime_ik.side_vector(p['yaw'])*sign*spec['rig']['hip_width_m']/2,0]; hips.append(hip)
            leg=p['legs'][name]; points=[hip,leg['knee'],leg['ankle']]
            d.line([project(q) for q in points],fill='#ffc76a',width=8)
            for q in points:
                x,y=project(q); d.ellipse((x-5,y-5,x+5,y+5),fill='#f7e4bc')
            ankle=np.array(leg['ankle']); xy=runtime_ik.corners(ankle[:2],leg['yaw'],spec['rig'])
            polygon=[project(np.r_[xy[i],ankle[2]-spec['rig']['ankle_height_m']]) for i in (0,1,3,2)]
            d.polygon(polygon,fill='#e86c64' if f['feet'][name]['penetration_mm']>spec['limits']['penetration_mm_max'] else '#69d5a7')
        d.line([project(q) for q in hips],fill='#62bce7',width=12)
        d.line([project(root),project(root+[0,0,.45])],fill='#62bce7',width=22)
        d.text((24,22),f"{result['name']} | runtime IK proxy | t={f['time']:.3f}s",fill='white')
        d.text((24,44),'Observed controller output; no physics or engine playback claim',fill='#acc3d0')
        m=f['measurements']; d.text((24,470),f"contact {m['contact_gap_mm']:.2f} mm    penetration {m['penetration_mm']:.2f} mm    operations {m['operations']}    grace {f['grace']}",fill='white')
        d.text((24,492),f"speed command {f['observation']['command']['speed']:.2f} m/s    heading {math.degrees(f['observation']['command']['heading']):.1f} deg",fill='#acc3d0')
        d.line((24,555,876,555),fill='#9bb2be')
        points=[(24+852*x['time']/frames[-1]['time'],555-min(50,x['measurements']['penetration_mm'])*.7) for x in frames[:index+1]]
        if len(points)>1: d.line(points,fill='#e86c64',width=2)
        d.text((24,566),'Red trace: all-frame penetration, including the disturbance transient',fill='#acc3d0')
        return image
    selected=np.unique(np.linspace(0,len(frames)-1,min(61,len(frames))).astype(int)); images=[draw(int(i)) for i in selected]
    durations=[max(10,round((frames[int(b)]['time']-frames[int(a)]['time'])*1000)) for a,b in zip(selected[:-1],selected[1:])]+[200]
    images[0].save(out/'runtime.gif',save_all=True,append_images=images[1:],duration=durations,loop=0)
    event=next((f['time'] for f in frames if f['observation']['changed']),frames[len(frames)//2]['time'])
    for name,t in [('before',max(0,event-.1)),('disturbance',event),('recovered',min(frames[-1]['time'],event+.15))]:
        i=min(range(len(frames)),key=lambda i:abs(frames[i]['time']-t)); draw(i).save(out/(name+'.png'))
    payload={'frames':frames,'triangles':triangles.tolist(),'kinds':kinds,'rig':spec['rig'],'center':center.tolist(),'name':result['name']}
    html='''<!doctype html><meta charset="utf-8"><title>Runtime IK trace</title>
<style>body{margin:24px;background:#10202b;color:#e8f1f6;font:16px system-ui}canvas{max-width:100%;background:#10202b;border:1px solid #456}input{width:65%}pre{white-space:pre-wrap}button{padding:8px}</style>
<h1>Runtime IK execution trace</h1><p>Frame-by-frame controller output over a kinematic proxy rig. No physics or engine certification.</p>
<canvas id="view" width="900" height="520"></canvas><p><button id="play">Play / pause</button> <input id="frame" type="range" min="0" value="0"><span id="time"></span></p><pre id="metrics"></pre>
<script>const data=PAYLOAD, canvas=document.querySelector('#view'),ctx=canvas.getContext('2d'),slider=document.querySelector('#frame');slider.max=data.frames.length-1;
function project(p){let [x,y,z]=p.map((v,i)=>v-data.center[i]);return [450+105*(.866*x+.5*y),270+105*(.25*x-.433*y-z)]}
function line(points,color,width){ctx.beginPath();points.map(project).forEach((p,i)=>i?ctx.lineTo(...p):ctx.moveTo(...p));ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke()}
function draw(){let f=data.frames[+slider.value];ctx.clearRect(0,0,900,520);let tris=data.triangles.map((tri,i)=>({i,t:tri.map(p=>{p=p.slice();if(data.kinds[i]=='solid')for(let q of f.patches)if(p[0]>=q.bounds[0][0]&&p[1]>=q.bounds[0][1]&&p[0]<=q.bounds[1][0]&&p[1]<=q.bounds[1][1])p[2]+=q.delta_m;return p})}));tris.sort((a,b)=>b.t.reduce((s,p)=>s+p[1],0)-a.t.reduce((s,p)=>s+p[1],0));for(let o of tris){ctx.beginPath();o.t.map(project).forEach((p,i)=>i?ctx.lineTo(...p):ctx.moveTo(...p));ctx.closePath();ctx.fillStyle=data.kinds[o.i]=='water'?'#295d76':'#657479';ctx.fill()}
let p=f.pose,hips=[];for(let [name,sign] of [['left',-1],['right',1]]){let hip=[p.root[0]+Math.cos(p.yaw)*sign*data.rig.hip_width_m/2,p.root[1]+Math.sin(p.yaw)*sign*data.rig.hip_width_m/2,p.root[2]];hips.push(hip);line([hip,p.legs[name].knee,p.legs[name].ankle],'#ffc76a',8)}line(hips,'#62bce7',12);line([p.root,[p.root[0],p.root[1],p.root[2]+.45]],'#62bce7',22);document.querySelector('#time').textContent=f.time.toFixed(3)+' s';document.querySelector('#metrics').textContent=JSON.stringify({command:f.observation.command,grace:f.grace,measurements:f.measurements,wall_ms:f.wall_ms},null,2)}
slider.oninput=()=>{playing=false;draw()};let playing=false,start=0;document.querySelector('#play').onclick=()=>{playing=!playing;start=performance.now()-data.frames[+slider.value].time*1000};function tick(now){if(playing){let t=((now-start)/1000)%data.frames[data.frames.length-1].time,i=0;while(i+1<data.frames.length&&data.frames[i+1].time<=t)i++;if(+slider.value!=i){slider.value=i;draw()}}requestAnimationFrame(tick)}draw();requestAnimationFrame(tick);</script>'''
    (out/'index.html').write_text(html.replace('PAYLOAD',json.dumps(payload,separators=(',',':')).replace('<','\\u003c')),encoding='utf-8')
    return out/'index.html'

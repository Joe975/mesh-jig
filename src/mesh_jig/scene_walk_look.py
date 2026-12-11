"""Combined GLB playback and diagnostic views of the actual exported traversal."""
import copy
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from . import glb,rig,skin,render,rig_look,terrain_look


def combine_glb(animated,scene_path,out):
    if Path(out).exists(): raise ValueError('combined playback output must be new')
    d,b=glb.read_glb(animated); s,sb=glb.read_glb(scene_path); d=copy.deepcopy(d); b=bytearray(b)
    if s.get('skins') or s.get('animations') or s.get('extensionsRequired') or len(s['buffers'])!=1: raise ValueError('static single-buffer scene required')
    while len(b)%4: b.append(0)
    offset=len(b); b.extend(sb)
    keys=('bufferViews','accessors','images','samplers','textures','materials','meshes','nodes')
    offsets={k:len(d.setdefault(k,[])) for k in keys}
    s=copy.deepcopy(s)
    for v in s.get('bufferViews',[]): v['byteOffset']=v.get('byteOffset',0)+offset
    for a in s.get('accessors',[]):
        if 'sparse' in a: raise ValueError('sparse scene accessor unsupported')
        a['bufferView']+=offsets['bufferViews']
    for im in s.get('images',[]):
        if 'bufferView' not in im: raise ValueError('embedded scene images required')
        im['bufferView']+=offsets['bufferViews']
    for t in s.get('textures',[]):
        if 'source' in t: t['source']+=offsets['images']
        if 'sampler' in t: t['sampler']+=offsets['samplers']
    def textures(value):
        if isinstance(value,dict):
            for k,v in value.items():
                if k.endswith('Texture') and isinstance(v,dict) and 'index' in v: v['index']+=offsets['textures']
                else: textures(v)
        elif isinstance(value,list):
            for v in value: textures(v)
    for m in s.get('materials',[]): textures(m)
    for m in s['meshes']:
        for p in m['primitives']:
            for key in p['attributes']: p['attributes'][key]+=offsets['accessors']
            for target in p.get('targets',[]):
                for key in target: target[key]+=offsets['accessors']
            if 'indices' in p: p['indices']+=offsets['accessors']
            if 'material' in p: p['material']+=offsets['materials']
    for n in s['nodes']:
        if 'mesh' in n: n['mesh']+=offsets['meshes']
        if 'children' in n: n['children']=[i+offsets['nodes'] for i in n['children']]
    for k in keys: d[k].extend(s.get(k,[]))
    d['scenes'][d.get('scene',0)]['nodes'].extend(i+offsets['nodes'] for i in s['scenes'][s.get('scene',0)]['nodes'])
    d['extensionsUsed']=sorted(set(d.get('extensionsUsed',[])+s.get('extensionsUsed',[])))
    rig.write_glb(out,d,b)
    return Path(out)


def preview(animated,scene_path,spec,out,*,size=360,phases=9):
    if not 64<=size<=1024 or not 2<=phases<=30: raise ValueError('invalid preview size/phases')
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    ground=render.load(scene_path,textured=False,multiply=True)
    route=np.asarray(spec['route']); lo=np.r_[route[:,1:].min(axis=0)-1.4,-.1]; hi=np.r_[route[:,1:].max(axis=0)+1.4,2.5]
    # Cull distant decor for readable contact views; playback contains the full scene.
    center=rig.to_blender(ground.tris.mean(axis=1)); keep=((center>=lo)&(center<=hi)).all(axis=1)
    ground=render.Mesh(ground.tris[keep],ground.colors[keep],ground.normals[keep])
    views=('three-quarter','right'); times=np.linspace(0,spec['seconds'],phases)
    sheet=Image.new('RGB',(size*phases,size*2))
    for row,view in enumerate(views):
        shot=rig_look.shot(view,lo,hi)
        for i,t in enumerate(times):
            character=skin.posed(animated,spec['output_clip'],float(t))
            frame=rig_look.draw(terrain_look.combine(character,ground),shot,size)
            ImageDraw.Draw(frame).text((8,8),f'{view} {t:.2f}s',fill=(20,20,20))
            frame.save(out/f'{view}-{i:03}.png'); sheet.paste(frame,(i*size,row*size))
    sheet.save(out/'filmstrip.png')
    frames=[]; shot=rig_look.shot('three-quarter',lo,hi)
    for t in np.linspace(0,spec['seconds'],min(80,round(spec['seconds']*12))+1):
        frames.append(rig_look.draw(terrain_look.combine(skin.posed(animated,spec['output_clip'],float(t)),ground),shot,size))
    frames[0].save(out/'walk.gif',save_all=True,append_images=frames[1:],duration=round(spec['seconds']*1000/(len(frames)-1)),loop=0)
    combine_glb(animated,scene_path,out/'scene.glb')
    return out/'filmstrip.png'

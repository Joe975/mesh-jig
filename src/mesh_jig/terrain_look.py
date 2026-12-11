"""Terrain and exported poses in one camera frame; ordinary GLB scene for playback."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import glb, render, rig, rig_look, skin, terrain


def mesh(field):
    triangles, colors = [], []
    for j in range(len(field['y'])-1):
        for i in range(len(field['x'])-1):
            vertices = np.array([[field['x'][a], field['y'][b], field['heights'][b][a]]
                                 for a, b in ((i,j),(i+1,j),(i+1,j+1),(i,j+1))])
            triangles.extend([vertices[[0,1,2]], vertices[[0,2,3]]])
            color = (.26,.32,.18) if (i+j)%2 else (.36,.39,.23)
            colors.extend([color, color])
    tri = np.array(triangles, dtype=float)
    tri = np.stack((tri[...,0], tri[...,2], -tri[...,1]), axis=-1)
    normals = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
    normals /= np.linalg.norm(normals, axis=1)[:,None]
    return render.Mesh(tri, np.repeat(np.array(colors)[:,None],3,axis=1), np.repeat(normals[:,None],3,axis=1))


def combine(character, ground):
    n = len(ground.tris)
    return render.Mesh(np.concatenate((character.tris,ground.tris)),
                       np.concatenate((character.colors,ground.colors)),
                       np.concatenate((character.normals,ground.normals)),
                       np.concatenate((character.uvs,np.zeros((n,3,2)))) if character.uvs is not None else None,
                       np.concatenate((character.tex_index,np.full(n,-1))) if character.tex_index is not None else None,
                       character.textures)


def scene(animated, spec, out):
    """Append static ground to a separate playback copy. Never use that copy as the frozen rig."""
    if Path(animated).resolve() == Path(out).resolve():
        raise ValueError('playback scene must not overwrite the animation')
    doc, binary = glb.read_glb(animated)
    doc, blob = copy.deepcopy(doc), bytearray(binary)
    ground = mesh(spec['terrain'])
    colors = np.concatenate((ground.colors.reshape(-1,3), np.ones((ground.tris.size//3,1))), axis=1)
    attrs = {key: rig.append_accessor(doc,blob,values,kind) for key,values,kind in (
        ('POSITION',ground.tris.reshape(-1,3),'VEC3'),
        ('NORMAL',ground.normals.reshape(-1,3),'VEC3'),('COLOR_0',colors,'VEC4'))}
    material = len(doc.setdefault('materials',[]))
    doc['materials'].append({'name':'Terrain', 'doubleSided':True,
                             'pbrMetallicRoughness':{'metallicFactor':0.,'roughnessFactor':1.}})
    doc['meshes'].append({'primitives':[{'attributes':attrs,'mode':4,'material':material}]})
    doc['nodes'].append({'name':'Terrain course','mesh':len(doc['meshes'])-1})
    doc['scenes'][doc.get('scene',0)]['nodes'].append(len(doc['nodes'])-1)
    rig.write_glb(out,doc,blob)


def preview(animated, spec, out, *, phases=9, size=400, times=None, aim=None, span=None):
    terrain.contract(spec)
    if not 2 <= phases <= 60 or not 64 <= size <= 1024:
        raise ValueError('preview phases must be 2..60 and size 64..1024')
    if aim is not None:
        aim = rig.vector(aim)
        span = .6 if span is None else terrain.finite(span, 'preview span', positive=True)
    elif span is not None:
        raise ValueError('preview span needs an aim point in Blender metres')
    out = Path(out)
    duration = spec['rig']['clips'][spec['clip']]['seconds']
    times = np.linspace(0,duration,phases) if times is None else np.asarray(times,float)
    if times.ndim != 1 or not 1 <= len(times) <= 60 or not np.isfinite(times).all() or (times < 0).any() or (times > duration).any():
        raise ValueError('preview needs 1..60 finite times inside the clip')
    out.mkdir(parents=True,exist_ok=True)
    ground = mesh(spec['terrain'])
    # A fixed scene camera makes root travel visible. Bounds include all evaluation samples,
    # not just the chosen presentation frames, so a high swing is not inadvertently cropped.
    lo, hi = np.full(3,np.inf), np.full(3,-np.inf)
    for t in terrain.sample_times(spec):
        points = rig_look.to_blender(skin.posed(animated,spec['clip'],float(t)).tris.reshape(-1,3))
        lo,hi = np.minimum(lo,points.min(axis=0)),np.maximum(hi,points.max(axis=0))
    gp = rig_look.to_blender(ground.tris.reshape(-1,3))
    lo,hi = np.minimum(lo,gp.min(axis=0)),np.maximum(hi,gp.max(axis=0))
    views = ['three-quarter','right']
    sheet = Image.new('RGB',(size*len(times),size*len(views)))
    for row,view in enumerate(views):
        shot = rig_look.shot(view,lo,hi,aim=aim,span=span)
        if view == 'right':
            # A slightly raised side camera keeps the terrain surface visible.
            shot['cam_pos'][1] += .12 * np.linalg.norm(np.asarray(shot['cam_pos'])-shot['cam_target'])
        for k,t in enumerate(times):
            posed = skin.posed(animated,spec['clip'],float(t))
            frame = rig_look.draw(combine(posed,ground),shot,size)
            ImageDraw.Draw(frame).text((10,10),f'{view} / {t:.3f}s',fill=(20,20,20))
            frame.save(out/f'{view}-{k:03}.png')
            sheet.paste(frame,(k*size,row*size))
    sheet.save(out/'filmstrip.png')
    frames = []
    shot = rig_look.shot('three-quarter',lo,hi,aim=aim,span=span)
    count = min(120, max(2, math.ceil(duration*12)))
    for t in np.linspace(0,duration,count+1):
        frame = rig_look.draw(combine(skin.posed(animated,spec['clip'],float(t)),ground),shot,size)
        ImageDraw.Draw(frame).text((10,10),f'{spec["clip"]} / {t:.3f}s',fill=(20,20,20))
        frames.append(frame)
    frames[0].save(out/'walk.gif',save_all=True,append_images=frames[1:],duration=round(duration/count*1000),loop=0)
    scene(animated,spec,out/'scene.glb')
    return out/'filmstrip.png'

"""Blender side of `material_look`: render GLBs under a warm raking key and a cool fill, in Cycles, so normal maps,
roughness, AO and metal show. Standard library and bpy only; runs no model code.

blender -b --factory-startup --python material_look_blender.py -- --out DIR --size W H --samples N
    --glb LABEL PATH [--glb LABEL PATH ...] [--closeup X Y Z R]

Writes DIR/<label>_<view>.png for front, hero, side, rear and closeup, framed on the first GLB's bounds (Blender
axes after import: +Z up, the model's front towards +Y). The close-up looks at (X, Y, Z) from the hero direction
with R metres of the model in frame; without --closeup it looks at the middle of the bounds.
"""
import argparse
import sys

import bpy
from mathutils import Vector


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, nargs=2, default=[512, 640])
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--glb", nargs=2, action="append", required=True, metavar=("LABEL", "PATH"))
    p.add_argument("--closeup", type=float, nargs=4)
    return p.parse_args(sys.argv[sys.argv.index("--") + 1:])


def look_at(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def bounds():
    lo, hi = Vector((1e9,) * 3), Vector((-1e9,) * 3)
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            for corner in obj.bound_box:
                w = obj.matrix_world @ Vector(corner)
                lo = Vector(map(min, lo, w))
                hi = Vector(map(max, hi, w))
    return lo, hi


def scene_for(path, a):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = a.samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = a.size
    scene.view_settings.view_transform = "AgX"
    bpy.ops.import_scene.gltf(filepath=path)
    lo, hi = bounds()
    # the height a portrait frame must hold: the model's own, or its footprint for something flat
    centre, height = (lo + hi) / 2, max(hi.z - lo.z, 0.8 * max(hi.x - lo.x, hi.y - lo.y), 1e-3)
    reach = max((hi - lo).length, 1e-3)
    world = bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.05, 0.056, 0.068, 1.0)
    bg.inputs[1].default_value = 0.7
    for name, energy, colour, size, offset in (("Key", 100.0, (1.0, 0.9, 0.76), 0.4, (-1.4, 1.15, 0.85)),
                                               ("Fill", 36.0, (0.68, 0.8, 1.0), 0.8, (1.5, -0.85, 0.65))):
        data = bpy.data.lights.new(name, type="AREA")
        data.energy, data.color, data.size = energy * reach ** 2, colour, size * reach
        light = bpy.data.objects.new(name, data)
        scene.collection.objects.link(light)
        light.location = centre + Vector(offset) * reach
        look_at(light, centre)
    bpy.ops.mesh.primitive_plane_add(size=reach * 8, location=(centre.x, centre.y, lo.z - 0.002 * reach))
    floor = bpy.context.active_object
    mat = bpy.data.materials.new("Floor")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.04, 0.045, 0.052, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.9
    floor.data.materials.append(mat)
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    return scene, cam, centre, height


def main():
    a = args()
    frame = None
    for label, path in a.glb:
        scene, cam, centre, height = scene_for(path, a)
        frame = frame or (centre, height)
        c, h = frame
        d = h * 2.05                       # a 58 mm lens holds the whole height at this distance in portrait
        views = {"front": (Vector((0, 1, 0.02)), c, 58.0), "hero": (Vector((0.58, 0.8, 0.13)), c, 58.0),
                 "side": (Vector((-1, 0.15, 0.03)), c, 58.0), "rear": (Vector((-0.3, -0.95, 0.06)), c, 58.0)}
        if a.closeup:
            x, y, z, r = a.closeup
            target, span = Vector((x, y, z)), r
        else:
            target, span = c, h * 0.4
        views["closeup"] = (Vector((0.4, 0.9, 0.05)), target, 58.0 * h / max(span * 2.6, 1e-3) / 1.0)
        for view, (direction, target_point, lens) in views.items():
            cam.data.lens = min(lens, 400.0)
            cam.location = target_point + direction.normalized() * d
            look_at(cam, target_point)
            scene.render.filepath = f"{a.out}/{label}_{view}.png"
            bpy.ops.render.render(write_still=True)
    print("MESH_JIG_MATERIAL_LOOK_OK")


main()

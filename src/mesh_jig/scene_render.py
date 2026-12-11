"""Trusted optional scene snapshot inside blender_runner, never user-authored.

Only imported under Blender. The authoring script still passes script_check.
"""
import json
import math
import bpy
from mathutils import Vector


def snapshot(config_path, image_path):
    with open(config_path, encoding='utf-8') as stream:
        spec = json.load(stream)
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        if obj.type in {'CAMERA', 'LIGHT'}:
            bpy.data.objects.remove(obj, do_unlink=True)
    camera = bpy.data.cameras.new('Benchmark camera')
    obj = bpy.data.objects.new('Benchmark camera', camera)
    scene.collection.objects.link(obj)
    obj.location = spec['camera']['eye']
    obj.rotation_euler = (Vector(spec['camera']['target'])-obj.location).to_track_quat('-Z','Y').to_euler()
    camera.lens = spec['camera']['lens_mm']
    camera.clip_end = 2000
    scene.camera = obj
    light = bpy.data.lights.new('Benchmark sun','SUN')
    light.energy = spec['sun']['energy']
    light.angle = math.radians(spec['sun']['angle_deg'])
    sun = bpy.data.objects.new('Benchmark sun',light)
    scene.collection.objects.link(sun)
    sun.rotation_euler = Vector(spec['sun']['direction']).to_track_quat('-Z','Y').to_euler()
    world = bpy.data.worlds.new('Benchmark world')
    world.use_nodes = True
    world.node_tree.nodes['Background'].inputs['Color'].default_value = (*spec['world_color'],1)
    world.node_tree.nodes['Background'].inputs['Strength'].default_value = spec['world_strength']
    scene.world = world
    scene.render.engine = 'CYCLES'
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 4
    scene.cycles.device = 'CPU'
    scene.cycles.samples = spec['samples']
    scene.cycles.seed = 0
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.render.resolution_x,scene.render.resolution_y = spec['size']
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.image_settings.file_format = 'PNG'
    scene.render.film_transparent = False
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    scene.render.filepath = image_path
    bpy.ops.render.render(write_still=True)

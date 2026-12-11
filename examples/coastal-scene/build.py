import bpy
import math
import random
from mathutils import Vector

random.seed(19)

def material(name,color,roughness,scale=3,strata=False):
    m=bpy.data.materials.new(name); m.diffuse_color=(*color,1); m.use_nodes=True
    nodes=m.node_tree.nodes; links=m.node_tree.links; bs=nodes['Principled BSDF']
    bs.inputs['Base Color'].default_value=(*color,1); bs.inputs['Roughness'].default_value=roughness
    noise=nodes.new('ShaderNodeTexNoise'); noise.inputs['Scale'].default_value=scale; noise.inputs['Detail'].default_value=5
    ramp=nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position=.2; ramp.color_ramp.elements[0].color=(*(v*.32 for v in color),1)
    ramp.color_ramp.elements[1].position=.8; ramp.color_ramp.elements[1].color=(*(min(1,v*1.6) for v in color),1)
    links.new(noise.outputs['Fac'],ramp.inputs['Fac']); links.new(ramp.outputs['Color'],bs.inputs['Base Color'])
    bump=nodes.new('ShaderNodeBump'); bump.inputs['Strength'].default_value=.5; bump.inputs['Distance'].default_value=.07
    links.new(noise.outputs['Fac'],bump.inputs['Height']); links.new(bump.outputs['Normal'],bs.inputs['Normal'])
    if strata:
        wave=nodes.new('ShaderNodeTexWave'); wave.bands_direction='Z'; wave.inputs['Scale'].default_value=4
        wave.inputs['Distortion'].default_value=2; wave.inputs['Detail Scale'].default_value=1.8
        links.new(wave.outputs['Color'],bump.inputs['Height'])
    return m

def mesh(name,vertices,faces,mat):
    data=bpy.data.meshes.new(name); data.from_pydata(vertices,[],faces); data.update()
    obj=bpy.data.objects.new(name,data); bpy.context.collection.objects.link(obj); obj.data.materials.append(mat)
    return obj

def rock(name,loc,size,mat,sub=2):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=sub,radius=1,location=loc)
    obj=bpy.context.object; obj.name=name
    for v in obj.data.vertices:
        f=random.uniform(.82,1.13); v.co.x*=size[0]*f; v.co.y*=size[1]*f; v.co.z*=size[2]*f
    obj.rotation_euler=(random.uniform(-.18,.18),random.uniform(-.15,.15),random.uniform(-3,3))
    obj.data.materials.append(mat)
    # Keep irregular ico meshes free of collapsed bevel faces.
    if name.startswith('Cliff') or name.startswith('Bank'): obj.rotation_euler=(0,.08,0)
    return obj

def build():
    wet=material('wet striated stone',(.19,.16,.10),.28,9,True)
    dark=material('dark wet stone',(.075,.095,.09),.23,12,True)
    cliff=material('layered cliff',(.34,.27,.15),.87,5,True)
    leaves=material('green foliage',(.055,.12,.018),.92,3)
    bark=material('tree bark',(.18,.13,.065),.9,12)
    sea=material('blue green sea',(.10,.19,.22),.16,17)
    bs=sea.node_tree.nodes['Principled BSDF']; bs.inputs['Metallic'].default_value=.3
    foam=material('white foam',(.8,.86,.81),.55,25)
    distant=material('distant blue hills',(.17,.25,.31),.9,2)
    sky=bpy.data.materials.new('cloudy blue sky'); sky.use_nodes=True
    n=sky.node_tree.nodes; l=sky.node_tree.links; bs=n['Principled BSDF']
    tex=n.new('ShaderNodeTexNoise'); tex.inputs['Scale'].default_value=2.5; tex.inputs['Detail'].default_value=3
    ramp=n.new('ShaderNodeValToRGB'); ramp.color_ramp.elements[0].color=(.28,.51,.78,1); ramp.color_ramp.elements[0].position=.36
    ramp.color_ramp.elements[1].color=(.85,.89,.94,1); ramp.color_ramp.elements[1].position=.63
    l.new(tex.outputs['Fac'],ramp.inputs['Fac']); l.new(ramp.outputs['Color'],bs.inputs['Base Color'])
    l.new(ramp.outputs['Color'],bs.inputs['Emission Color']); bs.inputs['Emission Strength'].default_value=.7
    mesh('Sky backdrop',[(-140,150,-3),(150,150,-3),(150,150,90),(-140,150,90)],[(0,1,2,3)],sky)
    for i in range(12):
        y=2+i*3.8; x=-5.7-.07*y; z=2.6+random.uniform(-.4,.4)
        for layer in range(5):
            rock('Cliff%02d_%d'%(i,layer),(x+.18*math.sin(layer*2),y,.6+layer*1.1),(1.8,3,.7),cliff)
        rock('Bank%02d'%i,(x-1.4,y,5.8),(3,3.1,1.2),cliff)
        for j in range(3):
            xx=x-1.3+random.uniform(-2,1); yy=y+random.uniform(-1.5,1.5); zz=7+random.uniform(-.3,1)
            bpy.ops.mesh.primitive_cylinder_add(vertices=7,radius=.13,depth=3.5,location=(xx,yy,zz))
            tree=bpy.context.object; tree.name='Trunk%02d_%d'%(i,j); tree.data.materials.append(bark)
            for k in range(2): rock('Foliage%02d_%d_%d'%(i,j,k),(xx+random.uniform(-1,1),yy,zz+1.5+k*.7),(1.6,1.8,1.0),leaves,2)
    for i in range(120):
        y=random.uniform(-10,45); x=random.uniform(-5,10)*max(.5,1-y/90)
        scale=random.uniform(.12,.7)*(1.4 if y<0 else .8)
        if abs(x+1)<1.2 and -1.5<y<3: x+=3
        rock('Rock%03d'%i,(x,y,random.uniform(-.1,.08)),(scale*1.2,scale,scale*.65),wet if i%3 else dark)
    for i,(x,y,s) in enumerate([(.3,-2.4,1.15),(4,-3.8,1.2),(-3.5,-3,1.4),(1.6,3,.9),(-3.3,4,1.1)]):
        rock('RockLarge%d'%i,(x,y,.18),(s,s*.75,s*.55),wet,3)
    # Broad irregular rock shelves provide explicit, dry footholds for the optional trial.
    for i,y in enumerate([-.6,.1,.8,1.5,2.2]):
        h=.22+.025*math.sin(i*1.7); vertices=[]
        for z,shrink in [(-.1,1.1),(h,1.)]:
            for k in range(12):
                a=2*math.pi*k/12; vertices.append((-1+.78*math.cos(a)*shrink,y+.62*math.sin(a)*shrink,z))
        faces=[tuple(range(11,-1,-1)),tuple(range(12,24))]
        faces.extend((k,(k+1)%12,(k+1)%12+12,k+12) for k in range(12))
        mesh('PathRock%d'%i,vertices,faces,wet)
    vertices=[]; faces=[]; nx,ny=90,90
    for j in range(ny+1):
        y=-20+140*j/ny
        for i in range(nx+1):
            x=-20+100*i/nx; z=.025*math.sin(3*y+.7*x)+.018*math.sin(5*y-1.3*x)
            vertices.append((x,y,z))
    for j in range(ny):
        for i in range(nx):
            a=j*(nx+1)+i; faces.append((a,a+1,a+nx+2,a+nx+1))
    obj=mesh('Sea surface',vertices,faces,sea)
    for p in obj.data.polygons: p.use_smooth=True
    for j in range(60):
        y=-9+j*.9; x0=random.uniform(-4,2); width=random.uniform(4,18)
        vertices=[]; faces=[]
        for i in range(50):
            x=x0+width*i/49; yy=y+.3*math.sin(x*2+j)+.05*math.sin(x*11)
            thick=.035+.11*(.5+.5*math.sin(x*7+j))
            z=.055+.02*math.sin(3*yy+.7*x)
            vertices.extend([(x,yy,z),(x,yy+thick,z)])
        for i in range(49):
            if (i+j)%7 not in (0,1): faces.append((2*i,2*i+2,2*i+3,2*i+1))
        mesh('Foam%02d'%j,vertices,faces,foam)
    for i in range(8): rock('DistantHill%d'%i,(12+i*13,100,.6),(13,5,1.2+random.random()*1.5),distant,2)

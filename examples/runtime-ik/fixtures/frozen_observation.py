# Interpreted controller, not host Python: scalar math names are built in.
# The baseline implements its own two-bone solve; no harness IK function is exposed.
def add(a,b):
    return [a[0]+b[0],a[1]+b[1],a[2]+b[2]]

def sub(a,b):
    return [a[0]-b[0],a[1]-b[1],a[2]-b[2]]

def scale(a,s):
    return [a[0]*s,a[1]*s,a[2]*s]

def dot(a,b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]

def norm(a):
    return sqrt(dot(a,a))

def unit(a):
    return scale(a,1/max(norm(a),0.000001))

def approach(old,wanted,dt,rate):
    return old+min(rate*dt,max(-rate*dt,wanted-old))

def solve(hip,target,l1,l2,pole):
    delta=sub(target,hip)
    distance=min(l1+l2-0.000001,max(abs(l1-l2)+0.000001,norm(delta)))
    direction=unit(delta)
    bend=unit(sub(pole,scale(direction,dot(pole,direction))))
    cosine=min(1,max(-1,(l1*l1+distance*distance-l2*l2)/(2*l1*distance)))
    knee=add(add(hip,scale(direction,l1*cosine)),scale(bend,l1*sqrt(max(0,1-cosine*cosine))))
    ankle=add(hip,scale(direction,distance))
    return [knee,ankle]

def baseline_init(config):
    return {'rig':config,'ready':False,'root_z':0,'z':{'left':0,'right':0}}

def baseline_step(state,observation):
    rig=state['rig']
    dt=observation['dt']
    target=observation['root_target']
    if not state['ready']:
        state['root_z']=target[2]
    state['root_z']=approach(state['root_z'],target[2],dt,0.9)
    root=[target[0],target[1],state['root_z']]
    yaw=observation['heading']
    forward=[-sin(yaw),cos(yaw),0]
    side=[cos(yaw),sin(yaw),0]
    legs={}
    for name in ['left','right']:
        sign=1
        if name=='left':
            sign=-1
        foot=observation['feet'][name]
        z=foot['ground_height']+rig['ankle_height_m']+foot['lift']+0.001
        if not state['ready']:
            state['z'][name]=z
        state['z'][name]=approach(state['z'][name],z,dt,2.0)
        ankle=[foot['xy'][0],foot['xy'][1],state['z'][name]]
        hip=add(root,scale(side,sign*rig['hip_width_m']/2))
        joints=solve(hip,ankle,rig['upper_m'],rig['lower_m'],forward)
        legs[name]={'knee':joints[0],'ankle':joints[1],'yaw':foot['yaw']}
    state['ready']=True
    return {'state':state,'pose':{'root':root,'yaw':yaw,'legs':legs}}

def init(config):
    return {'inner':baseline_init(config),'first':None}
def step(state,observation):
    if state['first']==None:
        state['first']=observation
    result=baseline_step(state['inner'],state['first'])
    state['inner']=result['state']
    return {'state':state,'pose':result['pose']}

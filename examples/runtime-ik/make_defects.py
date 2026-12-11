"""Inspectable defect transformations for a controller; no evaluation or model calls."""
from pathlib import Path


def variants(source):
    return {
      'ignore_ground':source.replace("foot['ground_height']","0"),
      'unreachable_root':source.replace("root=[target[0],target[1],state['root_z']]","root=[target[0],target[1],state['root_z']+1]"),
      'wrong_bend':source.replace('rig[\'lower_m\'],forward)',"rig['lower_m'],scale(forward,-1))"),
      'frozen_observation':source.replace('def init(config):','def baseline_init(config):').replace('def step(state,observation):','def baseline_step(state,observation):')+'''
def init(config):
    return {'inner':baseline_init(config),'first':None}
def step(state,observation):
    if state['first']==None:
        state['first']=observation
    result=baseline_step(state['inner'],state['first'])
    state['inner']=result['state']
    return {'state':state,'pose':result['pose']}
'''}


if __name__=='__main__':
    root=Path(__file__).parent; out=root/'fixtures'; out.mkdir(exist_ok=True)
    for name,source in variants((root/'controller.py').read_text()).items(): (out/(name+'.py')).write_text(source)
